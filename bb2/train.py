"""Meta-train the outer memory (two-tier design) on Qwen3.5, then evaluate against the phase bar.

  python -m bb2.train --arm slots --model Qwen/Qwen3.5-0.8B-Base --steps 2000 --out slots_08b
  python -m bb2.train --arm gate  ...

Loss per step (decisions.md D5), batch of B episodes:
  L = CE(answers | own memory)                                   learn to recall
    + lam_gen * KL(base || model+foreign memory) on generic text  stay quiet on unrelated text
    + lam_for * KL(base || model+foreign memory) on the questions  stay quiet when memory lacks the person
    (+ lam_gen * KL(base || model, no memory) on generic text when core weights are unfrozen)
"Foreign memory" = the memory written from another episode in the batch (rolled by one).
"""
import argparse, json, os, random, time, copy, math
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F

from . import world, core
from .memory import GateRead, make_memory
from .slots import SlotRead, patch
from .stats import Tally


def mark(tag):
    if os.environ.get("BB_DEBUG"):
        torch.cuda.synchronize()
        print(f"  [mem] {tag}: alloc {torch.cuda.memory_allocated()/2**30:.2f}G peak {torch.cuda.max_memory_allocated()/2**30:.2f}G", flush=True)
        torch.cuda.reset_peak_memory_stats()


class Ctl:
    mem, state, row_on = None, None, None


class Graft(nn.Module):
    """All trainable memory parts + hooks into the core."""

    def __init__(s, model, a, write_layer, read_layers):
        super().__init__()
        cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
        d = cfg.hidden_size
        arm = a.arm
        s.arm, s.write_layer, s.read_layers = arm, write_layer, read_layers
        s.mem = make_memory(a, d)
        s.ctl = Ctl(); s.ctl.mem = s.mem
        layers = core.tm(model).layers
        if arm == "gate":
            s.reads = nn.ModuleList([GateRead(d, s.mem.d_out) for _ in read_layers])
            for L, rd in zip(read_layers, s.reads):
                layers[L].register_forward_hook(lambda m, i, o, rd=rd: s._gate_hook(rd, o))
        else:
            s.reads = nn.ModuleList()
            for L in read_layers:
                at = layers[L].self_attn
                sl = SlotRead(d, s.mem.d_q, s.mem.d_out, cfg.num_key_value_heads, at.head_dim, at.k_norm.weight, n_heads=cfg.num_attention_heads)
                s.reads.append(sl)
                patch(at, sl, s.ctl)

    def _gate_hook(s, rd, out):
        if s.ctl.state is None:
            return None
        h = out[0] if isinstance(out, tuple) else out
        hq = rd(h, s.mem.readout(s.ctl.state, h))
        return (hq,) + tuple(out[1:]) if isinstance(out, tuple) else hq

    def load(s, state, row_on=None):
        s.ctl.state, s.ctl.row_on = state, row_on

    def load_for(s, state, texts, docs):
        """Load memory rows for a batch: row i reads doc docs[i]'s memory (entity memory: the block its text names)."""
        if state is None:
            return s.load(None)
        if s.mem.kind == "entity":
            return s.load(*s.mem.select(state, texts, docs))
        d = torch.as_tensor(docs, device=state[0].device)
        return s.load([w[d] for w in state])

    def usage(s):
        """Mean memory share (slots) or gate value (gate) of the last forward, for logging."""
        xs = [getattr(r, "last_share", None) if s.arm == "slots" else getattr(r, "last_gate", None) for r in s.reads]
        xs = [x.float().mean().item() for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else float("nan")


# ---------- data
class Generic:
    """Generic text (wikitext-2) in fixed-length token blocks; falls back to world.GENERIC offline."""

    def __init__(s, tok, split, L=128):
        try:
            from datasets import load_dataset
            ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
            text = "\n".join(t for t in ds["text"] if len(t.strip()) > 40)
        except Exception as e:
            print("wikitext unavailable, using built-in sentences:", e, flush=True)
            text = " ".join(world.GENERIC * 50)
        ids = tok(text[:4_000_000], add_special_tokens=False).input_ids
        s.blocks = [ids[i:i + L] for i in range(0, len(ids) - L, L)]

    def sample(s, rng, n):
        return [rng.choice(s.blocks) for _ in range(n)]


@torch.no_grad()
def read_streams(model, tok, docs, layer, bs=4):
    """docs: list of segment lists. Returns write-layer hidden H, embeddings E, mask (B,T)."""
    tmod, dev = core.tm(model), model.device
    flat = [(i, sg) for i, segs in enumerate(docs) for sg in segs]
    streams = [[] for _ in docs]
    for j in range(0, len(flat), bs):
        part = flat[j:j + bs]
        ids, am = core.pad([sg for _, sg in part], tok.pad_token_id, dev)
        hs = tmod(input_ids=ids, attention_mask=am, output_hidden_states=True).hidden_states
        both = torch.cat([hs[layer + 1], hs[0]], -1)
        for r, (i, sg) in enumerate(part):
            streams[i].append(both[r, :len(sg)])
    streams = [torch.cat(x) for x in streams]
    T = max(len(x) for x in streams)
    H = torch.zeros(len(docs), T, streams[0].shape[-1], device=dev, dtype=torch.float32)
    mask = torch.zeros(len(docs), T, device=dev)
    for i, x in enumerate(streams):
        H[i, :len(x)], mask[i, :len(x)] = x.float(), 1
    return *H.chunk(2, -1), mask


def qa_forward(model, tok, qs, prefixes=None):
    seqs, labels = core.build(tok, qs, prefixes)
    ids, am = core.pad(seqs, tok.pad_token_id, model.device)
    lab, _ = core.pad(labels, -100, model.device)
    hs = core.tm(model)(input_ids=ids, attention_mask=am).last_hidden_state[:, :-1]
    return hs, lab[:, 1:]


def kl_to(model, base_logits, hs, sel):
    lp = F.log_softmax(model.lm_head(hs[sel]).float(), -1)
    return F.kl_div(lp, base_logits, log_target=True, reduction="batchmean")


def pick(hs, k, gen):
    """k random positions per row (full-vocab KL on every token of a block does not fit a T4)."""
    B, T, d = hs.shape
    idx = torch.stack([torch.randperm(T, generator=gen)[:k] for _ in range(B)]).to(hs.device)
    return hs.gather(1, idx.unsqueeze(-1).expand(-1, -1, d)).reshape(-1, d)


@torch.no_grad()
def lm_loss(model, ids, chunk=256):
    """Mean next-token CE without materializing (B,T,V) logits."""
    hs = core.tm(model)(input_ids=ids).last_hidden_state[:, :-1].reshape(-1, model.config.get_text_config().hidden_size if hasattr(model.config, "get_text_config") else model.config.hidden_size)
    lab = ids[:, 1:].reshape(-1)
    tot = 0.0
    for i in range(0, len(lab), chunk):
        tot += F.cross_entropy(model.lm_head(hs[i:i + chunk]).float(), lab[i:i + chunk], reduction="sum").item()
    return tot / len(lab)


def block_hidden(model, blocks):
    ids = torch.tensor(blocks, device=model.device)
    return core.tm(model)(input_ids=ids).last_hidden_state


def retrieval_loss(model, g, docs, lab, sel, temp):
    """Direct supervision of the memory path (lab-notebook 2026-11-14, write collapse): at every answer position
    the raw slot readout of each read layer should be nearest to the stored value of the correct next token,
    contrasted against all tokens of the batch's docs (InfoNCE). Dense gradient into q, k, v and the write gate."""
    E = core.tm(model).embed_tokens.weight
    cand = torch.unique(torch.tensor([t for segs in docs for sg in segs for t in sg] + lab[sel].tolist(), device=lab.device))
    V = g.mem.values(E[cand])  # (C, d_out)
    tgt = torch.searchsorted(cand, lab[sel])
    tot = 0.0
    for rd in g.reads:
        r = g.mem.norm_readout(rd.last_r[:, :-1][sel])
        tot = tot + F.cross_entropy((r @ V.T) / temp, tgt)
    return tot / len(g.reads)


def fact_positions(tok, eps):
    """Per question: stream position of the KEY that stores its answer's first token (token before the value
    inside the person's own line), or -1 (hop questions / not found). Mirrors core.segments' line tokenization."""
    out = []
    for lines, qs, _ in eps:
        ids = [tok(ln + "\n", add_special_tokens=False).input_ids for ln in lines]
        off = [0]
        for x in ids:
            off.append(off[-1] + len(x))
        for q in qs:
            pos = -1
            if "line" in q:
                lid, vt = ids[q["line"]], tok(q["answer"], add_special_tokens=False).input_ids
                for j in range(1, len(lid) - len(vt) + 1):
                    if lid[j:j + len(vt)] == vt:
                        pos = off[q["line"]] + j - 1
                        break
            out.append(pos)
    return out


def addressing_loss(g, H, E, mask, own, fpos, lab, sel, temp):
    """Upper-bound probe of the read path (D14): supervise each read layer's memory query at the first answer
    token to match the memory key at the fact's position in the doc (InfoNCE over all doc positions)."""
    _, k, _ = g.mem.keys_values(H, E)
    K = g.mem.norm_key(k)  # (Bdoc, T, dq)
    first = sel & ~torch.cat([torch.zeros_like(sel[:, :1]), sel[:, :-1]], 1)
    row, col = first.nonzero(as_tuple=True)  # one per question row
    fp = torch.tensor(fpos, device=K.device)[row]
    ok = fp >= 0
    row, col, fp = row[ok], col[ok], fp[ok]
    if len(row) == 0:
        return torch.zeros((), device=K.device)
    Kq = K[own[row]]  # (N, T, dq)
    m = mask[own[row]] > 0
    tot = 0.0
    for rd in g.reads:
        qv = g.mem.norm_key(rd.last_q[:, :-1][row, col])  # (N, dq)
        logits = torch.einsum("nd,ntd->nt", qv, Kq) / temp
        tot = tot + F.cross_entropy(logits.masked_fill(~m, -1e4), fp)
    return tot / len(g.reads)


# ---------- train
def set_trainable_core(model, mode):
    """D9: targeted full (not low-rank) unfreeze of attention K/V/O and DeltaNet gates."""
    names = []
    if mode == "none":
        return names
    for n, p in model.named_parameters():
        hit = (mode == "targeted" and any(k in n for k in ("self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                                                          "linear_attn.in_proj_a", "linear_attn.in_proj_b",
                                                          "linear_attn.A_log", "linear_attn.dt_bias"))) or mode == "full"
        if hit:
            p.requires_grad_(True); names.append(n)
    return names


def train(a):
    dev = "cuda"
    out = Path(os.environ.get("BB_OUT", "runs")) / a.out
    out.mkdir(parents=True, exist_ok=True)
    tok, model = core.load(a.model, a.dtype)
    core_names = set_trainable_core(model, a.unfreeze)
    base = None
    if core_names:
        base = copy.deepcopy(model).eval().requires_grad_(False)
    cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    full = [i for i, t in enumerate(cfg.layer_types) if t == "full_attention"]
    nL = cfg.num_hidden_layers
    write_layer = a.write_layer if a.write_layer >= 0 else full[len(full) // 2 - 1]
    if a.arm == "slots":
        read_layers = [i for i in full if i >= write_layer][: a.n_read]
    else:
        read_layers = [write_layer]
    g = Graft(model, a, write_layer, read_layers).to(dev)
    print(f"arm={a.arm} write_layer={write_layer} read_layers={read_layers} graft_params={sum(p.numel() for p in g.parameters())/1e6:.2f}M core_trainable={len(core_names)}", flush=True)
    params = [{"params": g.parameters(), "lr": a.lr}]
    if core_names:
        params.append({"params": [p for p in model.parameters() if p.requires_grad], "lr": a.core_lr})
    opt = torch.optim.AdamW(params, weight_decay=0.0)
    scaler = torch.amp.GradScaler(enabled=a.dtype == "float16")
    gen_tr = Generic(tok, "train")
    rng = random.Random(a.seed)
    log = open(out / "train.log", "a")
    json.dump(vars(a) | {"write_layer": write_layer, "read_layers": read_layers}, open(out / "config.json", "w"), indent=1)
    t0, ema = time.time(), {}
    ac = torch.autocast("cuda", dtype=torch.float16, enabled=a.amp)
    for step in range(1, a.steps + 1):
        n = rng.randint(2, min(a.max_people, 4 + step // a.curr))
        eps = [world.episode(rng, n, a.q, split="train", kinds=a.kinds) for _ in range(a.batch)]
        docs = [core.segments(tok, l) for l, _, _ in eps]
        mark("start")
        with ac:
            H, E, mask = read_streams(model, tok, docs, write_layer)
        mark("read")
        if g.mem.kind == "entity":
            state = g.mem.write_docs(tok, [l for l, _, _ in eps], H, E, mask, train=True)
        else:
            state = g.mem.write(g.mem.init_state(a.batch), H, E, mask, train=True)
        l_sparse = g.mem.last_gate_mean
        mark(f"write T={H.shape[1]}")
        qs = [q for _, qq, _ in eps for q in qq]
        own = torch.tensor([i for i, (_, qq, _) in enumerate(eps) for _ in qq], device=dev)
        foreign = (own + 1) % a.batch
        with ac:
            # 1) recall with own memory
            prompts = [q["prompt"] for q in qs]
            g.load_for(state, prompts, own.tolist())
            hit_own = float(g.ctl.row_on.float().mean()) if g.ctl.row_on is not None else 1.0
            hs, lab = qa_forward(model, tok, qs)
            sel = lab != -100
            l_qa = F.cross_entropy(model.lm_head(hs[sel]).float(), lab[sel])
            use = g.usage()
            l_ret = torch.zeros((), device=dev)
            if a.lam_ret > 0 and a.arm == "slots":
                l_ret = retrieval_loss(model, g, docs, lab, sel, a.ret_temp)
            l_addr = torch.zeros((), device=dev)
            if a.lam_addr > 0 and a.arm == "slots":
                l_addr = addressing_loss(g, H, E, mask, own, fact_positions(tok, eps), lab, sel, a.ret_temp)
            mark("qa own")
            # targets from the untouched model (memory off; frozen copy if core is trained)
            g.load(None)
            ref = base or model
            with torch.no_grad():
                hb, _ = qa_forward(ref, tok, qs)
                tq = F.log_softmax(ref.lm_head(hb[sel]).float(), -1)
                blocks = gen_tr.sample(rng, a.batch)
                seed = rng.randrange(1 << 30)
                hg0 = pick(block_hidden(ref, blocks)[:, :-1], a.kl_pos, torch.Generator().manual_seed(seed))
                tg = F.log_softmax(ref.lm_head(hg0).float(), -1)
            # 2) quiet on questions about people not in memory
            g.load_for(state, prompts, foreign.tolist())
            hf, _ = qa_forward(model, tok, qs)
            l_for = kl_to(model, tq, hf, sel)
            mark("qa foreign")
            # 3) quiet on generic text with a foreign memory
            g.load_for(state, [tok.decode(b) for b in blocks], [(i + 1) % a.batch for i in range(a.batch)])
            hg = pick(block_hidden(model, blocks)[:, :-1], a.kl_pos, torch.Generator().manual_seed(seed))
            allsel = torch.ones(hg.shape[:1], dtype=torch.bool, device=dev)
            l_gen = kl_to(model, tg, hg, allsel)
            use_gen = g.usage()
            mark("generic")
            g.load(None)
            l_plain = torch.zeros((), device=dev)
            if core_names:
                hp = pick(block_hidden(model, blocks)[:, :-1], a.kl_pos, torch.Generator().manual_seed(seed))
                l_plain = kl_to(model, tg, hp, allsel)
        loss = l_qa + a.lam_ret * l_ret + a.lam_addr * l_addr + a.lam_for * l_for + a.lam_gen * (l_gen + l_plain) + a.lam_sparse * l_sparse
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(list(g.parameters()) + [p for p in model.parameters() if p.requires_grad], 1.0)
        scaler.step(opt); scaler.update()
        mark("backward+step")
        for k, v in dict(qa=l_qa.item(), ret=l_ret.item(), addr=l_addr.item(), kl_for=l_for.item(), kl_gen=l_gen.item(), kl_plain=l_plain.item(), use_own=use, use_gen=use_gen, wgate=float(l_sparse), hit=hit_own).items():
            ema[k] = v if k not in ema else 0.95 * ema[k] + 0.05 * v
        if step % 25 == 0 or step == 1:
            msg = f"step {step} n={n} " + " ".join(f"{k} {v:.3f}" for k, v in ema.items()) + f" {time.time() - t0:.0f}s mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G"
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
        if step % 250 == 0 or step == a.steps:
            torch.save({"graft": g.state_dict(), "core": {n_: p.detach().cpu() for n_, p in model.named_parameters() if p.requires_grad}}, out / "graft.pt")
        if time.time() - t0 > a.max_minutes * 60:
            print("time budget reached at step", step, flush=True)
            torch.save({"graft": g.state_dict(), "core": {n_: p.detach().cpu() for n_, p in model.named_parameters() if p.requires_grad}}, out / "graft.pt")
            break
    if a.screen:  # quick read-out for comparing write rules: storage curve + small QA eval
        if g.mem.kind != "entity":
            from .diag import storage
            st = storage(model, tok, g, eps=4)
            (out / "diag.json").write_text(json.dumps(st, indent=1))
        a.eval_people, a.eval_worlds, a.eval_eps = a.screen_people, ["v2"], 5
    evaluate(a, tok, model, g, out, base)


# ---------- eval (the phase bar, D7)
@torch.no_grad()
def answer(model, tok, qs, prefixes=None, bs=16, g=None, st=None):
    """st: memory state of ONE doc (batch 1) or None."""
    hits = []
    if prefixes:  # long doc prefixes: keep tokens per batch bounded
        bs = max(1, min(bs, 12000 // (len(prefixes[0]) + 40)))
    for i in range(0, len(qs), bs):
        if g is not None:
            part = qs[i:i + bs]
            if st is None:
                g.load(None)
            elif g.mem.kind == "entity":
                g.load_for(st, [q["prompt"] for q in part], [0] * len(part))
            else:
                g.load([w.expand(len(part), *w.shape[1:]) for w in st])
        hs, lab = qa_forward(model, tok, qs[i:i + bs], prefixes[i:i + bs] if prefixes else None)
        _, h = core.score_logits(model.lm_head, hs, lab)
        hits += h.tolist()
    return hits


@torch.no_grad()
def evaluate(a, tok, model, g, out, base=None):
    model.eval()
    hint = tok(world.FORMAT_HINT, add_special_tokens=False).input_ids
    res, samples = {}, []
    ac = torch.autocast("cuda", dtype=torch.float16, enabled=a.amp)
    for wname in a.eval_worlds:
        for n in a.eval_people:
            rng = random.Random(1000 + n)
            T = Tally()
            prev = None
            for ep in range(a.eval_eps):
                if wname == "run7":
                    lines, qs, ppl = world.episode_run7(rng, n, a.eval_q, cloze_mode=True)
                else:
                    lines, qs, ppl = world.episode(rng, n, a.eval_q, split="test", kinds=("qa", "cloze", "hop"))
                kinds = [q["kind"] for q in qs]
                segs = core.segments(tok, lines)
                with ac:
                    T.add("chance", kinds, core.majority_from_people(ppl, qs))
                    g.load(None)
                    T.add("none", kinds, answer(model, tok, qs))
                    if sum(map(len, segs)) <= 16000:
                        flat = [t for s in segs for t in s]
                        T.add("context", kinds, answer(model, tok, qs, [flat + hint] * len(qs)))
                    H, E, mask = read_streams(model, tok, [segs], g.write_layer)
                    st = write_one(g, tok, lines, H, E, mask)
                    T.add("memory", kinds, answer(model, tok, qs, g=g, st=st))
                    if prev is not None:  # foreign memory on these questions: should behave like "none"
                        T.add("foreign", kinds, answer(model, tok, qs, g=g, st=prev))
                    g.load(None)
                    if ep == 0:
                        for q in qs[:4]:
                            g.load_for(st, [q["prompt"]], [0]) if g.mem.kind == "entity" else g.load([w.expand(1, *w.shape[1:]) for w in st])
                            ids = torch.tensor([tok(q["prompt"], add_special_tokens=False).input_ids], device=model.device)
                            o = ids
                            for _ in range(8):
                                o = torch.cat([o, model(input_ids=o).logits[:, -1].argmax(-1, keepdim=True)], 1)
                            samples.append({"world": wname, "n": n, "prompt": q["prompt"], "truth": q["answer"],
                                            "memory_gen": tok.decode(o[0, ids.shape[1]:])})
                    g.load(None)
                prev = st
                print(f"[eval-progress {wname} n={n}] episode {ep + 1} done", flush=True)
            r = T.report()
            res[f"{wname}@{n}"] = r
            print(f"[eval {wname} n={n}] " + json.dumps({c: {k: v["acc"] for k, v in d.items()} for c, d in r.items()}), flush=True)
    # generic text loss: plain vs foreign memory loaded (bar: <= plain * 1.05)
    gen_te = Generic(tok, "test")
    blocks = gen_te.blocks[:64]
    rng = random.Random(3)
    lines, _, _ = world.episode(rng, 32, 1, split="test")
    with ac:
        H, E, mask = read_streams(model, tok, [core.segments(tok, lines)], g.write_layer)
        st = write_one(g, tok, lines, H, E, mask)

        def gl(state, m):
            tot = 0.0
            for i in range(0, len(blocks), 8):
                part = blocks[i:i + 8]
                if state is None:
                    g.load(None)
                elif g.mem.kind == "entity":
                    g.load_for(state, [tok.decode(b) for b in part], [0] * len(part))
                else:
                    g.load([w.expand(len(part), *w.shape[1:]) for w in state])
                tot += lm_loss(m, torch.tensor(part, device=model.device))
            g.load(None)
            return tot / (len(blocks) / 8)
        res["generic_loss"] = {"plain": gl(None, model), "foreign_memory": gl(st, model)}
        if base is not None:
            res["generic_loss"]["original_core"] = gl(None, base)
    res["bar"] = bar(res)
    print("generic", res["generic_loss"], "\nBAR", json.dumps(res["bar"]), flush=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    (out / "samples.json").write_text(json.dumps(samples, indent=1))


def write_one(g, tok, lines, H, E, mask):
    if g.mem.kind == "entity":
        return g.mem.write_docs(tok, [lines], H, E, mask, train=False)
    return g.mem.write(g.mem.init_state(1), H, E, mask, train=False)


def bar(res):
    """D7: memory/context >= 0.5 @32 and >= 0.25 @128 for cloze AND qa; generic loss <= plain*1.05."""
    b = {}
    for n, need in ((32, 0.5), (128, 0.25)):
        r = res.get(f"v2@{n}")
        if not r or "context" not in r:
            continue
        for k in ("cloze", "qa", "hop"):
            m, c = r["memory"][k]["acc"], r["context"][k]["acc"]
            b[f"{k}@{n}"] = {"ratio": round(m / c, 3) if c else None, "need": need, "pass": bool(c and m / c >= need)}
    gl = res["generic_loss"]
    ref = gl.get("original_core", gl["plain"])
    b["generic"] = {"ratio": round(gl["foreign_memory"] / ref, 3), "pass": gl["foreign_memory"] <= ref * 1.05}
    need = [f"{k}@{n}" for k in ("cloze", "qa") for n in (32, 128)]
    b["PHASE_PASS"] = all(k in b for k in need) and all(v["pass"] for k, v in b.items() if not k.startswith("hop"))
    return b


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["slots", "gate"], default="slots")
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
    ap.add_argument("--dtype", default="float16", help="core weight dtype; fp16 matches fp32 loss on Qwen3.5-0.8B (probe)")
    ap.add_argument("--amp", action="store_true", help="fp16 autocast (only useful with fp32 weights; costs memory)")
    ap.add_argument("--unfreeze", choices=["none", "targeted", "full"], default="none")
    ap.add_argument("--core-lr", type=float, default=1e-5)
    ap.add_argument("--write-layer", type=int, default=-1)
    ap.add_argument("--n-read", type=int, default=3)
    ap.add_argument("--mem", choices=["mlp", "delta", "entity"], default="mlp")
    ap.add_argument("--inner-steps", type=int, default=1)
    ap.add_argument("--momentum", type=float, default=0.0)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--d-k", type=int, default=512)
    ap.add_argument("--d-v", type=int, default=256)
    ap.add_argument("--lam-sparse", type=float, default=0.0, help="penalty on mean write gate (fewer filler writes)")
    ap.add_argument("--lam-ret", type=float, default=0.0, help="weight of the direct memory-retrieval InfoNCE loss (slots arm)")
    ap.add_argument("--lam-addr", type=float, default=0.0, help="weight of the supervised addressing loss (upper-bound probe, D14)")
    ap.add_argument("--ret-temp", type=float, default=0.05)
    ap.add_argument("--beta-bias", type=float, default=-1.0, help="delta memory: init bias of the per-head write strength")
    ap.add_argument("--screen-people", type=int, nargs="+", default=[8, 32])
    ap.add_argument("--screen", action="store_true", help="after training run the storage diagnostic + a small QA eval instead of the full eval")
    ap.add_argument("--d-mem", type=int, default=256)
    ap.add_argument("--d-hid", type=int, default=1024)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--max-minutes", type=float, default=600)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--q", type=int, default=8)
    ap.add_argument("--kinds", nargs="+", default=["qa", "cloze", "qa", "cloze", "hop"])
    ap.add_argument("--max-people", type=int, default=48)
    ap.add_argument("--curr", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lam-gen", type=float, default=1.0)
    ap.add_argument("--kl-pos", type=int, default=24)
    ap.add_argument("--lam-for", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-people", type=int, nargs="+", default=[8, 32, 128])
    ap.add_argument("--eval-worlds", nargs="+", default=["v2", "run7"])
    ap.add_argument("--eval-eps", type=int, default=20)
    ap.add_argument("--eval-q", type=int, default=75)
    ap.add_argument("--out", default="arm")
    train(ap.parse_args())
