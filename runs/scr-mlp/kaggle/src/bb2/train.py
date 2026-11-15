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
    mem, state = None, None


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

    def load(s, state):
        s.ctl.state = state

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
        state = g.mem.write(g.mem.init_state(a.batch), H, E, mask, train=True)
        l_sparse = g.mem.last_gate_mean
        mark(f"write T={H.shape[1]}")
        qs = [q for _, qq, _ in eps for q in qq]
        own = torch.tensor([i for i, (_, qq, _) in enumerate(eps) for _ in qq], device=dev)
        foreign = (own + 1) % a.batch
        with ac:
            # 1) recall with own memory
            g.load([w[own] for w in state])
            hs, lab = qa_forward(model, tok, qs)
            sel = lab != -100
            l_qa = F.cross_entropy(model.lm_head(hs[sel]).float(), lab[sel])
            use = g.usage()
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
            g.load([w[foreign] for w in state])
            hf, _ = qa_forward(model, tok, qs)
            l_for = kl_to(model, tq, hf, sel)
            mark("qa foreign")
            # 3) quiet on generic text with a foreign memory
            g.load([w[(torch.arange(a.batch, device=dev) + 1) % a.batch] for w in state])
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
        loss = l_qa + a.lam_for * l_for + a.lam_gen * (l_gen + l_plain) + a.lam_sparse * l_sparse
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(list(g.parameters()) + [p for p in model.parameters() if p.requires_grad], 1.0)
        scaler.step(opt); scaler.update()
        mark("backward+step")
        for k, v in dict(qa=l_qa.item(), kl_for=l_for.item(), kl_gen=l_gen.item(), kl_plain=l_plain.item(), use_own=use, use_gen=use_gen, wgate=l_sparse.item()).items():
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
        from .diag import storage
        st = storage(model, tok, g, eps=4)
        (out / "diag.json").write_text(json.dumps(st, indent=1))
        a.eval_people, a.eval_worlds, a.eval_eps = [8, 32], ["v2"], 5
    evaluate(a, tok, model, g, out, base)


# ---------- eval (the phase bar, D7)
@torch.no_grad()
def answer(model, tok, qs, prefixes=None, bs=16, g=None, st=None):
    """st: memory state with batch 1 (expanded per mini-batch) or None."""
    hits = []
    if prefixes:  # long doc prefixes: keep tokens per batch bounded
        bs = max(1, min(bs, 12000 // (len(prefixes[0]) + 40)))
    for i in range(0, len(qs), bs):
        if g is not None:
            g.load(None if st is None else [w.expand(len(qs[i:i + bs]), *w.shape[1:]) for w in st])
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
                    st = g.mem.write(g.mem.init_state(1), H, E, mask, train=False)
                    T.add("memory", kinds, answer(model, tok, qs, g=g, st=st))
                    if prev is not None:  # foreign memory on these questions: should behave like "none"
                        T.add("foreign", kinds, answer(model, tok, qs, g=g, st=prev))
                    g.load(None)
                    if ep == 0:
                        g.load([w.expand(1, *w.shape[1:]) for w in st])
                        for q in qs[:4]:
                            ids = torch.tensor([tok(q["prompt"], add_special_tokens=False).input_ids], device=model.device)
                            o = ids
                            for _ in range(8):
                                o = torch.cat([o, model(input_ids=o).logits[:, -1].argmax(-1, keepdim=True)], 1)
                            samples.append({"world": wname, "n": n, "prompt": q["prompt"], "truth": q["answer"],
                                            "memory_gen": tok.decode(o[0, ids.shape[1]:])})
                    g.load(None)
                prev = st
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
        st = g.mem.write(g.mem.init_state(1), H, E, mask, train=False)

        def gl(state, m):
            g.load(None if state is None else [w.expand(8, *w.shape[1:]) for w in state])
            tot = 0.0
            for i in range(0, len(blocks), 8):
                tot += lm_loss(m, torch.tensor(blocks[i:i + 8], device=model.device))
            g.load(None)
            return tot / (len(blocks) / 8)
        res["generic_loss"] = {"plain": gl(None, model), "foreign_memory": gl(st, model)}
        if base is not None:
            res["generic_loss"]["original_core"] = gl(None, base)
    res["bar"] = bar(res)
    print("generic", res["generic_loss"], "\nBAR", json.dumps(res["bar"]), flush=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    (out / "samples.json").write_text(json.dumps(samples, indent=1))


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
    ap.add_argument("--mem", choices=["mlp", "delta"], default="mlp")
    ap.add_argument("--inner-steps", type=int, default=1)
    ap.add_argument("--momentum", type=float, default=0.0)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--d-k", type=int, default=512)
    ap.add_argument("--d-v", type=int, default=256)
    ap.add_argument("--lam-sparse", type=float, default=0.0, help="penalty on mean write gate (fewer filler writes)")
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
