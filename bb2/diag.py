"""Storage diagnostic: is the outer memory's WRITE the bottleneck?

For a trained graft, write a doc of n people, then query the memory with the exact write keys and check
whether recall(S, k_t) is nearest (cosine) to the projected value of the true next token, among
(a) all vocab tokens, (b) tokens present in the doc. Reported for answer tokens (first token of each fact
value) and all tokens, plus the learned write-gate strength on answer vs other tokens.
High self-retrieval with low QA recall => read/query path is the problem; self-retrieval collapsing with
n => storage capacity is.

  python -m bb2.diag --run-dir runs/slots08b      (needs config.json + graft.pt from bb2.train)
"""
import argparse, json, os, random
from pathlib import Path
from types import SimpleNamespace
import torch, torch.nn.functional as F

from . import world, core


@torch.no_grad()
def storage(model, tok, g, people=(1, 2, 4, 8, 16, 32, 64, 128), eps=5):
    from .train import read_streams
    mem, wl = g.mem, g.write_layer
    E = core.tm(model).embed_tokens.weight.float()
    V = F.normalize(mem.v(E), dim=-1)
    res = {}
    for n in people:
        rng = random.Random(500 + n)
        agg = {k: [0, 0] for k in ("ans_vocab", "ans_doc", "all_vocab", "all_doc")}
        gate_ans, gate_oth = [], []
        for _ in range(eps):
            lines, _, ppl = world.episode(rng, n, 1, split="test", multihop=False, distract=0.0)
            segs = core.segments(tok, lines)
            ids = torch.tensor([t for s in segs for t in s], device=model.device)
            H, Em, mask = read_streams(model, tok, [segs], wl)
            st = mem.write(mem.init_state(1), H, Em, mask, train=False)
            h, k, _ = mem.keys_values(H, Em)
            r = F.normalize(mem.recall(st, k)[0], dim=-1)[:-1]
            gate = mem.gate_values(h)[0][:-1]
            tgt = ids[1:]
            ans = torch.zeros(len(tgt), dtype=torch.bool, device=model.device)
            text_ids = ids.tolist()
            for p in ppl:
                for rel in world.REL:
                    vt = tok(" " + p[rel], add_special_tokens=False).input_ids
                    for j in range(1, len(text_ids) - len(vt) + 1):
                        if text_ids[j:j + len(vt)] == vt:
                            ans[j - 1] = True
            doc_vocab = torch.unique(ids)
            pred_vocab = torch.cat([(r[i:i + 256] @ V.T).argmax(-1) for i in range(0, len(r), 256)])
            pred_doc = doc_vocab[(r @ V[doc_vocab].T).argmax(-1)]
            for name, pred in (("vocab", pred_vocab), ("doc", pred_doc)):
                hit = pred == tgt
                agg[f"ans_{name}"][0] += hit[ans].sum().item(); agg[f"ans_{name}"][1] += ans.sum().item()
                agg[f"all_{name}"][0] += hit.sum().item(); agg[f"all_{name}"][1] += len(hit)
            gate_ans.append(gate[ans].mean().item()); gate_oth.append(gate[~ans].mean().item())
        res[n] = {k: round(v[0] / max(v[1], 1), 4) for k, v in agg.items()} | {
            "gate_answer": round(sum(gate_ans) / len(gate_ans), 4), "gate_other": round(sum(gate_oth) / len(gate_oth), 4),
            "tokens": agg["all_vocab"][1] // eps}
        print(f"[storage n={n}]", res[n], flush=True)
    return res


@torch.no_grad()
def retrieval(model, tok, g, people=(8, 32), eps=4, q=40):
    """Where does the memory path break? On test episodes, at answer positions in the QUESTION, report
    (a) top-1 of each read layer's raw readout among doc tokens (memory retrieval), split into FIRST answer token
        (needs the fact) vs LATER answer tokens (often predictable from the answer prefix), with own vs foreign memory;
    (b) LM token accuracy at the same positions with own memory / foreign memory / no memory.
    (a) high & own>>foreign but (b) own~none => the read-out reaches the slot but the LM does not use it."""
    from .train import read_streams, qa_forward
    E = core.tm(model).embed_tokens.weight
    res = {}
    for n in people:
        rng = random.Random(900 + n)
        eps_data = [world.episode(rng, n, q, split="test", kinds=("qa", "cloze")) for _ in range(eps + 1)]
        states = []
        for lines, _, _ in eps_data:
            segs = core.segments(tok, lines)
            H, Em, mask = read_streams(model, tok, [segs], g.write_layer)
            states.append((g.mem.write(g.mem.init_state(1), H, Em, mask, train=False), segs))
        agg = {}
        def add(key, hit):
            a = agg.setdefault(key, [0, 0]); a[0] += hit.sum().item(); a[1] += hit.numel()
        for e in range(eps):
            (st, segs), (fst, _) = states[e], states[e + 1]
            qs = eps_data[e][1]
            doc = torch.tensor([t for sg in segs for t in sg], device=model.device)
            for i in range(0, len(qs), 16):
                part = qs[i:i + 16]
                outs = {}
                for cond, s_ in (("own", st), ("foreign", fst), ("none", None)):
                    g.load(None if s_ is None else [w.expand(len(part), *w.shape[1:]) for w in s_])
                    hs, lab = qa_forward(model, tok, part)
                    sel = lab != -100
                    first = sel & ~torch.cat([torch.zeros_like(sel[:, :1]), sel[:, :-1]], 1)
                    later = sel & ~first
                    pred = model.lm_head(hs[sel]).argmax(-1)
                    tok_hit = torch.zeros_like(sel); tok_hit[sel] = pred == lab[sel]
                    add(f"lm_first_{cond}", tok_hit[first]); add(f"lm_later_{cond}", tok_hit[later])
                    if s_ is not None and g.arm == "slots":
                        cand = torch.unique(torch.cat([doc, lab[sel]]))
                        V = g.mem.values(E[cand])
                        for li, rd in enumerate(g.reads):
                            r = g.mem.norm_readout(rd.last_r[:, :-1].float())
                            top = cand[(r @ V.T).argmax(-1)]
                            hit = top == lab
                            add(f"ret_first_{cond}_L{li}", hit[first]); add(f"ret_later_{cond}_L{li}", hit[later])
                        sh = torch.stack([rd.last_share[:, :, :-1].mean(1) for rd in g.reads]).mean(0)  # (B,T)
                        add(f"share_first_{cond}_x1000", (sh[first] * 1000).round())
                g.load(None)
        res[n] = {k: round(v[0] / max(v[1], 1), 4) for k, v in agg.items()}
        print(f"[retrieval n={n}]", json.dumps(res[n]), flush=True)
    return res


def main(a):
    from .train import Graft
    out = Path(os.environ.get("BB_OUT", "runs")) / a.out
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.load(open(Path(a.run_dir) / "config.json"))
    defaults = dict(beta_bias=-1.0, lam_ret=0.0, mem="mlp", d_mem=256, d_hid=1024, chunk=16, inner_steps=1, momentum=0.0, heads=4, d_k=512, d_v=256)
    args = SimpleNamespace(**(defaults | cfg))
    tok, model = core.load(cfg.get("model", a.model), "float16")
    g = Graft(model, args, cfg["write_layer"], cfg["read_layers"]).to(model.device)
    g.load_state_dict(torch.load(Path(a.run_dir) / "graft.pt", map_location=model.device)["graft"])
    g.eval()
    if a.retrieval:
        res = retrieval(model, tok, g, eps=a.eps)
        (out / "retrieval.json").write_text(json.dumps(res, indent=1))
    else:
        res = storage(model, tok, g, a.people, a.eps)
        (out / "diag.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--people", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128])
    ap.add_argument("--eps", type=int, default=5)
    ap.add_argument("--out", default="diag")
    ap.add_argument("--retrieval", action="store_true", help="run the read-path probe instead of the storage curve")
    main(ap.parse_args())
