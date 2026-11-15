"""Storage diagnostic: is the outer memory's WRITE the bottleneck?

For a trained graft, write a doc of n people, then query the memory with the exact write keys and check
whether recall(S, k_t) is nearest (cosine) to the projected embedding of the true next token, among
(a) all vocab tokens, (b) tokens present in the doc. Reported separately for answer tokens (first token
of each fact value) and all tokens. Also reports the learned write-gate strength on answer vs other tokens.
If self-retrieval is high but QA recall is low, the read/query path is the problem; if self-retrieval
itself collapses with n, storage capacity is.

  python -m bb2.diag --graft configs/grafts/slots08b.pt --arm slots
"""
import argparse, json, os, random
from pathlib import Path
import torch, torch.nn.functional as F

from . import world, core
from .train import Graft, read_streams


@torch.no_grad()
def main(a):
    out = Path(os.environ.get("BB_OUT", "runs")) / a.out
    out.mkdir(parents=True, exist_ok=True)
    tok, model = core.load(a.model, "float16")
    cfg = model.config.get_text_config()
    full = [i for i, t in enumerate(cfg.layer_types) if t == "full_attention"]
    ck = torch.load(a.graft, map_location="cuda")
    wl = full[len(full) // 2 - 1]
    rl = [i for i in full if i >= wl][:3] if a.arm == "slots" else [wl]
    g = Graft(model, a.arm, wl, rl).cuda()
    g.load_state_dict(ck["graft"]); g.eval()
    mem = g.mem
    E = core.tm(model).embed_tokens.weight.float()
    V = F.normalize(mem.v(E), dim=-1)  # (vocab, d_mem) projected value of every token
    res = {}
    for n in a.people:
        rng = random.Random(500 + n)
        agg = {k: [0, 0] for k in ("ans_vocab", "ans_doc", "all_vocab", "all_doc")}
        gate_ans, gate_oth = [], []
        for _ in range(a.eps):
            lines, _, ppl = world.episode(rng, n, 1, split="test", multihop=False, distract=0.0)
            segs = core.segments(tok, lines)
            ids = torch.tensor([t for s in segs for t in s], device="cuda")
            H, Em, mask = read_streams(model, tok, [segs], wl)
            st = mem.write(mem.init_state(1), H, Em, mask, train=False)
            h = mem.norm_w(H.float())
            k = F.normalize(mem.k(h), dim=-1)[0]  # (T, d_mem)
            r = F.normalize(mem.recall([w for w in st], k[None])[0], dim=-1)
            gate = torch.sigmoid(mem.wgate(h)).squeeze(-1)[0]
            tgt = ids[1:]; r = r[:-1]; gate = gate[:-1]
            # answer positions: next token is the first token of a fact value
            ans = torch.zeros(len(tgt), dtype=torch.bool, device="cuda")
            text_ids = ids.tolist()
            for p in ppl:
                for rel in world.REL:
                    vt = tok(" " + p[rel], add_special_tokens=False).input_ids
                    for j in range(len(text_ids) - len(vt) + 1):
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
            "tokens": agg["all_vocab"][1] // a.eps}
        print(n, res[n], flush=True)
    (out / "diag.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
    ap.add_argument("--graft", required=True)
    ap.add_argument("--arm", default="slots")
    ap.add_argument("--people", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128])
    ap.add_argument("--eps", type=int, default=5)
    ap.add_argument("--out", default="diag")
    main(ap.parse_args())
