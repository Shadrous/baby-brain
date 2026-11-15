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


def main(a):
    from .train import Graft
    out = Path(os.environ.get("BB_OUT", "runs")) / a.out
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.load(open(Path(a.run_dir) / "config.json"))
    defaults = dict(mem="mlp", d_mem=256, d_hid=1024, chunk=16, inner_steps=1, momentum=0.0, heads=4, d_k=512, d_v=256)
    args = SimpleNamespace(**(defaults | cfg))
    tok, model = core.load(cfg.get("model", a.model), "float16")
    g = Graft(model, args, cfg["write_layer"], cfg["read_layers"]).to(model.device)
    g.load_state_dict(torch.load(Path(a.run_dir) / "graft.pt", map_location=model.device)["graft"])
    g.eval()
    res = storage(model, tok, g, a.people, a.eps)
    (out / "diag.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--people", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128])
    ap.add_argument("--eps", type=int, default=5)
    ap.add_argument("--out", default="diag")
    main(ap.parse_args())
