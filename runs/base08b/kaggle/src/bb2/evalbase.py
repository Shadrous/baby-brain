"""Step 1/2 evaluation: floor (no memory), ceiling (doc in context), chance (majority value),
and the native-DeltaNet-state baseline (doc read, only linear-attention state kept).

  python -m bb2.evalbase --model Qwen/Qwen3.5-0.8B-Base --people 8 32 128 --eps 25 --out base_08b
"""
import argparse, json, os, random, time
from pathlib import Path
import torch

from . import world, core, native
from .stats import Tally


def run(a):
    out = Path(os.environ.get("BB_OUT", "runs")) / a.out
    out.mkdir(parents=True, exist_ok=True)
    tok, model = core.load(a.model, a.dtype)
    hint = tok(world.FORMAT_HINT, add_special_tokens=False).input_ids
    res, samples = {"model": a.model, "dtype": a.dtype, "args": vars(a)}, []
    for wname in a.worlds:
        for n in a.people:
            rng = random.Random(1000 + n)
            T = Tally()
            t0 = time.time()
            for ep in range(a.eps):
                if wname == "run7":
                    lines, qs, ppl = world.episode_run7(rng, n, a.q, cloze_mode=True)
                    lines2, qs2, _ = lines, [], ppl
                else:
                    lines, qs, ppl = world.episode(rng, n, a.q, split="test", kinds=("qa", "cloze", "hop"))
                kinds = [q["kind"] for q in qs]
                segs = core.segments(tok, lines)
                flat = [t for s in segs for t in s]
                T.add("chance", kinds, core.majority_from_people(ppl, qs))
                T.add("none", kinds, answer(model, tok, qs, None))
                T.add("context", kinds, answer(model, tok, qs, [flat + hint] * len(qs)))
                for mode in a.native:
                    hits, gen = native.answer(model, tok, segs, qs, mode=mode, hint=hint)
                    T.add(f"native_{mode}", kinds, hits)
                    if ep == 0 and gen:
                        samples.append({"world": wname, "n": n, "mode": mode, **gen})
            r = T.report()
            res[f"{wname}@{n}"] = r
            brief = {c: {k: v["acc"] for k, v in d.items()} for c, d in r.items()}
            print(f"[{wname} n={n}] {time.time() - t0:.0f}s {json.dumps(brief)}", flush=True)
            (out / "results.json").write_text(json.dumps(res, indent=1))
    res["generic_loss"] = native.generic_loss(model, tok, a.native, hint)
    print("generic", res["generic_loss"], flush=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    (out / "samples.json").write_text(json.dumps(samples, indent=1))


@torch.no_grad()
def answer(model, tok, qs, prefixes, bs=16):
    hits = []
    if prefixes:  # long doc prefixes: keep tokens per batch bounded
        bs = max(1, min(bs, 12000 // (len(prefixes[0]) + 40)))
    for i in range(0, len(qs), bs):
        part = qs[i:i + bs]
        seqs, labels = core.build(tok, part, prefixes[i:i + bs] if prefixes else None)
        ids, am = core.pad(seqs, tok.pad_token_id, model.device)
        lab, _ = core.pad(labels, -100, model.device)
        hs = core.tm(model)(input_ids=ids, attention_mask=am).last_hidden_state[:, :-1]
        _, h = core.score_logits(model.lm_head, hs, lab[:, 1:])
        hits += h.tolist()
    return hits


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--people", type=int, nargs="+", default=[8, 32, 128])
    ap.add_argument("--worlds", nargs="+", default=["v2", "run7"])
    ap.add_argument("--native", nargs="*", default=["whole", "seg"])
    ap.add_argument("--eps", type=int, default=25)
    ap.add_argument("--q", type=int, default=30)
    ap.add_argument("--out", default="base")
    run(ap.parse_args())
