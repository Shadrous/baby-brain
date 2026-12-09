"""Re-run only the 28 budget-capped queries from Phase 1 (1024-cap) at max_new_tokens=2048.

Uses the exact same model (Qwen/Qwen3.5-4B), manuals, prompts, greedy decoding, and
strict token-ID </think> scorer from v3/phase1.py, then merges with the 52 already-finished
greedy completions to report exact 2048-cap aggregate + per-manual-pair Gate 1 metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .phase1 import (
    EXPECTED_DEV_SHA256,
    build_prompt,
    generate_batch,
    resolve_think_end_token_id,
)


def identify_capped(preds: List[Dict[str, Any]], cap: int = 1024) -> List[Tuple[int, str]]:
    capped: List[Tuple[int, str]] = []
    for idx, r in enumerate(preds):
        for tag in ("a", "b"):
            if (not r[f"think_closed_{tag}"]) or r[f"out_tokens_{tag}"] >= cap:
                capped.append((idx, tag))
    return capped


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", type=str, default="runs/v3/bench_dev.json")
    parser.add_argument(
        "--prev-preds",
        type=str,
        default="runs/v3/phase1/Qwen__Qwen3.5-4B__think_1024/in_context_preds.json",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="runs/v3/phase1/Qwen__Qwen3.5-4B__think_2048_rerun",
    )
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    raw = Path(args.bench).read_text()
    sha = hashlib.sha256(raw.encode()).hexdigest()
    assert sha == EXPECTED_DEV_SHA256, f"bench_dev.json SHA mismatch: {sha}"
    bench = json.loads(raw)

    prev_preds: List[Dict[str, Any]] = json.loads(Path(args.prev_preds).read_text())
    capped = identify_capped(prev_preds, cap=1024)
    print(f"Identified {len(capped)} budget-capped single queries (cap=1024).", flush=True)

    # Map pair_id -> pair dict for exact manual lookup
    pair_by_id = {p["pair_id"]: p for p in bench["pairs"]}
    query_by_id = {
        q["id"]: q for p in bench["pairs"] for q in p["queries"]
    }

    if args.dry_run:
        for idx, tag in capped[:5]:
            r = prev_preds[idx]
            print(f"  sample: {r['query_id']}_{tag.upper()} (prev tok={r[f'out_tokens_{tag}']}, closed={r[f'think_closed_{tag}']})")
        print("DRY RUN PASSED.")
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Loading {args.model} (max_new_tokens={args.max_new_tokens}, batch_size={args.batch_size}) ===", flush=True)
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    think_end_id = resolve_think_end_token_id(tokenizer)
    print(f"Tokenizer </think> token_id={think_end_id}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    print(f"Loaded {args.model} in {time.perf_counter()-t0:.1f}s (device={model.device})", flush=True)

    # Build prompts for the 28 capped queries
    prompts: List[str] = []
    for idx, tag in capped:
        r = prev_preds[idx]
        p = pair_by_id[r["pair_id"]]
        q = query_by_id[r["query_id"]]
        manual = p[f"manual_{tag}"]
        prompts.append(build_prompt(tokenizer, manual, q["prompt"], enable_thinking=True))

    # Deep copy prev_preds for merging
    merged: List[Dict[str, Any]] = json.loads(json.dumps(prev_preds))
    rerun_records: List[Dict[str, Any]] = []

    rec_hits = 0
    rec_closed = 0
    rec_exhausted = 0

    for b0 in range(0, len(prompts), args.batch_size):
        chunk_prompts = prompts[b0 : b0 + args.batch_size]
        chunk_meta = capped[b0 : b0 + args.batch_size]
        outputs = generate_batch(
            model=model,
            tokenizer=tokenizer,
            prompts=chunk_prompts,
            max_new_tokens=args.max_new_tokens,
            enable_thinking=True,
            think_end_id=think_end_id,
        )
        for (idx, tag), (res, dt_ms, in_tok) in zip(chunk_meta, outputs):
            r = merged[idx]
            gold = r[f"ans_{tag}"]
            ok_s = res["strict"] == gold
            ok_e = res["extracted"] == gold
            rec_hits += int(ok_s)
            rec_closed += int(res["think_closed"])
            rec_exhausted += int(res["budget_exhausted"])

            # Update merged record for side `tag`
            r[f"final_{tag}"] = res["final_text"]
            r[f"strict_{tag}"] = res["strict"]
            r[f"extracted_{tag}"] = res["extracted"]
            r[f"think_closed_{tag}"] = res["think_closed"]
            r[f"budget_exhausted_{tag}"] = res["budget_exhausted"]
            r[f"ok_{tag}_strict"] = ok_s
            r[f"ok_{tag}_extracted"] = ok_e
            r[f"latency_{tag}_ms"] = round(dt_ms, 2)
            r[f"in_tokens_{tag}"] = in_tok
            r[f"out_tokens_{tag}"] = res["out_tokens"]
            r[f"think_tokens_{tag}"] = res["think_tokens"]
            r[f"answer_tokens_{tag}"] = res["answer_tokens"]
            r[f"raw_{tag}"] = res["raw_output"]
            r["pair_ok_strict"] = bool(r["ok_a_strict"] and r["ok_b_strict"])
            r["pair_ok_extracted"] = bool(r["ok_a_extracted"] and r["ok_b_extracted"])

            rerun_records.append({
                "pair_id": r["pair_id"],
                "query_id": r["query_id"],
                "side": tag.upper(),
                "gold": gold,
                "final_text": res["final_text"],
                "strict": res["strict"],
                "extracted": res["extracted"],
                "ok_strict": ok_s,
                "think_closed": res["think_closed"],
                "budget_exhausted": res["budget_exhausted"],
                "out_tokens": res["out_tokens"],
                "think_tokens": res["think_tokens"],
                "answer_tokens": res["answer_tokens"],
                "latency_ms": round(dt_ms, 2),
                "raw_output": res["raw_output"],
            })

        done = min(b0 + args.batch_size, len(prompts))
        print(
            f"  [RERUN 2048] {done}/{len(prompts)} | recovered_strict={rec_hits}/{done} "
            f"closed={rec_closed}/{done} still_exhausted={rec_exhausted}/{done}",
            flush=True,
        )
        (out_dir / "rerun_28_preds.json").write_text(json.dumps(rerun_records, indent=2))

    # Compute merged 80-query / 40-pair summary + per-manual-pair breakdown
    n_pairs = len(merged)
    n_singles = 2 * n_pairs
    pair_hits_s = sum(1 for r in merged if r["pair_ok_strict"])
    pair_hits_e = sum(1 for r in merged if r["pair_ok_extracted"])
    single_hits_s = sum(int(r["ok_a_strict"]) + int(r["ok_b_strict"]) for r in merged)
    single_hits_e = sum(int(r["ok_a_extracted"]) + int(r["ok_b_extracted"]) for r in merged)
    still_exh = sum(int(r["budget_exhausted_a"]) + int(r["budget_exhausted_b"]) for r in merged)
    still_unclosed = sum(int(not r["think_closed_a"]) + int(not r["think_closed_b"]) for r in merged)
    same_ab = sum(1 for r in merged if r["strict_a"] == r["strict_b"])
    opp_hits = sum(
        int(r["strict_a"] == r["ans_b"]) + int(r["strict_b"] == r["ans_a"])
        for r in merged
    )
    all_out_toks = [r[f"out_tokens_{t}"] for r in merged for t in ("a", "b")]
    all_think_toks = [r[f"think_tokens_{t}"] for r in merged for t in ("a", "b")]
    all_ans_toks = [r[f"answer_tokens_{t}"] for r in merged for t in ("a", "b")]

    by_mp = []
    for p in bench["pairs"]:
        pid = p["pair_id"]
        rows = [r for r in merged if r["pair_id"] == pid]
        mp_toks = [r[f"out_tokens_{t}"] for r in rows for t in ("a", "b")]
        by_mp.append({
            "pair_id": pid,
            "tool": p["tool"],
            "flipped_axes": p["flipped_axes"],
            "pair_hits_strict": sum(1 for r in rows if r["pair_ok_strict"]),
            "pair_total": len(rows),
            "single_hits_strict": sum(int(r["ok_a_strict"]) + int(r["ok_b_strict"]) for r in rows),
            "single_total": 2 * len(rows),
            "budget_exhausted": sum(int(r["budget_exhausted_a"]) + int(r["budget_exhausted_b"]) for r in rows),
            "mean_out_tokens": round(sum(mp_toks) / len(mp_toks), 1),
        })

    summary = {
        "model_id": args.model,
        "max_new_tokens": args.max_new_tokens,
        "rerun_subset": {
            "n_rerun": len(capped),
            "recovered_strict": rec_hits,
            "recovered_rate": round(rec_hits / len(capped), 4),
            "closed_within_2048": rec_closed,
            "still_exhausted_2048": rec_exhausted,
        },
        "merged_2048": {
            "pair_hits_strict": pair_hits_s,
            "pair_total": n_pairs,
            "pair_acc_strict": round(pair_hits_s / n_pairs, 4),
            "single_hits_strict": single_hits_s,
            "single_total": n_singles,
            "single_acc_strict": round(single_hits_s / n_singles, 4),
            "pair_acc_extracted": round(pair_hits_e / n_pairs, 4),
            "single_acc_extracted": round(single_hits_e / n_singles, 4),
            "same_ab_count": same_ab,
            "opposite_manual_hits": opp_hits,
            "budget_exhausted_count": still_exh,
            "unclosed_think_count": still_unclosed,
            "mean_out_tokens": round(sum(all_out_toks) / len(all_out_toks), 1),
            "max_out_tokens": max(all_out_toks),
            "mean_think_tokens": round(sum(all_think_toks) / len(all_think_toks), 1),
            "mean_answer_tokens": round(sum(all_ans_toks) / len(all_ans_toks), 1),
            "gate1_pass_strict": bool((pair_hits_s / n_pairs) >= 0.70 and (single_hits_s / n_singles) >= 0.80),
        },
        "by_manual_pair": by_mp,
    }

    (out_dir / "in_context_preds_merged_2048.json").write_text(json.dumps(merged, indent=2))
    (out_dir / "summary_merged_2048.json").write_text(json.dumps(summary, indent=2))
    print("\n=== SUMMARY MERGED 2048 ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("PHASE1_DONE", flush=True)


if __name__ == "__main__":
    main()
