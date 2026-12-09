"""Phase 2a & 2b — Uncompressed Saved Box Verification & Hybrid State Ablation (dev/pairs).

Supports running one or more ablations (`full`, `kv_only`, `deltanet_only`) over the exact
same 20 disk-saved dev boxes (discarding raw manual text before querying), batched across
both A and B sides of each manual pair (`batch_size=8`) with dynamic active-batch compaction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .box import generate_from_box_batch, generate_from_boxes_batch, load_box, prefill_and_save_box
from .phase1 import (
    EXPECTED_DEV_SHA256,
    build_prompt,
    resolve_think_end_token_id,
    split_thinking_and_answer,
)

SEP = "\n\n---\n\n"


def split_prefix_suffix(
    tokenizer: Any,
    manual: str,
    query_prompt: str,
    enable_thinking: bool = True,
) -> tuple[str, str, str]:
    full_text = build_prompt(tokenizer, manual, query_prompt, enable_thinking=enable_thinking)
    assert SEP in full_text, "Manual separator not found in prompt"
    idx = full_text.index(SEP) + len(SEP)
    return full_text[:idx], full_text[idx:], full_text


@torch.inference_mode()
def run_startup_parity_checks(
    model: Any,
    tokenizer: Any,
    bench: Dict[str, Any],
    tmp_box_path: Path,
) -> Dict[str, Any]:
    p0 = bench["pairs"][0]
    q0 = p0["queries"][0]
    q1 = p0["queries"][1]
    pref_txt, suff0_txt, full0_txt = split_prefix_suffix(tokenizer, p0["manual_a"], q0["prompt"], True)
    pref1_txt, suff1_txt, _ = split_prefix_suffix(tokenizer, p0["manual_a"], q1["prompt"], True)
    assert pref_txt == pref1_txt, "Prefix must be identical across queries of the same manual!"

    full_ids = tokenizer(full0_txt, return_tensors="pt")["input_ids"].to(model.device)
    pref_ids = tokenizer(pref_txt, return_tensors="pt")["input_ids"].to(model.device)
    suff0_ids = tokenizer(suff0_txt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
    exact_tok = torch.equal(full_ids, torch.cat([pref_ids, suff0_ids], dim=1))
    assert exact_tok, "Token boundary mismatch between full_ids and pref_ids + suff_ids!"

    out_full = model(input_ids=full_ids, use_cache=True)
    out_pref = model(input_ids=pref_ids, use_cache=True)
    pref_len, suff_len = pref_ids.shape[1], suff0_ids.shape[1]
    am = torch.ones((1, pref_len + suff_len), dtype=torch.long, device=model.device)
    cp = torch.arange(pref_len, pref_len + suff_len, device=model.device)
    out_mem = model(input_ids=suff0_ids, attention_mask=am, cache_position=cp, past_key_values=out_pref.past_key_values, use_cache=True)

    box_stats = prefill_and_save_box(model, pref_ids, tmp_box_path)
    reloaded_cache, r_pref_len = load_box(
        tmp_box_path, model.config, device=model.device, batch_size=1, ablation="full", model_dtype=model.dtype
    )
    assert r_pref_len == pref_len
    out_disk = model(input_ids=suff0_ids, attention_mask=am, cache_position=cp, past_key_values=reloaded_cache, use_cache=True)

    disk_vs_mem = (out_disk.logits - out_mem.logits).abs()
    disk_vs_full = (out_disk.logits - out_full.logits[:, pref_len:, :]).abs()
    last_argmax_match = bool(out_disk.logits[0, -1].argmax().item() == out_full.logits[0, -1].argmax().item())

    g_b2, _, _ = generate_from_box_batch(model, tokenizer, tmp_box_path, [suff0_txt, suff1_txt], max_new_tokens=32)
    g_s0, _, _ = generate_from_box_batch(model, tokenizer, tmp_box_path, [suff0_txt], max_new_tokens=32)
    g_s1, _, _ = generate_from_box_batch(model, tokenizer, tmp_box_path, [suff1_txt], max_new_tokens=32)
    batch_tok_parity = bool(torch.equal(g_b2[0], g_s0[0]) and torch.equal(g_b2[1], g_s1[0]))

    report = {
        "dtype": str(model.dtype),
        "exact_token_boundary": exact_tok,
        "disk_vs_in_memory_max_abs_diff": float(disk_vs_mem.max().item()),
        "disk_vs_uninterrupted_max_abs_diff": float(disk_vs_full.max().item()),
        "disk_vs_uninterrupted_mean_abs_diff": float(disk_vs_full.mean().item()),
        "disk_vs_uninterrupted_last_argmax_match": last_argmax_match,
        "batch_decode_32tok_exact_parity": batch_tok_parity,
        "sample_box_stats": box_stats,
    }
    print("=== STARTUP PARITY CHECKS ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    assert report["disk_vs_in_memory_max_abs_diff"] == 0.0, "Disk reload did not match in-memory cache bit-for-bit!"
    return report


def run_ablation(
    ablation: str,
    model: Any,
    tokenizer: Any,
    think_end_id: int | None,
    selected_pairs: List[Dict[str, Any]],
    boxes_dir: Path,
    box_stats_map: Dict[str, Dict[str, Any]],
    baseline_by_qid: Dict[str, Dict[str, Any]],
    parity_report: Dict[str, Any],
    out_dir: Path,
    max_new_tokens: int,
    batch_size: int,
    model_id: str,
) -> Dict[str, Any]:
    print(f"\n================ RUNNING ABLATION: {ablation} (bs={batch_size}) ================", flush=True)
    records: List[Dict[str, Any]] = []
    by_mp: List[Dict[str, Any]] = []

    pair_hits_s = 0
    single_hits_s = 0
    exhausted = 0
    opp_hits = 0
    same_ab = 0
    agree_in_ctx_single = 0
    agree_in_ctx_pair = 0
    all_out_toks: List[int] = []
    all_query_ms: List[float] = []

    for pair in selected_pairs:
        pid = pair["pair_id"]
        box_a = boxes_dir / f"{pid}_A.pt"
        box_b = boxes_dir / f"{pid}_B.pt"

        # Build (box_path, suffix_text) list: A0, B0, A1, B1, A2, B2, A3, B3
        items: List[Tuple[Path, str]] = []
        for q in pair["queries"]:
            _, suff_a, _ = split_prefix_suffix(tokenizer, pair["manual_a"], q["prompt"], True)
            _, suff_b, _ = split_prefix_suffix(tokenizer, pair["manual_b"], q["prompt"], True)
            items.append((box_a, suff_a))
            items.append((box_b, suff_b))

        gen_tensors: List[torch.Tensor] = []
        suff_lens: List[int] = []
        per_ms_list: List[float] = []
        for b0 in range(0, len(items), batch_size):
            chunk = items[b0 : b0 + batch_size]
            gt, per_ms, sl = generate_from_boxes_batch(
                model=model,
                tokenizer=tokenizer,
                items=chunk,
                max_new_tokens=max_new_tokens,
                ablation=ablation,
            )
            gen_tensors.extend(gt)
            suff_lens.extend(sl)
            per_ms_list.extend([per_ms] * len(chunk))

        mp_pair_s = 0
        mp_single_s = 0
        mp_exh = 0
        mp_agree = 0
        mp_toks: List[int] = []

        for qi, q in enumerate(pair["queries"]):
            ra = split_thinking_and_answer(gen_tensors[2 * qi], tokenizer, True, think_end_id, max_new_tokens)
            rb = split_thinking_and_answer(gen_tensors[2 * qi + 1], tokenizer, True, think_end_id, max_new_tokens)
            ok_a = ra["strict"] == q["ans_a"]
            ok_b = rb["strict"] == q["ans_b"]
            p_ok = bool(ok_a and ok_b)

            pair_hits_s += int(p_ok)
            single_hits_s += int(ok_a) + int(ok_b)
            ex_ab = int(ra["budget_exhausted"]) + int(rb["budget_exhausted"])
            exhausted += ex_ab
            same_ab += int(ra["strict"] == rb["strict"])
            opp_hits += int(ra["strict"] == q["ans_b"]) + int(rb["strict"] == q["ans_a"])

            base = baseline_by_qid.get(q["id"])
            ag_a = bool(base and ra["strict"] == base["strict_a"])
            ag_b = bool(base and rb["strict"] == base["strict_b"])
            agree_in_ctx_single += int(ag_a) + int(ag_b)
            agree_in_ctx_pair += int(ag_a and ag_b)
            mp_agree += int(ag_a) + int(ag_b)

            mp_pair_s += int(p_ok)
            mp_single_s += int(ok_a) + int(ok_b)
            mp_exh += ex_ab
            mp_toks.extend([ra["out_tokens"], rb["out_tokens"]])
            all_out_toks.extend([ra["out_tokens"], rb["out_tokens"]])
            all_query_ms.extend([per_ms_list[2 * qi], per_ms_list[2 * qi + 1]])

            records.append({
                "pair_id": pid,
                "tool": pair["tool"],
                "query_id": q["id"],
                "flipped_axes": pair["flipped_axes"],
                "cmd": q["cmd"],
                "input": q["input"],
                "ans_a": q["ans_a"],
                "ans_b": q["ans_b"],
                "strict_a": ra["strict"],
                "strict_b": rb["strict"],
                "ok_a_strict": ok_a,
                "ok_b_strict": ok_b,
                "pair_ok_strict": p_ok,
                "agree_in_context_a": ag_a,
                "agree_in_context_b": ag_b,
                "think_closed_a": ra["think_closed"],
                "think_closed_b": rb["think_closed"],
                "budget_exhausted_a": ra["budget_exhausted"],
                "budget_exhausted_b": rb["budget_exhausted"],
                "out_tokens_a": ra["out_tokens"],
                "out_tokens_b": rb["out_tokens"],
                "suffix_tokens_a": suff_lens[2 * qi],
                "suffix_tokens_b": suff_lens[2 * qi + 1],
                "query_latency_a_ms": round(per_ms_list[2 * qi], 2),
                "query_latency_b_ms": round(per_ms_list[2 * qi + 1], 2),
                "raw_a": ra["raw_output"],
                "raw_b": rb["raw_output"],
            })

        n_qp = len(records)
        by_mp.append({
            "pair_id": pid,
            "tool": pair["tool"],
            "flipped_axes": pair["flipped_axes"],
            "pair_hits_strict": mp_pair_s,
            "pair_total": len(pair["queries"]),
            "single_hits_strict": mp_single_s,
            "single_total": 2 * len(pair["queries"]),
            "agree_in_context_singles": mp_agree,
            "budget_exhausted": mp_exh,
            "mean_out_tokens": round(sum(mp_toks) / len(mp_toks), 1),
        })
        print(
            f"  [BOX {ablation}] {pid} ({pair['tool']}): mp_pair={mp_pair_s}/4 mp_single={mp_single_s}/8 "
            f"agree_ic={mp_agree}/8 exh={mp_exh} avg_tok={sum(mp_toks)/len(mp_toks):.0f} | "
            f"CUM pair={pair_hits_s}/{n_qp} ({100*pair_hits_s/n_qp:.1f}%) "
            f"single={single_hits_s}/{2*n_qp} ({100*single_hits_s/(2*n_qp):.1f}%)",
            flush=True,
        )
        (out_dir / f"box_{ablation}_preds.json").write_text(json.dumps(records, indent=2))

    n_pairs = len(records)
    n_singles = 2 * n_pairs
    bstats_list = list(box_stats_map.values())
    mean_kv = sum(b["attn_kv_bytes"] for b in bstats_list) / len(bstats_list)
    mean_rec = sum(b["deltanet_recurrent_bytes"] for b in bstats_list) / len(bstats_list)
    mean_conv = sum(b["deltanet_conv_bytes"] for b in bstats_list) / len(bstats_list)
    eff_bytes = (
        mean_kv if ablation == "kv_only"
        else (mean_rec + mean_conv) if ablation == "deltanet_only"
        else (mean_kv + mean_rec + mean_conv)
    )

    summary = {
        "model_id": model_id,
        "dtype": str(model.dtype),
        "ablation": ablation,
        "max_new_tokens": max_new_tokens,
        "batch_size": batch_size,
        "parity_checks": parity_report,
        "metrics": {
            "pair_hits_strict": pair_hits_s,
            "pair_total": n_pairs,
            "pair_acc_strict": round(pair_hits_s / n_pairs, 4),
            "single_hits_strict": single_hits_s,
            "single_total": n_singles,
            "single_acc_strict": round(single_hits_s / n_singles, 4),
            "agree_in_context_singles": agree_in_ctx_single,
            "agree_in_context_single_rate": round(agree_in_ctx_single / n_singles, 4),
            "agree_in_context_pairs": agree_in_ctx_pair,
            "same_ab_count": same_ab,
            "opposite_manual_hits": opp_hits,
            "budget_exhausted_count": exhausted,
            "mean_out_tokens": round(sum(all_out_toks) / len(all_out_toks), 1),
            "max_out_tokens": max(all_out_toks),
            "mean_ingest_ms": round(sum(b["ingest_ms"] for b in bstats_list) / len(bstats_list), 2),
            "mean_query_latency_ms": round(sum(all_query_ms) / len(all_query_ms), 2),
        },
        "box_storage": {
            "n_boxes": len(bstats_list),
            "effective_state_bytes": int(eff_bytes),
            "mean_prefix_tokens": round(sum(b["prefix_len"] for b in bstats_list) / len(bstats_list), 1),
            "mean_attn_kv_bytes": int(mean_kv),
            "mean_deltanet_recurrent_bytes": int(mean_rec),
            "mean_deltanet_conv_bytes": int(mean_conv),
        },
        "by_manual_pair": by_mp,
    }
    (out_dir / f"box_{ablation}_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"=== SUMMARY ({ablation}) ===", flush=True)
    print(json.dumps(summary["metrics"], indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", type=str, default="runs/v3/bench_dev.json")
    parser.add_argument(
        "--baseline-preds",
        type=str,
        default="runs/v3/phase1/Qwen__Qwen3.5-4B__think_2048_rerun/in_context_preds_merged_2048.json",
    )
    parser.add_argument("--out-dir", type=str, default="runs/v3/phase2b")
    parser.add_argument("--boxes-dir", type=str, default="runs/v3/dev_boxes")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "bf16"])
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--ablations", nargs="+", default=["kv_only", "deltanet_only", "full"])
    parser.add_argument("--pair-start", type=int, default=0)
    parser.add_argument("--pair-end", type=int, default=None)
    args = parser.parse_args()

    raw = Path(args.bench).read_text()
    sha = hashlib.sha256(raw.encode()).hexdigest()
    assert sha == EXPECTED_DEV_SHA256, f"bench_dev.json SHA mismatch: {sha}"
    bench = json.loads(raw)

    baseline_by_qid: Dict[str, Dict[str, Any]] = {}
    if Path(args.baseline_preds).exists():
        for r in json.loads(Path(args.baseline_preds).read_text()):
            baseline_by_qid[r["query_id"]] = r

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    boxes_dir = Path(args.boxes_dir)
    boxes_dir.mkdir(parents=True, exist_ok=True)

    dt = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    print(f"=== Loading {args.model} (dtype={args.dtype}, ablations={args.ablations}, bs={args.batch_size}) ===", flush=True)
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    think_end_id = resolve_think_end_token_id(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dt,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    print(f"Loaded {args.model} in {time.perf_counter()-t0:.1f}s (device={model.device}, dtype={model.dtype})", flush=True)

    parity_report = run_startup_parity_checks(model, tokenizer, bench, boxes_dir / "_parity_check.pt")
    (boxes_dir / "_parity_check.pt").unlink(missing_ok=True)

    selected_pairs = bench["pairs"][args.pair_start : args.pair_end]
    print(f"Prefilling & saving {2*len(selected_pairs)} uncompressed boxes once to {boxes_dir}...", flush=True)
    box_stats_map: Dict[str, Dict[str, Any]] = {}
    for pair in selected_pairs:
        pid = pair["pair_id"]
        for tag in ("a", "b"):
            box_path = boxes_dir / f"{pid}_{tag.upper()}.pt"
            pref_txt, _, _ = split_prefix_suffix(tokenizer, pair[f"manual_{tag}"], pair["queries"][0]["prompt"], True)
            pref_ids = tokenizer(pref_txt, return_tensors="pt")["input_ids"].to(model.device)
            bstats = prefill_and_save_box(model, pref_ids, box_path)
            bstats["box_id"] = f"{pid}_{tag.upper()}"
            box_stats_map[bstats["box_id"]] = bstats
    print(f"Saved {len(box_stats_map)} boxes (mean ingest {sum(b['ingest_ms'] for b in box_stats_map.values())/len(box_stats_map):.0f} ms).", flush=True)

    all_summaries = {}
    for abl in args.ablations:
        all_summaries[abl] = run_ablation(
            ablation=abl,
            model=model,
            tokenizer=tokenizer,
            think_end_id=think_end_id,
            selected_pairs=selected_pairs,
            boxes_dir=boxes_dir,
            box_stats_map=box_stats_map,
            baseline_by_qid=baseline_by_qid,
            parity_report=parity_report,
            out_dir=out_dir,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            model_id=args.model,
        )

    (out_dir / "phase2b_all_summaries.json").write_text(json.dumps(all_summaries, indent=2))
    print("\n=== ALL PHASE 2B ABLATIONS COMPLETE ===", flush=True)
    for abl, s in all_summaries.items():
        m = s["metrics"]
        st = s["box_storage"]
        print(
            f"  {abl:14s}: pair={m['pair_hits_strict']}/{m['pair_total']} ({100*m['pair_acc_strict']:.1f}%) "
            f"single={m['single_hits_strict']}/{m['single_total']} ({100*m['single_acc_strict']:.1f}%) "
            f"bytes={st['effective_state_bytes']/1e6:.2f}MB exh={m['budget_exhausted_count']} "
            f"avg_tok={m['mean_out_tokens']} avg_ms={m['mean_query_latency_ms']:.0f}",
            flush=True,
        )
    print("PHASE2_DONE", flush=True)


if __name__ == "__main__":
    main()
