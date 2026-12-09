"""Phase 4 — Training-Free Box Compression Pareto Sweep on dev/pairs.

Evaluates a configurable list of CompressionConfigs (precision quantization, KV slot
eviction, DeltaNet low-rank SVD / quantization / zeroing) strictly from disk-saved
compressed boxes with zero raw manual text. Records exact pair_acc, single_acc,
persistent file_bytes, tensor_bytes, compression ratio vs 60.87 MB full box, and latency.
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

from .box import generate_from_boxes_batch, prefill_and_save_box
from .compress import (
    CompressionConfig,
    build_shared_dn_anchor,
    compress_box_file,
    compute_prefix_attn_salience,
    load_compressed_box,
)
from .phase1 import (
    EXPECTED_DEV_SHA256,
    resolve_think_end_token_id,
    split_thinking_and_answer,
)
from .phase2a import split_prefix_suffix

# Pre-defined training-free compression presets covering the full Pareto frontier
PRESETS: Dict[str, CompressionConfig] = {
    # Axis 1: DeltaNet compression (keeping full fp16 KV)
    "kv16_dn_bf16":        CompressionConfig("kv16_dn_bf16",        kv_bits=16, kv_retain=1.0,  dn_mode="bf16",        conv_bits=16),
    "kv16_dn_int8":        CompressionConfig("kv16_dn_int8",        kv_bits=16, kv_retain=1.0,  dn_mode="int8",        conv_bits=8),
    "kv16_dn_int4":        CompressionConfig("kv16_dn_int4",        kv_bits=16, kv_retain=1.0,  dn_mode="int4",        conv_bits=8),
    "kv16_dn_svd16_int8":  CompressionConfig("kv16_dn_svd16_int8",  kv_bits=16, kv_retain=1.0,  dn_mode="svd_r16_int8", conv_bits=8),
    "kv16_dn_svd8_int8":   CompressionConfig("kv16_dn_svd8_int8",   kv_bits=16, kv_retain=1.0,  dn_mode="svd_r8_int8",  conv_bits=8),
    "kv16_dn_svd4_int8":   CompressionConfig("kv16_dn_svd4_int8",   kv_bits=16, kv_retain=1.0,  dn_mode="svd_r4_int8",  conv_bits=8),
    "kv16_dn_shared":      CompressionConfig("kv16_dn_shared",      kv_bits=16, kv_retain=1.0,  dn_mode="shared",       conv_bits=0),
    "kv16_dn_zero":        CompressionConfig("kv16_dn_zero",        kv_bits=16, kv_retain=1.0,  dn_mode="zero",         conv_bits=0),

    # Axis 2: KV precision with Shared-Anchor DeltaNet (0 marginal DeltaNet bytes/box!)
    "kv8_dn_shared":       CompressionConfig("kv8_dn_shared",       kv_bits=8,  kv_retain=1.0,  dn_mode="shared",       conv_bits=0),
    "kv4_dn_shared":       CompressionConfig("kv4_dn_shared",       kv_bits=4,  kv_retain=1.0,  dn_mode="shared",       conv_bits=0),
    "kv4_r75_dn_shared":   CompressionConfig("kv4_r75_dn_shared",   kv_bits=4,  kv_retain=0.75, dn_mode="shared",       conv_bits=0, kv_salience="attn"),
    "kv4_r50_dn_shared":   CompressionConfig("kv4_r50_dn_shared",   kv_bits=4,  kv_retain=0.50, dn_mode="shared",       conv_bits=0, kv_salience="attn"),
    "kv4_r25_dn_shared":   CompressionConfig("kv4_r25_dn_shared",   kv_bits=4,  kv_retain=0.25, dn_mode="shared",       conv_bits=0, kv_salience="attn"),
    "kv4_r125_dn_shared":  CompressionConfig("kv4_r125_dn_shared",  kv_bits=4,  kv_retain=0.125,dn_mode="shared",       conv_bits=0, kv_salience="attn"),
    "kv16_r50_dn_shared":  CompressionConfig("kv16_r50_dn_shared",  kv_bits=16, kv_retain=0.50, dn_mode="shared",       conv_bits=0, kv_salience="attn"),
    "kv16_r25_dn_shared":  CompressionConfig("kv16_r25_dn_shared",  kv_bits=16, kv_retain=0.25, dn_mode="shared",       conv_bits=0, kv_salience="attn"),
    "kv4_r50_kvnorm_sh":   CompressionConfig("kv4_r50_kvnorm_sh",   kv_bits=4,  kv_retain=0.50, dn_mode="shared",       conv_bits=0, kv_salience="kvnorm"),
    "kv4_r25_kvnorm_sh":   CompressionConfig("kv4_r25_kvnorm_sh",   kv_bits=4,  kv_retain=0.25, dn_mode="shared",       conv_bits=0, kv_salience="kvnorm"),

    # Axis 2b: KV precision with per-box compressed DeltaNet (fallback if shared_dn drops)
    "kv8_dn_int8":         CompressionConfig("kv8_dn_int8",         kv_bits=8,  kv_retain=1.0,  dn_mode="int8",         conv_bits=8),
    "kv4_dn_int4":         CompressionConfig("kv4_dn_int4",         kv_bits=4,  kv_retain=1.0,  dn_mode="int4",         conv_bits=8),
    "kv8_dn_svd8_int8":    CompressionConfig("kv8_dn_svd8_int8",    kv_bits=8,  kv_retain=1.0,  dn_mode="svd_r8_int8",  conv_bits=8),
    "kv4_dn_svd8_int8":    CompressionConfig("kv4_dn_svd8_int8",    kv_bits=4,  kv_retain=1.0,  dn_mode="svd_r8_int8",  conv_bits=8),
    "kv4_dn_svd4_int8":    CompressionConfig("kv4_dn_svd4_int8",    kv_bits=4,  kv_retain=1.0,  dn_mode="svd_r4_int8",  conv_bits=8),
    "kv4_r50_dn_svd4":     CompressionConfig("kv4_r50_dn_svd4",     kv_bits=4,  kv_retain=0.50, dn_mode="svd_r4_int8",  conv_bits=8, kv_salience="attn"),
    "kv4_r25_dn_svd4":     CompressionConfig("kv4_r25_dn_svd4",     kv_bits=4,  kv_retain=0.25, dn_mode="svd_r4_int8",  conv_bits=8, kv_salience="attn"),
    "kv4_r50_dn_svd8":     CompressionConfig("kv4_r50_dn_svd8",     kv_bits=4,  kv_retain=0.50, dn_mode="svd_r8_int8",  conv_bits=8, kv_salience="attn"),
    "kv4_r25_dn_svd8":     CompressionConfig("kv4_r25_dn_svd8",     kv_bits=4,  kv_retain=0.25, dn_mode="svd_r8_int8",  conv_bits=8, kv_salience="attn"),
    "kv4_r50_dn_int4":     CompressionConfig("kv4_r50_dn_int4",     kv_bits=4,  kv_retain=0.50, dn_mode="int4",         conv_bits=8, kv_salience="attn"),
}


def eval_compression_preset(
    cfg: CompressionConfig,
    model: Any,
    tokenizer: Any,
    think_end_id: int | None,
    selected_pairs: List[Dict[str, Any]],
    raw_boxes_dir: Path,
    comp_boxes_dir: Path,
    out_dir: Path,
    max_new_tokens: int,
    batch_size: int,
    shared_dn_anchor: Dict[str, Any] | None = None,
    attn_salience_map: Dict[str, Dict[int, torch.Tensor] | None] | None = None,
) -> Dict[str, Any]:
    print(f"\n=== PHASE 4 PRESET: {cfg.name} ===", flush=True)
    cdir = comp_boxes_dir / cfg.name
    cdir.mkdir(parents=True, exist_ok=True)

    comp_stats: List[Dict[str, Any]] = []
    t_comp = time.perf_counter()
    for pair in selected_pairs:
        pid = pair["pair_id"]
        for tag in ("A", "B"):
            src = raw_boxes_dir / f"{pid}_{tag}.pt"
            dst = cdir / f"{pid}_{tag}.pt"
            sal = attn_salience_map.get(f"{pid}_{tag}") if attn_salience_map else None
            st = compress_box_file(src, dst, cfg, attn_salience_by_layer=sal)
            comp_stats.append(st)
    comp_ms = (time.perf_counter() - t_comp) * 1000.0 / len(comp_stats)

    loader = lambda bp, mc, dev, dt: load_compressed_box(bp, mc, dev, dt, shared_dn_anchor=shared_dn_anchor)

    mean_file_b = sum(s["file_bytes"] for s in comp_stats) / len(comp_stats)
    mean_tensor_b = sum(s["total_tensor_bytes"] for s in comp_stats) / len(comp_stats)
    mean_kv_b = sum(s["kv_tensor_bytes"] for s in comp_stats) / len(comp_stats)
    mean_dn_b = sum(s["dn_tensor_bytes"] for s in comp_stats) / len(comp_stats)
    mean_ret_len = sum(s["retained_kv_len"] for s in comp_stats) / len(comp_stats)
    print(
        f"  Compressed {len(comp_stats)} boxes in {comp_ms:.1f}ms/box | "
        f"file={mean_file_b/1e6:.2f}MB (tensor={mean_tensor_b/1e6:.2f}MB: kv={mean_kv_b/1e6:.2f}MB, dn={mean_dn_b/1e6:.2f}MB) "
        f"retained_kv_len={mean_ret_len:.1f}",
        flush=True,
    )

    records = []
    pair_hits = 0
    single_hits = 0
    exh = 0
    opp_hits = 0
    same_ab = 0
    out_toks = []
    lats = []

    for pair in selected_pairs:
        pid = pair["pair_id"]
        box_a = cdir / f"{pid}_A.pt"
        box_b = cdir / f"{pid}_B.pt"

        items: List[Tuple[Path, str]] = []
        for q in pair["queries"]:
            _, suff_a, _ = split_prefix_suffix(tokenizer, pair["manual_a"], q["prompt"], True)
            _, suff_b, _ = split_prefix_suffix(tokenizer, pair["manual_b"], q["prompt"], True)
            items.append((box_a, suff_a))
            items.append((box_b, suff_b))

        gen_tensors: List[torch.Tensor] = []
        per_ms_list: List[float] = []
        for b0 in range(0, len(items), batch_size):
            chunk = items[b0 : b0 + batch_size]
            gt, per_ms, _ = generate_from_boxes_batch(
                model=model,
                tokenizer=tokenizer,
                items=chunk,
                max_new_tokens=max_new_tokens,
                cache_loader=loader,
            )
            gen_tensors.extend(gt)
            per_ms_list.extend([per_ms] * len(chunk))

        mp_p = 0
        mp_s = 0
        for qi, q in enumerate(pair["queries"]):
            ra = split_thinking_and_answer(gen_tensors[2 * qi], tokenizer, True, think_end_id, max_new_tokens)
            rb = split_thinking_and_answer(gen_tensors[2 * qi + 1], tokenizer, True, think_end_id, max_new_tokens)
            ok_a = ra["strict"] == q["ans_a"]
            ok_b = rb["strict"] == q["ans_b"]
            p_ok = bool(ok_a and ok_b)

            pair_hits += int(p_ok)
            single_hits += int(ok_a) + int(ok_b)
            mp_p += int(p_ok)
            mp_s += int(ok_a) + int(ok_b)
            exh += int(ra["budget_exhausted"]) + int(rb["budget_exhausted"])
            same_ab += int(ra["strict"] == rb["strict"])
            opp_hits += int(ra["strict"] == q["ans_b"]) + int(rb["strict"] == q["ans_a"])
            out_toks.extend([ra["out_tokens"], rb["out_tokens"]])
            lats.extend([per_ms_list[2 * qi], per_ms_list[2 * qi + 1]])

            records.append({
                "pair_id": pid,
                "query_id": q["id"],
                "ans_a": q["ans_a"],
                "ans_b": q["ans_b"],
                "strict_a": ra["strict"],
                "strict_b": rb["strict"],
                "ok_a_strict": ok_a,
                "ok_b_strict": ok_b,
                "pair_ok_strict": p_ok,
                "budget_exhausted_a": ra["budget_exhausted"],
                "budget_exhausted_b": rb["budget_exhausted"],
                "out_tokens_a": ra["out_tokens"],
                "out_tokens_b": rb["out_tokens"],
                "raw_a": ra["raw_output"],
                "raw_b": rb["raw_output"],
            })

        n_qp = len(records)
        print(
            f"  [{cfg.name}] {pid}: mp={mp_p}/4 ({mp_s}/8) | "
            f"CUM pair={pair_hits}/{n_qp} ({100*pair_hits/n_qp:.1f}%) "
            f"single={single_hits}/{2*n_qp} ({100*single_hits/(2*n_qp):.1f}%) exh={exh}",
            flush=True,
        )

    # Clean compressed boxes after scoring (exact byte sizes already logged)
    for p in cdir.glob("*.pt"):
        p.unlink(missing_ok=True)

    n_p = len(records)
    n_s = 2 * n_p
    summary = {
        "preset": cfg.name,
        "config": cfg.__dict__,
        "storage": {
            "mean_file_bytes": int(mean_file_b),
            "mean_tensor_bytes": int(mean_tensor_b),
            "mean_kv_tensor_bytes": int(mean_kv_b),
            "mean_dn_tensor_bytes": int(mean_dn_b),
            "mean_retained_kv_len": round(mean_ret_len, 1),
            "compression_vs_full_60_87mb": round(60867507 / mean_file_b, 2),
            "compress_ms_per_box": round(comp_ms, 2),
        },
        "metrics": {
            "pair_hits_strict": pair_hits,
            "pair_total": n_p,
            "pair_acc_strict": round(pair_hits / n_p, 4),
            "single_hits_strict": single_hits,
            "single_total": n_s,
            "single_acc_strict": round(single_hits / n_s, 4),
            "same_ab_count": same_ab,
            "opposite_manual_hits": opp_hits,
            "budget_exhausted_count": exh,
            "mean_out_tokens": round(sum(out_toks) / len(out_toks), 1),
            "mean_query_latency_ms": round(sum(lats) / len(lats), 1),
        },
    }
    (out_dir / f"{cfg.name}_summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / f"{cfg.name}_preds.json").write_text(json.dumps(records, indent=2))
    print(
        f"=== DONE {cfg.name}: pair={pair_hits}/{n_p} ({100*pair_hits/n_p:.1f}%) "
        f"single={single_hits}/{n_s} ({100*single_hits/n_s:.1f}%) "
        f"file={mean_file_b/1e6:.2f}MB ({60867507/mean_file_b:.1f}x) ===",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", type=str, default="runs/v3/bench_dev.json")
    parser.add_argument("--out-dir", type=str, default="runs/v3/phase4")
    parser.add_argument("--boxes-dir", type=str, default="runs/v3/dev_boxes")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "bf16"])
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--presets", nargs="+", required=True)
    parser.add_argument("--pair-start", type=int, default=0)
    parser.add_argument("--pair-end", type=int, default=None)
    args = parser.parse_args()

    raw = Path(args.bench).read_text()
    sha = hashlib.sha256(raw.encode()).hexdigest()
    assert sha == EXPECTED_DEV_SHA256, f"bench_dev.json SHA mismatch: {sha}"
    bench = json.loads(raw)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_boxes_dir = Path(args.boxes_dir)
    raw_boxes_dir.mkdir(parents=True, exist_ok=True)
    comp_boxes_dir = out_dir / "_tmp_comp_boxes"
    comp_boxes_dir.mkdir(parents=True, exist_ok=True)

    dt = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    think_end_id = resolve_think_end_token_id(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dt, device_map="auto", trust_remote_code=True
    )
    model.eval()
    print(f"Loaded {args.model} ({args.dtype}) in {time.perf_counter()-t0:.1f}s", flush=True)

    selected_pairs = bench["pairs"][args.pair_start : args.pair_end]

    # Build ONE tool-agnostic shared DeltaNet anchor if any preset uses dn_mode=="shared"
    shared_dn_anchor = None
    if any(PRESETS[p].dn_mode == "shared" for p in args.presets):
        anchor_path = raw_boxes_dir / "_shared_dn_anchor.pt"
        astats = build_shared_dn_anchor(model, tokenizer, anchor_path)
        shared_dn_anchor = torch.load(anchor_path, map_location="cpu", weights_only=False)
        print(f"Built shared tool-agnostic DeltaNet anchor: {astats}", flush=True)

    # Ensure raw uncompressed boxes exist on disk (+ attention salience if needed)
    need_attn_sal = any(PRESETS[p].kv_retain < 0.999 and PRESETS[p].kv_salience == "attn" for p in args.presets)
    attn_salience_map: Dict[str, Dict[int, torch.Tensor] | None] = {}
    n_created = 0
    for pair in selected_pairs:
        pid = pair["pair_id"]
        for tag in ("a", "b"):
            bkey = f"{pid}_{tag.upper()}"
            bpath = raw_boxes_dir / f"{bkey}.pt"
            pref_txt, _, _ = split_prefix_suffix(tokenizer, pair[f"manual_{tag}"], pair["queries"][0]["prompt"], True)
            pref_ids = tokenizer(pref_txt, return_tensors="pt")["input_ids"].to(model.device)
            if not bpath.exists():
                prefill_and_save_box(model, pref_ids, bpath)
                n_created += 1
            if need_attn_sal:
                attn_salience_map[bkey] = compute_prefix_attn_salience(model, pref_ids)
    if n_created:
        print(f"Prefilled {n_created} raw boxes in {raw_boxes_dir}.", flush=True)
    if need_attn_sal:
        n_ok = sum(1 for v in attn_salience_map.values() if v is not None)
        print(f"Computed true attention-mass salience for {n_ok}/{len(attn_salience_map)} boxes.", flush=True)

    all_res = []
    for pname in args.presets:
        assert pname in PRESETS, f"Unknown preset {pname}; available: {list(PRESETS.keys())}"
        res = eval_compression_preset(
            cfg=PRESETS[pname],
            model=model,
            tokenizer=tokenizer,
            think_end_id=think_end_id,
            selected_pairs=selected_pairs,
            raw_boxes_dir=raw_boxes_dir,
            comp_boxes_dir=comp_boxes_dir,
            out_dir=out_dir,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            shared_dn_anchor=shared_dn_anchor,
            attn_salience_map=attn_salience_map,
        )
        all_res.append(res)

    (out_dir / "phase4_sweep_summary.json").write_text(json.dumps(all_res, indent=2))
    print("\n=== PHASE 4 SWEEP COMPLETE ===", flush=True)
    for r in all_res:
        m = r["metrics"]
        s = r["storage"]
        print(
            f"  {r['preset']:20s}: pair={m['pair_hits_strict']}/{m['pair_total']} ({100*m['pair_acc_strict']:5.1f}%) "
            f"single={m['single_hits_strict']}/{m['single_total']} ({100*m['single_acc_strict']:5.1f}%) | "
            f"file={s['mean_file_bytes']/1e6:5.2f}MB ({s['compression_vs_full_60_87mb']:5.1f}x)",
            flush=True,
        )
    print("PHASE4_DONE", flush=True)


if __name__ == "__main__":
    main()
