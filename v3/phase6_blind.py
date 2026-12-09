"""Phase 6 — Frozen Blind Test Evaluation (RUN ONCE after all dev decisions are locked).

Evaluates frozen methods on `runs/v3/bench_blind_test.json` (SHA-256 verified):
  - Suite 1 (`pairs`: 100 counterfactual pairs = 200 queries):
      * `no_manual`
      * `in_context_single`
      * `uncompressed_box` (full hybrid state, raw text discarded)
      * one or more frozen `compressed_box` presets selected strictly from dev!
  - Suite 2 (`seq`: N=1,2,4,8 tools, 32 queries at N=8):
      * `no_manual`, `in_context_all`, `in_context_selected`, `uncompressed_box`,
        and the primary frozen `compressed_box` preset!
  - Suite 3 (`revision`: 4 target tools, changed / unchanged / other_tools):
      * `in_context_selected`, `uncompressed_box`, and primary frozen `compressed_box`!
  - Silence Control (`silence`: 6 prose passages):
      * `no_box`, `uncompressed_box`, primary `compressed_box`, `raw_manual`.

Computes exact Wilson 95% confidence intervals for every accuracy metric.
Supports `--suite pairs` vs `--suite seq_rev_silence` and `--methods` so runs stay
comfortably inside Colab's per-session runtime window.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    build_prompt,
    generate_batch,
    resolve_think_end_token_id,
    split_thinking_and_answer,
)
from .phase2a import split_prefix_suffix
from .phase3 import (
    build_multi_manual_prompt,
    compute_prose_nll,
    eval_box_queries,
    eval_text_queries,
)
from .phase4 import PRESETS

EXPECTED_BLIND_SHA256 = "90c1d3ee7855ae7bb62011557806a416f45cb5a0a773328f5852a9eb4180e8ab"


def wilson_ci(hits: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = hits / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def metric_with_ci(hits: int, total: int) -> Dict[str, Any]:
    lo, hi = wilson_ci(hits, total)
    return {
        "hits": int(hits),
        "total": int(total),
        "acc": round(hits / total, 4) if total else 0.0,
        "ci95": [lo, hi],
    }


def eval_pairs_method(
    method: str,
    model: Any,
    tokenizer: Any,
    think_end_id: Optional[int],
    pairs: List[Dict[str, Any]],
    raw_boxes_dir: Path,
    comp_dir: Path,
    out_dir: Path,
    max_new_tokens: int,
    batch_size: int,
    shared_dn_anchor: Optional[Dict[str, Any]] = None,
    attn_sal_map: Optional[Dict[str, Dict[int, torch.Tensor] | None]] = None,
    raw_stats_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    print(f"\n=== BLIND TEST PAIRS: {method} ({len(pairs)} manual pairs) ===", flush=True)
    records: List[Dict[str, Any]] = []
    pair_hits = 0
    single_hits = 0
    exh = 0
    opp_hits = 0
    same_ab = 0
    out_toks: List[int] = []
    lats: List[float] = []
    storage_stats: Optional[Dict[str, Any]] = None

    if method == "no_manual":
        for pair in pairs:
            prompts = [build_prompt(tokenizer, None, q["prompt"], True) for q in pair["queries"]]
            outs = generate_batch(model, tokenizer, prompts, min(512, max_new_tokens), True, think_end_id)
            for q, (res, dt_ms, _) in zip(pair["queries"], outs):
                ok_a = res["strict"] == q["ans_a"]
                ok_b = res["strict"] == q["ans_b"]
                single_hits += int(ok_a) + int(ok_b)
                exh += int(res["budget_exhausted"]) * 2
                same_ab += 1
                out_toks.extend([res["out_tokens"], res["out_tokens"]])
                lats.extend([dt_ms, dt_ms])
                records.append({
                    "pair_id": pair["pair_id"],
                    "query_id": q["id"],
                    "ans_a": q["ans_a"],
                    "ans_b": q["ans_b"],
                    "strict_a": res["strict"],
                    "strict_b": res["strict"],
                    "ok_a_strict": ok_a,
                    "ok_b_strict": ok_b,
                    "pair_ok_strict": False,
                    "out_tokens": res["out_tokens"],
                    "latency_ms": round(dt_ms, 2),
                    "raw": res["raw_output"],
                })
        n_p = len(records)
        n_s = 2 * n_p

    elif method == "in_context_single":
        for pair in pairs:
            prompts = []
            for q in pair["queries"]:
                prompts.append(build_prompt(tokenizer, pair["manual_a"], q["prompt"], True))
                prompts.append(build_prompt(tokenizer, pair["manual_b"], q["prompt"], True))
            outs = []
            for b0 in range(0, len(prompts), batch_size):
                outs.extend(generate_batch(model, tokenizer, prompts[b0 : b0 + batch_size], max_new_tokens, True, think_end_id))
            mp_p, mp_s = 0, 0
            for qi, q in enumerate(pair["queries"]):
                ra, dta, _ = outs[2 * qi]
                rb, dtb, _ = outs[2 * qi + 1]
                ok_a = ra["strict"] == q["ans_a"]
                ok_b = rb["strict"] == q["ans_b"]
                pok = bool(ok_a and ok_b)
                pair_hits += int(pok)
                single_hits += int(ok_a) + int(ok_b)
                mp_p += int(pok)
                mp_s += int(ok_a) + int(ok_b)
                exh += int(ra["budget_exhausted"]) + int(rb["budget_exhausted"])
                same_ab += int(ra["strict"] == rb["strict"])
                opp_hits += int(ra["strict"] == q["ans_b"]) + int(rb["strict"] == q["ans_a"])
                out_toks.extend([ra["out_tokens"], rb["out_tokens"]])
                lats.extend([dta, dtb])
                records.append({
                    "pair_id": pair["pair_id"], "query_id": q["id"],
                    "ans_a": q["ans_a"], "ans_b": q["ans_b"],
                    "strict_a": ra["strict"], "strict_b": rb["strict"],
                    "ok_a_strict": ok_a, "ok_b_strict": ok_b, "pair_ok_strict": pok,
                    "budget_exhausted_a": ra["budget_exhausted"], "budget_exhausted_b": rb["budget_exhausted"],
                    "out_tokens_a": ra["out_tokens"], "out_tokens_b": rb["out_tokens"],
                    "latency_a_ms": round(dta, 2), "latency_b_ms": round(dtb, 2),
                    "raw_a": ra["raw_output"], "raw_b": rb["raw_output"],
                })
            print(f"  [IC] {pair['pair_id']}: {mp_p}/{len(pair['queries'])} | CUM pair={pair_hits}/{len(records)} ({100*pair_hits/len(records):.1f}%) single={single_hits}/{2*len(records)} ({100*single_hits/(2*len(records)):.1f}%)", flush=True)
        n_p = len(records)
        n_s = 2 * n_p

    else:
        # Box method: either "uncompressed_box" or a preset name in PRESETS
        is_uncomp = (method == "uncompressed_box")
        cfg = None if is_uncomp else PRESETS[method]
        if is_uncomp:
            bdir = raw_boxes_dir
            loader = None
            if raw_stats_map:
                bs_list = list(raw_stats_map.values())
                storage_stats = {
                    "mean_file_bytes": int(sum(x["file_bytes"] for x in bs_list) / len(bs_list)),
                    "mean_ingest_ms": round(sum(x["ingest_ms"] for x in bs_list) / len(bs_list), 2),
                }
        else:
            bdir = comp_dir / method
            bdir.mkdir(parents=True, exist_ok=True)
            cstats = []
            t_c = time.perf_counter()
            for pair in pairs:
                pid = pair["pair_id"]
                for tag in ("A", "B"):
                    sal = attn_sal_map.get(f"{pid}_{tag}") if attn_sal_map else None
                    cstats.append(compress_box_file(raw_boxes_dir / f"{pid}_{tag}.pt", bdir / f"{pid}_{tag}.pt", cfg, attn_salience_by_layer=sal))
            comp_ms = (time.perf_counter() - t_c) * 1000.0 / len(cstats)
            mean_fb = int(sum(x["file_bytes"] for x in cstats) / len(cstats))
            mean_tb = int(sum(x["total_tensor_bytes"] for x in cstats) / len(cstats))
            storage_stats = {
                "mean_file_bytes": mean_fb,
                "mean_tensor_bytes": mean_tb,
                "mean_retained_kv_len": round(sum(x["retained_kv_len"] for x in cstats) / len(cstats), 1),
                "compress_ms_per_box": round(comp_ms, 2),
                "compression_vs_uncompressed": round(
                    (sum(x["file_bytes"] for x in raw_stats_map.values()) / len(raw_stats_map)) / mean_fb, 2
                ) if raw_stats_map else None,
            }
            loader = lambda bp, mc, dev, dt: load_compressed_box(bp, mc, dev, dt, shared_dn_anchor=shared_dn_anchor)

        for pair in pairs:
            pid = pair["pair_id"]
            box_a = bdir / f"{pid}_A.pt"
            box_b = bdir / f"{pid}_B.pt"
            items = []
            for q in pair["queries"]:
                _, sa, _ = split_prefix_suffix(tokenizer, pair["manual_a"], q["prompt"], True)
                _, sb, _ = split_prefix_suffix(tokenizer, pair["manual_b"], q["prompt"], True)
                items.append((box_a, sa))
                items.append((box_b, sb))

            gen_tensors, per_ms_list = [], []
            for b0 in range(0, len(items), batch_size):
                chunk = items[b0 : b0 + batch_size]
                gt, per_ms, _ = generate_from_boxes_batch(
                    model=model, tokenizer=tokenizer, items=chunk,
                    max_new_tokens=max_new_tokens, ablation="full", cache_loader=loader,
                )
                gen_tensors.extend(gt)
                per_ms_list.extend([per_ms] * len(chunk))

            mp_p, mp_s = 0, 0
            for qi, q in enumerate(pair["queries"]):
                ra = split_thinking_and_answer(gen_tensors[2 * qi], tokenizer, True, think_end_id, max_new_tokens)
                rb = split_thinking_and_answer(gen_tensors[2 * qi + 1], tokenizer, True, think_end_id, max_new_tokens)
                ok_a = ra["strict"] == q["ans_a"]
                ok_b = rb["strict"] == q["ans_b"]
                pok = bool(ok_a and ok_b)
                pair_hits += int(pok)
                single_hits += int(ok_a) + int(ok_b)
                mp_p += int(pok)
                mp_s += int(ok_a) + int(ok_b)
                exh += int(ra["budget_exhausted"]) + int(rb["budget_exhausted"])
                same_ab += int(ra["strict"] == rb["strict"])
                opp_hits += int(ra["strict"] == q["ans_b"]) + int(rb["strict"] == q["ans_a"])
                out_toks.extend([ra["out_tokens"], rb["out_tokens"]])
                lats.extend([per_ms_list[2 * qi], per_ms_list[2 * qi + 1]])
                records.append({
                    "pair_id": pid, "query_id": q["id"],
                    "ans_a": q["ans_a"], "ans_b": q["ans_b"],
                    "strict_a": ra["strict"], "strict_b": rb["strict"],
                    "ok_a_strict": ok_a, "ok_b_strict": ok_b, "pair_ok_strict": pok,
                    "budget_exhausted_a": ra["budget_exhausted"], "budget_exhausted_b": rb["budget_exhausted"],
                    "out_tokens_a": ra["out_tokens"], "out_tokens_b": rb["out_tokens"],
                    "latency_a_ms": round(per_ms_list[2 * qi], 2), "latency_b_ms": round(per_ms_list[2 * qi + 1], 2),
                    "raw_a": ra["raw_output"], "raw_b": rb["raw_output"],
                })
            print(f"  [{method}] {pid}: {mp_p}/{len(pair['queries'])} | CUM pair={pair_hits}/{len(records)} ({100*pair_hits/len(records):.1f}%) single={single_hits}/{2*len(records)} ({100*single_hits/(2*len(records)):.1f}%) exh={exh}", flush=True)
            (out_dir / f"pairs_{method}_preds.json").write_text(json.dumps(records, indent=2))

        if not is_uncomp:
            for p in bdir.glob("*.pt"):
                p.unlink(missing_ok=True)
        n_p = len(records)
        n_s = 2 * n_p

    summary = {
        "method": method,
        "pair": metric_with_ci(pair_hits, n_p),
        "single": metric_with_ci(single_hits, n_s),
        "same_ab_count": same_ab,
        "opposite_manual_hits": opp_hits,
        "budget_exhausted_count": exh,
        "mean_out_tokens": round(sum(out_toks) / len(out_toks), 1),
        "mean_latency_ms": round(sum(lats) / len(lats), 1),
        "storage": storage_stats,
    }
    (out_dir / f"pairs_{method}_preds.json").write_text(json.dumps(records, indent=2))
    (out_dir / f"pairs_{method}_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"=== BLIND PAIRS DONE [{method}]: pair={summary['pair']} single={summary['single']} ===", flush=True)
    return summary


def run_seq_rev_silence(
    model: Any,
    tokenizer: Any,
    think_end_id: Optional[int],
    bench: Dict[str, Any],
    comp_preset_name: str,
    out_dir: Path,
    max_new_tokens: int,
    batch_size: int,
) -> Dict[str, Any]:
    library = bench["library"]
    revisions = bench["revisions"]
    prose = bench["silence_prose"]
    cfg = PRESETS[comp_preset_name]

    bdir = out_dir / "_lib_boxes"
    cdir = out_dir / "_lib_comp_boxes"
    bdir.mkdir(parents=True, exist_ok=True)
    cdir.mkdir(parents=True, exist_ok=True)

    shared_anchor = None
    if cfg.dn_mode == "shared":
        apath = bdir / "_shared_dn_anchor.pt"
        build_shared_dn_anchor(model, tokenizer, apath)
        shared_anchor = torch.load(apath, map_location="cpu", weights_only=False)
    comp_loader = lambda bp, mc, dev, dt: load_compressed_box(bp, mc, dev, dt, shared_dn_anchor=shared_anchor)

    need_attn = (cfg.kv_retain < 0.999 and cfg.kv_salience == "attn")

    raw_paths, comp_paths = {}, {}
    raw_stats, comp_stats = [], []
    for entry in library:
        tname = entry["tool"]
        pref_txt, _, _ = split_prefix_suffix(tokenizer, entry["manual"], entry["queries"][0]["prompt"], True)
        pref_ids = tokenizer(pref_txt, return_tensors="pt")["input_ids"].to(model.device)
        rp = bdir / f"tool_{entry['idx']}_{tname}.pt"
        cp = cdir / f"tool_{entry['idx']}_{tname}.pt"
        raw_stats.append(prefill_and_save_box(model, pref_ids, rp))
        sal = compute_prefix_attn_salience(model, pref_ids) if need_attn else None
        comp_stats.append(compress_box_file(rp, cp, cfg, attn_salience_by_layer=sal))
        raw_paths[tname] = rp
        comp_paths[tname] = cp

    # Silence Control
    sil = {
        "no_box": compute_prose_nll(model, tokenizer, prose),
        "uncompressed_box": compute_prose_nll(model, tokenizer, prose, box_path=raw_paths[library[0]["tool"]]),
        "compressed_box": compute_prose_nll(model, tokenizer, prose, box_path=comp_paths[library[0]["tool"]], cache_loader=comp_loader),
        "raw_manual": compute_prose_nll(model, tokenizer, prose, raw_manual=library[0]["manual"]),
    }
    print(f"  [BLIND SILENCE] no_box={sil['no_box']['ppl']} | uncomp={sil['uncompressed_box']['ppl']} | comp={sil['compressed_box']['ppl']} | raw={sil['raw_manual']['ppl']}", flush=True)

    # Suite 2 (seq)
    meta, golds, p_nm, p_ics, it_raw, it_comp = [], [], [], [], [], []
    for entry in library:
        tname = entry["tool"]
        for q in entry["queries"]:
            meta.append({"tool_idx": entry["idx"], "tool": tname, "query_id": q["id"]})
            golds.append(q["answer"])
            p_nm.append(build_prompt(tokenizer, None, q["prompt"], True))
            p_ics.append(build_prompt(tokenizer, entry["manual"], q["prompt"], True))
            _, suff, _ = split_prefix_suffix(tokenizer, entry["manual"], q["prompt"], True)
            it_raw.append((raw_paths[tname], suff))
            it_comp.append((comp_paths[tname], suff))

    nm_agg, nm_recs = eval_text_queries(model, tokenizer, think_end_id, p_nm, golds, 512, batch_size, meta)
    ics_agg, ics_recs = eval_text_queries(model, tokenizer, think_end_id, p_ics, golds, max_new_tokens, batch_size, meta)
    raw_agg, raw_recs = eval_box_queries(model, tokenizer, think_end_id, it_raw, golds, max_new_tokens, batch_size, "full", None, meta)
    cmp_agg, cmp_recs = eval_box_queries(model, tokenizer, think_end_id, it_comp, golds, max_new_tokens, batch_size, "full", comp_loader, meta)

    def slice_n(recs, n_tools):
        sub = [r for r in recs if r["tool_idx"] < n_tools]
        h = sum(int(r["ok_strict"]) for r in sub)
        m = metric_with_ci(h, len(sub))
        m["mean_latency_ms"] = round(sum(r["latency_ms"] for r in sub) / len(sub), 1)
        return m

    seq_by_n = {}
    for n_tools in [1, 2, 4, 8]:
        if n_tools == 1:
            ica_m = slice_n(ics_recs, 1)
        else:
            manuals_n = [library[i]["manual"] for i in range(n_tools)]
            pn, gn, mn = [], [], []
            for i in range(n_tools):
                for q in library[i]["queries"]:
                    pn.append(build_multi_manual_prompt(tokenizer, manuals_n, q["prompt"], True))
                    gn.append(q["answer"])
                    mn.append({"tool_idx": i, "tool": library[i]["tool"], "query_id": q["id"]})
            bs_n = min(batch_size, 4 if n_tools >= 8 else batch_size)
            ica_agg_n, ica_recs_n = eval_text_queries(model, tokenizer, think_end_id, pn, gn, max_new_tokens, bs_n, mn)
            ica_m = metric_with_ci(ica_agg_n["hits"], ica_agg_n["total"])
            ica_m["mean_latency_ms"] = ica_agg_n["mean_latency_ms"]
            ica_m["mean_in_tokens"] = ica_agg_n["mean_in_tokens"]
        seq_by_n[f"N={n_tools}"] = {
            "in_context_all": ica_m,
            "in_context_selected": slice_n(ics_recs, n_tools),
            "uncompressed_box": slice_n(raw_recs, n_tools),
            "compressed_box": slice_n(cmp_recs, n_tools),
            "uncompressed_total_bytes": int(sum(raw_stats[i]["file_bytes"] for i in range(n_tools))),
            "compressed_total_bytes": int(sum(comp_stats[i]["file_bytes"] for i in range(n_tools))),
        }
        print(
            f"  [BLIND SEQ N={n_tools}] ica={100*ica_m['acc']:.1f}% | ics={100*seq_by_n[f'N={n_tools}']['in_context_selected']['acc']:.1f}% | "
            f"uncomp={100*seq_by_n[f'N={n_tools}']['uncompressed_box']['acc']:.1f}% | comp={100*seq_by_n[f'N={n_tools}']['compressed_box']['acc']:.1f}%",
            flush=True,
        )

    # Suite 3 (revision)
    rc_raw_chg, rc_cmp_chg, rc_ic_chg, rc_chg_g, rc_chg_v1, rc_chg_m = [], [], [], [], [], []
    rc_raw_unc, rc_cmp_unc, rc_ic_unc, rc_unc_g, rc_unc_m = [], [], [], [], []
    for rev in revisions:
        tname, tidx = rev["tool"], rev["target_idx"]
        pref_v2, _, _ = split_prefix_suffix(tokenizer, rev["manual_v2"], rev["changed_queries"][0]["prompt"], True)
        pref_v2_ids = tokenizer(pref_v2, return_tensors="pt")["input_ids"].to(model.device)
        rp2 = bdir / f"tool_{tidx}_{tname}_v2.pt"
        cp2 = cdir / f"tool_{tidx}_{tname}_v2.pt"
        prefill_and_save_box(model, pref_v2_ids, rp2)
        sal = compute_prefix_attn_salience(model, pref_v2_ids) if need_attn else None
        compress_box_file(rp2, cp2, cfg, attn_salience_by_layer=sal)

        for q in rev["changed_queries"]:
            _, suff, _ = split_prefix_suffix(tokenizer, rev["manual_v2"], q["prompt"], True)
            rc_raw_chg.append((rp2, suff))
            rc_cmp_chg.append((cp2, suff))
            rc_ic_chg.append(build_prompt(tokenizer, rev["manual_v2"], q["prompt"], True))
            rc_chg_g.append(q["ans_v2"])
            rc_chg_v1.append(q["ans_v1"])
            rc_chg_m.append({"rev_id": rev["rev_id"], "tool": tname, "query_id": q["id"], "ans_v1": q["ans_v1"]})

        for q in rev["unchanged_queries"]:
            _, suff, _ = split_prefix_suffix(tokenizer, rev["manual_v2"], q["prompt"], True)
            rc_raw_unc.append((rp2, suff))
            rc_cmp_unc.append((cp2, suff))
            rc_ic_unc.append(build_prompt(tokenizer, rev["manual_v2"], q["prompt"], True))
            rc_unc_g.append(q["answer"])
            rc_unc_m.append({"rev_id": rev["rev_id"], "tool": tname, "query_id": q["id"]})

    def score_rev(chg_recs, unc_recs, base_lib_recs):
        ch_h = sum(int(r["ok_strict"]) for r in chg_recs)
        stale = sum(1 for r, v1 in zip(chg_recs, rc_chg_v1) if r["strict"] == v1)
        un_h = sum(int(r["ok_strict"]) for r in unc_recs)
        ot_h, ot_t = 0, 0
        for rev in revisions:
            for r in base_lib_recs:
                if r["tool_idx"] != rev["target_idx"]:
                    ot_h += int(r["ok_strict"])
                    ot_t += 1
        ch_m = metric_with_ci(ch_h, len(chg_recs))
        ch_m["stale_v1_hits"] = stale
        return {
            "changed": ch_m,
            "unchanged": metric_with_ci(un_h, len(unc_recs)),
            "other_tools": metric_with_ci(ot_h, ot_t),
        }

    _, ic_chg_r = eval_text_queries(model, tokenizer, think_end_id, rc_ic_chg, rc_chg_g, max_new_tokens, batch_size, rc_chg_m)
    _, ic_unc_r = eval_text_queries(model, tokenizer, think_end_id, rc_ic_unc, rc_unc_g, max_new_tokens, batch_size, rc_unc_m)
    _, rw_chg_r = eval_box_queries(model, tokenizer, think_end_id, rc_raw_chg, rc_chg_g, max_new_tokens, batch_size, "full", None, rc_chg_m)
    _, rw_unc_r = eval_box_queries(model, tokenizer, think_end_id, rc_raw_unc, rc_unc_g, max_new_tokens, batch_size, "full", None, rc_unc_m)
    _, cp_chg_r = eval_box_queries(model, tokenizer, think_end_id, rc_cmp_chg, rc_chg_g, max_new_tokens, batch_size, "full", comp_loader, rc_chg_m)
    _, cp_unc_r = eval_box_queries(model, tokenizer, think_end_id, rc_cmp_unc, rc_unc_g, max_new_tokens, batch_size, "full", comp_loader, rc_unc_m)

    rev_out = {
        "in_context_selected": score_rev(ic_chg_r, ic_unc_r, ics_recs),
        "uncompressed_box": score_rev(rw_chg_r, rw_unc_r, raw_recs),
        "compressed_box": score_rev(cp_chg_r, cp_unc_r, cmp_recs),
    }

    for p in list(bdir.glob("*.pt")) + list(cdir.glob("*.pt")):
        p.unlink(missing_ok=True)

    res = {
        "compressed_preset": comp_preset_name,
        "mean_uncompressed_bytes": int(sum(x["file_bytes"] for x in raw_stats) / len(raw_stats)),
        "mean_compressed_bytes": int(sum(x["file_bytes"] for x in comp_stats) / len(comp_stats)),
        "mean_ingest_ms": round(sum(x["ingest_ms"] for x in raw_stats) / len(raw_stats), 2),
        "silence": sil,
        "seq": {"no_manual_N8": metric_with_ci(nm_agg["hits"], nm_agg["total"]), "by_n": seq_by_n},
        "revision": rev_out,
    }
    (out_dir / "blind_seq_rev_silence_summary.json").write_text(json.dumps(res, indent=2))
    (out_dir / "blind_seq_rev_silence_preds.json").write_text(json.dumps({
        "no_manual": nm_recs, "in_context_selected": ics_recs,
        "uncompressed_box": raw_recs, "compressed_box": cmp_recs,
        "rev_ic_chg": ic_chg_r, "rev_ic_unc": ic_unc_r,
        "rev_raw_chg": rw_chg_r, "rev_raw_unc": rw_unc_r,
        "rev_cmp_chg": cp_chg_r, "rev_cmp_unc": cp_unc_r,
    }, indent=2))
    print("\n=== BLIND SEQ/REV/SILENCE SUMMARY ===", flush=True)
    print(json.dumps(res, indent=2), flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", type=str, default="runs/v3/bench_blind_test.json")
    parser.add_argument("--out-dir", type=str, default="runs/v3/phase6_blind")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "bf16"])
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--suite", type=str, required=True, choices=["pairs", "seq_rev_silence"])
    parser.add_argument("--methods", nargs="+", default=["in_context_single", "uncompressed_box"])
    parser.add_argument("--comp-preset", type=str, default="kv4_dn_shared")
    parser.add_argument("--pair-start", type=int, default=0)
    parser.add_argument("--pair-end", type=int, default=None)
    args = parser.parse_args()

    raw = Path(args.bench).read_text()
    sha = hashlib.sha256(raw.encode()).hexdigest()
    assert sha == EXPECTED_BLIND_SHA256, f"bench_blind_test.json SHA mismatch: {sha}"
    bench = json.loads(raw)
    print(f"Verified FROZEN blind_test sha256={sha}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dt = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    think_end_id = resolve_think_end_token_id(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dt, device_map="auto", trust_remote_code=True)
    model.eval()
    print(f"Loaded {args.model} ({args.dtype}) in {time.perf_counter()-t0:.1f}s", flush=True)

    if args.suite == "pairs":
        selected_pairs = bench["pairs"][args.pair_start : args.pair_end]
        raw_boxes_dir = out_dir / "_raw_pair_boxes"
        comp_dir = out_dir / "_comp_pair_boxes"
        raw_boxes_dir.mkdir(parents=True, exist_ok=True)
        comp_dir.mkdir(parents=True, exist_ok=True)

        box_methods = [m for m in args.methods if m not in ("no_manual", "in_context_single")]
        shared_dn_anchor = None
        need_attn = False
        for m in box_methods:
            if m != "uncompressed_box":
                cfg = PRESETS[m]
                if cfg.dn_mode == "shared" and shared_dn_anchor is None:
                    apath = raw_boxes_dir / "_shared_dn_anchor.pt"
                    build_shared_dn_anchor(model, tokenizer, apath)
                    shared_dn_anchor = torch.load(apath, map_location="cpu", weights_only=False)
                if cfg.kv_retain < 0.999 and cfg.kv_salience == "attn":
                    need_attn = True

        raw_stats_map: Dict[str, Dict[str, Any]] = {}
        attn_sal_map: Dict[str, Dict[int, torch.Tensor] | None] = {}
        if box_methods:
            print(f"Prefilling {2*len(selected_pairs)} blind_test manual boxes...", flush=True)
            for pair in selected_pairs:
                pid = pair["pair_id"]
                for tag in ("a", "b"):
                    bkey = f"{pid}_{tag.upper()}"
                    bp = raw_boxes_dir / f"{bkey}.pt"
                    pref_txt, _, _ = split_prefix_suffix(tokenizer, pair[f"manual_{tag}"], pair["queries"][0]["prompt"], True)
                    pref_ids = tokenizer(pref_txt, return_tensors="pt")["input_ids"].to(model.device)
                    raw_stats_map[bkey] = prefill_and_save_box(model, pref_ids, bp)
                    if need_attn:
                        attn_sal_map[bkey] = compute_prefix_attn_salience(model, pref_ids)

        results = {}
        for m in args.methods:
            results[m] = eval_pairs_method(
                method=m, model=model, tokenizer=tokenizer, think_end_id=think_end_id,
                pairs=selected_pairs, raw_boxes_dir=raw_boxes_dir, comp_dir=comp_dir,
                out_dir=out_dir, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
                shared_dn_anchor=shared_dn_anchor, attn_sal_map=attn_sal_map, raw_stats_map=raw_stats_map,
            )

        for p in raw_boxes_dir.glob("*.pt"):
            p.unlink(missing_ok=True)
        (out_dir / "blind_pairs_summary.json").write_text(json.dumps(results, indent=2))
    else:
        run_seq_rev_silence(
            model=model, tokenizer=tokenizer, think_end_id=think_end_id,
            bench=bench, comp_preset_name=args.comp_preset, out_dir=out_dir,
            max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
        )

    print("PHASE6_DONE", flush=True)


if __name__ == "__main__":
    main()
