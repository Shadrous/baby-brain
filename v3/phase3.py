"""Phase 3 — Sequential Multi-Tool Library (N=1,2,4,8), Selective Revision, & Silence Control.

Evaluates on `dev` (or `blind_test` in Phase 6 when explicitly passed):
- Suite 2 (seq): `no_manual`, `in_context_all` (N=1,2,4,8), `in_context_selected`,
  `box_routed` (modular 1-box-per-tool, raw text discarded), and `box_accumulated`
  (monolithic single-pass sequential state across N manuals, N=1,2,4,8).
- Suite 3 (revision): 4 single-rule revisions (`v1 -> v2`), measuring `changed_acc`,
  `stale_v1_rate`, `unchanged_acc`, and `other_tools_acc` for `in_context_selected`,
  `box_routed` (overwrite 1 box only), and `in_context_all_revised`.
- Silence Control: mean token NLL & perplexity on 6 unrelated English prose passages
  with `no_box` vs `with_box` (loaded tool box) vs `with_raw_manual`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .box import generate_from_boxes_batch, load_box, prefill_and_save_box
from .phase1 import (
    build_prompt,
    generate_batch,
    resolve_think_end_token_id,
    split_thinking_and_answer,
)
from .phase2a import SEP, split_prefix_suffix


def build_multi_manual_prompt(
    tokenizer: Any,
    manuals: List[str],
    query_prompt: str,
    enable_thinking: bool = True,
) -> str:
    joined = "\n\n===\n\n".join(manuals)
    return build_prompt(tokenizer, joined, query_prompt, enable_thinking=enable_thinking)


@torch.inference_mode()
def compute_prose_nll(
    model: Any,
    tokenizer: Any,
    passages: List[str],
    box_path: Optional[Path] = None,
    raw_manual: Optional[str] = None,
    ablation: str = "full",
    cache_loader: Optional[Callable] = None,
) -> Dict[str, Any]:
    """Compute exact token-level mean NLL and perplexity on unrelated English prose."""
    device = model.device
    total_nll = 0.0
    total_toks = 0
    per_passage = []

    for txt in passages:
        # Format prose cleanly as a continuation after separator if conditioned on box/manual
        if box_path is not None:
            if cache_loader is not None:
                cache, _ = cache_loader(box_path, model.config, device, model.dtype)
            else:
                cache, _ = load_box(
                    box_path, model.config, device=device, batch_size=1, ablation=ablation, model_dtype=model.dtype
                )
            eff_pref = 0
            for lyr in cache.layers:
                if hasattr(lyr, "keys") and not hasattr(lyr, "recurrent_states"):
                    eff_pref = int(lyr.keys.shape[2])
                    break
            # Add a brief prose-switch cue so the model knows this is unrelated text
            cue = "Read the following unrelated paragraph:\n"
            cue_ids = tokenizer(cue, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            prose_ids = tokenizer(txt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            suff_ids = torch.cat([cue_ids, prose_ids], dim=1)
            c_len = cue_ids.shape[1]
            s_len = suff_ids.shape[1]
            am = torch.ones((1, eff_pref + s_len), dtype=torch.long, device=device)
            cp = torch.arange(eff_pref, eff_pref + s_len, device=device)
            out = model(input_ids=suff_ids, attention_mask=am, cache_position=cp, past_key_values=cache, use_cache=False)
            # Score ONLY prose tokens (predicted by positions c_len-1 .. s_len-2)
            logits = out.logits[0, c_len - 1 : s_len - 1, :].float()
            targets = prose_ids[0]
        elif raw_manual is not None:
            pref_txt, _, _ = split_prefix_suffix(tokenizer, raw_manual, "dummy", True)
            cue = "Read the following unrelated paragraph:\n"
            pref_ids = tokenizer(pref_txt + cue, return_tensors="pt")["input_ids"].to(device)
            prose_ids = tokenizer(txt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            full_ids = torch.cat([pref_ids, prose_ids], dim=1)
            p_len = pref_ids.shape[1]
            out = model(input_ids=full_ids, use_cache=False)
            logits = out.logits[0, p_len - 1 : full_ids.shape[1] - 1, :].float()
            targets = prose_ids[0]
        else:
            cue = "Read the following unrelated paragraph:\n"
            cue_ids = tokenizer(cue, return_tensors="pt")["input_ids"].to(device)
            prose_ids = tokenizer(txt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            full_ids = torch.cat([cue_ids, prose_ids], dim=1)
            c_len = cue_ids.shape[1]
            out = model(input_ids=full_ids, use_cache=False)
            logits = out.logits[0, c_len - 1 : full_ids.shape[1] - 1, :].float()
            targets = prose_ids[0]

        loss = torch.nn.functional.cross_entropy(logits, targets, reduction="sum").item()
        nt = int(targets.numel())
        total_nll += loss
        total_toks += nt
        per_passage.append({"tokens": nt, "mean_nll": round(loss / nt, 4), "ppl": round(math.exp(loss / nt), 3)})

    mean_nll = total_nll / total_toks
    return {
        "total_tokens": total_toks,
        "mean_nll": round(mean_nll, 4),
        "ppl": round(math.exp(mean_nll), 3),
        "per_passage": per_passage,
    }


def eval_text_queries(
    model: Any,
    tokenizer: Any,
    think_end_id: Optional[int],
    prompts: List[str],
    golds: List[str],
    max_new_tokens: int,
    batch_size: int,
    meta: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    records = []
    hits = 0
    exh = 0
    toks = []
    lats = []
    in_toks = []

    for b0 in range(0, len(prompts), batch_size):
        chunk_p = prompts[b0 : b0 + batch_size]
        chunk_g = golds[b0 : b0 + batch_size]
        outs = generate_batch(model, tokenizer, chunk_p, max_new_tokens, True, think_end_id)
        for i, (res, dt_ms, in_t) in enumerate(outs):
            idx = b0 + i
            ok = res["strict"] == chunk_g[i]
            hits += int(ok)
            exh += int(res["budget_exhausted"])
            toks.append(res["out_tokens"])
            lats.append(dt_ms)
            in_toks.append(in_t)
            rec = {
                "idx": idx,
                "gold": chunk_g[i],
                "strict": res["strict"],
                "ok_strict": ok,
                "think_closed": res["think_closed"],
                "budget_exhausted": res["budget_exhausted"],
                "in_tokens": in_t,
                "out_tokens": res["out_tokens"],
                "latency_ms": round(dt_ms, 2),
                "raw_output": res["raw_output"],
            }
            if meta:
                rec.update(meta[idx])
            records.append(rec)

    n = len(prompts)
    agg = {
        "hits": hits,
        "total": n,
        "acc": round(hits / n, 4) if n else 0.0,
        "budget_exhausted": exh,
        "mean_in_tokens": round(sum(in_toks) / n, 1) if n else 0.0,
        "mean_out_tokens": round(sum(toks) / n, 1) if n else 0.0,
        "mean_latency_ms": round(sum(lats) / n, 1) if n else 0.0,
    }
    return agg, records


def eval_box_queries(
    model: Any,
    tokenizer: Any,
    think_end_id: Optional[int],
    items: List[Tuple[Path, str]],
    golds: List[str],
    max_new_tokens: int,
    batch_size: int,
    ablation: str = "full",
    cache_loader: Optional[Callable] = None,
    meta: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    records = []
    hits = 0
    exh = 0
    toks = []
    lats = []
    suff_toks = []

    for b0 in range(0, len(items), batch_size):
        chunk_it = items[b0 : b0 + batch_size]
        chunk_g = golds[b0 : b0 + batch_size]
        gen_tensors, per_ms, slens = generate_from_boxes_batch(
            model=model,
            tokenizer=tokenizer,
            items=chunk_it,
            max_new_tokens=max_new_tokens,
            ablation=ablation,
            cache_loader=cache_loader,
        )
        for i, (gt, sl) in enumerate(zip(gen_tensors, slens)):
            idx = b0 + i
            res = split_thinking_and_answer(gt, tokenizer, True, think_end_id, max_new_tokens)
            ok = res["strict"] == chunk_g[i]
            hits += int(ok)
            exh += int(res["budget_exhausted"])
            toks.append(res["out_tokens"])
            lats.append(per_ms)
            suff_toks.append(sl)
            rec = {
                "idx": idx,
                "gold": chunk_g[i],
                "strict": res["strict"],
                "ok_strict": ok,
                "think_closed": res["think_closed"],
                "budget_exhausted": res["budget_exhausted"],
                "suffix_tokens": sl,
                "out_tokens": res["out_tokens"],
                "latency_ms": round(per_ms, 2),
                "raw_output": res["raw_output"],
            }
            if meta:
                rec.update(meta[idx])
            records.append(rec)

    n = len(items)
    agg = {
        "hits": hits,
        "total": n,
        "acc": round(hits / n, 4) if n else 0.0,
        "budget_exhausted": exh,
        "mean_suffix_tokens": round(sum(suff_toks) / n, 1) if n else 0.0,
        "mean_out_tokens": round(sum(toks) / n, 1) if n else 0.0,
        "mean_latency_ms": round(sum(lats) / n, 1) if n else 0.0,
    }
    return agg, records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", type=str, default="runs/v3/bench_dev.json")
    parser.add_argument("--out-dir", type=str, default="runs/v3/phase3")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "bf16"])
    parser.add_argument("--ablation", type=str, default="full", choices=["full", "kv_only", "deltanet_only"])
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    raw = Path(args.bench).read_text()
    sha = hashlib.sha256(raw.encode()).hexdigest()
    bench = json.loads(raw)
    print(f"Loaded {args.bench} (split={bench['split']}, sha256={sha})", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    boxes_dir = out_dir / "lib_boxes"
    boxes_dir.mkdir(parents=True, exist_ok=True)

    dt = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    think_end_id = resolve_think_end_token_id(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dt, device_map="auto", trust_remote_code=True
    )
    model.eval()
    print(f"Loaded {args.model} ({args.dtype}) in {time.perf_counter()-t0:.1f}s", flush=True)

    library = bench["library"]
    revisions = bench["revisions"]
    prose = bench["silence_prose"]

    # 1. Ingest all 8 library manuals ONCE into 8 modular boxes
    print("\n=== Ingesting 8 Library Manuals into Modular Boxes ===", flush=True)
    lib_box_paths: Dict[str, Path] = {}
    lib_box_stats: List[Dict[str, Any]] = []
    for entry in library:
        tname = entry["tool"]
        pref_txt, _, _ = split_prefix_suffix(tokenizer, entry["manual"], entry["queries"][0]["prompt"], True)
        pref_ids = tokenizer(pref_txt, return_tensors="pt")["input_ids"].to(model.device)
        bpath = boxes_dir / f"tool_{entry['idx']}_{tname}.pt"
        st = prefill_and_save_box(model, pref_ids, bpath)
        st["tool"] = tname
        lib_box_paths[tname] = bpath
        lib_box_stats.append(st)
    mean_box_bytes = sum(s["file_bytes"] for s in lib_box_stats) / len(lib_box_stats)
    mean_ingest_ms = sum(s["ingest_ms"] for s in lib_box_stats) / len(lib_box_stats)
    print(f"Saved 8 boxes: mean {mean_box_bytes/1e6:.2f} MB/box, mean ingest {mean_ingest_ms:.0f} ms", flush=True)

    # 2. Silence Control (fast, ~5 seconds!)
    print("\n=== Silence Control (Unrelated Prose Perplexity) ===", flush=True)
    sil_no_box = compute_prose_nll(model, tokenizer, prose)
    sil_with_box = compute_prose_nll(model, tokenizer, prose, box_path=lib_box_paths[library[0]["tool"]], ablation=args.ablation)
    sil_with_raw = compute_prose_nll(model, tokenizer, prose, raw_manual=library[0]["manual"])
    silence_res = {
        "no_box": sil_no_box,
        "with_box": sil_with_box,
        "with_raw_manual": sil_with_raw,
        "delta_nll_box_vs_nobox": round(sil_with_box["mean_nll"] - sil_no_box["mean_nll"], 4),
        "delta_nll_box_vs_raw": round(sil_with_box["mean_nll"] - sil_with_raw["mean_nll"], 4),
    }
    print(f"  no_box PPL={sil_no_box['ppl']} | with_box PPL={sil_with_box['ppl']} | with_raw PPL={sil_with_raw['ppl']}", flush=True)

    # 3. Suite 2 — Sequential Multi-Tool Library (N=1,2,4,8)
    print("\n=== Suite 2: Sequential Multi-Tool Library (N=1,2,4,8) ===", flush=True)
    all_q_meta = []
    all_golds = []
    prompts_no_manual = []
    prompts_ic_sel = []
    items_box_routed: List[Tuple[Path, str]] = []

    for entry in library:
        tname = entry["tool"]
        for q in entry["queries"]:
            all_q_meta.append({"tool_idx": entry["idx"], "tool": tname, "query_id": q["id"], "cmd": q["cmd"]})
            all_golds.append(q["answer"])
            prompts_no_manual.append(build_prompt(tokenizer, None, q["prompt"], True))
            prompts_ic_sel.append(build_prompt(tokenizer, entry["manual"], q["prompt"], True))
            _, suff, _ = split_prefix_suffix(tokenizer, entry["manual"], q["prompt"], True)
            items_box_routed.append((lib_box_paths[tname], suff))

    # 3a. no_manual (on all 32 queries at N=8)
    print("  [SEQ] Running no_manual (32 queries)...", flush=True)
    nm_agg, nm_recs = eval_text_queries(
        model, tokenizer, think_end_id, prompts_no_manual, all_golds,
        max_new_tokens=512, batch_size=args.batch_size, meta=all_q_meta,
    )
    print(f"    no_manual: {nm_agg['hits']}/{nm_agg['total']} ({100*nm_agg['acc']:.1f}%)", flush=True)

    # 3b. in_context_selected (32 queries -> slice N=1,2,4,8)
    print("  [SEQ] Running in_context_selected (32 queries)...", flush=True)
    ics_agg, ics_recs = eval_text_queries(
        model, tokenizer, think_end_id, prompts_ic_sel, all_golds,
        max_new_tokens=args.max_new_tokens, batch_size=args.batch_size, meta=all_q_meta,
    )
    print(f"    in_context_selected (N=8): {ics_agg['hits']}/{ics_agg['total']} ({100*ics_agg['acc']:.1f}%)", flush=True)

    # 3c. box_routed (32 queries -> slice N=1,2,4,8)
    print(f"  [SEQ] Running box_routed ({args.ablation}, 32 queries)...", flush=True)
    br_agg, br_recs = eval_box_queries(
        model, tokenizer, think_end_id, items_box_routed, all_golds,
        max_new_tokens=args.max_new_tokens, batch_size=args.batch_size, ablation=args.ablation, meta=all_q_meta,
    )
    print(f"    box_routed (N=8): {br_agg['hits']}/{br_agg['total']} ({100*br_agg['acc']:.1f}%)", flush=True)

    # 3d. in_context_all for N in [1, 2, 4, 8]
    def slice_by_n(recs: List[Dict[str, Any]], n_tools: int) -> Dict[str, Any]:
        sub = [r for r in recs if r["tool_idx"] < n_tools]
        h = sum(int(r["ok_strict"]) for r in sub)
        return {
            "hits": h,
            "total": len(sub),
            "acc": round(h / len(sub), 4) if sub else 0.0,
            "mean_latency_ms": round(sum(r["latency_ms"] for r in sub) / len(sub), 1) if sub else 0.0,
        }

    seq_by_n: Dict[str, Any] = {}
    ica_all_recs: Dict[str, List[Dict[str, Any]]] = {}
    for n_tools in [1, 2, 4, 8]:
        if n_tools == 1:
            ica_n_agg = slice_by_n(ics_recs, 1)
            ica_n_agg["mean_in_tokens"] = ics_recs[0]["in_tokens"]
            ica_n_recs = [r for r in ics_recs if r["tool_idx"] < 1]
        else:
            manuals_n = [library[i]["manual"] for i in range(n_tools)]
            p_n, g_n, m_n = [], [], []
            for i in range(n_tools):
                for q in library[i]["queries"]:
                    p_n.append(build_multi_manual_prompt(tokenizer, manuals_n, q["prompt"], True))
                    g_n.append(q["answer"])
                    m_n.append({"tool_idx": i, "tool": library[i]["tool"], "query_id": q["id"]})
            print(f"  [SEQ] Running in_context_all N={n_tools} ({len(p_n)} queries)...", flush=True)
            # Use slightly smaller batch size at N=8 (~2,400 prompt tokens) to avoid T4 OOM
            bs_n = min(args.batch_size, 4 if n_tools >= 8 else args.batch_size)
            ica_n_agg, ica_n_recs = eval_text_queries(
                model, tokenizer, think_end_id, p_n, g_n,
                max_new_tokens=args.max_new_tokens, batch_size=bs_n, meta=m_n,
            )
        ica_all_recs[f"N={n_tools}"] = ica_n_recs
        seq_by_n[f"N={n_tools}"] = {
            "in_context_all": ica_n_agg,
            "in_context_selected": slice_by_n(ics_recs, n_tools),
            "box_routed": slice_by_n(br_recs, n_tools),
            "box_routed_total_bytes": int(sum(lib_box_stats[i]["file_bytes"] for i in range(n_tools))),
        }
        print(
            f"    [N={n_tools}] in_ctx_all={100*ica_n_agg['acc']:.1f}% | "
            f"in_ctx_sel={100*seq_by_n[f'N={n_tools}']['in_context_selected']['acc']:.1f}% | "
            f"box_routed={100*seq_by_n[f'N={n_tools}']['box_routed']['acc']:.1f}%",
            flush=True,
        )

    # 4. Suite 3 — Selective Single-Rule Revision (4 target tools)
    print("\n=== Suite 3: Selective Single-Rule Revision (4 target tools) ===", flush=True)
    rev_box_chg_items, rev_box_chg_golds, rev_box_chg_v1, rev_box_chg_meta = [], [], [], []
    rev_box_unchg_items, rev_box_unchg_golds, rev_box_unchg_meta = [], [], []
    rev_ic_chg_prompts, rev_ic_unchg_prompts = [], []
    rev_ingest_ms = []

    for rev in revisions:
        tname = rev["tool"]
        tidx = rev["target_idx"]
        # Re-read ONLY manual_v2 ONCE to overwrite ONLY target tool's box
        pref_v2, _, _ = split_prefix_suffix(tokenizer, rev["manual_v2"], rev["changed_queries"][0]["prompt"], True)
        pref_v2_ids = tokenizer(pref_v2, return_tensors="pt")["input_ids"].to(model.device)
        bpath_v2 = boxes_dir / f"tool_{tidx}_{tname}_v2.pt"
        st_v2 = prefill_and_save_box(model, pref_v2_ids, bpath_v2)
        rev_ingest_ms.append(st_v2["ingest_ms"])

        for q in rev["changed_queries"]:
            _, suff, _ = split_prefix_suffix(tokenizer, rev["manual_v2"], q["prompt"], True)
            rev_box_chg_items.append((bpath_v2, suff))
            rev_box_chg_golds.append(q["ans_v2"])
            rev_box_chg_v1.append(q["ans_v1"])
            rev_box_chg_meta.append({"rev_id": rev["rev_id"], "tool": tname, "flipped_axis": rev["flipped_axis"], "query_id": q["id"], "ans_v1": q["ans_v1"]})
            rev_ic_chg_prompts.append(build_prompt(tokenizer, rev["manual_v2"], q["prompt"], True))

        for q in rev["unchanged_queries"]:
            _, suff, _ = split_prefix_suffix(tokenizer, rev["manual_v2"], q["prompt"], True)
            rev_box_unchg_items.append((bpath_v2, suff))
            rev_box_unchg_golds.append(q["answer"])
            rev_box_unchg_meta.append({"rev_id": rev["rev_id"], "tool": tname, "flipped_axis": rev["flipped_axis"], "query_id": q["id"]})
            rev_ic_unchg_prompts.append(build_prompt(tokenizer, rev["manual_v2"], q["prompt"], True))

    print("  [REV] Evaluating box_routed changed (16) & unchanged (16)...", flush=True)
    br_chg_agg, br_chg_recs = eval_box_queries(
        model, tokenizer, think_end_id, rev_box_chg_items, rev_box_chg_golds,
        args.max_new_tokens, args.batch_size, ablation=args.ablation, meta=rev_box_chg_meta,
    )
    br_stale = sum(1 for r, v1 in zip(br_chg_recs, rev_box_chg_v1) if r["strict"] == v1)
    br_chg_agg["stale_v1_hits"] = br_stale
    br_chg_agg["stale_v1_rate"] = round(br_stale / len(br_chg_recs), 4)

    br_unchg_agg, br_unchg_recs = eval_box_queries(
        model, tokenizer, think_end_id, rev_box_unchg_items, rev_box_unchg_golds,
        args.max_new_tokens, args.batch_size, ablation=args.ablation, meta=rev_box_unchg_meta,
    )

    print("  [REV] Evaluating in_context_selected changed (16) & unchanged (16)...", flush=True)
    ic_chg_agg, ic_chg_recs = eval_text_queries(
        model, tokenizer, think_end_id, rev_ic_chg_prompts, rev_box_chg_golds,
        args.max_new_tokens, args.batch_size, meta=rev_box_chg_meta,
    )
    ic_stale = sum(1 for r, v1 in zip(ic_chg_recs, rev_box_chg_v1) if r["strict"] == v1)
    ic_chg_agg["stale_v1_hits"] = ic_stale
    ic_chg_agg["stale_v1_rate"] = round(ic_stale / len(ic_chg_recs), 4)

    ic_unchg_agg, ic_unchg_recs = eval_text_queries(
        model, tokenizer, think_end_id, rev_ic_unchg_prompts, rev_box_unchg_golds,
        args.max_new_tokens, args.batch_size, meta=rev_box_unchg_meta,
    )

    # Other 7 untouched tools across the 4 revision trials (exact slice from untouched boxes/manuals)
    other_br_hits, other_br_tot = 0, 0
    other_ic_hits, other_ic_tot = 0, 0
    for rev in revisions:
        tidx = rev["target_idx"]
        for r in br_recs:
            if r["tool_idx"] != tidx:
                other_br_hits += int(r["ok_strict"])
                other_br_tot += 1
        for r in ics_recs:
            if r["tool_idx"] != tidx:
                other_ic_hits += int(r["ok_strict"])
                other_ic_tot += 1

    revision_res = {
        "mean_revision_ingest_ms": round(sum(rev_ingest_ms) / len(rev_ingest_ms), 2),
        "box_routed": {
            "changed": br_chg_agg,
            "unchanged": br_unchg_agg,
            "other_tools": {
                "hits": other_br_hits,
                "total": other_br_tot,
                "acc": round(other_br_hits / other_br_tot, 4),
            },
        },
        "in_context_selected": {
            "changed": ic_chg_agg,
            "unchanged": ic_unchg_agg,
            "other_tools": {
                "hits": other_ic_hits,
                "total": other_ic_tot,
                "acc": round(other_ic_hits / other_ic_tot, 4),
            },
        },
    }

    summary = {
        "model_id": args.model,
        "dtype": args.dtype,
        "ablation": args.ablation,
        "split": bench["split"],
        "bench_sha256": sha,
        "library_storage": {
            "n_tools": len(library),
            "mean_box_bytes": int(mean_box_bytes),
            "total_8_boxes_bytes": int(sum(s["file_bytes"] for s in lib_box_stats)),
            "mean_ingest_ms": round(mean_ingest_ms, 2),
        },
        "silence": silence_res,
        "seq": {
            "no_manual_N8": nm_agg,
            "by_n": seq_by_n,
        },
        "revision": revision_res,
    }

    (out_dir / "phase3_summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "phase3_preds.json").write_text(json.dumps({
        "no_manual": nm_recs,
        "in_context_selected": ics_recs,
        "box_routed": br_recs,
        "in_context_all": ica_all_recs,
        "rev_box_changed": br_chg_recs,
        "rev_box_unchanged": br_unchg_recs,
        "rev_ic_changed": ic_chg_recs,
        "rev_ic_unchanged": ic_unchg_recs,
    }, indent=2))

    # Clean up box .pt files to keep results directory lightweight
    for p in boxes_dir.glob("*.pt"):
        p.unlink(missing_ok=True)

    print("\n=== PHASE 3 SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("PHASE3_DONE", flush=True)


if __name__ == "__main__":
    main()
