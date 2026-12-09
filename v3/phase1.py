"""Phase 1 — Model Floor Check (In-Context, Zero Training, dev only).

Evaluates Qwen3.5 models on dev/pairs with `no_manual` and `in_context_single`.
Gate 1: pair_acc >= 70% (28/40) and single_acc >= 80% (64/80) on strict final answer.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

EXPECTED_DEV_SHA256 = "bb92cced62fa6c0dce7d5ec480b9c1d028137d4b4ce87e09120a2dd8a3f7f429"
ANSWER_RE = re.compile(r"\b(?:EMPTY|[a-z]:-?\d+(?:,[a-z]:-?\d+)*)\b")


def resolve_think_end_token_id(tokenizer: Any) -> Optional[int]:
    """Return token ID for `</think>` if it exists as a single token in the vocab."""
    tid = tokenizer.convert_tokens_to_ids("</think>")
    if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id:
        return tid
    return None


def split_thinking_and_answer(
    gen_ids: torch.Tensor,
    tokenizer: Any,
    enable_thinking: bool,
    think_end_id: Optional[int],
    max_new_tokens: int,
) -> Dict[str, Any]:
    """Split generated token IDs into thinking vs final answer cleanly before decoding.

    When enable_thinking=True:
      - First tries splitting on `think_end_id` in `gen_ids`.
      - Falls back to splitting on literal `</think>` in `decode(..., skip_special_tokens=False)`.
      - If no end-of-thinking boundary is found: marks `budget_exhausted=True` (when
        len(gen_ids) >= max_new_tokens or unfinished thinking) and returns empty final
        answer so reasoning text can never earn strict or extracted credit.
    """
    ids_list = gen_ids.tolist()
    n_out = len(ids_list)
    raw_with_special = tokenizer.decode(gen_ids, skip_special_tokens=False)
    raw_no_special = tokenizer.decode(gen_ids, skip_special_tokens=True)

    if not enable_thinking:
        final_text = raw_no_special
        if "</think>" in final_text:
            final_text = final_text.split("</think>", 1)[1]
        strict, extracted = normalize_answer(final_text)
        return {
            "raw_output": raw_no_special,
            "final_text": final_text.strip(),
            "strict": strict,
            "extracted": extracted,
            "think_closed": True,
            "budget_exhausted": False,
            "think_tokens": 0,
            "answer_tokens": n_out,
            "out_tokens": n_out,
        }

    # Thinking enabled: locate end-of-thinking boundary
    think_closed = False
    think_tokens = n_out
    answer_tokens = 0
    final_text = ""

    if think_end_id is not None and think_end_id in ids_list:
        idx = ids_list.index(think_end_id)
        think_closed = True
        think_tokens = idx + 1
        ans_ids = gen_ids[idx + 1 :]
        answer_tokens = int(ans_ids.shape[0])
        final_text = tokenizer.decode(ans_ids, skip_special_tokens=True).strip()
    elif "</think>" in raw_with_special:
        think_closed = True
        after = raw_with_special.split("</think>", 1)[1]
        # Strip trailing EOS/special tokens if any
        for tok in [tokenizer.eos_token, "<|im_end|>", "<|endoftext|>"]:
            if tok:
                after = after.replace(tok, "")
        final_text = after.strip()
        answer_tokens = len(tokenizer.encode(final_text, add_special_tokens=False)) if final_text else 0
        think_tokens = max(0, n_out - answer_tokens)

    budget_exhausted = (not think_closed) and (n_out >= max_new_tokens)

    if not think_closed:
        # Never award credit from unclosed reasoning trace
        strict, extracted = "", ""
    else:
        strict, extracted = normalize_answer(final_text)

    return {
        "raw_output": raw_with_special,
        "final_text": final_text,
        "strict": strict,
        "extracted": extracted,
        "think_closed": think_closed,
        "budget_exhausted": budget_exhausted,
        "think_tokens": int(think_tokens),
        "answer_tokens": int(answer_tokens),
        "out_tokens": int(n_out),
    }


def normalize_answer(text: str) -> Tuple[str, str]:
    """Return (strict_clean, extracted_match) from post-</think> final answer text."""
    t = text.strip()
    strict = t.strip("`").strip().strip("\"'").strip()
    if strict.endswith("."):
        strict = strict[:-1].strip()
    matches = ANSWER_RE.findall(t)
    extracted = matches[-1] if matches else strict
    return strict, extracted


def build_prompt(
    tokenizer: Any,
    manual: Optional[str],
    query_prompt: str,
    enable_thinking: bool = False,
) -> str:
    if manual is not None:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a precise command-line execution engine. "
                    "Follow the provided tool manual strictly and output ONLY the exact final result string."
                ),
            },
            {
                "role": "user",
                "content": f"{manual}\n\n---\n\n{query_prompt}",
            },
        ]
    else:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a precise command-line execution engine. "
                    "Output ONLY the exact final result string."
                ),
            },
            {
                "role": "user",
                "content": query_prompt,
            },
        ]

    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    if manual is not None:
        return f"{manual}\n\n---\n\n{query_prompt}\nOutput:"
    return f"{query_prompt}\nOutput:"


@torch.inference_mode()
def generate_batch(
    model: Any,
    tokenizer: Any,
    prompts: List[str],
    max_new_tokens: int,
    enable_thinking: bool,
    think_end_id: Optional[int],
) -> List[Tuple[Dict[str, Any], float, int]]:
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    padded_in_len = int(inputs["input_ids"].shape[1])
    real_in_lens = inputs["attention_mask"].sum(dim=1).tolist()

    t0 = time.perf_counter()
    out_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total_dt_ms = (time.perf_counter() - t0) * 1000.0
    per_item_ms = total_dt_ms / max(1, len(prompts))

    results: List[Tuple[Dict[str, Any], float, int]] = []
    eos_id = tokenizer.eos_token_id
    for i in range(len(prompts)):
        gen_ids = out_ids[i, padded_in_len:]
        # Trim trailing pad/eos after first EOS so out_tokens reflects true generation length
        ids_list = gen_ids.tolist()
        if eos_id is not None and eos_id in ids_list:
            cut = ids_list.index(eos_id) + 1
            gen_ids = gen_ids[:cut]
        parsed = split_thinking_and_answer(
            gen_ids=gen_ids,
            tokenizer=tokenizer,
            enable_thinking=enable_thinking,
            think_end_id=think_end_id,
            max_new_tokens=max_new_tokens,
        )
        results.append((parsed, per_item_ms, int(real_in_lens[i])))
    return results


@torch.inference_mode()
def generate_one(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    max_new_tokens: int,
    enable_thinking: bool,
    think_end_id: Optional[int],
) -> Tuple[Dict[str, Any], float, int]:
    return generate_batch(
        model=model,
        tokenizer=tokenizer,
        prompts=[prompt_text],
        max_new_tokens=max_new_tokens,
        enable_thinking=enable_thinking,
        think_end_id=think_end_id,
    )[0]


def eval_model(
    model_id: str,
    bench: Dict[str, Any],
    out_root: Path,
    enable_thinking: bool,
    max_new_tokens: int,
    skip_no_manual: bool = False,
    batch_size: int = 8,
    max_pairs: Optional[int] = None,
) -> Dict[str, Any]:
    slug = model_id.replace("/", "__") + (f"__think_{max_new_tokens}" if enable_thinking else "__nothink")
    run_dir = out_root / slug
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Loading {model_id} (thinking={enable_thinking}, max_new_tokens={max_new_tokens}, batch_size={batch_size}) ===", flush=True)
    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    think_end_id = resolve_think_end_token_id(tokenizer)
    print(f"Tokenizer </think> token_id={think_end_id}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    load_s = time.perf_counter() - t_load
    print(f"Loaded {model_id} in {load_s:.1f}s (device={model.device}, dtype={model.dtype})", flush=True)

    # Boundary verification + left-padding batch parity check
    if enable_thinking:
        smoke_p1 = build_prompt(tokenizer, None, "What is 2 + 2? Reply with ONLY the number.", enable_thinking=True)
        smoke_p2 = build_prompt(tokenizer, None, "What is 10 + 15 + 3? Reply with ONLY the number.", enable_thinking=True)
        s1_single, dt1, _ = generate_one(model, tokenizer, smoke_p1, 128, True, think_end_id)
        s2_single, dt2, _ = generate_one(model, tokenizer, smoke_p2, 128, True, think_end_id)
        print(
            f"[THINK BOUNDARY CHECK] closed={s1_single['think_closed']} "
            f"think_toks={s1_single['think_tokens']} ans_toks={s1_single['answer_tokens']} "
            f"final={s1_single['final_text']!r} ({dt1:.0f}ms)",
            flush=True,
        )
        if batch_size > 1:
            b_res = generate_batch(model, tokenizer, [smoke_p1, smoke_p2], 128, True, think_end_id)
            parity_ok = (
                b_res[0][0]["strict"] == s1_single["strict"]
                and b_res[1][0]["strict"] == s2_single["strict"]
            )
            print(
                f"[BATCH PARITY CHECK] bs=2 vs bs=1: parity_ok={parity_ok} "
                f"({b_res[0][0]['strict']!r} vs {s1_single['strict']!r}, "
                f"{b_res[1][0]['strict']!r} vs {s2_single['strict']!r})",
                flush=True,
            )
            if not parity_ok:
                print("[BATCH PARITY CHECK] Mismatch detected — falling back to batch_size=1", flush=True)
                batch_size = 1

    pairs = bench["pairs"][:max_pairs] if max_pairs else bench["pairs"]

    # 1. no_manual condition (optional)
    no_manual_records: List[Dict[str, Any]] = []
    nm_summary: Optional[Dict[str, Any]] = None
    if not skip_no_manual:
        nm_strict_hits = 0
        nm_ext_hits = 0
        nm_total = 0
        nm_latencies: List[float] = []
        nm_exhausted = 0

        print(f"[{slug}] Running no_manual on {len(pairs)} pairs...", flush=True)
        for p_idx, pair in enumerate(pairs):
            for q in pair["queries"]:
                prompt_text = build_prompt(tokenizer, None, q["prompt"], enable_thinking=enable_thinking)
                res, dt_ms, in_tok = generate_one(
                    model, tokenizer, prompt_text, max_new_tokens, enable_thinking, think_end_id
                )
                hit_a_s = res["strict"] == q["ans_a"]
                hit_b_s = res["strict"] == q["ans_b"]
                hit_a_e = res["extracted"] == q["ans_a"]
                hit_b_e = res["extracted"] == q["ans_b"]
                nm_strict_hits += int(hit_a_s) + int(hit_b_s)
                nm_ext_hits += int(hit_a_e) + int(hit_b_e)
                nm_total += 2
                nm_exhausted += int(res["budget_exhausted"])
                nm_latencies.append(dt_ms)
                no_manual_records.append({
                    "pair_id": pair["pair_id"],
                    "query_id": q["id"],
                    "ans_a": q["ans_a"],
                    "ans_b": q["ans_b"],
                    "final_text": res["final_text"],
                    "strict": res["strict"],
                    "extracted": res["extracted"],
                    "think_closed": res["think_closed"],
                    "budget_exhausted": res["budget_exhausted"],
                    "hit_a_strict": hit_a_s,
                    "hit_b_strict": hit_b_s,
                    "latency_ms": round(dt_ms, 2),
                    "in_tokens": in_tok,
                    "out_tokens": res["out_tokens"],
                    "think_tokens": res["think_tokens"],
                    "answer_tokens": res["answer_tokens"],
                    "raw_output": res["raw_output"],
                })
        nm_summary = {
            "single_acc_strict": round(nm_strict_hits / nm_total, 4),
            "single_acc_extracted": round(nm_ext_hits / nm_total, 4),
            "pair_acc_strict": 0.0,
            "budget_exhausted_count": nm_exhausted,
            "mean_latency_ms": round(sum(nm_latencies) / len(nm_latencies), 2),
        }

    # 2. in_context_single condition
    ic_records: List[Dict[str, Any]] = []
    by_manual_pair: List[Dict[str, Any]] = []
    ic_single_s = 0
    ic_single_e = 0
    ic_pair_s = 0
    ic_pair_e = 0
    ic_n_pairs = 0
    ic_exhausted = 0
    ic_unclosed = 0
    ic_same_ab = 0
    ic_opp_hits = 0
    ic_latencies: List[float] = []
    ic_out_tokens: List[int] = []
    ic_think_tokens: List[int] = []
    ic_ans_tokens: List[int] = []

    print(f"[{slug}] Running in_context_single on {len(pairs)} manual pairs (batch_size={batch_size})...", flush=True)
    for p_idx, pair in enumerate(pairs):
        mp_pair_s = 0
        mp_single_s = 0
        mp_exhausted = 0
        mp_toks: List[int] = []

        # Build all prompts for this manual pair (A0, B0, A1, B1, ...) and run in batches
        mp_prompts: List[str] = []
        for q in pair["queries"]:
            mp_prompts.append(build_prompt(tokenizer, pair["manual_a"], q["prompt"], enable_thinking=enable_thinking))
            mp_prompts.append(build_prompt(tokenizer, pair["manual_b"], q["prompt"], enable_thinking=enable_thinking))

        mp_outputs: List[Tuple[Dict[str, Any], float, int]] = []
        for b0 in range(0, len(mp_prompts), batch_size):
            chunk = mp_prompts[b0 : b0 + batch_size]
            mp_outputs.extend(
                generate_batch(model, tokenizer, chunk, max_new_tokens, enable_thinking, think_end_id)
            )

        for qi, q in enumerate(pair["queries"]):
            res_a, dt_a, in_a = mp_outputs[2 * qi]
            res_b, dt_b, in_b = mp_outputs[2 * qi + 1]
            ok_a_s = res_a["strict"] == q["ans_a"]
            ok_a_e = res_a["extracted"] == q["ans_a"]
            ok_b_s = res_b["strict"] == q["ans_b"]
            ok_b_e = res_b["extracted"] == q["ans_b"]

            ic_single_s += int(ok_a_s) + int(ok_b_s)
            ic_single_e += int(ok_a_e) + int(ok_b_e)
            ic_pair_s += int(ok_a_s and ok_b_s)
            ic_pair_e += int(ok_a_e and ok_b_e)
            ic_n_pairs += 1

            ex_a = int(res_a["budget_exhausted"])
            ex_b = int(res_b["budget_exhausted"])
            ic_exhausted += ex_a + ex_b
            ic_unclosed += int(not res_a["think_closed"]) + int(not res_b["think_closed"])
            ic_same_ab += int(res_a["strict"] == res_b["strict"])
            ic_opp_hits += int(res_a["strict"] == q["ans_b"]) + int(res_b["strict"] == q["ans_a"])

            ic_latencies.extend([dt_a, dt_b])
            ic_out_tokens.extend([res_a["out_tokens"], res_b["out_tokens"]])
            ic_think_tokens.extend([res_a["think_tokens"], res_b["think_tokens"]])
            ic_ans_tokens.extend([res_a["answer_tokens"], res_b["answer_tokens"]])

            mp_pair_s += int(ok_a_s and ok_b_s)
            mp_single_s += int(ok_a_s) + int(ok_b_s)
            mp_exhausted += ex_a + ex_b
            mp_toks.extend([res_a["out_tokens"], res_b["out_tokens"]])

            ic_records.append({
                "pair_id": pair["pair_id"],
                "tool": pair["tool"],
                "query_id": q["id"],
                "flipped_axes": pair["flipped_axes"],
                "cmd": q["cmd"],
                "input": q["input"],
                "ans_a": q["ans_a"],
                "ans_b": q["ans_b"],
                "final_a": res_a["final_text"],
                "strict_a": res_a["strict"],
                "extracted_a": res_a["extracted"],
                "think_closed_a": res_a["think_closed"],
                "budget_exhausted_a": res_a["budget_exhausted"],
                "ok_a_strict": ok_a_s,
                "ok_a_extracted": ok_a_e,
                "final_b": res_b["final_text"],
                "strict_b": res_b["strict"],
                "extracted_b": res_b["extracted"],
                "think_closed_b": res_b["think_closed"],
                "budget_exhausted_b": res_b["budget_exhausted"],
                "ok_b_strict": ok_b_s,
                "ok_b_extracted": ok_b_e,
                "pair_ok_strict": bool(ok_a_s and ok_b_s),
                "pair_ok_extracted": bool(ok_a_e and ok_b_e),
                "latency_a_ms": round(dt_a, 2),
                "latency_b_ms": round(dt_b, 2),
                "in_tokens_a": in_a,
                "out_tokens_a": res_a["out_tokens"],
                "think_tokens_a": res_a["think_tokens"],
                "answer_tokens_a": res_a["answer_tokens"],
                "in_tokens_b": in_b,
                "out_tokens_b": res_b["out_tokens"],
                "think_tokens_b": res_b["think_tokens"],
                "answer_tokens_b": res_b["answer_tokens"],
                "raw_a": res_a["raw_output"],
                "raw_b": res_b["raw_output"],
            })

        n_q_mp = len(pair["queries"])
        by_manual_pair.append({
            "pair_id": pair["pair_id"],
            "tool": pair["tool"],
            "flipped_axes": pair["flipped_axes"],
            "pair_hits_strict": mp_pair_s,
            "pair_total": n_q_mp,
            "single_hits_strict": mp_single_s,
            "single_total": 2 * n_q_mp,
            "budget_exhausted": mp_exhausted,
            "mean_out_tokens": round(sum(mp_toks) / len(mp_toks), 1),
        })

        print(
            f"  [in_context] {pair['pair_id']} ({pair['tool']}, flipped={pair['flipped_axes']}): "
            f"mp_pair={mp_pair_s}/{n_q_mp} mp_single={mp_single_s}/{2*n_q_mp} exh={mp_exhausted} avg_tok={sum(mp_toks)/len(mp_toks):.0f} | "
            f"CUM pair={ic_pair_s}/{ic_n_pairs} ({100*ic_pair_s/ic_n_pairs:.1f}%) "
            f"single={ic_single_s}/{2*ic_n_pairs} ({100*ic_single_s/(2*ic_n_pairs):.1f}%) exh={ic_exhausted}",
            flush=True,
        )
        # Checkpoint after every manual pair so partial progress is never lost
        (run_dir / "in_context_preds.json").write_text(json.dumps(ic_records, indent=2))

    ic_total_single = 2 * ic_n_pairs
    pair_acc_s = ic_pair_s / ic_n_pairs
    single_acc_s = ic_single_s / ic_total_single
    pair_acc_e = ic_pair_e / ic_n_pairs
    single_acc_e = ic_single_e / ic_total_single

    summary = {
        "model_id": model_id,
        "slug": slug,
        "enable_thinking": enable_thinking,
        "max_new_tokens": max_new_tokens,
        "think_end_token_id": think_end_id,
        "load_s": round(load_s, 2),
        "n_query_pairs": ic_n_pairs,
        "no_manual": nm_summary,
        "in_context_single": {
            "pair_hits_strict": ic_pair_s,
            "pair_total": ic_n_pairs,
            "pair_acc_strict": round(pair_acc_s, 4),
            "single_hits_strict": ic_single_s,
            "single_total": ic_total_single,
            "single_acc_strict": round(single_acc_s, 4),
            "pair_acc_extracted": round(pair_acc_e, 4),
            "single_acc_extracted": round(single_acc_e, 4),
            "same_ab_count": ic_same_ab,
            "same_ab_rate": round(ic_same_ab / ic_n_pairs, 4),
            "opposite_manual_hits": ic_opp_hits,
            "budget_exhausted_count": ic_exhausted,
            "unclosed_think_count": ic_unclosed,
            "mean_latency_ms": round(sum(ic_latencies) / len(ic_latencies), 2),
            "mean_out_tokens": round(sum(ic_out_tokens) / len(ic_out_tokens), 1),
            "max_out_tokens": max(ic_out_tokens),
            "mean_think_tokens": round(sum(ic_think_tokens) / len(ic_think_tokens), 1),
            "mean_answer_tokens": round(sum(ic_ans_tokens) / len(ic_ans_tokens), 1),
            "gate1_pass_strict": bool(pair_acc_s >= 0.70 and single_acc_s >= 0.80),
        },
        "by_manual_pair": by_manual_pair,
    }

    (run_dir / "config.json").write_text(json.dumps({
        "model_id": model_id,
        "enable_thinking": enable_thinking,
        "max_new_tokens": max_new_tokens,
        "skip_no_manual": skip_no_manual,
        "bench_sha256": EXPECTED_DEV_SHA256,
        "max_pairs": max_pairs,
    }, indent=2))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if not skip_no_manual:
        (run_dir / "no_manual_preds.json").write_text(json.dumps(no_manual_records, indent=2))
    (run_dir / "in_context_preds.json").write_text(json.dumps(ic_records, indent=2))

    print(f"=== SUMMARY {slug} ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

    del model
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", type=str, default="runs/v3/bench_dev.json")
    parser.add_argument("--out-dir", type=str, default="runs/v3/phase1")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-4B"],
    )
    parser.add_argument("--thinking", action="store_true", help="Enable thinking mode")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--skip-no-manual", action="store_true", help="Skip no_manual baseline")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-pairs", type=int, default=None)
    args = parser.parse_args()

    bench_path = Path(args.bench)
    raw = bench_path.read_text()
    sha = hashlib.sha256(raw.encode()).hexdigest()
    assert sha == EXPECTED_DEV_SHA256, f"bench_dev.json SHA256 mismatch: {sha} != {EXPECTED_DEV_SHA256}"
    print(f"Verified {bench_path} sha256={sha}", flush=True)
    bench = json.loads(raw)

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    all_summaries = []
    for model_id in args.models:
        s = eval_model(
            model_id=model_id,
            bench=bench,
            out_root=out_root,
            enable_thinking=args.thinking,
            max_new_tokens=args.max_new_tokens,
            skip_no_manual=args.skip_no_manual,
            batch_size=args.batch_size,
            max_pairs=args.max_pairs,
        )
        all_summaries.append(s)

    (out_root / "summary_latest.json").write_text(json.dumps(all_summaries, indent=2))
    print("\n=== ALL PHASE 1 MODELS COMPLETE ===", flush=True)
    for s in all_summaries:
        ic = s["in_context_single"]
        print(
            f"  {s['slug']}: pair={ic['pair_hits_strict']}/{ic['pair_total']} ({100*ic['pair_acc_strict']:.1f}%) "
            f"single={ic['single_hits_strict']}/{ic['single_total']} ({100*ic['single_acc_strict']:.1f}%) "
            f"exhausted={ic['budget_exhausted_count']}/{ic['single_total']} "
            f"avg_tok={ic['mean_out_tokens']} avg_ms={ic['mean_latency_ms']} | "
            f"GATE1_STRICT={'PASS' if ic['gate1_pass_strict'] else 'FAIL'}",
            flush=True,
        )
    print("PHASE1_DONE", flush=True)


if __name__ == "__main__":
    main()
