"""Phase 1 Diagnostics (Steps 2 & 3) on Qwen3.5-4B (dev split only).

Step 2: Isolated single-operation probes (filter, shift, sort+tie, flag_r reverse,
        flag_r dedup, slice) and 2-operation composition probes (pipe_order,
        flag_r+slice, sort+slice) derived from dev cases.
Step 3: Structured stage-by-stage trace scaffold on the exact 40 dev pairs (80 queries),
        scoring FINAL and every intermediate stage (STEP1..STEP5) separately.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .dsl import (
    Command,
    ToolSpec,
    execute,
    format_items,
    parse_items,
)

EXPECTED_DEV_SHA256 = "bb92cced62fa6c0dce7d5ec480b9c1d028137d4b4ce87e09120a2dd8a3f7f429"
ANSWER_RE = re.compile(r"\b(?:EMPTY|[a-z]:-?\d+(?:,[a-z]:-?\d+)*)\b")


def parse_cmd_cli(cli: str) -> Command:
    toks = cli.strip().split()
    tool = toks[0]
    min_val = None
    shift = None
    flag_r = False
    take = None
    i = 1
    while i < len(toks):
        t = toks[i]
        if t == "--min":
            min_val = int(toks[i + 1])
            i += 2
        elif t == "--shift":
            shift = int(toks[i + 1])
            i += 2
        elif t == "-r":
            flag_r = True
            i += 1
        elif t == "--take":
            take = int(toks[i + 1])
            i += 2
        else:
            raise ValueError(f"Unknown token {t} in {cli}")
    return Command(tool=tool, min_val=min_val, shift=shift, flag_r=flag_r, take=take)


def _sort_items(items: List[Tuple[str, int]], descending: bool, tie_break: str) -> List[Tuple[str, int]]:
    out = sorted(items, key=lambda kv: kv[0], reverse=(tie_break == "KEY_DESC"))
    out = sorted(out, key=lambda kv: kv[1], reverse=descending)
    return out


def _dedup_values(items: List[Tuple[str, int]]) -> List[Tuple[str, int]]:
    seen = set()
    res = []
    for k, v in items:
        if v not in seen:
            seen.add(v)
            res.append((k, v))
    return res


def execute_trace(spec: ToolSpec, cmd: Command, raw_input: str) -> Dict[str, str]:
    """Return exact intermediate lists after each of the 5 manual stages + FINAL."""
    items = parse_items(raw_input)

    def do_filter(xs: List[Tuple[str, int]]) -> List[Tuple[str, int]]:
        if cmd.min_val is None:
            return list(xs)
        return [(k, v) for (k, v) in xs if v >= cmd.min_val]

    def do_shift(xs: List[Tuple[str, int]]) -> List[Tuple[str, int]]:
        if cmd.shift is None:
            return list(xs)
        return [(k, v + cmd.shift) for (k, v) in xs]

    if spec.pipe_order == "FILTER_BEFORE_SHIFT":
        s1 = do_filter(items)
        s2 = do_shift(s1)
    else:
        s1 = do_shift(items)
        s2 = do_filter(s1)

    # Step 3: Sort by default_sort + tie_break
    s3 = _sort_items(s2, descending=(spec.default_sort == "DESC"), tie_break=spec.tie_break)

    # Step 4: Flag -r
    if cmd.flag_r:
        if spec.flag_r == "REVERSE_SORT":
            s4 = _sort_items(s3, descending=(spec.default_sort != "DESC"), tie_break=spec.tie_break)
        else:
            s4 = _dedup_values(s3)
    else:
        s4 = list(s3)

    # Step 5: --take K
    if cmd.take is not None:
        if spec.slice_end == "FIRST_K":
            s5 = s4[: cmd.take]
        else:
            s5 = s4[-cmd.take :] if cmd.take > 0 else []
    else:
        s5 = list(s4)

    res = {
        "STEP1": format_items(s1),
        "STEP2": format_items(s2),
        "STEP3": format_items(s3),
        "STEP4": format_items(s4),
        "STEP5": format_items(s5),
        "FINAL": format_items(s5),
    }
    gold = execute(spec, cmd, raw_input)
    assert res["FINAL"] == gold, f"Trace mismatch: {res['FINAL']} != {gold}"
    return res


def clean_val(s: str) -> str:
    s = s.strip().strip("`").strip().strip("\"'").strip()
    if s.endswith("."):
        s = s[:-1].strip()
    m = ANSWER_RE.findall(s)
    return m[-1] if m else s


def parse_structured_trace(raw_text: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for line in raw_text.splitlines():
        line = line.strip()
        m = re.match(r"^(STEP[1-5]|FINAL)\s*:\s*(.*)$", line, re.IGNORECASE)
        if m:
            key = m.group(1).upper()
            out[key] = clean_val(m.group(2))
    if "FINAL" not in out:
        # Fallback to last valid DSL match
        matches = ANSWER_RE.findall(raw_text)
        out["FINAL"] = matches[-1] if matches else raw_text.strip()
    return out


def build_probes(bench: Dict[str, Any], seed: int = 1234) -> Dict[str, List[Dict[str, Any]]]:
    """Build targeted 1-op and 2-op probes from dev manuals & cases where each op matters."""
    rng = random.Random(seed)
    manuals: List[Tuple[str, ToolSpec, str]] = []
    for p in bench["pairs"]:
        manuals.append((p["pair_id"] + "_A", ToolSpec.from_dict(p["spec_a"]), p["manual_a"]))
        manuals.append((p["pair_id"] + "_B", ToolSpec.from_dict(p["spec_b"]), p["manual_b"]))

    probes: Dict[str, List[Dict[str, Any]]] = {
        "1op_filter": [],
        "1op_shift": [],
        "1op_sort_tie": [],
        "1op_flag_r_reverse": [],
        "1op_flag_r_dedup": [],
        "1op_slice": [],
        "2op_pipe_order": [],
        "2op_r_then_slice": [],
        "2op_sort_then_slice": [],
    }

    keys_pool = list("abcdefghkmnpqrstwxyz")

    def sample_list_with_ties(n: int = 4) -> List[Tuple[str, int]]:
        ks = rng.sample(keys_pool, n)
        vs = [rng.randint(2, 7) for _ in range(n)]
        vs[1] = vs[0]
        # Ensure at least two distinct values
        if len(set(vs)) == 1:
            vs[-1] = vs[0] + 1
        rng.shuffle(vs)
        return list(zip(ks, vs))

    for mid, spec, manual in manuals:
        # 1. op_filter: values strictly on both sides of M
        for _ in range(50):
            items = sample_list_with_ties(4)
            m_val = rng.randint(3, 6)
            kept = [(k, v) for k, v in items if v >= m_val]
            if 0 < len(kept) < len(items):
                inp = format_items(items)
                gold = format_items(kept)
                probes["1op_filter"].append({
                    "id": f"filter_{mid}",
                    "manual": manual,
                    "prompt": (
                        f"Apply ONLY the `--min {m_val}` filter operation from the `{spec.name}` manual "
                        f"(do NOT shift, sort, reverse, dedup, or slice; preserve original order).\n"
                        f"Input: `{inp}`\n"
                        f"Reply with ONLY the resulting `key:int` list (or `EMPTY`)."
                    ),
                    "gold": gold,
                })
                break

        # 2. op_shift
        items = sample_list_with_ties(4)
        sh = rng.choice([1, 2])
        inp = format_items(items)
        gold = format_items([(k, v + sh) for k, v in items])
        probes["1op_shift"].append({
            "id": f"shift_{mid}",
            "manual": manual,
            "prompt": (
                f"Apply ONLY the `--shift {sh}` operation from the `{spec.name}` manual "
                f"(do NOT filter, sort, reverse, dedup, or slice; preserve original order).\n"
                f"Input: `{inp}`\n"
                f"Reply with ONLY the resulting `key:int` list."
            ),
            "gold": gold,
        })

        # 3. op_sort_tie: list with actual ties where sort direction & tie-break both matter
        for _ in range(50):
            items = sample_list_with_ties(4)
            gold_items = _sort_items(items, descending=(spec.default_sort == "DESC"), tie_break=spec.tie_break)
            alt_tie = _sort_items(items, descending=(spec.default_sort == "DESC"),
                                  tie_break=("KEY_DESC" if spec.tie_break == "KEY_ASC" else "KEY_ASC"))
            if format_items(gold_items) != format_items(alt_tie) and format_items(gold_items) != format_items(items):
                probes["1op_sort_tie"].append({
                    "id": f"sort_{mid}",
                    "manual": manual,
                    "prompt": (
                        f"Apply ONLY Step 3 (sorting and tie-breaking) from the `{spec.name}` manual "
                        f"(no `-r`, no `--take`).\n"
                        f"Input: `{format_items(items)}`\n"
                        f"Reply with ONLY the sorted `key:int` list."
                    ),
                    "gold": format_items(gold_items),
                })
                break

        # 4 & 5. op_flag_r (reverse or dedup depending on manual) on an already-sorted list with ties
        for _ in range(50):
            items = sample_list_with_ties(4)
            s3 = _sort_items(items, descending=(spec.default_sort == "DESC"), tie_break=spec.tie_break)
            if spec.flag_r == "REVERSE_SORT":
                s4 = _sort_items(s3, descending=(spec.default_sort != "DESC"), tie_break=spec.tie_break)
                # Ensure reversing value sort != naive list reversal (due to tie_break)
                if format_items(s4) != format_items(list(reversed(s3))) and format_items(s4) != format_items(s3):
                    probes["1op_flag_r_reverse"].append({
                        "id": f"flagr_rev_{mid}",
                        "manual": manual,
                        "prompt": (
                            f"The list below is ALREADY sorted by Step 3 of the `{spec.name}` manual. "
                            f"Now apply ONLY Step 4 (flag `-r`) according to the manual.\n"
                            f"Already-sorted list: `{format_items(s3)}`\n"
                            f"Reply with ONLY the resulting `key:int` list."
                        ),
                        "gold": format_items(s4),
                    })
                    break
            else:
                s4 = _dedup_values(s3)
                if len(s4) < len(s3):
                    probes["1op_flag_r_dedup"].append({
                        "id": f"flagr_dedup_{mid}",
                        "manual": manual,
                        "prompt": (
                            f"The list below is ALREADY sorted by Step 3 of the `{spec.name}` manual. "
                            f"Now apply ONLY Step 4 (flag `-r`) according to the manual.\n"
                            f"Already-sorted list: `{format_items(s3)}`\n"
                            f"Reply with ONLY the resulting `key:int` list."
                        ),
                        "gold": format_items(s4),
                    })
                    break

        # 6. op_slice: already-sorted 5-item list, --take 2 or 3
        items = sample_list_with_ties(5)
        s3 = _sort_items(items, descending=(spec.default_sort == "DESC"), tie_break=spec.tie_break)
        k_take = rng.choice([2, 3])
        s5 = s3[:k_take] if spec.slice_end == "FIRST_K" else s3[-k_take:]
        probes["1op_slice"].append({
            "id": f"slice_{mid}",
            "manual": manual,
            "prompt": (
                f"The list below is ALREADY sorted. Apply ONLY Step 5 (`--take {k_take}`) "
                f"from the `{spec.name}` manual.\n"
                f"Already-sorted list: `{format_items(s3)}`\n"
                f"Reply with ONLY the resulting `key:int` list."
            ),
            "gold": format_items(s5),
        })

        # 7. 2op_pipe_order: --min M and --shift S where order strictly matters
        for _ in range(100):
            items = sample_list_with_ties(4)
            m_val = rng.randint(4, 6)
            sh = rng.choice([1, 2])
            f_then_s = [(k, v + sh) for k, v in items if v >= m_val]
            s_then_f = [(k, v + sh) for k, v in items if (v + sh) >= m_val]
            if f_then_s and s_then_f and format_items(f_then_s) != format_items(s_then_f):
                gold = format_items(f_then_s if spec.pipe_order == "FILTER_BEFORE_SHIFT" else s_then_f)
                probes["2op_pipe_order"].append({
                    "id": f"pipe2_{mid}",
                    "manual": manual,
                    "prompt": (
                        f"Apply ONLY Steps 1 and 2 (`--min {m_val}` and `--shift {sh}`) in the order specified "
                        f"by the `{spec.name}` manual (do NOT sort, reverse, dedup, or slice; preserve original order).\n"
                        f"Input: `{format_items(items)}`\n"
                        f"Reply with ONLY the resulting `key:int` list."
                    ),
                    "gold": gold,
                })
                break

        # 8. 2op_r_then_slice: already-sorted 5-item list, apply -r THEN --take K
        for _ in range(50):
            items = sample_list_with_ties(5)
            s3 = _sort_items(items, descending=(spec.default_sort == "DESC"), tie_break=spec.tie_break)
            k_take = 2
            if spec.flag_r == "REVERSE_SORT":
                s4 = _sort_items(s3, descending=(spec.default_sort != "DESC"), tie_break=spec.tie_break)
            else:
                s4 = _dedup_values(s3)
            s5 = s4[:k_take] if spec.slice_end == "FIRST_K" else s4[-k_take:]
            # Ensure slicing before -r gives a different result than -r before slicing
            s_first = s3[:k_take] if spec.slice_end == "FIRST_K" else s3[-k_take:]
            if spec.flag_r == "REVERSE_SORT":
                wrong = _sort_items(s_first, descending=(spec.default_sort != "DESC"), tie_break=spec.tie_break)
            else:
                wrong = _dedup_values(s_first)
            if format_items(s5) != format_items(wrong):
                probes["2op_r_then_slice"].append({
                    "id": f"rslice2_{mid}",
                    "manual": manual,
                    "prompt": (
                        f"The list below is ALREADY sorted by Step 3 of the `{spec.name}` manual. "
                        f"Apply ONLY Step 4 (`-r`) followed by Step 5 (`--take {k_take}`) according to the manual.\n"
                        f"Already-sorted list: `{format_items(s3)}`\n"
                        f"Reply with ONLY the resulting `key:int` list."
                    ),
                    "gold": format_items(s5),
                })
                break

        # 9. 2op_sort_then_slice: unsorted 5-item list with ties, apply Step 3 (sort) + Step 5 (--take 2)
        items = sample_list_with_ties(5)
        s3 = _sort_items(items, descending=(spec.default_sort == "DESC"), tie_break=spec.tie_break)
        s5 = s3[:2] if spec.slice_end == "FIRST_K" else s3[-2:]
        probes["2op_sort_then_slice"].append({
            "id": f"sortslice2_{mid}",
            "manual": manual,
            "prompt": (
                f"Apply ONLY Step 3 (sort with tie-breaking) followed by Step 5 (`--take 2`) "
                f"from the `{spec.name}` manual (no filter, no shift, no `-r`).\n"
                f"Input: `{format_items(items)}`\n"
                f"Reply with ONLY the resulting `key:int` list."
            ),
            "gold": format_items(s5),
        })

    return probes


def build_chat(tokenizer: Any, manual: str, user_text: str) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise command-line execution engine. "
                "Follow the provided tool manual strictly."
            ),
        },
        {
            "role": "user",
            "content": f"{manual}\n\n---\n\n{user_text}",
        },
    ]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def gen_one(model: Any, tokenizer: Any, prompt: str, max_new_tokens: int) -> Tuple[str, float]:
    import torch
    with torch.inference_mode():
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        in_len = inputs["input_ids"].shape[1]
        t0 = time.perf_counter()
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0
        txt = tokenizer.decode(out[0, in_len:], skip_special_tokens=True)
        return txt, dt


def make_trace_user_prompt(cmd_cli: str, raw_input: str) -> str:
    tool = cmd_cli.split()[0]
    return (
        f"Execute the command according to the manual for `{tool}`.\n"
        f"Command: `{cmd_cli}`\n"
        f"Input: `{raw_input}`\n\n"
        f"Emit the exact `key:int` list (or `EMPTY`) after each of the 5 pipeline stages in the manual, "
        f"using ONLY these 6 lines and no other text:\n"
        f"STEP1: <list after step 1>\n"
        f"STEP2: <list after step 2>\n"
        f"STEP3: <list after step 3 (sort with default_sort and tie-break)>\n"
        f"STEP4: <list after step 4 (flag -r if present, else unchanged)>\n"
        f"STEP5: <list after step 5 (--take K if present, else unchanged)>\n"
        f"FINAL: <same as STEP5>"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", type=str, default="runs/v3/bench_dev.json")
    parser.add_argument("--out-dir", type=str, default="runs/v3/phase1_diag")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--dry-run", action="store_true", help="Verify probes and traces locally without GPU")
    args = parser.parse_args()

    raw = Path(args.bench).read_text()
    sha = hashlib.sha256(raw.encode()).hexdigest()
    assert sha == EXPECTED_DEV_SHA256, f"SHA mismatch: {sha}"
    bench = json.loads(raw)

    # Verify execute_trace on all 80 dev queries
    n_checked = 0
    for p in bench["pairs"]:
        sa = ToolSpec.from_dict(p["spec_a"])
        sb = ToolSpec.from_dict(p["spec_b"])
        for q in p["queries"]:
            cmd = parse_cmd_cli(q["cmd"])
            ta = execute_trace(sa, cmd, q["input"])
            tb = execute_trace(sb, cmd, q["input"])
            assert ta["FINAL"] == q["ans_a"]
            assert tb["FINAL"] == q["ans_b"]
            n_checked += 2
    probes = build_probes(bench)
    print(f"Verified execute_trace on {n_checked} dev queries.", flush=True)
    for k, v in probes.items():
        print(f"  Probe {k:20s}: {len(v)} cases", flush=True)

    if args.dry_run:
        print("DRY RUN PASSED.")
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Loading {args.model} ===", flush=True)
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    print(f"Loaded {args.model} in {time.perf_counter()-t0:.1f}s", flush=True)

    # === STEP 2: Isolated 1-op & 2-op probes ===
    probe_summary: Dict[str, Any] = {}
    probe_records: Dict[str, List[Dict[str, Any]]] = {}

    print("\n=== STEP 2: Isolated 1-op & 2-op Probes ===", flush=True)
    for pname, cases in probes.items():
        hits = 0
        recs = []
        for c in cases:
            prompt = build_chat(tokenizer, c["manual"], c["prompt"])
            raw_out, dt = gen_one(model, tokenizer, prompt, max_new_tokens=64)
            pred = clean_val(raw_out)
            ok = pred == c["gold"]
            hits += int(ok)
            recs.append({
                "id": c["id"],
                "gold": c["gold"],
                "pred": pred,
                "raw": raw_out,
                "ok": ok,
                "latency_ms": round(dt, 1),
            })
        acc = hits / len(cases) if cases else 0.0
        probe_summary[pname] = {"hits": hits, "total": len(cases), "acc": round(acc, 4)}
        probe_records[pname] = recs
        print(f"  [PROBE] {pname:20s}: {hits:2d}/{len(cases):2d} ({100*acc:5.1f}%)", flush=True)

    (out_dir / "step2_probes_summary.json").write_text(json.dumps(probe_summary, indent=2))
    (out_dir / "step2_probes_preds.json").write_text(json.dumps(probe_records, indent=2))

    # === STEP 3: Structured Stage-by-Stage Trace on all 40 dev pairs ===
    print("\n=== STEP 3: Structured Stage-by-Stage Trace (40 dev pairs = 80 queries) ===", flush=True)
    stages = ["STEP1", "STEP2", "STEP3", "STEP4", "STEP5", "FINAL"]
    stage_hits = Counter()
    cond_hits = Counter()
    cond_total = Counter()
    first_fail = Counter()
    trace_records = []
    pair_ok = 0
    single_ok = 0
    same_ab = 0
    opp_hits = 0
    latencies = []

    for p_idx, pair in enumerate(bench["pairs"]):
        sa = ToolSpec.from_dict(pair["spec_a"])
        sb = ToolSpec.from_dict(pair["spec_b"])
        for q in pair["queries"]:
            cmd = parse_cmd_cli(q["cmd"])
            user_p = make_trace_user_prompt(q["cmd"], q["input"])

            # Run A and B
            gold_a = execute_trace(sa, cmd, q["input"])
            gold_b = execute_trace(sb, cmd, q["input"])

            raw_a, dt_a = gen_one(model, tokenizer, build_chat(tokenizer, pair["manual_a"], user_p), max_new_tokens=256)
            raw_b, dt_b = gen_one(model, tokenizer, build_chat(tokenizer, pair["manual_b"], user_p), max_new_tokens=256)
            pred_a = parse_structured_trace(raw_a)
            pred_b = parse_structured_trace(raw_b)
            latencies.extend([dt_a, dt_b])

            for tag, gold_t, pred_t in [("A", gold_a, pred_a), ("B", gold_b, pred_b)]:
                prev_ok = True
                failed_stage = None
                for st in ["STEP1", "STEP2", "STEP3", "STEP4", "STEP5"]:
                    ok_st = pred_t.get(st, "") == gold_t[st]
                    if ok_st:
                        stage_hits[st] += 1
                    if prev_ok:
                        cond_total[st] += 1
                        if ok_st:
                            cond_hits[st] += 1
                        elif failed_stage is None:
                            failed_stage = st
                    prev_ok = prev_ok and ok_st
                if pred_t.get("FINAL", "") == gold_t["FINAL"]:
                    stage_hits["FINAL"] += 1
                first_fail[failed_stage or "NONE"] += 1

            ok_a = pred_a.get("FINAL", "") == q["ans_a"]
            ok_b = pred_b.get("FINAL", "") == q["ans_b"]
            single_ok += int(ok_a) + int(ok_b)
            pair_ok += int(ok_a and ok_b)
            same_ab += int(pred_a.get("FINAL", "") == pred_b.get("FINAL", ""))
            opp_hits += int(pred_a.get("FINAL", "") == q["ans_b"]) + int(pred_b.get("FINAL", "") == q["ans_a"])

            trace_records.append({
                "pair_id": pair["pair_id"],
                "query_id": q["id"],
                "flipped_axes": pair["flipped_axes"],
                "cmd": q["cmd"],
                "input": q["input"],
                "gold_a": gold_a,
                "pred_a": pred_a,
                "raw_a": raw_a,
                "ok_a": ok_a,
                "gold_b": gold_b,
                "pred_b": pred_b,
                "raw_b": raw_b,
                "ok_b": ok_b,
                "pair_ok": bool(ok_a and ok_b),
            })

        n_qp = len(trace_records)
        print(
            f"  [TRACE] pair {p_idx+1}/{len(bench['pairs'])} ({n_qp} qpairs) | "
            f"pair={pair_ok}/{n_qp} ({100*pair_ok/n_qp:.1f}%) "
            f"single={single_ok}/{2*n_qp} ({100*single_ok/(2*n_qp):.1f}%)",
            flush=True,
        )

    n_single = 2 * len(trace_records)
    trace_summary = {
        "model": args.model,
        "n_pairs": len(trace_records),
        "pair_acc": round(pair_ok / len(trace_records), 4),
        "single_acc": round(single_ok / n_single, 4),
        "same_ab_rate": round(same_ab / len(trace_records), 4),
        "opposite_manual_acc": round(opp_hits / n_single, 4),
        "mean_latency_ms": round(sum(latencies) / len(latencies), 1),
        "stage_acc": {st: round(stage_hits[st] / n_single, 4) for st in stages},
        "conditional_stage_acc": {
            st: {"hits": cond_hits[st], "total": cond_total[st], "acc": round(cond_hits[st] / cond_total[st], 4) if cond_total[st] else 0.0}
            for st in ["STEP1", "STEP2", "STEP3", "STEP4", "STEP5"]
        },
        "first_failing_stage": dict(first_fail),
        "gate1_pass": bool((pair_ok / len(trace_records)) >= 0.70 and (single_ok / n_single) >= 0.80),
    }

    (out_dir / "step3_trace_summary.json").write_text(json.dumps(trace_summary, indent=2))
    (out_dir / "step3_trace_preds.json").write_text(json.dumps(trace_records, indent=2))

    print("\n=== STEP 3 TRACE SUMMARY ===", flush=True)
    print(json.dumps(trace_summary, indent=2), flush=True)
    print("PHASE1_DONE", flush=True)


if __name__ == "__main__":
    main()
