"""Freeze immutable dev and blind_test benchmark JSONs for Baby-Brain v3.

Run once before any model evaluation. Records SHA-256 hashes for auditability.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Dict, List

from .dsl import (
    DEV_TOOLS,
    RULE_AXES,
    TEST_TOOLS,
    format_query_prompt,
    random_spec,
    render_manual,
    sample_distinguishing_query,
    sample_invariant_query,
    execute,
    sample_input_and_cmd,
)

# Unrelated English prose paragraphs for silence / perplexity control
SILENCE_PROSE = [
    "In 1912, coastal surveyors mapped the northern harbor using brass theodolites and tidal gauges. Their notebooks recorded wind direction, barometric pressure, and the slow drift of sandbars after winter storms.",
    "Modern fermentation tanks rely on temperature jackets to keep yeast activity steady during the first forty-eight hours. Even a two-degree swing can alter ester production and shift the aroma profile of the finished batch.",
    "When bridge engineers inspect suspension cables, they look for moisture trapped beneath the outer wrapping wire. Acoustic sensors clamped along the span can detect individual wire breaks long before rust becomes visible from the deck.",
    "Botanical gardens often preserve seed collections at minus twenty degrees Celsius after drying them to low relative humidity. Periodic germination tests verify that dormant embryos remain viable across decades of cold storage.",
    "Public transit schedules balance headway regularity against layover recovery time at terminal stops. Without enough buffer at the end of a route, a single traffic bottleneck propagates delays across every subsequent departure.",
    "Ceramic glazes change color depending on whether the kiln atmosphere is oxidizing or reducing during peak firing. Iron oxide yields warm amber tones in abundant oxygen, yet shifts toward pale celadon green when oxygen is scarce.",
]


def build_split(split: str, seed: int, tools: List[str], n_pairs: int, q_per_pair: int) -> dict:
    rng = random.Random(seed)
    axes_list = list(RULE_AXES.keys())

    # Suite 1: Paired counterfactual single-page manuals
    pairs = []
    for i in range(n_pairs):
        tool_name = tools[i % len(tools)]
        spec_a = random_spec(rng, tool_name)
        n_flip = rng.choice([2, 3])
        flip_axes = rng.sample(axes_list, n_flip)
        spec_b = spec_a.flip_rules(flip_axes)

        queries = []
        for qj in range(q_per_pair):
            cmd, raw, out_a, out_b = sample_distinguishing_query(rng, spec_a, spec_b)
            queries.append({
                "id": f"{split}_p{i}_q{qj}",
                "tool": tool_name,
                "cmd": cmd.to_cli(),
                "input": raw,
                "prompt": format_query_prompt(cmd.to_cli(), raw),
                "ans_a": out_a,
                "ans_b": out_b,
            })

        pairs.append({
            "pair_id": f"{split}_pair_{i}",
            "tool": tool_name,
            "flipped_axes": flip_axes,
            "spec_a": spec_a.to_dict(),
            "spec_b": spec_b.to_dict(),
            "manual_a": render_manual(spec_a),
            "manual_b": render_manual(spec_b),
            "queries": queries,
        })

    # Suite 2: Sequential multi-tool library (8 distinct tools)
    lib_tools = tools[:8]
    library = []
    for idx, tname in enumerate(lib_tools):
        spec = random_spec(rng, tname)
        t_queries = []
        for qj in range(4):
            # Ensure non-empty and non-trivial output
            for _ in range(200):
                cmd, raw = sample_input_and_cmd(rng, tname, require_tie=(qj % 2 == 0))
                ans = execute(spec, cmd, raw)
                if ans != "EMPTY":
                    alt = spec.flip_rules(["default_sort", "pipe_order"])
                    if execute(alt, cmd, raw) != ans:
                        break
            t_queries.append({
                "id": f"{split}_seq_{tname}_q{qj}",
                "tool": tname,
                "cmd": cmd.to_cli(),
                "input": raw,
                "prompt": format_query_prompt(cmd.to_cli(), raw),
                "answer": ans,
            })
        library.append({
            "idx": idx,
            "tool": tname,
            "spec": spec.to_dict(),
            "manual": render_manual(spec),
            "queries": t_queries,
        })

    # Suite 3: Selective single-rule revision (4 target tools from the 8-tool library)
    revisions = []
    for r_idx in range(4):
        entry = library[r_idx]
        tname = entry["tool"]
        from .dsl import ToolSpec
        spec_v1 = ToolSpec.from_dict(entry["spec"])
        rev_axis = axes_list[r_idx % len(axes_list)]
        spec_v2 = spec_v1.flip_rules([rev_axis])

        changed_qs = []
        for qj in range(4):
            cmd, raw, o1, o2 = sample_distinguishing_query(rng, spec_v1, spec_v2)
            changed_qs.append({
                "id": f"{split}_rev{r_idx}_chg_{qj}",
                "tool": tname,
                "cmd": cmd.to_cli(),
                "input": raw,
                "prompt": format_query_prompt(cmd.to_cli(), raw),
                "ans_v1": o1,
                "ans_v2": o2,
            })

        unchanged_qs = []
        for qj in range(4):
            cmd, raw, oi = sample_invariant_query(rng, spec_v1, spec_v2)
            unchanged_qs.append({
                "id": f"{split}_rev{r_idx}_unchg_{qj}",
                "tool": tname,
                "cmd": cmd.to_cli(),
                "input": raw,
                "prompt": format_query_prompt(cmd.to_cli(), raw),
                "answer": oi,
            })

        revisions.append({
            "rev_id": f"{split}_rev_{r_idx}",
            "target_idx": r_idx,
            "tool": tname,
            "flipped_axis": rev_axis,
            "spec_v1": spec_v1.to_dict(),
            "spec_v2": spec_v2.to_dict(),
            "manual_v2": render_manual(spec_v2),
            "changed_queries": changed_qs,
            "unchanged_queries": unchanged_qs,
        })

    return {
        "version": "v3.0",
        "split": split,
        "seed": seed,
        "pairs": pairs,
        "library": library,
        "revisions": revisions,
        "silence_prose": SILENCE_PROSE,
    }


def main():
    out_dir = Path("runs/v3")
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("dev", 1000, DEV_TOOLS, 10, 4),
        ("blind_test", 2000, TEST_TOOLS, 20, 5),
    ]
    for split, seed, tools, npairs, qpp in specs:
        data = build_split(split, seed, tools, npairs, qpp)
        p = out_dir / f"bench_{split}.json"
        raw = json.dumps(data, indent=2, sort_keys=True)
        p.write_text(raw)
        sha = hashlib.sha256(raw.encode()).hexdigest()
        print(f"Wrote {p} ({len(raw):,} bytes) sha256={sha}")
        print(f"  pairs={len(data['pairs'])} ({sum(len(x['queries']) for x in data['pairs'])} counterfactual pairs), "
              f"library={len(data['library'])} tools, revisions={len(data['revisions'])}")


if __name__ == "__main__":
    main()
