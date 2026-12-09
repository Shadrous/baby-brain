"""Invented CLI DSL generator and exact reference interpreter for Baby-Brain v3.

Each tool transforms a comma-separated list of key:int pairs (e.g. "a:3,b:1,c:3,d:2")
according to 5 orthogonal procedural rules specified in a 1-page manual:
  1. default_sort: "ASC" | "DESC"
  2. flag_r:       "REVERSE_SORT" | "DEDUP_VALUES"
  3. pipe_order:   "FILTER_BEFORE_SHIFT" | "SHIFT_BEFORE_FILTER"
  4. tie_break:    "KEY_ASC" | "KEY_DESC"
  5. slice_end:    "FIRST_K" | "LAST_K"

No Unix prior can reliably guess these rules; counterfactual paired manuals (A vs B)
require the model to produce opposite exact outputs on the exact same command & input.
"""
from __future__ import annotations

import dataclasses
import random
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple


RULE_AXES: Dict[str, Tuple[str, str]] = {
    "default_sort": ("ASC", "DESC"),
    "flag_r": ("REVERSE_SORT", "DEDUP_VALUES"),
    "pipe_order": ("FILTER_BEFORE_SHIFT", "SHIFT_BEFORE_FILTER"),
    "tie_break": ("KEY_ASC", "KEY_DESC"),
    "slice_end": ("FIRST_K", "LAST_K"),
}

# Strictly disjoint tool name pools across splits (anti-leakage)
TRAIN_TOOLS = [
    "alder", "bramble", "cedar", "dahlia", "elmwood", "flint", "gorse", "hazel",
    "indigo", "juniper", "kelp", "linden", "maple", "nettle", "osier", "poplar",
    "quince", "rowan", "sedge", "thistle", "umber", "vetch", "willow", "yarrow",
]

DEV_TOOLS = [
    "kestrel", "marrow", "tallow", "verbena", "burlap", "cinder", "sorrel", "wicker",
    "fennel", "pewter", "garnet", "ochre", "cobalt", "quartz", "basalt", "lichen",
]

TEST_TOOLS = [
    "anvil", "bellows", "chisel", "dowel", "easel", "ferrule", "gimlet", "hasp",
    "ingot", "joist", "knurl", "lathe", "mallet", "newel", "oakum", "plumb",
    "quoin", "rivet", "spindle", "tenon", "ulna", "visor", "wedge", "yoke",
]

KEYS_POOL = list("abcdefghkmnpqrstwxyz")


@dataclass(frozen=True)
class ToolSpec:
    name: str
    default_sort: str
    flag_r: str
    pipe_order: str
    tie_break: str
    slice_end: str

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ToolSpec":
        return cls(**d)

    def flip_rules(self, axes: List[str]) -> "ToolSpec":
        d = self.to_dict()
        for ax in axes:
            a, b = RULE_AXES[ax]
            d[ax] = b if d[ax] == a else a
        return ToolSpec(**d)


@dataclass(frozen=True)
class Command:
    tool: str
    min_val: Optional[int] = None
    shift: Optional[int] = None
    flag_r: bool = False
    take: Optional[int] = None

    def to_cli(self) -> str:
        parts = [self.tool]
        if self.min_val is not None:
            parts.append(f"--min {self.min_val}")
        if self.shift is not None:
            parts.append(f"--shift {self.shift}")
        if self.flag_r:
            parts.append("-r")
        if self.take is not None:
            parts.append(f"--take {self.take}")
        return " ".join(parts)

    def to_dict(self) -> dict:
        return asdict(self)


def parse_items(raw: str) -> List[Tuple[str, int]]:
    items: List[Tuple[str, int]] = []
    for tok in raw.strip().split(","):
        tok = tok.strip()
        if not tok:
            continue
        k, v = tok.split(":")
        items.append((k.strip(), int(v.strip())))
    return items


def format_items(items: List[Tuple[str, int]]) -> str:
    if not items:
        return "EMPTY"
    return ",".join(f"{k}:{v}" for k, v in items)


def execute(spec: ToolSpec, cmd: Command, raw_input: str) -> str:
    """Exact reference interpreter for the invented CLI DSL."""
    items = parse_items(raw_input)

    def do_filter(xs: List[Tuple[str, int]]) -> List[Tuple[str, int]]:
        if cmd.min_val is None:
            return xs
        return [(k, v) for (k, v) in xs if v >= cmd.min_val]

    def do_shift(xs: List[Tuple[str, int]]) -> List[Tuple[str, int]]:
        if cmd.shift is None:
            return xs
        return [(k, v + cmd.shift) for (k, v) in xs]

    # Step 1 & 2: Filter and Shift according to pipe_order
    if spec.pipe_order == "FILTER_BEFORE_SHIFT":
        items = do_shift(do_filter(items))
    elif spec.pipe_order == "SHIFT_BEFORE_FILTER":
        items = do_filter(do_shift(items))
    else:
        raise ValueError(f"Unknown pipe_order: {spec.pipe_order}")

    # Step 3: Sort by value (with default_sort, possibly inverted by -r, and tie_break)
    descending = spec.default_sort == "DESC"
    if cmd.flag_r and spec.flag_r == "REVERSE_SORT":
        descending = not descending

    # Stable two-pass sort so value direction and key tie-break direction are independent
    if spec.tie_break == "KEY_ASC":
        items = sorted(items, key=lambda kv: kv[0], reverse=False)
    elif spec.tie_break == "KEY_DESC":
        items = sorted(items, key=lambda kv: kv[0], reverse=True)
    else:
        raise ValueError(f"Unknown tie_break: {spec.tie_break}")

    items = sorted(items, key=lambda kv: kv[1], reverse=descending)

    # Step 4: If -r means DEDUP_VALUES and -r is passed, keep first occurrence of each value
    if cmd.flag_r and spec.flag_r == "DEDUP_VALUES":
        seen = set()
        deduped = []
        for k, v in items:
            if v not in seen:
                seen.add(v)
                deduped.append((k, v))
        items = deduped

    # Step 5: Slice if --take K is specified
    if cmd.take is not None:
        if spec.slice_end == "FIRST_K":
            items = items[: cmd.take]
        elif spec.slice_end == "LAST_K":
            items = items[-cmd.take :] if cmd.take > 0 else []
        else:
            raise ValueError(f"Unknown slice_end: {spec.slice_end}")

    return format_items(items)


def render_manual(spec: ToolSpec) -> str:
    """Render a clean, self-contained ~1-page CLI manual (~220-260 tokens)."""
    order_desc = (
        "1. First apply `--min M` (keep items with value >= M).\n"
        "2. Then apply `--shift S` (add S to each remaining item's value)."
        if spec.pipe_order == "FILTER_BEFORE_SHIFT"
        else "1. First apply `--shift S` (add S to every item's value).\n"
        "2. Then apply `--min M` (keep items with shifted value >= M)."
    )
    sort_desc = (
        "ascending by value (smallest value first)"
        if spec.default_sort == "ASC"
        else "descending by value (largest value first)"
    )
    tie_desc = (
        "ascending alphabetical key order (a before z)"
        if spec.tie_break == "KEY_ASC"
        else "descending alphabetical key order (z before a)"
    )
    flag_r_desc = (
        "When `-r` is passed, reverse the sort direction by value (tie-breaking rule stays unchanged)."
        if spec.flag_r == "REVERSE_SORT"
        else "When `-r` is passed, do NOT change sort direction; instead, AFTER sorting, remove items whose value already appeared earlier (keep only the first item for each distinct value)."
    )
    slice_desc = (
        "When `--take K` is passed, keep only the FIRST K items from the sorted result."
        if spec.slice_end == "FIRST_K"
        else "When `--take K` is passed, keep only the LAST K items from the sorted result."
    )

    return (
        f"# Manual: `{spec.name}` CLI Tool\n\n"
        f"`{spec.name}` reads a comma-separated list of `key:int` items and writes the transformed list in `key:int` format (or `EMPTY` if no items remain).\n\n"
        f"## Execution Pipeline (follow strictly in order)\n"
        f"{order_desc}\n"
        f"3. Sort all remaining items {sort_desc}. Break equal-value ties using {tie_desc}.\n"
        f"4. Flag `-r`: {flag_r_desc}\n"
        f"5. Option `--take K`: {slice_desc}\n\n"
        f"## Notes\n"
        f"- If an option (`--min`, `--shift`, `-r`, `--take`) is omitted, skip that step.\n"
        f"- Output only the resulting comma-separated `key:int` list with no spaces (or `EMPTY`).\n"
    )


def random_spec(rng: random.Random, name: str) -> ToolSpec:
    return ToolSpec(
        name=name,
        default_sort=rng.choice(RULE_AXES["default_sort"]),
        flag_r=rng.choice(RULE_AXES["flag_r"]),
        pipe_order=rng.choice(RULE_AXES["pipe_order"]),
        tie_break=rng.choice(RULE_AXES["tie_break"]),
        slice_end=rng.choice(RULE_AXES["slice_end"]),
    )


def sample_input_and_cmd(
    rng: random.Random,
    tool_name: str,
    require_min_shift: bool = False,
    require_flag_r: bool = False,
    require_take: bool = False,
    require_tie: bool = False,
) -> Tuple[Command, str]:
    """Sample a compact 4-5 item input and a CLI command."""
    n = rng.choice([4, 5])
    keys = rng.sample(KEYS_POOL, n)
    vals = [rng.randint(1, 7) for _ in range(n)]
    if require_tie:
        # Force at least one duplicate value so tie_break / DEDUP_VALUES matters
        vals[1] = vals[0]
        rng.shuffle(vals)
    raw_input = format_items(list(zip(keys, vals)))

    use_min = require_min_shift or rng.random() < 0.7
    use_shift = require_min_shift or rng.random() < 0.7
    use_r = require_flag_r or rng.random() < 0.65
    use_take = require_take or rng.random() < 0.7

    min_val = rng.randint(3, 6) if use_min else None
    shift = rng.choice([1, 2]) if use_shift else None
    take = rng.choice([2, 3]) if use_take else None
    cmd = Command(tool=tool_name, min_val=min_val, shift=shift, flag_r=use_r, take=take)
    return cmd, raw_input


def sample_distinguishing_query(
    rng: random.Random,
    spec_a: ToolSpec,
    spec_b: ToolSpec,
    max_tries: int = 500,
) -> Tuple[Command, str, str, str]:
    """Sample (cmd, raw_input, out_a, out_b) guaranteed to have out_a != out_b and non-empty."""
    diff_axes = [ax for ax in RULE_AXES if getattr(spec_a, ax) != getattr(spec_b, ax)]
    assert diff_axes, "spec_a and spec_b must differ on at least one rule"

    for _ in range(max_tries):
        cmd, raw = sample_input_and_cmd(
            rng,
            spec_a.name,
            require_min_shift=("pipe_order" in diff_axes),
            require_flag_r=("flag_r" in diff_axes),
            require_take=("slice_end" in diff_axes),
            require_tie=("tie_break" in diff_axes or "flag_r" in diff_axes),
        )
        out_a = execute(spec_a, cmd, raw)
        out_b = execute(spec_b, cmd, raw)
        if out_a != out_b and out_a != "EMPTY" and out_b != "EMPTY":
            return cmd, raw, out_a, out_b
    raise RuntimeError(f"Could not find distinguishing query for {spec_a} vs {spec_b}")


def sample_invariant_query(
    rng: random.Random,
    spec_a: ToolSpec,
    spec_b: ToolSpec,
    max_tries: int = 500,
) -> Tuple[Command, str, str]:
    """Sample (cmd, raw_input, out) where execute(spec_a) == execute(spec_b) != 'EMPTY',
    AND the output still differs from at least one other random spec (non-trivial)."""
    for _ in range(max_tries):
        cmd, raw = sample_input_and_cmd(rng, spec_a.name, require_tie=True)
        out_a = execute(spec_a, cmd, raw)
        out_b = execute(spec_b, cmd, raw)
        if out_a == out_b and out_a != "EMPTY":
            # Ensure it's not trivially invariant to all rules
            alt = spec_a.flip_rules(["default_sort", "tie_break"])
            if execute(alt, cmd, raw) != out_a:
                return cmd, raw, out_a
    raise RuntimeError(f"Could not find invariant query for {spec_a} vs {spec_b}")


def format_query_prompt(cmd_cli: str, raw_input: str) -> str:
    return (
        f"Execute the command according to the manual for `{cmd_cli.split()[0]}`.\n"
        f"Command: `{cmd_cli}`\n"
        f"Input: `{raw_input}`\n"
        f"Reply with ONLY the exact output string (e.g. `a:3,b:2` or `EMPTY`), nothing else."
    )


if __name__ == "__main__":
    # Quick self-test of interpreter & generators
    rng = random.Random(42)
    s1 = random_spec(rng, "kestrel")
    s2 = s1.flip_rules(["pipe_order", "flag_r"])
    cmd, raw, oa, ob = sample_distinguishing_query(rng, s1, s2)
    print(render_manual(s1))
    print("CMD:", cmd.to_cli(), "| IN:", raw)
    print("OUT A:", oa, "| OUT B:", ob)
    assert oa != ob
    s_rev = s1.flip_rules(["slice_end"])
    c_chg, r_chg, o1, o2 = sample_distinguishing_query(rng, s1, s_rev)
    c_inv, r_inv, oi = sample_invariant_query(rng, s1, s_rev)
    print("REV CHG:", c_chg.to_cli(), r_chg, "v1=", o1, "v2=", o2)
    print("REV INV:", c_inv.to_cli(), r_inv, "both=", oi)
    print("ALL DSL SELF-TESTS PASSED.")
