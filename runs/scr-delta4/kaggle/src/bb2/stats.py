"""Small statistics helpers: Wilson intervals and per-cell aggregation."""
import math
from collections import defaultdict


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(p, 4), round(max(0, c - h), 4), round(min(1, c + h), 4)


class Tally:
    """tally[cond][kind] -> [hits, n]"""

    def __init__(s):
        s.t = defaultdict(lambda: defaultdict(lambda: [0, 0]))

    def add(s, cond, kinds, hits):
        for k, h in zip(kinds, hits):
            s.t[cond][k][0] += int(h); s.t[cond][k][1] += 1
            s.t[cond]["all_single"][0] += int(h) * (k != "hop"); s.t[cond]["all_single"][1] += int(k != "hop")

    def report(s):
        return {c: {k: {"acc": wilson(*v)[0], "ci95": wilson(*v)[1:], "n": v[1]} for k, v in d.items()} for c, d in s.t.items()}
