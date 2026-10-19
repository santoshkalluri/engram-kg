#!/usr/bin/env python3
"""Aggregate quiz_results.jsonl into the understanding-coverage table."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    import sys
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "quiz_results.jsonl"
    rows = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
    order = {"none": 0, "grep": 1, "graphify": 2, "engram": 3}
    conds = sorted({r["condition"] for r in rows},
                   key=lambda c: order.get(c, 9))
    types = sorted({r["type"] for r in rows})
    cell = defaultdict(list)
    for r in rows:
        cell[(r["type"], r["condition"])].append(r["correct"])

    w = 16
    print(f"{'question type':<{w}}" + "".join(f"{c:>10}" for c in conds) + f"{'n':>5}")
    print("-" * (w + 10 * len(conds) + 5))
    for t in types:
        n = len(cell[(t, conds[0])])
        line = f"{t:<{w}}"
        for c in conds:
            xs = cell[(t, c)]
            line += f"{(sum(xs) / len(xs) if xs else 0):>10.2f}"
        print(line + f"{n:>5}")
    print("-" * (w + 10 * len(conds) + 5))
    line = f"{'OVERALL':<{w}}"
    for c in conds:
        xs = [r["correct"] for r in rows if r["condition"] == c]
        line += f"{(sum(xs) / len(xs) if xs else 0):>10.2f}"
    print(line + f"{len(rows) // len(conds):>5}")

    wrong = [r for r in rows if r["condition"] == "engram" and not r["correct"]]
    if wrong:
        print(f"\nengram-condition misses ({len(wrong)}):")
        for r in wrong:
            print(f"  {r['qid']}: answered {r['answer'][:60]!r} "
                  f"gold={r['gold'][:3]}")


if __name__ == "__main__":
    main()
