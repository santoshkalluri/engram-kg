#!/usr/bin/env python3
"""Score blast-radius predictors against subtle-mutation gold.

Predictors: plain witnessed set (both channels) and guard-filtered
per-test paths (exception channel). Subtle faults don't raise, so the
gap between witnessed precision here and its precision on poison gold
measures the assertion-sensitivity of executing tests — the knowledge
no current graph layer holds.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from engram.impact import _fails_via_own_path, _unguarded_reverse_closure  # noqa: E402
from engram.store import Store  # noqa: E402


def main() -> None:
    store = Store(HERE.parent.parent / ".engram" / "engram.db")
    muts = json.loads((HERE / "subtle.json").read_text())

    def resolve(m):
        r = store.conn.execute("SELECT id FROM nodes WHERE key=?",
                               (m["mut_id"],)).fetchone()
        if r:
            return r["id"]
        r = store.conn.execute(
            "SELECT n.id FROM nodes n JOIN files f ON n.file_id=f.id "
            "WHERE n.name=? AND f.path=? LIMIT 1",
            (m["function"], m["file"])).fetchone()
        return r["id"] if r else None

    def witnessed(nid):
        return {r["key"]: r["tid"] for r in store.conn.execute(
            "SELECT n.key, n.id tid FROM edges e JOIN nodes n ON e.src=n.id "
            "WHERE e.dst=? AND e.relation='exercises'", (nid,))}

    def prf(pred, gold):
        tp = len(pred & gold)
        p = tp / len(pred) if pred else 0.0
        r = tp / len(gold) if gold else 0.0
        return p, r, (2 * p * r / (p + r) if p + r else 0.0)

    tots = defaultdict(lambda: [0.0, 0.0, 0.0])
    by_op = defaultdict(lambda: defaultdict(list))
    n = 0
    for m in muts:
        nid = resolve(m)
        if nid is None:
            print(f"  unresolved: {m['mut_id']}")
            continue
        n += 1
        gold = set(m["gold"])
        wt = witnessed(nid)
        ung = _unguarded_reverse_closure(store, nid)
        guardpred = set()
        for k, t in wt.items():
            v = _fails_via_own_path(store, nid, t)
            if v is None:
                v = t in ung
            if v:
                guardpred.add(k)
        for tag, pred in (("witnessed", set(wt)), ("guardpath", guardpred)):
            p, r, f = prf(pred, gold)
            for i, x in enumerate((p, r, f)):
                tots[tag][i] += x
            by_op[m["op"]][tag].append((p, r))
    for tag in ("witnessed", "guardpath"):
        p, r, f = (x / n for x in tots[tag])
        print(f"{tag:<10} P={p:.2f} R={r:.2f} F1={f:.2f}  (n={n})")
    print("\nper operator (witnessed P/R):")
    for op, d in sorted(by_op.items()):
        xs = d["witnessed"]
        print(f"  {op:<9} P={sum(x[0] for x in xs)/len(xs):.2f} "
              f"R={sum(x[1] for x in xs)/len(xs):.2f} (n={len(xs)})")


if __name__ == "__main__":
    main()
