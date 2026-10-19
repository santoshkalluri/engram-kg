#!/usr/bin/env python3
"""The no-degradation gate. Run after ANY change: `python bench/regress.py`.

Locks in floors from the verified 2026-07-07 results. Every check is
deterministic (no LLM calls) and runs in ~4 minutes:

  1. test suite green
  2. fresh build + traced observe run succeed; runtime layer yields
     its known magnitudes (witnessed pairs, exercises edges) and static recall of witnessed calls
  3. anchor guarantee: symbol-anchored queries pack the definition
  4. counterfactual poison gold: witnessed predictor F1 >= 0.95
     (verified 0.99; floor leaves noise room)
  5. epistemic status present and inside budget

Floors are FLOORS — raise them when a verified improvement lands; never
lower one to make a change pass. SWE localization is too slow for the
gate; run bench/swe/run_swe.py + summarize.py before releases (tie rule:
deltas under 2 instances of 57 are noise).
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def main() -> int:
    print("== 1. test suite")
    p = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-q",
                        "--tb=no", "-p", "no:cacheprovider"],
                       cwd=ROOT, capture_output=True, text=True, timeout=600)
    check("pytest green", p.returncode == 0, p.stdout.strip().splitlines()[-1])

    print("== 2. fresh build + observe")
    if (ROOT / ".engram").exists():
        shutil.rmtree(ROOT / ".engram")
    p = subprocess.run([sys.executable, "-m", "engram", "build", "."],
                       cwd=ROOT, capture_output=True, text=True, timeout=300)
    check("build succeeds", p.returncode == 0)
    p = subprocess.run([sys.executable, "-m", "engram", "observe", "--",
                        sys.executable, "-m", "pytest", "tests/", "-q"],
                       cwd=ROOT, capture_output=True, text=True, timeout=600)
    m = re.search(r"confirmed_static=(\d+).*?discovered_dynamic=(\d+).*?exercises_edges=(\d+)"
                  r".*?pairs=(\d+).*?traced_paths=(\d+)", p.stdout, re.S)
    ok = p.returncode == 0 and m is not None
    if m:
        conf, disc, exe, pairs, tp = (int(m.group(i)) for i in (1, 2, 3, 4, 5))
        # tracing works at known magnitudes (NOT "static missed >= N": that
        # floor failed every time the static map got better — 2026-10-01)
        ok = ok and pairs >= 800 and exe >= 5000 and tp >= 6000
        check("observe magnitudes", ok,
              f"witnessed pairs={pairs} (>=800) exercises={exe} (>=5000) paths={tp} (>=6000)")
        # static recall against reality: calls witnessed at runtime that the
        # static map already had (HEAD a492f59: 678/949 = 0.71; 2026-10-01: 0.88)
        recall = conf / (conf + disc) if conf + disc else 0.0
        check("static recall of witnessed calls >= 0.85", recall >= 0.85,
              f"{conf}/{conf + disc} = {recall:.3f} (static missed {disc})")
    else:
        check("observe magnitudes", False, p.stdout[-200:])

    print("== 3. anchor guarantee + epistemic status")
    sys.path.insert(0, str(ROOT))
    from engram.retrieve import Retriever
    from engram.store import Store
    store = Store(ROOT / ".engram" / "engram.db")
    r = Retriever(store)
    ans = r.query("In which file is the class Retriever defined?")
    top3 = ans.passages[:3]
    check("anchor packs definition",
          any(p_.node_name == "Retriever" for p_ in top3),
          str([(p_.file, p_.node_name) for p_ in top3]))
    rendered = ans.render(2000)
    check("epistemic status rendered", "EPISTEMIC STATUS" in rendered)
    check("status inside budget", len(rendered) <= 2000 * 4 + 200,
          f"{len(rendered)} chars")

    print("== 4. counterfactual floor (witnessed predictor)")
    muts_file = ROOT / "bench" / "counterfactual" / "mutations.json"
    if not muts_file.exists():
        check("mutations.json present", False, "regenerate with gen_mutations.py")
    else:
        muts = json.loads(muts_file.read_text())
        tot_f1 = 0.0
        n = 0
        for mut in muts:
            row = store.conn.execute("SELECT id FROM nodes WHERE key=?",
                                     (mut["mut_id"],)).fetchone()
            if row is None:
                row = store.conn.execute(
                    "SELECT n.id FROM nodes n JOIN files f ON n.file_id=f.id "
                    "WHERE n.name=? AND f.path=? LIMIT 1",
                    (mut["function"], mut["file"])).fetchone()
            if row is None:
                continue  # symbol renamed since gold generation
            gold = set(mut["gold"])
            pred = {x["key"] for x in store.conn.execute(
                "SELECT n.key FROM edges e JOIN nodes n ON e.src=n.id "
                "WHERE e.dst=? AND e.relation='exercises'", (row["id"],))}
            tp = len(pred & gold)
            pr = tp / len(pred) if pred else 0.0
            rc = tp / len(gold) if gold else 0.0
            tot_f1 += (2 * pr * rc / (pr + rc)) if pr + rc else 0.0
            n += 1
        f1 = tot_f1 / n if n else 0.0
        stale = n < len(muts)
        check("witnessed F1 >= 0.95", f1 >= 0.95,
              f"F1={f1:.3f} on {n}/{len(muts)} mutants"
              + (" — below floor: regenerate gold if the code changed since it was generated, else this is a regression" if stale or f1 < 0.95 else ""))
    store.conn.close()

    print()
    if FAILURES:
        print(f"REGRESSION GATE FAILED: {FAILURES}")
        return 1
    print("regression gate: all floors hold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
