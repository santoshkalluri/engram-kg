#!/usr/bin/env python3
"""Counterfactual prediction: which tests fail if function X breaks?

Gold is causal (measured by real mutation + test runs, gen_mutations.py).
Four predictors:

  none    subject model, no context (priors floor; unpublished repo)
  grep    subject model + grep for the function name (60 lines)
  engram  subject model + `engram impact` closure for the function
  static  NO model: tests listed in the impact closure itself — measures
          the graph's raw causal fidelity

Usage: python run_predict.py <repo_root> mutations.json
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "predict_results.jsonl"
MODEL = "haiku"
DISALLOWED = "Read,Grep,Glob,Bash,LS,WebSearch,WebFetch,Agent,Task"
QUIZBOX = Path(tempfile.mkdtemp(prefix="cfbox_"))
TEST_ID = re.compile(r"tests/\w+\.py::\w+")

PREAMBLE = ("You are analyzing a private Python codebase called 'engram'. "
            "Reply with ONLY a JSON array of pytest test ids in the form "
            "\"tests/test_file.py::test_name\" — no prose.")


def ask(prompt: str) -> str:
    try:
        p = subprocess.run(
            ["claude", "-p", "--model", MODEL, "--disallowedTools", DISALLOWED],
            input=prompt, capture_output=True, text=True, timeout=180,
            cwd=QUIZBOX)
        return (p.stdout or "").strip()
    except subprocess.TimeoutExpired:
        return "(timeout)"


def grep_ctx(root: Path, fn: str) -> str:
    p = subprocess.run(
        ["grep", "-rn", rf"\b{fn}\b", "tests/", "engram/"],
        cwd=root, capture_output=True, text=True)
    return "\n".join((p.stdout or "").splitlines()[:60]) or "(no hits)"


def impact_ctx(root: Path, fn: str) -> str:
    sys.path.insert(0, str(root))
    from engram.graphops import Graph
    from engram.impact import impact
    from engram.store import Store
    store = Store(root / ".engram" / "engram.db")
    try:
        return impact(store, Graph(store), fn, depth=4)
    finally:
        store.conn.close()


def parse_ids(text: str) -> set[str]:
    return set(TEST_ID.findall(text))


def prf(pred: set[str], gold: set[str]) -> dict:
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3),
            "f1": round(f1, 3), "n_pred": len(pred)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("mutations", type=Path)
    args = ap.parse_args()
    root = args.root.resolve()
    muts = json.loads(args.mutations.read_text())

    def q(m: dict) -> str:
        return (f"If every call to the function `{m['function']}` (defined "
                f"in `{m['file']}`) raised an exception, which test "
                f"functions in this repository's pytest suite would fail? "
                f"List ALL of them — there may be anywhere from one to "
                f"dozens.")

    def run_one(m: dict) -> dict:
        gold = set(m["gold"])
        imp = impact_ctx(root, m["function"])
        # best tier available: unguarded witnessed ("fail if it breaks") >
        # any witnessed > full closure
        if "these fail if it breaks" in imp:
            head = imp.split("witnessed but shielded")[0].split("\ndepth ")[0]
            static_pred = parse_ids(head) or parse_ids(imp)
        elif "witnessed by" in imp:
            static_pred = parse_ids(imp.split("\ndepth ")[0]) or parse_ids(imp)
        else:
            static_pred = parse_ids(imp)
        row = {"mut_id": m["mut_id"], "gold": sorted(gold),
               "static": {**prf(static_pred, gold),
                          "pred": sorted(static_pred)}}
        for cond, ctx in (
                ("none", ""),
                ("grep", "Grep results:\n" + grep_ctx(root, m["function"])),
                ("engram", "Impact analysis from the code knowledge "
                           "graph:\n" + imp)):
            prompt = f"{PREAMBLE}\n\n{ctx}\n\nQuestion: {q(m)}"
            pred = parse_ids(ask(prompt))
            row[cond] = {**prf(pred, gold), "pred": sorted(pred)[:100]}
        return row

    with ThreadPoolExecutor(max_workers=5) as ex:
        for i, row in enumerate(ex.map(run_one, muts)):
            with RESULTS.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"[{i + 1}/{len(muts)}] {row['mut_id']}: "
                  f"static F1={row['static']['f1']} "
                  f"engram F1={row['engram']['f1']} "
                  f"grep F1={row['grep']['f1']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
