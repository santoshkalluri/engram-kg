#!/usr/bin/env python3
"""Generate behavior-level questions with executed or graph-computed gold.

Unlike gen_questions.py (facts a single passage states), these answers are
written nowhere in the corpus:

  exec_output  what does f(<literal>) return — gold is the ACTUAL value,
               obtained by running the function twice in a subprocess
               (non-deterministic or erroring candidates are discarded)
  call_path    A transitively calls B through M — name an intermediate;
               gold = middle nodes of all shortest A->B call paths (BFS)

Usage: python gen_behavioral.py <repo_root> [--per-type 12] > behavioral.json
"""
from __future__ import annotations

import argparse
import ast
import json
import random
import sqlite3
import subprocess
import sys
from collections import defaultdict, deque
from pathlib import Path

# literals tried per annotated param type, in order
BATTERY: dict[str, list[str]] = {
    "str": ['"BM25Retriever_v2 parses camelCase"', '"login_token"'],
    "int": ["7", "3"],
    "float": ["2.5"],
    "bool": ["True"],
    "list": ['["alpha", "beta", "alpha"]'],
    "dict": ['{"a": 1, "b": 2}'],
}
IMPURE_MARKERS = ("open(", "subprocess", "os.", "sys.", "sqlite3", "Path(",
                  "print(", "input(", ".write", "shutil", "socket", "time.")


def candidate_functions(root: Path):
    for py in sorted(root.glob("engram/**/*.py")):
        rel = py.relative_to(root).as_posix()
        mod = rel[:-3].replace("/", ".")
        try:
            tree = ast.parse(py.read_text())
        except SyntaxError:
            continue
        for fn in tree.body:  # top-level only: importable by name
            if not isinstance(fn, ast.FunctionDef):
                continue
            src = ast.get_source_segment(py.read_text(), fn) or ""
            if any(m in src for m in IMPURE_MARKERS):
                continue
            args = fn.args
            if args.vararg or args.kwarg or args.posonlyargs:
                continue
            required = args.args[:len(args.args) - len(args.defaults)]
            if not 1 <= len(required) <= 2:
                continue
            anns = []
            for a in required:
                ann = ast.unparse(a.annotation) if a.annotation else ""
                base = ann.split("[")[0].strip()
                if base not in BATTERY:
                    break
                anns.append(base)
            else:
                yield mod, fn.name, anns, rel


def run_call(root: Path, mod: str, name: str, lits: list[str]) -> str | None:
    code = (f"from {mod} import {name}\n"
            f"print(repr({name}({', '.join(lits)})))")
    try:
        p = subprocess.run([sys.executable, "-c", code], cwd=root,
                           capture_output=True, text=True, timeout=10)
    except subprocess.TimeoutExpired:
        return None
    if p.returncode != 0:
        return None
    out = p.stdout.strip()
    if not out or len(out) > 120 or "0x" in out or "object at" in out:
        return None
    return out


def gen_exec(root: Path, per_type: int, rng: random.Random) -> list[dict]:
    qs = []
    cands = list(candidate_functions(root))
    rng.shuffle(cands)
    for mod, name, anns, rel in cands:
        if len(qs) >= per_type:
            break
        for i in range(len(BATTERY[anns[0]])):
            lits = [BATTERY[a][min(i, len(BATTERY[a]) - 1)] for a in anns]
            r1 = run_call(root, mod, name, lits)
            if r1 is None or r1 == run_call(root, mod, name, lits) is None:
                continue
            if r1 != run_call(root, mod, name, lits):
                continue  # non-deterministic
            call = f"{name}({', '.join(lits)})"
            qs.append({
                "type": "exec_output",
                "question": f"In `{rel}`, what exactly does `{call}` "
                            f"return? Answer with the Python literal.",
                "gold": [r1],
                "symbol": name,
            })
            break
    return qs


def gen_paths(root: Path, per_type: int, rng: random.Random) -> list[dict]:
    conn = sqlite3.connect(str(root / ".engram" / "engram.db"))
    conn.row_factory = sqlite3.Row
    names = {r["id"]: r["name"] for r in conn.execute(
        "SELECT n.id, n.name FROM nodes n JOIN files f ON n.file_id=f.id "
        "WHERE n.kind IN ('function','method','class') "
        "AND f.path NOT LIKE 'tests/%' AND f.path NOT LIKE 'bench/%'")}
    adj = defaultdict(set)
    for r in conn.execute("SELECT src, dst FROM edges WHERE relation='calls' "
                          "AND confidence='EXTRACTED'"):
        if r["src"] in names and r["dst"] in names:
            adj[r["src"]].add(r["dst"])

    pairs = []
    for a in names:
        direct = adj[a]
        # BFS depth 2: b reachable through m, not directly
        for m in direct:
            for b in adj[m]:
                if b != a and b not in direct:
                    pairs.append((a, m, b))
    # gold = ALL valid intermediates for the (a, b) pair
    mids = defaultdict(set)
    for a, m, b in pairs:
        mids[(a, b)].add(m)
    keys = sorted(mids, key=lambda k: (names[k[0]], names[k[1]]))
    rng.shuffle(keys)
    qs = []
    seen_syms: set[str] = set()
    for a, b in keys:
        if len(qs) >= per_type:
            break
        na, nb = names[a], names[b]
        if na.startswith("_") or nb.startswith("_") or na == nb:
            continue
        if na in seen_syms:
            continue
        seen_syms.add(na)
        qs.append({
            "type": "call_path",
            "question": f"`{na}` does not call `{nb}` directly, but causes "
                        f"it to run through one intermediate call. Name the "
                        f"intermediate function or method.",
            "gold": sorted(names[m] for m in mids[(a, b)]),
            "symbol": na,
        })
    return qs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--per-type", type=int, default=12)
    args = ap.parse_args()
    root = args.root.resolve()
    rng = random.Random(11)
    qs = gen_exec(root, args.per_type, rng) + gen_paths(root, args.per_type, rng)
    for i, q in enumerate(qs):
        q["qid"] = f"{q['type']}_{i}"
    json.dump(qs, sys.stdout, indent=1)
    counts = defaultdict(int)
    for q in qs:
        counts[q["type"]] += 1
    print(f"\n{len(qs)} questions: {dict(counts)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
