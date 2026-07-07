#!/usr/bin/env python3
"""Generate mechanically-verifiable comprehension questions from an engram DB.

Every question's gold answer comes from the graph or the AST — no human
labeling, no LLM in the loop. Question types climb the understanding ladder:

  file_of        locate: which file defines symbol X
  callee         structure: name a function X directly calls
  caller         structure: name a function that directly calls X
  param_default  read: default value of a parameter (AST ground truth)
  raise_type     read: exception type a function explicitly raises (AST)

Usage: python gen_questions.py <repo_root> [--per-type 10] > questions.json
"""
from __future__ import annotations

import argparse
import ast
import json
import random
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

CODE_KINDS = ("function", "method", "class")


def load_graph(db: Path):
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    nodes = {r["id"]: r for r in conn.execute(
        "SELECT n.id, n.key, n.name, n.kind, f.path AS file_path "
        "FROM nodes n LEFT JOIN files f ON n.file_id = f.id")}
    calls = [(r["src"], r["dst"]) for r in conn.execute(
        "SELECT src, dst FROM edges WHERE relation='calls' "
        "AND confidence='EXTRACTED'")]
    return nodes, calls


def unique_named(nodes) -> dict[str, sqlite3.Row]:
    by_name = defaultdict(list)
    for n in nodes.values():
        if n["kind"] in CODE_KINDS and n["file_path"] \
                and not n["file_path"].startswith(("tests/", "bench/")):
            by_name[n["name"]].append(n)
    return {name: rows[0] for name, rows in by_name.items()
            if len(rows) == 1 and len(name) >= 4 and not name.startswith("_")}


def gen(root: Path, per_type: int, seed: int = 7,
        src_glob: str = "engram/**/*.py") -> list[dict]:
    rng = random.Random(seed)
    nodes, calls = load_graph(root / ".engram" / "engram.db")
    uniq = unique_named(nodes)
    qs: list[dict] = []

    # -- file_of ------------------------------------------------------------
    pool = sorted(uniq)
    for name in rng.sample(pool, min(per_type, len(pool))):
        n = uniq[name]
        qs.append({
            "type": "file_of",
            "question": f"In which file (relative path) is the "
                        f"{n['kind']} `{name}` defined?",
            "gold": [n["file_path"]],
            "symbol": name,
        })

    # -- callee / caller ----------------------------------------------------
    out_edges = defaultdict(set)
    in_edges = defaultdict(set)
    for s, d in calls:
        sn, dn = nodes.get(s), nodes.get(d)
        if sn and dn and sn["name"] != dn["name"]:
            out_edges[sn["name"]].add(dn["name"])
            in_edges[dn["name"]].add(sn["name"])
    callee_pool = sorted(n for n in uniq if len(out_edges[n]) >= 1)
    for name in rng.sample(callee_pool, min(per_type, len(callee_pool))):
        qs.append({
            "type": "callee",
            "question": f"Name one function or method that `{name}` "
                        f"directly calls (from this codebase, not stdlib).",
            "gold": sorted(out_edges[name]),
            "symbol": name,
        })
    caller_pool = sorted(n for n in uniq if len(in_edges[n]) >= 1)
    for name in rng.sample(caller_pool, min(per_type, len(caller_pool))):
        qs.append({
            "type": "caller",
            "question": f"Name one function or method in this codebase that "
                        f"directly calls `{name}`.",
            "gold": sorted(in_edges[name]),
            "symbol": name,
        })

    # -- AST-derived: param defaults and raised exceptions -------------------
    defaults, raises = [], []
    for py in sorted(root.glob(src_glob)):
        rel = py.relative_to(root).as_posix()
        try:
            tree = ast.parse(py.read_text())
        except SyntaxError:
            continue
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if fn.name.startswith("_") or fn.name not in uniq:
                continue
            args = fn.args
            named = args.args + args.kwonlyargs
            dflts = list(args.defaults) + list(args.kw_defaults)
            for a, d in zip(named[len(named) - len(dflts):], dflts):
                if d is None:
                    continue
                try:
                    lit = ast.literal_eval(d)
                except (ValueError, SyntaxError):
                    continue
                defaults.append({
                    "type": "param_default",
                    "question": f"In `{rel}`, what is the default value of "
                                f"the parameter `{a.arg}` of `{fn.name}`? "
                                f"Answer with just the value.",
                    "gold": [repr(lit), str(lit)],
                    "symbol": fn.name,
                })
            for node in ast.walk(fn):
                if isinstance(node, ast.Raise) and node.exc is not None:
                    call = node.exc
                    fname = None
                    if isinstance(call, ast.Call) and \
                            isinstance(call.func, ast.Name):
                        fname = call.func.id
                    elif isinstance(call, ast.Name):
                        fname = call.id
                    if fname and fname[0].isupper():
                        raises.append({
                            "type": "raise_type",
                            "question": f"What exception type does "
                                        f"`{fn.name}` explicitly raise?",
                            "gold": [fname],
                            "symbol": fn.name,
                        })
    for pool in (defaults, raises):
        # one question per symbol, deterministic
        seen: set[str] = set()
        picked = [q for q in pool
                  if q["symbol"] not in seen and not seen.add(q["symbol"])]
        rng.shuffle(picked)
        qs.extend(picked[:per_type])

    for i, q in enumerate(qs):
        q["qid"] = f"{q['type']}_{i}"
    return qs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--per-type", type=int, default=10)
    ap.add_argument("--src", default="engram/**/*.py",
                    help="glob for AST-derived questions (package sources)")
    args = ap.parse_args()
    qs = gen(args.root.resolve(), args.per_type, src_glob=args.src)
    json.dump(qs, sys.stdout, indent=1)
    counts = defaultdict(int)
    for q in qs:
        counts[q["type"]] += 1
    print(f"\n{len(qs)} questions: {dict(counts)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
