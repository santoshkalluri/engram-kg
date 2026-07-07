#!/usr/bin/env python3
"""Subtle mutations: faults that corrupt behavior WITHOUT raising.

Three operators, applied one-per-mutant to the first eligible site:
  negate    first `if` condition in the function -> `not (...)`
  offbyone  first integer constant in a comparison -> +1
  retnone   first non-None `return X` -> `return None`

Gold = tests that FAILED or ERRORED with the mutant in place (error-aware,
like gen_mutations.py). Because these faults do not raise at the fault
site, the exception channel is silent — this measures the data channel
and, implicitly, which executing tests actually assert on the behavior.

Usage: python gen_subtle.py <repo_root> [--max 12] > subtle.json
"""
from __future__ import annotations

import argparse
import ast
import copy
import json
import random
import re
import subprocess
import sys
from pathlib import Path

FAIL_RE = re.compile(r"^(?:FAILED|ERROR) (\S+)", re.M)


def mutate_fn(fn: ast.FunctionDef, op: str) -> bool:
    """Apply operator to first eligible site inside fn. True if applied."""
    if op == "negate":
        for node in ast.walk(fn):
            if isinstance(node, ast.If):
                node.test = ast.UnaryOp(op=ast.Not(), operand=node.test)
                return True
    elif op == "offbyone":
        for node in ast.walk(fn):
            if isinstance(node, ast.Compare):
                for comp in [node.left, *node.comparators]:
                    if isinstance(comp, ast.Constant) and \
                            isinstance(comp.value, int) and \
                            not isinstance(comp.value, bool):
                        comp.value = comp.value + 1
                        return True
    elif op == "retnone":
        for node in ast.walk(fn):
            if isinstance(node, ast.Return) and node.value is not None \
                    and not (isinstance(node.value, ast.Constant)
                             and node.value.value is None):
                node.value = ast.Constant(value=None)
                return True
    return False


def failing_tests(root: Path) -> list[str] | None:
    try:
        p = subprocess.run(
            [sys.executable, "-m", "pytest", "tests/", "-q", "--tb=no",
             "-p", "no:cacheprovider"],
            cwd=root, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return None
    return sorted(set(FAIL_RE.findall(p.stdout)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--max", type=int, default=12)
    args = ap.parse_args()
    root = args.root.resolve()

    if failing_tests(root):
        print("suite not green at baseline", file=sys.stderr)
        return 1

    cands = []
    for py in sorted(root.glob("engram/**/*.py")):
        rel = py.relative_to(root).as_posix()
        try:
            tree = ast.parse(py.read_text())
        except SyntaxError:
            continue
        for fn in ast.walk(tree):
            if isinstance(fn, ast.FunctionDef) and not fn.name.startswith("__"):
                cands.append((rel, fn.name))
    rng = random.Random(31)
    rng.shuffle(cands)

    out, used = [], set()
    ops = ["negate", "offbyone", "retnone"]
    for i, (rel, name) in enumerate(cands):
        if len(out) >= args.max:
            break
        if name in used:
            continue
        op = ops[i % 3]
        src = root / rel
        backup = src.read_bytes()
        tree = ast.parse(src.read_text())
        fn = next((n for n in ast.walk(tree)
                   if isinstance(n, ast.FunctionDef) and n.name == name), None)
        if fn is None or not mutate_fn(fn, op):
            continue
        try:
            src.write_text(ast.unparse(ast.fix_missing_locations(tree)))
            fails = failing_tests(root)
        finally:
            src.write_bytes(backup)
        if not fails or len(fails) > 70:
            continue  # equivalent/unnoticed mutant, or too foundational
        used.add(name)
        out.append({"mut_id": f"{rel}::{name}", "file": rel,
                    "function": name, "op": op, "gold": fails})
        print(f"  [{op}] {rel}::{name} -> {len(fails)} broken",
              file=sys.stderr)

    json.dump(out, sys.stdout, indent=1)
    print(f"\n{len(out)} subtle mutants with causal gold", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
