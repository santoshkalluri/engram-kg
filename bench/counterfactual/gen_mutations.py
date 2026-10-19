#!/usr/bin/env python3
"""Causal ground truth for counterfactual understanding.

For each candidate function: inject a poison mutation (first statement
becomes `raise RuntimeError`), run the test suite, record exactly which
tests fail, restore the file. A test fails iff it dynamically reaches the
function — so the gold set IS the function's real blast radius, measured,
not inferred. Mutants that kill nothing (uncovered) are discarded.

Usage: python gen_mutations.py <repo_root> [--max 15] > mutations.json
"""
from __future__ import annotations

import argparse
import ast
import json
import random
import re
import subprocess
import sys
from pathlib import Path

POISON = 'raise RuntimeError("engram-counterfactual-mutant")'
# ERROR = fixture/setup crash: the test still broke because of the mutant.
# Counting only FAILED undercounts the blast radius (found the hard way:
# poisoning set_meta = 17 FAILED + 49 ERROR).
# Gold ids must live in the same key space as the tracer's `exercises`
# edges (observe._test_node_key): `f.py::Cls::test[param]` -> `f.py::Cls.test`.
# The old raw `(\S+)` capture broke on parametrized tests: it cut
# `test_x[grep -rn ...]` at the first space, giving ids no prediction can
# ever match (found 2026-10-19: `_strip_wrappers` scored 0.00, every gold
# id was `...[cat`).
FAIL_RE = re.compile(r"^(?:FAILED|ERROR) ([^\s:]+\.py)::([^\s\[]+)", re.M)


def _node_key(path: str, qual: str) -> str:
    return f"{path}::{qual.replace('::', '.')}"


def candidates(root: Path):
    for py in sorted(root.glob("engram/**/*.py")):
        rel = py.relative_to(root).as_posix()
        text = py.read_text()
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for fn in ast.walk(tree):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                    and fn.body:
                first = fn.body[0]
                yield rel, fn.name, first.lineno, first.col_offset


def poison(root: Path, rel: str, lineno: int, col: int) -> None:
    p = root / rel
    lines = p.read_text().splitlines(keepends=True)
    lines.insert(lineno - 1, " " * col + POISON + "\n")
    p.write_text("".join(lines))


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def failing_tests(root: Path) -> list[str] | None:
    # FORCE_COLOR in the environment makes pytest colorize captured output,
    # which hid every FAILED/ERROR line from FAIL_RE (found 2026-09-30: all
    # 14 mutants "killed nothing"). Disable color AND strip any that remains.
    import os
    env = {k: v for k, v in os.environ.items()
           if k not in ("FORCE_COLOR", "PY_COLORS", "CLICOLOR_FORCE")}
    try:
        p = subprocess.run(
            [sys.executable, "-m", "pytest", "tests/", "-q", "--tb=no",
             "--color=no", "-p", "no:cacheprovider"],
            cwd=root, capture_output=True, text=True, timeout=300, env=env)
    except subprocess.TimeoutExpired:
        return None
    # collection errors (`ERROR tests/x.py`, no `::`) yield no id: such a
    # run executed nothing, so it is discarded rather than turned into gold
    return sorted({_node_key(f, q)
                   for f, q in FAIL_RE.findall(_ANSI_RE.sub("", p.stdout))})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--max", type=int, default=15)
    args = ap.parse_args()
    root = args.root.resolve()

    baseline = failing_tests(root)
    if baseline is None or baseline:
        print(f"suite not green at baseline: {baseline}", file=sys.stderr)
        return 1

    cands = list(candidates(root))
    rng = random.Random(23)
    rng.shuffle(cands)
    out, seen_fn = [], set()
    for rel, name, lineno, col in cands:
        if len(out) >= args.max:
            break
        if name.startswith("__") or (rel, name) in seen_fn or name in seen_fn:
            continue
        seen_fn.add(name)
        src = root / rel
        backup = src.read_bytes()
        try:
            poison(root, rel, lineno, col)
            fails = failing_tests(root)
        finally:
            src.write_bytes(backup)
        if not fails:            # uncovered or timeout — useless as gold
            continue
        if len(fails) > 70:      # kills most of the suite; too foundational
            continue
        out.append({
            "mut_id": f"{rel}::{name}",
            "file": rel, "function": name,
            "gold": fails,
        })
        print(f"  {rel}::{name} -> {len(fails)} failing tests",
              file=sys.stderr)

    json.dump(out, sys.stdout, indent=1)
    print(f"\n{len(out)} mutations with causal gold", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
