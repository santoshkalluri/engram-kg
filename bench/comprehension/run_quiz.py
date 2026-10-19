#!/usr/bin/env python3
"""Comprehension audit: quiz an LLM on graph-verified facts, three conditions.

  none    question only — measures training priors (should be ~0 on a
          never-published codebase; any score here is contamination)
  grep    question + one-shot `grep -rn <symbol>` output (the cheap agent)
  engram  question + engram's rendered 2000-token context pack

Model under test: `claude -p --model haiku` (cheap, fixed). Scoring is
normalized substring match against gold alternatives — no LLM judge.

Usage: python run_quiz.py <repo_root> questions.json [--conditions none,grep,engram]
Results stream to quiz_results.jsonl (resumable).
"""
from __future__ import annotations

import argparse
import ast as pyast
import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "quiz_results.jsonl"
MODEL = "haiku"
BUDGET = 2000
# The subject model must know ONLY what the prompt provides. `claude -p` is
# an agent with read tools by default — run 1 of this quiz leaked the whole
# repo through them (none-condition scored 0.95 on an unpublished codebase).
# Tools off + empty cwd, or the experiment measures the agent, not the
# context.
DISALLOWED = "Read,Grep,Glob,Bash,LS,WebSearch,WebFetch,Agent,Task"
QUIZBOX = Path(tempfile.mkdtemp(prefix="quizbox_"))

REPO_NAME = "engram"   # overridden by --name
PREAMBLE_TMPL = ("You are answering questions about a Python codebase "
                 "called '{name}', at one specific (unstated) commit. Answer "
                 "with ONLY the answer — a single name, path, or value. If "
                 "you cannot know the answer, reply exactly UNKNOWN.")


def ask_llm(prompt: str) -> str:
    p = subprocess.run(
        ["claude", "-p", "--model", MODEL, "--disallowedTools", DISALLOWED],
        input=prompt, capture_output=True, text=True, timeout=120,
        cwd=QUIZBOX)
    return (p.stdout or "").strip()


def grep_context(root: Path, symbol: str, max_lines: int = 60) -> str:
    p = subprocess.run(
        ["grep", "-rn", "--include=*.py", "--include=*.md",
         "--exclude-dir=.engram", "--exclude-dir=.git", symbol, "."],
        cwd=root, capture_output=True, text=True)
    lines = (p.stdout or "").splitlines()[:max_lines]
    return "\n".join(lines) or "(no grep hits)"


def engram_context(root: Path, question: str) -> str:
    # import the TOOL from its own repo — `root` is the corpus under test
    # (masked while corpus == engram's repo; surfaced on django)
    sys.path.insert(0, str(HERE.parent.parent))
    from engram.retrieve import Retriever
    from engram.store import Store
    store = Store(root / ".engram" / "engram.db")
    try:
        return Retriever(store).query(question).render(BUDGET)
    finally:
        store.conn.close()


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9./_]+", " ", s.lower()).strip()


def _strip_fences(s: str) -> str:
    s = re.sub(r"```[a-z]*\n?", "", s).strip()
    return s.strip("`' \n")


def is_correct(answer: str, gold: list[str], qtype: str) -> bool:
    if qtype == "exec_output":
        # exact value or literal-equality — substring is too generous here.
        # Models pad the value with prose despite instructions; try the
        # whole text, then first and last non-empty lines, as the candidate.
        # Strip backticks/fences ONLY — quotes are part of a string repr.
        raw = answer.strip()
        stripped = re.sub(r"```[a-z]*\n?", "", raw).strip().strip("`")
        lines = [l.strip("` \t") for l in stripped.splitlines() if l.strip()]
        cands = [raw, stripped] + ([lines[0], lines[-1]] if lines else [])
        for g in gold:
            for a in cands:
                if a == g:
                    return True
                try:
                    if pyast.literal_eval(a) == pyast.literal_eval(g):
                        return True
                except (ValueError, SyntaxError, MemoryError):
                    pass
        return False
    a = norm(answer)
    if not a or a == "unknown":
        return False
    for g in gold:
        gn = norm(g)
        if gn and (gn in a or a in gn):
            return True
        if qtype == "file_of" and norm(Path(g).name) == norm(Path(answer.strip("`'\" ")).name):
            return True
    return False


def run_one(root: Path, q: dict, cond: str) -> dict:
    if cond == "none":
        ctx = ""
    elif cond == "grep":
        ctx = "Grep results from the codebase:\n" + \
            grep_context(root, q["symbol"])
    elif cond == "graphify":
        p = subprocess.run(["graphify", "query", q["question"],
                            "--budget", "2000"],
                           cwd=root, capture_output=True, text=True,
                           timeout=120)
        ctx = "Retrieved context from the codebase:\n" + \
            (p.stdout or "(no output)")[:8000]
    else:
        ctx = "Retrieved context from the codebase:\n" + \
            engram_context(root, q["question"])
    prompt = (f"{PREAMBLE_TMPL.format(name=REPO_NAME)}\n\n{ctx}\n\n"
              f"Question: {q['question']}")
    try:
        answer = ask_llm(prompt)
    except subprocess.TimeoutExpired:
        answer = "(timeout)"
    return {
        "qid": q["qid"], "type": q["type"], "condition": cond,
        "answer": answer[:300], "gold": q["gold"],
        "correct": is_correct(answer, q["gold"], q["type"]),
    }


def main() -> int:
    global RESULTS
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("questions", type=Path)
    ap.add_argument("--conditions", default="none,grep,engram")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--name", default="engram",
                    help="codebase name told to the subject model")
    args = ap.parse_args()
    RESULTS = args.results
    global REPO_NAME
    REPO_NAME = args.name
    root = args.root.resolve()
    questions = json.loads(args.questions.read_text())
    conds = args.conditions.split(",")

    done = set()
    if RESULTS.exists():
        for line in RESULTS.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["qid"], r["condition"]))

    jobs = [(q, c) for q in questions for c in conds
            if (q["qid"], c) not in done]
    print(f"{len(jobs)} calls ({len(questions)} questions x {conds})",
          file=sys.stderr)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(run_one, root, q, c) for q, c in jobs]
        for i, fut in enumerate(futures):
            r = fut.result()
            with RESULTS.open("a") as fh:
                fh.write(json.dumps(r) + "\n")
            mark = "+" if r["correct"] else " "
            print(f"[{i+1}/{len(jobs)}] {mark} {r['condition']:>6} "
                  f"{r['qid']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
