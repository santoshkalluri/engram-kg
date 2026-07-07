#!/usr/bin/env python3
"""Agent-in-the-loop localization A/B.

Same agent (claude -p haiku), same read-only tools (Read/Grep/Glob), same
repo checkout at the issue's base commit, same task: name the files that
must be edited to fix the issue. One variable:

  bare    agent explores cold
  engram  agent gets engram's 2000-token context pack prepended

Metrics per instance: gold-file recall@5, anyhit@5, agent turns,
wall-time, cost. If grounding does not help an agent that can already
explore, that is the finding.

Usage: python run_ab.py [--per-repo 2] [--repos flask,requests]
Results stream to ab_results.jsonl (resumable).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGRAM_ROOT = HERE.parent.parent
SWE_DIR = ENGRAM_ROOT / "bench" / "swe"
REPOS_DIR = SWE_DIR / "repos"
RESULTS = HERE / "ab_results.jsonl"
sys.path.insert(0, str(ENGRAM_ROOT))

from engram.pipeline import build, default_db_path    # noqa: E402
from engram.retrieve import Retriever                 # noqa: E402
from engram.store import Store                        # noqa: E402

MODEL = "haiku"
TOOLS = "Read,Grep,Glob"
BUDGET = 2000
AGENT_TIMEOUT = 300


def sh(args: list[str], cwd: Path) -> str:
    p = subprocess.run(args, cwd=cwd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"{' '.join(args)}: {p.stderr[:500]}")
    return p.stdout


def gold_files(patch: str) -> list[str]:
    return sorted({m.group(2) for m in
                   re.finditer(r"^diff --git a/(\S+) b/(\S+)$", patch, re.M)
                   if m.group(2) != "/dev/null"})


def engram_pack(repo_dir: Path, question: str) -> str:
    store = Store(default_db_path(repo_dir))
    try:
        return Retriever(store).query(question[:2000]).render(BUDGET)
    finally:
        store.conn.close()


def parse_paths(text: str) -> list[str]:
    m = re.search(r"\[.*?\]", text, re.S)
    if m:
        try:
            arr = json.loads(m.group(0))
            return [str(p).strip("` ") for p in arr if isinstance(p, str)][:5]
        except json.JSONDecodeError:
            pass
    # fallback: path-looking tokens in order of appearance
    return re.findall(r"[\w./-]+\.\w{1,4}", text)[:5]


def run_agent(repo_dir: Path, prompt: str) -> dict:
    t0 = time.perf_counter()
    try:
        p = subprocess.run(
            ["claude", "-p", "--model", MODEL, "--allowedTools", TOOLS,
             "--output-format", "json"],
            input=prompt, capture_output=True, text=True,
            timeout=AGENT_TIMEOUT, cwd=repo_dir)
        d = json.loads(p.stdout) if p.stdout.strip() else {}
    except subprocess.TimeoutExpired:
        return {"paths": [], "turns": -1, "secs": AGENT_TIMEOUT,
                "cost": 0.0, "error": "timeout"}
    except json.JSONDecodeError:
        d = {"result": p.stdout}
    return {
        "paths": parse_paths(str(d.get("result", ""))),
        "turns": d.get("num_turns", -1),
        "secs": round(time.perf_counter() - t0, 1),
        "cost": round(d.get("total_cost_usd", 0.0), 4),
    }


def make_prompt(inst: dict, pack: str | None) -> str:
    ctx = (f"Retrieved context from a code knowledge graph of this "
           f"repository:\n{pack}\n\n" if pack else "")
    return (f"You are localizing a bug fix in the repository checked out in "
            f"the current directory ({inst['repo']}).\n\n{ctx}"
            f"GitHub issue:\n{inst['problem_statement'][:2000]}\n\n"
            f"Identify the file(s) that must be edited to fix this issue. "
            f"Explore with your tools as needed. Reply with ONLY a JSON "
            f"array of up to 5 repo-relative file paths, most likely first.")


def score(paths: list[str], gold: list[str]) -> dict:
    hits = sum(1 for g in gold if g in paths)
    return {"recall@5": hits / len(gold) if gold else 0.0,
            "anyhit@5": hits > 0}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-repo", type=int, default=2)
    ap.add_argument("--repos", default="")
    args = ap.parse_args()

    instances = json.loads(
        (SWE_DIR / "swebench_lite_test.json").read_text())
    by_repo = defaultdict(list)
    for inst in instances:
        by_repo[inst["repo"]].append(inst)
    only = {s for s in args.repos.split(",") if s}

    done = set()
    if RESULTS.exists():
        for line in RESULTS.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["instance_id"])

    for repo, group in sorted(by_repo.items()):
        short = repo.split("/")[1]
        if (only and short not in only) or not (REPOS_DIR / short).exists():
            continue
        repo_dir = REPOS_DIR / short
        sample = sorted(group, key=lambda r: r["instance_id"])[:args.per_repo]
        for inst in sample:
            iid = inst["instance_id"]
            if iid in done:
                continue
            print(f"-- {iid}", flush=True)
            try:
                sh(["git", "checkout", "-f", "-q", inst["base_commit"]], repo_dir)
                sh(["git", "clean", "-fdq", "-e", ".engram"], repo_dir)
                build(repo_dir, default_db_path(repo_dir))
                pack = engram_pack(repo_dir, inst["problem_statement"])
                gold = gold_files(inst["patch"])
                row = {"instance_id": iid, "repo": repo, "gold": gold}
                for cond, pk in (("bare", None), ("engram", pack)):
                    r = run_agent(repo_dir, make_prompt(inst, pk))
                    row[cond] = {**r, **score(r["paths"], gold)}
                    print(f"   {cond:>6}: r@5={row[cond]['recall@5']:.2f} "
                          f"turns={r['turns']} {r['secs']}s ${r['cost']}",
                          flush=True)
            except Exception as e:
                row = {"instance_id": iid, "repo": repo,
                       "error": str(e)[:300]}
                print(f"   ERROR {row['error'][:120]}")
            with RESULTS.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
    print("done ->", RESULTS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
