#!/usr/bin/env python3
"""SWE-bench Lite localization benchmark for engram.

For each sampled instance: checkout repo@base_commit, `engram build`
(incremental), query with the raw issue text, and measure whether the
files the gold patch actually edited appear in the retrieved context.

Conditions:
  engram   — full pipeline (BM25+RM3 seeds -> PPR -> hybrid passage rank)
  bm25     — same FTS5 index, chunk BM25 only (ablation: no expansion,
             no graph, no hybrid rank)

Metrics per instance (gold = files edited by the gold code patch):
  recall@5/10/20  — fraction of gold files in the top-k ranked unique files
  anyhit@10       — at least one gold file in top 10
  budget_recall   — fraction of gold files visible in the rendered
                    2000-token answer (the context an agent actually gets)

Usage:
  python run_swe.py [--per-repo 5] [--repos flask,requests] [--budget 2000]
Results stream to results.jsonl (resumable: done instances are skipped).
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
sys.path.insert(0, str(ENGRAM_ROOT))

from engram.ids import subtokens                      # noqa: E402
from engram.pipeline import build, default_db_path    # noqa: E402
from engram.retrieve import Retriever                 # noqa: E402
from engram.store import Store                        # noqa: E402

REPOS_DIR = HERE / "repos"
RESULTS = HERE / "results.jsonl"
QUERY_CHARS = 2000          # issue text fed to retrieval (title + core body)
TOP_NODES = 40
MAX_PASSAGES = 60           # enough distinct files for recall@20


def sh(args: list[str], cwd: Path, check: bool = True) -> str:
    p = subprocess.run(args, cwd=cwd, capture_output=True, text=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"{' '.join(args)} failed in {cwd}:\n{p.stderr[:2000]}")
    return p.stdout


def gold_files(patch: str) -> list[str]:
    """Files edited by the gold patch (b-side paths, deletions excluded)."""
    out = []
    for m in re.finditer(r"^diff --git a/(\S+) b/(\S+)$", patch, re.M):
        if m.group(2) != "/dev/null":
            out.append(m.group(2))
    return sorted(set(out))


def ranked_files_engram(ans) -> list[str]:
    seen: dict[str, None] = {}
    for p in ans.passages:
        seen.setdefault(p.file, None)
    return list(seen)


def ranked_files_bm25(store: Store, question: str) -> list[str]:
    """Same index, lexical only: rank files by their best chunk BM25."""
    terms = [t for t in subtokens(question) if len(t) >= 2]
    hits = store.search_chunks(list(dict.fromkeys(terms)), limit=400)
    rows = store.get_chunks([cid for cid, _ in hits])
    best: dict[str, float] = {}
    for cid, bm25 in hits:
        r = rows.get(cid)
        if r is None:
            continue
        f = r["file_path"]
        if f and bm25 > best.get(f, -1.0):
            best[f] = bm25
    return [f for f, _s in sorted(best.items(), key=lambda kv: -kv[1])]


def recall_at(ranked: list[str], gold: list[str], k: int) -> float:
    top = set(ranked[:k])
    return sum(1 for g in gold if g in top) / len(gold)


def score(ranked: list[str], gold: list[str]) -> dict:
    return {
        "recall@5": recall_at(ranked, gold, 5),
        "recall@10": recall_at(ranked, gold, 10),
        "recall@20": recall_at(ranked, gold, 20),
        "anyhit@10": any(g in ranked[:10] for g in gold),
        "top10": ranked[:10],
    }


def commit_epoch(repo_dir: Path, sha: str) -> int:
    return int(sh(["git", "show", "-s", "--format=%ct", sha], repo_dir).strip())


def run_instance(inst: dict, repo_dir: Path, budget: int) -> dict:
    sha = inst["base_commit"]
    sh(["git", "checkout", "-f", "-q", sha], repo_dir)
    sh(["git", "clean", "-fdq", "-e", ".engram"], repo_dir)

    t0 = time.perf_counter()
    build(repo_dir, default_db_path(repo_dir))
    build_s = time.perf_counter() - t0

    gold = gold_files(inst["patch"])
    question = inst["problem_statement"][:QUERY_CHARS]

    store = Store(default_db_path(repo_dir))
    try:
        t0 = time.perf_counter()
        ans = Retriever(store).query(question, top_nodes=TOP_NODES,
                                     max_passages=MAX_PASSAGES)
        query_s = time.perf_counter() - t0
        eng_ranked = ranked_files_engram(ans)
        rendered = ans.render(budget)
        visible = {p.file for p in ans.passages if f"{p.file}:{p.line_start}" in rendered}
        bm_ranked = ranked_files_bm25(store, question)
    finally:
        store.conn.close()

    return {
        "instance_id": inst["instance_id"],
        "repo": inst["repo"],
        "gold": gold,
        "engram": score(eng_ranked, gold),
        "bm25": score(bm_ranked, gold),
        "budget_recall": (sum(1 for g in gold if g in visible) / len(gold)) if gold else 0.0,
        "build_s": round(build_s, 1),
        "query_s": round(query_s, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-repo", type=int, default=5)
    ap.add_argument("--repos", default="", help="comma list of repo shortnames to include")
    ap.add_argument("--budget", type=int, default=2000)
    args = ap.parse_args()

    instances = json.loads((HERE / "swebench_lite_test.json").read_text())
    by_repo: dict[str, list[dict]] = defaultdict(list)
    for inst in instances:
        by_repo[inst["repo"]].append(inst)

    only = {s for s in args.repos.split(",") if s}
    done = set()
    if RESULTS.exists():
        for line in RESULTS.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["instance_id"])

    REPOS_DIR.mkdir(exist_ok=True)
    for repo, group in sorted(by_repo.items()):
        short = repo.split("/")[1]
        if only and short not in only:
            continue
        sample = sorted(group, key=lambda r: r["instance_id"])[:args.per_repo]
        if all(i["instance_id"] in done for i in sample):
            print(f"== {repo}: all {len(sample)} done, skipping")
            continue

        repo_dir = REPOS_DIR / short
        if not repo_dir.exists():
            print(f"== cloning {repo}")
            sh(["git", "clone", "-q", f"https://github.com/{repo}", str(repo_dir)],
               HERE)
        # chronological checkout order keeps incremental rebuilds cheap
        sample.sort(key=lambda r: commit_epoch(repo_dir, r["base_commit"]))

        for inst in sample:
            iid = inst["instance_id"]
            if iid in done:
                continue
            print(f"-- {iid}", flush=True)
            try:
                res = run_instance(inst, repo_dir, args.budget)
            except Exception as e:  # record, keep going
                res = {"instance_id": iid, "repo": repo, "error": str(e)[:500]}
            with RESULTS.open("a") as fh:
                fh.write(json.dumps(res) + "\n")
            if "error" in res:
                print(f"   ERROR {res['error'][:120]}")
            else:
                print(f"   engram r@10={res['engram']['recall@10']:.2f} "
                      f"bm25 r@10={res['bm25']['recall@10']:.2f} "
                      f"budget={res['budget_recall']:.2f} "
                      f"(build {res['build_s']}s, query {res['query_s']}s)")
    print("done ->", RESULTS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
