"""The intent layer: mine git history into the graph.

Code files record WHAT the system does. The WHY — intent, traps, hidden
coupling, ownership — is recorded elsewhere:

- commit messages   -> written-down intent, indexed as searchable chunks
- co-change pairs   -> files that repeatedly change together with no
                       structural edge = the "secret dependency" humans know
- fix-density       -> files that keep needing fixes = the traps
- blame/authorship  -> who actually knows this code

All deterministic, zero LLM. Provenance: commit facts are EXTRACTED (they are
literally recorded); co_changes edges are INFERRED with support-based scores.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .store import ChunkRec, EdgeRec, Store

MAX_COMMITS = 5000
MAX_COCHANGE_FILES = 20      # bigger commits are refactors/formatting, not intent
MIN_COCHANGE_SUPPORT = 3
MAX_PARTNERS_PER_FILE = 5
MAX_HISTORY_PER_FILE = 36    # most recent messages kept per file
_FIX_RE = re.compile(
    r"\b(fix|fixes|fixed|bug|revert|hotfix|regression|crash|leak|vuln|cve|"
    r"security|broke|broken|fault|defect)\b", re.IGNORECASE)
_SEP = "\x01"


@dataclass
class Commit:
    sha: str
    author: str
    when: int          # unix
    subject: str
    files: list[str]


def _git(root: Path, *args: str, timeout: int = 120) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(root), *args],
                           capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout if r.returncode == 0 else None


def load_commits(root: Path, known_files: set[str]) -> list[Commit] | None:
    """Parse history; file paths relativized to the scan root. None = no git."""
    top = _git(root, "rev-parse", "--show-toplevel")
    if top is None:
        return None
    prefix = ""
    try:
        rel = root.resolve().relative_to(Path(top.strip()).resolve())
        prefix = "" if str(rel) == "." else str(rel).replace("\\", "/") + "/"
    except ValueError:
        return None
    # Path-limit the log to the scan root: otherwise MAX_COMMITS most-recent
    # commits of a huge monorepo (e.g. the kernel) rarely touch the scanned
    # subtree, leaving the intent layer nearly empty.
    log_args = ["log", "--no-merges", f"--max-count={MAX_COMMITS}",
                "--date=unix", f"--pretty=format:%h{_SEP}%an{_SEP}%ad{_SEP}%s",
                "--name-only"]
    if prefix:
        # git runs with -C root, so pathspecs are relative to root, not the
        # toplevel: limit to "." (the scan root). Passing the toplevel-relative
        # prefix here silently matched nothing for every subdirectory map.
        log_args += ["--", "."]
    out = _git(root, *log_args, timeout=600)
    if out is None:
        return None
    commits: list[Commit] = []
    cur: Commit | None = None
    for line in out.splitlines():
        if _SEP in line:
            sha, author, when, subject = line.split(_SEP, 3)
            try:
                ts = int(when)
            except ValueError:
                ts = 0
            cur = Commit(sha, author, ts, subject.strip(), [])
            commits.append(cur)
        elif line.strip() and cur is not None:
            p = line.strip().replace("\\", "/")
            if prefix:
                if not p.startswith(prefix):
                    continue
                p = p[len(prefix):]
            if p in known_files:
                cur.files.append(p)
    return commits


def mine(store: Store, root: Path) -> dict:
    """Mine history into the store. Returns stats; {} when not a git repo."""
    known = set(store.manifest())
    commits = load_commits(root, known)
    if commits is None:
        return {}

    # reset previous intent data (idempotent rebuilds)
    store.delete_chunks_by_kind("history")
    store.delete_edges_by_relation(["co_changes"])

    per_file: dict[str, list[Commit]] = defaultdict(list)
    pair_support: Counter = Counter()
    for c in commits:
        for f in c.files:
            per_file[f].append(c)
        if 2 <= len(c.files) <= MAX_COCHANGE_FILES:
            fs = sorted(set(c.files))
            for i in range(len(fs)):
                for j in range(i + 1, len(fs)):
                    pair_support[(fs[i], fs[j])] += 1

    # --- per-file intent metadata on the file node --------------------------
    n_meta = 0
    for f, cs in per_file.items():
        nid = store.node_id(f)
        if nid is None:
            continue
        fixes = [c for c in cs if _FIX_RE.search(c.subject)]
        authors = Counter(c.author for c in cs)
        meta_row = store.conn.execute(
            "SELECT meta FROM nodes WHERE id=?", (nid,)).fetchone()
        meta = json.loads(meta_row["meta"]) if meta_row and meta_row["meta"] else {}
        meta["git"] = {
            "commits": len(cs),
            "fix_commits": len(fixes),
            "trap_score": round(len(fixes) / len(cs), 3) if len(cs) >= 5 else None,
            "last_touched": max((c.when for c in cs), default=0),
            "owners": [a for a, _n in authors.most_common(2)],
        }
        store.conn.execute("UPDATE nodes SET meta=? WHERE id=?",
                           (json.dumps(meta), nid))
        n_meta += 1

    # --- commit messages as searchable history chunks ------------------------
    hist_chunks: list[ChunkRec] = []
    from datetime import datetime, timezone
    for f, cs in per_file.items():
        recent = cs[:MAX_HISTORY_PER_FILE]
        lines = []
        for c in recent:
            day = datetime.fromtimestamp(c.when, tz=timezone.utc).strftime("%Y-%m-%d") \
                if c.when else "?"
            lines.append(f"{c.sha} {day} {c.author}: {c.subject}")
        for i in range(0, len(lines), 12):
            block = lines[i:i + 12]
            hist_chunks.append(ChunkRec(
                f, f, 0, 0, f"change history of {f}:\n" + "\n".join(block),
                kind="history"))
    n_hist = store.insert_chunks(hist_chunks)

    # --- co-change edges (only where no structural edge explains it) ---------
    edges: list[EdgeRec] = []
    partners: Counter = Counter()
    linked: set[tuple[int, int]] = set()
    for r in store.conn.execute(
            "SELECT src, dst FROM edges WHERE relation != 'co_changes'"):
        linked.add((r["src"], r["dst"]))
        linked.add((r["dst"], r["src"]))
    for (a, b), support in pair_support.most_common():
        if support < MIN_COCHANGE_SUPPORT:
            break
        if partners[a] >= MAX_PARTNERS_PER_FILE or partners[b] >= MAX_PARTNERS_PER_FILE:
            continue
        na, nb = store.node_id(a), store.node_id(b)
        if na is None or nb is None or (na, nb) in linked:
            continue
        score = min(0.55 + 0.05 * support, 0.9)
        edges.append(EdgeRec(a, b, "co_changes", "INFERRED", score, score))
        partners[a] += 1
        partners[b] += 1
    n_edges = store.insert_edges(edges)
    store.conn.commit()
    return {"commits": len(commits), "files_with_history": n_meta,
            "history_chunks": n_hist, "co_change_edges": n_edges}


def symbol_log(root: Path, rel: str, line_start: int, line_end: int,
               limit: int = 10) -> list[str]:
    """Line-precise history of one symbol via `git log -L` (on demand)."""
    if not line_start or not line_end:
        return []
    out = _git(root, "log", f"-L{line_start},{line_end}:{rel}",
               f"--max-count={limit}", "--date=short", "--no-patch",
               "--pretty=format:%h %ad %an: %s", timeout=60)
    if not out:
        return []
    return [l for l in out.splitlines() if l.strip()][:limit]
