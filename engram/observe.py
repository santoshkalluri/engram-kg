"""The runtime layer: observe real execution and feed it back into the graph.

Static analysis guesses; execution knows. `engram observe -- pytest` runs any
Python command under a call tracer and ingests what actually happened:

- every observed caller->callee pair becomes a `calls` edge with confidence
  OBSERVED — a fourth provenance class, stronger than EXTRACTED, because it
  was witnessed, not parsed
- edges the static pass already had are *confirmed*; edges it could not see
  (getattr dispatch, registries, callbacks, duck typing) are *discovered*
- call counts land in node metadata as hot-path evidence

Zero LLM, deterministic given the same run. Python-only (the tracer rides
sys.setprofile inside the observed process).
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from .store import Store

_BOOTSTRAP = r'''
# engram runtime tracer (auto-generated; loaded via sitecustomize)
import atexit, json, os, sys, threading
from collections import Counter

_ROOT = os.environ.get("ENGRAM_OBSERVE_ROOT", "")
_OUT = os.environ.get("ENGRAM_OBSERVE_OUT", "")
_pairs = Counter()

def _rel(fn):
    if not fn or not fn.startswith(_ROOT):
        return None
    r = fn[len(_ROOT):].lstrip("/\\").replace("\\", "/")
    return r or None

def _qual(code):
    q = getattr(code, "co_qualname", code.co_name)
    parts = [p for p in q.split(".") if p != "<locals>"]
    if any(p.startswith("<") and p != "<module>" for p in parts):
        return None  # lambdas, genexprs, comprehensions
    return ".".join(parts)

def _profile(frame, event, arg):
    if event != "call":
        return
    code = frame.f_code
    cf = _rel(code.co_filename)
    if cf is None:
        return
    back = frame.f_back
    if back is None:
        return
    pf = _rel(back.f_code.co_filename)
    if pf is None:
        return
    cq, pq = _qual(code), _qual(back.f_code)
    if cq is None or pq is None:
        return
    _pairs[(pf, pq, cf, cq)] += 1

def _dump():
    sys.setprofile(None)
    threading.setprofile(None)
    if not _OUT or not _pairs:
        return
    try:
        path = os.path.join(_OUT, "obs-%d.jsonl" % os.getpid())
        with open(path, "w", encoding="utf-8") as f:
            for (pf, pq, cf, cq), n in _pairs.items():
                f.write(json.dumps([pf, pq, cf, cq, n]) + "\n")
    except OSError:
        pass

if _ROOT and _OUT:
    atexit.register(_dump)
    threading.setprofile(_profile)
    sys.setprofile(_profile)
'''


def run_observed(root: Path, cmd: list[str]) -> tuple[int, Counter]:
    """Run cmd under the tracer; returns (exit_code, pair counter)."""
    root = root.resolve()
    with tempfile.TemporaryDirectory(prefix="engram-obs-") as tmp:
        boot = Path(tmp) / "boot"
        boot.mkdir()
        (boot / "sitecustomize.py").write_text(_BOOTSTRAP, encoding="utf-8")
        out = Path(tmp) / "out"
        out.mkdir()
        env = dict(os.environ)
        env["PYTHONPATH"] = str(boot) + os.pathsep + env.get("PYTHONPATH", "")
        env["ENGRAM_OBSERVE_ROOT"] = str(root)
        env["ENGRAM_OBSERVE_OUT"] = str(out)
        proc = subprocess.run(cmd, cwd=str(root), env=env)
        pairs: Counter = Counter()
        for f in sorted(out.glob("obs-*.jsonl")):
            for line in f.read_text(encoding="utf-8").splitlines():
                try:
                    pf, pq, cf, cq, n = json.loads(line)
                except (json.JSONDecodeError, ValueError):
                    continue
                pairs[(pf, pq, cf, cq)] += n
        return proc.returncode, pairs


def _node_key(rel: str, qual: str) -> str:
    return rel if qual == "<module>" else f"{rel}::{qual}"


def ingest(store: Store, pairs: Counter) -> dict:
    """Merge observed calls into the graph. Returns honest stats."""
    keys = set()
    for pf, pq, cf, cq in pairs:
        keys.add(_node_key(pf, pq))
        keys.add(_node_key(cf, cq))
    idmap = store.node_ids(sorted(keys))

    static: set[tuple[int, int]] = set()
    for r in store.conn.execute(
            "SELECT src, dst, confidence FROM edges WHERE relation='calls'"):
        static.add((r["src"], r["dst"]))

    confirmed = discovered = unmapped = 0
    callee_counts: Counter = Counter()
    for (pf, pq, cf, cq), n in sorted(pairs.items()):
        src = idmap.get(_node_key(pf, pq))
        dst = idmap.get(_node_key(cf, cq))
        if src is None or dst is None or src == dst:
            unmapped += 1
            continue
        was_static = (src, dst) in static
        confirmed += was_static
        discovered += not was_static
        callee_counts[dst] += n
        # OBSERVED supersedes static provenance on the same edge: witnessed,
        # not parsed. weight carries the raw call count for hot-path queries.
        store.conn.execute(
            "INSERT INTO edges(src, dst, relation, confidence, score, weight, file_id, line) "
            "VALUES(?,?,?,?,?,?,?,?) "
            "ON CONFLICT(src, dst, relation) DO UPDATE SET confidence='OBSERVED', "
            "score=1.0, weight=excluded.weight",
            (src, dst, "calls", "OBSERVED", 1.0, float(n),
             store.file_id(pf), None))

    for dst, n in callee_counts.items():
        row = store.conn.execute("SELECT meta FROM nodes WHERE id=?", (dst,)).fetchone()
        meta = json.loads(row["meta"]) if row and row["meta"] else {}
        meta["observed_calls"] = meta.get("observed_calls", 0) + n
        store.conn.execute("UPDATE nodes SET meta=? WHERE id=?",
                           (json.dumps(meta), dst))
    store.conn.commit()
    return {"pairs": len(pairs), "confirmed_static": confirmed,
            "discovered_dynamic": discovered, "unmapped": unmapped,
            "total_calls": sum(pairs.values())}


def observe(store: Store, root: Path, cmd: list[str]) -> tuple[int, dict]:
    code, pairs = run_observed(root, cmd)
    stats = ingest(store, pairs) if pairs else {"pairs": 0}
    return code, stats
