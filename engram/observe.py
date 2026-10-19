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
_tested = Counter()   # (pytest_test_id, callee_file, callee_qual) -> calls
_tpairs = Counter()   # (pytest_test_id, pf, pq, cf, cq) -> calls: the edges
                      # each test actually traversed (per-test paths)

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
    cq = _qual(code)
    if cq is None:
        return
    back = frame.f_back
    pf = _rel(back.f_code.co_filename) if back is not None else None
    pq = _qual(back.f_code) if pf is not None else None
    # nearest in-root ancestor: callbacks invoked through stdlib frames
    # (ast.NodeVisitor dispatch, json hooks) still have an in-root cause;
    # bridging the gap keeps per-test path chains connected
    af, aq = pf, pq
    if af is None or aq is None:
        b = back.f_back if back is not None else None
        while b is not None:
            f_ = _rel(b.f_code.co_filename)
            if f_ is not None:
                q_ = _qual(b.f_code)
                if q_ is not None:
                    af, aq = f_, q_
                    break
            b = b.f_back
    t = os.environ.get("PYTEST_CURRENT_TEST")
    if t:
        tid = t.split(" ")[0]
        _tested[(tid, cf, cq)] += 1
        if af is not None and aq is not None:
            _tpairs[(tid, af, aq, cf, cq)] += 1
    # caller->callee graph edges stay direct-parent only (no bridging:
    # a collapsed stdlib hop is path data, not a `calls` fact)
    if pf is not None and pq is not None:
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
            for (tid, cf, cq), n in _tested.items():
                f.write(json.dumps(["T", tid, cf, cq, n]) + "\n")
            for (tid, pf, pq, cf, cq), n in _tpairs.items():
                f.write(json.dumps(["P", tid, pf, pq, cf, cq, n]) + "\n")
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
        tested: Counter = Counter()
        tpairs: Counter = Counter()
        for f in sorted(out.glob("obs-*.jsonl")):
            for line in f.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                    if rec and rec[0] == "T":
                        _t, tid, cf, cq, n = rec
                        tested[(tid, cf, cq)] += n
                    elif rec and rec[0] == "P":
                        _t, tid, pf, pq, cf, cq, n = rec
                        tpairs[(tid, pf, pq, cf, cq)] += n
                    else:
                        pf, pq, cf, cq, n = rec
                        pairs[(pf, pq, cf, cq)] += n
                except (json.JSONDecodeError, ValueError, IndexError):
                    continue
        return proc.returncode, pairs, tested, tpairs


def _node_key(rel: str, qual: str) -> str:
    return rel if qual == "<module>" else f"{rel}::{qual}"


def _test_node_key(pytest_id: str) -> str:
    """pytest id -> engram node key: tests/f.py::TestC::test_m[param]
    becomes tests/f.py::TestC.test_m (qual is dotted, params dropped)."""
    parts = pytest_id.split("::")
    if len(parts) < 2:
        return pytest_id
    qual = ".".join(parts[1:])
    return f"{parts[0]}::{qual.split('[')[0]}"


def ingest_tested(store: Store, tested: Counter) -> int:
    """`exercises` edges: test -> function it was WITNESSED reaching.

    Attribution is transitive (every call under a test credits that test),
    so one green traced run yields, per function, the exact set of tests
    that dynamically depend on it — deterministic predictive test
    selection, and the witnessed tier of `engram impact`.
    """
    agg: Counter = Counter()
    keys = set()
    for (tid, cf, cq), n in tested.items():
        tkey = _test_node_key(tid)
        fkey = _node_key(cf, cq)
        agg[(tkey, fkey)] += n
        keys.update((tkey, fkey))
    idmap = store.node_ids(sorted(keys))
    made = 0
    for (tkey, fkey), n in sorted(agg.items()):
        src, dst = idmap.get(tkey), idmap.get(fkey)
        if src is None or dst is None or src == dst:
            continue
        store.conn.execute(
            "INSERT INTO edges(src, dst, relation, confidence, score, weight, file_id, line) "
            "VALUES(?,?,?,?,?,?,?,?) "
            "ON CONFLICT(src, dst, relation) DO UPDATE SET weight=excluded.weight",
            (src, dst, "exercises", "OBSERVED", 1.0, float(n), None, None))
        made += 1
    store.conn.commit()
    return made


def ingest_paths(store: Store, tpairs: Counter) -> int:
    """Persist per-test traversed edges (the `traced` table)."""
    keys = set()
    for (tid, pf, pq, cf, cq), _n in tpairs.items():
        keys.update((_test_node_key(tid), _node_key(pf, pq), _node_key(cf, cq)))
    idmap = store.node_ids(sorted(keys))
    made = 0
    for (tid, pf, pq, cf, cq), n in sorted(tpairs.items()):
        t = idmap.get(_test_node_key(tid))
        s = idmap.get(_node_key(pf, pq))
        d = idmap.get(_node_key(cf, cq))
        if t is None or s is None or d is None or s == d:
            continue
        store.conn.execute(
            "INSERT INTO traced(test, src, dst, n) VALUES(?,?,?,?) "
            "ON CONFLICT(test, src, dst) DO UPDATE SET n = n + excluded.n",
            (t, s, d, float(n)))
        made += 1
    store.conn.commit()
    return made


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
    code, pairs, tested, tpairs = run_observed(root, cmd)
    stats = ingest(store, pairs) if pairs else {"pairs": 0}
    stats["exercises_edges"] = ingest_tested(store, tested) if tested else 0
    stats["traced_paths"] = ingest_paths(store, tpairs) if tpairs else 0
    if pairs:
        # observed edges changed the graph: refresh the adjacency cache here,
        # since reading a map never writes it
        from .graphops import LAZY_EDGE_THRESHOLD, Graph
        if store.edge_count() <= LAZY_EDGE_THRESHOLD:
            Graph(store, eager=True, use_cache=False).save_cache(store)
    return code, stats
