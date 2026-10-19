"""Reading a map must not write to it: query/explain/impact/overview leave the
map file byte-identical (same sha256, same mtime, same last_build)."""

import hashlib
import os
import sqlite3
from pathlib import Path

from engram.blindspots import generate as blindspots
from engram.cli import main as cli
from engram.impact import impact
from engram.memory import lessons
from engram.pipeline import build
from engram.retrieve import Retriever
from engram.store import Store


def _fingerprint(db: Path) -> tuple[str, int, str]:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        built = con.execute("SELECT value FROM meta WHERE key='last_build'").fetchone()[0]
    finally:
        con.close()
    return hashlib.sha256(db.read_bytes()).hexdigest(), db.stat().st_mtime_ns, built


def _querylog_count(db: Path) -> int:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return con.execute("SELECT COUNT(*) FROM querylog").fetchone()[0]
    except sqlite3.OperationalError:
        return 0
    finally:
        con.close()


def test_read_paths_leave_the_map_untouched(built, capsys):
    corpus, store, _stats = built
    store.close()
    db = corpus / ".engram" / "engram.db"
    before = _fingerprint(db)
    logged = _querylog_count(db)

    s = Store(db, readonly=True)
    r = Retriever(s)
    assert r.query("how does login validate the token").passages
    assert "login" in r.explain("login")
    assert "login" in r.why("login")
    assert r.path("login", "check_signature")
    assert r.overview()
    assert impact(s, r.graph, "check_signature")
    assert "last query" in blindspots(s)            # in-memory timings still shown
    assert s.get_meta("graph_cache_hit") == "1"     # build wrote the cache; no write here
    assert lessons(s)
    s.close()
    for cmd in (["query", "token validation"], ["explain", "login"],
                ["impact", "check_signature"], ["overview"], ["why", "login"],
                ["path", "login", "check_signature"], ["blindspots"], ["lessons"],
                ["stats"]):
        assert cli(["--db", str(db), *cmd]) == 0, cmd
    capsys.readouterr()

    after = _fingerprint(db)
    print(f"sha256 {before[0]} -> {after[0]}; mtime_ns {before[1]} -> {after[1]}; "
          f"last_build {before[2]} -> {after[2]}")
    assert after == before
    # querylog is a feature: still recorded from a readonly-opened retriever
    assert _querylog_count(db) == logged + 2


def test_build_still_writes(built):
    corpus, store, _stats = built
    store.close()
    db = corpus / ".engram" / "engram.db"
    before = _fingerprint(db)
    (corpus / "pkg" / "helper.py").write_text(
        (corpus / "pkg" / "helper.py").read_text() + "\ndef extra():\n    return 1\n")
    build(corpus)
    after = _fingerprint(db)
    assert after[0] != before[0] and after[2] != before[2]


def test_readonly_store_refuses_writes_and_flags_old_schema(built, capsys):
    corpus, store, _stats = built
    store.set_meta("schema_version", "3")
    store.close()
    db = corpus / ".engram" / "engram.db"
    s = Store(db, readonly=True)
    assert "run `engram build`" in capsys.readouterr().err
    assert s.node_count() > 0                       # read on as is
    s.set_meta("k", "v")                            # in memory only
    assert s.get_meta("k") == "v"
    s.close()
    assert sqlite3.connect(db).execute(
        "SELECT COUNT(*) FROM meta WHERE key='k'").fetchone()[0] == 0
    assert oct(os.stat(db).st_mode & 0o777) == "0o600"
