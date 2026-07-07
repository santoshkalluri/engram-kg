import os
import sqlite3
import stat

from engram.store import SCHEMA_VERSION, Store

# Faithful replica of the v1 on-disk schema (pre-porter FTS, no chunks.kind,
# as shipped in commit e8e6a6d).
V1_SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE files (
  id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL, lang TEXT NOT NULL,
  kind TEXT NOT NULL, sha256 TEXT NOT NULL, mtime REAL NOT NULL, size INTEGER NOT NULL);
CREATE TABLE nodes (
  id INTEGER PRIMARY KEY, key TEXT UNIQUE NOT NULL, name TEXT NOT NULL,
  kind TEXT NOT NULL, file_id INTEGER REFERENCES files(id) ON DELETE CASCADE,
  line_start INTEGER, line_end INTEGER, signature TEXT, doc TEXT,
  community INTEGER, meta TEXT);
CREATE TABLE edges (
  id INTEGER PRIMARY KEY, src INTEGER NOT NULL, dst INTEGER NOT NULL,
  relation TEXT NOT NULL, confidence TEXT NOT NULL, score REAL NOT NULL DEFAULT 1.0,
  weight REAL NOT NULL DEFAULT 1.0, file_id INTEGER, line INTEGER,
  UNIQUE(src, dst, relation));
CREATE TABLE chunks (
  id INTEGER PRIMARY KEY, node_id INTEGER, file_id INTEGER NOT NULL,
  line_start INTEGER NOT NULL, line_end INTEGER NOT NULL, text TEXT NOT NULL);
CREATE TABLE communities (
  id INTEGER PRIMARY KEY, label TEXT, size INTEGER, cohesion REAL, summary TEXT);
CREATE VIRTUAL TABLE node_fts USING fts5(name, tokens, doc, path, content='');
CREATE VIRTUAL TABLE chunk_fts USING fts5(text, tokens, content='');
"""


def _make_v1_db(path):
    conn = sqlite3.connect(str(path))
    conn.executescript(V1_SCHEMA)
    conn.execute("INSERT INTO meta VALUES('schema_version', '1')")
    conn.execute("INSERT INTO files VALUES(1, 'a.py', 'python', 'code', 'x', 0, 10)")
    conn.execute("INSERT INTO nodes(id, key, name, kind, file_id, line_start, line_end) "
                 "VALUES(1, 'a.py::split_communities', 'split_communities', "
                 "'function', 1, 1, 3)")
    conn.execute("INSERT INTO chunks(id, node_id, file_id, line_start, line_end, text) "
                 "VALUES(1, 1, 1, 1, 3, 'def split_communities():\n    pass')")
    conn.execute("INSERT INTO node_fts(rowid, name, tokens, doc, path) "
                 "VALUES(1, 'split_communities', 'split communities', '', 'a.py')")
    conn.execute("INSERT INTO chunk_fts(rowid, text, tokens) "
                 "VALUES(1, 'def split_communities(): pass', 'split communities')")
    conn.commit()
    conn.close()


def test_v1_db_upgrades_in_place(tmp_path):
    db = tmp_path / ".engram" / "engram.db"
    db.parent.mkdir()
    _make_v1_db(db)

    store = Store(db)  # must migrate, not crash
    assert store.get_meta("schema_version") == str(SCHEMA_VERSION)

    # new column exists and old rows carry the default
    row = store.conn.execute("SELECT kind FROM chunks WHERE id=1").fetchone()
    assert row["kind"] == "code"

    # data survived
    assert store.node_id("a.py::split_communities") == 1

    # FTS was rebuilt with the porter tokenizer: a stemmed query variant
    # ("community") must now match the indexed "communities"
    hits = store.search_nodes(["community"])
    assert any(nid == 1 for nid, _s in hits)
    hits = store.search_chunks(["community"])
    assert any(cid == 1 for cid, _s in hits)

    # v2 tables usable on the migrated db (would fail before migration)
    from engram.store import ChunkRec
    store.insert_chunks([ChunkRec("a.py::split_communities", "a.py", 0, 0,
                                  "NOTE: migrated fine", kind="note")])
    store.replace_rawrefs("a.py", [("call", {"caller_key": "a.py", "name": "x"})])
    store.close()


def test_current_version_open_is_noop(built):
    _corpus, store, _stats = built
    v = store.get_meta("schema_version")
    n = store.node_count()
    store.close()
    store2 = Store(store.db_path)
    assert store2.get_meta("schema_version") == v
    assert store2.node_count() == n
    store2.close()


def test_permissions_hardened(built):
    corpus, store, _stats = built
    d = corpus / ".engram"
    assert stat.S_IMODE(os.stat(d).st_mode) == 0o700
    for suffix in ("", "-wal", "-shm"):
        p = d / f"engram.db{suffix}"
        if p.exists():
            assert stat.S_IMODE(os.stat(p).st_mode) == 0o600, p


def test_permissions_repaired_on_reopen(built):
    corpus, store, _stats = built
    store.close()
    d = corpus / ".engram"
    os.chmod(d, 0o775)
    os.chmod(d / "engram.db", 0o644)
    s = Store(d / "engram.db")   # reopening must re-harden
    assert stat.S_IMODE(os.stat(d).st_mode) == 0o700
    assert stat.S_IMODE(os.stat(d / "engram.db").st_mode) == 0o600
    s.close()
