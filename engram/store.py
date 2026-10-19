"""SQLite persistence layer: nodes, edges, chunks, FTS5 indexes, manifest."""

from __future__ import annotations

import json
import os
import sqlite3
import stat
import time
from dataclasses import dataclass, field
from pathlib import Path

from .ids import token_blob

SCHEMA_VERSION = 4

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);

CREATE TABLE IF NOT EXISTS files (
  id INTEGER PRIMARY KEY,
  path TEXT UNIQUE NOT NULL,          -- repo-relative, forward slashes
  lang TEXT NOT NULL,
  kind TEXT NOT NULL,                 -- code | doc | config
  sha256 TEXT NOT NULL,
  mtime REAL NOT NULL,
  size INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS nodes (
  id INTEGER PRIMARY KEY,
  key TEXT UNIQUE NOT NULL,
  name TEXT NOT NULL,
  kind TEXT NOT NULL,                 -- module|class|function|method|section|concept|file|config
  file_id INTEGER REFERENCES files(id) ON DELETE CASCADE,
  line_start INTEGER,
  line_end INTEGER,
  signature TEXT,
  doc TEXT,
  community INTEGER,
  meta TEXT
);
CREATE INDEX IF NOT EXISTS idx_nodes_file ON nodes(file_id);
CREATE INDEX IF NOT EXISTS idx_nodes_name ON nodes(name);
CREATE INDEX IF NOT EXISTS idx_nodes_community ON nodes(community);

CREATE TABLE IF NOT EXISTS edges (
  id INTEGER PRIMARY KEY,
  src INTEGER NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
  dst INTEGER NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
  relation TEXT NOT NULL,             -- calls|imports|contains|inherits|references|links|similar|defines
  confidence TEXT NOT NULL,           -- EXTRACTED | INFERRED | AMBIGUOUS
  score REAL NOT NULL DEFAULT 1.0,
  weight REAL NOT NULL DEFAULT 1.0,
  file_id INTEGER REFERENCES files(id) ON DELETE CASCADE,
  line INTEGER,
  guarded INTEGER NOT NULL DEFAULT 0,  -- call site inside try: body
  UNIQUE(src, dst, relation)
);
CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src);
CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst);
CREATE INDEX IF NOT EXISTS idx_edges_file ON edges(file_id);

-- per-test traversed call edges from `engram observe` (failure propagation
-- must follow the path each test ACTUALLY took, not any static path)
CREATE TABLE IF NOT EXISTS traced (
  test INTEGER NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
  src INTEGER NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
  dst INTEGER NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
  n REAL NOT NULL DEFAULT 1.0,
  UNIQUE(test, src, dst)
);
CREATE INDEX IF NOT EXISTS idx_traced_test ON traced(test);
CREATE INDEX IF NOT EXISTS idx_traced_dst ON traced(dst);

CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY,
  node_id INTEGER REFERENCES nodes(id) ON DELETE CASCADE,
  file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
  line_start INTEGER NOT NULL,
  line_end INTEGER NOT NULL,
  text TEXT NOT NULL,
  kind TEXT NOT NULL DEFAULT 'code'   -- code | doc | history | caution
);
CREATE INDEX IF NOT EXISTS idx_chunks_node ON chunks(node_id);
CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks(file_id);

CREATE TABLE IF NOT EXISTS rawrefs (
  id INTEGER PRIMARY KEY,
  file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
  kind TEXT NOT NULL,                 -- call | import | link
  data TEXT NOT NULL                  -- JSON payload
);
CREATE INDEX IF NOT EXISTS idx_rawrefs_file ON rawrefs(file_id);

CREATE TABLE IF NOT EXISTS communities (
  id INTEGER PRIMARY KEY,
  label TEXT,
  size INTEGER,
  cohesion REAL,
  summary TEXT
);

CREATE TABLE IF NOT EXISTS graph_cache (
  key TEXT PRIMARY KEY,
  stamp TEXT NOT NULL,
  payload BLOB NOT NULL,
  created REAL NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS node_fts USING fts5(
  name, tokens, doc, path, content='', contentless_delete=1,
  tokenize='porter unicode61'
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(
  text, tokens, content='', contentless_delete=1,
  tokenize='porter unicode61'
);
"""


@dataclass
class NodeRec:
    key: str
    name: str
    kind: str
    file: str | None = None            # repo-relative path
    line_start: int | None = None
    line_end: int | None = None
    signature: str | None = None
    doc: str | None = None
    meta: dict = field(default_factory=dict)


@dataclass
class EdgeRec:
    src: str                           # node key
    dst: str                           # node key
    relation: str
    confidence: str = "EXTRACTED"
    score: float = 1.0
    weight: float = 1.0
    file: str | None = None
    line: int | None = None
    guarded: bool = False


@dataclass
class ChunkRec:
    node_key: str | None
    file: str
    line_start: int
    line_end: int
    text: str
    kind: str = "code"


class Store:
    def __init__(self, db_path: Path, readonly: bool = False):
        self.db_path = Path(db_path)
        # readonly: reading a map must not write to it (no schema script, no
        # meta, no chmod); set_meta lands in this dict so same-process callers
        # (blindspots) still see the last timings
        self.readonly = readonly
        self._mem_meta: dict[str, str] = {}
        if readonly:
            from urllib.parse import quote
            self.conn = sqlite3.connect(
                f"file:{quote(str(self.db_path.resolve()))}?mode=ro", uri=True)
            self.conn.row_factory = sqlite3.Row
            self.conn.execute("PRAGMA foreign_keys=ON")
            self._warn_if_outdated()
            return
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._harden_permissions()
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        # owner-only BEFORE first write, so -wal/-shm inherit the mode
        self._chmod_db_files()
        self.conn.executescript(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA foreign_keys=ON;"
        )
        self._migrate()
        self.conn.executescript(_SCHEMA)
        self.set_meta("schema_version", str(SCHEMA_VERSION))
        self._chmod_db_files()

    # -- privacy hardening ----------------------------------------------------
    # The store holds full source text, commit history, and notes; on shared
    # machines that must not be group/world readable.
    def _harden_permissions(self) -> None:
        try:
            os.chmod(self.db_path.parent, stat.S_IRWXU)          # 700
        except OSError:
            pass

    def _chmod_db_files(self) -> None:
        for suffix in ("", "-wal", "-shm"):
            p = Path(str(self.db_path) + suffix)
            if p.exists():
                try:
                    os.chmod(p, stat.S_IRUSR | stat.S_IWUSR)     # 600
                except OSError:
                    pass

    def _warn_if_outdated(self) -> None:
        """Readonly open: a map needing migration is read as is, with one line."""
        try:
            row = self.conn.execute(
                "SELECT value FROM meta WHERE key='schema_version'").fetchone()
            ver = int(row["value"]) if row else 1
        except (sqlite3.Error, ValueError):
            ver = 0
        if ver < SCHEMA_VERSION:
            import sys
            print(f"engram: map schema v{ver} is older than v{SCHEMA_VERSION}; "
                  f"run `engram build` to upgrade it (reading it as is)",
                  file=sys.stderr)

    # -- migrations -------------------------------------------------------------
    def _migrate(self) -> None:
        """Stepwise upgrade of an existing database; no-op on fresh ones."""
        has_meta = self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'"
        ).fetchone()
        if not has_meta:
            return  # fresh database: _SCHEMA creates everything at current version
        row = self.conn.execute(
            "SELECT value FROM meta WHERE key='schema_version'").fetchone()
        from_v = int(row["value"]) if row else 1
        if from_v >= SCHEMA_VERSION:
            return
        if from_v < 2:
            self._migrate_v1_to_v2()
        if from_v < 4:
            cols = [r[1] for r in self.conn.execute("PRAGMA table_info(edges)")]
            if "guarded" not in cols:
                self.conn.execute("ALTER TABLE edges ADD COLUMN guarded "
                                  "INTEGER NOT NULL DEFAULT 0")
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES('schema_version', ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (str(SCHEMA_VERSION),))
        self.conn.commit()

    def _migrate_v1_to_v2(self) -> None:
        """v1 -> v2: chunks.kind column; FTS rebuilt with the porter tokenizer
        (v1 FTS was contentless without porter — it stores no text, so it
        cannot be re-tokenized in place; rebuild from nodes/chunks/files)."""
        cols = [r[1] for r in self.conn.execute("PRAGMA table_info(chunks)")]
        if "kind" not in cols:
            self.conn.execute(
                "ALTER TABLE chunks ADD COLUMN kind TEXT NOT NULL DEFAULT 'code'")
        self.conn.execute("DROP TABLE IF EXISTS node_fts")
        self.conn.execute("DROP TABLE IF EXISTS chunk_fts")
        # recreate (executescript(_SCHEMA) runs after _migrate, but the
        # repopulation below needs them now)
        for stmt in _SCHEMA.split(";"):
            if "VIRTUAL TABLE" in stmt:
                self.conn.execute(stmt)
        for r in self.conn.execute(
                "SELECT n.id, n.name, n.key, n.doc, f.path AS fp FROM nodes n "
                "LEFT JOIN files f ON n.file_id=f.id"):
            self.conn.execute(
                "INSERT INTO node_fts(rowid, name, tokens, doc, path) VALUES(?,?,?,?,?)",
                (r["id"], r["name"], token_blob(r["name"], r["key"], r["fp"] or ""),
                 (r["doc"] or "")[:2000], r["fp"] or ""))
        for r in self.conn.execute("SELECT id, text FROM chunks"):
            self.conn.execute(
                "INSERT INTO chunk_fts(rowid, text, tokens) VALUES(?,?,?)",
                (r["id"], r["text"][:8000], token_blob(r["text"][:4000])))

    # -- meta ---------------------------------------------------------------
    def set_meta(self, key: str, value: str) -> None:
        if self.readonly:
            self._mem_meta[key] = value
            return
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))
        self.conn.commit()

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        if key in self._mem_meta:
            return self._mem_meta[key]
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default

    # -- files / manifest ---------------------------------------------------
    def manifest(self) -> dict[str, str]:
        """path -> sha256 for incremental diffing."""
        return {r["path"]: r["sha256"] for r in self.conn.execute("SELECT path, sha256 FROM files")}

    def upsert_file(self, path: str, lang: str, kind: str, sha256: str,
                    mtime: float, size: int) -> int:
        cur = self.conn.execute(
            "INSERT INTO files(path, lang, kind, sha256, mtime, size) VALUES(?,?,?,?,?,?) "
            "ON CONFLICT(path) DO UPDATE SET lang=excluded.lang, kind=excluded.kind, "
            "sha256=excluded.sha256, mtime=excluded.mtime, size=excluded.size "
            "RETURNING id", (path, lang, kind, sha256, mtime, size))
        return cur.fetchone()["id"]

    def file_id(self, path: str) -> int | None:
        row = self.conn.execute("SELECT id FROM files WHERE path=?", (path,)).fetchone()
        return row["id"] if row else None

    def purge_file(self, path: str) -> None:
        """Remove a file and everything extracted from it (nodes cascade)."""
        fid = self.file_id(path)
        if fid is None:
            return
        node_ids = [r["id"] for r in self.conn.execute(
            "SELECT id FROM nodes WHERE file_id=?", (fid,))]
        chunk_ids = [r["id"] for r in self.conn.execute(
            "SELECT id FROM chunks WHERE file_id=?", (fid,))]
        for nid in node_ids:
            self.conn.execute("DELETE FROM node_fts WHERE rowid=?", (nid,))
        for cid in chunk_ids:
            self.conn.execute("DELETE FROM chunk_fts WHERE rowid=?", (cid,))
        # Edges *evidenced* by this file go too, even between foreign nodes.
        self.conn.execute("DELETE FROM edges WHERE file_id=?", (fid,))
        self.conn.execute("DELETE FROM files WHERE id=?", (fid,))
        self.conn.commit()

    # -- nodes / edges / chunks ----------------------------------------------
    def insert_nodes(self, nodes: list[NodeRec]) -> dict[str, int]:
        """Insert or update nodes; returns key -> rowid."""
        out: dict[str, int] = {}
        for n in nodes:
            fid = self.file_id(n.file) if n.file else None
            cur = self.conn.execute(
                "INSERT INTO nodes(key, name, kind, file_id, line_start, line_end, signature, doc, meta) "
                "VALUES(?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(key) DO UPDATE SET name=excluded.name, kind=excluded.kind, "
                "file_id=excluded.file_id, line_start=excluded.line_start, line_end=excluded.line_end, "
                "signature=excluded.signature, doc=excluded.doc, meta=excluded.meta "
                "RETURNING id",
                (n.key, n.name, n.kind, fid, n.line_start, n.line_end,
                 n.signature, n.doc, json.dumps(n.meta) if n.meta else None))
            nid = cur.fetchone()["id"]
            out[n.key] = nid
            self.conn.execute("DELETE FROM node_fts WHERE rowid=?", (nid,))
            self.conn.execute(
                "INSERT INTO node_fts(rowid, name, tokens, doc, path) VALUES(?,?,?,?,?)",
                (nid, n.name, token_blob(n.name, n.key, n.file or ""),
                 (n.doc or "")[:2000], n.file or ""))
        self.conn.commit()
        return out

    def node_id(self, key: str) -> int | None:
        row = self.conn.execute("SELECT id FROM nodes WHERE key=?", (key,)).fetchone()
        return row["id"] if row else None

    def node_ids(self, keys: list[str]) -> dict[str, int]:
        out: dict[str, int] = {}
        for i in range(0, len(keys), 500):
            batch = keys[i:i + 500]
            q = ",".join("?" * len(batch))
            for r in self.conn.execute(f"SELECT id, key FROM nodes WHERE key IN ({q})", batch):
                out[r["key"]] = r["id"]
        return out

    def insert_edges(self, edges: list[EdgeRec]) -> int:
        keys = {e.src for e in edges} | {e.dst for e in edges}
        idmap = self.node_ids(sorted(keys))
        n = 0
        for e in edges:
            s, d = idmap.get(e.src), idmap.get(e.dst)
            if s is None or d is None or s == d:
                continue
            fid = self.file_id(e.file) if e.file else None
            self.conn.execute(
                "INSERT INTO edges(src, dst, relation, confidence, score, weight, file_id, line, guarded) "
                "VALUES(?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(src, dst, relation) DO UPDATE SET confidence=excluded.confidence, "
                "score=excluded.score, weight=excluded.weight, file_id=excluded.file_id, "
                "line=excluded.line, guarded=excluded.guarded",
                (s, d, e.relation, e.confidence, e.score, e.weight, fid, e.line,
                 int(e.guarded)))
            n += 1
        self.conn.commit()
        return n

    def insert_chunks(self, chunks: list[ChunkRec]) -> int:
        n = 0
        for c in chunks:
            fid = self.file_id(c.file)
            if fid is None:
                continue
            nid = self.node_id(c.node_key) if c.node_key else None
            cur = self.conn.execute(
                "INSERT INTO chunks(node_id, file_id, line_start, line_end, text, kind) "
                "VALUES(?,?,?,?,?,?)",
                (nid, fid, c.line_start, c.line_end, c.text, c.kind))
            cid = cur.lastrowid
            self.conn.execute(
                "INSERT INTO chunk_fts(rowid, text, tokens) VALUES(?,?,?)",
                (cid, c.text[:8000], token_blob(c.text[:4000])))
            n += 1
        self.conn.commit()
        return n

    # -- raw refs (unresolved cross-file references) ---------------------------
    def replace_rawrefs(self, path: str, refs: list[tuple[str, dict]]) -> None:
        fid = self.file_id(path)
        if fid is None:
            return
        self.conn.execute("DELETE FROM rawrefs WHERE file_id=?", (fid,))
        self.conn.executemany(
            "INSERT INTO rawrefs(file_id, kind, data) VALUES(?,?,?)",
            [(fid, kind, json.dumps(data)) for kind, data in refs])
        self.conn.commit()

    def all_rawrefs(self) -> list[tuple[str, dict]]:
        return [(r["kind"], json.loads(r["data"])) for r in self.conn.execute(
            "SELECT kind, data FROM rawrefs")]

    def delete_chunks_by_kind(self, kind: str) -> None:
        ids = [r["id"] for r in self.conn.execute(
            "SELECT id FROM chunks WHERE kind=?", (kind,))]
        for cid in ids:
            self.conn.execute("DELETE FROM chunk_fts WHERE rowid=?", (cid,))
        self.conn.execute("DELETE FROM chunks WHERE kind=?", (kind,))
        self.conn.commit()

    def delete_nodes_by_kind(self, kind: str) -> None:
        ids = [r["id"] for r in self.conn.execute(
            "SELECT id FROM nodes WHERE kind=?", (kind,))]
        for i in range(0, len(ids), 500):
            batch = ids[i:i + 500]
            qm = ",".join("?" * len(batch))
            self.conn.execute(f"DELETE FROM node_fts WHERE rowid IN ({qm})", batch)
            self.conn.execute(f"DELETE FROM edges WHERE src IN ({qm}) OR dst IN ({qm})",
                              batch + batch)
            self.conn.execute(f"DELETE FROM nodes WHERE id IN ({qm})", batch)
        self.conn.commit()

    def delete_edges_by_relation(self, relations: list[str]) -> None:
        q = ",".join("?" * len(relations))
        self.conn.execute(f"DELETE FROM edges WHERE relation IN ({q})", relations)
        self.conn.commit()

    # -- FTS search -----------------------------------------------------------
    @staticmethod
    def _fts_query(terms: list[str]) -> str:
        safe = [t.replace('"', "") for t in terms if t]
        return " OR ".join(f'"{t}"' for t in safe) if safe else '""'

    def search_nodes(self, terms: list[str], limit: int = 40) -> list[tuple[int, float]]:
        """Returns (node_id, bm25_score) — higher is better."""
        q = self._fts_query(terms)
        try:
            rows = self.conn.execute(
                "SELECT rowid, bm25(node_fts, 8.0, 4.0, 2.0, 3.0) AS r FROM node_fts "
                "WHERE node_fts MATCH ? ORDER BY r LIMIT ?", (q, limit)).fetchall()
        except sqlite3.OperationalError:
            return []
        return [(r["rowid"], -r["r"]) for r in rows]

    def search_chunks(self, terms: list[str], limit: int = 60) -> list[tuple[int, float]]:
        q = self._fts_query(terms)
        try:
            rows = self.conn.execute(
                "SELECT rowid, bm25(chunk_fts, 3.0, 2.0) AS r FROM chunk_fts "
                "WHERE chunk_fts MATCH ? ORDER BY r LIMIT ?", (q, limit)).fetchall()
        except sqlite3.OperationalError:
            return []
        return [(r["rowid"], -r["r"]) for r in rows]

    # -- graph access ----------------------------------------------------------
    def all_edges(self) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT src, dst, relation, confidence, score, weight FROM edges").fetchall()

    def graph_cache_payload(self, key: str, stamp: str) -> bytes | None:
        row = self.conn.execute(
            "SELECT payload FROM graph_cache WHERE key=? AND stamp=?",
            (key, stamp)).fetchone()
        return bytes(row["payload"]) if row else None

    def set_graph_cache_payload(self, key: str, stamp: str, payload: bytes) -> None:
        if self.readonly:
            return
        self.conn.execute(
            "INSERT INTO graph_cache(key, stamp, payload, created) VALUES(?,?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET stamp=excluded.stamp, "
            "payload=excluded.payload, created=excluded.created",
            (key, stamp, sqlite3.Binary(payload), time.time()))
        self.conn.commit()

    def restamp_graph_cache(self, old: str, new: str) -> bool:
        """Build with no graph change: keep the cached adjacency valid for the
        new build stamp. False when there is no cache for `old`."""
        if self.readonly:
            return False
        cur = self.conn.execute("UPDATE graph_cache SET stamp=? WHERE stamp=?", (new, old))
        self.conn.commit()
        return cur.rowcount > 0

    def node_count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) c FROM nodes").fetchone()["c"]

    def edge_count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) c FROM edges").fetchone()["c"]

    def get_nodes(self, ids: list[int]) -> dict[int, sqlite3.Row]:
        out: dict[int, sqlite3.Row] = {}
        for i in range(0, len(ids), 500):
            batch = ids[i:i + 500]
            q = ",".join("?" * len(batch))
            for r in self.conn.execute(
                    f"SELECT n.*, f.path AS file_path FROM nodes n "
                    f"LEFT JOIN files f ON n.file_id = f.id WHERE n.id IN ({q})", batch):
                out[r["id"]] = r
        return out

    def chunks_for_nodes(self, node_ids: list[int]) -> list[sqlite3.Row]:
        out: list[sqlite3.Row] = []
        for i in range(0, len(node_ids), 500):
            batch = node_ids[i:i + 500]
            q = ",".join("?" * len(batch))
            out.extend(self.conn.execute(
                f"SELECT c.*, f.path AS file_path FROM chunks c "
                f"JOIN files f ON c.file_id = f.id WHERE c.node_id IN ({q})", batch))
        return out

    def get_chunks(self, ids: list[int]) -> dict[int, sqlite3.Row]:
        out: dict[int, sqlite3.Row] = {}
        for i in range(0, len(ids), 500):
            batch = ids[i:i + 500]
            q = ",".join("?" * len(batch))
            for r in self.conn.execute(
                    f"SELECT c.*, f.path AS file_path FROM chunks c "
                    f"JOIN files f ON c.file_id = f.id WHERE c.id IN ({q})", batch):
                out[r["id"]] = r
        return out

    def set_communities(self, assignment: dict[int, int],
                        info: list[tuple[int, str, int, float, str]]) -> None:
        self.conn.execute("UPDATE nodes SET community=NULL")
        self.conn.executemany(
            "UPDATE nodes SET community=? WHERE id=?",
            [(cid, nid) for nid, cid in assignment.items()])
        self.conn.execute("DELETE FROM communities")
        self.conn.executemany(
            "INSERT INTO communities(id, label, size, cohesion, summary) VALUES(?,?,?,?,?)", info)
        self.conn.commit()

    def touch_build_stamp(self) -> None:
        self.set_meta("last_build", str(time.time()))

    def close(self) -> None:
        self.conn.close()
