from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path

from .. import ledger
from .evidence import capture_evidence

CLAIM_KINDS = {"purpose", "responsibility", "workflow", "state_ownership", "invariant", "assumption"}
GAP_KINDS = {"question", "ambiguity", "conflict", "runtime", "assumption"}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS model_claims (
  id TEXT PRIMARY KEY, kind TEXT NOT NULL, about TEXT NOT NULL, text TEXT NOT NULL,
  status TEXT NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS model_evidence (
  id TEXT PRIMARY KEY, origin TEXT NOT NULL, confidence TEXT, node_key TEXT,
  file_path TEXT NOT NULL, line_start INTEGER NOT NULL, line_end INTEGER NOT NULL,
  content_hash TEXT NOT NULL, content TEXT NOT NULL, status TEXT NOT NULL,
  created_at REAL NOT NULL, updated_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS model_claim_evidence (
  claim_id TEXT NOT NULL REFERENCES model_claims(id) ON DELETE CASCADE,
  evidence_id TEXT NOT NULL REFERENCES model_evidence(id) ON DELETE CASCADE,
  PRIMARY KEY(claim_id, evidence_id));
CREATE TABLE IF NOT EXISTS model_gaps (
  id TEXT PRIMARY KEY, kind TEXT NOT NULL, about TEXT NOT NULL, question TEXT NOT NULL,
  status TEXT NOT NULL, resolution_text TEXT, resolving_claim_id TEXT,
  created_at REAL NOT NULL, updated_at REAL NOT NULL, resolved_at REAL);
CREATE TABLE IF NOT EXISTS model_gap_links (
  gap_id TEXT NOT NULL REFERENCES model_gaps(id) ON DELETE CASCADE,
  claim_id TEXT REFERENCES model_claims(id) ON DELETE CASCADE,
  evidence_id TEXT REFERENCES model_evidence(id) ON DELETE CASCADE,
  dependency TEXT NOT NULL,
  CHECK ((claim_id IS NOT NULL) != (evidence_id IS NOT NULL)));
CREATE TABLE IF NOT EXISTS model_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT, item_id TEXT NOT NULL, event TEXT NOT NULL,
  details TEXT NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS model_state (
  key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def _open(map_db: Path, readonly: bool = False):
    if not readonly:
        con = ledger.open_ledger(Path(map_db))
        con.executescript(_SCHEMA)
        con.execute("PRAGMA foreign_keys=ON")
        return con
    path = ledger.ledger_path(Path(map_db))
    if not path.exists():
        raise ValueError(f"unknown project-model item in {path}")
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def _event(con, item_id: str, event: str, details: dict, now: float) -> None:
    con.execute("INSERT INTO model_events(item_id, event, details, created_at) VALUES(?,?,?,?)",
                (item_id, event, json.dumps(details, sort_keys=True), now))


def _insert_evidence(con, captured: dict, now: float) -> str:
    evidence_id = "ev-" + uuid.uuid4().hex
    con.execute(
        "INSERT INTO model_evidence(id, origin, confidence, node_key, file_path, "
        "line_start, line_end, content_hash, content, status, created_at, updated_at) "
        "VALUES(?,?,?,?,?,?,?,?,?,'current',?,?)",
        (evidence_id, captured["origin"], captured["confidence"], captured["node_key"],
         captured["file_path"], captured["line_start"], captured["line_end"],
         captured["content_hash"], captured["content"], now, now))
    _event(con, evidence_id, "evidence_recorded", captured, now)
    return evidence_id


def _insert_gap(con, kind: str, about: str, question: str, now: float) -> str:
    gap_id = "gap-" + uuid.uuid4().hex
    con.execute(
        "INSERT INTO model_gaps(id, kind, about, question, status, created_at, updated_at) "
        "VALUES(?,?,?,?,'open',?,?)", (gap_id, kind, about, question, now, now))
    _event(con, gap_id, "gap_opened", {"kind": kind, "about": about, "question": question}, now)
    return gap_id


def _claim_row(con, claim_id: str):
    return con.execute("SELECT * FROM model_claims WHERE id=?", (claim_id,)).fetchone()


def add_claim(map_db: Path, kind: str, about: str, text: str,
              evidence: list[str] | tuple[str, ...],
              evidence_ids: list[str] | tuple[str, ...] = ()) -> dict:
    map_db = Path(map_db)
    if kind not in CLAIM_KINDS:
        raise ValueError(f"unknown claim kind {kind!r}")
    if not about.strip() or not text.strip():
        raise ValueError("claim subject and text must be non-empty")
    if kind != "assumption" and not evidence and not evidence_ids:
        raise ValueError("a reasoned claim requires at least one evidence reference")
    mcon = ledger.open_map(map_db)
    try:
        root = ledger._root(mcon, map_db)
        captured = [capture_evidence(mcon, root, ref) for ref in evidence]
    finally:
        mcon.close()
    now = time.time()
    claim_id = "claim-" + uuid.uuid4().hex
    con = _open(map_db)
    try:
        con.execute("BEGIN IMMEDIATE")
        status = ("unsupported" if kind == "assumption" and not captured and not evidence_ids
                  else "active")
        con.execute(
            "INSERT INTO model_claims(id, kind, about, text, status, created_at, updated_at) "
            "VALUES(?,?,?,?,?,?,?)", (claim_id, kind, about, text, status, now, now))
        _event(con, claim_id, "claim_recorded",
               {"kind": kind, "about": about, "text": text, "status": status}, now)
        for item in captured:
            evidence_id = _insert_evidence(con, item, now)
            con.execute("INSERT INTO model_claim_evidence(claim_id, evidence_id) VALUES(?,?)",
                        (claim_id, evidence_id))
        for evidence_id in evidence_ids:
            row = con.execute("SELECT status FROM model_evidence WHERE id=?", (evidence_id,)).fetchone()
            if row is None:
                raise ValueError(f"unknown evidence {evidence_id}")
            if row["status"] != "current":
                raise ValueError(f"evidence {evidence_id} is {row['status']}; expected current")
            con.execute("INSERT INTO model_claim_evidence(claim_id, evidence_id) VALUES(?,?)",
                        (claim_id, evidence_id))
        if status == "unsupported":
            gap_id = _insert_gap(con, "assumption", about,
                                 f"Validate assumption: {text}", now)
            con.execute("INSERT INTO model_gap_links(gap_id, claim_id, dependency) VALUES(?,?,'depends_on')",
                        (gap_id, claim_id))
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()
    return show_item(map_db, claim_id)


def add_gap(map_db: Path, kind: str, about: str, question: str,
            claim_ids: list[str] | tuple[str, ...] = (),
            evidence_ids: list[str] | tuple[str, ...] = ()) -> dict:
    map_db = Path(map_db)
    if kind not in GAP_KINDS:
        raise ValueError(f"unknown gap kind {kind!r}")
    if not about.strip() or not question.strip():
        raise ValueError("gap subject and question must be non-empty")
    now = time.time()
    con = _open(map_db)
    try:
        con.execute("BEGIN IMMEDIATE")
        for claim_id in claim_ids:
            if _claim_row(con, claim_id) is None:
                raise ValueError(f"unknown claim {claim_id}")
        for evidence_id in evidence_ids:
            if con.execute("SELECT 1 FROM model_evidence WHERE id=?", (evidence_id,)).fetchone() is None:
                raise ValueError(f"unknown evidence {evidence_id}")
        gap_id = _insert_gap(con, kind, about, question, now)
        for claim_id in claim_ids:
            con.execute("INSERT INTO model_gap_links(gap_id, claim_id, dependency) VALUES(?,?,'depends_on')",
                        (gap_id, claim_id))
        for evidence_id in evidence_ids:
            con.execute("INSERT INTO model_gap_links(gap_id, evidence_id, dependency) VALUES(?,?,'depends_on')",
                        (gap_id, evidence_id))
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()
    return show_item(map_db, gap_id)


def resolve_gap(map_db: Path, gap_id: str, claim_id: str | None = None,
                text: str | None = None,
                evidence: list[str] | tuple[str, ...] = ()) -> dict:
    map_db = Path(map_db)
    mcon = ledger.open_map(map_db)
    try:
        root = ledger._root(mcon, map_db)
        captured = [capture_evidence(mcon, root, ref) for ref in evidence]
    finally:
        mcon.close()
    now = time.time()
    con = _open(map_db)
    try:
        con.execute("BEGIN IMMEDIATE")
        gap = con.execute("SELECT * FROM model_gaps WHERE id=?", (gap_id,)).fetchone()
        if gap is None:
            raise ValueError(f"unknown gap {gap_id}")
        claim = _claim_row(con, claim_id) if claim_id else None
        if claim_id and claim is None:
            raise ValueError(f"unknown claim {claim_id}")
        if claim is not None and claim["status"] != "active":
            raise ValueError(f"supporting claim is {claim['status']}; expected active")
        if claim is None and (not text or not text.strip()):
            raise ValueError("resolution text is required without a supporting claim")
        if claim is None and not captured:
            raise ValueError("resolution text requires new evidence")
        resolution = text.strip() if text and text.strip() else claim["text"]
        con.execute("UPDATE model_gap_links SET dependency='superseded' "
                    "WHERE gap_id=? AND dependency!='superseded'", (gap_id,))
        if claim_id is not None:
            con.execute("INSERT INTO model_gap_links(gap_id, claim_id, dependency) VALUES(?,?,'supports')",
                        (gap_id, claim_id))
        for item in captured:
            evidence_id = _insert_evidence(con, item, now)
            con.execute("INSERT INTO model_gap_links(gap_id, evidence_id, dependency) VALUES(?,?,'supports')",
                        (gap_id, evidence_id))
        con.execute(
            "UPDATE model_gaps SET status='resolved', resolution_text=?, resolving_claim_id=?, "
            "updated_at=?, resolved_at=? WHERE id=?",
            (resolution, claim_id, now, now, gap_id))
        _event(con, gap_id, "gap_resolved",
               {"resolution_text": resolution, "resolving_claim_id": claim_id}, now)
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()
    return show_item(map_db, gap_id)


def _evidence_for_claim(con, claim_id: str) -> list[dict]:
    return [dict(r) for r in con.execute(
        "SELECT e.* FROM model_evidence e JOIN model_claim_evidence ce ON ce.evidence_id=e.id "
        "WHERE ce.claim_id=? ORDER BY e.id", (claim_id,))]


def _links_for_gap(con, gap_id: str) -> list[dict]:
    return [dict(r) for r in con.execute(
        "SELECT gap_id, claim_id, evidence_id, dependency FROM model_gap_links "
        "WHERE gap_id=? ORDER BY rowid", (gap_id,))]


def show_item(map_db: Path, item_id: str) -> dict:
    con = _open(Path(map_db), readonly=True)
    try:
        claim = _claim_row(con, item_id)
        if claim is not None:
            result = dict(claim)
            result["type"] = "claim"
            result["evidence"] = _evidence_for_claim(con, item_id)
            gap = con.execute("SELECT gap_id FROM model_gap_links WHERE claim_id=? ORDER BY gap_id LIMIT 1",
                              (item_id,)).fetchone()
            if gap is not None:
                result["gap_id"] = gap["gap_id"]
            return result
        gap = con.execute("SELECT * FROM model_gaps WHERE id=?", (item_id,)).fetchone()
        if gap is not None:
            result = dict(gap)
            result["type"] = "gap"
            result["links"] = _links_for_gap(con, item_id)
            return result
        evidence = con.execute("SELECT * FROM model_evidence WHERE id=?", (item_id,)).fetchone()
        if evidence is not None:
            result = dict(evidence)
            result["type"] = "evidence"
            return result
    finally:
        con.close()
    raise ValueError(f"unknown project-model item {item_id}")
