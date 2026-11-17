from __future__ import annotations

import sqlite3
import time
import uuid
from pathlib import Path

from .model import _evidence_for_claim, _insert_gap, _open

CHAIN_ROLES = ["source", "object", "transition", "primitive", "sink"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS model_chains (
  id TEXT PRIMARY KEY, title TEXT NOT NULL, objective TEXT NOT NULL,
  created_at REAL NOT NULL, updated_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS model_chain_steps (
  id TEXT PRIMARY KEY, chain_id TEXT NOT NULL REFERENCES model_chains(id) ON DELETE CASCADE,
  position INTEGER NOT NULL, role TEXT NOT NULL, subject TEXT NOT NULL,
  gap_id TEXT NOT NULL REFERENCES model_gaps(id) ON DELETE CASCADE,
  created_at REAL NOT NULL, updated_at REAL NOT NULL,
  UNIQUE(chain_id, role), UNIQUE(chain_id, position), UNIQUE(gap_id));
"""


def _require_text(values: list[str]) -> None:
    if any(not value or not value.strip() for value in values):
        raise ValueError("chain title, objective, and every step subject must be non-empty")


def create_chain(map_db: Path, title: str, objective: str, source: str, object: str,
                 transition: str, primitive: str, sink: str) -> dict:
    subjects = [source, object, transition, primitive, sink]
    _require_text([title, objective, *subjects])
    map_db = Path(map_db)
    now = time.time()
    chain_id = "chain-" + uuid.uuid4().hex
    con = _open(map_db)
    try:
        con.execute("BEGIN IMMEDIATE")
        con.executescript(_SCHEMA)
        con.execute(
            "INSERT INTO model_chains(id, title, objective, created_at, updated_at) "
            "VALUES(?,?,?,?,?)", (chain_id, title.strip(), objective.strip(), now, now))
        for position, (role, subject) in enumerate(zip(CHAIN_ROLES, subjects), 1):
            question = f"Prove {role} for chain {title.strip()}: {subject.strip()}"
            gap_id = _insert_gap(con, "question", subject.strip(), question, now)
            con.execute(
                "INSERT INTO model_chain_steps(id, chain_id, position, role, subject, gap_id, "
                "created_at, updated_at) VALUES(?,?,?,?,?,?,?,?)",
                ("step-" + uuid.uuid4().hex, chain_id, position, role,
                 subject.strip(), gap_id, now, now))
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()
    return show_chain(map_db, chain_id)


def _step_status(con, gap, claim_id: str | None) -> tuple[str, dict | None, list[dict]]:
    if gap["status"] == "open":
        return "missing", None, []
    if not claim_id:
        return "stale", None, []
    row = con.execute("SELECT * FROM model_claims WHERE id=?", (claim_id,)).fetchone()
    if row is None:
        return "stale", None, []
    claim = dict(row)
    evidence = _evidence_for_claim(con, claim_id)
    current = any(item["dependency"] == "supports" and item["status"] == "current"
                  for item in evidence)
    return ("proven" if claim["status"] == "active" and current else "stale"), claim, evidence


def show_chain(map_db: Path, chain_id: str) -> dict:
    con = _open(Path(map_db), readonly=True)
    try:
        try:
            row = con.execute("SELECT * FROM model_chains WHERE id=?", (chain_id,)).fetchone()
            if row is None:
                raise ValueError(f"unknown investigation chain {chain_id}")
            steps = con.execute(
                "SELECT s.*, g.status status, g.resolving_claim_id "
                "FROM model_chain_steps s JOIN model_gaps g ON g.id=s.gap_id "
                "WHERE s.chain_id=? ORDER BY s.position", (chain_id,)).fetchall()
        except sqlite3.OperationalError as error:
            raise ValueError(f"unknown investigation chain {chain_id}") from error
        chain = dict(row)
        chain["steps"] = []
        for step in steps:
            status, claim, evidence = _step_status(con, step, step["resolving_claim_id"])
            item = {key: step[key] for key in
                    ("id", "position", "role", "subject", "gap_id", "resolving_claim_id")}
            item["status"] = status
            item["claim"] = claim
            item["evidence"] = evidence
            chain["steps"].append(item)
        counts = {status: sum(step["status"] == status for step in chain["steps"])
                  for status in ("proven", "stale", "missing")}
        chain["counts"] = counts
        chain["status"] = ("incomplete" if counts["missing"] else
                           "stale" if counts["stale"] else "complete")
        return chain
    finally:
        con.close()


def list_chains(map_db: Path) -> list[dict]:
    con = _open(Path(map_db), readonly=True)
    try:
        try:
            ids = [row["id"] for row in con.execute(
                "SELECT id FROM model_chains ORDER BY created_at, id")]
        except sqlite3.OperationalError:
            return []
    finally:
        con.close()
    return [show_chain(map_db, chain_id) for chain_id in ids]


def gap_chain(con, gap_id: str) -> dict | None:
    tables = {row[0] for row in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name IN "
        "('model_chains','model_chain_steps')")}
    if len(tables) != 2:
        return None
    row = con.execute(
        "SELECT c.id, c.title, c.objective, s.id step_id, s.role, s.position, s.subject "
        "FROM model_chain_steps s JOIN model_chains c ON c.id=s.chain_id WHERE s.gap_id=?",
        (gap_id,)).fetchone()
    return dict(row) if row is not None else None
