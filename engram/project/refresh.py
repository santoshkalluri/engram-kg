from __future__ import annotations

import hashlib
import time
from pathlib import Path

from .. import ledger
from ..scan import scan, sha256_file
from .model import _event, _open


def _ensure_fresh(mcon, map_db: Path) -> str:
    root = ledger._root(mcon, map_db)
    stored = {r["path"]: r["sha256"] for r in mcon.execute("SELECT path, sha256 FROM files")}
    current = {f.rel: sha256_file(f.path) for f in scan(Path(root)).files}
    if stored != current:
        raise ValueError("graph is stale; run engram build before model refresh")
    return root


def _passage_starts(lines: list[str], content: str) -> list[int]:
    wanted = content.splitlines()
    if not wanted:
        return []
    return [i for i in range(len(lines) - len(wanted) + 1)
            if lines[i:i + len(wanted)] == wanted]


def _resolve_evidence(mcon, root: str, row) -> dict:
    path = Path(root) / row["file_path"]
    lines = ledger._lines(str(path))
    if lines is None:
        return {"status": "missing", "line_start": row["line_start"], "line_end": row["line_end"]}
    if row["node_key"]:
        node = mcon.execute(
            "SELECT n.line_start, n.line_end, f.path FROM nodes n JOIN files f ON f.id=n.file_id "
            "WHERE n.key=?", (row["node_key"],)).fetchone()
        if node is None or node["path"] != row["file_path"]:
            return {"status": "missing", "line_start": row["line_start"], "line_end": row["line_end"]}
        starts = _passage_starts(lines[node["line_start"] - 1:node["line_end"]], row["content"])
        if len(starts) != 1:
            return {"status": "stale", "line_start": node["line_start"], "line_end": node["line_end"]}
        start = node["line_start"] + starts[0]
        return {"status": "current", "line_start": start,
                "line_end": start + len(row["content"].splitlines()) - 1}
    starts = _passage_starts(lines, row["content"])
    if len(starts) != 1:
        return {"status": "missing" if not starts else "stale",
                "line_start": row["line_start"], "line_end": row["line_end"]}
    start = starts[0] + 1
    return {"status": "current", "line_start": start,
            "line_end": start + len(row["content"].splitlines()) - 1}


def refresh_model(map_db: Path) -> dict:
    map_db = Path(map_db)
    mcon = ledger.open_map(map_db)
    try:
        root = _ensure_fresh(mcon, map_db)
        now = time.time()
        con = _open(map_db)
        try:
            con.execute("BEGIN IMMEDIATE")
            stats = {"current_evidence": 0, "moved_evidence": 0, "stale_evidence": 0,
                     "missing_evidence": 0, "stale_claims": 0, "reopened_gaps": 0}
            evidence_rows = con.execute("SELECT * FROM model_evidence ORDER BY id").fetchall()
            changed_evidence: set[str] = set()
            for row in evidence_rows:
                resolved = _resolve_evidence(mcon, root, row)
                status = resolved["status"]
                moved = (status == "current" and
                         (row["line_start"], row["line_end"]) !=
                         (resolved["line_start"], resolved["line_end"]))
                if status == "current":
                    stats["moved_evidence" if moved else "current_evidence"] += 1
                else:
                    stats[f"{status}_evidence"] += 1
                    changed_evidence.add(row["id"])
                if status != row["status"] or moved:
                    current_hash = None
                    if status == "current":
                        lines = ledger._lines(str(Path(root) / row["file_path"]))
                        text = "\n".join(lines[resolved["line_start"] - 1:resolved["line_end"]])
                        current_hash = hashlib.sha256(text.encode()).hexdigest()
                    _event(con, row["id"], "evidence_refreshed",
                           {"previous_status": row["status"], "status": status,
                            "previous_range": [row["line_start"], row["line_end"]],
                            "current_range": [resolved["line_start"], resolved["line_end"]],
                            "previous_hash": row["content_hash"], "current_hash": current_hash}, now)
                    con.execute("UPDATE model_evidence SET status=?, line_start=?, line_end=?, updated_at=? WHERE id=?",
                                (status, resolved["line_start"], resolved["line_end"], now, row["id"]))

            changed_claims: set[str] = set()
            claims = con.execute(
                "SELECT c.*, e.id evidence_id, e.status evidence_status FROM model_claims c "
                "LEFT JOIN model_claim_evidence ce ON ce.claim_id=c.id AND ce.dependency='supports' "
                "LEFT JOIN model_evidence e ON e.id=ce.evidence_id ORDER BY c.id").fetchall()
            from .checks import checked_claims, sync as sync_checks
            derived = checked_claims(con)        # status comes from their checks
            for row in claims:
                if row["evidence_status"] == "current" or row["status"] not in ("active", "unsupported"):
                    continue
                if row["id"] in derived:
                    continue
                changed_claims.add(row["id"])
                stats["stale_claims"] += 1
                con.execute("UPDATE model_claims SET status='stale', updated_at=? WHERE id=?",
                            (now, row["id"]))
                _event(con, row["id"], "claim_staled",
                       {"previous_status": row["status"], "evidence_id": row["evidence_id"]}, now)

            gaps = con.execute(
                "SELECT DISTINCT g.* FROM model_gaps g JOIN model_gap_links gl ON gl.gap_id=g.id "
                "LEFT JOIN model_claims c ON c.id=gl.claim_id "
                "LEFT JOIN model_evidence e ON e.id=gl.evidence_id "
                "WHERE g.status='resolved' AND gl.dependency IN ('depends_on','supports','contradicts') "
                "AND (c.status IN ('stale','retired') OR e.status IN ('stale','missing'))").fetchall()
            for row in gaps:
                stats["reopened_gaps"] += 1
                con.execute("UPDATE model_gaps SET status='open', resolved_at=NULL, updated_at=? WHERE id=?",
                            (now, row["id"]))
                _event(con, row["id"], "gap_reopened",
                       {"previous_status": "resolved", "resolution_text": row["resolution_text"],
                        "resolving_claim_id": row["resolving_claim_id"]}, now)
            stamp_row = mcon.execute("SELECT value FROM meta WHERE key='last_build'").fetchone()
            if stamp_row is None or not stamp_row["value"]:
                raise ValueError("graph build metadata is missing; run engram build")
            con.execute("INSERT INTO model_state(key, value) VALUES('last_graph_build', ?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (stamp_row["value"],))
            _event(con, "model", "model_refreshed",
                   {"graph_build": stamp_row["value"], **stats}, now)
            if derived:
                check_stats = sync_checks(map_db, con)
                stats["new_checks"] = check_stats["added"]
                stats["reopened_checks"] = check_stats["reopened"]
                stats["gone_checks"] = check_stats["gone"]
            con.commit()
            return stats
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()
    finally:
        mcon.close()
