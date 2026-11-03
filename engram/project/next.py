from __future__ import annotations

import sqlite3
from pathlib import Path

from .. import ledger
from ..store import Store
from .coverage import unmodeled
from .orientation import build_orientation

_KIND_WEIGHT = {"assumption": 40, "conflict": 35, "runtime": 30, "ambiguity": 20, "question": 10}


def _empty(freshness: dict) -> dict:
    return {"status": "empty", "freshness": freshness,
            "message": "No open knowledge gaps remain in the recorded model."}


def _bounded_evidence(row) -> dict:
    result = dict(row)
    lines = result.get("content", "").splitlines()
    if len(lines) > 40:
        result["content"] = "\n".join(lines[:40])
        result["content_omitted_lines"] = len(lines) - 40
    return result


def _selection(gap, claims: list[dict], evidence: list[dict]) -> dict:
    score = _KIND_WEIGHT[gap["kind"]]
    reasons = [f"{gap['kind']} +{score}"]
    if any(c["status"] == "stale" for c in claims) or any(e["status"] == "stale" for e in evidence):
        score += 25
        reasons.append("stale support +25")
    if any(c["status"] == "retired" for c in claims):
        score += 20
        reasons.append("retired support +20")
    if any(e["status"] == "missing" for e in evidence):
        score += 20
        reasons.append("missing evidence +20")
    if any(c["status"] == "unsupported" for c in claims):
        score += 15
        reasons.append("unsupported claim +15")
    parts = set(gap["about"].replace("\\", "/").split("/"))
    if not parts & {"bench", "tests", "fixture", "fixtures"}:
        score += 10
        reasons.append("production subject +10")
    return {"score": score, "reasons": reasons}


def _graph_context(store, about: str) -> tuple[list[dict], list[dict], list[str]]:
    nodes = ledger.resolve(store.conn, about)
    if not nodes:
        return [], [], ["subject is not present in the graph"]
    node_ids = [r["id"] for r in nodes]
    placeholders = ",".join("?" * len(node_ids))
    relations = [dict(r) for r in store.conn.execute(
        f"SELECT e.relation, e.confidence, e.line, src.key src_key, dst.key dst_key "
        f"FROM edges e JOIN nodes src ON src.id=e.src JOIN nodes dst ON dst.id=e.dst "
        f"WHERE e.src IN ({placeholders}) OR e.dst IN ({placeholders}) "
        "ORDER BY e.relation, src_key, dst_key LIMIT 20", (*node_ids, *node_ids))]
    subjects = [dict(r) for r in nodes]
    uncertainties = [f"graph relationships carry {confidence} confidence"
                     for confidence in sorted({r["confidence"] for r in relations}
                                              - {"EXTRACTED", "OBSERVED"})]
    return subjects, relations, uncertainties


def _unmodeled_next(store, freshness: dict, items: list[dict]) -> dict:
    item = items[0]
    subjects, relations, uncertainties = _graph_context(store, item["key"])
    return {
        "status": "unmodeled",
        "freshness": freshness,
        "gap": {"id": f"unmodeled-{item['id']}", "kind": "unmodeled",
                "about": item["key"], "status": "open",
                "question": f"What does {item['key']} do, and what invariants or dependencies matter?"},
        "selection": {"score": item["priority"], "reasons": item["reasons"]},
        "claims": [],
        "evidence": [],
        "subjects": subjects,
        "relations": relations,
        "uncertainties": ["no recorded claim or gap covers this subject"] + uncertainties,
        "actions": [
            f"source: inspect {item['path']}:{item['line_start']} and its graph relations",
            f"record: use engram model claim --about {item['key']} with current evidence",
            f"optional: record a specific gap with engram model gap --about {item['key']}",
        ],
    }


def next_gap(map_db: Path) -> dict:
    map_db = Path(map_db)
    store = Store(map_db, readonly=True)
    try:
        orientation = build_orientation(store, map_db.parent / "ledger.db")
        freshness = orientation["freshness"]
        if not freshness["source_current"] or freshness["model_refresh_required"]:
            return {"status": "refresh_required", "freshness": freshness,
                    "instruction": freshness["instruction"]}
        if orientation["model"]["cold"]:
            return (_unmodeled_next(store, freshness, orientation["unmodeled"])
                    if orientation["unmodeled"] else _empty(freshness))
        ledger_db = map_db.parent / "ledger.db"
        con = sqlite3.connect(f"file:{ledger_db}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            gaps = [dict(r) for r in con.execute(
                "SELECT * FROM model_gaps WHERE status='open' ORDER BY created_at, id")]
            if not gaps:
                return (_unmodeled_next(store, freshness, orientation["unmodeled"])
                        if orientation["unmodeled"] else _empty(freshness))
            link_columns = {r[1] for r in con.execute("PRAGMA table_info(model_claim_evidence)")}
            dependency_filter = "dependency='supports' AND " if "dependency" in link_columns else ""
            candidates = []
            for gap in gaps:
                links = con.execute(
                    "SELECT claim_id, evidence_id, dependency FROM model_gap_links "
                    "WHERE gap_id=? AND dependency!='superseded'", (gap["id"],)).fetchall()
                claim_ids = sorted({r["claim_id"] for r in links if r["claim_id"]})
                direct_evidence_ids = sorted({r["evidence_id"] for r in links if r["evidence_id"]})
                claims = []
                if claim_ids:
                    claims = [dict(r) for r in con.execute(
                        f"SELECT * FROM model_claims WHERE id IN ({','.join('?' * len(claim_ids))})",
                        claim_ids)]
                evidence_ids = set(direct_evidence_ids)
                if claim_ids:
                    evidence_ids |= {r["evidence_id"] for r in con.execute(
                        f"SELECT evidence_id FROM model_claim_evidence WHERE {dependency_filter}"
                        f"claim_id IN ({','.join('?' * len(claim_ids))})", claim_ids)}
                evidence = []
                if evidence_ids:
                    ids = sorted(evidence_ids)
                    evidence = [dict(r) for r in con.execute(
                        f"SELECT * FROM model_evidence WHERE id IN ({','.join('?' * len(ids))})", ids)]
                selection = _selection(gap, claims, evidence)
                candidates.append((selection["score"], gap["created_at"], gap["id"],
                                   gap, claims, evidence, selection))
            _score, _created, _id, gap, claims, evidence, selection = max(
                candidates, key=lambda item: (item[0], -item[1], item[2]))
            subjects, relations, graph_uncertainties = _graph_context(store, gap["about"])
            uncertainties = ([f"claim {c['id']} is {c['status']}" for c in claims if c["status"] != "active"]
                             + [f"evidence {e['id']} is {e['status']}" for e in evidence if e["status"] != "current"]
                             + graph_uncertainties)
            return {
                "status": "selected",
                "freshness": freshness,
                "gap": gap,
                "selection": selection,
                "claims": claims,
                "evidence": [_bounded_evidence(e) for e in evidence],
                "subjects": subjects,
                "relations": relations,
                "uncertainties": uncertainties,
                "actions": [
                    f"source: inspect the linked citations and graph relations for {gap['about']}",
                    "record: use engram model claim with current evidence",
                    f"resolve: engram model resolve {gap['id']} --claim CLAIM_ID",
                ],
            }
        finally:
            con.close()
    finally:
        store.close()


def render_next(data: dict) -> str:
    if data["status"] == "empty":
        return "NO OPEN INVESTIGATION GAPS\n" + data["message"]
    if data["status"] == "refresh_required":
        return "MODEL REFRESH REQUIRED\n" + data["instruction"]
    gap = data["gap"]
    out = ["NEXT INVESTIGATION", f"{gap['id']} [{gap['kind']}] {gap['question']}",
           f"priority {data['selection']['score']}: " + ", ".join(data["selection"]["reasons"])]
    for claim in data["claims"]:
        out.append(f"claim {claim['id']} [{claim['status']}]: {claim['text']}")
    for evidence in data["evidence"]:
        out.append(f"evidence {evidence['id']} [{evidence['status']}] "
                   f"{evidence['file_path']}:{evidence['line_start']}-{evidence['line_end']}")
    for uncertainty in data["uncertainties"]:
        out.append("uncertainty: " + uncertainty)
    out.extend(data["actions"])
    return "\n".join(out)
