from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections import deque
from pathlib import Path

from ..freshness import describe
from ..scan import scan, sha256_file
from .coverage import REACH_MAX_ENTRIES, entry_reach, order_unmodeled, path_category
from .model import show_item


def _read_model(ledger_db: Path, limit: int) -> tuple[dict, list[dict], list[dict]]:
    empty = {"cold": True, "recorded_claims": 0, "open_gaps": 0,
             "stale_claims": 0, "unsupported_assumptions": 0,
             "last_graph_build": None}, [], []
    if not Path(ledger_db).exists():
        return empty
    con = sqlite3.connect(f"file:{Path(ledger_db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        exists = con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='model_claims'").fetchone()
        if not exists:
            return empty
        counts = con.execute(
            "SELECT COUNT(*) total, "
            "SUM(CASE WHEN status='stale' THEN 1 ELSE 0 END) stale, "
            "SUM(CASE WHEN status='unsupported' THEN 1 ELSE 0 END) unsupported FROM model_claims"
        ).fetchone()
        open_gaps = con.execute("SELECT COUNT(*) c FROM model_gaps WHERE status='open'").fetchone()["c"]
        gap_total = con.execute("SELECT COUNT(*) c FROM model_gaps").fetchone()["c"]
        claims = [dict(r) for r in con.execute(
            "SELECT id, kind, about, text, status, created_at, updated_at FROM model_claims "
            "ORDER BY CASE status WHEN 'active' THEN 0 WHEN 'unsupported' THEN 1 ELSE 2 END, "
            "updated_at DESC, id LIMIT ?", (limit,))]
        gaps = [dict(r) for r in con.execute(
            "SELECT id, kind, about, question, status, resolution_text, resolving_claim_id "
            "FROM model_gaps WHERE status='open' ORDER BY updated_at DESC, id LIMIT ?", (limit,))]
        has_state = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='model_state'").fetchone()
        state = (con.execute("SELECT value FROM model_state WHERE key='last_graph_build'").fetchone()
                 if has_state else None)
        model = {"cold": counts["total"] == 0 and gap_total == 0,
                 "recorded_claims": counts["total"], "open_gaps": open_gaps,
                 "stale_claims": counts["stale"] or 0,
                 "unsupported_assumptions": counts["unsupported"] or 0,
                 "last_graph_build": state["value"] if state else None}
        return model, claims, gaps
    finally:
        con.close()


def _purpose_claim(store, ledger_db: Path) -> dict | None:
    if not Path(ledger_db).exists():
        return None
    root = Path(store.get_meta("root") or ".")
    project_names = {"project", "repository", ".", "/", root.name.casefold(), str(root).casefold()}
    con = sqlite3.connect(f"file:{Path(ledger_db)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        exists = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='model_claims'").fetchone()
        if not exists:
            return None
        rows = con.execute(
            "SELECT id, about, text, status FROM model_claims "
            "WHERE kind='purpose' AND status='active' "
            "ORDER BY updated_at DESC, id DESC").fetchall()
        for row in rows:
            about = row["about"].strip().rstrip("/").casefold()
            if about not in project_names:
                continue
            return {"id": row["id"], "origin": "agent_claim", "about": row["about"],
                    "text": row["text"], "status": row["status"]}
        return None
    finally:
        con.close()


_BADGE_LINE_RE = re.compile(
    r"^\s*(?:(?:\[!\[[^\]]*\]\([^)]*\)\]\([^)]*\)|!\[[^\]]*\]\([^)]*\))\s*)+$")


def _strip_badges(text: str) -> str:
    """Drop lines that are only badges/images: they say nothing about purpose."""
    kept: list[str] = []
    for line in text.splitlines(keepends=True):
        if _BADGE_LINE_RE.match(line):
            continue
        if not line.strip() and kept and not kept[-1].strip():
            continue                          # collapse the blank run left behind
        kept.append(line)
    return "".join(kept)


def _markdown_excerpt(text: str, limit: int = 800) -> tuple[str, int]:
    if len(text) <= limit:
        return text, 0
    lines = text.splitlines(keepends=True)
    selected: list[str] = []
    size = 0
    index = 0
    while index < len(lines) and size + len(lines[index]) <= limit:
        selected.append(lines[index])
        size += len(lines[index])
        index += 1
    if not any(line.strip() and not line.lstrip().startswith(("#", "```")) for line in selected):
        if index < len(lines):
            selected.append(lines[index])
            index += 1

    def incomplete(value: str) -> bool:
        return (value.count("[") != value.count("]") or
                value.count("**") % 2 or value.count("```") % 2)

    while index < len(lines) and incomplete("".join(selected)):
        selected.append(lines[index])
        index += 1
    return "".join(selected), len(lines) - index


def _purpose(store) -> dict | None:
    row = store.conn.execute(
        "SELECT n.id, n.key, n.name, n.line_start, n.line_end, f.path "
        "FROM nodes n JOIN files f ON f.id=n.file_id "
        "WHERE f.path IN ('README.md','README.rst','README') AND n.kind='section' "
        "ORDER BY n.line_start, n.key LIMIT 1").fetchone()
    if row is None:
        return None
    chunk = store.conn.execute(
        "SELECT text FROM chunks WHERE node_id=? ORDER BY line_start LIMIT 1",
        (row["id"],)).fetchone()
    text, omitted_lines = _markdown_excerpt(_strip_badges(chunk["text"] if chunk else row["name"]))
    return {"id": row["key"], "origin": "documentation", "title": row["name"],
            "text": text, "omitted_lines": omitted_lines, "file_path": row["path"],
            "line_start": row["line_start"], "line_end": row["line_end"]}


def _commands(store, limit: int) -> list[dict]:
    rows = store.conn.execute(
        "SELECT c.node_id, c.line_start, c.line_end, c.text, f.path FROM chunks c "
        "JOIN files f ON f.id=c.file_id WHERE f.kind='doc' "
        "AND f.path IN ('README.md','README.rst','README') ORDER BY c.line_start").fetchall()
    out = []
    for row in rows:
        for offset, line in enumerate(row["text"].splitlines()):
            stripped = line.strip().strip("`")
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.startswith(("engram ", "python -m pytest", "python3 -m pytest",
                                    "pip install", "pytest ", "npm ", "cargo ", "go test")):
                out.append({"id": f"command-{row['node_id']}-{row['line_start'] + offset}",
                            "origin": "documentation", "text": stripped,
                            "file_path": row["path"], "line_start": row["line_start"] + offset})
    return out[:limit]


def _workflows(store, limit: int | None) -> list[dict]:
    entries = store.conn.execute(
        "SELECT n.id, n.key, n.meta, f.path FROM nodes n LEFT JOIN files f ON f.id=n.file_id "
        "WHERE n.meta LIKE '%\"entrypoint\"%' ORDER BY n.key").fetchall()
    workflows = []
    walk_entries = len(entries) <= REACH_MAX_ENTRIES
    for entry in entries:
        queue = deque([(entry["id"], 0)])
        visited = {entry["id"]}
        connections = []
        while queue and len(connections) < 24:
            src, depth = queue.popleft()
            if depth >= 3:
                continue
            rows = store.conn.execute(
                "SELECT e.src, e.dst, e.relation, e.confidence, e.file_id, e.line, n.key dst_key "
                "FROM edges e JOIN nodes n ON n.id=e.dst WHERE e.src=? "
                "AND e.relation IN ('calls','calls_slot','may_call','decl_of') "
                "ORDER BY n.key, e.confidence", (src,)).fetchall()
            for row in rows:
                connections.append({"src": src, "dst": row["dst"], "dst_key": row["dst_key"],
                                    "relation": row["relation"], "confidence": row["confidence"],
                                    "file_id": row["file_id"], "line": row["line"]})
                if row["dst"] not in visited:
                    visited.add(row["dst"])
                    # a call through a table goes caller -> slot -> prototype
                    # -> handler; slot and prototype are bookkeeping, not steps
                    step = 0 if row["relation"] in ("calls_slot", "decl_of") else 1
                    queue.append((row["dst"], depth + step))
                if len(connections) >= 24:
                    break
        category = path_category(entry["path"])
        try:
            entry_kind = str(json.loads(entry["meta"] or "{}").get("entrypoint", "")).lower()
        except (json.JSONDecodeError, TypeError):
            entry_kind = ""
        application = any(word in entry_kind for word in ("main", "cli", "route", "http"))
        workflows.append({
            "id": "workflow-" + hashlib.sha256(entry["key"].encode()).hexdigest()[:16],
            "entrypoint": entry["key"], "connections": connections,
            "category": category,
            "_application": application,
            "_reach": entry_reach(store, entry["id"]) if walk_entries else 0,
            "uncertain": any(c["confidence"] in ("INFERRED", "AMBIGUOUS") for c in connections),
        })
    order = {"production": 0, "vendored": 1, "development": 2}
    workflows.sort(key=lambda w: (order[w["category"]], not w["_application"],
                                  -w["_reach"], -len(w["connections"]), w["entrypoint"]))
    for workflow in workflows:
        del workflow["_application"]
        del workflow["_reach"]
    return workflows if limit is None else workflows[:limit]


def _source_fresh(store) -> bool:
    try:
        root = store.get_meta("root")
        if not root:
            return False
        stored = {r["path"]: r["sha256"] for r in store.conn.execute("SELECT path, sha256 FROM files")}
        current = {f.rel: sha256_file(f.path) for f in scan(Path(root)).files}
        return stored == current
    except (OSError, ValueError):
        return False


def build_orientation(store, ledger_db: Path, limit: int = 8,
                      workflow_offset: int = 0, workflow_limit: int | None = None) -> dict:
    limit = max(1, min(int(limit), 100))
    workflow_offset = max(0, int(workflow_offset))
    page_size = limit if workflow_limit is None else max(1, min(int(workflow_limit), 100))
    model, claims, gaps = _read_model(Path(ledger_db), limit)
    community_total = store.conn.execute("SELECT COUNT(*) c FROM communities").fetchone()["c"]
    components = [dict(r) for r in store.conn.execute(
        "SELECT id, label, size, cohesion, summary FROM communities "
        "ORDER BY size DESC, id LIMIT ?", (limit,))]
    for component in components:
        component["id"] = f"community-{component['id']}"
    all_workflows = _workflows(store, None)
    workflow_total = len(all_workflows)
    workflows = all_workflows[workflow_offset:workflow_offset + page_size]
    next_workflow_offset = (workflow_offset + len(workflows)
                            if workflow_offset + len(workflows) < workflow_total else None)
    boundaries = [dict(r) for r in store.conn.execute(
        "SELECT key, name, kind FROM nodes WHERE kind IN ('external','envvar') "
        "ORDER BY kind, key LIMIT ?", (limit,))]
    boundary_total = store.conn.execute(
        "SELECT COUNT(*) c FROM nodes WHERE kind IN ('external','envvar')").fetchone()["c"]
    commands = _commands(store, limit)
    source_fresh = _source_fresh(store)
    model_refresh_required = (not model["cold"] and
                              (not source_fresh or model["last_graph_build"] != store.get_meta("last_build")))
    for claim in claims:
        claim["refresh_required"] = model_refresh_required
    instruction = ("run engram build, then engram model refresh" if not source_fresh else
                   "run engram model refresh to revalidate recorded understanding"
                   if model_refresh_required else None)
    ordered, next_step_total = order_unmodeled(store, Path(ledger_db))
    unmodeled_items, unmodeled_total = ordered[:limit], len(ordered)
    model["unmodeled_callables"] = unmodeled_total
    model["next_steps"] = next_step_total
    return {
        "freshness": {"map": describe(store), "source_current": source_fresh,
                      "model_refresh_required": model_refresh_required,
                      "model_last_graph_build": model["last_graph_build"],
                      "instruction": instruction},
        "purpose": _purpose_claim(store, Path(ledger_db)) or _purpose(store),
        "components": components,
        "workflows": workflows,
        "workflow_page": {"offset": workflow_offset, "limit": page_size,
                          "total": workflow_total, "next_offset": next_workflow_offset},
        "boundaries": boundaries,
        "commands": commands,
        "model": model,
        "claims": claims,
        "gaps": gaps,
        "unmodeled": unmodeled_items,
        "omitted": {
            "components": max(0, community_total - len(components)),
            "unmodeled": max(0, unmodeled_total - len(unmodeled_items)),
            "workflows": max(0, workflow_total - workflow_offset - len(workflows)),
            "boundaries": max(0, boundary_total - len(boundaries)),
            "claims": max(0, model["recorded_claims"] - len(claims)),
            "open_gaps": max(0, model["open_gaps"] - len(gaps)),
        },
    }


def _bound_model_detail(result: dict) -> dict:
    for evidence in result.get("evidence", []):
        lines = evidence.get("content", "").splitlines()
        if len(lines) > 80:
            evidence["content"] = "\n".join(lines[:80])
            evidence["content_omitted_lines"] = len(lines) - 80
    return result


def orientation_item(store, ledger_db: Path, item_id: str) -> dict:
    if item_id.startswith(("claim-", "gap-", "ev-")):
        return _bound_model_detail(show_item(store.db_path, item_id))
    if item_id.startswith("workflow-"):
        for workflow in _workflows(store, None):
            if workflow["id"] == item_id:
                return workflow
        raise ValueError(f"unknown orientation item {item_id}")
    if item_id.startswith("community-"):
        raw_id = int(item_id.removeprefix("community-"))
        row = store.conn.execute("SELECT * FROM communities WHERE id=?", (raw_id,)).fetchone()
        if row is None:
            raise ValueError(f"unknown orientation item {item_id}")
        result = dict(row)
        result["id"] = item_id
        result["members"] = [dict(r) for r in store.conn.execute(
            "SELECT key, name, kind FROM nodes WHERE community=? ORDER BY key LIMIT 50", (raw_id,))]
        total = store.conn.execute("SELECT COUNT(*) c FROM nodes WHERE community=?", (raw_id,)).fetchone()["c"]
        result["omitted"] = {"members": max(0, total - len(result["members"]))}
        return result
    row = store.conn.execute(
        "SELECT n.*, f.path file_path FROM nodes n LEFT JOIN files f ON f.id=n.file_id WHERE n.key=?",
        (item_id,)).fetchone()
    if row is None:
        raise ValueError(f"unknown orientation item {item_id}")
    result = dict(row)
    result["evidence"] = [dict(r) for r in store.conn.execute(
        "SELECT e.relation, e.confidence, e.score, e.line, src.key src_key, dst.key dst_key "
        "FROM edges e JOIN nodes src ON src.id=e.src JOIN nodes dst ON dst.id=e.dst "
        "WHERE e.src=? OR e.dst=? ORDER BY e.relation, src_key, dst_key LIMIT 50",
        (row["id"], row["id"]))]
    total = store.conn.execute(
        "SELECT COUNT(*) c FROM edges WHERE src=? OR dst=?", (row["id"], row["id"])).fetchone()["c"]
    result["omitted"] = {"relations": max(0, total - len(result["evidence"]))}
    return result
