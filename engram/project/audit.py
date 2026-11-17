"""Audit: the tool hands out the work and writes the report.

An agent in a hurry reads the familiar places and says "everything is fine".
Here it never gets to say that. The tool walks every function in a scope and
hands the code out as small tasks with the source on screen:

  section a stretch of one file: a few functions as they stand, with what is
          above them. The agent says what each function RELIES ON that the
          code does not itself ensure, what it could NOT tell, and what is
          WRONG. (One tiny function alone makes a reader invent things to
          say; a stretch of the file gives the context to say what matters.)
  check   one place that must keep a rule somebody stated (see checks.py).

Each "relies on" becomes a rule with one check per caller; each state rule one
check per writer. A violated check or a reported defect opens a hypothesis.
The report is written here, from those records: what was examined, what was
raised, what holds, what is broken, and what nobody looked at. It has no place
for a verdict on the whole.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from pathlib import Path

from .. import ledger
from . import checks
from .checks import _copen, _meta, _node, _node_span, _Source
from .coverage import path_category
from .evidence import capture_evidence
from .model import _event, _insert_evidence, _insert_gap

BURST = 6            # checks handed out between two sections
SECTION_LINES = 350  # functions of one file are handed out together up to this many lines
PREAMBLE = 60        # lines of the file shown above a section (includes, types, globals)
MAX_LINES = 4000     # a function longer than this cannot be put on a card: it is reported
                     # as not read, never counted
TAIL = 200           # lines after the last function of a file shown with its last section
RULES_PER_FUNCTION = 3
CHAIN_DEPTH = 2      # how far "it depends on the caller" is followed up the call chain
_LIST_CAP = 40
_CALLER_CAP = 6

_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_runs (
  id TEXT PRIMARY KEY, scope TEXT NOT NULL, include_dev INTEGER NOT NULL DEFAULT 0,
  created_at REAL NOT NULL, state TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS audit_places (
  run_id TEXT NOT NULL REFERENCES audit_runs(id) ON DELETE CASCADE,
  id TEXT NOT NULL, key TEXT NOT NULL, section TEXT NOT NULL DEFAULT '',
  file TEXT, line_start INTEGER, line_end INTEGER,
  priority REAL NOT NULL, reasons TEXT NOT NULL, status TEXT NOT NULL,
  body_hash TEXT, served_hash TEXT, served_at REAL, shown_start INTEGER, shown_end INTEGER,
  answered_at REAL, answer TEXT, note TEXT, attention TEXT,
  PRIMARY KEY(run_id, key));
CREATE TABLE IF NOT EXISTS audit_chain (
  run_id TEXT NOT NULL, claim_id TEXT NOT NULL, about TEXT NOT NULL, parent TEXT,
  depth INTEGER NOT NULL, PRIMARY KEY(run_id, claim_id));
CREATE TABLE IF NOT EXISTS audit_raised (
  run_id TEXT NOT NULL, place_key TEXT NOT NULL, kind TEXT NOT NULL, item_id TEXT NOT NULL,
  PRIMARY KEY(run_id, place_key, kind, item_id));
CREATE TABLE IF NOT EXISTS audit_canaries (
  id TEXT PRIMARY KEY, run_id TEXT NOT NULL, place_key TEXT NOT NULL, removed TEXT NOT NULL,
  line INTEGER NOT NULL, status TEXT NOT NULL, answer TEXT, created_at REAL NOT NULL,
  kind TEXT NOT NULL DEFAULT 'section');
"""

_WORDS_RE = re.compile(r"[^\W\d_]{2,}")
_LINE_TEXT_RE = re.compile(r"^\s*(\d+)\s*[:\-]\s*(.+)$", re.S)
_NAME_TEXT_RE = re.compile(r"^\s*([A-Za-z_$][\w$.:/@-]*)\s*:\s+(.+)$", re.S)
_BRANCH_RE = re.compile(r"\b(?:if|for|while|case|catch|except|elif|goto|switch|require|assert|"
                        r"revert)\b|&&|\|\||\?")
_PTR_CALL_RE = re.compile(r"\(\s*\*\s*[\w.>\-\[\]]+\s*\)\s*\(|->\s*\w+\s*\(")


def _aopen(map_db: Path):
    con = _copen(Path(map_db))
    con.executescript(_SCHEMA)
    return con


def _words(text: str | None) -> int:
    return len(_WORDS_RE.findall(text or ""))


def _place_id(key: str) -> str:
    return "place-" + hashlib.sha256(key.encode("utf-8", "replace")).hexdigest()[:10]


def _norm_scope(scope: str | None) -> str:
    scope = (scope or "").strip().replace("\\", "/")
    while scope.startswith("./"):
        scope = scope[2:]
    return "" if scope in (".", "/") else scope.rstrip("/")


def _stale_error(src: _Source) -> None:
    changed = sorted(src.changed())
    if changed:
        raise ValueError(
            f"{len(changed)} file(s) changed since the map was built ({', '.join(changed[:4])}"
            + (", ..." if len(changed) > 4 else "") + "): a function, a caller or a writer "
            "may be missing from the list. Run `engram build` first")


# -- the places of a scope -----------------------------------------------------------

def _tangle(mcon, src: _Source, row, lo: int, hi: int) -> tuple[int, str]:
    """How tangled a function is, from its shape alone: branches, nesting,
    calls, calls through pointers, state it writes. Tangled code is where a
    reader loses the thread, so it is handed out early."""
    code = src.code_lines(row["path"]) or []
    body = code[lo - 1:hi]
    text = "\n".join(body)
    branches = len(_BRANCH_RE.findall(text))
    depth = cur = 0
    if (row["path"] or "").endswith((".py", ".pyi", ".vy")):
        indents = [len(t) - len(t.lstrip()) for t in body if t.strip()]
        depth = (max(indents) - min(indents)) // 4 if indents else 0
    else:
        for ch in text:
            if ch == "{":
                cur += 1
                depth = max(depth, cur)
            elif ch == "}":
                cur -= 1
    counts = {r["relation"]: r["c"] for r in mcon.execute(
        "SELECT relation, COUNT(DISTINCT dst) c FROM edges WHERE src=? GROUP BY relation",
        (row["id"],))}
    calls = counts.get("calls", 0) + counts.get("calls_slot", 0)
    indirect = counts.get("calls_slot", 0) + len(_PTR_CALL_RE.findall(text))
    writes = counts.get("writes", 0)
    size = sum(1 for t in body if t.strip())
    score = branches + 2 * max(0, depth - 1) + calls / 2 + 3 * indirect + 2 * writes + size / 20
    # no cap: a 400-branch parser must not tie with a 40-branch helper
    points = int(4 * score ** 0.5)
    said = [f"{branches} branches", f"depth {depth}", f"{calls} calls"]
    if indirect:
        said.append(f"{indirect} through pointers")
    if writes:
        said.append(f"writes {writes} state variable(s)")
    return points, ", ".join(said)


def _current_places(mcon, src: _Source, scope: str, include_dev: bool,
                    budget: int = SECTION_LINES) -> dict[str, dict]:
    marks = ",".join("?" * len(ledger.CALLABLE_KINDS))
    where, args = "", []
    if scope:
        where, args = (" AND (f.path=? OR substr(f.path, 1, ?)=?)",
                       [scope, len(scope) + 1, scope + "/"])
    rows = mcon.execute(
        f"SELECT n.id, n.key, n.name, n.kind, n.line_start, n.line_end, n.meta, f.path "
        f"FROM nodes n JOIN files f ON f.id=n.file_id WHERE n.kind IN ({marks}) "
        "AND (n.meta IS NULL OR n.meta NOT LIKE '%\"declaration\": true%')" + where,
        (*ledger.CALLABLE_KINDS, *args)).fetchall()
    registered = {r["dst"] for r in mcon.execute(
        "SELECT DISTINCT dst FROM edges WHERE relation='registers'")}
    registered |= {r["dst"] for r in mcon.execute(
        "SELECT DISTINCT d.dst FROM edges d JOIN edges r ON r.dst=d.src "
        "WHERE d.relation='decl_of' AND r.relation='registers'")}
    out: dict[str, dict] = {}
    left = {"tests_examples_vendored": 0, "declarations": 0}
    foundry = any(os.path.exists(os.path.join(src.root, f))
                  for f in ("foundry.toml", "remappings.txt"))
    for row in rows:
        if not row["line_start"]:
            continue
        category = path_category(row["path"])
        if foundry and row["path"].startswith("lib/") and category == "production":
            category = "vendored"                   # a Foundry project keeps its dependencies there
        if not include_dev and category != "production":
            left["tests_examples_vendored"] += 1
            continue
        lo, hi = _node_span(src, row)
        if src.lines(row["path"]) is None:
            continue
        if row["path"].endswith(".sol") and "{" not in (src.essence(row["path"], lo, hi) or ""):
            left["declarations"] += 1               # an interface entry: no body to read
            continue
        targets = checks._targets(mcon, row["id"])
        marks_t = ",".join("?" * len(targets))
        callers = mcon.execute(
            f"SELECT COUNT(*) FROM edges WHERE relation='calls' AND dst IN ({marks_t})",
            targets).fetchone()[0]
        entry = bool(row["meta"] and '"entrypoint"' in row["meta"])
        indirect = any(t in registered for t in targets)
        points, shape = _tangle(mcon, src, row, lo, hi)
        reasons = []
        if entry:
            reasons.append("entry point")
        if indirect:
            reasons.append("reached through a table or callback")
        elif callers:
            reasons.append(f"{callers} direct caller(s)")
        reasons.append(f"shape: {shape}")
        # shape counts for more than popularity: a one-line wrapper with fifty
        # callers teaches less than the tangled function nobody wants to read
        priority = 15 * entry + (12 if indirect else min(8, callers)) + points
        out[row["key"]] = {
            "key": row["key"], "file": row["path"], "line_start": lo, "line_end": hi,
            "priority": float(priority), "reasons": reasons, "tangle": points,
            "body_hash": checks._sha(src.essence(row["path"], lo, hi) or "")}
    _assign_sections(out, budget)
    src.__dict__["_left_out"] = left
    return out


def _assign_sections(places: dict[str, dict], budget: int) -> None:
    """Functions of one file, in file order, packed into stretches of at most
    `budget` lines. A function longer than that is a section of its own."""
    by_file: dict[str, list[dict]] = {}
    for p in places.values():
        by_file.setdefault(p["file"], []).append(p)
    for file, items in by_file.items():
        items.sort(key=lambda p: (p["line_start"], p["line_end"], p["key"]))
        start = first = None
        for p in items:
            if start is None or p["line_end"] - start + 1 > budget:
                start, first = p["line_start"], p["key"]
            p["section"] = "sec-" + hashlib.sha256(
                f"{file}|{first}".encode("utf-8", "replace")).hexdigest()[:10]


def _sync_places(con, mcon, src: _Source, run) -> dict:
    """Bring the list of places in line with the map: new functions are added,
    removed ones marked gone, changed ones go back to waiting."""
    stats = {"new": 0, "gone": 0, "reopened": 0}
    # the list can only change when the map was rebuilt (callers make sure no
    # file changed since the build), so one pass per build is enough
    build = mcon.execute("SELECT value FROM meta WHERE key='last_build'").fetchone()
    build = build[0] if build else None
    state = json.loads(run["state"] or "{}")
    if state.get("synced_build") == build and build is not None:
        return stats
    current = _current_places(mcon, src, run["scope"], bool(run["include_dev"]),
                              int(state.get("section_lines") or SECTION_LINES))
    state["synced_build"] = build
    state["left_out"] = src.__dict__.get("_left_out", {})
    con.execute("UPDATE audit_runs SET state=? WHERE id=?", (json.dumps(state), run["id"]))
    known = {r["key"]: r for r in con.execute(
        "SELECT * FROM audit_places WHERE run_id=?", (run["id"],))}
    for key, p in current.items():
        old = known.get(key)
        too_long = p["line_end"] - p["line_start"] + 1 > MAX_LINES
        long_note = (f"{p['line_end'] - p['line_start'] + 1} lines: too long to put on a card "
                     f"(limit {MAX_LINES}); read it by hand")
        if old is None:
            con.execute(
                "INSERT INTO audit_places(run_id, id, key, section, file, line_start, line_end, "
                "priority, reasons, status, body_hash, note) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (run["id"], _place_id(key), key, p["section"], p["file"], p["line_start"],
                 p["line_end"], p["priority"], json.dumps(p["reasons"]),
                 "toolong" if too_long else "pending", p["body_hash"],
                 long_note if too_long else None))
            stats["new"] += 1
            continue
        status, note = old["status"], old["note"]
        if too_long:
            status, note = "toolong", long_note
        elif status == "toolong":
            status, note = "pending", None
        elif status == "gone":
            status, note = "pending", "it is back in the code"
        elif status in ("answered", "failed") and old["body_hash"] != p["body_hash"]:
            status, note = "pending", "its code changed since it was answered"
            stats["reopened"] += 1
        con.execute(
            "UPDATE audit_places SET section=?, file=?, line_start=?, line_end=?, priority=?, "
            "reasons=?, body_hash=?, status=?, note=? WHERE run_id=? AND key=?",
            (p["section"], p["file"], p["line_start"], p["line_end"], p["priority"],
             json.dumps(p["reasons"]), p["body_hash"], status, note, run["id"], key))
    for key, old in known.items():
        if key not in current and old["status"] != "gone":
            con.execute("UPDATE audit_places SET status='gone', note=? WHERE run_id=? AND key=?",
                        ("it is no longer in the map", run["id"], key))
            stats["gone"] += 1
    return stats


def _run_row(con, run_id: str | None):
    if run_id:
        row = con.execute("SELECT * FROM audit_runs WHERE id=?", (run_id,)).fetchone()
        if row is None:
            rows = con.execute("SELECT * FROM audit_runs WHERE id LIKE ? ESCAPE '\\'",
                               (run_id.replace("\\", "\\\\").replace("%", "\\%")
                                .replace("_", "\\_") + "%",)).fetchall()
            row = rows[0] if len(rows) == 1 else None
        if row is None:
            raise ValueError(f"no audit run {run_id}")
        return row
    row = con.execute("SELECT * FROM audit_runs ORDER BY created_at DESC, id LIMIT 1").fetchone()
    if row is None:
        raise ValueError("no audit has been started here: `engram audit start PATH`")
    return row


def start(map_db: Path, scope: str = "", include_dev: bool = False,
          section_lines: int | None = None) -> dict:
    """Begin (or pick up) the audit of everything under `scope`."""
    map_db = Path(map_db)
    scope = _norm_scope(scope)
    if section_lines is not None and not 20 <= section_lines <= MAX_LINES:
        raise ValueError(f"a section is at least 20 and at most {MAX_LINES} lines")
    mcon = ledger.open_map(map_db)
    try:
        src = _Source(mcon, ledger._root(mcon, map_db))
        _stale_error(src)
        con = _aopen(map_db)
        try:
            con.execute("BEGIN IMMEDIATE")
            run = con.execute("SELECT * FROM audit_runs WHERE scope=? AND include_dev=?",
                              (scope, int(include_dev))).fetchone()
            resumed = run is not None
            if run is None:
                run_id = "audit-" + uuid.uuid4().hex[:12]
                con.execute(
                    "INSERT INTO audit_runs(id, scope, include_dev, created_at, state) "
                    "VALUES(?,?,?,?,?)",
                    (run_id, scope, int(include_dev), time.time(),
                     json.dumps({"section_lines": section_lines or SECTION_LINES})))
            else:
                # the run picked up is the current one again
                state = json.loads(run["state"] or "{}")
                if section_lines and section_lines != state.get("section_lines"):
                    state["section_lines"] = section_lines
                    state.pop("synced_build", None)
                con.execute("UPDATE audit_runs SET created_at=?, state=? WHERE id=?",
                            (time.time(), json.dumps(state), run["id"]))
                run_id = run["id"]
            run = con.execute("SELECT * FROM audit_runs WHERE id=?", (run_id,)).fetchone()
            stats = _sync_places(con, mcon, src, run)
            total = con.execute("SELECT COUNT(*) FROM audit_places WHERE run_id=? AND "
                                "status!='gone'", (run["id"],)).fetchone()[0]
            if not total:
                raise ValueError(
                    f"no function of the map lies under {scope or 'this folder'!r}"
                    + ("" if include_dev else " (tests, examples and vendored code are left "
                       "out unless you pass --all)"))
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()
    finally:
        mcon.close()
    out = report(map_db, run["id"])
    out["resumed"] = resumed
    out["sync"] = stats
    return out


# -- handing out the next task -------------------------------------------------------

def _run_rules(con, run_id: str) -> list[str]:
    return [r["item_id"] for r in con.execute(
        "SELECT r.item_id FROM audit_raised r JOIN model_claims c ON c.id=r.item_id "
        "JOIN model_check_sets s ON s.claim_id=c.id "
        "WHERE r.run_id=? AND r.kind='rule' AND c.status!='retired' "
        "ORDER BY s.created_at, c.id", (run_id,))]


def _waiting(con, run_id: str) -> dict:
    places = con.execute("SELECT COUNT(*) FROM audit_places WHERE run_id=? AND status='pending'",
                         (run_id,)).fetchone()[0]
    sections = con.execute("SELECT COUNT(DISTINCT section) FROM audit_places WHERE run_id=? "
                           "AND status='pending'", (run_id,)).fetchone()[0]
    rules = _run_rules(con, run_id)
    open_checks = 0
    if rules:
        marks = ",".join("?" * len(rules))
        open_checks = con.execute(
            f"SELECT COUNT(*) FROM model_checks WHERE status='open' AND claim_id IN ({marks})",
            rules).fetchone()[0]
    asks = con.execute(
        "SELECT COUNT(*) FROM audit_raised a JOIN model_gaps g ON g.id=a.item_id "
        "WHERE a.run_id=? AND a.kind='ask' AND g.status='open' AND g.id NOT IN "
        "(SELECT item_id FROM audit_raised WHERE run_id=? AND kind='asked')",
        (run_id, run_id)).fetchone()[0]
    return {"places": places, "sections": sections, "checks": open_checks, "questions": asks}


def _line_text(src: _Source, rel: str | None, line: int | None) -> str:
    lines = src.lines(rel) if rel else None
    if not lines or not line or line > len(lines):
        return ""
    return lines[line - 1].strip()[:140]


def _family(mcon, node_id: int) -> list[int]:
    """A function together with its prototypes / definitions."""
    ids = {node_id}
    for r in mcon.execute("SELECT src, dst FROM edges WHERE relation='decl_of' AND "
                          "(src=? OR dst=?)", (node_id, node_id)):
        ids.update((r["src"], r["dst"]))
    return sorted(ids)


def _keys(mcon, ids: list[int]) -> list[str]:
    if not ids:
        return []
    return [r["key"] for r in mcon.execute(
        f"SELECT key FROM nodes WHERE id IN ({','.join('?' * len(ids))})", ids)]


def _rules_about(con, keys: list[str]) -> list[dict]:
    out = []
    if not keys or not checks.has_checks(con):
        return out
    wanted = set(keys)
    for cset in con.execute("SELECT * FROM model_check_sets ORDER BY created_at, claim_id"):
        if not wanted & set(json.loads(cset["subjects"])):
            continue
        rule_ = checks._rule(con, cset)
        if rule_["state"] == "retired":
            continue
        out.append({"claim_id": rule_["claim_id"], "text": rule_["text"],
                    "state": rule_["state"], "counts": rule_["counts"],
                    "about": rule_["about"]})
    return out


def _function_card(con, mcon, src: _Source, prow) -> dict:
    """What the map knows about one function of a section."""
    node = _node(mcon, prow["key"])
    targets = checks._targets(mcon, node["id"])
    marks = ",".join("?" * len(targets))

    def sites(relation: str, every_line: bool = False) -> list[dict]:
        out, seen = [], set()
        for r in mcon.execute(
                f"SELECT e.line, n.key, n.name, n.kind, n.line_start, n.line_end, f.path, "
                f"COALESCE(ef.path, f.path) at_file FROM edges e JOIN nodes n ON n.id=e.src "
                f"LEFT JOIN files f ON f.id=n.file_id LEFT JOIN files ef ON ef.id=e.file_id "
                f"WHERE e.relation=? AND e.dst IN ({marks}) ORDER BY at_file, e.line, n.key",
                (relation, *targets)):
            at = [r["line"]]
            if every_line and r["kind"] in checks._CALLABLE and r["path"] == r["at_file"]:
                # the map keeps one link per caller; a caller that calls twice
                # has two lines, and each is a place of its own
                at = checks._use_lines(
                    src, r["path"], r["line_start"], r["line_end"], {node["name"]: True},
                    r["line"], members=not r["path"].endswith(checks._PLAIN_C_EXTS))
            for line in at:
                tag = (r["key"], r["at_file"], line)
                if tag in seen:
                    continue
                seen.add(tag)
                out.append({"in": r["key"], "file": r["at_file"], "line": line,
                            "dev": path_category(r["at_file"]) != "production",
                            "text": _line_text(src, r["at_file"], line)})
        out.sort(key=lambda s: (s["dev"], s["file"] or "", s["line"] or 0))
        return out

    through = []
    for slot in mcon.execute(
            f"SELECT DISTINCT n.id, n.key FROM edges e JOIN nodes n ON n.id=e.src "
            f"WHERE e.relation='may_call' AND e.dst IN ({marks})", targets):
        for r in mcon.execute(
                "SELECT e.line, n.key, COALESCE(ef.path, f.path) at_file FROM edges e "
                "JOIN nodes n ON n.id=e.src LEFT JOIN files f ON f.id=n.file_id "
                "LEFT JOIN files ef ON ef.id=e.file_id WHERE e.relation='calls_slot' "
                "AND e.dst=? ORDER BY at_file, e.line", (slot["id"],)):
            through.append({"slot": slot["key"].split("::")[-1], "in": r["key"],
                            "file": r["at_file"], "line": r["line"],
                            "dev": path_category(r["at_file"]) != "production",
                            "text": _line_text(src, r["at_file"], r["line"])})
    through.sort(key=lambda s: (s["dev"], s["file"] or "", s["line"] or 0))
    callees, callee_keys = [], []
    for r in mcon.execute(
            "SELECT DISTINCT n.id, n.key, n.name, n.signature, n.line_start, f.path "
            "FROM edges e JOIN nodes n ON n.id=e.dst LEFT JOIN files f ON f.id=n.file_id "
            "WHERE e.src=? AND e.relation IN ('calls','calls_slot','expands') "
            "ORDER BY n.name, n.key", (node["id"],)):
        callee_keys += _keys(mcon, _family(mcon, r["id"]))
        callees.append({"name": r["name"], "key": r["key"],
                        "signature": " ".join((r["signature"] or "").split())[:160],
                        "where": f"{r['path']}:{r['line_start']}" if r["path"] else "outside"})
    guards = []
    for r in mcon.execute(
            "SELECT n.key, n.name, n.kind, n.line_start, n.line_end, f.path FROM edges e "
            "JOIN nodes n ON n.id=e.dst LEFT JOIN files f ON f.id=n.file_id "
            "WHERE e.src=? AND e.relation='guarded_by' ORDER BY n.name", (node["id"],)):
        glo, ghi = _node_span(src, r)
        glines = (src.lines(r["path"]) or []) if r["path"] else []
        text = ""
        if glines and glo and ghi - glo < 25:
            text = "\n".join(f"{i:6d}  {glines[i - 1]}"
                             for i in range(glo, min(ghi, len(glines)) + 1))
        guards.append({"name": r["name"], "where": f"{r['path']}:{glo}" if r["path"] else "",
                       "file": r["path"], "start": glo, "end": ghi, "text": text})
    state = {rel: [r["name"] for r in mcon.execute(
        "SELECT DISTINCT n.name FROM edges e JOIN nodes n ON n.id=e.dst "
        "WHERE e.src=? AND e.relation=? ORDER BY n.name", (node["id"], rel))]
        for rel in ("writes", "reads")}
    own_keys = _keys(mcon, targets)
    return {"id": prow["id"], "key": prow["key"], "name": node["name"],
            "line_start": prow["line_start"], "line_end": prow["line_end"],
            "status": prow["status"], "note": prow["note"],
            "reasons": json.loads(prow["reasons"]),
            "callers": sites("calls", every_line=True), "stored": sites("registers"),
            "through": through, "callees": callees, "callee_keys": callee_keys,
            "guards": guards, "state": state, "rules": _rules_about(con, own_keys),
            "asked": [dict(r) for r in con.execute(
                "SELECT id, question FROM model_gaps WHERE status='open' AND kind='question' "
                "AND about=? ORDER BY created_at, rowid", (prow["key"],))]}


def _section_card(con, mcon, src: _Source, run, section: str, session: str) -> dict:
    rows = con.execute(
        "SELECT * FROM audit_places WHERE run_id=? AND section=? AND status NOT IN "
        "('gone','toolong') ORDER BY line_start, line_end, key", (run["id"], section)).fetchall()
    if not rows:
        raise ValueError(f"no section {section} in this audit (a function too long for a "
                         "card has none)")
    file = rows[0]["file"]
    lines = src.lines(file) or []
    lo, hi = min(r["line_start"] for r in rows), max(r["line_end"] for r in rows)
    before = con.execute(
        "SELECT MAX(line_end) FROM audit_places WHERE run_id=? AND file=? AND status!='gone' "
        "AND line_end<?", (run["id"], file, lo)).fetchone()[0] or 0
    shown_lo = max(before + 1, lo - PREAMBLE, 1)
    shown_hi = min(hi, len(lines))
    after = con.execute(
        "SELECT 1 FROM audit_places WHERE run_id=? AND file=? AND status!='gone' "
        "AND line_start>? LIMIT 1", (run["id"], file, hi)).fetchone()
    if after is None and len(lines) - hi <= TAIL:
        shown_hi = len(lines)          # what follows the last function is code too
    source = "\n".join(f"{i:6d}  {lines[i - 1]}" for i in range(shown_lo, shown_hi + 1))
    functions = [_function_card(con, mcon, src, r) for r in rows]
    inside = {f["key"] for f in functions}
    callees, callee_keys, seen = [], [], set()
    for f in functions:
        callee_keys += f.pop("callee_keys")
        for c in f.pop("callees"):
            if c["name"] in seen or c["key"] in inside:
                continue
            seen.add(c["name"])
            callees.append(c)
    own_rule_ids = {r["claim_id"] for f in functions for r in f["rules"]}
    callee_rules = [r for r in _rules_about(con, sorted(set(callee_keys)))
                    if r["claim_id"] not in own_rule_ids]
    now = time.time()
    for r in rows:
        con.execute("UPDATE audit_places SET served_at=?, served_hash=?, shown_start=?, "
                    "shown_end=? WHERE run_id=? AND key=?",
                    (now, r["body_hash"], shown_lo, shown_hi, run["id"], r["key"]))
    file_hash = ledger._file_hash(os.path.join(src.root, file))
    con.execute("INSERT INTO seen VALUES (?,?,?,?,?,?,?)",
                (file, shown_lo, shown_hi, file_hash, now, session, "audit"))
    for f in functions:
        for g in f["guards"]:
            if g["text"] and g["file"]:
                con.execute("INSERT INTO seen VALUES (?,?,?,?,?,?,?)",
                            (g["file"], g["start"], g["end"],
                             ledger._file_hash(os.path.join(src.root, g["file"])), now,
                             session, "audit"))
    return {"type": "section", "id": section, "run": run["id"], "file": file,
            "line_start": lo, "line_end": hi, "shown_start": shown_lo, "shown_end": shown_hi,
            "functions": functions, "callees": callees, "callee_rules": callee_rules,
            "source": source, "solidity": (file or "").endswith(".sol"),
            "pending": [f["key"] for f in functions if f["status"] in ("pending", "failed")]}


def next_task(map_db: Path, run_id: str | None = None, session: str = "",
              skip_checks: frozenset | set = frozenset()) -> dict:
    """The next piece of work: a question, a check somebody's rule opened, or a
    section. `skip_checks`: check ids not to hand out again in this run (a
    check that keeps reopening because a file keeps changing under it)."""
    map_db = Path(map_db)
    mcon = ledger.open_map(map_db)
    try:
        src = _Source(mcon, ledger._root(mcon, map_db))
        _stale_error(src)
        con = _aopen(map_db)
        try:
            run = _run_row(con, run_id)
            _sync_places(con, mcon, src, run)
            con.commit()
        finally:
            con.close()
    finally:
        mcon.close()
    checks.sync(map_db)
    con = _aopen(map_db)
    try:
        run = _run_row(con, run["id"])
        state = json.loads(run["state"] or "{}")
        waiting = _waiting(con, run["id"])
        rule_with_open = None
        marks = ",".join("?" * len(skip_checks))
        for claim_id in _run_rules(con, run["id"]):
            if con.execute("SELECT 1 FROM model_checks WHERE claim_id=? AND status='open' "
                           f"AND id NOT IN ({marks})", (claim_id, *skip_checks)).fetchone():
                rule_with_open = claim_id
                break
        in_burst = state.get("burst", 0) < BURST or not waiting["places"]
        take_check = rule_with_open is not None and in_burst
        asked = None
        if in_burst:
            mcon = ledger.open_map(map_db)
            try:
                asked = _next_question(con, mcon, run["id"])
                if asked is not None:
                    src = _Source(mcon, ledger._root(mcon, map_db))
                    con.execute("BEGIN IMMEDIATE")
                    card = _question_card(con, mcon, src, run, asked[0], asked[1], session)
                    state["burst"] = state.get("burst", 0) + 1
                    con.execute("UPDATE audit_runs SET state=? WHERE id=?",
                                (json.dumps(state), run["id"]))
                    con.commit()
                    card["waiting"] = waiting
                    return card
            finally:
                mcon.close()
    finally:
        con.close()
    if take_check:
        # callers in the program before callers in tests and examples: a test
        # that passes a silly value is not where an attacker comes in, and a
        # busy function has hundreds of them
        con = _aopen(map_db)
        try:
            rules = _run_rules(con, run["id"])
            rows = con.execute(
                "SELECT id, claim_id, site_file, site_start FROM model_checks WHERE "
                f"status='open' AND claim_id IN ({','.join('?' * len(rules))}) "
                f"AND id NOT IN ({marks})", (*rules, *skip_checks)).fetchall()
        finally:
            con.close()
        best = min(rows, key=lambda r: (
            bool(r["site_file"]) and path_category(r["site_file"]) != "production",
            rules.index(r["claim_id"]), r["site_file"] or "", r["site_start"] or 0, r["id"]))
        card = checks.show_check(map_db, best["id"], session=session)
        if card["status"] == "open":
            con = _aopen(map_db)
            try:
                state["burst"] = state.get("burst", 0) + 1
                con.execute("UPDATE audit_runs SET state=? WHERE id=?",
                            (json.dumps(state), run["id"]))
                con.commit()
            finally:
                con.close()
            return {"type": "check", "id": card["id"], "run": run["id"], "card": card,
                    "waiting": waiting}
    mcon = ledger.open_map(map_db)
    con = _aopen(map_db)
    try:
        src = _Source(mcon, ledger._root(mcon, map_db))
        prow = con.execute(
            "SELECT * FROM audit_places WHERE run_id=? AND status='pending' "
            "ORDER BY priority DESC, key LIMIT 1", (run["id"],)).fetchone()
        if prow is None:
            return {"type": "done", "run": run["id"], "waiting": waiting,
                    "message": "Nothing is waiting in this audit. The result is in "
                               "`engram audit report`."}
        con.execute("BEGIN IMMEDIATE")
        card = _section_card(con, mcon, src, run, prow["section"], session)
        state["burst"] = 0
        con.execute("UPDATE audit_runs SET state=? WHERE id=?", (json.dumps(state), run["id"]))
        con.commit()
        card["waiting"] = waiting
        return card
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()
        mcon.close()


def _next_question(con, mcon, run_id: str):
    """An open question of this audit about code that can be shown and is not
    waiting to be shown anyway as part of a section."""
    for r in con.execute(
            "SELECT g.id, g.about, g.question FROM audit_raised a JOIN model_gaps g "
            "ON g.id=a.item_id WHERE a.run_id=? AND a.kind='ask' AND g.status='open' "
            "AND g.id NOT IN (SELECT item_id FROM audit_raised WHERE run_id=? AND "
            "kind='asked') ORDER BY g.created_at, g.rowid", (run_id, run_id)):
        if con.execute("SELECT 1 FROM audit_places WHERE run_id=? AND key=? AND status IN "
                       "('pending','failed')", (run_id, r["about"])).fetchone():
            continue
        node = _node(mcon, r["about"])
        if node is None or not node["path"] or not node["line_start"]:
            continue
        return r, node
    return None


def _question_card(con, mcon, src: _Source, run, row, node, session: str) -> dict:
    lo, hi = _node_span(src, node)
    lines = src.lines(node["path"]) or []
    hi = min(hi, lo + 400, len(lines))
    source = "\n".join(f"{i:6d}  {lines[i - 1]}" for i in range(lo, hi + 1))
    asker = con.execute("SELECT place_key FROM audit_raised WHERE run_id=? AND kind='ask' "
                        "AND item_id=?", (run["id"], row["id"])).fetchone()
    now = time.time()
    con.execute("INSERT INTO seen VALUES (?,?,?,?,?,?,?)",
                (node["path"], lo, hi, ledger._file_hash(os.path.join(src.root, node["path"])),
                 now, session, "audit"))
    con.execute("INSERT OR REPLACE INTO model_check_state VALUES(?,?)",
                ("asked:" + row["id"], json.dumps([node["path"], lo, hi])))
    return {"type": "question", "id": row["id"], "run": run["id"], "about": node["key"],
            "kind": node["kind"], "file": node["path"], "line_start": lo, "line_end": hi,
            "question": row["question"], "asked_from": asker["place_key"] if asker else "",
            "source": source}


def answer_question(map_db: Path, gap_id: str, text: str | None, line: int | None = None,
                    defect: str | None = None, run_id: str | None = None) -> dict:
    """Answer a question from the code it is about (cite the line), or say
    that this code does not answer it: then it stays open in the report."""
    map_db = Path(map_db)
    mcon = ledger.open_map(map_db)
    con = _aopen(map_db)
    try:
        src = _Source(mcon, ledger._root(mcon, map_db))
        _stale_error(src)
        run = _run_row(con, run_id)
        gap = con.execute("SELECT * FROM model_gaps WHERE id=?", (gap_id,)).fetchone()
        shown = con.execute("SELECT value FROM model_check_state WHERE key=?",
                            ("asked:" + gap_id,)).fetchone()
        if gap is None or gap["status"] != "open":
            raise ValueError(f"{gap_id} is not an open question")
        if shown is None:
            raise ValueError("look at it first: `engram audit next` shows the code this "
                             "question is about")
        file, lo, hi = json.loads(shown["value"])
        if not text or not str(text).strip():
            con.execute("INSERT OR IGNORE INTO audit_raised VALUES(?,?,?,?)",
                        (run["id"], gap["about"], "asked", gap_id))
            con.commit()
            return {"type": "question_left_open", "id": gap_id}
        text = _clean(text)
        if _words(text) < 3:
            raise ValueError("an answer is a sentence")
        code = src.code_lines(file) or []
        if line is None or not lo <= int(line) <= hi:
            raise ValueError(f"an answer cites a line of the code shown ({file}:{lo}-{hi})")
        if not re.search(r"\w", code[int(line) - 1]):
            raise ValueError(f"line {line} is blank or a comment; point at code")
        if defect and _words(defect) < 3:
            raise ValueError("a defect needs a sentence saying what goes wrong")
        root = src.root
        captured = capture_evidence(mcon, root, f"{file}:{int(line)}") if defect else None
    finally:
        con.close()
        mcon.close()
    from .model import resolve_gap
    resolve_gap(map_db, gap_id, text=str(text).strip(), evidence=[f"{file}:{int(line)}"])
    out = {"type": "question_answered", "id": gap_id, "defect": None}
    if defect:
        now = time.time()
        con = _aopen(map_db)
        try:
            evidence_id = _insert_evidence(con, captured, now)
            new_gap = _insert_gap(
                con, "conflict", gap["about"],
                f"Reported in {gap['about']} ({file}:{int(line)}): {defect.strip()} Can an "
                "attacker reach it? Prove it by running it, or refute it.", now)
            con.execute("INSERT INTO model_gap_links(gap_id, evidence_id, dependency) "
                        "VALUES(?,?,'depends_on')", (new_gap, evidence_id))
            con.execute("INSERT OR IGNORE INTO audit_raised VALUES(?,?,?,?)",
                        (run["id"], gap["about"], "defect", new_gap))
            con.commit()
            out["defect"] = new_gap
        finally:
            con.close()
    return out


def _find_section(con, run_id: str, what: str) -> str:
    """A section by its id, or by the id / key / name of one of its functions."""
    row = con.execute("SELECT section FROM audit_places WHERE run_id=? AND status NOT IN "
                      "('gone','toolong') AND (section=? OR id=? OR key=?) LIMIT 1",
                      (run_id, what, what, what)).fetchone()
    if row is None:
        safe = what.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        rows = con.execute(
            "SELECT DISTINCT section FROM audit_places WHERE run_id=? AND status NOT IN "
            "('gone','toolong') AND "
            "(key LIKE ? ESCAPE '\\' OR key LIKE ? ESCAPE '\\')",
            (run_id, "%::" + safe, "%." + safe)).fetchall()
        row = rows[0] if len(rows) == 1 else None
    if row is None:
        raise ValueError(f"no section or function {what!r} in this audit (use the id printed "
                         "on the card)")
    return row["section"]


def show_place(map_db: Path, what: str, run_id: str | None = None, session: str = "") -> dict:
    """One section again, with its code as it is now (an answered one too)."""
    map_db = Path(map_db)
    mcon = ledger.open_map(map_db)
    con = _aopen(map_db)
    try:
        src = _Source(mcon, ledger._root(mcon, map_db))
        _stale_error(src)
        run = _run_row(con, run_id)
        section = _find_section(con, run["id"], what)
        con.execute("BEGIN IMMEDIATE")
        card = _section_card(con, mcon, src, run, section, session)
        con.commit()
        card["waiting"] = _waiting(con, run["id"])
        card["answers"] = {r["key"]: json.loads(r["answer"]) for r in con.execute(
            "SELECT key, answer FROM audit_places WHERE run_id=? AND section=? AND "
            "answer IS NOT NULL AND status='answered'", (run["id"], section))}
        return card
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()
        mcon.close()


# -- answering a section -------------------------------------------------------------

def _split_line(item, what: str) -> tuple[int, str]:
    if isinstance(item, dict):
        line = item.get("line")
        text = item.get("what") or item.get("why") or item.get("answer") or item.get("text")
        try:
            return int(line), str(text or "").strip()
        except (TypeError, ValueError):
            raise ValueError(f"{what} needs a line number and a sentence") from None
    m = _LINE_TEXT_RE.match(str(item))
    if not m:
        raise ValueError(f"{what} is written as 'LINE: what you see there', got {str(item)[:60]!r}")
    return int(m.group(1)), m.group(2).strip()


def _split_name(item, name_key: str, text_key: str = "rule") -> tuple[str | None, str]:
    if isinstance(item, dict):
        name = item.get(name_key) or item.get("about") or item.get("function") or None
        return (str(name).strip() if name else None), \
            str(item.get(text_key) or item.get("text") or item.get("rule") or "").strip()
    m = _NAME_TEXT_RE.match(str(item))
    if m and " " not in m.group(1):
        return m.group(1), m.group(2).strip()
    return None, str(item).strip()


_ASKABLE = checks._CALLABLE + ("state_var", "constant", "variable")


def _resolve_target(mcon, name: str, run_places: set[str]) -> str | None:
    """The one thing in the map a question names: the function of this audit
    with that name, else the definition (not a prototype), else nothing."""
    found = [r for r in ledger.resolve(mcon, name.split("(")[0].strip())
             if r["kind"] in _ASKABLE and r["path"] and r["line_start"]]
    keys = {r["key"] for r in found}
    inside = keys & run_places
    if len(inside) == 1:
        return inside.pop()
    real = set()
    for key in keys:
        meta = mcon.execute("SELECT meta FROM nodes WHERE key=?", (key,)).fetchone()
        if not _meta(meta["meta"]).get("declaration"):
            real.add(key)
    if len(real) == 1:
        return real.pop()
    return keys.pop() if len(keys) == 1 else None


def _clean(text) -> str:
    """One line, bounded: what an agent writes is shown to later readers, so
    it must not be able to pose as part of a card."""
    return " ".join(str(text or "").split())[:500]


def _match_function(rows, name: str | None) -> list:
    """The function(s) of the section a rule is about. Bodies that share a
    name (#ifdef variants, overloads) are one function to the reader: the rule
    goes to every one of them."""
    if name:
        bare = name.split("(")[0].strip()

        def plain(key: str) -> str:
            return key.split("::")[-1].split("@")[0].split("/")[0]
        hits = [r for r in rows if r["key"] == bare]
        if not hits:
            hits = [r for r in rows if plain(r["key"]) == bare
                    or plain(r["key"]).endswith("." + bare)]
        if hits and len({plain(r["key"]) for r in hits}) == 1:
            return hits
    elif len({r["key"].split("::")[-1].split("@")[0] for r in rows}) == 1:
        return list(rows)
    names = ", ".join(sorted(r["key"].split("::")[-1] for r in rows))
    raise ValueError(
        ("no function " + repr(name) + " in this section" if name else
         "say which function the rule is about ('NAME: rule')") + f"; it holds: {names}")


def answer(map_db: Path, what: str, relies: list | tuple = (), invariants: list | tuple = (),
           questions: list | tuple = (), defects: list | tuple = (), nothing=None,
           answers: list | tuple = (), run_id: str | None = None,
           attention: str = "unmeasured") -> dict:
    """What the agent says about one section. There is no way to say "fine".
    `attention`: proven (a planted fault in this section was located first),
    untestable (nothing in it could be planted) or unmeasured (no probe ran)."""
    if attention not in ("proven", "untestable", "unmeasured"):
        raise ValueError(f"unknown attention {attention!r}")
    map_db = Path(map_db)
    mcon = ledger.open_map(map_db)
    try:
        root = ledger._root(mcon, map_db)
        src = _Source(mcon, root)
        _stale_error(src)
        con = _aopen(map_db)
        try:
            run = _run_row(con, run_id)
            section = _find_section(con, run["id"], what)
            rows = con.execute(
                "SELECT * FROM audit_places WHERE run_id=? AND section=? AND status!='gone' "
                "ORDER BY line_start, line_end, key", (run["id"], section)).fetchall()
            run_places = {r["key"] for r in con.execute(
                "SELECT key FROM audit_places WHERE run_id=? AND status!='gone'", (run["id"],))}
            open_gaps = {r["id"]: r["about"] for r in con.execute(
                "SELECT id, about FROM model_gaps WHERE status='open' AND kind='question'")}
        finally:
            con.close()
        todo = [r for r in rows if r["status"] in ("pending", "failed")]
        if not todo:
            raise ValueError("this section is already answered; it comes back by itself when "
                             "its code changes")
        file = rows[0]["file"]
        for r in todo:
            now_hash = checks._sha(src.essence(file, r["line_start"], r["line_end"]) or "")
            if r["served_at"] is None or r["served_hash"] != now_hash:
                raise ValueError("look at it first: `engram audit next` shows this section "
                                 "(an answer needs the code to have been shown as it is now)")
        shown_lo, shown_hi = todo[0]["shown_start"], todo[0]["shown_end"]
        code = src.code_lines(file) or []

        def code_line(n: int, word: str) -> None:
            if not shown_lo <= n <= shown_hi:
                raise ValueError(f"{word}: line {n} is outside what this card showed "
                                 f"({file}:{shown_lo}-{shown_hi})")
            if n > len(code) or not re.search(r"\w", code[n - 1]):
                raise ValueError(f"{word}: line {n} is blank or a comment; point at code")

        def owner(n: int):
            inside = [r for r in rows if r["line_start"] <= n <= r["line_end"]]
            return max(inside, key=lambda r: r["line_start"]) if inside else rows[0]

        rules = []
        per_function: dict[str, int] = {}
        for item in relies:
            name, text = _split_name(item, "function")
            text = _clean(text)
            if _words(text) < 3:
                raise ValueError("a rule is a sentence: say what every caller must make true")
            for row in _match_function(rows, name):
                per_function[row["key"]] = per_function.get(row["key"], 0) + 1
                if per_function[row["key"]] > RULES_PER_FUNCTION:
                    raise ValueError(
                        f"at most {RULES_PER_FUNCTION} rules per function in one answer: "
                        "keep the ones whose breaking is worst (every rule costs one check "
                        "per caller)")
                rules.append((row["key"], text))
        state_rules = []
        for item in invariants:
            name, text = _split_name(item, "variable")
            text = _clean(text)
            if not name or _words(text) < 3:
                raise ValueError("a state rule is written as 'VARIABLE: sentence that every "
                                 "writer must keep'")
            state_rules.append((checks._subject(mcon, "writers", name)["key"], text))
        asks = []
        for item in questions:
            name, text = _split_name(item, "about", "text")
            text = _clean(text)
            if _words(text) < 3:
                raise ValueError("a question is a sentence")
            about = rows[0]["key"]
            if name:
                target = _resolve_target(mcon, name, run_places)
                if target is not None:
                    about = target
                else:
                    text = f"{name}: {text}"
            asks.append((about, text))
        found_defects = []
        for item in defects:
            line, text = _split_line(item, "a defect")
            text = _clean(text)
            if _words(text) < 3:
                raise ValueError("a defect needs a sentence saying what goes wrong")
            code_line(line, "defect")
            found_defects.append((line, text, owner(line)["key"]))
        replies = []
        section_keys = {r["key"] for r in rows}
        for item in answers:
            if not isinstance(item, dict) or not item.get("id"):
                raise ValueError("an answer to an open question is {id, line, answer}")
            line, text = _split_line(item, "an answer to a question")
            text = _clean(text)
            gap_id = str(item["id"])
            if open_gaps.get(gap_id) not in section_keys:
                raise ValueError(f"{gap_id} is not an open question about this section")
            if _words(text) < 3:
                raise ValueError("an answer to a question is a sentence")
            code_line(line, "answer")
            replies.append((gap_id, line, text))
        quiet = None
        if nothing:
            line, text = _split_line(nothing, "`nothing`")
            text = _clean(text)
            if _words(text) < 5:
                raise ValueError("`nothing` needs the reason in a full sentence: why does this "
                                 "code rely on nothing outside itself?")
            code_line(line, "nothing")
            if not any(r["line_start"] < line <= r["line_end"] for r in rows):
                raise ValueError(f"`nothing` cites a line inside the body of a function of "
                                 f"this section; line {line} is not one")
            quiet = (line, text)
        if not (rules or state_rules or asks or found_defects or quiet):
            raise ValueError(
                "an answer says at least one thing: what a function relies on (--relies "
                "'NAME: rule'), what you could not tell (--question), what goes wrong "
                "(--defect 'LINE: ...'), or --nothing 'LINE: why it relies on nothing outside "
                "itself'")
        if quiet and (rules or state_rules or found_defects):
            raise ValueError("`nothing` cannot be combined with a rule or a defect")
        captured = [capture_evidence(mcon, root, f"{file}:{line}")
                    for line, _text, _key in found_defects]
    finally:
        mcon.close()

    per = {r["key"]: {"relies": [], "invariants": [], "questions": [], "defects": [],
                      "nothing": {"line": quiet[0], "why": quiet[1]} if quiet else None}
           for r in rows}
    total = {"relies": [], "invariants": [], "questions": [], "defects": [], "answers": [],
             "nothing": {"line": quiet[0], "why": quiet[1]} if quiet else None}
    raised: list[tuple[str, str, str]] = []
    chain: list[tuple[str, str]] = []
    for key, text in rules:
        rule_ = checks.declare(map_db, "callers", key, text)
        item = {"function": key, "text": text, "claim_id": rule_["claim_id"],
                "checks": sum(rule_["counts"].values()) - rule_["counts"]["gone"]}
        per[key]["relies"].append(item)
        total["relies"].append(item)
        raised.append((key, "rule", rule_["claim_id"]))
        chain.append((rule_["claim_id"], key))
    for key, text in state_rules:
        rule_ = checks.declare(map_db, "writers", key, text)
        item = {"about": key, "text": text, "claim_id": rule_["claim_id"],
                "checks": sum(rule_["counts"].values()) - rule_["counts"]["gone"]}
        per[rows[0]["key"]]["invariants"].append(item)
        total["invariants"].append(item)
        raised.append((rows[0]["key"], "rule", rule_["claim_id"]))
        chain.append((rule_["claim_id"], key))
    for gap_id, line, text in replies:
        from .model import resolve_gap
        resolve_gap(map_db, gap_id, text=text, evidence=[f"{file}:{line}"])
        total["answers"].append({"gap_id": gap_id, "line": line, "text": text})
    now = time.time()
    con = _aopen(map_db)
    try:
        con.execute("BEGIN IMMEDIATE")
        for about, text in asks:
            gap_id = _insert_gap(con, "question", about, text, now)
            item = {"about": about, "text": text, "gap_id": gap_id}
            per[about if about in per else rows[0]["key"]]["questions"].append(item)
            total["questions"].append(item)
            raised.append((about if about in per else rows[0]["key"], "question", gap_id))
            if about not in per:
                # aimed at code this card did not show: it is handed out as a
                # task of its own with that code on screen
                raised.append((rows[0]["key"], "ask", gap_id))
        for (line, text, key), item in zip(found_defects, captured):
            evidence_id = _insert_evidence(con, item, now)
            gap_id = _insert_gap(
                con, "conflict", key,
                f"Reported in {key} ({file}:{line}): {text} Can an attacker reach it? "
                "Prove it by running it, or refute it.", now)
            con.execute("INSERT INTO model_gap_links(gap_id, evidence_id, dependency) "
                        "VALUES(?,?,'depends_on')", (gap_id, evidence_id))
            entry = {"line": line, "text": text, "gap_id": gap_id}
            per[key]["defects"].append(entry)
            total["defects"].append(entry)
            raised.append((key, "defect", gap_id))
        for key, kind, item_id in raised:
            con.execute("INSERT OR IGNORE INTO audit_raised VALUES(?,?,?,?)",
                        (run["id"], key, kind, item_id))
        for claim_id, about in chain:
            con.execute("INSERT OR IGNORE INTO audit_chain VALUES(?,?,?,NULL,0)",
                        (run["id"], claim_id, about))
        for r in todo:
            done = con.execute(
                "UPDATE audit_places SET status='answered', answered_at=?, answer=?, "
                "note=NULL, attention=? WHERE run_id=? AND key=? AND status IN "
                "('pending','failed')",
                (now, json.dumps(per[r["key"]]), attention, run["id"], r["key"])).rowcount
            if not done:
                raise ValueError("this section was answered by someone else in the meantime")
        _event(con, section, "section_answered",
               {"run": run["id"], "functions": [r["key"] for r in todo], **total}, now)
        waiting = _waiting(con, run["id"])
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()
    return {"type": "answered", "id": section, "run": run["id"],
            "functions": [r["key"] for r in todo], "raised": total, "waiting": waiting}


def fail_place(map_db: Path, what: str, why: str, run_id: str | None = None) -> None:
    """The agent gave no valid answer: the functions count as not examined."""
    con = _aopen(Path(map_db))
    try:
        run = _run_row(con, run_id)
        section = _find_section(con, run["id"], what)
        con.execute("UPDATE audit_places SET status='failed', note=? WHERE run_id=? AND "
                    "section=? AND status='pending'", (why[:400], run["id"], section))
        con.commit()
    finally:
        con.close()


def retry_failed(map_db: Path, run_id: str | None = None) -> int:
    con = _aopen(Path(map_db))
    try:
        run = _run_row(con, run_id)
        n = con.execute("UPDATE audit_places SET status='pending' WHERE run_id=? AND "
                        "status='failed'", (run["id"],)).rowcount
        con.commit()
        return n
    finally:
        con.close()


def has_parameter(map_db: Path, key: str, name: str) -> bool:
    """Is `name` a parameter of the function `key`? (Read off its header: the
    lines from its first line to the opening of its body.)"""
    word = re.match(r"[A-Za-z_$][\w$]*", (name or "").strip().lstrip("*&"))
    if not word:
        return False
    mcon = ledger.open_map(Path(map_db))
    try:
        node = _node(mcon, key)
        if node is None or not node["path"] or not node["line_start"]:
            return False
        lines = ledger._lines(os.path.join(ledger._root(mcon, Path(map_db)), node["path"])) or []
    finally:
        mcon.close()
    header = []
    for text in lines[node["line_start"] - 1:node["line_start"] + 30]:
        cut = re.split(r"[{]|:\s*$", text, 1)[0] if node["path"].endswith((".py", ".pyi")) \
            else text.split("{", 1)[0]
        header.append(cut)
        if cut != text or text.rstrip().endswith(")"):
            break
    return re.search(r"(?<![\w$])" + re.escape(word.group(0)) + r"(?![\w$])",
                     " ".join(header)) is not None


def chain_rule(map_db: Path, run_id: str, about: str, text: str, parent: str,
               max_depth: int = CHAIN_DEPTH) -> dict | None:
    """A verdict said "it depends on the callers of `about`": state the rule
    those callers must keep, one step further up. Returns None, and records
    why, when the same step was already taken or the chain is at its limit."""
    map_db = Path(map_db)
    con = _aopen(map_db)
    try:
        row = con.execute("SELECT depth FROM audit_chain WHERE run_id=? AND claim_id=?",
                          (run_id, parent)).fetchone()
        depth = (row["depth"] if row else 0) + 1
        again = con.execute("SELECT 1 FROM audit_chain WHERE run_id=? AND about=? AND parent=?",
                            (run_id, about, parent)).fetchone()
        if again:
            return None
        if depth > max_depth:
            con.execute("INSERT OR IGNORE INTO audit_raised VALUES(?,?,?,?)",
                        (run_id, about, "cut", parent))
            con.commit()
            return None
    finally:
        con.close()
    rule_ = checks.declare(map_db, "callers", about, text)
    con = _aopen(map_db)
    try:
        con.execute("INSERT OR IGNORE INTO audit_raised VALUES(?,?,?,?)",
                    (run_id, about, "rule", rule_["claim_id"]))
        con.execute("INSERT OR IGNORE INTO audit_chain VALUES(?,?,?,?,?)",
                    (run_id, rule_["claim_id"], about, parent, depth))
        con.commit()
    finally:
        con.close()
    return rule_


def waiting_hint(map_db: Path) -> str | None:
    """One line for a session that starts in a repo with an audit under way.
    Read-only and cheap: no sync, no scan."""
    import sqlite3
    path = ledger.ledger_path(Path(map_db))
    if not path.exists():
        return None
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        if con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND "
                       "name='audit_runs'").fetchone() is None:
            return None
        run = con.execute("SELECT * FROM audit_runs ORDER BY created_at DESC, id "
                          "LIMIT 1").fetchone()
        if run is None:
            return None
        w = _waiting(con, run["id"])
        synced = json.loads(run["state"] or "{}").get("synced_build")
    except sqlite3.Error:
        return None
    finally:
        con.close()
    try:
        mcon = ledger.open_map(Path(map_db))
        try:
            built = mcon.execute("SELECT value FROM meta WHERE key='last_build'").fetchone()
        finally:
            mcon.close()
    except sqlite3.Error:
        built = None
    if built is not None and built[0] != synced:
        return (f"An audit of {run['scope'] or 'this repository'} is under way here and the "
                "map was rebuilt since its last task: code may have changed. `engram audit "
                "report` brings the counts up to date; `engram audit next` hands out the "
                "next task.")
    if not (w["places"] or w["checks"] or w["questions"]):
        return None
    return (f"An audit of {run['scope'] or 'this repository'} is under way here: "
            f"{w['places']} function(s) not read yet, {w['checks']} check(s) and "
            f"{w['questions']} question(s) waiting. `engram audit next` hands out the next "
            "task with its code; `engram audit report` is the result to give the user, "
            "instead of a verdict of your own.")


# -- attention probes (see audit_run.py) ----------------------------------------------

def record_canary(map_db: Path, run_id: str, place_key: str, removed: str, line: int,
                  caught: bool, answer_json: dict, kind: str = "section") -> None:
    con = _aopen(Path(map_db))
    try:
        con.execute("INSERT INTO audit_canaries VALUES(?,?,?,?,?,?,?,?,?)",
                    ("canary-" + uuid.uuid4().hex[:12], run_id, place_key, removed, line,
                     "caught" if caught else "missed", json.dumps(answer_json), time.time(),
                     kind))
        con.commit()
    finally:
        con.close()


def revoke_canary(map_db: Path, run_id: str, place_key: str) -> None:
    """The last planted fault counted as located in this function was not."""
    con = _aopen(Path(map_db))
    try:
        row = con.execute(
            "SELECT id FROM audit_canaries WHERE run_id=? AND place_key=? AND kind='section' "
            "AND status='caught' ORDER BY created_at DESC, rowid DESC LIMIT 1",
            (run_id, place_key)).fetchone()
        if row is not None:
            con.execute("UPDATE audit_canaries SET status='missed' WHERE id=?", (row["id"],))
            con.commit()
    finally:
        con.close()


# -- the report ----------------------------------------------------------------------

def _lines_on_no_card(con, mcon, src: _Source, run) -> dict:
    """Code lines of the scope that no section card shows: code outside any
    function beyond what a card carries along, functions the map did not
    find, whole files without a function, functions too long for a card."""
    scope, per_file = run["scope"], {}
    for r in con.execute("SELECT file, line_start, line_end, status FROM audit_places "
                         "WHERE run_id=? AND status!='gone' ORDER BY file, line_start",
                         (run["id"],)):
        per_file.setdefault(r["file"], []).append((r["line_start"], r["line_end"], r["status"]))
    files = [r["path"] for r in mcon.execute("SELECT path FROM files WHERE kind='code'")
             if (not scope or r["path"] == scope or r["path"].startswith(scope + "/"))]
    foundry = any(os.path.exists(os.path.join(src.root, f))
                  for f in ("foundry.toml", "remappings.txt"))
    total, worst = 0, []
    for rel in files:
        if not run["include_dev"]:
            category = path_category(rel)
            if category != "production" or (foundry and rel.startswith("lib/")):
                continue
        code = src.code_lines(rel)
        if code is None:
            continue
        shown, last_end = set(), 0
        spans = per_file.get(rel, [])
        for i, (lo, hi, status) in enumerate(spans):
            if status != "toolong":
                shown.update(range(max(last_end + 1, lo - PREAMBLE, 1), hi + 1))
            last_end = max(last_end, hi)
        if spans and len(code) - last_end <= TAIL and spans[-1][2] != "toolong":
            shown.update(range(last_end + 1, len(code) + 1))
        missing = sum(1 for n, text in enumerate(code, 1)
                      if n not in shown and re.search(r"\w", text))
        if missing:
            total += missing
            worst.append({"file": rel, "lines": missing, "functions": len(spans)})
    worst.sort(key=lambda w: (-w["lines"], w["file"]))
    return {"lines": total, "files": len(worst), "worst": worst[:12]}


def report(map_db: Path, run_id: str | None = None) -> dict:
    """What was examined, what was raised, what holds, what is broken, and what
    nobody looked at. Built from the records; nothing in it is an opinion."""
    map_db = Path(map_db)
    mcon = ledger.open_map(map_db)
    try:
        src = _Source(mcon, ledger._root(mcon, map_db))
        stale = sorted(src.changed())
        if not stale:
            # a rebuild since the last task: functions changed, added or removed
            # must show here, not only after somebody asks for the next task
            con = _aopen(map_db)
            try:
                run = _run_row(con, run_id)
                _sync_places(con, mcon, src, run)
                con.commit()
                run_id = run["id"]
            finally:
                con.close()
        con = _aopen(map_db)
        try:
            off_card = _lines_on_no_card(con, mcon, src, _run_row(con, run_id))
        finally:
            con.close()
    finally:
        mcon.close()
    if not stale:
        checks.sync(map_db)
    con = _aopen(map_db)
    try:
        run = _run_row(con, run_id)
        places = [dict(r) for r in con.execute(
            "SELECT * FROM audit_places WHERE run_id=? ORDER BY priority DESC, key",
            (run["id"],))]
        by = {s: [p for p in places if p["status"] == s]
              for s in ("pending", "answered", "failed", "gone", "toolong")}
        left_out = json.loads(run["state"] or "{}").get("left_out", {})
        quiet, partly, silent = [], [], 0
        attention = {"proven": 0, "untestable": 0, "unmeasured": 0}
        for p in by["answered"]:
            attention[p["attention"] if p["attention"] in attention else "unmeasured"] += 1
            ans = json.loads(p["answer"] or "{}")
            if ans.get("nothing"):
                quiet.append({"key": p["key"], "where": f"{p['file']}:{p['line_start']}",
                              "why": ans["nothing"]["why"], "priority": p["priority"]})
            elif not (ans.get("relies") or ans.get("defects") or ans.get("questions")
                      or ans.get("invariants")):
                silent += 1
            if p["shown_end"] and p["shown_end"] < p["line_end"]:
                partly.append({"key": p["key"], "shown_to": p["shown_end"],
                               "ends": p["line_end"]})
        rules, totals = [], {s: 0 for s in ("open", "holds", "violated", "unclear", "gone")}
        raised_by = {}
        for r in con.execute("SELECT place_key, item_id FROM audit_raised WHERE run_id=? "
                             "AND kind='rule'", (run["id"],)):
            raised_by.setdefault(r["item_id"], r["place_key"])
        depth = {r["claim_id"]: r["depth"] for r in con.execute(
            "SELECT claim_id, depth FROM audit_chain WHERE run_id=?", (run["id"],))}
        blind = blind_held = dev_open = 0
        withdrawn: list[dict] = []
        for claim_id in _run_rules(con, run["id"]):
            cset = con.execute("SELECT * FROM model_check_sets WHERE claim_id=?",
                               (claim_id,)).fetchone()
            rule_ = checks._rule(con, cset)
            for s in totals:
                totals[s] += rule_["counts"][s]
            dev_open += sum(1 for c in rule_["checks"] if c["status"] == "open"
                            and c["site_file"] and path_category(c["site_file"]) != "production")
            blind += sum(1 for c in rule_["checks"] if c["site_kind"] in ("unlisted", "unmapped")
                         and c["status"] != "gone")
            blind_held += sum(1 for c in rule_["checks"]
                              if c["site_kind"] in ("unlisted", "unmapped")
                              and c["status"] == "holds")
            for c in rule_["checks"]:
                if c["gap_id"] and c["status"] not in ("violated", "gone"):
                    gap = con.execute("SELECT status, resolution_text FROM model_gaps "
                                      "WHERE id=?", (c["gap_id"],)).fetchone()
                    withdrawn.append({
                        "rule": rule_["text"], "in": c["site_in"] or c["site_key"],
                        "now": c["status"], "note": c["note"], "hypothesis": c["gap_id"],
                        "closed_with": gap["resolution_text"] if gap else None,
                        "hypothesis_status": gap["status"] if gap else "?"})
            rules.append({"claim_id": claim_id, "about": rule_["about"], "text": rule_["text"],
                          "state": rule_["state"], "counts": rule_["counts"],
                          "raised_at": raised_by.get(claim_id, ""),
                          "depth": depth.get(claim_id, 0),
                          "broken_at": [
                              {"check": c["id"], "in": c["site_in"] or c["site_key"],
                               "where": f"{c['site_file']}:{(c['lines'] or [c['site_start']])[0]}"
                               if c["site_file"] else "", "note": c["note"],
                               "hypothesis": c["gap_id"]}
                              for c in rule_["checks"] if c["status"] == "violated"],
                          "unclear_at": [
                              {"check": c["id"], "in": c["site_in"] or c["site_key"],
                               "note": c["note"]}
                              for c in rule_["checks"] if c["status"] == "unclear"]})
        defects = []
        for r in con.execute(
                "SELECT a.place_key, g.id, g.question, g.status, g.resolution_text "
                "FROM audit_raised a JOIN model_gaps g ON g.id=a.item_id "
                "WHERE a.run_id=? AND a.kind='defect' ORDER BY g.created_at, g.rowid", (run["id"],)):
            defects.append({"gap_id": r["id"], "place": r["place_key"], "text": r["question"],
                            "status": r["status"], "resolution": r["resolution_text"]})
        questions = [dict(r) for r in con.execute(
            "SELECT g.id gap_id, g.about, g.question text, g.status FROM audit_raised a "
            "JOIN model_gaps g ON g.id=a.item_id WHERE a.run_id=? AND a.kind='question' "
            "ORDER BY g.created_at, g.rowid", (run["id"],))]
        probes = [dict(r) for r in con.execute(
            "SELECT place_key, removed, line, status, kind FROM audit_canaries WHERE run_id=? "
            "ORDER BY created_at, id", (run["id"],))]
        canaries = [c for c in probes if c["kind"] == "section"]
        retests = [c for c in probes if c["kind"] == "verdict"]
        cut = con.execute("SELECT COUNT(*) FROM audit_raised WHERE run_id=? AND kind='cut'",
                          (run["id"],)).fetchone()[0]
        sections_left = len({p["section"] for p in by["pending"] + by["failed"]})
    finally:
        con.close()
    live = len(places) - len(by["gone"])
    return {
        "type": "report", "run": run["id"], "scope": run["scope"] or ".",
        "include_dev": bool(run["include_dev"]), "stale_files": stale,
        "places": {"total": live, "answered": len(by["answered"]),
                   "pending": len(by["pending"]), "failed": len(by["failed"]),
                   "gone": len(by["gone"]), "toolong": len(by["toolong"])},
        "left_out": left_out, "off_card": off_card, "withdrawn": withdrawn,
        "blind_held": blind_held, "dev_open": dev_open,
        "sections_left": sections_left,
        "not_examined": [{"id": p["id"], "key": p["key"], "section": p["section"],
                          "where": f"{p['file']}:{p['line_start']}",
                          "reasons": json.loads(p["reasons"]), "note": p["note"],
                          "status": p["status"]}
                         for p in by["pending"] + by["failed"] + by["toolong"]],
        "quiet": quiet, "silent": silent, "partly_shown": partly, "attention": attention,
        "retests": {"asked": len(retests),
                    "thrown_out": sum(1 for c in retests if c["status"] == "missed")},
        "rules": rules, "checks": totals, "blind_checks": blind, "chains_cut": cut,
        "defects": defects, "questions": questions,
        "canaries": {"sent": len(canaries),
                     "caught": sum(1 for c in canaries if c["status"] == "caught"),
                     "missed": [c for c in canaries if c["status"] == "missed"]},
    }


# -- text ----------------------------------------------------------------------------

def _site_text(s: dict) -> str:
    slot = f" via {s['slot']}" if s.get("slot") else ""
    return f"      {s['file']}:{s['line']}  in {s['in'].split('::')[-1]}{slot}    {s['text']}"


def _sites_block(label: str, items: list[dict]) -> list[str]:
    own = [s for s in items if not s["dev"]]
    dev = len(items) - len(own)
    if not items:
        return []
    out = [f"    {label}: {len(own)}" + (f" (+{dev} in tests / examples)" if dev else "")]
    out += [_site_text(s) for s in own[:_CALLER_CAP]]
    if len(own) > _CALLER_CAP:
        out.append(f"      ... {len(own) - _CALLER_CAP} more; every one gets its own check "
                   "when you state a rule")
    return out


def render_task(task: dict) -> str:
    if task["type"] == "done":
        return "NOTHING WAITING\n" + task["message"]
    w = task.get("waiting") or {}
    waiting = (f"waiting in this audit: {w.get('places', 0)} function(s) in "
               f"{w.get('sections', 0)} section(s), {w.get('checks', 0)} check(s)")
    if w.get("questions"):
        waiting += f", {w['questions']} question(s)"
    if task["type"] == "check":
        return (f"AUDIT TASK: a check   ({waiting})\n" + checks.render_card(task["card"]))
    if task["type"] == "question":
        return "\n".join([
            f"AUDIT TASK: a question   ({waiting})",
            f"QUESTION {task['id']}  about {task['about']}  ({task['file']}:"
            f"{task['line_start']}-{task['line_end']})",
            f"  asked while examining {task['asked_from']}" if task["asked_from"] else "",
            f"  \"{task['question']}\"",
            f"SOURCE {task['file']}", task["source"],
            "YOUR ANSWER  answer it from the code above and cite the line that shows it:",
            f"  engram audit answer {task['id']} --answer 'LINE: the answer' "
            "[--defect 'what goes wrong, if the answer reveals a defect']",
            "  if this code does not answer it:  engram audit answer "
            f"{task['id']} --answer open"])
    fns = task["functions"]
    out = [f"AUDIT TASK: a section   ({waiting})",
           f"SECTION {task['id']}  {task['file']}:{task['line_start']}-{task['line_end']}  "
           f"({len(fns)} function(s))"]
    out.append("THE FUNCTIONS AND WHO USES THEM")
    for f in fns:
        mark = "" if f["status"] in ("pending", "failed") else "  [already answered]"
        out.append(f"  {f['name']}  (line {f['line_start']}-{f['line_end']}){mark}"
                   + (f"   BACK AGAIN: {f['note']}" if f.get("note") and not mark else ""))
        if not (f["callers"] or f["stored"] or f["through"]):
            out.append("    no caller in the map")
        out += _sites_block("called from", f["callers"])
        out += _sites_block("stored as a function pointer in", f["stored"])
        out += _sites_block("called through a pointer / interface at", f["through"])
        for g in f["guards"]:
            out.append(f"    guard {g['name']}  ({g['where']})")
            if g["text"]:
                out.append(g["text"])
        if f["state"]["writes"] or f["state"]["reads"]:
            out.append("    state written: " + (", ".join(f["state"]["writes"]) or "-")
                       + "   read: " + (", ".join(f["state"]["reads"]) or "-"))
        for r in f["rules"]:
            out.append(f"    rule already stated (do not repeat): \"{r['text']}\"  [{r['state']}]")
        for q in f["asked"]:
            out.append(f"    OPEN QUESTION {q['id']}: {q['question']}")
    if task["callees"]:
        out.append(f"FUNCTIONS CALLED FROM HERE THAT LIVE ELSEWHERE  ({len(task['callees'])})")
        for c in task["callees"][:_LIST_CAP]:
            out.append(f"  {c['name']}  {c['where']}" + (f"    {c['signature']}"
                                                       if c["signature"] else ""))
        if len(task["callees"]) > _LIST_CAP:
            out.append(f"  ... {len(task['callees']) - _LIST_CAP} more")
    if task["callee_rules"]:
        out.append("WHAT THOSE FUNCTIONS REQUIRE OF THEIR CALLERS")
        out += [f"  {r['about'].split('::')[-1]}: \"{r['text']}\"" for r in task["callee_rules"][:20]]
    out.append(f"SOURCE {task['file']}")
    out.append(task["source"])
    if task["shown_end"] < task["line_end"]:
        out.append(f"        ... lines {task['shown_end'] + 1}-{task['line_end']} are NOT shown: "
                   "these functions will be reported as only partly shown")
    out.append("YOUR ANSWER  (there is no \"fine\" here)")
    out.append("  RELIES ON  what must be true for a function above to be correct and safe that "
               "the code shown does not itself make sure of? Say it as a rule every caller of "
               "that function must keep. Each rule is checked at every caller by someone who "
               "sees only that caller, so state only rules whose breaking lets something go "
               "wrong (out-of-bounds memory, a skipped check, broken state, misplaced trust, "
               "use after free). Most small functions need none.")
    if task["solidity"]:
        out.append("  STATE RULE  what must stay true of a state variable touched here? It is "
                   "checked at every function that writes the variable.")
    out.append("  QUESTION   what could you not tell from this card that changes whether the "
               "code is safe?")
    out.append("  DEFECT     what goes wrong in this code on an input you can name, with its "
               "line. A doubt is a question, not a defect.")
    cmd = (f"  engram audit answer {task['id']} --relies 'FUNCTION: rule' --question '...' "
           "--defect 'LINE: ...'")
    if task["solidity"]:
        cmd += " --invariant 'VARIABLE: rule'"
    out.append(cmd)
    out.append("  only if it relies on nothing outside itself and nothing goes wrong:  "
               "--nothing 'LINE: why'")
    return "\n".join(out)


def render_answer(result: dict) -> str:
    r = result["raised"]
    out = [f"{result['id']} answered  ({len(result['functions'])} function(s))"]
    for item in r["relies"] + r["invariants"]:
        out.append(f"  rule {item['claim_id']}: {item['checks']} check(s) opened — "
                   f"\"{item['text']}\"")
    for item in r["questions"]:
        out.append(f"  question {item['gap_id']} recorded")
    for item in r["answers"]:
        out.append(f"  question {item['gap_id']} answered")
    for item in r["defects"]:
        out.append(f"  hypothesis {item['gap_id']} opened at line {item['line']}")
    if r["nothing"]:
        out.append("  recorded as relying on nothing outside itself (listed in the report)")
    w = result["waiting"]
    out.append(f"waiting: {w['places']} function(s) in {w['sections']} section(s), "
               f"{w['checks']} check(s)   next: engram audit next")
    return "\n".join(out)


def render_report(data: dict, cap: int = 30) -> str:
    p, c = data["places"], data["checks"]
    out = [f"AUDIT REPORT  {data['run']}   scope: {data['scope']}"
           + ("   (tests, examples and vendored code included)" if data["include_dev"] else "")]
    if data["stale_files"]:
        out.append(f"THE CODE CHANGED since the map was built ({len(data['stale_files'])} "
                   "file(s)): the numbers below are from before. Run `engram build`.")
    att = data["attention"]
    out.append(f"functions: {p['total']}   not read: "
               f"{p['pending'] + p['failed'] + p['toolong']}"
               + (f" (in {data['sections_left']} section(s))" if data["sections_left"] else ""))
    out.append(f"  read on a card where a planted fault was located: {att['proven']}   (a "
               "check was deleted from ONE function of the section and the reader reported a "
               "defect at that place; what it wrote there is not judged, and the other "
               "functions of the section are counted along)")
    if att["untestable"]:
        out.append(f"  read, attention not testable: {att['untestable']}   (nothing in their "
                   "code could be deleted as a test)")
    if att["unmeasured"]:
        out.append(f"  shown and answered, attention NOT measured: {att['unmeasured']}   (no "
                   "probe ran: this says the code was displayed, not that it was read)")
    judged = c["holds"] + c["violated"] + c["unclear"]
    out.append(f"rules stated: {len(data['rules'])}   checks: {judged + c['open']} "
               f"({c['holds']} hold, {c['violated']} violated, {c['unclear']} unclear, "
               f"{c['open']} not judged yet)")
    if data["dev_open"]:
        out.append(f"  of the checks not judged yet, {data['dev_open']} are at callers in tests "
                   "and examples (they come last)")
    if p["answered"] and not data["rules"] and not data["defects"]:
        out.append("NOTHING WAS VERIFIED: no rule and no defect was stated for any function, "
                   "so no check was made. Reading alone verifies nothing.")
    lo_ = data["left_out"]
    if lo_.get("tests_examples_vendored") or lo_.get("declarations"):
        out.append(f"left out of this audit: {lo_.get('tests_examples_vendored', 0)} "
                   "function(s) in tests, examples and vendored code (`--all` includes them), "
                   f"{lo_.get('declarations', 0)} declaration(s) without a body")
    off = data["off_card"]
    if off["lines"]:
        out.append(f"code lines on no card: {off['lines']} in {off['files']} file(s) (code "
                   "outside any function, functions the map did not find, files without one)")
    if p["gone"]:
        out.append(f"functions that were in this audit and are no longer in the code: "
                   f"{p['gone']}")
    can, ret = data["canaries"], data["retests"]
    if can["sent"]:
        out.append(f"planted faults located: {can['caught']} of {can['sent']}")
    if ret["asked"]:
        out.append(f"`holds` verdicts asked again with their cited check deleted: "
                   f"{ret['asked']}; thrown out because the reader still said holds: "
                   f"{ret['thrown_out']}")

    broken = [(r, b) for r in data["rules"] for b in r["broken_at"]]
    open_defects = [d for d in data["defects"] if d["status"] == "open"]
    out.append(f"\nTO PROVE OR REFUTE  ({len(broken) + len(open_defects)})")
    printed = 0
    for r in data["rules"]:
        if not r["broken_at"] or printed >= cap:
            continue
        out.append(f"  rule broken: \"{r['text']}\"")
        out.append(f"    stated for {r['about']}" + (f", raised at {r['raised_at']}"
                                                    if r["raised_at"] else ""))
        for b in r["broken_at"]:
            if printed >= cap:
                break
            printed += 1
            out.append(f"    broken at {b['in']}  ({b['where']}): {b['note']}")
            out.append(f"      {b['check']}   hypothesis {b['hypothesis']}")
    for d in open_defects[:cap]:
        out.append(f"  {d['gap_id']}: {d['text']}")
    if len(broken) > cap or len(open_defects) > cap:
        out.append("  ... more in `engram audit report --json`")
    closed = [d for d in data["defects"] if d["status"] != "open"]
    if not broken and not open_defects and not closed and not data["withdrawn"]:
        out.append("  nothing was reported broken. That is a statement about what was asked, "
                   "not about the code: see what was not read and not settled below.")
    if closed or data["withdrawn"]:
        out.append(f"\nREPORTED BROKEN, THEN CLOSED OR CHANGED  ({len(closed) + len(data['withdrawn'])}"
                   "; read the reason before you believe it)")
        for d in closed[:cap]:
            out.append(f"  {d['gap_id']}: {d['text']}")
            out.append(f"    closed with: {d['resolution'] or '(no reason recorded)'}")
        for w in data["withdrawn"][:cap]:
            out.append(f"  at {w['in']}, rule \"{w['rule']}\": was `violated`, now `{w['now']}`")
            out.append(f"    last note: {w['note']}")
            out.append(f"    hypothesis {w['hypothesis']} is {w['hypothesis_status']}"
                       + (f": {w['closed_with']}" if w["closed_with"] else ""))

    unsettled = [r for r in data["rules"] if r["counts"]["open"] or r["counts"]["unclear"]]
    open_q = [q for q in data["questions"] if q["status"] == "open"]
    out.append(f"\nNOT SETTLED  ({len(unsettled)} rule(s) with checks left, "
               f"{len(open_q)} open question(s))")
    first = [r for r in unsettled if not r["depth"]]
    for r in first[:cap]:
        out.append(f"  \"{r['text']}\"  ({r['about']}): {r['counts']['open']} not judged, "
                   f"{r['counts']['unclear']} unclear")
        for u in r["unclear_at"][:3]:
            out.append(f"    unclear at {u['in']}: {u['note']}")
        if len(r["unclear_at"]) > 3:
            out.append(f"    ... {len(r['unclear_at']) - 3} more unclear")
    if len(first) > cap:
        out.append(f"  ... {len(first) - cap} more rule(s)")
    further = [r for r in unsettled if r["depth"]]
    if further:
        out.append(f"  {len(further)} rule(s) stated one step up the call chain (\"it depends "
                   f"on the caller\"): {sum(r['counts']['open'] for r in further)} check(s) "
                   f"not judged, {sum(r['counts']['unclear'] for r in further)} unclear "
                   "(`engram check list` shows them)")
    for q in open_q[:cap]:
        out.append(f"  {q['gap_id']}  ({q['about']}): {q['text']}")
    if len(open_q) > cap:
        out.append(f"  ... {len(open_q) - cap} more question(s)")
    if data["blind_checks"]:
        out.append(f"  {data['blind_checks']} check(s) stand for callers the map cannot list"
                   + (f"; {data['blind_held']} of them were answered `holds`, which nobody "
                      "can tell from a card" if data["blind_held"] else ""))
    if data["chains_cut"]:
        out.append(f"  {data['chains_cut']} unclear check(s) depend on callers further up the "
                   f"call chain than the audit follows ({CHAIN_DEPTH} steps)")

    left = data["not_examined"]
    answered_q = [q for q in data["questions"] if q["status"] != "open"]
    if answered_q:
        out.append(f"  {len(answered_q)} question(s) were answered; the answers are in "
                   "`engram audit report --json`")
    out.append(f"\nNOT READ  ({len(left)} function(s))")
    for item in left[:cap]:
        why = f"   [{item['note']}]" if item["note"] else ""
        out.append(f"  {item['key']}  ({item['where']})  {'; '.join(item['reasons'])}{why}")
    if len(left) > cap:
        out.append(f"  ... {len(left) - cap} more, in the same order")
    for w in off["worst"][:6] if off["lines"] else []:
        out.append(f"  {w['file']}: {w['lines']} code line(s) on no card"
                   + (" (no function found in this file)" if not w["functions"] else ""))

    if data["quiet"] or data["silent"]:
        out.append(f"\nREAD WITH NOTHING RAISED  ({len(data['quiet']) + data['silent']} "
                   "function(s): no rule, no defect, nothing checked)")
        if data["silent"]:
            out.append(f"  {data['silent']} function(s) were shown in a section and nothing was "
                       "said about them")
        for item in data["quiet"][:cap]:
            out.append(f"  {item['key']}  ({item['where']}): {item['why']}")
        if len(data["quiet"]) > cap:
            out.append(f"  ... {len(data['quiet']) - cap} more")
    if can["missed"]:
        out.append(f"\nPLANTED FAULTS NOT LOCATED  ({len(can['missed'])}; the code around "
                   "them counts as not read)")
        for m in can["missed"][:cap]:
            first = m["removed"].strip().splitlines()[0][:100]
            out.append(f"  {m['place_key']}  (line {m['line']}): removed `{first}`")
        if len(can["missed"]) > cap:
            out.append(f"  ... {len(can['missed']) - cap} more")
    validated = [r for r in data["rules"] if r["state"] == "validated"]
    out.append(f"\nRULES ANSWERED `holds` AT EVERY CALLER  ({len(validated)}; an answer, not a "
               "proof: see above how many such answers were tested)")
    for r in validated[:cap]:
        out.append(f"  \"{r['text']}\"  ({r['about']}): {r['counts']['holds']} check(s)")
    if len(validated) > cap:
        out.append(f"  ... {len(validated) - cap} more")
    out.append("\nThis report lists what was read and checked and what was not. It does not "
               "say the code has no defects.")
    return "\n".join(out)
