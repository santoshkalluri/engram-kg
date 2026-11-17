"""Coverage ledger: which parts of a repo an agent has actually examined.

The map (engram.db) says what EXISTS. The ledger (.engram/ledger.db, next to
it, untouched by rebuilds) says what has been LOOKED AT and what was learned:

  seen      the agent displayed these lines (recorded by the agent hook from
            Read / sed -n / cat / head / tail) — automatic, silent
  entries   a question the AGENT chose to ask about a part, with its answer
            and evidence (file:line), or left open. engram never supplies the
            questions; it checks the evidence:
              * every cited file:line exists, and whether it mentions the
                subject (a fingerprint of the lines is kept: if the code
                changes later the answer is flagged stale)
              * every claimed link "A -> B" exists in the map, and with what
                confidence ("not in the map" is reported, never assumed false)

`coverage(scope)` turns both into: how much of the scope is seen / examined /
has open questions, and the most important parts nobody has examined yet,
each with the map facts needed to start asking questions about it.

Stdlib + sqlite only: imported by the agent hook as well as the CLI.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import time
from pathlib import Path

CALLABLE_KINDS = ("function", "method", "modifier", "constructor", "fallback", "receive")
_LINK_RELS = ("calls", "registers", "inherits", "guarded_by", "references", "expands",
              "imports", "calls_slot", "decl_of")
_CONF_RANK = {"OBSERVED": 0, "EXTRACTED": 1, "INFERRED": 2, "AMBIGUOUS": 3}
_CONF_WORD = {"OBSERVED": "seen at runtime", "EXTRACTED": "certain",
              "INFERRED": "likely", "AMBIGUOUS": "ambiguous"}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS seen (
  file TEXT NOT NULL, line_start INTEGER NOT NULL, line_end INTEGER NOT NULL,
  file_hash TEXT, ts REAL NOT NULL, session TEXT, via TEXT);
CREATE INDEX IF NOT EXISTS idx_seen_file ON seen(file);
CREATE TABLE IF NOT EXISTS entries (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, session TEXT, agent TEXT,
  about TEXT NOT NULL, about_keys TEXT, question TEXT NOT NULL, answer TEXT,
  status TEXT NOT NULL, evidence TEXT, claims TEXT, verdict TEXT);
"""


# -- files ------------------------------------------------------------------------

def ledger_path(map_db: Path) -> Path:
    return Path(map_db).parent / "ledger.db"


def open_ledger(map_db: Path) -> sqlite3.Connection:
    path = ledger_path(map_db)
    # owner-only like engram.db: it records what the agent read and asked
    try:
        os.close(os.open(path, os.O_CREAT | os.O_WRONLY, 0o600))
        os.chmod(path, 0o600)
    except OSError:
        pass
    con = sqlite3.connect(path, timeout=5)
    con.row_factory = sqlite3.Row
    con.executescript(_SCHEMA)
    return con


def open_map(map_db: Path) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{map_db}?mode=ro", uri=True, timeout=5)
    con.row_factory = sqlite3.Row
    return con


def _root(mcon: sqlite3.Connection, map_db: Path) -> str:
    r = mcon.execute("SELECT value FROM meta WHERE key='root'").fetchone()
    return r[0] if r else str(Path(map_db).parent.parent)


def _file_hash(path: str) -> str | None:
    try:
        with open(path, "rb") as fh:
            return hashlib.sha1(fh.read()).hexdigest()[:16]
    except OSError:
        return None


def _lines(path: str) -> list[str] | None:
    try:
        with open(path, encoding="utf-8", errors="replace", newline="") as fh:
            text = fh.read()
    except OSError:
        return None
    # a line ends at "\n" and nowhere else: the map counts lines that way, and
    # str.splitlines() would also break at form feeds (GNU sources have them)
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [line[:-1] if line.endswith("\r") else line for line in lines]


def rel_in_root(path: str, root: str, cwd: str | None = None) -> str | None:
    p = path if os.path.isabs(path) else os.path.join(cwd or root, path)
    try:
        rel = os.path.relpath(os.path.realpath(p), os.path.realpath(root))
    except ValueError:
        return None
    return None if rel.startswith("..") else rel


# -- seen ---------------------------------------------------------------------------

def record_seen(map_db: Path, rel: str, start: int, end: int, session: str = "",
                via: str = "") -> None:
    """The agent displayed lines start..end of `rel` (1-based, inclusive)."""
    mcon = open_map(map_db)
    try:
        root = _root(mcon, map_db)
    finally:
        mcon.close()
    con = open_ledger(map_db)
    try:
        con.execute("INSERT INTO seen VALUES (?,?,?,?,?,?,?)",
                    (rel, max(1, start), max(start, end),
                     _file_hash(os.path.join(root, rel)), time.time(), session, via))
        con.commit()
    finally:
        con.close()


# -- resolving names ----------------------------------------------------------------

def resolve(mcon: sqlite3.Connection, name: str) -> list[sqlite3.Row]:
    """Nodes for a key (`file::qual`), an exact name, or a dotted `Cls.meth`."""
    name = name.strip()
    rows = mcon.execute("SELECT n.id, n.key, n.name, n.kind, n.line_start, n.line_end, "
                        "f.path FROM nodes n LEFT JOIN files f ON n.file_id=f.id "
                        "WHERE n.key=?", (name,)).fetchall()
    if rows:
        return rows
    rows = mcon.execute("SELECT n.id, n.key, n.name, n.kind, n.line_start, n.line_end, "
                        "f.path FROM nodes n LEFT JOIN files f ON n.file_id=f.id "
                        "WHERE n.name=? AND n.kind NOT IN ('module','slot')", (name,)).fetchall()
    if rows or "." not in name:
        return rows
    leaf = name.rsplit(".", 1)[-1]
    return [r for r in mcon.execute(
        "SELECT n.id, n.key, n.name, n.kind, n.line_start, n.line_end, f.path FROM nodes n "
        "LEFT JOIN files f ON n.file_id=f.id WHERE n.name=?", (leaf,)).fetchall()
            if r["key"].endswith("::" + name) or r["key"].endswith("." + name)]


# -- verification -------------------------------------------------------------------

_EVID_RE = re.compile(r"^(.+?):(\d+)(?:-(\d+))?$")
_CLAIM_RE = re.compile(r"^\s*(.+?)\s*(?:->|calls|→)\s*(.+?)\s*$")


def check_evidence(root: str, ev: str, mentions: list[str]) -> dict:
    m = _EVID_RE.match(ev.strip())
    if not m:
        return {"evidence": ev, "ok": False, "why": "not file:line or file:A-B"}
    rel, a = m.group(1), int(m.group(2))
    b = int(m.group(3) or a)
    lines = _lines(os.path.join(root, rel))
    if lines is None:
        return {"evidence": ev, "ok": False, "why": "no such file in the repo"}
    if a < 1 or b < a or b > len(lines):
        return {"evidence": ev, "ok": False,
                "why": f"lines {a}-{b} outside the file (it has {len(lines)})"}
    text = "\n".join(lines[a - 1:b])
    said = [n for n in mentions if n and re.search(rf"\b{re.escape(n)}\b", text)]
    return {"evidence": ev, "ok": True, "file": rel, "lines": [a, b],
            "hash": hashlib.sha1(text.encode()).hexdigest()[:16],
            "mentions": said,
            "why": "exists" + (f"; mentions {', '.join(said)}" if said
                               else "; does NOT mention the subject")}


def check_claim(mcon: sqlite3.Connection, claim: str) -> dict:
    """`A -> B`: does the map have a link from A to B (directly, or through an
    ops-table slot), and how sure is it?"""
    m = _CLAIM_RE.match(claim)
    if not m:
        return {"claim": claim, "ok": False, "why": "write claims as 'A -> B'"}
    a_rows, b_rows = resolve(mcon, m.group(1)), resolve(mcon, m.group(2))
    if not a_rows or not b_rows:
        missing = m.group(1) if not a_rows else m.group(2)
        return {"claim": claim, "ok": False, "why": f"{missing!r} is not in the map"}
    a_ids = [r["id"] for r in a_rows]
    b_ids = [r["id"] for r in b_rows]
    # a prototype IS its definitions
    b_ids += [x[0] for x in mcon.execute(
        f"SELECT dst FROM edges WHERE relation='decl_of' AND src IN ({','.join('?' * len(b_ids))})",
        b_ids)]
    qa, qb = ",".join("?" * len(a_ids)), ",".join("?" * len(b_ids))
    best = None
    for r in mcon.execute(
            f"SELECT relation, confidence FROM edges WHERE src IN ({qa}) AND dst IN ({qb}) "
            f"AND relation IN ({','.join('?' * len(_LINK_RELS))})",
            (*a_ids, *b_ids, *_LINK_RELS)):
        if best is None or _CONF_RANK.get(r["confidence"], 4) < _CONF_RANK.get(best[1], 4):
            best = (r["relation"], r["confidence"])
    if best is None:                       # through an ops-table slot: A -> slot -> B
        for r in mcon.execute(
                f"SELECT e1.confidence c1, e2.confidence c2, s.name slot FROM edges e1 "
                f"JOIN edges e2 ON e2.src=e1.dst JOIN nodes s ON s.id=e1.dst "
                f"WHERE e1.src IN ({qa}) AND e1.relation='calls_slot' "
                f"AND e2.relation='may_call' AND e2.dst IN ({qb})", (*a_ids, *b_ids)):
            conf = max((r["c1"], r["c2"]), key=lambda c: _CONF_RANK.get(c, 4))
            if best is None or _CONF_RANK.get(conf, 4) < _CONF_RANK.get(best[1], 4):
                best = (f"calls via {r['slot']}", conf)
    if best is None:
        return {"claim": claim, "ok": False,
                "why": "no such link in the map — unconfirmed (not proof it is false: "
                       "see `engram blindspots`)"}
    return {"claim": claim, "ok": True, "relation": best[0], "confidence": best[1],
            "why": f"map: {best[0]} ({_CONF_WORD.get(best[1], best[1])})"}


def add_entry(map_db: Path, about: str, question: str, answer: str | None,
              evidence: list[str], claims: list[str], session: str = "",
              agent: str = "") -> tuple[int, str]:
    """Record one self-asked question. Returns (id, verification report)."""
    if not question.strip():
        raise ValueError("a question is required")
    mcon = open_map(map_db)
    try:
        root = _root(mcon, map_db)
        nodes = resolve(mcon, about)
        about_keys = [r["key"] for r in nodes]
        names = [about.split("::")[-1].split(".")[-1]] + [
            p.strip().split("::")[-1].split(".")[-1]
            for c in claims for p in re.split(r"->|→|\bcalls\b", c) if p.strip()]
        ev = [check_evidence(root, e, names) for e in evidence]
        cl = [check_claim(mcon, c) for c in claims]
    finally:
        mcon.close()
    status = "open" if answer is None else "answered"
    if status == "answered" and not evidence:
        status = "answered-unsupported"
    if any(not e["ok"] for e in ev):
        status = "evidence-broken" if answer is not None else status
    con = open_ledger(map_db)
    try:
        cur = con.execute(
            "INSERT INTO entries(ts, session, agent, about, about_keys, question, answer, "
            "status, evidence, claims, verdict) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (time.time(), session, agent, about, json.dumps(about_keys), question, answer,
             status, json.dumps(ev), json.dumps(cl), json.dumps({"evidence": ev, "claims": cl})))
        con.commit()
        eid = cur.lastrowid
    finally:
        con.close()
    rep = [f"#{eid} [{status}] about {about}"
           + ("" if about_keys else "  (not a name in the map: recorded as free text)")]
    for e in ev:
        rep.append(f"  evidence {e['evidence']}: {'ok' if e['ok'] else 'FAILED'} — {e['why']}")
    for c in cl:
        rep.append(f"  claim {c['claim']}: {'ok' if c['ok'] else 'UNCONFIRMED'} — {c['why']}")
    if status == "answered-unsupported":
        rep.append("  no evidence given: the answer is recorded as UNSUPPORTED "
                   "(add --evidence file:line)")
    return eid, "\n".join(rep)


def _stale(root: str, ev: dict) -> bool:
    if not ev.get("ok"):
        return False
    lines = _lines(os.path.join(root, ev["file"]))
    if lines is None or ev["lines"][1] > len(lines):
        return True
    text = "\n".join(lines[ev["lines"][0] - 1:ev["lines"][1]])
    return hashlib.sha1(text.encode()).hexdigest()[:16] != ev["hash"]


def list_entries(map_db: Path, scope: str = "", only_open: bool = False) -> str:
    mcon = open_map(map_db)
    root = _root(mcon, map_db)
    mcon.close()
    con = open_ledger(map_db)
    try:
        rows = con.execute("SELECT * FROM entries ORDER BY id").fetchall()
    finally:
        con.close()
    out = []
    for r in rows:
        keys = json.loads(r["about_keys"] or "[]")
        ev = json.loads(r["evidence"] or "[]")
        files = {k.split("::")[0] for k in keys} | {e.get("file", "") for e in ev}
        if scope and not any(f.startswith(scope) for f in files if f) \
                and not r["about"].startswith(scope):
            continue
        if only_open and r["status"] != "open":
            continue
        stale = any(_stale(root, e) for e in ev)
        out.append(f"#{r['id']} [{r['status']}{', STALE: cited code changed' if stale else ''}] "
                   f"{r['about']}\n  Q: {r['question']}"
                   + (f"\n  A: {r['answer']}" if r["answer"] else "")
                   + "".join(f"\n  evidence {e['evidence']} ({'ok' if e.get('ok') else 'broken'})"
                             for e in ev))
    return "\n".join(out) if out else "(no ledger entries" + (f" under {scope})" if scope else ")")


# -- coverage -------------------------------------------------------------------------

def coverage(map_db: Path, scope: str = "", next_n: int = 10) -> str:
    """Seen / examined / open for the callable parts under `scope`, then the most
    important unexamined ones (entry points, many dependents, uncertain links)."""
    scope = scope.strip().rstrip("/")
    mcon = open_map(map_db)
    con = open_ledger(map_db)
    try:
        root = _root(mcon, map_db)
        like = (scope + "%") if scope else "%"
        parts = mcon.execute(
            "SELECT n.id, n.key, n.kind, n.line_start, n.line_end, n.meta, f.path "
            "FROM nodes n JOIN files f ON n.file_id=f.id "
            f"WHERE f.path LIKE ? AND n.kind IN ({','.join('?' * len(CALLABLE_KINDS))}) "
            "AND (n.meta IS NULL OR n.meta NOT LIKE '%\"declaration\": true%')",
            (like, *CALLABLE_KINDS)).fetchall()
        if not parts:
            return f"no functions in the map under {scope or 'the repo'!r}"
        # seen ranges per file, ignoring views of an older version of the file
        seen: dict[str, list[tuple[int, int]]] = {}
        hashes: dict[str, str | None] = {}
        for s in con.execute("SELECT file, line_start, line_end, file_hash FROM seen "
                             "WHERE file LIKE ?", (like,)):
            if s["file"] not in hashes:
                hashes[s["file"]] = _file_hash(os.path.join(root, s["file"]))
            if s["file_hash"] and s["file_hash"] != hashes[s["file"]]:
                continue
            seen.setdefault(s["file"], []).append((s["line_start"], s["line_end"]))
        # only the part a question is ABOUT counts as examined: citing one
        # line of canvas_apply as evidence for circle_resize examines neither
        # canvas_apply nor anything else
        examined: dict[str, str] = {}
        for e in con.execute("SELECT about_keys, status FROM entries"):
            for k in json.loads(e["about_keys"] or "[]"):
                if examined.get(k) != "answered":
                    examined[k] = e["status"]

        def is_seen(p) -> bool:
            lo, hi = p["line_start"], p["line_end"] or p["line_start"]
            return any(a <= hi and lo <= b for a, b in seen.get(p["path"], ()))

        n = len(parts)
        n_seen = sum(1 for p in parts if is_seen(p))
        n_ans = sum(1 for p in parts if examined.get(p["key"]) == "answered")
        n_open = sum(1 for p in parts if examined.get(p["key"]) == "open")
        out = [f"coverage of {scope or root}: {n} functions",
               f"  seen (lines displayed to the agent): {n_seen} ({100 * n_seen / n:.0f}%)",
               f"  examined (a question answered with evidence): {n_ans} ({100 * n_ans / n:.0f}%)",
               f"  open questions: {n_open}"]
        todo = [p for p in parts if examined.get(p["key"]) != "answered"]
        if not todo:
            out.append("  every function in scope has an answered question")
            return "\n".join(out)
        ids = [p["id"] for p in todo]
        deps: dict[int, int] = {}
        amb: dict[int, int] = {}
        registered: set[int] = set()
        for i in range(0, len(ids), 900):
            chunk = ids[i:i + 900]
            q = ",".join("?" * len(chunk))
            for r in mcon.execute(f"SELECT dst, COUNT(*) c FROM edges WHERE dst IN ({q}) "
                                  f"AND relation='calls' GROUP BY dst", chunk):
                deps[r["dst"]] = r["c"]
            # stored in an ops table / handed out as a callback: reachable from
            # code that never names it (route4_change via tcf_proto_ops.change)
            for r in mcon.execute(f"SELECT DISTINCT e.dst FROM edges e JOIN nodes s ON s.id=e.src "
                                  f"WHERE e.dst IN ({q}) AND (e.relation='may_call' OR "
                                  f"(e.relation='registers' AND s.key LIKE '%::%'))", chunk):
                registered.add(r["dst"])
            for r in mcon.execute(f"SELECT src, COUNT(*) c FROM edges WHERE src IN ({q}) "
                                  f"AND confidence='AMBIGUOUS' GROUP BY src", chunk):
                amb[r["src"]] = r["c"]

        def score(p) -> float:
            # reachable from outside first (entry points, ops-table callbacks),
            # then how much depends on it; uncertainty and open questions add
            entry = bool(p["meta"]) and '"entrypoint": true' in p["meta"]
            return (3.0 * entry + 2.0 * (p["id"] in registered)
                    + math.log1p(deps.get(p["id"], 0))
                    + 0.25 * min(amb.get(p["id"], 0), 4)
                    + (0.0 if is_seen(p) else 0.5)
                    + (1.0 if examined.get(p["key"]) == "open" else 0.0))
        out.append(f"\nnext to examine (most important first; ask your own questions — "
                   f"engram only checks the answers):")
        for p in sorted(todo, key=lambda p: (-score(p), p["key"]))[:next_n]:
            why = []
            if p["meta"] and '"entrypoint": true' in p["meta"]:
                why.append("entry point")
            if p["id"] in registered:
                why.append("called through an ops table / callback")
            if deps.get(p["id"]):
                why.append(f"{deps[p['id']]} direct callers")
            if amb.get(p["id"]):
                why.append(f"{amb[p['id']]} uncertain outgoing links")
            if examined.get(p["key"]) == "open":
                why.append("has an OPEN question")
            why.append("seen" if is_seen(p) else "never displayed")
            out.append(f"  {p['key']}  ({p['path']}:{p['line_start']})  — {', '.join(why)}")
        out.append("\nrecord what you learn:  engram ledger add --about NAME --question '...' "
                   "--answer '...' --evidence FILE:LINE [--claim 'A -> B']   (or --open)")
        return "\n".join(out)
    finally:
        mcon.close()
        con.close()
