"""Agent hook: push engram's map into Claude Code / Codex while they work.

An agent that greps for `route4_change` sees text matches only — never the
ops table that registers it, the slot it is dispatched through, or how sure
each link is. This hook runs after every search tool call and, when the
searched names exist in an engram map of that repo, appends a short block of
map facts to the agent's context (never to the user's screen).

Design rules:
  * facts only from a map of THIS code: the repo's own `.engram/engram.db`, or
    a map of another copy that registry.py verified identical file by file
  * trusted maps only: a `.engram/engram.db` is used only if `engram build`
    wrote it on this machine (registry record with the same path, root and
    build time) for the tree it sits in. A map that came with the code (a
    cloned repo) is never read for facts and its `root` is never handed to
    git or a rebuild; the agent gets one note per session instead
  * nothing from a map can start a new line in the agent's context: every
    field printed is flattened to one line, stripped of control characters
    and capped
  * no map here: one short note per session instead of silence (a look-alike
    copy's map is checked in the background, and named if it differs)
  * stdlib + sqlite only, read-only, fast (one indexed lookup per name)
  * never breaks a tool call: any error -> `{}`
  * once per name per session, capped per session; no user-visible message
  * honest: every link keeps its confidence; files changed since the map was
    built are flagged; small stale maps refresh in the background, big ones
    (the kernel) are only flagged

Usage (as configured in ~/.claude/settings.json and ~/.codex/config.toml):
    python3 /path/to/engram/hook.py post-tool-use     < payload.json
    python3 /path/to/engram/hook.py user-prompt-submit < payload.json
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

MAX_NAMES_PER_CALL = 3
MAX_REPORTS_PER_SESSION = 40
MAX_DEFS_SHOWN = 3
MAX_EXAMPLES = 5
AUTO_REFRESH_MAX_FILES = 3000          # bigger maps are flagged, never rebuilt silently
STATE_DIR = Path(os.environ.get("ENGRAM_HOOK_STATE",
                                Path.home() / ".cache" / "engram-hook"))

_SEARCH_TOOLS = {"grep", "egrep", "fgrep", "rg", "ag", "ack", "git"}
_WRAPPERS = {"sudo", "nice", "ionice", "timeout", "command", "env", "time", "stdbuf",
             "nohup", "exec", "xargs"}
# options that take a separate value argument (grep / rg / ag / git grep)
_VALUE_OPTS = {"-e", "--regexp", "-f", "--file", "-m", "--max-count", "-A", "-B", "-C",
               "--after-context", "--before-context", "--context", "-g", "--glob",
               "-t", "--type", "-T", "--type-not", "--include", "--exclude",
               "--exclude-dir", "-d", "--directories", "-D", "--devices",
               "--color", "--colour", "-j", "--threads", "-M", "--max-columns",
               "--max-depth", "--label"}
_DEF_KINDS = ("function", "method", "macro", "class", "struct", "contract",
              "interface", "library", "modifier", "constant", "variable", "event")
_DEP_RELS = ("calls", "registers", "calls_slot", "inherits", "guarded_by",
             "references", "expands", "imports")
_CONF_WORD = {"EXTRACTED": "certain", "INFERRED": "likely", "AMBIGUOUS": "ambiguous",
              "OBSERVED": "seen at runtime"}
_STOP = set("""
include define ifdef ifndef endif struct static const void return unsigned signed
char int long short bool true false null NULL def class self import from function
public private internal external view pure returns memory storage calldata emit
require assert while for else elif case switch break continue typedef extern inline
TODO FIXME XXX the and not with this that type var let fn pub use mod impl
""".split())


# -- payload parsing -----------------------------------------------------------

def _tool_input(data: dict) -> dict:
    v = data.get("tool_input") or data.get("toolInput") or {}
    return v if isinstance(v, dict) else {}


def _command(ti: dict) -> str:
    cmd = ti.get("command") if "command" in ti else ti.get("cmd", "")
    if isinstance(cmd, list):                      # codex: ["bash", "-lc", "grep ..."]
        if len(cmd) >= 3 and os.path.basename(str(cmd[0])) in ("bash", "sh", "zsh") \
                and str(cmd[1]).startswith("-") and "c" in str(cmd[1]):
            return str(cmd[-1])
        return " ".join(shlex.quote(str(x)) for x in cmd)
    return str(cmd or "")


def _segments(command: str) -> list[list[str]]:
    """Split a shell command line into simple commands (on ; && || | and newlines)."""
    out: list[list[str]] = []
    for part in re.split(r"\|\||&&|[;|\n]", command):
        try:
            argv = shlex.split(part, comments=False)
        except ValueError:
            argv = part.split()
        if argv:
            out.append(argv)
    return out


def _pipeline_stages(command: str) -> list[tuple[list[str], list[str] | None]]:
    """[(argv, argv-of-the-stage-piping-into-it or None)] in order."""
    out: list[tuple[list[str], list[str] | None]] = []
    for part in re.split(r"\|\||&&|[;\n]", command):
        prev: list[str] | None = None
        for i, st in enumerate(part.split("|")):
            try:
                argv = shlex.split(st)
            except ValueError:
                argv = st.split()
            if not argv:
                continue
            argv_s = _strip_wrappers_soft(argv)
            out.append((argv, prev if i else None))
            prev = argv_s
    return out


def _strip_wrappers_soft(argv: list[str]) -> list[str]:
    i = 0
    while i < len(argv) and (os.path.basename(argv[i]) in (
            "frostkeep", "frostkeep.py", "run", "--", "sudo", "nice", "timeout", "env",
            "time", "stdbuf", "nohup", "exec") or re.fullmatch(r"[A-Za-z_]\w*=.*|-\S*|\d+", argv[i])):
        i += 1
    return argv[i:] or argv


def _parse_search(argv: list[str]) -> tuple[list[str], list[str]] | None:
    """(patterns, paths) of one grep/rg/git-grep invocation, or None."""
    i = 0
    for _ in range(6):                             # unwrap: frostkeep run -- / env / nice ...
        while i < len(argv) and re.fullmatch(r"[A-Za-z_]\w*=.*", argv[i]):
            i += 1                                 # VAR=x grep ...
        if i >= len(argv):
            return None
        w = os.path.basename(argv[i])
        if w in ("frostkeep", "frostkeep.py", "rime", "rime.py"):
            # an output-folding wrapper (your PreToolUse hook rewrites
            # `grep ...` into `frostkeep run -- grep ...`)
            j = argv.index("--", i) if "--" in argv[i:] else -1
            if j < 0:
                return None
            i = j + 1
        elif w in _WRAPPERS:
            i += 1
            while i < len(argv) and (argv[i].startswith("-") or re.fullmatch(r"[\d.]+[smhd]?", argv[i])):
                i += 1                             # wrapper flags / `timeout 30`
        else:
            break
    if i >= len(argv):
        return None
    tool = os.path.basename(argv[i])
    if tool not in _SEARCH_TOOLS:
        return None
    i += 1
    if tool == "git":
        while i < len(argv) and argv[i].startswith("-"):
            i += 2 if argv[i] in ("-C", "-c") else 1
        if i >= len(argv) or argv[i] != "grep":
            return None
        i += 1
    patterns: list[str] = []
    rest: list[str] = []
    while i < len(argv):
        a = argv[i]
        if a == "--":
            rest.extend(argv[i + 1:])
            break
        if a in ("-e", "--regexp") and i + 1 < len(argv):
            patterns.append(argv[i + 1])
            i += 2
            continue
        if a.startswith("--regexp="):
            patterns.append(a.split("=", 1)[1])
        elif a in _VALUE_OPTS:
            i += 2
            continue
        elif a.startswith("-") and len(a) > 1:
            pass                                   # flag (-rn, --line-number, -i)
        else:
            rest.append(a)
        i += 1
    if not patterns:
        if not rest:
            return None
        patterns, rest = [rest[0]], rest[1:]
    return patterns, rest


def searches(data: dict) -> list[tuple[str, str | None]]:
    """[(pattern, path-or-None)] for every code search in this tool call."""
    tool = str(data.get("tool_name") or data.get("toolName") or "")
    ti = _tool_input(data)
    if tool == "Grep":
        pat = ti.get("pattern")
        return [(str(pat), ti.get("path"))] if pat else []
    cmd = _command(ti)
    if not cmd:
        return []
    out: list[tuple[str, str | None]] = []
    cur = ""                                   # `cd net && grep -rn x .` searches net/
    for argv, piped_from in _pipeline_stages(cmd):
        if argv[:1] == ["cd"] and len(argv) == 2:
            cur = argv[1] if os.path.isabs(argv[1]) else os.path.join(cur, argv[1])
            continue
        got = _parse_search(argv)
        if got and piped_from is not None and not got[1] \
                and os.path.basename(argv[0]) != "xargs" \
                and os.path.basename(piped_from[0] if piped_from else "") not in _READ_TOOLS:
            # `codex exec ... | grep -i hook`: filtering a command's OUTPUT,
            # not searching code (`cat a.c | grep x` still counts)
            continue
        if got:
            pats, paths = got
            where = paths[0] if paths else None
            if cur:
                where = cur if where is None else (
                    where if os.path.isabs(where) else os.path.normpath(os.path.join(cur, where)))
            out.extend((p, where) for p in pats)
    return out


def identifiers(pattern: str) -> list[str]:
    """Plausible code names inside a search pattern, longest first."""
    pat = re.sub(r"\\[bBwWsSdDAzZ<>]", " ", pattern)      # regex escapes, not letters
    toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", pat)
    seen: list[str] = []
    for t in sorted(toks, key=len, reverse=True):
        if t not in _STOP and t not in seen:
            seen.append(t)
    return seen


# -- map lookup ------------------------------------------------------------------

def _maps(start: str | None, cwd: str | None) -> tuple[Path | None, Path | None]:
    """(trusted map to answer from, nearest untrusted map seen) covering the
    searched path (or the cwd). Several can cover it (a whole-kernel map plus
    an old `net/sched/.engram`): the most recently BUILT trusted one wins,
    never merely the nearest — a stale sub-map must not answer."""
    base = Path(cwd or os.getcwd())
    p = Path(start) if start else base
    if not p.is_absolute():
        p = base / p
    p = p.resolve() if p.exists() else p
    best: tuple[float, Path] | None = None
    untrusted: Path | None = None
    data = None
    for d in [p] + list(p.parents):
        db = d / ".engram" / "engram.db"
        if db.is_file():
            reg = _registry()                  # only imported once a map exists
            data = reg.load() if data is None else data
            got = reg.trusted(db, data)
            if got is None:
                untrusted = untrusted or db
                continue
            if best is None or got[1] > best[0]:
                best = (got[1], db)
    return (best[1] if best else None), untrusted


def find_map(start: str | None, cwd: str | None) -> Path | None:
    """The trusted `.engram/engram.db` covering the searched path (see _maps)."""
    return _maps(start, cwd)[0]


def _registry():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from engram import registry
    return registry


def _search_dir(where: str | None, cwd: str | None) -> Path:
    base = Path(cwd or os.getcwd())
    p = Path(where) if where else base
    if not p.is_absolute():
        p = base / p
    p = p.resolve() if p.exists() else base.resolve()
    return p if p.is_dir() else p.parent


def _ensure_registered(db: Path, built: float) -> None:
    """Upgrade a trusted map's registry record (anchors chosen by an older
    rule). Never registers a map that is not already trusted: a map is trusted
    only once `engram build` on this machine has recorded it."""
    reg = _registry()
    info = reg.load()["maps"].get(str(db.resolve()), {})
    if info.get("built") != built or info.get("anchors_v") != reg.ANCHORS_V:
        reg.register(db)


def resolve(where: str | None, cwd: str | None):
    """(db, root, built, note): the map to answer from, the root its paths are
    relative to, the staleness clock — or db None and a one-time note."""
    db, untrusted = _maps(where, cwd)
    if db is not None:
        con = _open(db)
        try:
            root = _meta(con, "root") or str(db.parent.parent)
            built = float(_meta(con, "last_build") or 0)
        finally:
            con.close()
        try:
            _ensure_registered(db, built)
        except Exception:
            pass
        return db, root, built, None
    here = _search_dir(where, cwd)
    reg = _registry()
    m = reg.lookup(here)
    if m.kind == "identical":
        return m.db, m.root, m.built, None
    if untrusted is not None:
        return None, str(here), 0.0, (f"untrusted:{untrusted}", reg.untrusted_note(untrusted))
    if m.kind == "checking":
        return None, m.root, 0.0, (
            f"checking:{m.root}",
            f"[engram] No code map for {_clean(m.root)}. A map of {_clean(m.map_root)} may "
            f"be the same code — it is being compared file by file in the background; if "
            f"identical, its facts appear on later searches here. Exact facts now: "
            f"`engram build {shlex.quote(_clean(m.root))}`.")
    if m.kind == "differs":
        ex = _clean("; ".join(m.examples[:3]), 400)
        n = "some files differ" if m.ndiff < 0 else f"{m.ndiff} file(s) differ"
        return None, m.root, 0.0, (
            f"differs:{m.root}",
            f"[engram] No code map for {_clean(m.root)}. The closest map "
            f"({_clean(m.map_root)}) is NOT the same code ({n}, e.g. {ex}), so its facts "
            f"are not used here. For call/impact facts on this copy: "
            f"`engram build {shlex.quote(_clean(m.root))}`.")
    return None, str(here), 0.0, (
        "none",
        f"[engram] No code map covers {_clean(here)}, so this search got no map facts "
        f"(callers via function pointers / ops tables, impact). To get them: "
        f"`engram build <repo root>`.")


_UNSAFE = re.compile("[\x00-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202e\u2060-\u2069\ufeff]")


def _clean(value, cap: int = 200) -> str:
    """One line of plain text from anything a map (or a path) holds: control,
    line-separator and bidi characters and whitespace runs become one space,
    capped. Same as registry.clean; kept here so the hook stays import-light."""
    s = " ".join(_UNSAFE.sub(" ", "" if value is None else str(value)).split())
    return s if len(s) <= cap else s[:cap - 3] + "..."


def _q(value) -> str:
    """A name as one safe single-quoted shell word (for suggested commands)."""
    return "'" + _clean(value).replace("'", "'\\''") + "'"


def _open(db: Path) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=2)
    con.row_factory = sqlite3.Row
    return con


def _meta(con: sqlite3.Connection, key: str) -> str | None:
    r = con.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return r[0] if r else None


def _rel_to(where: str | None, cwd: str | None, root: str) -> str:
    """The searched path relative to the map root ("drivers/net"), or ""."""
    if not where:
        base = cwd or ""
    else:
        base = where if os.path.isabs(where) else os.path.join(cwd or os.getcwd(), where)
    try:
        rel = os.path.relpath(os.path.realpath(base), os.path.realpath(root))
    except ValueError:
        return ""
    return "" if rel in (".", "") or rel.startswith("..") else rel


def _changed_since(root: str, built: float, rel: str) -> bool:
    try:
        return os.path.getmtime(os.path.join(root, rel)) > built + 1
    except OSError:
        return False


def facts(con: sqlite3.Connection, name: str, root: str, built: float,
          near: str = "") -> str | None:
    """A short block of map facts about `name`, or None if the map has no such name."""
    rows = con.execute(
        "SELECT n.id, n.key, n.kind, n.line_start, n.meta, f.path FROM nodes n "
        f"LEFT JOIN files f ON n.file_id=f.id WHERE n.name=? AND n.kind IN "
        f"({','.join('?' * len(_DEF_KINDS))})", (name, *_DEF_KINDS)).fetchall()
    if not rows:
        return None

    def is_decl(r) -> bool:
        return bool(r["meta"]) and '"declaration": true' in r["meta"]
    used = {r["id"]: con.execute("SELECT COUNT(*) FROM edges WHERE dst=?",
                                 (r["id"],)).fetchone()[0] for r in rows}
    # most-used definition first: include/linux/slab.h's kmalloc, not a tools/ copy
    rows = sorted(rows, key=lambda r: (-used[r["id"]], is_decl(r), r["key"]))
    out = []
    shown = rows[:MAX_DEFS_SHOWN]
    for r in shown:
        loc = _clean(f"{r['path']}:{r['line_start']}" if r["path"] else r["key"])
        stale = "  [file changed since the map was built]" \
            if r["path"] and _changed_since(root, built, r["path"]) else ""
        out.append(f"  {_clean(r['kind'], 40)} {_clean(str(r['key']).split('::', 1)[-1])}  "
                   f"at {loc}{'  (declaration)' if is_decl(r) else ''}{stale}")
    if len(rows) > len(shown):
        out.append(f"  ... {len(rows) - len(shown)} more definition(s) of this name "
                   f"(config / per-arch / overload variants)")

    ids = [r["id"] for r in rows]
    # a prototype IS its definitions: include what declares/implements it
    ids += [x[0] for x in con.execute(
        f"SELECT dst FROM edges WHERE relation='decl_of' AND src IN "
        f"({','.join('?' * len(ids))})", ids)]
    ids = list(dict.fromkeys(ids))
    q = ",".join("?" * len(ids))
    deps = con.execute(
        "SELECT e.relation, e.confidence, e.line, a.key AS src, a.meta AS smeta, "
        "f.path AS spath FROM edges e JOIN nodes a ON e.src=a.id "
        "LEFT JOIN files f ON a.file_id=f.id "
        f"WHERE e.dst IN ({q}) AND e.relation IN ({','.join('?' * len(_DEP_RELS))})",
        (*ids, *_DEP_RELS)).fetchall()
    # dispatch: registered into an ops slot -> whoever calls that slot
    slots = [r[0] for r in con.execute(
        f"SELECT e.src FROM edges e WHERE e.dst IN ({q}) AND e.relation='may_call'", ids)]
    via_slot = []
    if slots:
        sq = ",".join("?" * len(slots))
        via_slot = con.execute(
            "SELECT e.confidence, a.key AS src, s.name AS slot, f.path AS spath, e.line "
            "FROM edges e JOIN nodes a ON e.src=a.id JOIN nodes s ON e.dst=s.id "
            "LEFT JOIN files f ON a.file_id=f.id "
            f"WHERE e.dst IN ({sq}) AND e.relation='calls_slot'", slots).fetchall()

    def tally(items) -> str:
        c: dict[str, int] = {}
        for it in items:
            c[it["confidence"]] = c.get(it["confidence"], 0) + 1
        order = ("OBSERVED", "EXTRACTED", "INFERRED", "AMBIGUOUS")
        return ", ".join(f"{c[k]} {_CONF_WORD[k]}" for k in order if k in c)

    calls = [d for d in deps if d["relation"] in ("calls", "expands", "guarded_by")]
    exported = [d for d in deps if d["relation"] == "registers" and "::" not in d["src"]]
    regs = [d for d in deps if d["relation"] == "registers" and "::" in d["src"]]
    other = [d for d in deps if d["relation"] not in ("calls", "expands", "guarded_by",
                                                       "registers")]
    if calls:
        out.append(f"  direct callers: {len(calls)} ({tally(calls)})")
    if regs:
        out.append(f"  registered/stored as a function pointer by {len(regs)} "
                   f"({tally(regs)}) — grep for calls will NOT show these:")
        for d in regs[:3]:
            out.append(f"    {_clean(str(d['src']).split('::', 1)[-1])}  "
                       f"({_clean(d['spath'])}:{_clean(d['line'], 20)})")
    if exported:
        out.append(f"  referenced at file scope (EXPORT_SYMBOL / file-level table) in "
                   f"{', '.join(_clean(p) for p in sorted({str(d['spath']) for d in exported})[:3])}")
    if via_slot:
        names = [_clean(n) for n in sorted({str(s["slot"]) for s in via_slot})]
        out.append(f"  called INDIRECTLY through {', '.join(names[:3])} by {len(via_slot)} "
                   f"site(s) ({tally(via_slot)}) — invisible to grep:")
        for s in sorted(via_slot, key=lambda s: (s["confidence"] != "EXTRACTED", s["src"]))[:3]:
            out.append(f"    {_clean(str(s['src']).split('::', 1)[-1])}  "
                       f"({_clean(s['spath'])}:{_clean(s['line'], 20)})")
    if other:
        out.append(f"  other dependents: {len(other)} ({tally(other)}) "
                   f"[{', '.join(_clean(r, 40) for r in sorted({str(d['relation']) for d in other}))}]")
    if not (calls or regs or via_slot or other or exported):
        out.append("  no dependents in the map — NOT proof it is unused "
                   "(see `engram blindspots`)")
    ex = sorted(calls, key=lambda d: (not (near and (d["spath"] or "").startswith(near)),
                                      d["confidence"] != "EXTRACTED",
                                      not (d["smeta"] and '"entrypoint": true' in d["smeta"]),
                                      d["src"]))[:MAX_EXAMPLES]
    if ex:
        out.append("  e.g. " + "; ".join(
            f"{_clean(str(d['src']).split('::', 1)[-1])} ({_clean(d['spath'])}:{_clean(d['line'], 20)}"
            f"{', ' + _CONF_WORD[d['confidence']] if d['confidence'] != 'EXTRACTED' else ''})"
            for d in ex))
    target = _q(rows[0]["key"] if len(rows) > 1 else name)
    out.append(f"  full chain with confidence: engram impact {target}   "
               f"| code + links: engram explain {target}")
    return f"{name}\n" + "\n".join(out)


# -- session state -----------------------------------------------------------------

def _state(session: str) -> tuple[Path, dict]:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    path = STATE_DIR / (re.sub(r"[^A-Za-z0-9_.-]", "_", session or "nosession")[:80] + ".json")
    try:
        st = json.loads(path.read_text())
    except (OSError, ValueError):
        st = {}
    return path, st


def _save(path: Path, st: dict) -> None:
    try:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(st))
        tmp.replace(path)
    except OSError:
        pass


def _maybe_refresh(db: Path, root: str, n_files: int, built: float) -> str:
    """Small maps: rebuild in the background when the repo changed. Big maps:
    only say so — a kernel rebuild is never started behind the user's back."""
    try:
        r = subprocess.run(["git", "-C", root, "status", "--porcelain", "-uno"],
                           capture_output=True, text=True, timeout=2)
        dirty = [ln[3:] for ln in r.stdout.splitlines() if ln.strip()]
    except (OSError, subprocess.SubprocessError):
        return ""
    changed = [p for p in dirty if _changed_since(root, built, p)]
    if not changed:
        return ""
    if n_files <= AUTO_REFRESH_MAX_FILES:
        lock = db.parent / ".refresh.lock"
        try:
            if lock.exists() and time.time() - lock.stat().st_mtime < 600:
                return f"(map refresh already running: {len(changed)} changed file(s))"
            lock.write_text(str(os.getpid()))
            subprocess.Popen(
                ["nice", "-n", "10", sys.executable, "-m", "engram", "build", root],
                cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                start_new_session=True,
                env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])})
            return f"(map refreshing in the background: {len(changed)} changed file(s))"
        except OSError:
            return ""
    return (f"(map is older than {len(changed)} changed file(s); facts about them may be "
            f"stale — rebuild with: engram build {shlex.quote(_clean(root))})")


# -- events ------------------------------------------------------------------------

def _emit(event: str, text: str | None) -> dict:
    if not text:
        return {}
    return {"hookSpecificOutput": {"hookEventName": event, "additionalContext": text}}


_READ_TOOLS = {"cat", "head", "tail", "nl", "sed", "less", "more", "bat", "batcat", "view"}


def _strip_wrappers(argv: list[str]) -> list[str]:
    i = 0
    while i < len(argv) and (os.path.basename(argv[i]) in (
            "frostkeep", "frostkeep.py", "run", "--", *_WRAPPERS)
            or re.fullmatch(r"[A-Za-z_]\w*=.*", argv[i])):
        i += 1
    return argv[i:]


def _stage_range(argv: list[str]) -> tuple[str, int, int | None] | None:
    """A pipeline filter stage that keeps a line range: ('sed', A, B),
    ('head', 1, N), ('tail', -N, None). None = the stage hides lines."""
    if not argv:
        return None
    tool, args = os.path.basename(argv[0]), argv[1:]
    joined = " ".join(args)
    if tool == "sed" and "-n" in args:
        m = re.search(r"(\d+)(?:,(\d+))?p", joined)
        if m:
            return ("sed", int(m.group(1)), int(m.group(2) or m.group(1)))
    if tool in ("head", "tail"):
        m = re.search(r"-n\s*(\d+)|-(\d+)\b", joined)
        n = int(next(x for x in m.groups() if x)) if m else 10
        return ("head", 1, n) if tool == "head" else ("tail", -n, None)
    return None


def reads(data: dict) -> list[tuple[str, int, int | None]]:
    """[(file, first_line, last_line-or-None-for-EOF)] the agent displayed.
    Negative first_line = "the last N lines". A pipeline narrows the range
    (`nl -ba f | sed -n 3,4p` shows lines 3-4); any other filter (grep, awk,
    wc) means the lines were NOT displayed, so nothing is recorded."""
    tool = str(data.get("tool_name") or data.get("toolName") or "")
    ti = _tool_input(data)
    if tool == "Read":
        fp = ti.get("file_path") or ti.get("path")
        if not fp:
            return []
        off = int(ti.get("offset") or 1)
        lim = ti.get("limit")
        return [(str(fp), off, off + int(lim) - 1 if lim else None)]
    cmd = _command(ti)
    out: list[tuple[str, int, int | None]] = []
    cur = ""                                   # `cd x && sed -n 1,5p a.c` reads x/a.c
    for part in re.split(r"\|\||&&|[;\n]", cmd or ""):
        try:
            words = shlex.split(part)
        except ValueError:
            words = part.split()
        if words[:1] == ["cd"] and len(words) == 2:
            cur = words[1] if os.path.isabs(words[1]) else os.path.join(cur, words[1])
            continue
        stages = []
        for st in part.split("|"):
            try:
                stages.append(_strip_wrappers(shlex.split(st)))
            except ValueError:
                stages.append(_strip_wrappers(st.split()))
        if not stages or not stages[0]:
            continue
        first = stages[0]
        tool_name = os.path.basename(first[0])
        if tool_name not in _READ_TOOLS:
            continue
        rng = _stage_range(first) if tool_name in ("sed", "head", "tail") else ("cat", 1, None)
        if rng is None:
            continue
        files = [x for x in first[1:] if not x.startswith("-") and os.path.splitext(x)[1]
                 and not re.fullmatch(r"\d+(?:,\d+)?p", x)]
        lo, hi = rng[1], rng[2]
        hidden = False
        for st in stages[1:]:
            r2 = _stage_range(st)
            if r2 is None:
                hidden = True                  # grep / awk / wc: lines not shown
                break
            if lo < 1:                         # a tail window: too fuzzy to narrow
                hidden = True
                break
            if r2[0] == "tail":
                if hi is None:
                    lo, hi = r2[1], None
                else:
                    lo = max(lo, hi + r2[1] + 1)
            else:
                lo, hi = lo + r2[1] - 1, lo + r2[2] - 1 if hi is None else min(hi, lo + r2[2] - 1)
        if not hidden:
            out.extend((f if os.path.isabs(f) or not cur else os.path.join(cur, f), lo, hi)
                       for f in files)
    return out


def _record_reads(data: dict) -> None:
    """Silently note which lines the agent displayed (coverage ledger)."""
    got = reads(data)
    if not got:
        return
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from engram import ledger
    cwd = data.get("cwd")
    session = str(data.get("session_id") or data.get("sessionId") or "")
    tool = str(data.get("tool_name") or "")
    for f, a, b in got:
        db = find_map(os.path.dirname(f) or ".", cwd)
        if db is None:
            continue
        con = _open(db)
        try:
            root = _meta(con, "root") or str(db.parent.parent)
        finally:
            con.close()
        rel = ledger.rel_in_root(f, root, cwd)
        if rel is None or rel.startswith(".engram"):
            continue
        if b is None or a < 1:
            n = len(ledger._lines(os.path.join(root, rel)) or [])
            if not n:
                continue
            a, b = (max(1, n + a + 1), n) if a < 1 else (a, n)
        ledger.record_seen(db, rel, a, b, session, tool)


def post_tool_use(data: dict) -> dict:
    try:
        _record_reads(data)
    except Exception:
        pass                                   # bookkeeping must never cost the answer
    found = searches(data)
    if not found:
        return {}
    cwd = data.get("cwd")
    path, st = _state(str(data.get("session_id") or data.get("sessionId") or ""))
    reported = set(st.get("reported", []))
    if len(reported) >= MAX_REPORTS_PER_SESSION:
        return {}
    blocks: list[str] = []
    header = None
    notes = set(st.get("notes", []))
    for pattern, where in found:
        db, root, built, note = resolve(where, cwd)
        if db is None:
            if note and note[0] not in notes and identifiers(pattern):
                notes.add(note[0])
                blocks.append(note[1])
            continue
        own = find_map(where, cwd) is not None
        con = _open(db)
        try:
            for name in identifiers(pattern):
                if len(blocks) >= MAX_NAMES_PER_CALL:
                    break
                tag = f"{db}::{name}"
                if tag in reported:
                    continue
                block = facts(con, name, root, built, _rel_to(where, cwd, root))
                if block is None:
                    continue
                reported.add(tag)
                blocks.append(block)
                if header is None:
                    n_files = con.execute("SELECT COUNT(*) FROM files").fetchone()[0]
                    fresh = _maybe_refresh(db, root, n_files, built) if own else ""
                    origin = (f"engram map of {_clean(root)}, built" if own else
                              f"engram map of {_clean(_meta(con, 'root'))}, verified "
                              f"identical to this copy ({_clean(root)}) on")
                    try:
                        from engram.freshness import staleness
                        stale = staleness(con)      # "" when the map matches this code
                    except Exception:
                        stale = ""
                    header = (f"[{origin} "
                              f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(built))}"
                              f"{stale}] "
                              f"Your search finds text; the map below also shows links grep "
                              f"cannot (function pointers, ops tables, overrides) and how "
                              f"sure each is. {fresh}").rstrip()
        finally:
            con.close()
    if not blocks:
        return {}
    st["reported"] = sorted(reported)
    st["notes"] = sorted(notes)
    _save(path, st)
    return _emit("PostToolUse", "\n".join(([header] if header else []) + blocks))


def user_prompt_submit(data: dict) -> dict:
    db, root, built, note = resolve(None, data.get("cwd"))
    path, st = _state(str(data.get("session_id") or data.get("sessionId") or ""))
    if db is None:
        # a look-alike copy is worth a word up front; a plain unmapped folder is
        # only mentioned when a code search there actually comes up empty
        notes = set(st.get("notes", []))
        if not note or note[0] == "none" or note[0] in notes:
            return {}
        notes.add(note[0])
        st["notes"] = sorted(notes)
        _save(path, st)
        return _emit("UserPromptSubmit", note[1])
    if st.get("announced") == f"{db}|{root}":
        return {}
    st["announced"] = f"{db}|{root}"
    _save(path, st)
    copy = "" if Path(db).resolve().parent.parent == Path(root).resolve() else \
        " — a map of another copy, verified identical file by file"
    try:
        from engram.project.audit import waiting_hint
        audit_line = waiting_hint(Path(db)) if not copy else None
    except Exception:
        audit_line = None
    if audit_line:
        # work is waiting: say that, not the tour of the commands
        return _emit("UserPromptSubmit", "[engram] " + audit_line)
    return _emit("UserPromptSubmit", (
        f"[engram] This repo has a code map ({_clean(root)}, built "
        f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(built))}{copy}). Before concluding who "
        f"calls / depends on something, check it: `engram impact NAME` (dependents incl. "
        f"function pointers and ops tables, each link labelled certain/likely/ambiguous), "
        f"`engram explain NAME`, `engram blindspots` (what the map cannot see). "
        f"To cover an area thoroughly: `engram coverage PATH` lists what you have not "
        f"examined yet (most important first); ask your own questions about each part and "
        f"record them with `engram ledger add --about NAME --question .. --answer .. "
        f"--evidence FILE:LINE [--claim 'A -> B']` (or --open) — the evidence is checked "
        f"and the record survives context compaction. To audit a folder without skipping "
        f"anything: `engram audit start PATH`, then `engram audit next` hands out one task "
        f"at a time and `engram audit report` is the result. Run these from inside the repo."))


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    event = argv[0] if argv else ""
    try:
        raw = sys.stdin.read()
        if (STATE_DIR / "debug").exists():          # opt-in: `touch ~/.cache/engram-hook/debug`
            with open(STATE_DIR / "debug.log", "a") as fh:
                fh.write(f"{event} {raw[:4000]}\n")
        data = json.loads(raw or "{}")
        if not isinstance(data, dict):
            data = {}
        if event == "post-tool-use":
            out = post_tool_use(data)
        elif event == "user-prompt-submit":
            out = user_prompt_submit(data)
        else:
            out = {}
    except Exception:                       # a hook must never break the agent
        out = {}
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
