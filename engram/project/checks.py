"""Check queue: one rule becomes one check per place that could break it.

An agent that states a rule usually tests it on two or three places and
moves on. The place that breaks the rule is the one it did not open. Here the
map does the listing, so nothing is skipped silently:

  assume     a rule every caller of a function must keep
             ("len is never larger than the buffer")
             -> one check per call site: every line of every function that
                calls it, including calls through an ops table / interface
                slot, lines that hand it out as a callback, and "anyone
                outside this code" when it is an entry point
  invariant  a rule about one or more Solidity state variables
             ("totalShares equals the sum of balances": name BOTH)
             -> one check per function that writes any of them, including writes
                through storage pointers and library calls, plus the code
                that can write ANY slot (delegatecall, raw sstore)

Each check is shown with its source and closed with a verdict:

  holds     with a note and a file:line inside the checked function
  violated  same; it opens a hypothesis (a `conflict` gap) to prove or refute
  unclear   with a note saying what is missing; it stays on the list

Nothing here knows whether a verdict is TRUE. What it guarantees is
narrower: every listed place was put in front of the agent, every verdict
points at lines of that place, and a verdict is thrown away when the code
it was about changes. The rule itself counts as validated only while every
one of its checks holds.

Stored in .engram/ledger.db next to the claims (it survives map rebuilds).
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
from ..scan import scan, sha256_file
from .evidence import capture_evidence
from .model import _event, _insert_evidence, _insert_gap, _open

MODES = {"callers": "assumption", "writers": "invariant"}
VERDICTS = ("holds", "violated", "unclear")
_SETTLED = ("holds", "violated", "unclear")
_CALLABLE = ledger.CALLABLE_KINDS + ("macro",)
# checks that show code and take evidence inside it (for slot / unlisted: the subject)
_RANGED = ("caller", "writer", "raw", "outside", "slot", "unlisted")
# languages whose call links are resolved, not matched by name
_EXACT_FIDELITY = ("ast", "dedicated")
_RAW_STORAGE_RE = re.compile(r"\bdelegatecall\b|\bcallcode\b|\bsstore\s*\(")
_EXCERPT_LINES = 140
_WINDOW = 14

_SCHEMA = """
CREATE TABLE IF NOT EXISTS model_check_sets (
  claim_id TEXT PRIMARY KEY REFERENCES model_claims(id) ON DELETE CASCADE,
  mode TEXT NOT NULL, subject_key TEXT NOT NULL, subjects TEXT NOT NULL,
  subject_hash TEXT, created_at REAL NOT NULL, synced_at REAL NOT NULL,
  synced_build TEXT, text_limit INTEGER);
CREATE TABLE IF NOT EXISTS model_checks (
  id TEXT PRIMARY KEY,
  claim_id TEXT NOT NULL REFERENCES model_check_sets(claim_id) ON DELETE CASCADE,
  site_kind TEXT NOT NULL, site_key TEXT NOT NULL, site_in TEXT,
  site_file TEXT, site_start INTEGER, site_end INTEGER, site_hash TEXT,
  detail TEXT NOT NULL, status TEXT NOT NULL, note TEXT, reopened TEXT, gap_id TEXT,
  served_at REAL, opened_at REAL NOT NULL, updated_at REAL NOT NULL, resolved_at REAL,
  UNIQUE(claim_id, site_kind, site_key));
CREATE INDEX IF NOT EXISTS idx_model_checks_claim ON model_checks(claim_id);
CREATE TABLE IF NOT EXISTS model_check_text (
  claim_id TEXT PRIMARY KEY REFERENCES model_check_sets(claim_id) ON DELETE CASCADE,
  stamp TEXT NOT NULL, uses TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS model_check_state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS model_check_evidence (
  check_id TEXT NOT NULL REFERENCES model_checks(id) ON DELETE CASCADE,
  evidence_id TEXT NOT NULL REFERENCES model_evidence(id) ON DELETE CASCADE,
  PRIMARY KEY(check_id, evidence_id));
"""


def _copen(map_db: Path):
    con = _open(Path(map_db))
    con.executescript(_SCHEMA)
    con.execute("PRAGMA foreign_keys=ON")
    return con


def has_checks(con) -> bool:
    return con.execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                       "AND name='model_check_sets'").fetchone() is not None


def checked_claims(con) -> set[str]:
    """Claims whose status is derived from their checks (never staled by a
    plain evidence refresh)."""
    if not has_checks(con):
        return set()
    return {r[0] for r in con.execute("SELECT claim_id FROM model_check_sets")}


# -- reading the map -----------------------------------------------------------------

def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def _meta(raw) -> dict:
    try:
        return json.loads(raw) if raw else {}
    except (ValueError, TypeError):
        return {}


def _node(mcon, key: str):
    return mcon.execute(
        "SELECT n.id, n.key, n.name, n.kind, n.line_start, n.line_end, n.signature, n.meta, "
        "f.path, f.lang, f.sha256 FROM nodes n LEFT JOIN files f ON f.id=n.file_id "
        "WHERE n.key=?", (key,)).fetchone()


_HASH_COMMENT_EXTS = (".py", ".pyi", ".rb", ".sh", ".bash", ".pl", ".vy", ".r", ".jl",
                      ".yaml", ".yml", ".toml", ".mk", ".cmake", ".tcl", ".ex", ".exs")
_NO_SLASH_COMMENT_EXTS = _HASH_COMMENT_EXTS + (".lua", ".sql", ".hs", ".ml", ".lisp", ".clj",
                                               ".erl", ".md", ".rst", ".txt")


def _mask_code(text: str, ext: str, strings: bool = True) -> str:
    """Blank comments and the inside of string literals, keeping every
    newline. Deliberately small: `//` and `/* */` for C-like languages, `#`
    for script languages, quotes that close on the same line (Python triple
    quotes may span lines). A quote it cannot pair is left alone."""
    hash_comments = ext in _HASH_COMMENT_EXTS
    slash_comments = ext not in _NO_SLASH_COMMENT_EXTS
    single_quotes = ext not in (".rs",)          # 'a is a lifetime there
    if ext in (".sh", ".bash"):
        strings = False                           # "$(get_val $IP)" runs get_val
    out = list(text)
    i, n = 0, len(text)

    def blank(lo: int, hi: int) -> None:
        for k in range(lo, min(hi, n)):
            if out[k] != "\n":
                out[k] = " "

    while i < n:
        ch = text[i]
        two = text[i:i + 2]
        if slash_comments and two == "//":
            j = text.find("\n", i)
            j = n if j < 0 else j
            blank(i, j)
            i = j
        elif slash_comments and two == "/*":
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            blank(i, j)
            i = j
        elif hash_comments and ch == "#":
            j = text.find("\n", i)
            j = n if j < 0 else j
            blank(i, j)
            i = j
        elif ext in (".py", ".pyi") and text[i:i + 3] in ('"""', "'''"):
            j = text.find(text[i:i + 3], i + 3)
            j = n if j < 0 else j + 3
            if strings and not (i > 0 and text[i - 1] in "fF"):   # f"""{call()}""": code
                blank(i + 3, j - 3)
            i = j
        elif (ch == '"' or (ch == "'" and single_quotes)) and ext in (".py", ".pyi") \
                and i > 0 and text[i - 1] in "fF" and (i < 2 or not text[i - 2].isalnum()
                                                        or text[i - 2] in "rRbB"):
            j = i + 1                             # f"...{obj.call(x)}...": code inside
            while j < n and text[j] != "\n" and text[j] != ch:
                j += 2 if text[j] == "\\" else 1
            i = j + 1
        elif ch == '"' or (ch == "'" and single_quotes):
            j = i + 1
            while j < n and text[j] != "\n" and text[j] != ch:
                j += 2 if text[j] == "\\" else 1
            if j < n and text[j] == ch:
                if strings:
                    blank(i + 1, j)
                i = j + 1
            else:
                i += 1                            # unpaired: not a string we understand
        else:
            i += 1
    return "".join(out)


class _Source:
    """File text and map freshness, read once per call."""

    def __init__(self, mcon, root: str):
        self.mcon, self.root = mcon, root
        self._lines: dict[str, list[str] | None] = {}
        self._code: dict[str, list[str] | None] = {}
        self._changed: set[str] | None = None

    def lines(self, rel: str) -> list[str] | None:
        if rel not in self._lines:
            self._lines[rel] = ledger._lines(os.path.join(self.root, rel))
        return self._lines[rel]

    def code_lines(self, rel: str) -> list[str] | None:
        """The file with comments and string contents blanked (same line
        numbers): a name inside a comment is not a use of it."""
        if rel not in self._code:
            lines = self.lines(rel)
            self._code[rel] = None if lines is None else _mask_code(
                "\n".join(lines), os.path.splitext(rel)[1].lower()).split("\n")
        return self._code[rel]

    def essence(self, rel: str | None, start: int | None, end: int | None) -> str | None:
        """Lines start..end as they matter to a verdict: comments gone, blank
        lines gone, indentation gone. String literals stay (a format string
        is code)."""
        if not rel or not start:
            return None
        cache = self.__dict__.setdefault("_nocomment", {})
        if rel not in cache:
            lines = self.lines(rel)
            cache[rel] = None if lines is None else _mask_code(
                "\n".join(lines), os.path.splitext(rel)[1].lower(), strings=False).split("\n")
        lines = cache[rel]
        if lines is None:
            return None
        keep_indent = rel.endswith((".py", ".pyi", ".vy", ".yaml", ".yml"))
        return "\n".join((t.rstrip().expandtabs(8) if keep_indent else t.strip())
                         for t in lines[start - 1:(end or start)] if t.strip())

    def body(self, rel: str | None, start: int | None, end: int | None) -> str | None:
        if not rel or not start:
            return None
        lines = self.lines(rel)
        if lines is None:
            return None
        return "\n".join(lines[start - 1:(end or start)])

    def changed(self) -> set[str]:
        """Files added, removed or edited since the map was built. ANY of them
        can hold a caller or a writer the map does not know yet, so the whole
        list is only as good as this set is empty."""
        if self._changed is None:
            stored = {r["path"]: (r["sha256"], r["size"], r["mtime"]) for r in
                      self.mcon.execute("SELECT path, sha256, size, mtime FROM files "
                                        "WHERE kind='code'")}
            try:
                # a notes file written next to the code is not a caller
                current = {f.rel: f for f in scan(Path(self.root)).files if f.kind == "code"}
            except (OSError, ValueError):
                self._changed = set(stored)
                return self._changed
            changed = set(stored) ^ set(current)
            for rel, f in current.items():
                old = stored.get(rel)
                if old is None or (f.size == old[1] and f.mtime == old[2]):
                    continue
                try:
                    if sha256_file(f.path) != old[0]:
                        changed.add(rel)
                except OSError:
                    changed.add(rel)
            self._changed = changed
        return self._changed

    def outside(self) -> list[tuple[str, int, int]]:
        if "_outside" not in self.__dict__:
            self._outside = _outside_listing(self.mcon, self.root)
        return self._outside

    def stamp(self) -> str:
        """Identifies what the checks were last computed from: the map build
        and the state of every file outside the mapped code."""
        build = self.mcon.execute("SELECT value FROM meta WHERE key='last_build'").fetchone()
        digest = _sha(json.dumps(self.outside()))[:16]
        return f"{build[0] if build else None}|{digest}"

    def fresh(self, rel: str | None) -> bool:
        """Does the file on disk still match what the map was built from?"""
        return not rel or rel not in self.changed()


def _subject(mcon, mode: str, about: str):
    rows = ledger.resolve(mcon, about)
    want = _CALLABLE if mode == "callers" else ("state_var",)
    cands = [r for r in rows if r["kind"] in want]
    if not cands:
        if rows:
            kinds = ", ".join(sorted({r["kind"] for r in rows}))
            if mode == "writers":
                raise ValueError(
                    f"{about!r} is a {kinds}, not a Solidity state variable: the map only "
                    "knows the writers of Solidity state variables. For a rule the callers "
                    "of a function must keep, use `assume`.")
            raise ValueError(f"{about!r} is a {kinds}, not a function: `assume` needs the "
                             "function whose callers must keep the rule")
        raise ValueError(f"{about!r} is not a name in the map (try the full key "
                         "`path/file::Name`, or `engram explain`)")
    if len(cands) > 1 and mode == "callers":
        ids = [r["id"] for r in cands]
        q = ",".join("?" * len(ids))
        protos = {r[0] for r in mcon.execute(
            f"SELECT src FROM edges WHERE relation='decl_of' AND src IN ({q}) "
            f"AND dst IN ({q})", ids + ids)}
        cands = [r for r in cands if r["id"] not in protos] or cands
    if len(cands) > 1 and mode == "callers":
        # prototypes the linker could not tie to the definition
        # (`void log(...) ATTRIB_PRINTF(2,3);`): one definition + declarations
        full = [_node(mcon, r["key"]) for r in cands]
        defs = [n for n in full if not _meta(n["meta"]).get("declaration")
                and n["kind"] != "macro"]         # `#else #define f() 1`: a stub of f
        if len(defs) == 1 and all(
                os.path.splitext(n["path"] or "")[1].lower() in _C_EXTS for n in full):
            cands = [r for r in cands if r["key"] == defs[0]["key"]]
    if len(cands) > 1 and mode == "callers":
        full = [_node(mcon, r["key"]) for r in cands]
        if len({n["path"] for n in full}) == 1 and all(
                n["kind"] == "function" for n in full) \
                and os.path.splitext(full[0]["path"] or "")[1].lower() in _C_EXTS:
            # `#ifdef` bodies of one function in one file: the first stands for all
            first = min(full, key=lambda n: n["line_start"] or 0)
            cands = [r for r in cands if r["key"] == first["key"]]
    if len(cands) > 1:
        raise ValueError(f"{about!r} names {len(cands)} things; say which by its full key: "
                         + ", ".join(sorted(r["key"] for r in cands)[:12]))
    if mode == "callers":
        # a prototype with one definition IS that function: one rule, not two
        defs = mcon.execute(
            "SELECT n.key FROM edges e JOIN nodes n ON n.id=e.dst WHERE e.src=? "
            "AND e.relation='decl_of'", (cands[0]["id"],)).fetchall()
        if len(defs) == 1:
            return _node(mcon, defs[0]["key"])
    return _node(mcon, cands[0]["key"])


def _targets(mcon, sid: int) -> list[int]:
    """The subject, its prototypes / definitions, and the macros that expand
    to it: a call to any of these is a call to the subject."""
    ids = {sid}
    for r in mcon.execute("SELECT src, dst FROM edges WHERE relation='decl_of' "
                          "AND (src=? OR dst=?)", (sid, sid)):
        ids.update((r["src"], r["dst"]))
    me = mcon.execute("SELECT n.name, n.kind, n.meta, n.file_id, f.path FROM nodes n "
                      "LEFT JOIN files f ON f.id=n.file_id WHERE n.id=?", (sid,)).fetchone()
    c_family = me is not None and os.path.splitext(me["path"] or "")[1].lower() in _C_EXTS
    if c_family and not _meta(me["meta"]).get("declaration"):
        same = mcon.execute("SELECT id, meta FROM nodes WHERE name=? AND kind=?",
                            (me["name"], me["kind"])).fetchall()
        if sum(1 for r in same if not _meta(r["meta"]).get("declaration")) == 1:
            # the only definition of that name: every declaration of the name
            # is its prototype, linked or not, and a macro of the same name is
            # its stand-in under another build configuration
            ids.update(r["id"] for r in same if _meta(r["meta"]).get("declaration"))
            if me["kind"] != "macro":
                ids.update(r[0] for r in mcon.execute(
                    "SELECT id FROM nodes WHERE name=? AND kind='macro'", (me["name"],)))
    if c_family and me["kind"] == "function":
        # `#ifdef A static f() {..} #else static f() {..} #endif`: two bodies
        # of one function, in one file
        ids.update(r["id"] for r in mcon.execute(
            "SELECT id FROM nodes WHERE name=? AND kind='function' AND file_id=?",
            (me["name"], me["file_id"])))
    frontier = set(ids)
    for _ in range(16):
        q = ",".join("?" * len(frontier))
        new = {r[0] for r in mcon.execute(
            f"SELECT src FROM edges WHERE relation='expands' AND dst IN ({q})",
            sorted(frontier))} - ids
        if not new:
            break
        ids |= new
        frontier = new
    return sorted(ids)


_CONF_RANK = {"OBSERVED": 0, "EXTRACTED": 1, "INFERRED": 2, "AMBIGUOUS": 3}
_CONF_WORD = {"OBSERVED": "seen at runtime", "EXTRACTED": "certain", "INFERRED": "likely",
              "AMBIGUOUS": "one of several candidates"}


def _weakest(*confs: str) -> str:
    return max(confs, key=lambda c: _CONF_RANK.get(c, 4))


def _use_lines(src: _Source, rel: str | None, start: int | None, end: int | None,
               names, fallback: int | None, members: bool = True,
               top_level_of=None) -> list[int]:
    """Lines of a function that use any of the names, comments and strings
    not counted. `names`: a list, or {name: only where `(` follows}.
    members=False (C): `p->name` is a field, not a use. top_level_of=map
    connection (a module-level caller): only lines outside every function,
    and no import lines. Never empty when the map says the function uses it."""
    if not isinstance(names, dict):
        names = {n: False for n in names}
    names = {n: flag for n, flag in names.items() if n}
    out: list[int] = []
    if rel and start and names:
        rx = _name_rx(names)
        inner: list[tuple[int, int]] = []
        if top_level_of is not None:
            inner = [(r["line_start"], r["line_end"] or r["line_start"])
                     for r in top_level_of.execute(
                         "SELECT n.line_start, n.line_end FROM nodes n JOIN files f "
                         "ON f.id=n.file_id WHERE f.path=? AND n.kind IN "
                         f"({','.join('?' * len(_CALLABLE))})", (rel, *_CALLABLE))]
        imports = _import_lines(src.code_lines(rel) or [], os.path.splitext(rel)[1].lower()) \
            if top_level_of is not None else set()
        for lines in (src.code_lines(rel), src.lines(rel)):
            if lines:
                out = [i for i in range(start, min(end or start, len(lines)) + 1)
                       if rx.search(lines[i - 1])
                       and (members or not _member_only(lines[i - 1], rx))
                       and not (top_level_of is not None and (
                           i in imports or any(lo <= i <= hi for lo, hi in inner)))]
            if out:
                break
    if not out and fallback:
        out = [fallback]
    return out


def _site(kind: str, key: str, node, how: list[dict], lines: list[int], question: str,
          entry: bool = False) -> dict:
    return {"kind": kind, "key": key, "in": node["key"] if node is not None else None,
            "file": node["path"] if node is not None else None,
            "start": node["line_start"] if node is not None else None,
            "end": (node["line_end"] or node["line_start"]) if node is not None else None,
            "how": how, "lines": lines, "question": question, "entry": entry}


_TEXT_SITE_CAP = 200
_ENCLOSING_KINDS = _CALLABLE + ("variable", "constant", "state_var")
_C_EXTS = (".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh", ".m", ".mm")
_PLAIN_C_EXTS = (".c", ".h")
_SKIP_DIRS = {".git", ".engram", "node_modules", ".hg", ".svn", "__pycache__", ".venv",
              "venv", ".tox", ".mypy_cache", ".pytest_cache"}
_UNMAPPED_MAX_BYTES = 64 * 1024 * 1024
_DOC_EXTS = (".md", ".rst", ".txt", ".html", ".htm", ".adoc", ".tex", ".po", ".pot", ".1",
             ".3", ".5", ".8", ".log", ".out")
# compiler output of contract toolchains: ABI and build-info JSON name every
# function and call none
_ARTIFACT_DIRS = {"foundry-out", "out", "artifacts", "cache", "broadcast", "typechain",
                  "typechain-types", "build-info"}
_DOC_STEMS = {"readme", "changes", "changelog", "license", "licence", "news", "authors",
              "copying", "todo", "history", "notice", "contributing"}
_IMPORT_RES = {
    ".py": r"\s*(?:from\s+\S+\s+import\b|import\b)", ".pyi": r"\s*(?:from\s+\S+\s+import\b|import\b)",
    ".sol": r"\s*(?:import\b|using\b|pragma\b)",
    ".rs": r"\s*(?:pub\s+)?use\b",
    **{e: r"\s*#\s*(?:include|import)\b" for e in _C_EXTS},
    **{e: r"\s*(?:import\b|export\b.*\bfrom\b)" for e in (".js", ".jsx", ".ts", ".tsx", ".mjs")},
    **{e: r"\s*import\b" for e in (".go", ".java", ".kt", ".scala", ".swift")},
}


def _import_lines(code: list[str], ext: str) -> set[int]:
    """Line numbers that only import. Per language: `require(x > 0)` is an
    import in no language this tool reads, and a Solidity call sits there.
    A multi-line `from x import (` / `import {` block counts to its close."""
    pattern = _IMPORT_RES.get(ext)
    if not pattern:
        return set()
    rx = re.compile(pattern)
    out: set[int] = set()
    depth = 0
    for i, line in enumerate(code, 1):
        if depth > 0 or rx.match(line):
            if ext not in _C_EXTS:
                depth += line.count("(") + line.count("{") - line.count(")") - line.count("}")
                depth = max(depth, 0)
            out.add(i)
    return out


def _doc_like(rel: str) -> bool:
    base = rel.rsplit("/", 1)[-1].lower()
    stem, dot, ext = base.rpartition(".")
    if ext == "json" and set(rel.lower().split("/")[:-1]) & _ARTIFACT_DIRS:
        return True
    return ("." + ext if dot else "") in _DOC_EXTS or (stem or base) in _DOC_STEMS \
        or base in _DOC_STEMS


_FAMILIES = [_C_EXTS, (".py", ".pyi"), (".sol",), (".vy",), (".js", ".jsx", ".ts", ".tsx", ".mjs"),
             (".rs",), (".go",), (".java", ".kt", ".scala"), (".lua",), (".rb",), (".sh", ".bash")]


def _family(ext: str) -> str:
    for group in _FAMILIES:
        if ext in group:
            return group[0]
    return ext


def _name_rx(names: dict) -> re.Pattern:
    """names: {name: how it must be followed}. False: anywhere. True: only
    where `(` follows (a function-like macro `next(ls)`; the word `next`
    alone is some variable). "ctor": where `(` or `{` follows (`Token(x)`,
    `new Token{salt: s}(x)`)."""
    after = {False: "", True: r"(?=\s*\()", "ctor": r"(?=\s*[({])"}
    return re.compile("|".join(
        rf"(?<![\w$]){re.escape(n)}(?![\w$])" + after[flag]
        for n, flag in sorted(names.items())))


def _member_only(line: str, rx: re.Pattern) -> bool:
    """C: every use of the name on this line is a struct member (`p->next`,
    `s.next`): that is a field, not the function."""
    hits = list(rx.finditer(line))
    return bool(hits) and all(
        line[:m.start()].rstrip().endswith(("->", ".")) for m in hits)


def _outside_listing(mcon, root: str) -> list[tuple[str, int, int]]:
    """(path, size, mtime) of every file of the tree that is not mapped
    CODE: an unsupported type (`entry.S`, `table.def`), an ignored path
    (.engramignore, .gitignore: generated code lives there), a file too large
    to map, and mapped documents / configuration (`setup.cfg` names entry
    points). Walked from disk, never from git: an ignored file runs too."""
    mapped_code = {r[0] for r in mcon.execute("SELECT path FROM files WHERE kind='code'")}
    out = []
    for base, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
        for f in sorted(files):
            path = os.path.join(base, f)
            rel = os.path.relpath(path, root).replace(os.sep, "/")
            if rel in mapped_code or os.path.islink(path):
                continue
            try:
                st = os.stat(path)
            except OSError:
                continue
            out.append((rel, st.st_size, st.st_mtime_ns))
    return out


def _text_uses(mcon, src: _Source, names: dict, alias_of: list[str]) -> dict:
    """Every line that spells one of the names.
    -> {"mapped": [[file, line], ...]  code of mapped source files, comments
                                       and strings blanked, import lines
                                       dropped; a name the file imports under
                                       an alias (`import {f as g}`) counts
                                       under that alias in that file
        "outside": [[file, [lines]], ...]  every other file of the tree}"""
    rx = _name_rx(names)
    needles = [n.encode() for n in names]
    alias_rx = re.compile(r"(?<![\w$])(" + "|".join(re.escape(n) for n in alias_of)
                          + r")\s+as\s+([A-Za-z_$][\w$]*)")
    mapped: list[list] = []
    paths = [r["path"] for r in mcon.execute(
        "SELECT path FROM files WHERE kind='code' ORDER BY path").fetchall()]
    # `pkg/__init__.py: from .core import Vault as Safe` renames it for everyone
    reexported: dict = {}
    for rel in paths:
        if rel.rsplit("/", 1)[-1] in ("__init__.py", "index.js", "index.ts", "mod.rs"):
            for line in src.code_lines(rel) or []:
                for m in alias_rx.finditer(line):
                    reexported[m.group(2)] = names.get(m.group(1), False)
    if reexported:
        needles += [a.encode() for a in reexported]
    for r in [{"path": p} for p in paths]:
        try:
            with open(os.path.join(src.root, r["path"]), "rb") as fh:
                raw = fh.read()
        except OSError:
            continue
        if not any(n in raw for n in needles):
            continue
        code = src.code_lines(r["path"]) or []
        ext = os.path.splitext(r["path"])[1].lower()
        imports = _import_lines(code, ext)
        file_rx = rx
        aliases = {m.group(2): names.get(m.group(1), False)
                   for i in imports for m in alias_rx.finditer(code[i - 1])}
        aliases.update(reexported)
        for known in alias_of:
            aliases.pop(known, None)
        if aliases:
            file_rx = _name_rx({**names, **aliases})
        for i, line in enumerate(code, 1):
            if i not in imports and file_rx.search(line):
                mapped.append([r["path"], i])
    outside: list[list] = []
    for rel, size, _mtime in src.outside():
        if size > _UNMAPPED_MAX_BYTES:
            continue
        try:
            with open(os.path.join(src.root, rel), "rb") as fh:
                raw = fh.read()
        except OSError:
            continue
        if b"\0" in raw[:8192] or not any(n in raw for n in needles):
            continue
        lines = [i for i, line in enumerate(raw.decode("utf-8", "replace").split("\n"), 1)
                 if rx.search(line)]
        if lines:
            outside.append([rel, lines[:400]])
    return {"mapped": mapped, "outside": outside}


def _cached_text_uses(con, mcon, src: _Source, claim_id: str | None, names: dict,
                      alias_of: list[str]) -> dict:
    """The text search reads every file of the tree: once per rule, per
    build, and per state of the files outside the map."""
    stamp = json.dumps([src.stamp(), sorted((n, str(f)) for n, f in names.items())])
    row = (con.execute("SELECT stamp, uses FROM model_check_text WHERE claim_id=?",
                       (claim_id,)).fetchone() if con is not None and claim_id else None)
    if row is not None and row["stamp"] == stamp:
        return json.loads(row["uses"])
    uses = _text_uses(mcon, src, names, alias_of)
    if con is not None and claim_id:
        con.execute("INSERT INTO model_check_text(claim_id, stamp, uses) VALUES(?,?,?) "
                    "ON CONFLICT(claim_id) DO UPDATE SET stamp=excluded.stamp, "
                    "uses=excluded.uses", (claim_id, stamp, json.dumps(uses)))
    return uses


_DEFINE_RE = re.compile(r"\s*#\s*define\s+([A-Za-z_]\w*)(\()?")


def _define_at(lines: list[str], line: int) -> tuple[str, bool] | None:
    """(macro name, takes arguments) when `line` is part of a `#define`
    (its first line or a line it continues onto), else None."""
    i = line
    while i > 1 and i - 2 < len(lines) and lines[i - 2].rstrip().endswith("\\"):
        i -= 1
    m = _DEFINE_RE.match(lines[i - 1]) if 0 < i <= len(lines) else None
    return (m.group(1), bool(m.group(2))) if m else None


def _macro_is_function_like(src: _Source, row) -> bool:
    lines = src.lines(row["path"]) if row["path"] else None
    if not lines or not row["line_start"] or row["line_start"] > len(lines):
        return True
    return bool(re.search(rf"define\s+{re.escape(row['name'])}\(", lines[row["line_start"] - 1]))


_CTOR_NAMES = ("__init__", "__new__", "constructor")
_IMPLICIT_DUNDERS = {
    "__call__": "obj(...)", "__getitem__": "obj[k]", "__setitem__": "obj[k] = v",
    "__delitem__": "del obj[k]", "__len__": "len(obj)", "__iter__": "for x in obj",
    "__next__": "next(obj)", "__enter__": "with obj:", "__exit__": "with obj:",
    "__contains__": "x in obj", "__getattr__": "obj.name", "__setattr__": "obj.name = v",
    "__eq__": "==", "__lt__": "<", "__add__": "+", "__hash__": "hash(obj)",
    "__bool__": "if obj:", "__str__": "str(obj)", "__repr__": "repr(obj)",
    "__del__": "garbage collection", "__get__": "attribute access", "__set__": "assignment",
}


def _sol_lineage(mcon, src: _Source, contract_key: str) -> tuple[set[str], bool]:
    """(the contract and every contract it inherits from, is that list
    complete). Incomplete when a base named in a header has no link in the
    map: then nothing can be ruled out for that contract."""
    cache = src.__dict__.setdefault("_lineage", {})
    if contract_key not in cache:
        seen, todo, complete = {contract_key}, [contract_key], True
        while todo:
            node = mcon.execute("SELECT id, signature FROM nodes WHERE key=?",
                                (todo.pop(),)).fetchone()
            if node is None:
                complete = False
                continue
            bases = [r["key"] for r in mcon.execute(
                "SELECT n.key FROM edges e JOIN nodes n ON n.id=e.dst WHERE e.src=? "
                "AND e.relation='inherits'", (node["id"],))]
            m = re.search(r"\bis\b([^{]*)", node["signature"] or "")
            if m:
                named = [x for x in re.split(r",", re.sub(r"\([^()]*\)", "", m.group(1)))
                         if x.strip()]
                if len(named) != len(bases) or len(node["signature"] or "") >= 179:
                    complete = False              # a base the map could not resolve
            for k in bases:
                if k not in seen:
                    seen.add(k)
                    todo.append(k)
        cache[contract_key] = (seen, complete)
    return cache[contract_key]


def _caller_sites(mcon, src: _Source, subject, con=None, claim_id: str | None = None,
                  text_limit: int | None = None) -> list[dict]:
    name = subject["name"]
    targets = _targets(mcon, subject["id"])
    q = ",".join("?" * len(targets))
    target_rows = {r["id"]: r for r in mcon.execute(
        f"SELECT n.id, n.key, n.name, n.kind, n.line_start, n.line_end, n.meta, f.path "
        f"FROM nodes n LEFT JOIN files f ON f.id=n.file_id WHERE n.id IN ({q})", targets)}
    subject_ext = os.path.splitext(subject["path"] or "")[1].lower()
    subject_meta = _meta(subject["meta"])
    qual = subject["key"].split("::")[-1]
    holder_key = subject["key"].rsplit(".", 1)[0] if "." in qual else None
    holder_name = qual.rsplit(".", 1)[0].split(".")[-1] if "." in qual else None
    # what to look for in the text: the subject's name anywhere; a macro that
    # expands to it only as a call when the macro takes arguments; a
    # constructor by the name of its class
    names: dict = {name: False}
    is_ctor = (subject["kind"] == "constructor" or name in _CTOR_NAMES) and bool(holder_name)
    ctor_names: list[str] = []
    if is_ctor:
        names = {holder_name: False}              # calls AND `K = Vault`: filtered below
        ctor_names.append(holder_name)
        if name != "constructor":
            names[name] = False                   # `super().__init__(...)`: filtered below
        holder = mcon.execute("SELECT id FROM nodes WHERE key=?", (holder_key,)).fetchone()
        seen_cls, todo = set(), [holder["id"]] if holder else []
        while todo:                               # `class Vault2(Vault): pass`
            for c in mcon.execute(
                    "SELECT n.id, n.key, n.name FROM edges e JOIN nodes n ON n.id=e.src "
                    "WHERE e.dst=? AND e.relation='inherits'", (todo.pop(),)).fetchall():
                if c["id"] in seen_cls:
                    continue
                seen_cls.add(c["id"])
                own = mcon.execute("SELECT 1 FROM nodes WHERE key IN (?,?,?)",
                                   tuple(f"{c['key']}.{x}" for x in _CTOR_NAMES)).fetchone()
                if own is None:
                    names[c["name"]] = False
                    ctor_names.append(c["name"])
                    todo.append(c["id"])
    for r in target_rows.values():
        if r["kind"] == "macro" and r["name"] != name:
            names[r["name"]] = _macro_is_function_like(src, r)
    plain_c = subject_ext in _PLAIN_C_EXTS
    found: dict[str, dict] = {}

    def add(row, relation: str, confidence: str, via: str | None, extra: list[str],
            line: int | None, through: str | None = None) -> None:
        site = found.get(row["key"])
        if site is None:
            node = _node(mcon, row["key"])
            site = found[row["key"]] = _site(
                "caller", row["key"], node, [], [], "",
                entry=bool(_meta(node["meta"]).get("entrypoint")))
            site["_names"] = {n: ("ctor" if n in ctor_names else f) for n, f in names.items()}
            site["_fallback"], site["through"] = line, []
            site["_kind"] = node["kind"]
        site["how"].append({"relation": relation, "confidence": confidence, "via": via})
        for n in extra:
            site["_names"].setdefault(n, False)   # the slot's field name
        if through and through not in site["through"]:
            site["through"].append(through)

    slots = mcon.execute(
        "SELECT e.confidence, n.id, n.key, n.name, n.meta FROM edges e "
        f"JOIN nodes n ON n.id=e.src WHERE e.dst IN ({q}) AND e.relation='may_call' "
        "AND n.kind='slot' ORDER BY n.key", targets).fetchall()
    for r in mcon.execute(
            "SELECT e.relation, e.confidence, e.line, n.key, n.kind, n.name, n.line_start, "
            "n.line_end, f.path, d.name target, d.key target_key, d.kind target_kind "
            f"FROM edges e JOIN nodes n ON n.id=e.src JOIN nodes d ON d.id=e.dst "
            "LEFT JOIN files f ON f.id=n.file_id "
            f"WHERE e.dst IN ({q}) "
            "AND e.relation IN ('calls','guarded_by','registers') ORDER BY n.key",
            targets).fetchall():
        if r["kind"] == "slot" or not r["path"]:
            continue
        # A table that stores the pointer is listed too, even when the code
        # that calls through its slot is: the map can file an entry under the
        # wrong field, and then the slot's callers are the wrong ones.
        add(r, r["relation"], r["confidence"], None, [], r["line"],
            through=r["target_key"] if r["target_kind"] == "macro" else None)

    sites: list[dict] = []
    for s in slots:
        field = _meta(s["meta"]).get("field") or s["name"].rsplit(".", 1)[-1]
        callers = mcon.execute(
            "SELECT e.confidence, e.line, n.key FROM edges e JOIN nodes n ON n.id=e.src "
            "WHERE e.dst=? AND e.relation='calls_slot' ORDER BY n.key", (s["id"],)).fetchall()
        for c in callers:
            add(c, "calls_slot", _weakest(c["confidence"], s["confidence"]), s["name"],
                [field], c["line"])
        if not callers:
            sites.append(_site(
                "slot", s["key"], subject,
                [{"relation": "may_call", "confidence": s["confidence"], "via": s["name"]}],
                [subject["line_start"]],
                f"{name} can be reached through {s['name']}, but the map shows no code "
                f"that calls through it. Find what calls {s['name']} (another module, "
                "generated code, a framework) and check the rule there."))

    covered: dict[str, set[int]] = {}             # lines that already have a check
    for func in found.values():
        rels = {h["relation"] for h in func["how"]}
        look = func.pop("_names")
        slot_call = "calls_slot" in rels
        holder_is_table = func.pop("_kind") in ("variable", "constant", "module")
        ext = os.path.splitext(func["file"] or "")[1].lower()
        lines = _use_lines(src, func["file"], func["start"], func["end"], look,
                           func.pop("_fallback"),
                           members=slot_call or ext not in _PLAIN_C_EXTS,
                           top_level_of=mcon if holder_is_table and not func["key"].count("::")
                           else None)
        short = func["key"].split("::")[-1]
        vias = sorted({h["via"] for h in func["how"] if h["via"]})
        covered.setdefault(func["file"], set()).update(lines)
        # one check per call site: a function that calls it five times with
        # five different arguments is five questions, not one
        for n, line in enumerate(lines or [func["start"]], 1):
            site = dict(func, key=f"{_stable_key(mcon, func['key'])}#{n}", lines=[line],
                        others=[x for x in lines if x != line])
            at = f"at line {line}"
            if rels == {"registers"}:
                site["question"] = (
                    f"{short} stores or hands out {name} as a pointer / callback {at}, it "
                    f"does not call it there. Who ends up calling {name} through that (a "
                    "table lookup, a callback), with what arguments, and does the rule "
                    "hold there?")
            elif rels == {"guarded_by"}:
                site["question"] = (
                    f"{short} runs {name} as a guard ({at}). Does the rule hold every time "
                    f"{short} is entered?")
            else:
                site["question"] = (
                    f"Does {short} keep the rule when it uses {name} {at}"
                    + (" (the call may go through " + ", ".join(vias) + ")"
                       if slot_call else "")
                    + "? Follow each argument of THIS call back to where its value comes "
                      "from.")
            sites.append(site)

    # -- what the map has no link for: every other line that spells the name ---------
    # A pointer kept in a variable, a call inside a function the parser could
    # not see, a method reached through an untyped receiver, a recursive call,
    # a call the map tied to a same-named macro or overload: none of them has
    # a link to the subject, all of them spell the name. A line is left out
    # only when it CANNOT be the subject.
    alias_of = [holder_name] if is_ctor else [name]
    uses = _cached_text_uses(con, mcon, src, claim_id, names, alias_of)
    target_keys = {r["key"] for r in target_rows.values()}
    define_lines: set[tuple[str, int]] = set()    # lines inside a `#define` that names it
    for _ in range(6):                            # `#define my_realloc subject`: an alias
        added = False
        for rel, line in uses["mapped"]:
            if os.path.splitext(rel)[1].lower() not in _C_EXTS:
                continue
            defined = _define_at(src.lines(rel) or [], line)
            if defined is None:
                continue
            define_lines.add((rel, line))
            macro_name, function_like = defined
            # read from the text, not from the map: the map keeps ONE definition
            # of a macro that is defined under several #if branches
            if macro_name != name and macro_name not in names:
                names[macro_name] = function_like
                added = True
        if not added:
            break
        uses = _cached_text_uses(con, mcon, src, claim_id, names, alias_of)
    rx = _name_rx(names)
    static_subject = plain_c and bool(subject_meta.get("static")) \
        and not (subject["path"] or "").endswith(".h")
    in_contract = False
    if subject_ext == ".sol" and holder_key:
        row = mcon.execute("SELECT kind FROM nodes WHERE key=?", (holder_key,)).fetchone()
        in_contract = bool(row) and row["kind"] in ("contract", "interface")
    sol_no_member = in_contract and (
        subject["kind"] == "modifier"
        or subject_meta.get("visibility") in ("internal", "private"))
    local_static: dict[str, bool] = {}

    def has_own_static(rel: str) -> bool:
        """C: this file ALWAYS has its own static function of that name. One
        that exists only under `#if` / `#ifndef HAVE_X` leaves the other
        configuration, where the name means the subject."""
        if rel not in local_static:
            own = [r for r in mcon.execute(
                "SELECT n.id, n.meta, n.line_start FROM nodes n JOIN files f ON f.id=n.file_id "
                "WHERE f.path=? AND n.name=? AND n.kind='function'", (rel, name))
                if _meta(r["meta"]).get("static") and r["id"] not in target_rows]
            raw = src.lines(rel) or []

            def conditional(line: int) -> bool:
                depth = 0
                for text in raw[:line - 1]:
                    t = text.lstrip()
                    if t.startswith("#"):
                        d = t[1:].lstrip()
                        if d.startswith("if"):
                            depth += 1
                        elif d.startswith("endif"):
                            depth -= 1
                guard = rel.endswith((".h", ".hpp", ".hh")) and any(
                    x.lstrip().startswith("#") and "ifndef" in x for x in raw[:8])
                return depth > (1 if guard else 0)
            local_static[rel] = bool(own) and not all(conditional(r["line_start"]) for r in own)
        return local_static[rel]

    decl_rx = re.compile(
        rf"(?:^|[;{{(,])\s*(?:(?:const|static|extern|unsigned|signed|volatile|struct|union|"
        rf"enum)\s+)*([A-Za-z_]\w*)[\s*]+{re.escape(name)}\s*(?:\[[^\]]*\]\s*)*[;,=)]")

    def declares_object(text: str) -> bool:
        """C: `int next;` / `struct node *next;` declares a variable or field
        of that name. It is not a use of the function."""
        m = decl_rx.search(text)
        return bool(m) and m.group(1) not in ("return", "goto", "case", "else", "sizeof",
                                              "typeof") \
            and len(rx.findall(text)) == 1

    value_rx = re.compile(
        r"(?:[(,=\[]|[\"'\])]\s*:|\btype\s*\()\s*(?:[\w$]+\s*\.\s*)*(?:"
        + "|".join(re.escape(n) for n in ctor_names or ["\x00"])
        + r")\s*(?:[),}\]]|$)")

    def class_as_value(text: str) -> bool:
        """`defaultdict(Vault)`, `K = Vault`, `{"v": Vault}`, `make(factory=Vault)`,
        `type(Token).creationCode`: the class handed on to be constructed
        elsewhere. Not `isinstance(x, Vault)`, not an annotation `v: Vault`."""
        return bool(ctor_names) and bool(value_rx.search(text)) \
            and not re.search(r"\bis(?:instance|subclass)\s*\(", text)

    def header_end(rel: str, node) -> int:
        """Last line of a definition's header: up to the `{` (or the `:` that
        ends a Python `def`), at most ten lines down."""
        code = src.code_lines(rel) or []
        lo = node["line_start"]
        for i in range(lo, min(lo + 10, node["line_end"] or lo, len(code)) + 1):
            text = code[i - 1]
            if "{" in text or text.rstrip().endswith(":"):
                return i
        return lo

    def uses_alias(rel: str, line: int) -> bool:
        """The line is a hit only through an import alias of that file."""
        return not rx.search((src.code_lines(rel) or [""] * line)[line - 1])

    def uses_on(text: str, c_file: bool) -> int:
        """How often a line uses the name (in C, struct fields not counted):
        a one-line function that calls itself spells it twice."""
        return sum(1 for m in rx.finditer(text)
                   if not (c_file and text[:m.start()].rstrip().endswith(("->", "."))))

    limit = text_limit or _TEXT_SITE_CAP
    text_sites: dict[str, dict] = {}
    extra = ruled_out = 0
    ruled: list[tuple[str, int, str]] = []
    bare_rx = re.compile(rf"(?<![.\w$]){re.escape(name)}(?![\w$])")
    member_rx = re.compile(rf"([\w$\])]+)\s*\.\s*{re.escape(name)}(?![\w$])")
    for rel, line in uses["mapped"]:
        if line in covered.get(rel, ()):
            continue
        code = src.code_lines(rel) or []
        text = code[line - 1] if 0 < line <= len(code) else ""
        ext = os.path.splitext(rel)[1].lower()
        c_file = ext in _PLAIN_C_EXTS and plain_c
        if _family(ext) != _family(subject_ext):
            ruled_out += 1
            ruled.append((rel, line, "another language"))
            continue      # reached from there only through a binding, never by its name
        if c_file and (_member_only(text, rx) or declares_object(text)):
            ruled_out += 1
            ruled.append((rel, line, "a struct field or variable of that name"))
            continue                              # `p->next`, `int next;`: not the function
        node = mcon.execute(
            "SELECT n.id, n.key, n.name, n.kind, n.line_start, n.line_end, n.meta FROM nodes n "
            "JOIN files f ON f.id=n.file_id WHERE f.path=? AND n.line_start<=? "
            f"AND n.line_end>=? AND n.kind IN ({','.join('?' * len(_ENCLOSING_KINDS))}) "
            "ORDER BY (n.line_end-n.line_start), n.key LIMIT 1",
            (rel, line, line, *_ENCLOSING_KINDS)).fetchone()
        relation = "text"
        if is_ctor:
            if re.match(rf"\s*(?:abstract\s+)?(?:class|contract|interface|library|struct)\s+"
                        rf"{re.escape(holder_name)}\b", text):
                continue                          # the class's own header
            if not _name_rx({k: "ctor" for k in ctor_names}).search(text) \
                    and not class_as_value(text) \
                    and not uses_alias(rel, line) and not (
                    name != "constructor" and re.search(
                        rf"\bsuper\s*\(|{re.escape(holder_name)}\s*\.\s*{re.escape(name)}", text)):
                ruled_out += 1
                continue                          # some other class's `def __init__`
        elif node is not None and node["key"] in target_keys:
            if _meta(node["meta"]).get("declaration") or node["kind"] == "macro":
                continue                          # its own prototype
            if line <= header_end(rel, node) and uses_on(text, c_file) < 2:
                continue                          # its own header (it may span lines)
            relation = "recursion"
        elif (rel, line) in define_lines or (node is not None and node["kind"] == "macro"):
            continue                              # a macro's own definition: its users count
        elif node is not None and node["name"] in names and node["kind"] in _CALLABLE:
            if _meta(node["meta"]).get("declaration") or c_file \
                    or (line <= header_end(rel, node) and uses_on(text, c_file) < 2):
                ruled_out += 1
                continue      # another function's header; in C its body calls ITSELF
        elif c_file and has_own_static(rel):
            ruled_out += 1
            ruled.append((rel, line, "the file has its own static function of that name"))
            continue                              # binds to this file's own static
        elif c_file and static_subject and rel != subject["path"]:
            ruled_out += 1
            ruled.append((rel, line, "the subject is static in another file"))
            continue                              # a static function is file-private
        if in_contract and ext == ".sol" and relation == "text" and not is_ctor:
            bare = bool(bare_rx.search(text))
            member = [m.group(1) for m in member_rx.finditer(text)]
            member_ok = any(r == "super" or r[:1].isupper() for r in member) \
                if sol_no_member else bool(member)
            related = True
            if bare and node is not None and "." in node["key"].split("::")[-1]:
                lineage, complete = _sol_lineage(mcon, src, node["key"].rsplit(".", 1)[0])
                related = holder_key in lineage or not complete
            if not ((bare and related) or member_ok):
                ruled_out += 1
                ruled.append((rel, line, "a contract that does not inherit the subject's, "
                                         "or a member call"))
                continue      # another contract's own `auth`; `x.lock()` is no modifier
        if len(text_sites) >= limit:
            extra += 1
            continue
        if node is not None and node["kind"] in _CALLABLE:
            holder = _node(mcon, node["key"])
            start, end = holder["line_start"], holder["line_end"] or holder["line_start"]
            where = node["key"].split("::")[-1]
        else:                                     # file level: a table, a macro body, ...
            holder = _node(mcon, rel)
            total = len(src.lines(rel) or [])
            start, end = max(1, line - 6), min(total or line, line + 6)
            where = rel
        key = f"{_stable_key(mcon, holder['key']) if holder is not None else rel}#t{line}"
        site = _site("caller", key, holder,
                     [{"relation": relation, "confidence":
                       "EXTRACTED" if relation == "recursion" else "AMBIGUOUS", "via": None}],
                     [line], "", entry=False)
        site.update(file=rel, start=start, end=end)
        site["in"] = holder["key"] if holder is not None else None
        spelled = holder_name if is_ctor else name
        if relation == "recursion":
            site["question"] = (
                f"{where} uses its own name at line {line}: a recursive call, or a call to "
                "another function of that name (an overload). Does the rule hold for the "
                "arguments of that call (a counter that grows, a length that shrinks, a "
                "pointer that advances)?")
        else:
            site["question"] = (
                f"{where} spells {spelled} at line {line}, and the map has no link from "
                f"that line to {qual}. Is it a call, a pointer to it being stored or passed "
                "on, or another thing of the same name? If it reaches it: does the rule "
                "hold there, and who calls through a stored pointer?")
        text_sites[key] = site
    # a text site's identity must survive a pure move: number them per holder
    counters: dict[str, int] = {}
    for key in sorted(text_sites, key=lambda k: (text_sites[k]["file"], text_sites[k]["lines"][0])):
        site = text_sites[key]
        base = key.rsplit("#t", 1)[0]
        counters[base] = counters.get(base, 0) + 1
        site["key"] = f"{base}#t{counters[base]}"
        sites.append(site)
    if extra:
        over = _site(
            "unlisted", "text-overflow", subject, [], [subject["line_start"]],
            f"{extra} more lines spell {name} with no link in the map; only the first "
            f"{limit} have their own check. This rule cannot be validated until they do: "
            f"declare it again with a higher --text-limit (it opens one check per line), "
            "or narrow the rule to a less common function.")
        over["never_holds"] = True
        sites.append(over)

    # -- files of the tree outside the mapped code -----------------------------------
    mentions: list[tuple[str, list[int]]] = []
    for rel, lines in uses["outside"]:
        if _doc_like(rel):
            mentions.append((rel, lines))
            continue
        shown = ", ".join(str(n) for n in lines[:12]) + (" ..." if len(lines) > 12 else "")
        site = _site(
            "unmapped", f"file:{rel}", None,
            [{"relation": "not in the map", "confidence": "AMBIGUOUS", "via": rel}], [],
            f"{rel} is not mapped as source code (a file type engram does not parse, an "
            f"ignored or generated path, a file too large, or configuration), and it "
            f"spells {name} at line {shown}. Nothing in it was listed above. Read those "
            "lines: is it a use, and does the rule hold at each one?")
        site["file"], site["hash_files"] = rel, [rel]
        sites.append(site)
    if mentions:
        site = _site(
            "unmapped", "mentions", None, [], [],
            f"Documents mention {name}: "
            + ", ".join(f"{rel}:{lines[0]}" for rel, lines in mentions[:20])
            + (f" and {len(mentions) - 20} more" if len(mentions) > 20 else "")
            + ". Confirm none of them is run or generates code (a template, a spec that "
              "is compiled, a script inside a document).")
        site["hash_files"] = [rel for rel, _ in mentions]
        sites.append(site)

    # -- uses that never spell the name ------------------------------------------------
    if subject_ext == ".sol":
        ops = set()
        for r in mcon.execute("SELECT path FROM files WHERE lang='solidity'").fetchall():
            for line in src.code_lines(r["path"]) or []:
                for m in re.finditer(rf"(?<![\w$]){re.escape(name)}\s+as\s+([^\w\s,}}]+)", line):
                    ops.add(m.group(1))
        if ops:
            sites.append(_site(
                "unlisted", "operator", subject, [], [subject["line_start"]],
                f"{name} is bound to the operator {' '.join(sorted(ops))} (`using {{{name} "
                "as ...}} for T`). Every such operator on values of that type calls it, and "
                "those lines do not spell its name: they are NOT listed. Find the operator "
                "uses on that type and check the rule at each."))
    if is_ctor and name != "constructor":
        sites.append(_site(
            "unlisted", "implicit-ctor", subject, [], [subject["line_start"]],
            f"{holder_name} can be constructed without spelling its name: `type(self)(...)`, "
            "`self.__class__(...)`, `cls(...)` in a base class, copy / pickle, a factory "
            "that got the class as a value. Those lines are NOT listed. Find them and "
            "check the rule at each."))
    if name in _IMPLICIT_DUNDERS:
        sites.append(_site(
            "unlisted", "implicit", subject, [], [subject["line_start"]],
            f"{name} is run by syntax ({_IMPLICIT_DUNDERS[name]}) on objects of "
            f"{holder_name or 'its class'}. Those lines do not spell its name: they are "
            "NOT listed. Find where such objects are used that way and check the rule "
            "at each."))

    if ruled and con is not None and claim_id:
        con.execute("INSERT INTO model_check_state(key, value) VALUES(?,?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    ("ruled:" + claim_id, json.dumps(ruled[:2000])))
    entry = subject_meta.get("entrypoint")
    if not entry:
        for row in target_rows.values():
            entry = entry or _meta(row["meta"]).get("entrypoint")
    if entry:
        label = entry if isinstance(entry, str) else "entry point"
        sites.append(_site(
            "outside", "", subject, [{"relation": "entry", "confidence": "EXTRACTED",
                                      "via": label}], [subject["line_start"]],
            f"{name} is reachable from outside this code ({label}). An outside caller "
            "picks every argument and the moment of the call. Does anything in or before "
            f"{name} (a guard, a modifier, a check on the arguments) force the rule, or "
            "can an outside caller break it?"))

    fidelity = _meta((mcon.execute("SELECT value FROM meta WHERE key='fidelity'").fetchone()
                      or [None])[0]).get(subject["lang"] or "", "")
    if not [x for x in sites if x["key"] != "mentions"]:
        sites.append(_site(
            "unlisted", "", subject, [], [subject["line_start"]],
            (f"The map lists no caller of {name}. {ruled_out} line(s) spell the name and "
             "were ruled out as something else (a struct field, another function of that "
             "name, a file's own static): look at them yourself (grep -n) before you "
             "believe that. " if ruled_out else
             f"The map lists no caller of {name}, and no other line in the tree spells "
             "its name. ")
            + "Something runs it or it is dead code: check reflection, templates, "
              "generated code, token pasting, build scripts and other repositories, then "
              "check the rule at what you find."))
    elif fidelity and fidelity not in _EXACT_FIDELITY:
        sites.append(_site(
            "unlisted", "", subject, [], [subject["line_start"]],
            f"Callers in {subject['lang']} are matched by name only ({fidelity} "
            f"fidelity): the list above can miss callers of {name} that reach it under "
            "another name (an alias, a re-export). Look for those and check the rule at "
            "each one."))
    return sites


def _stable_key(mcon, key: str) -> str:
    """`file::name@LINE` (one of several same-named definitions) names the
    line, so it changes when the file shifts. Number the variants instead."""
    m = re.fullmatch(r"(.*)@(\d+)", key)
    if not m:
        return key
    like = m.group(1).replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "@%"
    variants = [r["key"] for r in mcon.execute(
        "SELECT key FROM nodes WHERE key LIKE ? ESCAPE '\\' ORDER BY line_start, key",
        (like,))]
    return f"{m.group(1)}@v{variants.index(key) + 1}" if key in variants else key


def _writer_sites(mcon, src: _Source, subjects: list) -> list[dict]:
    names = [v["name"] for v in subjects]
    label = " / ".join(names)
    by_writer: dict[str, dict] = {}
    for var in subjects:
        for r in mcon.execute(
                "SELECT e.confidence, e.line, n.key FROM edges e JOIN nodes n ON n.id=e.src "
                "WHERE e.dst=? AND e.relation='writes' ORDER BY n.key",
                (var["id"],)).fetchall():
            w = by_writer.setdefault(r["key"], {"how": [], "line": r["line"]})
            w["how"].append({"relation": "writes", "confidence": r["confidence"],
                             "via": var["name"]})
    sites: list[dict] = []
    for key in sorted(by_writer):
        w = by_writer[key]
        node = _node(mcon, key)
        short = key.split("::")[-1]
        parts = []
        for h in w["how"]:
            parts.append(h["via"] + {
                "EXTRACTED": " directly",
                "INFERRED": " through a storage pointer or a returned reference",
            }.get(h["confidence"], " by handing it to other code that can write it "
                                   "(library call, passed by reference, or assembly)"))
        sites.append(_site(
            "writer", _stable_key(mcon, key), node, w["how"],
            _use_lines(src, node["path"], node["line_start"], node["line_end"],
                       [h["via"] for h in w["how"]], w["line"]),
            f"{short} writes {'; '.join(parts)}. Is the rule true again when {short} "
            "returns, on every path (early returns, a revert caught by the caller, a call "
            "out before the write)?",
            entry=bool(_meta(node["meta"]).get("entrypoint"))))

    storage = [v for v in subjects if not _meta(v["meta"]).get("immutable")]
    for var in subjects:
        if _meta(var["meta"]).get("immutable") and not any(
                h["via"] == var["name"] for w in by_writer.values() for h in w["how"]):
            sites.append(_site(
                "unlisted", "immutable:" + var["key"], var, [], [var["line_start"]],
                f"{var['name']} is immutable but the map shows no constructor that sets "
                "it. Find where it is set and check the rule there."))
    if not storage:
        return sites

    # the contracts that share this storage: the declaring ones and all that derive from them
    contracts = sorted({v["key"].rsplit(".", 1)[0] for v in storage})
    family, todo = set(contracts), list(contracts)
    while todo:                                   # every contract deriving from them ...
        row = mcon.execute("SELECT id FROM nodes WHERE key=?", (todo.pop(),)).fetchone()
        if row is None:
            continue
        for c in mcon.execute("SELECT n.key FROM edges e JOIN nodes n ON n.id=e.src "
                              "WHERE e.dst=? AND e.relation='inherits'", (row["id"],)):
            if c["key"] not in family:
                family.add(c["key"])
                todo.append(c["key"])
    todo = list(family)
    while todo:                                   # ... and everything THOSE inherit: a
        row = mcon.execute("SELECT id FROM nodes WHERE key=?", (todo.pop(),)).fetchone()
        if row is None:                           # co-base's code runs on the same storage
            continue
        for c in mcon.execute("SELECT n.key FROM edges e JOIN nodes n ON n.id=e.dst "
                              "WHERE e.src=? AND e.relation='inherits'", (row["id"],)):
            if c["key"] not in family:
                family.add(c["key"])
                todo.append(c["key"])
    # code that touches storage below the level of variables, anywhere in the
    # Solidity part of the map (a library `poke(slot, v)` is as raw as inline
    # assembly), and the family functions that reach such code within 3 calls
    kinds = ",".join("?" * len(ledger.CALLABLE_KINDS))
    raw: dict[int, tuple[str, str]] = {}          # node id -> (key, what it does)
    for n in mcon.execute(
            "SELECT n.id, n.key, n.line_start, n.line_end, n.meta, f.path FROM nodes n "
            f"JOIN files f ON f.id=n.file_id WHERE f.lang='solidity' AND n.kind IN ({kinds})",
            ledger.CALLABLE_KINDS).fetchall():
        body = src.body(n["path"], n["line_start"], n["line_end"]) or ""
        hit = _RAW_STORAGE_RE.search(_strip_comments(body))
        if hit:
            raw[n["id"]] = (n["key"], hit.group(0).strip(" (."))

    def reaches_raw(start_id: int) -> tuple[str, str, bool] | None:
        """(key of the raw code, what it does, is it this function itself)"""
        if start_id in raw:
            return (*raw[start_id], True)
        seen, frontier = {start_id}, [start_id]
        for _ in range(8):
            if not frontier:
                break
            q = ",".join("?" * len(frontier))
            nxt = [r[0] for r in mcon.execute(
                f"SELECT DISTINCT dst FROM edges WHERE src IN ({q}) "
                "AND relation IN ('calls','guarded_by')", frontier) if r[0] not in seen]
            for i in sorted(nxt):
                if i in raw:
                    return (*raw[i], False)
            seen.update(nxt)
            frontier = nxt
        return None

    for c in sorted(family):
        for n in mcon.execute(
                "SELECT n.id, n.key FROM nodes n WHERE n.key LIKE ? ESCAPE '\\' "
                f"AND n.kind IN ({kinds}) ORDER BY n.key",
                (c.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + ".%",
                 *ledger.CALLABLE_KINDS)).fetchall():
            if n["key"] in by_writer:
                continue
            hit = reaches_raw(n["id"])
            if hit is None:
                continue
            raw_key, what, own = hit
            node = _node(mcon, n["key"])
            body = src.body(node["path"], node["line_start"], node["line_end"]) or ""
            short = n["key"].split("::")[-1]
            far = raw_key.split("::")[-1]
            if own:
                lines = [node["line_start"] + i for i, text in enumerate(body.splitlines())
                         if _RAW_STORAGE_RE.search(text)]
                how_it = f"touches storage below the level of variables ({what})"
            else:
                lines = _use_lines(src, node["path"], node["line_start"], node["line_end"],
                                   [far.split(".")[-1].split("@")[0]], node["line_start"])
                how_it = (f"reaches {far}, which touches storage below the level of "
                          f"variables ({what})")
            sites.append(_site(
                "raw", _stable_key(mcon, n["key"]), node,
                [{"relation": "raw storage", "confidence": "AMBIGUOUS",
                  "via": what if own else f"{what} in {far}"}], lines,
                f"{short} {how_it}: such code can write any slot, {label} included. Can "
                "it reach that slot, and who controls the target or the slot number?",
                entry=bool(_meta(node["meta"]).get("entrypoint"))))
    site = _site(
        "unlisted", "", storage[0], [], [storage[0]["line_start"]],
        f"Writers of {label} the map cannot list: contracts outside this map that inherit "
        f"from {', '.join(c.split('::')[-1] for c in contracts)} or run their code on its "
        "storage (a proxy with delegatecall), code that reaches raw storage more than "
        "eight calls deep, and upgrades that change the storage layout. Rule these out or "
        "name them, with the lines that show it.")
    site["last"] = True                           # asked after the listed writers
    sites.append(site)
    return sites


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", " ", text)


def _sites(mcon, src: _Source, mode: str, subjects: list, con=None,
           claim_id: str | None = None, text_limit: int | None = None) -> list[dict]:
    return _caller_sites(mcon, src, subjects[0], con, claim_id, text_limit) \
        if mode == "callers" else _writer_sites(mcon, src, subjects)


_DEP_RELATIONS = ("calls", "expands", "registers", "guarded_by", "references", "inherits")
_NAMED_DEP_KINDS = ("macro", "constant", "variable", "state_var")
_WORD_RE = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*")


def _named_deps(mcon, text: str) -> list:
    """Macros, constants and globals a piece of code names (`HDR_LEN`):
    the map has no link for a plain use of them."""
    words = sorted(set(_WORD_RE.findall(text)))
    out = []
    kinds = ",".join("?" * len(_NAMED_DEP_KINDS))
    for i in range(0, len(words), 400):
        chunk = words[i:i + 400]
        out += mcon.execute(
            "SELECT n.id, n.key, n.kind, n.name, n.line_start, n.line_end, f.path FROM nodes n "
            f"JOIN files f ON f.id=n.file_id WHERE n.name IN ({','.join('?' * len(chunk))}) "
            f"AND n.kind IN ({kinds})", (*chunk, *_NAMED_DEP_KINDS)).fetchall()
    return out


def _node_span(src: _Source, row) -> tuple[int, int]:
    """Line range of a node as a verdict must see it: a macro to its last
    continued line, a Python function from its first decorator."""
    lines = src.lines(row["path"]) if row["path"] else None
    lo, hi = row["line_start"] or 0, row["line_end"] or row["line_start"] or 0
    if not lines or not lo:
        return lo, hi
    if row["kind"] == "macro":
        while hi <= len(lines) and lines[hi - 1].rstrip().endswith("\\"):
            hi += 1
    elif (row["path"] or "").endswith((".py", ".pyi")):
        while lo > 1 and lines[lo - 2].lstrip().startswith("@"):
            lo -= 1
    return lo, hi


def _node_text(src: _Source, row) -> str:
    """Source of a node (see _node_span), comments and blank lines dropped."""
    lo, hi = _node_span(src, row)
    return src.essence(row["path"], lo, hi) or ""


_NODE_KINDS_WITH_TEXT = ledger.CALLABLE_KINDS + ("macro", "constant", "variable", "state_var",
                                                 "event")


def _file_level(mcon, src: _Source, rel: str) -> str:
    """The code of a file that belongs to no function, macro or variable of
    the map: type and enum definitions, struct layouts, conditional
    compilation. `char body[16]` and `ENUM_MAX = 16` are not nodes; a verdict
    about a length rests on them anyway. Comments and blank lines do not
    count, so moving code or adding a remark changes nothing."""
    cache = src.__dict__.setdefault("_file_level", {})
    if rel not in cache:
        lines = src.code_lines(rel) or []
        keep = [True] * (len(lines) + 2)
        for r in mcon.execute(
                "SELECT n.kind, n.line_start, n.line_end, f.path FROM nodes n JOIN files f "
                "ON f.id=n.file_id WHERE f.path=? AND n.kind IN "
                f"({','.join('?' * len(_NODE_KINDS_WITH_TEXT))})",
                (rel, *_NODE_KINDS_WITH_TEXT)).fetchall():
            lo, hi = _node_span(src, r)           # with its decorators / continued lines
            for i in range(lo, hi + 1):
                if 0 < i < len(keep):
                    keep[i] = False
        cache[rel] = "\n".join(text.strip() for i, text in enumerate(lines, 1)
                               if keep[i] and text.strip())
    return cache[rel]


def _decorated_start(src: _Source, site: dict) -> int | None:
    """First line of the checked code, decorators included: they run first."""
    lo = site["start"]
    if lo and (site.get("file") or "").endswith((".py", ".pyi")):
        lines = src.lines(site["file"]) or []
        while lo > 1 and lo - 2 < len(lines) and lines[lo - 2].lstrip().startswith("@"):
            lo -= 1
    return lo


_COMMON_WORDS = frozenset("""
    int char void long short unsigned signed float double struct union enum typedef static
    const volatile extern inline register return if else for while do switch case default
    break continue goto sizeof define include ifdef ifndef endif elif undef pragma defined
    bool true false null NULL size_t ssize_t uint8_t uint16_t uint32_t uint64_t int8_t
    int16_t int32_t int64_t uint uint256 uint128 uint64 uint32 uint8 int256 address bytes
    bytes32 string mapping public private internal external view pure payable memory
    storage calldata function returns contract interface library import from as is
    def class self cls None True False and or not in lambda pass with try except finally
    raise yield global nonlocal assert del print len range type this super new delete
    var let""".split())


def _file_blocks(mcon, src: _Source, rel: str) -> list[tuple[str, frozenset]]:
    """The file-level code of a file, cut into statements: each `struct ... {
    ... };`, typedef, enum, constant line. -> [(text, the names it mentions)]"""
    cache = src.__dict__.setdefault("_file_blocks", {})
    if rel not in cache:
        blocks: list[tuple[str, frozenset]] = []
        current: list[str] = []
        depth = 0
        for line in _file_level(mcon, src, rel).split("\n"):
            if not line.strip():
                continue
            current.append(line)
            depth += line.count("{") - line.count("}")
            stripped = line.rstrip()
            if depth <= 0 and (stripped.endswith((";", "}", ")", ":")) or line.lstrip()[:1] in "#@"
                               or not rel.endswith(_C_EXTS + (".sol",))):
                text = "\n".join(current)
                blocks.append((text, frozenset(_WORD_RE.findall(text)) - _COMMON_WORDS))
                current, depth = [], 0
        if current:
            text = "\n".join(current)
            blocks.append((text, frozenset(_WORD_RE.findall(text)) - _COMMON_WORDS))
        cache[rel] = blocks
    return cache[rel]


_CALLED_RE = re.compile(r"(?:@\s*([A-Za-z_][\w.]*)|(?<![\w$])([A-Za-z_$][\w$]*)\s*\()")
_GENERIC_NAME_CAP = 6


def _dependencies(mcon, src: _Source, site: dict) -> list[tuple[str, str, str | None]]:
    """What the checked code leans on one step away, as (name, text, file):
      * the functions and macros it calls or expands: the DEFINITION behind a
        prototype, a macro to its last continued line, every implementation
        behind an ops-table slot or interface method it calls through
      * functions it calls by a name the map could not link (`v.ok(n)` on an
        untyped receiver, a decorator), when few functions carry that name
      * the macros / constants / globals / state variables it or one of those
        macros names, and for a state variable the code that writes it
      * the file-level code (types, enums, layouts, constants) of its own
        file and of the files that file includes or imports, three levels deep
    A verdict on `PUT_HDR(d, s)` is a verdict on PUT_HDR, HDR_LEN and the
    size of the buffer type too."""
    deps: dict[str, object] = {}
    body = src.essence(site["file"], _decorated_start(src, site), site["end"]) or ""
    cols = "n.id, n.key, n.kind, n.line_start, n.line_end, f.path"

    def take(rows) -> None:
        for r in rows:
            deps.setdefault(r["key"], r)
            for d in mcon.execute(                # `int validate(int);` -> its body
                    f"SELECT {cols} FROM edges e JOIN nodes n ON n.id=e.dst "
                    "JOIN files f ON f.id=n.file_id WHERE e.src=? AND e.relation='decl_of'",
                    (r["id"],)):
                deps.setdefault(d["key"], d)

    if site.get("in"):
        node = mcon.execute("SELECT id FROM nodes WHERE key=?", (site["in"],)).fetchone()
        if node is not None:
            take(mcon.execute(
                f"SELECT {cols} FROM edges e JOIN nodes n ON n.id=e.dst "
                "JOIN files f ON f.id=n.file_id "
                f"WHERE e.src=? AND e.relation IN ({','.join('?' * len(_DEP_RELATIONS))})",
                (node["id"], *_DEP_RELATIONS)).fetchall())
            take(mcon.execute(                    # through a slot: whatever may run
                f"SELECT {cols} FROM edges e1 JOIN edges e2 ON e2.src=e1.dst "
                "JOIN nodes n ON n.id=e2.dst JOIN files f ON f.id=n.file_id "
                "WHERE e1.src=? AND e1.relation='calls_slot' AND e2.relation='may_call' "
                "ORDER BY n.key LIMIT 60", (node["id"],)).fetchall())
    kinds = ",".join("?" * len(ledger.CALLABLE_KINDS))
    python = (site.get("file") or "").endswith((".py", ".pyi"))

    def take_called(text: str) -> None:
        """Functions the text calls by a name the map may not have linked.
        In Python an attribute read can run code too (`policy.cap`, a property)."""
        called = {a or b for a, b in _CALLED_RE.findall(text)} - {""}
        if python:
            called |= set(re.findall(r"\.\s*([A-Za-z_]\w*)", text))
        called = sorted({c.rsplit(".", 1)[-1] for c in called})
        for i in range(0, len(called), 300):
            chunk = called[i:i + 300]
            by_name: dict[str, list] = {}
            for r in mcon.execute(
                    f"SELECT {cols}, n.name FROM nodes n JOIN files f ON f.id=n.file_id "
                    f"WHERE n.name IN ({','.join('?' * len(chunk))}) AND n.kind IN ({kinds})",
                    (*chunk, *ledger.CALLABLE_KINDS)).fetchall():
                by_name.setdefault(r["name"], []).append(r)
            for rows in by_name.values():
                if len(rows) <= _GENERIC_NAME_CAP:    # `get`, `add`: too many to mean it
                    take(rows)

    take_called(body)
    for r in _named_deps(mcon, body):
        deps.setdefault(r["key"], r)
    done_macros: set[str] = set()
    for _ in range(3):                            # a macro is inline code: what IT calls
        macros = [d for d in deps.values() if d["kind"] == "macro"
                  and d["key"] not in done_macros]
        if not macros:
            break
        for r in macros:
            done_macros.add(r["key"])
            text = _node_text(src, r)
            for x in _named_deps(mcon, text):
                deps.setdefault(x["key"], x)
            take_called(text)
            take(mcon.execute(
                f"SELECT {cols} FROM edges e JOIN nodes n ON n.id=e.dst "
                "JOIN files f ON f.id=n.file_id WHERE e.src=? "
                "AND e.relation IN ('calls','expands')", (r["id"],)).fetchall())
    for r in [d for d in deps.values() if d["kind"] == "state_var"]:
        for w in mcon.execute(
                f"SELECT {cols} FROM edges e JOIN nodes n ON n.id=e.src "
                "JOIN files f ON f.id=n.file_id WHERE e.dst=? AND e.relation='writes'",
                (r["id"],)):
            deps.setdefault(w["key"], w)          # an immutable is what its constructor sets
    deps.pop(site.get("in") or "", None)
    out = sorted((_stable_key(mcon, k), _node_text(src, deps[k]), deps[k]["path"])
                 for k in deps)
    files: list[str] = [site["file"]] if site.get("file") else []
    frontier = list(files)
    for _ in range(3):                            # x.c -> umbrella.h -> protocol.h
        nxt = []
        for rel in frontier:
            module = mcon.execute("SELECT id FROM nodes WHERE key=?", (rel,)).fetchone()
            if module is None:
                continue
            for r in mcon.execute(
                    "SELECT f.path FROM edges e JOIN nodes n ON n.id=e.dst JOIN files f "
                    "ON f.id=n.file_id WHERE e.src=? AND e.relation='imports' ORDER BY f.path",
                    (module["id"],)):
                if r["path"] not in files and len(files) < 400:
                    files.append(r["path"])
                    nxt.append(r["path"])
        frontier = nxt
    # of each file's types, enums and layouts: only the statements that share a
    # name with the checked code or with what it leans on (and, one step on, the
    # types those statements name). An unrelated struct in an umbrella header
    # is not part of this verdict.
    vocab = set(_WORD_RE.findall(body)) - _COMMON_WORDS
    for _key, text, _rel in out:
        vocab |= set(_WORD_RE.findall(text)) - _COMMON_WORDS
    for _ in range(2):
        grown = set(vocab)
        for rel in files:
            for text, words in _file_blocks(mcon, src, rel):
                if words & vocab:
                    grown |= words
        if grown == vocab:
            break
        vocab = grown
    for rel in files:
        picked = [text for text, words in _file_blocks(mcon, src, rel) if words & vocab]
        out.append((f"file-level:{rel}", "\n".join(picked), rel))
    return out


def _site_hash(mcon, src: _Source, site: dict, subject_hash: str | None) -> str | None:
    """Everything a verdict on this check is about, as one fingerprint: the
    code of the place, the code it leans on one step away, and the code of
    the rule's subject (comments, blank lines and indentation do not count).
    For a file outside the map: its bytes. None while any of those files is
    newer than the map (nothing is judged until the next build)."""
    if subject_hash is None:
        return None
    if site["kind"] == "unmapped":
        parts = [subject_hash]
        for rel in site.get("hash_files") or []:
            try:
                parts.append(rel + "\x01" + sha256_file(Path(src.root) / rel))
            except OSError:
                parts.append(rel + "\x01missing")
        return _sha("\x00".join(parts))
    if not site.get("file") or not src.fresh(site["file"]):
        return None
    body = src.essence(site["file"], _decorated_start(src, site), site["end"])
    if body is None:
        return None
    parts = [body, subject_hash, site["question"] if site["kind"] in ("slot", "unlisted") else ""]
    for name, text, rel in _dependencies(mcon, src, site):
        if rel and not src.fresh(rel):
            return None
        parts.append(name + "\x01" + text)
    return _sha("\x00".join(parts))


def _subject_hash(src: _Source, subjects: list) -> str | None:
    bodies = [src.essence(n["path"], *_node_span(src, n)) for n in subjects]
    return None if any(b is None for b in bodies) else _sha("\n\x00\n".join(bodies))


def _priority(site: dict, subject_file: str | None, reopened: bool) -> float:
    if site.get("last"):
        return -1.0
    base = {"outside": 6.0, "unlisted": 5.0, "raw": 5.0, "slot": 4.0,
            "unmapped": 5.0}.get(site["kind"], 0.0)
    confs = [h.get("confidence") for h in site["how"]]
    if any(h["relation"] == "text" for h in site["how"]):
        base -= 1.5                               # a real link is looked at first
    return (base + (3.0 if site.get("entry") else 0.0)
            + (1.0 if site.get("file") and site["file"] != subject_file else 0.0)
            + (1.0 if any(h["relation"] in ("calls_slot", "registers") for h in site["how"])
               else 0.0)
            + (0.5 if any(c in ("AMBIGUOUS", "INFERRED") for c in confs) else 0.0)
            + (2.0 if reopened else 0.0))


# -- sync ----------------------------------------------------------------------------

def _derive_claim(con, claim_id: str, now: float) -> str | None:
    claim = con.execute("SELECT status FROM model_claims WHERE id=?", (claim_id,)).fetchone()
    if claim is None or claim["status"] == "retired":
        return None
    rows = con.execute("SELECT id, status FROM model_checks WHERE claim_id=? "
                       "AND status!='gone'", (claim_id,)).fetchall()
    ok = bool(rows) and all(r["status"] == "holds" for r in rows)
    want = "active" if ok else "unsupported"
    if ok:
        for r in con.execute(
                "SELECT DISTINCT ce.evidence_id FROM model_check_evidence ce "
                "JOIN model_checks c ON c.id=ce.check_id WHERE c.claim_id=? "
                "AND c.status='holds'", (claim_id,)).fetchall():
            con.execute(
                "INSERT INTO model_claim_evidence(claim_id, evidence_id, dependency) "
                "VALUES(?,?,'supports') ON CONFLICT(claim_id, evidence_id) "
                "DO UPDATE SET dependency='supports'", (claim_id, r["evidence_id"]))
    else:
        con.execute("UPDATE model_claim_evidence SET dependency='superseded' "
                    "WHERE claim_id=?", (claim_id,))
    if claim["status"] != want:
        con.execute("UPDATE model_claims SET status=?, updated_at=? WHERE id=?",
                    (want, now, claim_id))
        _event(con, claim_id, "claim_status_from_checks",
               {"previous_status": claim["status"], "status": want,
                "checks": {s: sum(r["status"] == s for r in rows)
                           for s in ("open",) + _SETTLED}}, now)
    return want


def _reopen(con, row, reason: str, now: float, stats: dict) -> None:
    con.execute("UPDATE model_checks SET status='open', reopened=?, opened_at=?, "
                "updated_at=?, resolved_at=NULL, served_at=NULL WHERE id=?",
                (reason, now, now, row["id"]))
    _event(con, row["id"], "check_reopened",
           {"previous_status": row["status"], "reason": reason, "note": row["note"]}, now)
    stats["reopened"] += 1


def _sync_set(con, mcon, src: _Source, cset, now: float, stats: dict) -> None:
    claim = con.execute("SELECT status FROM model_claims WHERE id=?",
                        (cset["claim_id"],)).fetchone()
    if claim is None or claim["status"] == "retired":
        return
    keys = json.loads(cset["subjects"])
    subjects = [_node(mcon, k) for k in keys]
    gone = [k for k, n in zip(keys, subjects) if n is None]
    if gone:
        # what the rule is about is gone from the map: every verdict is void
        for row in con.execute("SELECT * FROM model_checks WHERE claim_id=? "
                               "AND status IN ('holds','violated','unclear')",
                               (cset["claim_id"],)).fetchall():
            _reopen(con, row, f"{', '.join(gone)} is no longer in the map", now, stats)
        stats["missing_subjects"] += gone
        _derive_claim(con, cset["claim_id"], now)
        return
    # the fingerprint of the subject goes INTO every check's fingerprint: a
    # check is compared whenever its own files are current, however long that
    # takes, so a subject change can never be "noticed" and then forgotten
    subject_hash = (_subject_hash(src, subjects)
                    if all(src.fresh(n["path"]) for n in subjects) else None)
    if subject_hash is not None and subject_hash != cset["subject_hash"]:
        con.execute("UPDATE model_check_sets SET subject_hash=? WHERE claim_id=?",
                    (subject_hash, cset["claim_id"]))

    sites = _sites(mcon, src, cset["mode"], subjects, con, cset["claim_id"],
                   cset["text_limit"])
    existing = {(r["site_kind"], r["site_key"]): r for r in con.execute(
        "SELECT * FROM model_checks WHERE claim_id=?", (cset["claim_id"],)).fetchall()}
    seen_keys = set()
    for site in sites:
        ident = (site["kind"], site["key"])
        seen_keys.add(ident)
        detail = json.dumps({"how": site["how"], "lines": site["lines"],
                             "others": site.get("others", []),
                             "through": site.get("through", []),
                             "never_holds": bool(site.get("never_holds")),
                             "files": site.get("hash_files", []),
                             "question": site["question"], "entry": site["entry"],
                             "last": bool(site.get("last"))}, sort_keys=True)
        current = _site_hash(mcon, src, site, subject_hash)
        row = existing.get(ident)
        if row is None:
            check_id = "check-" + uuid.uuid4().hex[:12]
            con.execute(
                "INSERT INTO model_checks(id, claim_id, site_kind, site_key, site_in, "
                "site_file, site_start, site_end, site_hash, detail, status, opened_at, "
                "updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,'open',?,?)",
                (check_id, cset["claim_id"], site["kind"], site["key"], site["in"],
                 site["file"], site["start"], site["end"], current, detail, now, now))
            _event(con, check_id, "check_opened",
                   {"claim_id": cset["claim_id"], "site": site["key"] or site["kind"]}, now)
            stats["added"] += 1
            continue
        con.execute("UPDATE model_checks SET site_in=?, site_file=?, site_start=?, "
                    "site_end=?, detail=? WHERE id=?",
                    (site["in"], site["file"], site["start"], site["end"], detail, row["id"]))
        if row["status"] == "gone":
            con.execute("UPDATE model_checks SET status='open', reopened=?, site_hash=?, "
                        "opened_at=?, updated_at=?, resolved_at=NULL, served_at=NULL "
                        "WHERE id=?", ("this place is back in the map", current, now, now,
                                       row["id"]))
            stats["added"] += 1
            continue
        if current is None:
            continue                              # a file is newer than the map
        if row["status"] in _SETTLED:
            if current != row["site_hash"]:
                _reopen(con, row, "the code this verdict was about changed: this place, "
                                  "something its line goes through, or what the rule is "
                                  "about", now, stats)
            elif _evidence_changed(con, mcon, src, row["id"]):
                _reopen(con, row, "the lines cited for the verdict changed", now, stats)
            else:
                continue
        elif current != row["site_hash"]:
            # shown, then changed: what was shown is not what is there now
            con.execute("UPDATE model_checks SET served_at=NULL WHERE id=?", (row["id"],))
        con.execute("UPDATE model_checks SET site_hash=? WHERE id=?", (current, row["id"]))
    unmapped_now = {s_["file"] for s_ in sites if s_["kind"] == "unmapped" and s_.get("file")}
    for ident, row in existing.items():
        if ident not in seen_keys and row["status"] != "gone":
            rel = row["site_file"]
            if rel and row["site_kind"] != "unmapped" and rel not in unmapped_now \
                    and os.path.exists(os.path.join(src.root, rel)) and mcon.execute(
                        "SELECT 1 FROM files WHERE path=?", (rel,)).fetchone() is None:
                # the file left the map (ignored, too large) and no check on the
                # file itself replaces this one: it was never judged, it is not gone
                why = ("its file is no longer in the map (ignored or too large); it "
                       "cannot be shown or judged until the file is mapped again")
                if row["status"] != "open" or row["reopened"] != why:
                    con.execute("UPDATE model_checks SET status='open', reopened=?, "
                                "site_hash=NULL, served_at=NULL, updated_at=? WHERE id=?",
                                (why, now, row["id"]))
                continue
            con.execute("UPDATE model_checks SET status='gone', reopened=?, updated_at=? "
                        "WHERE id=?", (f"was {row['status']}: this place no longer "
                                       "calls / writes the subject in the map", now, row["id"]))
            _event(con, row["id"], "check_gone", {"previous_status": row["status"]}, now)
            stats["gone"] += 1
    con.execute("UPDATE model_check_sets SET synced_at=?, synced_build=? WHERE claim_id=?",
                (now, src.stamp(), cset["claim_id"]))
    _derive_claim(con, cset["claim_id"], now)


def _evidence_changed(con, mcon, src: _Source, check_id: str) -> bool:
    """Do the lines cited for a verdict still say what they said? A verdict
    may rest on code outside the checked function (the helper that validates
    the argument): when THAT changes, the verdict is void too. Lines that
    only moved are found again by their text."""
    from .refresh import _resolve_evidence
    for ev in con.execute(
            "SELECT e.* FROM model_check_evidence ce JOIN model_evidence e "
            "ON e.id=ce.evidence_id WHERE ce.check_id=?", (check_id,)).fetchall():
        if ev["status"] != "current":
            return True
        if not src.fresh(ev["file_path"]):
            continue                              # judged after the next build
        same = src.lines(ev["file_path"])
        if same is not None and "\n".join(
                same[ev["line_start"] - 1:ev["line_end"]]) == ev["content"]:
            continue                              # still there, word for word
        if _resolve_evidence(mcon, src.root, ev)["status"] != "current":
            # the function it sat in may only have been re-keyed (`name@LINE`
            # after a shift): look for the same text anywhere in the file
            if not ev["node_key"] or _resolve_evidence(
                    mcon, src.root, {**dict(ev), "node_key": None})["status"] != "current":
                return True
    return False


def _new_stats() -> dict:
    return {"added": 0, "reopened": 0, "gone": 0, "stale_files": set(),
            "missing_subjects": []}


def sync(map_db: Path, con=None) -> dict:
    """Bring every rule's checks in line with the current map and code: new
    callers / writers get a check, vanished ones are marked gone, and a
    verdict whose code changed is reopened. Safe to call any time."""
    map_db = Path(map_db)
    own = con is None
    con = con or _copen(map_db)
    mcon = ledger.open_map(map_db)
    stats = _new_stats()
    stale: set[str] = set()
    try:
        src = _Source(mcon, ledger._root(mcon, map_db))
        now = time.time()
        if own:
            con.execute("BEGIN IMMEDIATE")
        sets = con.execute("SELECT * FROM model_check_sets ORDER BY created_at, "
                           "claim_id").fetchall()
        stale = src.changed() if sets else set()
        if not stale:
            # with code newer than the map every line number is suspect:
            # nothing is added, reopened or marked gone until the next build
            stamp = src.stamp()
            for cset in sets:
                if cset["synced_build"] != stamp:
                    _sync_set(con, mcon, src, cset, now, stats)
        if own:
            con.commit()
    except Exception:
        if own:
            con.rollback()
        raise
    finally:
        mcon.close()
        if own:
            con.close()
    stats["stale_files"] = sorted(stale)
    return stats


# -- declaring a rule ----------------------------------------------------------------

def declare(map_db: Path, mode: str, about: str | list[str], text: str,
            text_limit: int | None = None) -> dict:
    """Record a rule and open one check per place that could break it.
    `about`: the function (assume) or the state variable(s) (invariant)."""
    map_db = Path(map_db)
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    abouts = [about] if isinstance(about, str) else list(about)
    abouts = [a.strip() for a in abouts if a and a.strip()]
    if not abouts or len((text or "").split()) < 3:
        raise ValueError("say what the rule is about and state the rule as a sentence")
    if mode == "callers" and len(abouts) != 1:
        raise ValueError("`assume` is about one function; declare one rule per function")
    text = text.strip()
    mcon = ledger.open_map(map_db)
    try:
        subjects = []
        for a in abouts:
            node = _subject(mcon, mode, a)
            if node["key"] not in [n["key"] for n in subjects]:
                subjects.append(node)
        subjects.sort(key=lambda n: n["key"])
        src = _Source(mcon, ledger._root(mcon, map_db))
        for node in subjects:
            if mode == "writers" and _meta(node["meta"]).get("constant"):
                raise ValueError(f"{node['key']} is a constant: nothing writes it")
        if src.changed():
            some = sorted(src.changed())
            raise ValueError(
                f"{len(some)} file(s) changed since the map was built ({', '.join(some[:4])}"
                + (", ..." if len(some) > 4 else "") + "): a caller or writer may be in "
                "them. Run `engram build` first")
        keys = [n["key"] for n in subjects]
        label = ", ".join(keys)
        now = time.time()
        con = _copen(map_db)
        try:
            con.execute("BEGIN IMMEDIATE")
            same = con.execute(
                "SELECT s.claim_id FROM model_check_sets s JOIN model_claims c "
                "ON c.id=s.claim_id WHERE s.mode=? AND s.subjects=? AND c.text=? "
                "AND c.status!='retired'", (mode, json.dumps(keys), text)).fetchone()
            if same is not None:
                claim_id = same["claim_id"]
                if text_limit:
                    con.execute("UPDATE model_check_sets SET text_limit=?, synced_build=NULL "
                                "WHERE claim_id=?", (int(text_limit), claim_id))
            else:
                claim_id = "claim-" + uuid.uuid4().hex
                con.execute(
                    "INSERT INTO model_claims(id, kind, about, text, status, created_at, "
                    "updated_at) VALUES(?,?,?,?,'unsupported',?,?)",
                    (claim_id, MODES[mode], label, text, now, now))
                _event(con, claim_id, "claim_recorded",
                       {"kind": MODES[mode], "about": label, "text": text,
                        "status": "unsupported", "checked_by": mode}, now)
                con.execute(
                    "INSERT INTO model_check_sets(claim_id, mode, subject_key, subjects, "
                    "subject_hash, created_at, synced_at, text_limit) VALUES(?,?,?,?,?,?,?,?)",
                    (claim_id, mode, label, json.dumps(keys), _subject_hash(src, subjects),
                     now, now, int(text_limit) if text_limit else None))
            stats = _new_stats()
            _sync_set(con, mcon, src, con.execute(
                "SELECT * FROM model_check_sets WHERE claim_id=?", (claim_id,)).fetchone(),
                now, stats)
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()
    finally:
        mcon.close()
    out = rule(map_db, claim_id)
    out["already_declared"] = same is not None
    return out


# -- reading -------------------------------------------------------------------------

def _check_dict(con, row) -> dict:
    out = {k: row[k] for k in row.keys()}
    out.update(json.loads(out.pop("detail")))
    out["evidence"] = [dict(r) for r in con.execute(
        "SELECT e.id, e.file_path, e.line_start, e.line_end, e.status FROM model_evidence e "
        "JOIN model_check_evidence ce ON ce.evidence_id=e.id WHERE ce.check_id=? "
        "ORDER BY e.file_path, e.line_start", (row["id"],))]
    return out


def _counts(rows) -> dict:
    counts = {s: 0 for s in ("open",) + _SETTLED + ("gone",)}
    for r in rows:
        counts[r["status"]] += 1
    return counts


def _rule(con, cset) -> dict:
    claim = con.execute("SELECT * FROM model_claims WHERE id=?", (cset["claim_id"],)).fetchone()
    rows = sorted(con.execute("SELECT * FROM model_checks WHERE claim_id=?",
                              (cset["claim_id"],)).fetchall(),
                  key=lambda r: (r["site_in"] or "", (json.loads(r["detail"])["lines"] or [0])[0],
                                 r["site_kind"], r["site_key"]))
    counts = _counts(rows)
    live = len(rows) - counts["gone"]
    if claim["status"] == "retired":
        state = "retired"
    elif counts["violated"]:
        state = "violated"
    elif live and counts["holds"] == live:
        state = "validated"
    else:
        state = "not validated"
    ruled_row = con.execute("SELECT value FROM model_check_state WHERE key=?",
                            ("ruled:" + cset["claim_id"],)).fetchone()
    return {"claim_id": cset["claim_id"], "kind": claim["kind"], "mode": cset["mode"],
            "ruled_out": json.loads(ruled_row["value"]) if ruled_row else [],
            "about": cset["subject_key"], "text": claim["text"],
            "claim_status": claim["status"], "state": state, "counts": counts,
            "checks": [_check_dict(con, r) for r in rows]}


def rule(map_db: Path, claim_id: str) -> dict:
    con = _copen(Path(map_db))
    try:
        cset = con.execute("SELECT * FROM model_check_sets WHERE claim_id=?",
                           (claim_id,)).fetchone()
        if cset is None:
            raise ValueError(f"no checked rule {claim_id}")
        return _rule(con, cset)
    finally:
        con.close()


def status(map_db: Path, rule_id: str | None = None, only: str | None = None) -> dict:
    """Every rule with its checks, after a sync."""
    map_db = Path(map_db)
    if only is not None and only not in ("open",) + _SETTLED + ("gone",):
        raise ValueError(f"unknown status {only!r}")
    stats = sync(map_db)
    con = _copen(map_db)
    try:
        rules = [_rule(con, s) for s in con.execute(
            "SELECT * FROM model_check_sets ORDER BY created_at, claim_id").fetchall()
            if rule_id is None or s["claim_id"] == rule_id]
    finally:
        con.close()
    if rule_id is not None and not rules:
        raise ValueError(f"no checked rule {rule_id}")
    if stats["stale_files"]:
        for r in rules:
            if r["state"] == "validated":
                r["state"] = "validated before the code changed; not confirmed"
    live = [r for r in rules if r["state"] != "retired"]
    total = {s: sum(r["counts"][s] for r in live) for s in ("open",) + _SETTLED + ("gone",)}
    if only is not None:
        for r in rules:
            r["checks"] = [c for c in r["checks"] if c["status"] == only]
    return {"rules": rules, "counts": total, "sync": stats}


def _find(con, check_id: str):
    row = con.execute("SELECT * FROM model_checks WHERE id=?", (check_id,)).fetchone()
    if row is not None:
        return row
    rows = con.execute("SELECT * FROM model_checks WHERE id LIKE ? ESCAPE '\\'",
                       (check_id.replace("\\", "\\\\").replace("%", "\\%")
                        .replace("_", "\\_") + "%",)).fetchall() if len(check_id) >= 10 else []
    if len(rows) == 1:
        return rows[0]
    raise ValueError(f"unknown check {check_id}" if not rows
                     else f"{check_id} matches {len(rows)} checks; give the full id")


def _excerpt(src: _Source, site: dict) -> tuple[list[tuple[int, int]], str]:
    """Source of a place, whole when it is short, else windows around the
    lines that use the subject. -> (line ranges shown, numbered text)."""
    lines = src.lines(site["file"]) if site.get("file") else None
    if not lines or not site.get("start"):
        return [], ""
    start, end = site["start"], min(site["end"] or site["start"], len(lines))
    if end - start + 1 <= _EXCERPT_LINES:
        ranges = [(start, end)]
    else:
        ranges = []
        for line in site["lines"] or [start]:
            lo, hi = max(start, line - _WINDOW), min(end, line + _WINDOW)
            if ranges and lo <= ranges[-1][1] + 1:
                ranges[-1] = (ranges[-1][0], max(hi, ranges[-1][1]))
            else:
                ranges.append((lo, hi))
        if ranges[0][0] > start:
            ranges.insert(0, (start, min(start + 5, ranges[0][0] - 1)))
        kept, total = [], 0
        for lo, hi in ranges:
            if total >= _EXCERPT_LINES:
                break
            hi = min(hi, lo + _EXCERPT_LINES - total - 1)
            kept.append((lo, hi))
            total += hi - lo + 1
        ranges = kept
    out = []
    marks = set(site["lines"] or [])
    prev = None
    for lo, hi in ranges:
        if prev is not None and lo > prev + 1:
            out.append(f"        ... lines {prev + 1}-{lo - 1} not shown ...")
        for i in range(lo, hi + 1):
            out.append(f"{'>' if i in marks else ' '}{i:6d}  {lines[i - 1]}")
        prev = hi
    if prev is not None and prev < end:
        out.append(f"        ... lines {prev + 1}-{end} not shown: `engram check show ID "
                   "--lines A-B` shows more; a verdict can only cite lines you were shown ...")
    return ranges, "\n".join(out)


def _card(map_db: Path, con, mcon, src: _Source, row, serve: bool, session: str,
          lines: tuple[int, int] | None = None) -> dict:
    cset = con.execute("SELECT * FROM model_check_sets WHERE claim_id=?",
                       (row["claim_id"],)).fetchone()
    claim = con.execute("SELECT * FROM model_claims WHERE id=?", (row["claim_id"],)).fetchone()
    card = _check_dict(con, row)
    subjects = [n for n in (_node(mcon, k) for k in json.loads(cset["subjects"]))
                if n is not None]
    card["rule"] = {"claim_id": claim["id"], "kind": claim["kind"], "mode": cset["mode"],
                    "about": cset["subject_key"], "text": claim["text"],
                    "subjects": [{"key": n["key"], "signature": n["signature"],
                                  "where": f"{n['path']}:{n['line_start']}"}
                                 for n in subjects]}
    rows = con.execute("SELECT status FROM model_checks WHERE claim_id=?",
                       (row["claim_id"],)).fetchall()
    card["rule"]["counts"] = _counts(rows)
    site = {"file": row["site_file"], "start": row["site_start"], "end": row["site_end"],
            "lines": card["lines"]}
    card["map_stale"] = bool(src.changed())
    ranges, text = _excerpt(src, site)
    if lines is not None and row["site_kind"] != "unmapped" and row["site_file"] \
            and row["site_start"]:
        lo, hi = max(row["site_start"], lines[0]), min(row["site_end"], lines[1])
        if lo > hi:
            raise ValueError(f"lines {lines[0]}-{lines[1]} are outside this check's function "
                             f"({row['site_file']}:{row['site_start']}-{row['site_end']})")
        hi = min(hi, lo + 400)
        all_lines = src.lines(row["site_file"]) or []
        ranges = [(lo, hi)]
        text = "\n".join(f"{'>' if i in (card['lines'] or []) else ' '}{i:6d}  {all_lines[i - 1]}"
                         for i in range(lo, min(hi, len(all_lines)) + 1))
    card["source"] = text
    card["shown"] = ranges
    if row["site_kind"] == "unmapped":
        parts = []
        about = card.get("files") or []
        word = cset["subject_key"].split("::")[-1].split(".")[-1].split("@")[0]
        rx_name = re.compile(r"(?<![\w$])" + re.escape(word) + r"(?![\w$])")
        ranges = []
        budget = 400
        for rel in about[:20]:
            file_lines = src.lines(rel) or []
            hits = [i for i, t in enumerate(file_lines, 1) if rx_name.search(t)]
            if lines is not None:
                if len(about) != 1:
                    raise ValueError("--lines needs a check about one file; this one is "
                                     "about " + ", ".join(about[:5]))
                shown_ranges = [(max(1, lines[0]), min(len(file_lines), lines[1], lines[0] + 400))]
            else:
                shown_ranges = []
                for h in hits:
                    lo, hi = max(1, h - 2), min(len(file_lines), h + 2)
                    if shown_ranges and lo <= shown_ranges[-1][1] + 1:
                        shown_ranges[-1] = (shown_ranges[-1][0], hi)
                    else:
                        shown_ranges.append((lo, hi))
            body_text, left = [], 0
            for lo, hi in shown_ranges:
                if budget <= 0:
                    left += sum(1 for h in hits if lo <= h <= hi)
                    continue
                full_hi = hi
                hi = min(hi, lo + budget - 1)
                left += sum(1 for h in hits if hi < h <= full_hi)
                budget -= hi - lo + 1
                body_text += [f"{'>' if i in hits else ' '}{i:6d}  {file_lines[i - 1]}"
                              for i in range(lo, hi + 1)] + ["        ..."]
                ranges.append((rel, lo, hi))
            if left:
                body_text.append(f"        ... {left} more use(s) not shown: `engram check "
                                 f"show {row['id']} --lines A-B` (a verdict can only cite "
                                 "lines you were shown)")
            parts.append(f"--- {rel}\n" + "\n".join(body_text))
        text = "\n".join(parts)
        card["source"] = text
        card["shown"] = ranges
    card["through_source"] = []
    for key in card.get("through") or []:
        macro = _node(mcon, key)
        if macro is None or not macro["path"]:
            continue
        macro_lines = src.lines(macro["path"]) or []
        lo, hi = _node_span(src, macro)
        hi = min(hi, lo + 60)
        card["through_source"].append({
            "key": key, "file": macro["path"], "start": lo, "end": hi,
            "text": "\n".join(f" {i:6d}  {macro_lines[i - 1]}" for i in range(lo, hi + 1)
                              if i <= len(macro_lines))})
    if serve and row["status"] != "gone":
        now = time.time()
        if lines is None:
            con.execute("UPDATE model_checks SET served_at=? WHERE id=?", (now, row["id"]))
            card["served_at"] = now
        shown = [r if len(r) == 3 else (row["site_file"], *r) for r in ranges
                 if len(r) == 3 or row["site_file"]]
        shown += [(t["file"], t["start"], t["end"]) for t in card["through_source"]]
        for rel, lo, hi in shown:
            con.execute("INSERT INTO seen VALUES (?,?,?,?,?,?,?)",
                        (rel, lo, hi, ledger._file_hash(os.path.join(src.root, rel)), now,
                         session, "check"))
    return card


def show_check(map_db: Path, check_id: str, session: str = "",
               lines: tuple[int, int] | None = None) -> dict:
    """One check with its source. `lines=(a, b)`: that part of a long function
    instead of the default windows around the call line."""
    map_db = Path(map_db)
    sync(map_db)
    con = _copen(map_db)
    mcon = ledger.open_map(map_db)
    try:
        src = _Source(mcon, ledger._root(mcon, map_db))
        card = _card(map_db, con, mcon, src, _find(con, check_id), True, session, lines)
        con.commit()
        return card
    finally:
        mcon.close()
        con.close()


def next_check(map_db: Path, rule_id: str | None = None, scope: str | None = None,
               session: str = "") -> dict:
    """The most important check that still needs a verdict, with its source."""
    map_db = Path(map_db)
    stats = sync(map_db)
    con = _copen(map_db)
    mcon = ledger.open_map(map_db)
    try:
        src = _Source(mcon, ledger._root(mcon, map_db))
        rows = con.execute(
            "SELECT c.*, s.subjects, s.created_at set_created FROM model_checks c "
            "JOIN model_check_sets s ON s.claim_id=c.claim_id "
            "JOIN model_claims m ON m.id=c.claim_id "
            "WHERE c.status IN ('open','unclear') AND m.status!='retired'").fetchall()
        if rule_id is not None:
            if con.execute("SELECT 1 FROM model_check_sets WHERE claim_id=?",
                           (rule_id,)).fetchone() is None:
                raise ValueError(f"no checked rule {rule_id}")
            rows = [r for r in rows if r["claim_id"] == rule_id]
        if scope:
            scope = scope.strip().rstrip("/")
            rows = [r for r in rows if (r["site_file"] or "") == scope
                    or (r["site_file"] or "").startswith(scope + "/")]
        if not rows:
            left = con.execute(
                "SELECT COUNT(*) FROM model_checks c JOIN model_claims m ON m.id=c.claim_id "
                "WHERE c.status IN ('open','unclear') AND m.status!='retired'").fetchone()[0]
            return {"status": "empty", "sync": stats, "remaining_elsewhere": left,
                    "message": ("No check is waiting for a verdict"
                                + (" in this selection" if (rule_id or scope) and left else "")
                                + ".")}

        def order(r):
            detail = json.loads(r["detail"])
            subject = _node(mcon, json.loads(r["subjects"])[0])
            site = {"kind": r["site_kind"], "file": r["site_file"], "how": detail["how"],
                    "entry": detail.get("entry"), "last": detail.get("last")}
            return (r["status"] != "open",
                    -_priority(site, subject["path"] if subject is not None else None,
                               bool(r["reopened"])),
                    r["set_created"], r["site_in"] or "",
                    (detail["lines"] or [0])[0], r["site_key"], r["id"])
        row = min(rows, key=order)
        card = _card(map_db, con, mcon, src, row, True, session)
        con.commit()
        card["status_line"] = "selected"
        card["waiting"] = len(rows)
        card["sync"] = stats
        return card
    finally:
        mcon.close()
        con.close()


# -- verdicts ------------------------------------------------------------------------

def resolve_check(map_db: Path, check_id: str, verdict: str, note: str,
                  evidence: list[str] | tuple[str, ...] = ()) -> dict:
    map_db = Path(map_db)
    if verdict not in VERDICTS:
        raise ValueError(f"verdict must be one of {', '.join(VERDICTS)}")
    if len(re.findall(r"[^\W\d_]{2,}", note or "")) < 3:
        raise ValueError("a verdict needs a note: say in a sentence why it holds, how it is "
                         "violated, or what is missing")
    sync(map_db)
    mcon = ledger.open_map(map_db)
    try:
        root = ledger._root(mcon, map_db)
        src = _Source(mcon, root)
        con = _copen(map_db)
        try:
            con.execute("BEGIN IMMEDIATE")
            row = _find(con, check_id)
            claim = con.execute("SELECT * FROM model_claims WHERE id=?",
                                (row["claim_id"],)).fetchone()
            cset = con.execute("SELECT * FROM model_check_sets WHERE claim_id=?",
                               (row["claim_id"],)).fetchone()
            if claim["status"] == "retired":
                raise ValueError("the rule this check belongs to is retired")
            if row["status"] == "gone":
                raise ValueError("this place no longer calls / writes the subject: "
                                 "nothing to judge")
            if row["served_at"] is None or row["served_at"] < row["opened_at"]:
                raise ValueError(
                    f"look at it first: `engram check show {row['id']}` "
                    + ("(it was reopened: " + row["reopened"] + ")" if row["reopened"] else
                       "(a verdict needs the code to have been shown)"))
            if src.changed():
                some = sorted(src.changed())
                raise ValueError(
                    f"{', '.join(some[:4])}{' ...' if len(some) > 4 else ''} changed since "
                    "the map was built; run `engram build`, then look at the check again")
            if row["site_hash"] is None:
                raise ValueError("the code of this check cannot be read right now; run "
                                 "`engram build`, then look at the check again")
            captured = [capture_evidence(mcon, root, ref) for ref in evidence]
            if verdict in ("holds", "violated"):
                if not captured:
                    raise ValueError(f"`{verdict}` needs --evidence FILE:LINE: the lines "
                                     "that show it")
                code = src.code_lines(row["site_file"]) if row["site_file"] else None

                detail_now = json.loads(row["detail"])
                if detail_now.get("never_holds") and verdict == "holds":
                    raise ValueError(
                        "this check stands for lines that have no check of their own: it "
                        "cannot hold. Declare the rule again with a higher --text-limit, or "
                        "leave it unclear")
                if row["site_kind"] == "unmapped":
                    about_files = detail_now.get("files") or []
                    mine = [e for e in captured if e["file_path"] in about_files]
                    if not mine:
                        raise ValueError(
                            f"`{verdict}` here needs a cited line of the file(s) this check "
                            f"is about: {', '.join(about_files[:5])}")

                    def was_shown(e) -> bool:
                        rows_ = con.execute(
                            "SELECT line_start, line_end FROM seen WHERE file=? AND "
                            "COALESCE(via, '') != 'cli' AND (file_hash IS NULL OR file_hash=?)",
                            (e["file_path"], ledger._file_hash(
                                os.path.join(src.root, e["file_path"])))).fetchall()
                        return all(any(a["line_start"] <= i <= a["line_end"] for a in rows_)
                                   for i in range(e["line_start"], e["line_end"] + 1))
                    if not any(was_shown(e) for e in mine):
                        raise ValueError(
                            "the cited lines were never shown to you: `engram check show "
                            f"{row['id']} --lines A-B` shows any part of the file")
                # also after a detour through `unclear`: a place once reported broken
                # holds again only when its hypothesis was proven or refuted
                if verdict == "holds" and row["gap_id"]:
                    gap_row = con.execute("SELECT status FROM model_gaps WHERE id=?",
                                          (row["gap_id"],)).fetchone()
                    if gap_row is not None and gap_row["status"] == "open":
                        raise ValueError(
                            f"this check was judged violated and its hypothesis "
                            f"{row['gap_id']} is still open: prove or refute that first "
                            "(engram model resolve), then change the verdict")
                if row["site_kind"] in _RANGED and not any(
                        e["file_path"] == row["site_file"]
                        and e["line_start"] >= row["site_start"]
                        and e["line_end"] <= row["site_end"]
                        and (code is None or any(
                            re.search(r"\w", code[i - 1])
                            for i in range(e["line_start"], min(e["line_end"], len(code)) + 1)))
                        for e in captured):
                    raise ValueError(
                        f"`{verdict}` on {row['site_in']} needs at least one citation that "
                        f"lies inside it ({row['site_file']}:{row['site_start']}-"
                        f"{row['site_end']}) and is code, not a comment: point at the call "
                        "/ the write this verdict is about. Cite the lines elsewhere that "
                        "the verdict rests on too: cited lines are watched for changes")
                if row["site_kind"] in _RANGED:
                    file_hash = ledger._file_hash(os.path.join(src.root, row["site_file"]))
                    seen_rows = con.execute(
                        "SELECT line_start, line_end FROM seen WHERE file=? AND "
                        "(file_hash IS NULL OR file_hash=?) AND COALESCE(via, '') != 'cli'",
                        (row["site_file"], file_hash)).fetchall()
                    inside = [e for e in captured if e["file_path"] == row["site_file"]
                              and e["line_start"] >= row["site_start"]
                              and e["line_end"] <= row["site_end"]]
                    marked = [n for n in (detail_now.get("lines") or [])
                              if row["site_start"] <= n <= row["site_end"]]
                    if not all(any(a["line_start"] <= n <= a["line_end"] for a in seen_rows)
                               for n in marked):
                        raise ValueError(
                            "the line this check is about (line "
                            + ", ".join(str(n) for n in marked) + ") was never shown to you: "
                            f"`engram check show {row['id']}` first")
                    if not any(all(any(a["line_start"] <= i <= a["line_end"] for a in seen_rows)
                                   for i in range(e["line_start"], e["line_end"] + 1))
                               for e in inside):
                        raise ValueError(
                            "the cited lines of this function were never shown to you: read "
                            f"them first (`engram check show {row['id']} --lines A-B`), then "
                            "give the verdict")
            now = time.time()
            con.execute("DELETE FROM model_check_evidence WHERE check_id=?", (row["id"],))
            evidence_ids = []
            for item in captured:
                evidence_id = _insert_evidence(con, item, now)
                evidence_ids.append(evidence_id)
                con.execute("INSERT INTO model_check_evidence(check_id, evidence_id) "
                            "VALUES(?,?)", (row["id"], evidence_id))
            gap_id = row["gap_id"]
            if verdict == "violated":
                gap_open = gap_id and con.execute(
                    "SELECT 1 FROM model_gaps WHERE id=? AND status='open'",
                    (gap_id,)).fetchone()
                if not gap_open:
                    at = (json.loads(row["detail"])["lines"] or [row["site_start"]])[0]
                    where = (f"{row['site_in']} ({row['site_file']}:{at})"
                             if row["site_in"] and row["site_file"]
                             else row["site_key"] or row["site_kind"])
                    gap_id = _insert_gap(
                        con, "conflict", row["site_in"] or cset["subject_key"],
                        f"Rule on {cset['subject_key']} — \"{claim['text']}\" — is reported "
                        f"broken at {where}: {note.strip()} Can an attacker reach this with "
                        "the breaking value? Prove it by running it, or refute it.", now)
                    con.execute("INSERT INTO model_gap_links(gap_id, claim_id, dependency) "
                                "VALUES(?,?,'contradicts')", (gap_id, claim["id"]))
                    for evidence_id in evidence_ids:
                        con.execute("INSERT INTO model_gap_links(gap_id, evidence_id, "
                                    "dependency) VALUES(?,?,'depends_on')",
                                    (gap_id, evidence_id))
            con.execute(
                "UPDATE model_checks SET status=?, note=?, gap_id=?, "
                "updated_at=?, resolved_at=? WHERE id=?",
                (verdict, note.strip(), gap_id, now, now, row["id"]))
            _event(con, row["id"], "check_resolved",
                   {"previous_status": row["status"], "verdict": verdict,
                    "note": note.strip(), "evidence_ids": evidence_ids, "gap_id": gap_id}, now)
            _derive_claim(con, claim["id"], now)
            card = _check_dict(con, con.execute("SELECT * FROM model_checks WHERE id=?",
                                                (row["id"],)).fetchone())
            card["rule"] = {k: v for k, v in _rule(con, cset).items() if k != "checks"}
            con.commit()
            return card
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()
    finally:
        mcon.close()


def open_count(map_db: Path) -> int:
    """Checks waiting for a verdict (no sync: a cheap hint for other commands)."""
    path = ledger.ledger_path(Path(map_db))
    if not path.exists():
        return 0
    import sqlite3
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        if not has_checks(con):
            return 0
        return con.execute(
            "SELECT COUNT(*) FROM model_checks c JOIN model_claims m ON m.id=c.claim_id "
            "WHERE c.status IN ('open','unclear') AND m.status!='retired'").fetchone()[0]
    except sqlite3.Error:
        return 0
    finally:
        con.close()


# -- text ----------------------------------------------------------------------------

def _how_text(how: list[dict]) -> str:
    parts = []
    for h in how:
        word = _CONF_WORD.get(h.get("confidence") or "", h.get("confidence") or "")
        rel = {"calls": "calls it", "calls_slot": f"calls it through {h.get('via')}",
               "registers": "hands it out as a pointer / callback",
               "guarded_by": "runs it as a guard",
               "writes": f"writes {h.get('via') or 'it'}",
               "may_call": f"reachable through {h.get('via')}",
               "entry": f"reachable from outside ({h.get('via')})",
               "raw storage": f"raw storage access ({h.get('via')})",
               "recursion": "uses its own name here (recursion or an overload)",
               "not in the map": f"used in {h.get('via')}, a file the map does not cover",
               "text": "spells the name; the map has no link for this line"}.get(
                   h["relation"], h["relation"])
        parts.append(rel if h["relation"] in ("text", "recursion", "not in the map") or not word
                     else f"{rel} [{word}]")
    return "; ".join(dict.fromkeys(parts))


def _counts_text(counts: dict) -> str:
    return ", ".join(f"{counts[s]} {s}" for s in ("open",) + _SETTLED + ("gone",) if counts[s])


def _sync_text(stats: dict) -> list[str]:
    out = []
    if stats.get("added") or stats.get("reopened") or stats.get("gone"):
        out.append(f"since last time: {stats['added']} new, {stats['reopened']} reopened "
                   f"(code changed), {stats['gone']} gone")
    if stats.get("stale_files"):
        out.append("MAP OUT OF DATE: " + ", ".join(stats["stale_files"][:6])
                   + (f" and {len(stats['stale_files']) - 6} more"
                      if len(stats["stale_files"]) > 6 else "")
                   + " changed since the build. A new caller or writer may be in them and "
                     "is NOT listed. Run `engram build` (verdicts are blocked until then)")
    for key in stats.get("missing_subjects", []):
        out.append(f"SUBJECT GONE: {key} is no longer in the map; retire its rule or "
                   "declare it again on the new name")
    return out


def render_rule(data: dict) -> str:
    c = data["counts"]
    out = [f"RULE {data['claim_id']}  [{data['kind']}, {data['state'].upper()}]",
           f"  about {data['about']}",
           f"  \"{data['text']}\"",
           f"  checks: {_counts_text(c) or 'none'}"]
    for chk in data["checks"]:
        where = (f"{chk['site_in']}  ({chk['site_file']}:"
                 f"{(chk['lines'] or [chk['site_start']])[0]})"
                 if chk["site_in"] and chk["site_file"]
                 and chk["site_kind"] not in ("outside", "unlisted", "slot", "unmapped")
                 else {"outside": "(any outside caller)",
                       "slot": f"(through {chk['site_key'].replace('slot::', '')}: no caller "
                               "in the map)",
                       "unlisted": "(what the map cannot list)",
                       "unmapped": f"(outside the map: {chk['site_file'] or 'mentions'})"}.get(
                           chk["site_kind"], chk["site_key"] or chk["site_kind"]))
        out.append(f"  {chk['id']} [{chk['status']}] {where}"
                   + (f" — {_how_text(chk['how'])}" if chk["how"] else ""))
        if chk["status"] in _SETTLED and chk["note"]:
            out.append(f"      {chk['note']}")
        if chk["reopened"] and chk["status"] in ("open", "gone"):
            out.append(f"      {chk['reopened']}")
    if data.get("ruled_out"):
        why: dict[str, list[str]] = {}
        for rel, line, reason in data["ruled_out"]:
            why.setdefault(reason, []).append(f"{rel}:{line}")
        out.append(f"  not listed: {len(data['ruled_out'])} line(s) spell the name and were "
                   "ruled out as something else")
        for reason, where in sorted(why.items()):
            out.append(f"      {len(where)} x {reason}: " + ", ".join(where[:6])
                       + (" ..." if len(where) > 6 else ""))
    if data.get("already_declared"):
        out.append("  (this rule was already declared: nothing new was created)")
    if c["open"] or c["unclear"]:
        out.append(f"next: engram check next --rule {data['claim_id']}")
    return "\n".join(out)


def render_status(data: dict) -> str:
    if not data["rules"]:
        return ("NO CHECKED RULES\ndeclare one:  engram check assume --about FUNCTION "
                "--text 'what every caller must keep'\n"
                "              engram check invariant --about STATE_VAR --text "
                "'what must stay true'")
    out = [f"CHECKS  {len(data['rules'])} rules: {_counts_text(data['counts']) or 'no checks'}"]
    out += _sync_text(data["sync"])
    for r in data["rules"]:
        out.append("")
        out.append(render_rule(r))
    return "\n".join(out)


def render_card(card: dict) -> str:
    if card.get("status") == "empty":
        out = ["NO CHECK WAITING", card["message"]]
        if card.get("remaining_elsewhere"):
            out.append(f"{card['remaining_elsewhere']} are waiting outside this selection.")
        return "\n".join(out + _sync_text(card.get("sync", {})))
    rule_ = card["rule"]
    c = rule_["counts"]
    out = [f"CHECK {card['id']}  [{card['status']}]"
           + (f"   {card['waiting']} waiting" if card.get("waiting") else "")]
    out += _sync_text(card.get("sync", {}))
    out.append(f"RULE  ({rule_['kind']})  \"{rule_['text']}\"")
    for sub in rule_["subjects"]:
        out.append(f"  about {sub['key']}  ({sub['where']})"
                   + (f"   {sub['signature']}" if sub.get("signature") else ""))
    out.append(f"  this rule's checks: {_counts_text(c)}")
    if card["site_in"] and card["site_file"]:
        out.append(f"PLACE {card['site_in']}  ({card['site_file']}:"
                   f"{card['site_start']}-{card['site_end']})")
    elif card["site_key"]:
        out.append(f"PLACE {card['site_key']}")
    if card["how"]:
        out.append(f"  {_how_text(card['how'])}")
    if card["lines"]:
        out.append("  THIS check is about the line marked >: "
                   + ", ".join(str(n) for n in card["lines"]))
    if card.get("others"):
        out.append("  the same function also uses it at line "
                   + ", ".join(str(n) for n in card["others"])
                   + " (each has its own check)")
    if card.get("reopened"):
        out.append(f"  OPEN AGAIN: {card['reopened']}")
    if card.get("note") and card["status"] in _SETTLED:
        out.append(f"  last verdict note: {card['note']}")
    out.append(f"QUESTION  {card['question']}")
    if card["site_kind"] == "caller" and card["site_in"]:
        out.append(f"  If the answer depends on what the callers of "
                   f"{card['site_in'].split('::')[-1]} pass in, do not guess: state it as "
                   f"a rule on that function (engram check assume --about "
                   f"{card['site_in']} --text '...') and close this one as unclear until "
                   "that rule is validated.")
    if card.get("map_stale"):
        out.append("  (this file changed since the map was built: run `engram build` first)")
    if card.get("source"):
        out.append("SOURCE" + (f" {card['site_file']}" if card.get("site_file") else ""))
        out.append(card["source"])
    for t in card.get("through_source") or []:
        out.append(f"THE LINE GOES THROUGH {t['key']}  ({t['file']}:{t['start']}); "
                   "its text is part of what you judge:")
        out.append(t["text"])
    inside = (f" (at least one line inside {card['site_file']}:{card['site_start']}-"
              f"{card['site_end']})" if card["site_kind"] in _RANGED else "")
    out.append(f"VERDICT  engram check resolve {card['id']} --verdict holds|violated|unclear "
               f"--note '...' --evidence FILE:LINE{inside}")
    return "\n".join(out)


def render_verdict(card: dict) -> str:
    rule_ = card["rule"]
    out = [f"{card['id']} -> {card['status']}",
           f"rule {rule_['claim_id']} is now {rule_['state'].upper()}: "
           f"{_counts_text(rule_['counts'])}"]
    if card["status"] == "violated" and card.get("gap_id"):
        out.append(f"hypothesis opened: {card['gap_id']} (prove or refute it; "
                   "`engram model next` will bring it up)")
    if rule_["counts"]["open"] or rule_["counts"]["unclear"]:
        out.append(f"next: engram check next --rule {rule_['claim_id']}")
    return "\n".join(out)
