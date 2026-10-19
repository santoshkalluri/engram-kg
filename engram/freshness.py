"""Map freshness: one line saying which map answered, when it was built, and
whether the code that built it is still the code reading it.

A map answers with file:line facts; a map built by an older extractor answers
with the same confidence as a fresh one unless it says otherwise. Stdlib +
sqlite only, and no package imports at module load: the hook can call
describe() with a raw sqlite3 connection.
"""

from __future__ import annotations

import functools
import os
import shlex
import sqlite3
import time


@functools.lru_cache(maxsize=1)
def _current() -> tuple[str, str] | None:
    """(extractor, linker) fingerprints of the running engram code, computed
    once per process. None when the build code cannot be imported here."""
    try:
        from .pipeline import code_fingerprints
        return code_fingerprints()
    except Exception:
        return None


def _conn(con_or_store) -> sqlite3.Connection:
    return getattr(con_or_store, "conn", con_or_store)


def _meta(con: sqlite3.Connection, key: str) -> str | None:
    try:
        row = con.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    except sqlite3.Error:
        return None
    return row[0] if row else None


def _root(con: sqlite3.Connection) -> str:
    root = _meta(con, "root")
    if root:
        return root
    try:                                   # <root>/.engram/engram.db
        for row in con.execute("PRAGMA database_list"):
            if row[1] == "main" and row[2]:
                return os.path.dirname(os.path.dirname(row[2]))
    except sqlite3.Error:
        pass
    return "?"


def describe(con_or_store) -> str:
    """`[map ROOT, built YYYY-MM-DD HH:MM, extractor current|STALE|unknown]`"""
    con = _conn(con_or_store)
    root = _root(con)
    try:
        built = time.strftime("%Y-%m-%d %H:%M",
                              time.localtime(float(_meta(con, "last_build"))))
    except (TypeError, ValueError, OverflowError, OSError):
        built = "?"
    ex, ln = _meta(con, "extractor_fingerprint"), _meta(con, "linker_fingerprint")
    cur = _current()
    rebuild = f"code changed since the build — rebuild with `engram build {shlex.quote(root)}`"
    if ex is None and ln is None:
        state = "extractor unknown (built by an older engram)"
    elif cur is None:
        state = "extractor unchecked (engram build code not importable here)"
    elif ex != cur[0]:
        state = ("extractor unknown (built by an older engram)" if ex is None
                 else f"extractor STALE: {rebuild}")
    elif ln != cur[1]:
        state = ("linker unknown (built by an older engram)" if ln is None
                 else f"linker STALE: {rebuild}")
    else:
        state = "extractor current"
    return f"[map {root}, built {built}, {state}]"


def staleness(con_or_store) -> str:
    """Short form for one-line headers: "" when the map matches the running
    code, else " [extractor STALE: code changed since the build]" (or unknown)."""
    line = describe(con_or_store)
    if line.endswith("extractor current]"):
        return ""
    state = line.rsplit(", ", 1)[-1].rstrip("]")
    return " [" + state.split(":")[0] + ("]" if ":" not in state else
                                        ": code changed since the build]")
