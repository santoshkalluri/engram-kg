"""Registry of built maps, so a copy of the source without its own map can
still be served — but only when it is provably the SAME code.

A map answers with file:line facts. Served to a copy whose files differ (another
kernel version, local edits), those facts would be wrong and stated as fact. So:

  * every build records its map in ~/.engram/maps.json (root + a few anchor
    files with their sizes, used to spot "this folder looks like that map");
  * a folder with no covering map is matched against the registry; a look-alike
    copy is checked file by file IN THE BACKGROUND (same file list, same sizes,
    same sha256 for every file the map holds);
  * only a copy verified IDENTICAL is served from the other map. A copy that
    differs gets a one-line "closest map differs in N files — build here".

Trust: a `.engram/engram.db` found on disk is used only when this registry
holds a record of exactly that map (same path, same root, same build time)
and its root is the map's own tree. `engram build` on this machine writes the
record; nothing else does. A map that arrived with the code (a cloned repo)
is never used, so its contents never reach an agent and its `root` never
picks what gets run or rebuilt.

stdlib only: the hook imports this module.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import shlex
import sqlite3
import stat
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

N_ANCHORS = 32
ANCHORS_V = 2                         # bump when the anchor choice changes
MAX_PARALLEL_CHECKS = 3
CHECK_STALE_SECONDS = 4 * 3600        # a "checking" entry older than this is restarted


def home() -> Path:
    return Path(os.environ.get("ENGRAM_HOME", Path.home() / ".engram"))


def _path() -> Path:
    return home() / "maps.json"


@contextmanager
def _locked():
    home().mkdir(parents=True, exist_ok=True)
    with open(home() / "maps.lock", "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def load() -> dict:
    try:
        data = json.loads(_path().read_text())
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    data.setdefault("maps", {})
    data.setdefault("copies", {})
    return data


def _save(data: dict) -> None:
    tmp = _path().with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
    os.replace(tmp, _path())


def _ro(db: Path) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=2)
    con.row_factory = sqlite3.Row
    return con


def _meta(con: sqlite3.Connection, key: str) -> str | None:
    row = con.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row[0] if row else None


def registered(db: Path, data: dict | None = None) -> tuple[str, float] | None:
    """(root, built) of `db` when this machine's registry holds a record of
    exactly this map: same resolved path, same root, same build time. Only
    `engram build` here writes such a record."""
    try:
        db = Path(db).resolve()
        info = (load() if data is None else data)["maps"].get(str(db))
        if not info:
            return None
        con = _ro(db)
        try:
            root = _meta(con, "root")
            built = float(_meta(con, "last_build") or 0)
        finally:
            con.close()
    except (OSError, sqlite3.Error, ValueError):
        return None
    # no root row: never trusted, even if registered (the old register-on-first-
    # use filled in the map's own folder, so a planted db got a matching root free)
    if not root or root != info.get("root") or built != info.get("built"):
        return None
    return root, built


def trusted(db: Path, data: dict | None = None) -> tuple[str, float] | None:
    """(root, built) when `db` may answer for the tree it sits in: registered
    (see `registered`) AND its root is that tree (`<root>/.engram/engram.db`).
    A map copied into another tree is not; registry.lookup serves such a copy
    only after verifying it file by file."""
    got = registered(db, data)
    if got is None or not os.path.isabs(got[0]):
        return None
    # the folder it was FOUND in, not where a symlink leads: `.engram` (or
    # engram.db) linked to another tree's map is not this tree's map, while a
    # tree's own `.engram` linked to another disk still is
    if os.path.realpath(got[0]) != os.path.realpath(Path(db).parent.parent):
        return None
    return got


def nearest_map(start: Path) -> tuple[Path | None, Path | None]:
    """(nearest trusted `.engram/engram.db` covering `start`, nearest map found
    on the way that is NOT trusted, or None)."""
    cur = Path(start).resolve()
    data = None
    untrusted = None
    for p in (cur, *cur.parents):
        cand = p / ".engram" / "engram.db"
        if cand.is_file():
            data = load() if data is None else data
            if trusted(cand, data):
                return cand, untrusted
            untrusted = untrusted or cand
    return None, untrusted


_UNSAFE = re.compile("[\x00-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202e\u2060-\u2069\ufeff]")


def clean(value, cap: int = 200) -> str:
    """One line of plain text: control / line-separator / bidi characters and
    runs of whitespace become single spaces, capped at `cap` characters."""
    s = " ".join(_UNSAFE.sub(" ", "" if value is None else str(value)).split())
    return s if len(s) <= cap else s[:cap - 3] + "..."


def untrusted_note(db: Path) -> str:
    """The one line said when a map on disk is not used."""
    return (f"[engram] The map at {clean(db)} is NOT used: `engram build` on this "
            f"machine did not write it for this folder (or it changed since), and a map "
            f"that came with the code could say anything. For map facts, build your "
            f"own: `engram build {shlex.quote(clean(Path(db).parent.parent))}`.")


def map_info(db: Path) -> dict | None:
    """Registry record of one map: root, build time, anchors (evenly spread
    files with their sizes)."""
    try:
        con = _ro(db)
        try:
            root = _meta(con, "root") or str(db.parent.parent)
            built = float(_meta(con, "last_build") or 0)
            rows = con.execute("SELECT path, size FROM files ORDER BY path").fetchall()
        finally:
            con.close()
    except (sqlite3.Error, ValueError):
        return None
    if not rows:
        return None
    step = max(1, len(rows) // N_ANCHORS)
    anchors = [[r["path"], r["size"]] for r in rows[step // 2::step]][:N_ANCHORS]
    return {"db": str(db), "root": root, "built": built, "n_files": len(rows),
            "anchors": anchors, "anchors_v": ANCHORS_V}


def register(db: Path) -> None:
    """Record (or refresh) a map. Never raises: a build must not fail over this."""
    try:
        db = Path(db).resolve()
        info = map_info(db)
        if info is None:
            return
        with _locked():
            data = load()
            changed = _forget_missing(data)      # prune deleted maps on every build
            if data["maps"].get(str(db)) != info:
                data["maps"][str(db)] = info
                changed = True
            if changed:
                _save(data)
    except Exception:
        pass


def _forget_missing(data: dict) -> bool:
    gone = [k for k in data["maps"] if not Path(k).is_file()]
    for k in gone:
        del data["maps"][k]
    stale = [k for k, c in data["copies"].items() if c.get("db") in gone]
    for k in stale:
        del data["copies"][k]
    return bool(gone or stale)


# -- matching a folder against registered maps ------------------------------------

def _anchor_score(root: Path, anchors: list) -> tuple[int, int]:
    """(anchors present at the same path, of those: same size)."""
    present = same = 0
    for rel, size in anchors:
        try:
            st = (root / rel).stat()
        except OSError:
            continue
        present += 1
        same += st.st_size == size
    return present, same


@dataclass
class Match:
    kind: str          # "identical" | "checking" | "differs" | "none"
    db: Path | None = None
    root: str = ""     # the COPY's root (facts are read relative to it)
    map_root: str = ""
    built: float = 0.0  # when the copy was proven identical (staleness clock)
    ndiff: int = 0
    examples: tuple = ()


def _copy_key(copy_root: Path, db: str) -> str:
    return f"{copy_root}|{db}"


def lookup(start: Path, start_check: bool = True) -> Match:
    """Find a registered map that is a copy of the code at `start` (a folder
    with no covering map). Every look-alike is considered — two kernel versions
    can share every sampled file — and a look-alike whose sampled files all
    match is checked in the background when `start_check`."""
    data = load()
    start = Path(start)
    chain = [start, *start.parents][:-1] or [start]      # never the filesystem root
    cands = []
    for dbs, info in data["maps"].items():
        anchors = info.get("anchors") or []
        if not anchors:
            continue
        for cand in chain:
            if str(cand) == info.get("root"):
                break                                    # the map's own tree
            present, same = _anchor_score(cand, anchors)
            if present * 2 < len(anchors):
                continue
            cands.append((same == len(anchors), same, info.get("built", 0), cand, dbs, info))
            break                                        # deepest look-alike for this map
    if not cands:
        return Match("none")
    cands.sort(key=lambda c: c[:3], reverse=True)
    verdicts = []                                        # (cand, rec | None, built_now)
    for c in cands:
        db = Path(c[4])
        try:
            con = _ro(db)
            try:
                built_now = float(_meta(con, "last_build") or 0)
            finally:
                con.close()
        except (sqlite3.Error, ValueError):
            continue
        rec = data["copies"].get(_copy_key(c[3], c[4]))
        if rec and rec.get("map_built") != built_now:
            rec = None                                   # the map was rebuilt since
        if rec and rec["status"] == "checking" and \
                time.time() - rec.get("started", 0) >= CHECK_STALE_SECONDS:
            rec = None                                   # a check that died
        verdicts.append((c, rec, built_now))

    def base(c):
        return dict(db=Path(c[4]), root=str(c[3]), map_root=c[5].get("root", ""))
    for c, rec, _b in verdicts:
        if rec and rec["status"] == "identical":
            return Match("identical", built=rec.get("verified", 0), **base(c))
    pending = [(c, rec, b) for c, rec, b in verdicts
               if c[0] and (rec is None or rec["status"] == "checking")]
    if pending:
        if start_check:
            for c, rec, b in pending[:MAX_PARALLEL_CHECKS]:
                if rec is None:
                    _start_check(c[3], Path(c[4]), b)
        return Match("checking", **base(pending[0][0]))
    if not verdicts:
        return Match("none")
    # nothing identical: name the closest map (fewest differing files)
    def closeness(v):
        c, rec, _b = v
        return (0, rec.get("ndiff", 0)) if rec and rec.get("ndiff", -1) >= 0 \
            else (1, -c[1])
    c, rec, _b = min(verdicts, key=closeness)
    if rec and rec["status"] == "differs":
        return Match("differs", ndiff=rec.get("ndiff", 0),
                     examples=tuple(rec.get("examples", [])), **base(c))
    odd = []                                             # sampled files already differ
    for rel, size in c[5]["anchors"]:
        try:
            if (c[3] / rel).stat().st_size != size:
                odd.append(f"{rel} (size)")
        except OSError:
            odd.append(f"{rel} (only in map)")
    return Match("differs", ndiff=-1, examples=tuple(odd[:5]), **base(c))


def _start_check(copy_root: Path, db: Path, built: float) -> None:
    with _locked():
        data = load()
        key = _copy_key(copy_root, str(db))
        rec = data["copies"].get(key)
        if rec and rec.get("status") == "checking" and rec.get("map_built") == built and \
                time.time() - rec.get("started", 0) < CHECK_STALE_SECONDS:
            return
        data["copies"][key] = {"root": str(copy_root), "db": str(db), "status": "checking",
                               "map_built": built, "started": time.time()}
        _save(data)
    subprocess.Popen(
        ["nice", "-n", "10", sys.executable, "-m", "engram.registry", "check",
         str(copy_root), str(db)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])})


# -- the exact-copy check ------------------------------------------------------------

@dataclass
class _OnDisk:
    path: Path
    size: int


def compare(copy_root: Path, db: Path) -> tuple[int, list[str]]:
    """Files that differ between the copy and the map (the copy scanned with the
    same rules a build would use): missing, extra, other size, other sha256."""
    from .scan import scan, sha256_file
    con = _ro(db)
    try:
        held = {r["path"]: (r["sha256"], r["size"])
                for r in con.execute("SELECT path, sha256, size FROM files")}
    finally:
        con.close()
    seen = {f.rel: f for f in scan(copy_root).files}
    # a file the map holds that this copy's own rules would skip (no .git here,
    # so the kernel's `tags` ignore rule hides a tracked tags/ dir) still counts
    # as the same when it is on disk with the same size; content is hashed below
    for p in set(held) - set(seen):
        f = copy_root / p
        try:
            st = f.lstat()
        except OSError:
            continue
        if stat.S_ISREG(st.st_mode) and st.st_size == held[p][1]:
            seen[p] = _OnDisk(f, st.st_size)
    diff = sorted(set(held) ^ set(seen))
    diff += sorted(p for p in set(held) & set(seen) if held[p][1] != seen[p].size)
    if diff:                                   # cheap answer: no hashing needed
        return len(diff), [f"{p} ({'only in map' if p not in seen else 'only here' if p not in held else 'size'})"
                           for p in diff[:5]]
    for p in sorted(held):
        try:
            if sha256_file(seen[p].path) != held[p][0]:
                diff.append(p)
        except OSError:
            diff.append(p)
    return len(diff), [f"{p} (content)" for p in diff[:5]]


def check(copy_root: Path, db: Path) -> dict:
    copy_root, db = Path(copy_root).resolve(), Path(db).resolve()
    t0 = time.time()
    con = _ro(db)
    try:
        built = float(_meta(con, "last_build") or 0)
    finally:
        con.close()
    try:
        ndiff, examples = compare(copy_root, db)
    except Exception as e:                    # unreadable copy: never "identical"
        ndiff, examples = -1, [f"check failed: {type(e).__name__}: {e}"]
    rec = {"root": str(copy_root), "db": str(db), "map_built": built,
           "status": "identical" if ndiff == 0 else "differs",
           "ndiff": ndiff, "examples": examples, "verified": t0,
           "seconds": round(time.time() - t0, 1)}
    with _locked():
        data = load()
        data["copies"][_copy_key(copy_root, str(db))] = rec
        _save(data)
    return rec


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["check"] and len(argv) == 3:
        print(json.dumps(check(Path(argv[1]), Path(argv[2]))))
        return 0
    if argv[:1] == ["register"]:
        for a in argv[1:]:
            register(Path(a))
        return 0
    if argv[:1] == ["list"] or not argv:
        with _locked():
            data = load()
            if _forget_missing(data):
                _save(data)
        for info in data["maps"].values():
            print(f"map   {info['root']}  ({info['n_files']} files, built "
                  f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(info['built']))})")
        for c in data["copies"].values():
            extra = f", {c.get('ndiff')} differing file(s)" if c["status"] == "differs" else ""
            print(f"copy  {c['root']}  -> {c['db']}  [{c['status']}{extra}]")
        return 0
    print("usage: python -m engram.registry [list | register DB... | check COPY_ROOT DB]",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
