"""File discovery: walk a root, classify files, respect ignore rules."""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

LANG_BY_EXT = {
    ".py": "python", ".pyi": "python",
    ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript", ".jsx": "javascript",
    ".ts": "typescript", ".tsx": "typescript", ".mts": "typescript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".c": "c", ".h": "c",
    ".cpp": "cpp", ".cc": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp",
    ".sol": "solidity",
    ".rb": "ruby",
    ".php": "php",
    ".cs": "csharp",
    ".kt": "kotlin", ".kts": "kotlin",
    ".swift": "swift",
    ".scala": "scala",
    ".lua": "lua",
    ".sh": "bash", ".bash": "bash", ".zsh": "bash",
    ".md": "markdown", ".markdown": "markdown", ".mdx": "markdown",
    ".rst": "rst",
    ".txt": "text",
    ".json": "config", ".yaml": "config", ".yml": "config", ".toml": "config",
    ".ini": "config", ".cfg": "config",
}

CODE_LANGS = {
    "python", "javascript", "typescript", "go", "rust", "java", "c", "cpp",
    "ruby", "php", "csharp", "kotlin", "swift", "scala", "lua", "bash",
    "solidity",
}
DOC_LANGS = {"markdown", "rst", "text"}

# --- what gets indexed -------------------------------------------------------
#
# Inside a git work tree, git is the authority: exactly the files
# `git ls-files -c -o --exclude-standard` lists (tracked + untracked-but-not-
# ignored), with every .gitignore / .git/info/exclude / core.excludesFile rule
# applied by git itself. Outside git, the same rules are emulated (nested
# .gitignore files, anchored vs unanchored patterns, dir-only patterns,
# negation, `**`). `.engramignore` files use gitignore syntax and are applied
# on top in both modes.
#
# History: an earlier version stripped the leading "/" from patterns and
# matched them against bare names, so the Linux kernel's `/linux` rule pruned
# every directory called `linux` (include/linux/ never got indexed), and a
# fixed name list pruned every `build/`, `target/`, `vendor/` directory at any
# depth (drivers/target, tools/build). tests/test_scan.py pins both.

ALWAYS_SKIP_DIRS = {".git", ".hg", ".svn", ".engram"}
# Outside git only: directories that are tool/dependency output wherever
# they appear. Names that are ALSO common real-source names (build, dist,
# target, vendor) are only skipped at the repository root.
WALK_JUNK_DIRS = {
    "node_modules", "__pycache__", "site-packages", ".tox", ".mypy_cache",
    ".pytest_cache", ".ruff_cache", ".eggs", ".next", ".nuxt", "graphify-out",
    ".idea", ".vscode", ".venv", ".cache",
}
WALK_ROOT_OUTPUT_DIRS = {"build", "dist", "target"}

DEFAULT_IGNORE_FILES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock",
    "uv.lock", "Cargo.lock", "composer.lock", "Gemfile.lock",
}
# Never index likely-secret files; report the count, not the names.
# Key/credential FILE TYPES are always skipped. Secret-sounding NAMES only
# skip config/text files (secrets.yaml, credentials.json) — a source file such
# as mm/secretmem.c, or docs like credentials.rst, describe secrets, they aren't one.
SECRET_FILE_PATTERNS = (
    ".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "*.keystore",
    "*.jks", "id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*",
    ".netrc", ".npmrc", ".pypirc",
)
SECRET_NAME_PATTERNS = ("*credentials*", "*secret*")
MAX_FILE_BYTES = 2_000_000
IGNORE_FILE_NAMES = (".gitignore", ".engramignore")


@dataclass
class ScannedFile:
    path: Path          # absolute
    rel: str            # repo-relative, forward slashes
    lang: str
    kind: str           # code | doc | config
    size: int
    mtime: float


@dataclass
class ScanResult:
    root: Path
    files: list[ScannedFile]
    skipped_sensitive: int
    skipped_large: int
    source: str = "walk"                      # "git" | "walk"
    large_paths: list[str] = field(default_factory=list)
    submodules: list[str] = field(default_factory=list)       # indexed (vendored) repos
    unsupported: dict[str, int] = field(default_factory=dict) # skipped: no extractor
    symlinks: int = 0
    submodules_missing: list[str] = field(default_factory=list)  # gitlinks not checked out

    def by_kind(self, kind: str) -> list[ScannedFile]:
        return [f for f in self.files if f.kind == kind]


# --- gitignore pattern semantics ---------------------------------------------

@dataclass
class _Rule:
    rx: re.Pattern
    negate: bool
    dir_only: bool


def _glob_to_regex(pat: str) -> str:
    """Translate one gitignore glob (no leading '!', no leading/trailing '/')
    into a regex body with wildmatch PATHNAME semantics."""
    out: list[str] = []
    i, n = 0, len(pat)
    while i < n:
        c = pat[i]
        if c == "*":
            j = i
            while j < n and pat[j] == "*":
                j += 1
            run = j - i
            whole_component = (i == 0 or pat[i - 1] == "/") and (j == n or pat[j] == "/")
            if run >= 2 and whole_component:
                if j == n:                    # 'a/**' or bare '**': everything below
                    out.append(".*")
                    i = j
                else:                         # '**/': zero or more directories
                    out.append("(?:.*/)?")
                    i = j + 1
            else:                             # '*' or a non-component '**'
                out.append("[^/]*")
                i = j
        elif c == "?":
            out.append("[^/]")
            i += 1
        elif c == "[":
            j = i + 1
            negate = j < n and pat[j] in "!^"
            if negate:
                j += 1
            if j < n and pat[j] == "]":
                j += 1
            while j < n and pat[j] != "]":
                j += 2 if pat[j] == "\\" else 1
            if j >= n:                        # unterminated: literal '['
                out.append(re.escape(c))
                i += 1
                continue
            body = pat[i + 1 + (1 if negate else 0):j]
            cls: list[str] = []
            k = 0
            while k < len(body):
                ch = body[k]
                if ch == "\\" and k + 1 < len(body):
                    cls.append(re.escape(body[k + 1]))
                    k += 2
                    continue
                if (ch == "]" and k == 0) or ch in "[&~|":
                    cls.append("\\" + ch)
                else:
                    cls.append(ch)
                k += 1
            out.append(("[^/" if negate else "[") + "".join(cls) + "]")
            i = j + 1
        elif c == "\\" and i + 1 < n:
            out.append(re.escape(pat[i + 1]))
            i += 2
        else:
            out.append(re.escape(c))
            i += 1
    return "".join(out)


def parse_ignore(text: str) -> list[_Rule]:
    """Parse gitignore-syntax text into ordered rules (last match wins)."""
    rules: list[_Rule] = []
    for raw in text.splitlines():
        line = raw.rstrip("\r")
        trimmed = line.rstrip(" ")
        if trimmed.endswith("\\") and len(trimmed) < len(line):
            trimmed += " "                    # "foo\ " keeps one escaped space
        line = trimmed
        if not line or line.startswith("#"):
            continue
        negate = False
        if line.startswith("!"):
            negate, line = True, line[1:]
        elif line.startswith("\\!") or line.startswith("\\#"):
            line = line[1:]
        dir_only = line.endswith("/")
        line = line.rstrip("/")
        if not line:
            continue
        anchored = "/" in line                # leading or middle slash anchors
        body = _glob_to_regex(line.lstrip("/"))
        rx = ("^" if anchored else "^(?:.*/)?") + body + "$"
        try:
            rules.append(_Rule(re.compile(rx, re.S), negate, dir_only))
        except re.error:
            continue                          # malformed pattern: git ignores it too
    return rules


class _IgnoreSet:
    """Rules keyed by the directory (repo-relative, '' = root) they live in."""

    def __init__(self) -> None:
        self.by_base: dict[str, list[_Rule]] = {}

    def add(self, base: str, text: str) -> None:
        rules = parse_ignore(text)
        if rules:
            self.by_base.setdefault(base, []).extend(rules)

    def ignored(self, rel: str, is_dir: bool) -> bool:
        """Verdict for one path (parents are NOT consulted here)."""
        verdict = False
        parts = rel.split("/")
        for depth in range(len(parts)):       # root first, deepest last
            base = "/".join(parts[:depth])
            rules = self.by_base.get(base)
            if not rules:
                continue
            sub = "/".join(parts[depth:])
            for r in rules:
                if r.dir_only and not is_dir:
                    continue
                if r.rx.match(sub):
                    verdict = not r.negate
        return verdict

    def excluded(self, rel: str) -> bool:
        """File verdict including excluded parent directories (git never
        descends into an ignored directory, so nothing below it comes back)."""
        if not self.by_base:
            return False
        parts = rel.split("/")
        for k in range(1, len(parts)):
            if self.ignored("/".join(parts[:k]), True):
                return True
        return self.ignored(rel, False)


def _read(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _sensitive(name: str, lang: str | None) -> bool:
    low = name.lower()
    if any(fnmatch.fnmatch(low, pat) for pat in SECRET_FILE_PATTERNS):
        return True
    if lang in CODE_LANGS or lang in ("markdown", "rst"):
        return False                          # source and prose ABOUT secrets
    return any(fnmatch.fnmatch(low, pat) for pat in SECRET_NAME_PATTERNS)


# --- discovery -----------------------------------------------------------------

def _git_ls(root: Path, *args: str) -> list[str] | None:
    try:
        out = subprocess.run(["git", "-C", str(root), "ls-files", "-z", *args],
                             capture_output=True, timeout=900)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return [p for p in out.stdout.decode("utf-8", "surrogateescape").split("\0") if p]


def _git_paths(root: Path) -> tuple[list[str], list[str]] | str | None:
    """(tracked, untracked-not-ignored) paths under `root`, repo-relative to
    `root`. Tracked files include checked-out submodules (vendored
    dependencies such as Foundry's lib/ are part of what the code calls).
    None when `root` is not inside a git work tree (or no git); the string
    "ignored-root" when the enclosing repository ignores `root` itself —
    git would list nothing, so the caller walks the tree instead."""
    try:
        probe = subprocess.run(["git", "-C", str(root), "rev-parse", "--is-inside-work-tree"],
                               capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if probe.returncode != 0 or probe.stdout.strip() != "true":
        return None
    try:
        ign = subprocess.run(["git", "-C", str(root), "check-ignore", "-q", "."],
                             capture_output=True, timeout=30)
        if ign.returncode == 0:
            return "ignored-root"
    except (OSError, subprocess.SubprocessError):
        pass
    tracked = _git_ls(root, "-c")
    others = _git_ls(root, "-o", "--exclude-standard")
    if tracked is None or others is None:
        return None
    # checked-out submodules: list their tracked files directly (works whether
    # or not .gitmodules registers them), recursively, prefixed with the path
    for sub in _git_submodules(root):
        sub_root = root / sub
        if not (sub_root / ".git").exists():
            continue                          # gitlink only: not checked out
        inner = _git_paths(sub_root)
        if isinstance(inner, tuple):
            tracked += [f"{sub}/{p}" for p in inner[0]]
    return sorted(set(tracked)), sorted(set(others) - set(tracked))


def _git_submodules(root: Path) -> list[str]:
    try:
        out = subprocess.run(["git", "-C", str(root), "ls-files", "-s"],
                             capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.SubprocessError):
        return []
    return sorted(line.split("\t", 1)[1] for line in out.stdout.splitlines()
                  if line.startswith("160000 ") and "\t" in line)


class _JunkDirs:
    """Tool/dependency output directories. Applied to everything in walk mode
    and to UNTRACKED files in git mode — anything committed is the project."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._venv: dict[str, bool] = {}

    def is_venv(self, rel_dir: str) -> bool:
        hit = self._venv.get(rel_dir)
        if hit is None:
            hit = (self.root / rel_dir / "pyvenv.cfg").is_file()
            self._venv[rel_dir] = hit
        return hit

    def dir_is_junk(self, rel_dir: str, root_outputs: bool = False) -> bool:
        name = rel_dir.rpartition("/")[2]
        if name in ALWAYS_SKIP_DIRS or name in WALK_JUNK_DIRS:
            return True
        if root_outputs and "/" not in rel_dir and name in WALK_ROOT_OUTPUT_DIRS:
            return True
        return self.is_venv(rel_dir)

    def path_is_junk(self, rel: str) -> bool:
        parts = rel.split("/")
        return any(self.dir_is_junk("/".join(parts[:k])) for k in range(1, len(parts)))

    def path_is_environment(self, rel: str) -> bool:
        """Installed environments and bytecode caches are never authored
        source, even when someone committed them."""
        parts = rel.split("/")
        for k in range(1, len(parts)):
            d = "/".join(parts[:k])
            if parts[k - 1] in ("site-packages", "__pycache__") or self.is_venv(d):
                return True
        return False


def _walk_paths(root: Path) -> list[str]:
    """Emulated `git ls-files -co --exclude-standard` for trees without git."""
    ign = _IgnoreSet()
    junk = _JunkDirs(root)
    # with no .gitignore at the root, guess that root build/ dist/ target/ are
    # tool output; with one, its rules decide (it may re-include them)
    root_outputs = not any((root / n).is_file() for n in IGNORE_FILE_NAMES)
    out: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = os.path.relpath(dirpath, root).replace(os.sep, "/")
        base = "" if rel_dir == "." else rel_dir
        for name in IGNORE_FILE_NAMES:       # .gitignore first, .engramignore overrides
            if name in filenames:
                ign.add(base, _read(Path(dirpath) / name))
        keep = []
        for d in sorted(dirnames):
            rel = f"{base}/{d}" if base else d
            if junk.dir_is_junk(rel, root_outputs):
                continue
            if os.path.islink(os.path.join(dirpath, d)) or ign.ignored(rel, True):
                continue
            keep.append(d)
        dirnames[:] = keep
        for fname in sorted(filenames):
            rel = f"{base}/{fname}" if base else fname
            if not ign.ignored(rel, False):
                out.append(rel)
    return out


def scan(root: Path) -> ScanResult:
    root = root.resolve()
    listed = _git_paths(root)
    submodules: list[str] = []
    missing_subs: list[str] = []
    if isinstance(listed, tuple):
        source = "git"
        tracked, untracked = listed
        junk = _JunkDirs(root)
        paths = sorted([p for p in tracked if not junk.path_is_environment(p)]
                       + [p for p in untracked if not junk.path_is_junk(p)])
        # only CHECKED-OUT submodules are indexed; the rest are reported missing
        all_subs = _git_submodules(root)
        submodules = [m for m in all_subs if (root / m / ".git").exists()]
        missing_subs = [m for m in all_subs if m not in submodules]
    else:
        source = ("walk (the enclosing git repository ignores this folder)"
                  if listed == "ignored-root" else "walk")
        paths = _walk_paths(root)

    # .engramignore applies on top of git's own rules (walk mode already
    # folded it in while walking)
    extra = _IgnoreSet()
    if source == "git":
        for rel in paths:
            if rel == ".engramignore" or rel.endswith("/.engramignore"):
                extra.add(rel.rpartition("/")[0], _read(root / rel))

    files: list[ScannedFile] = []
    large: list[str] = []
    unsupported: dict[str, int] = {}
    n_symlinks = 0
    n_sensitive = 0
    for rel in paths:
        parts = rel.split("/")
        if any(p in ALWAYS_SKIP_DIRS for p in parts[:-1]):
            continue
        if extra.by_base and extra.excluded(rel):
            continue
        full = root / rel
        try:
            st = full.lstat()
        except OSError:
            continue                          # tracked but deleted in the work tree
        if stat.S_ISDIR(st.st_mode):
            continue                          # uninitialized submodule (gitlink only)
        if stat.S_ISLNK(st.st_mode):
            n_symlinks += 1                   # never followed: may point outside the repo
            continue
        if not stat.S_ISREG(st.st_mode):
            continue
        fname = parts[-1]
        ext = os.path.splitext(fname)[1].lower()
        lang = LANG_BY_EXT.get(ext)
        if _sensitive(fname, lang):
            n_sensitive += 1
            continue
        if lang is None:
            kind_key = os.path.splitext(fname)[1] or fname   # `.S`, `Makefile`
            unsupported[kind_key] = unsupported.get(kind_key, 0) + 1
            continue
        if fname in DEFAULT_IGNORE_FILES:
            continue
        if st.st_size > MAX_FILE_BYTES:
            large.append(rel)
            continue
        kind = "code" if lang in CODE_LANGS else ("doc" if lang in DOC_LANGS else "config")
        files.append(ScannedFile(full, rel, lang, kind, st.st_size, st.st_mtime))

    return ScanResult(root, files, n_sensitive, len(large), source, large, submodules,
                      unsupported, n_symlinks, missing_subs)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")
