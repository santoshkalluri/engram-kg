"""File discovery: walk a root, classify files, respect ignore rules."""

from __future__ import annotations

import fnmatch
import hashlib
import os
from dataclasses import dataclass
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

DEFAULT_IGNORE_DIRS = {
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv",
    ".tox", ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist", "build",
    ".next", ".nuxt", "target", ".engram", "graphify-out", ".idea", ".vscode",
    "vendor", "site-packages", ".eggs",
}
DEFAULT_IGNORE_FILES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock",
    "uv.lock", "Cargo.lock", "composer.lock", "Gemfile.lock",
}
# Never index likely-secret files; report the count, not the names.
SENSITIVE_PATTERNS = (
    ".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "id_rsa*",
    "*credentials*", "*secret*", ".netrc", ".npmrc", ".pypirc",
)
MAX_FILE_BYTES = 2_000_000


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

    def by_kind(self, kind: str) -> list[ScannedFile]:
        return [f for f in self.files if f.kind == kind]


def _load_ignore_globs(root: Path) -> list[str]:
    globs: list[str] = []
    for name in (".gitignore", ".engramignore"):
        p = root / name
        if p.is_file():
            try:
                for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                    line = line.strip()
                    if line and not line.startswith("#") and not line.startswith("!"):
                        globs.append(line.rstrip("/"))
            except OSError:
                pass
    return globs


def _ignored(rel: str, name: str, globs: list[str]) -> bool:
    for g in globs:
        pat = g.lstrip("/")
        if fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(rel, pat + "/*"):
            return True
    return False


def _sensitive(name: str) -> bool:
    low = name.lower()
    return any(fnmatch.fnmatch(low, pat) for pat in SENSITIVE_PATTERNS)


def scan(root: Path) -> ScanResult:
    root = root.resolve()
    globs = _load_ignore_globs(root)
    files: list[ScannedFile] = []
    n_sensitive = n_large = 0

    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = os.path.relpath(dirpath, root).replace(os.sep, "/")
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in DEFAULT_IGNORE_DIRS and not d.startswith(".")
            and not _ignored(f"{rel_dir}/{d}".lstrip("./"), d, globs)
        )
        for fname in sorted(filenames):
            if _sensitive(fname):
                n_sensitive += 1
                continue
            ext = os.path.splitext(fname)[1].lower()
            lang = LANG_BY_EXT.get(ext)
            if lang is None or fname in DEFAULT_IGNORE_FILES:
                continue
            rel = f"{rel_dir}/{fname}".lstrip("./") if rel_dir != "." else fname
            if _ignored(rel, fname, globs):
                continue
            full = Path(dirpath) / fname
            try:
                st = full.stat()
            except OSError:
                continue
            if st.st_size > MAX_FILE_BYTES:
                n_large += 1
                continue
            kind = "code" if lang in CODE_LANGS else ("doc" if lang in DOC_LANGS else "config")
            files.append(ScannedFile(full, rel, lang, kind, st.st_size, st.st_mtime))

    return ScanResult(root, files, n_sensitive, n_large)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")
