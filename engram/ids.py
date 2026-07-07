"""Node identity and tokenization. Single source of truth.

Node key format: ``<repo-relative-path>::<qualified-name>`` for symbols,
``<repo-relative-path>`` for file nodes, ``<repo-relative-path>#<anchor>``
for document sections. Keys are case-sensitive and deterministic: the same
entity always yields the same key regardless of which pass produced it.
"""

from __future__ import annotations

import re
import unicodedata

_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")


def node_key(rel_path: str, qual: str | None = None, anchor: str | None = None) -> str:
    rel_path = rel_path.replace("\\", "/")
    if qual:
        return f"{rel_path}::{qual}"
    if anchor:
        return f"{rel_path}#{anchor}"
    return rel_path


def normalize(text: str) -> str:
    """NFKC-normalize and casefold for fuzzy comparison."""
    return unicodedata.normalize("NFKC", text).casefold()


def subtokens(text: str) -> list[str]:
    """Split identifiers, paths, and prose into lowercase subtokens.

    ``validateJWTToken`` -> ['validate', 'jwt', 'token'];
    ``src/auth/session.py`` -> ['src', 'auth', 'session', 'py'];
    ``snake_case_name`` -> ['snake', 'case', 'name'].
    """
    out: list[str] = []
    for word in _WORD_RE.findall(text):
        for part in word.split("_"):
            if not part:
                continue
            for sub in _CAMEL_RE.findall(part):
                s = sub.lower()
                if len(s) >= 2 or s.isdigit():
                    out.append(s)
    return out


def token_blob(*texts: str) -> str:
    """Deduplicated subtoken string for FTS indexing (order preserved)."""
    seen: dict[str, None] = {}
    for t in texts:
        if not t:
            continue
        for s in subtokens(t):
            seen.setdefault(s, None)
    return " ".join(seen)


def anchor_slug(heading: str) -> str:
    """GitHub-style slug for markdown headings."""
    s = normalize(heading).strip()
    s = re.sub(r"[^\w\s-]", "", s)
    return re.sub(r"[\s]+", "-", s).strip("-") or "section"
