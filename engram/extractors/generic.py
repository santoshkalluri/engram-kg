"""Config-file extraction: top-level keys of JSON/YAML/TOML/INI become nodes
so questions like "where is the database configured" land on real files."""

from __future__ import annotations

import json
import re

from ..ids import node_key
from ..store import EdgeRec, NodeRec
from .base import Extraction, make_chunks

_YAML_KEY_RE = re.compile(r"^([A-Za-z_][\w.-]*)\s*:")
_TOML_SECTION_RE = re.compile(r"^\s*\[+([^\]]+)\]+")
_INI_SECTION_RE = _TOML_SECTION_RE


def extract(rel: str, text: str, lang: str) -> Extraction:
    ex = Extraction()
    lines = text.splitlines()
    fname = rel.rsplit("/", 1)[-1]
    file_key = node_key(rel)
    ex.nodes.append(NodeRec(file_key, fname, "config", rel, 1, len(lines)))
    ex.chunks.extend(make_chunks(file_key, rel, lines, 1, min(len(lines), 400)))

    keys: list[tuple[str, int]] = []
    ext = rel.rsplit(".", 1)[-1].lower() if "." in rel else ""
    if ext == "json":
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                for k in list(data)[:50]:
                    keys.append((str(k), 1))
        except (json.JSONDecodeError, RecursionError):
            pass
    elif ext in ("yaml", "yml"):
        for i, line in enumerate(lines, 1):
            m = _YAML_KEY_RE.match(line)
            if m:
                keys.append((m.group(1), i))
    elif ext in ("toml", "ini", "cfg"):
        for i, line in enumerate(lines, 1):
            m = _TOML_SECTION_RE.match(line)
            if m:
                keys.append((m.group(1).strip(), i))

    seen: set[str] = set()
    for name, line in keys[:80]:
        key = node_key(rel, name)
        if key in seen:
            continue
        seen.add(key)
        ex.nodes.append(NodeRec(key, name, "config", rel, line, line))
        ex.edges.append(EdgeRec(file_key, key, "contains", "EXTRACTED", 1.0, 1.0, rel, line))
    return ex
