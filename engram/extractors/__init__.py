"""Extractor registry: dispatch by language, best backend first."""

from __future__ import annotations

from pathlib import Path

from .base import Extraction
from . import python_ast, markdown, regexlang, generic, treesitter, solidity, c_lang


def extract_file(path: Path, rel: str, lang: str, kind: str, text: str) -> Extraction:
    if lang == "python":
        return python_ast.extract(rel, text)          # stdlib ast: best fidelity
    if lang == "solidity":
        return solidity.extract(rel, text)
    if lang in ("c", "cpp"):
        return c_lang.extract(rel, text, lang)
    if lang in ("markdown", "rst", "text"):
        return markdown.extract(rel, text, lang)
    if kind == "code":
        if treesitter.AVAILABLE:
            ex = treesitter.extract(rel, text, lang)  # real AST when installed
            if ex is not None:
                return ex
        return regexlang.extract(rel, text, lang)     # zero-dependency floor
    return generic.extract(rel, text, lang)
