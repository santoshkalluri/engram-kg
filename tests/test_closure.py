"""Dependency-closure packing: module constants an anchor references must
ride along with its passage (pre-registered from the behavioral audit:
`_query_terms` was unsimulatable because `_WORD_RE` had no node at all).
"""
import textwrap
from pathlib import Path

import pytest

from engram.extractors.python_ast import extract
from engram.pipeline import build
from engram.retrieve import Retriever
from engram.store import Store


def test_module_constants_become_nodes():
    ex = extract("mod.py", textwrap.dedent('''
        import re

        _SPLIT_RE = re.compile(r"[a-z]+")
        LIMIT: int = 40
        __private = 1

        def tokenize(s):
            return _SPLIT_RE.findall(s)[:LIMIT]
    '''))
    consts = {n.name: n for n in ex.nodes if n.kind == "constant"}
    assert set(consts) == {"_SPLIT_RE", "LIMIT"}   # dunder excluded
    const_keys = {n.key for n in consts.values()}
    assert any(c.node_key in const_keys for c in ex.chunks)


@pytest.fixture
def closure_corpus(tmp_path: Path) -> Path:
    (tmp_path / "toolbox.py").write_text(textwrap.dedent('''
        import re

        _CHOP_RE = re.compile(r"[A-Z][a-z]+")
        FLOOR_LEN = 4

        def chop_words(text):
            """Split camel humps and keep the long ones."""
            return [w for w in _CHOP_RE.findall(text) if len(w) >= FLOOR_LEN]
    '''))
    build(tmp_path, tmp_path / ".engram" / "engram.db")
    return tmp_path


def test_anchor_packs_referenced_constants(closure_corpus):
    r = Retriever(Store(closure_corpus / ".engram" / "engram.db"))
    ans = r.query("What exactly does chop_words return for a given text?")
    rendered = ans.render(2500)
    # the guarantee is content: the referenced constants are in the pack
    # (in a tiny corpus they may arrive via normal ranking rather than the
    # closure fallback — either path satisfies the contract)
    assert "_CHOP_RE = re.compile" in rendered, rendered
    assert "FLOOR_LEN = 4" in rendered


def test_unreferenced_constants_stay_out(closure_corpus):
    (closure_corpus / "other.py").write_text("UNRELATED_TABLE = [1, 2, 3]\n")
    build(closure_corpus, closure_corpus / ".engram" / "engram.db")
    r = Retriever(Store(closure_corpus / ".engram" / "engram.db"))
    ans = r.query("What exactly does chop_words return for a given text?")
    assert "UNRELATED_TABLE" not in ans.render(2500)
