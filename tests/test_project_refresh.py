from pathlib import Path

import pytest

from engram.pipeline import build
from engram.project.model import add_claim, add_gap, resolve_gap, show_item
from engram.project.refresh import refresh_model


def _db(corpus: Path) -> Path:
    return corpus / ".engram" / "engram.db"


def test_line_insertion_reattaches_without_staling(built):
    corpus, store, _stats = built
    db = _db(corpus)
    claim = add_claim(db, "invariant", "TokenValidator.check_signature",
                      "signature checks reject short tokens", ["pkg/helper.py:17-18"])
    path = corpus / "pkg" / "helper.py"
    path.write_text("# unrelated header\n" + path.read_text())
    store.close()
    build(corpus, use_git=False)

    result = refresh_model(db)
    assert result["stale_claims"] == 0
    assert result["moved_evidence"] == 1
    current = show_item(db, claim["id"])
    assert current["status"] == "active"
    assert current["evidence"][0]["line_start"] == 18
    assert current["evidence"][0]["status"] == "current"


def test_changed_symbol_reopens_only_dependent_gaps(built):
    corpus, store, _stats = built
    db = _db(corpus)
    claim = add_claim(db, "invariant", "TokenValidator.check_signature",
                      "short tokens are rejected", ["pkg/helper.py:17-18"])
    unaffected = add_claim(db, "responsibility", "transform",
                           "transform normalizes input", ["pkg/helper.py:4-6"])
    gap = add_gap(db, "question", "TokenValidator", "Is length sufficient?",
                  [claim["id"]], [])
    other_gap = add_gap(db, "question", "transform", "Does trim normalize Unicode?",
                        [unaffected["id"]], [])
    resolve_gap(db, gap["id"], claim_id=claim["id"])
    resolve_gap(db, other_gap["id"], claim_id=unaffected["id"])
    path = corpus / "pkg" / "helper.py"
    path.write_text(path.read_text().replace("len(token) > 10", "len(token) > 1"))
    store.close()
    build(corpus, use_git=False)

    result = refresh_model(db)
    assert result["stale_claims"] == 1
    assert result["reopened_gaps"] == 1
    assert show_item(db, claim["id"])["status"] == "stale"
    assert show_item(db, claim["id"])["evidence"][0]["status"] == "stale"
    assert show_item(db, gap["id"])["status"] == "open"
    assert show_item(db, unaffected["id"])["status"] == "active"
    assert show_item(db, other_gap["id"])["status"] == "resolved"


def test_missing_symbol_is_not_guessed_from_another_name(built):
    corpus, store, _stats = built
    db = _db(corpus)
    claim = add_claim(db, "invariant", "TokenValidator.check_signature",
                      "short tokens are rejected", ["pkg/helper.py:17-18"])
    path = corpus / "pkg" / "helper.py"
    path.write_text(path.read_text().replace("def check_signature", "def verify_signature"))
    store.close()
    build(corpus, use_git=False)

    refresh_model(db)
    current = show_item(db, claim["id"])
    assert current["status"] == "stale"
    assert current["evidence"][0]["status"] == "missing"
    assert current["evidence"][0]["node_key"] == "pkg/helper.py::TokenValidator.check_signature"


def test_refresh_refuses_a_stale_graph(built):
    corpus, store, _stats = built
    db = _db(corpus)
    add_claim(db, "invariant", "TokenValidator.check_signature",
              "short tokens are rejected", ["pkg/helper.py:17-18"])
    path = corpus / "pkg" / "helper.py"
    path.write_text(path.read_text().replace("len(token) > 10", "len(token) > 1"))
    store.close()
    with pytest.raises(ValueError, match="graph is stale"):
        refresh_model(db)
