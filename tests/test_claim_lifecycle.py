import pytest

from engram.pipeline import build
from engram.project.model import (
    add_claim, add_gap, resolve_gap, retire_claim, review_claim, show_item, supersede_claim,
)
from engram.project.orientation import build_orientation
from engram.project.refresh import refresh_model


def _stale_claim(corpus, store):
    db = corpus / ".engram" / "engram.db"
    claim = add_claim(db, "invariant", "TokenValidator.check_signature",
                      "short tokens are rejected", ["pkg/helper.py:17-18"])
    path = corpus / "pkg" / "helper.py"
    path.write_text(path.read_text().replace("> 10", "> 1"))
    store.close()
    build(corpus, use_git=False)
    refresh_model(db)
    assert show_item(db, claim["id"])["status"] == "stale"
    return db, claim


def test_review_replaces_stale_evidence_without_reopening_again(built):
    corpus, store, _stats = built
    db, claim = _stale_claim(corpus, store)
    reviewed = review_claim(db, claim["id"], ["pkg/helper.py:17-18"])
    assert reviewed["status"] == "active"
    assert any(e["dependency"] == "superseded" for e in reviewed["evidence"])
    assert any(e["dependency"] == "supports" for e in reviewed["evidence"])
    refresh_model(db)
    assert show_item(db, claim["id"])["status"] == "active"


def test_supersede_is_atomic_and_records_replacement(built):
    corpus, store, _stats = built
    db, original = _stale_claim(corpus, store)
    replacement = supersede_claim(db, original["id"], "single-character tokens are rejected",
                                  evidence=["pkg/helper.py:17-18"])
    old = show_item(db, original["id"])
    assert old["status"] == "retired"
    assert old["superseded_by"] == replacement["id"]
    assert replacement["status"] == "active"
    with pytest.raises(ValueError, match="retired"):
        resolve_gap(db, add_gap(db, "question", "TokenValidator", "still true?")["id"],
                    claim_id=original["id"])


def test_retire_reopens_resolved_gap_and_removes_project_purpose(built):
    corpus, store, _stats = built
    db = corpus / ".engram" / "engram.db"
    claim = add_claim(db, "purpose", corpus.name, "application purpose", ["README.md:1-6"])
    gap = add_gap(db, "question", "project", "Is the purpose current?", [claim["id"]], [])
    resolve_gap(db, gap["id"], claim_id=claim["id"])
    retired = retire_claim(db, claim["id"], "project direction changed")
    assert retired["status"] == "retired"
    assert show_item(db, gap["id"])["status"] == "open"
    data = build_orientation(store, db.parent / "ledger.db")
    assert data["purpose"]["origin"] == "documentation"


def test_invalid_lifecycle_operations_do_not_partially_write(built):
    corpus, store, _stats = built
    db = corpus / ".engram" / "engram.db"
    claim = add_claim(db, "invariant", "TokenValidator.check_signature",
                      "short tokens are rejected", ["pkg/helper.py:17-18"])
    with pytest.raises(ValueError, match="stale"):
        review_claim(db, claim["id"], ["pkg/helper.py:17-18"])
    with pytest.raises(ValueError, match="reason"):
        retire_claim(db, claim["id"], " ")
    with pytest.raises(ValueError, match="evidence"):
        supersede_claim(db, claim["id"], "unsupported replacement", evidence=[])
    current = show_item(db, claim["id"])
    assert current["status"] == "active" and current["superseded_by"] is None
    assert all(e["dependency"] == "supports" for e in current["evidence"])
    store.close()
