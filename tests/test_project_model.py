import pytest

from engram.project.model import add_claim, add_gap, resolve_gap, show_item


def test_claim_gap_and_resolution_survive_reopen(built):
    corpus, store, _stats = built
    db = corpus / ".engram" / "engram.db"
    claim = add_claim(db, "responsibility", "TokenValidator",
                      "TokenValidator owns signature checks",
                      ["pkg/helper.py:11-18"])
    assert claim["status"] == "active"
    assert claim["evidence"][0]["node_key"] == "pkg/helper.py::TokenValidator"
    assert claim["evidence"][0]["origin"] == "code"

    gap = add_gap(db, "question", "TokenValidator",
                  "What happens for malformed tokens?", [claim["id"]], [])
    assert show_item(db, gap["id"])["links"][0]["claim_id"] == claim["id"]
    resolved = resolve_gap(db, gap["id"], claim_id=claim["id"])
    assert resolved["status"] == "resolved"
    store.close()

    reopened = show_item(db, claim["id"])
    assert reopened["kind"] == "responsibility"
    assert reopened["evidence"][0]["status"] == "current"
    assert show_item(db, gap["id"])["resolving_claim_id"] == claim["id"]


def test_unsupported_assumption_opens_linked_gap(built):
    corpus, _store, _stats = built
    db = corpus / ".engram" / "engram.db"
    result = add_claim(db, "assumption", "login", "login is called nightly", [])
    assert result["status"] == "unsupported"
    gap = show_item(db, result["gap_id"])
    assert gap["status"] == "open"
    assert gap["kind"] == "assumption"
    assert gap["links"][0]["claim_id"] == result["id"]


def test_reasoned_claim_requires_valid_evidence(built):
    corpus, _store, _stats = built
    db = corpus / ".engram" / "engram.db"
    with pytest.raises(ValueError, match="requires at least one evidence"):
        add_claim(db, "invariant", "login", "tokens are always valid", [])
    with pytest.raises(ValueError, match="outside the file"):
        add_claim(db, "invariant", "login", "tokens are always valid",
                  ["pkg/auth.py:999"])
    with pytest.raises(ValueError, match="outside the repository"):
        add_claim(db, "invariant", "login", "tokens are always valid",
                  ["../outside.py:1"])


def test_resolve_requires_current_support(built):
    corpus, _store, _stats = built
    db = corpus / ".engram" / "engram.db"
    claim = add_claim(db, "responsibility", "TokenValidator",
                      "owns validation", ["pkg/helper.py:11-18"])
    gap = add_gap(db, "question", "TokenValidator", "Who owns validation?")
    with pytest.raises(ValueError, match="resolution text"):
        resolve_gap(db, gap["id"])
    with pytest.raises(ValueError, match="unknown claim"):
        resolve_gap(db, gap["id"], claim_id="claim-missing")
    resolved = resolve_gap(db, gap["id"], text="Documented responsibility",
                           evidence=["pkg/helper.py:12"])
    assert resolved["status"] == "resolved"
    assert resolved["resolution_text"] == "Documented responsibility"


def test_one_citation_can_support_multiple_claims(built):
    corpus, _store, _stats = built
    db = corpus / ".engram" / "engram.db"
    first = add_claim(db, "responsibility", "TokenValidator",
                      "owns validation", ["pkg/helper.py:11-18"])
    evidence_id = first["evidence"][0]["id"]
    second = add_claim(db, "invariant", "TokenValidator",
                       "validation always delegates to signature checks", [],
                       evidence_ids=[evidence_id])
    assert second["evidence"][0]["id"] == evidence_id
