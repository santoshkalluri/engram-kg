from engram.pipeline import build
from engram.project.model import add_claim, add_gap, resolve_gap, show_item
from engram.project.orientation import build_orientation
from engram.project.refresh import refresh_model
from engram.project.render import render_orientation
from engram.store import Store


def _change_signature(corpus, replacement):
    path = corpus / "pkg" / "helper.py"
    text = path.read_text()
    current = "len(token) > 10" if "len(token) > 10" in text else "len(token) > 1"
    path.write_text(text.replace(current, replacement))


def test_resolution_creates_dependency_that_reopens(built):
    corpus, store, _stats = built
    db = corpus / ".engram" / "engram.db"
    claim = add_claim(db, "invariant", "TokenValidator.check_signature",
                      "short tokens are rejected", ["pkg/helper.py:17-18"])
    gap = add_gap(db, "question", "TokenValidator", "Are short tokens rejected?")
    resolve_gap(db, gap["id"], claim_id=claim["id"])
    assert any(link["claim_id"] == claim["id"] and link["dependency"] == "supports"
               for link in show_item(db, gap["id"])["links"])

    _change_signature(corpus, "len(token) > 1")
    store.close()
    build(corpus, use_git=False)
    refresh_model(db)
    assert show_item(db, gap["id"])["status"] == "open"


def test_replacement_answer_supersedes_stale_dependencies(built):
    corpus, store, _stats = built
    db = corpus / ".engram" / "engram.db"
    original = add_claim(db, "invariant", "TokenValidator.check_signature",
                         "short tokens are rejected", ["pkg/helper.py:17-18"])
    gap = add_gap(db, "question", "TokenValidator", "Are short tokens rejected?",
                  [original["id"]], [])
    resolve_gap(db, gap["id"], claim_id=original["id"])
    _change_signature(corpus, "len(token) > 1")
    store.close()
    build(corpus, use_git=False)
    refresh_model(db)
    assert show_item(db, gap["id"])["status"] == "open"

    replacement = add_claim(db, "invariant", "TokenValidator.check_signature",
                            "single-character tokens are rejected", ["pkg/helper.py:17-18"])
    resolve_gap(db, gap["id"], claim_id=replacement["id"])
    refresh_model(db)
    current = show_item(db, gap["id"])
    assert current["status"] == "resolved"
    assert any(link["claim_id"] == original["id"] and link["dependency"] == "superseded"
               for link in current["links"])
    assert any(link["claim_id"] == replacement["id"] and link["dependency"] == "supports"
               for link in current["links"])


def test_orientation_discloses_required_model_refresh(built):
    corpus, store, _stats = built
    db = corpus / ".engram" / "engram.db"
    add_claim(db, "invariant", "TokenValidator.check_signature",
              "short tokens are rejected", ["pkg/helper.py:17-18"])
    refresh_model(db)
    store.close()
    build(corpus, use_git=False)
    store = Store(db, readonly=True)
    try:
        data = build_orientation(store, db.parent / "ledger.db")
        assert data["freshness"]["source_current"] is True
        assert data["freshness"]["model_refresh_required"] is True
        assert data["claims"][0]["refresh_required"] is True
        assert "MODEL REFRESH REQUIRED" in render_orientation(data)
    finally:
        store.close()
    refresh_model(db)
    store = Store(db, readonly=True)
    try:
        assert build_orientation(store, db.parent / "ledger.db")["freshness"]["model_refresh_required"] is False
    finally:
        store.close()
