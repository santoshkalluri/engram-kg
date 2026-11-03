import json

from engram.pipeline import build
from engram.project.model import add_claim, add_gap
from engram.project.orientation import build_orientation, orientation_item
from engram.project.render import render_orientation


def test_cold_orientation_is_compact_and_read_only(built):
    corpus, store, _stats = built
    ledger_db = corpus / ".engram" / "ledger.db"
    data = build_orientation(store, ledger_db, limit=2)
    assert data["purpose"]["origin"] == "documentation"
    assert data["model"]["recorded_claims"] == 0
    assert data["model"]["open_gaps"] == 0
    assert data["model"]["cold"] is True
    assert len(data["components"]) <= 2
    assert not ledger_db.exists()
    assert "PROJECT ORIENTATION" in render_orientation(data)


def test_documentation_purpose_and_commands_use_file_kind(built):
    corpus, store, _stats = built
    (corpus / "README.md").write_text(
        "# Demo\n\nDemo validates tokens.\n\n## Run\n\n```bash\npython -m pytest tests/ -q\n```\n")
    store.close()
    build(corpus, use_git=False)
    from engram.store import Store
    store = Store(corpus / ".engram" / "engram.db", readonly=True)
    try:
        data = build_orientation(store, corpus / ".engram" / "ledger.db")
        assert "Demo validates tokens." in data["purpose"]["text"]
        assert data["commands"][0]["text"] == "python -m pytest tests/ -q"
    finally:
        store.close()


def test_orientation_expands_claim_with_evidence(built):
    corpus, store, _stats = built
    db = corpus / ".engram" / "engram.db"
    claim = add_claim(db, "responsibility", "TokenValidator",
                      "owns token signature validation", ["pkg/helper.py:11-18"])
    add_gap(db, "question", "TokenValidator", "How are malformed tokens handled?",
            [claim["id"]], [])
    data = build_orientation(store, db.parent / "ledger.db", limit=2)
    assert data["model"]["recorded_claims"] == 1
    assert data["model"]["open_gaps"] == 1
    assert data["claims"][0]["id"] == claim["id"]

    detail = orientation_item(store, db.parent / "ledger.db", claim["id"])
    assert detail["evidence"][0]["status"] == "current"
    assert detail["evidence"][0]["node_key"] == "pkg/helper.py::TokenValidator"
    assert json.dumps(detail, sort_keys=True)


def test_workflow_keeps_connection_confidence(built):
    corpus, store, _stats = built
    login = store.conn.execute("SELECT id, meta FROM nodes WHERE key='pkg/auth.py::login'").fetchone()
    store.conn.execute("UPDATE nodes SET meta=? WHERE id=?",
                       (json.dumps({"entrypoint": "test entry"}), login["id"]))
    store.conn.execute(
        "UPDATE edges SET confidence='AMBIGUOUS' WHERE src=? AND relation='calls'",
        (login["id"],))
    store.conn.commit()

    data = build_orientation(store, corpus / ".engram" / "ledger.db")
    workflow = next(w for w in data["workflows"] if w["entrypoint"] == "pkg/auth.py::login")
    assert workflow["connections"]
    direct = [c for c in workflow["connections"] if c["src"] == login["id"]]
    assert direct and {c["confidence"] for c in direct} == {"AMBIGUOUS"}
    assert any(c["confidence"] == "EXTRACTED" for c in workflow["connections"])
    assert workflow["uncertain"] is True
    detail = orientation_item(store, corpus / ".engram" / "ledger.db", workflow["id"])
    assert detail["connections"] == workflow["connections"]
