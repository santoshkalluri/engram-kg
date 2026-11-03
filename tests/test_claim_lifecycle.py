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


def test_cli_lifecycle_roundtrip(built, capsys):
    import json
    from engram.cli import main as cli_main
    from engram.project.model import _open

    corpus, store, _stats = built
    db = corpus / ".engram" / "engram.db"
    claim = add_claim(db, "invariant", "TokenValidator.check_signature",
                      "short tokens are rejected", ["pkg/helper.py:17-18"])
    con = _open(db)
    con.execute("UPDATE model_claims SET status='stale' WHERE id=?", (claim["id"],))
    con.commit()
    con.close()
    assert cli_main(["--db", str(db), "model", "review", claim["id"],
                     "--evidence", "pkg/helper.py:17-18", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "active"
    assert cli_main(["--db", str(db), "model", "supersede", claim["id"],
                     "--text", "replacement explanation", "--evidence",
                     "pkg/helper.py:17-18", "--json"]) == 0
    replacement = json.loads(capsys.readouterr().out)
    assert cli_main(["--db", str(db), "model", "retire", replacement["id"],
                     "--reason", "no longer applicable", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "retired"
    assert cli_main(["--db", str(db), "model", "retire", claim["id"],
                     "--reason", " ", "--json"]) == 1
    store.close()


def test_mcp_lifecycle_tools_roundtrip(built):
    import json
    from engram.mcp import McpServer

    corpus, store, _stats = built
    db = corpus / ".engram" / "engram.db"
    srv = McpServer(db)
    tools = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]
    assert {"engram_model_review", "engram_model_retire", "engram_model_supersede"} <= {
        tool["name"] for tool in tools}
    claim = add_claim(db, "invariant", "TokenValidator.check_signature",
                      "short tokens are rejected", ["pkg/helper.py:17-18"])
    response = srv.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "engram_model_supersede", "arguments": {
            "claim_id": claim["id"], "text": "replacement through MCP",
            "evidence": ["pkg/helper.py:17-18"]}}})
    assert not response["result"].get("isError")
    replacement = json.loads(response["result"]["content"][0]["text"])
    assert replacement["status"] == "active"
    retired = srv.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "engram_model_retire", "arguments": {
            "claim_id": replacement["id"], "reason": "finished"}}})
    assert json.loads(retired["result"]["content"][0]["text"])["status"] == "retired"
    store.close()


def test_legacy_claim_reads_do_not_require_migration(built, capsys):
    import json
    import sqlite3
    from engram.cli import main as cli_main
    from engram.mcp import McpServer

    corpus, store, _stats = built
    db = corpus / ".engram" / "engram.db"
    claim = add_claim(db, "invariant", "TokenValidator.check_signature",
                      "short tokens are rejected", ["pkg/helper.py:17-18"])
    con = sqlite3.connect(db.parent / "ledger.db")
    con.execute("ALTER TABLE model_claim_evidence DROP COLUMN dependency")
    con.execute("ALTER TABLE model_claims DROP COLUMN superseded_by")
    con.commit()
    con.close()

    current = show_item(db, claim["id"])
    assert current["superseded_by"] is None
    assert current["evidence"][0]["dependency"] == "supports"
    assert cli_main(["--db", str(db), "orient", "--show", claim["id"], "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["id"] == claim["id"]
    response = McpServer(db).handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "engram_orient", "arguments": {"show": claim["id"]}}})
    assert not response["result"].get("isError")
    con = sqlite3.connect(db.parent / "ledger.db")
    assert "dependency" not in {r[1] for r in con.execute("PRAGMA table_info(model_claim_evidence)")}
    con.close()
    store.close()


def test_review_reuses_attached_current_evidence_id(built):
    corpus, store, _stats = built
    db = corpus / ".engram" / "engram.db"
    claim = add_claim(db, "invariant", "TokenValidator.check_signature",
                      "short tokens are rejected", ["pkg/helper.py:17-18", "pkg/helper.py:4-6"])
    path = corpus / "pkg" / "helper.py"
    path.write_text(path.read_text().replace("> 10", "> 1"))
    store.close()
    build(corpus, use_git=False)
    refresh_model(db)
    evidence_id = next(e["id"] for e in show_item(db, claim["id"])["evidence"]
                       if e["status"] == "current")
    reviewed = review_claim(db, claim["id"], evidence_ids=[evidence_id])
    assert reviewed["status"] == "active"
    links = [e for e in reviewed["evidence"] if e["id"] == evidence_id]
    assert len(links) == 1 and links[0]["dependency"] == "supports"
