import json

from engram.cli import main as cli_main
from engram.mcp import McpServer
from engram.project.model import add_claim, add_gap, resolve_gap
from engram.project.next import next_gap, render_next
from engram.project.refresh import refresh_model


def test_next_cold_model_exposes_unmodeled_without_creating_ledger(built):
    corpus, _store, _stats = built
    result = next_gap(corpus / ".engram" / "engram.db")
    assert result["status"] == "unmodeled"
    assert not (corpus / ".engram" / "ledger.db").exists()


def test_next_requires_fresh_model(built):
    corpus, _store, _stats = built
    db = corpus / ".engram" / "engram.db"
    add_gap(db, "question", "TokenValidator", "needs investigation")
    result = next_gap(db)
    assert result["status"] == "refresh_required"
    assert "model refresh" in result["instruction"]


def test_next_selects_highest_priority_gap_with_reasons(built):
    corpus, _store, _stats = built
    db = corpus / ".engram" / "engram.db"
    add_gap(db, "question", "TokenValidator", "ordinary question")
    expected = add_gap(db, "conflict", "TokenValidator", "conflicting explanation")
    refresh_model(db)
    result = next_gap(db)
    assert result["status"] == "selected"
    assert result["gap"]["id"] == expected["id"]
    assert result["selection"]["score"] == 45
    assert "conflict +35" in result["selection"]["reasons"]
    assert "production subject +10" in result["selection"]["reasons"]


def test_next_capsule_and_resolution_progress(built, capsys):
    corpus, store, _stats = built
    db = corpus / ".engram" / "engram.db"
    claim = add_claim(db, "responsibility", "TokenValidator",
                      "owns validation", ["pkg/helper.py:11-18"])
    gap = add_gap(db, "question", "TokenValidator", "Who owns validation?",
                  [claim["id"]], [])
    refresh_model(db)
    result = next_gap(db)
    assert result["gap"]["id"] == gap["id"]
    assert result["claims"][0]["id"] == claim["id"]
    assert result["evidence"][0]["node_key"] == "pkg/helper.py::TokenValidator"
    assert any(action.startswith("source:") for action in result["actions"])
    assert "priority" in render_next(result)

    assert cli_main(["--db", str(db), "model", "next", "--json"]) == 0
    cli_result = json.loads(capsys.readouterr().out)
    assert cli_result["gap"]["id"] == gap["id"]
    srv = McpServer(db)
    tools = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]
    assert "engram_model_next" in {tool["name"] for tool in tools}
    response = srv.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                           "params": {"name": "engram_model_next", "arguments": {}}})
    assert json.loads(response["result"]["content"][0]["text"])["gap"]["id"] == gap["id"]

    resolve_gap(db, gap["id"], claim_id=claim["id"])
    refresh_model(db)
    assert next_gap(db)["status"] == "unmodeled"
    store.close()


def test_next_reads_legacy_claim_evidence_links(built, capsys):
    import sqlite3

    corpus, store, _stats = built
    db = corpus / ".engram" / "engram.db"
    claim = add_claim(db, "responsibility", "TokenValidator",
                      "owns validation", ["pkg/helper.py:11-18"])
    gap = add_gap(db, "question", "TokenValidator", "Who owns validation?",
                  [claim["id"]], [])
    refresh_model(db)
    con = sqlite3.connect(db.parent / "ledger.db")
    con.execute("ALTER TABLE model_claim_evidence DROP COLUMN dependency")
    con.commit()
    con.close()

    result = next_gap(db)
    assert result["status"] == "selected"
    assert result["gap"]["id"] == gap["id"]
    assert result["evidence"][0]["node_key"] == "pkg/helper.py::TokenValidator"
    assert cli_main(["--db", str(db), "model", "next", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["gap"]["id"] == gap["id"]
    response = McpServer(db).handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                    "params": {"name": "engram_model_next", "arguments": {}}})
    assert not response["result"].get("isError")
    con = sqlite3.connect(db.parent / "ledger.db")
    assert "dependency" not in {r[1] for r in con.execute("PRAGMA table_info(model_claim_evidence)")}
    con.close()
    store.close()
