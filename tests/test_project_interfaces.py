import json

from engram.cli import main as cli_main
from engram.mcp import McpServer


def test_cli_project_lifecycle(corpus, monkeypatch, capsys):
    monkeypatch.chdir(corpus)
    assert cli_main(["build", "."]) == 0
    capsys.readouterr()
    assert cli_main(["orient", "--json"]) == 0
    cold = json.loads(capsys.readouterr().out)
    assert cold["model"]["recorded_claims"] == 0
    assert not (corpus / ".engram" / "ledger.db").exists()

    assert cli_main(["model", "claim", "--kind", "responsibility",
                     "--about", "TokenValidator", "--text", "validates tokens",
                     "--evidence", "pkg/helper.py:11-18", "--json"]) == 0
    claim = json.loads(capsys.readouterr().out)
    assert claim["status"] == "active"

    assert cli_main(["model", "gap", "--kind", "question", "--about", "TokenValidator",
                     "--question", "How are malformed tokens handled?",
                     "--claim", claim["id"], "--json"]) == 0
    gap = json.loads(capsys.readouterr().out)
    assert cli_main(["model", "resolve", gap["id"], "--claim", claim["id"], "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "resolved"
    assert cli_main(["model", "refresh", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["stale_claims"] == 0

    assert cli_main(["orient", "--show", claim["id"], "--json"]) == 0
    detail = json.loads(capsys.readouterr().out)
    assert detail["text"] == "validates tokens"
    assert detail["evidence"][0]["node_key"] == "pkg/helper.py::TokenValidator"


def test_mcp_project_tools_roundtrip(built):
    corpus, store, _stats = built
    db = corpus / ".engram" / "engram.db"
    srv = McpServer(db)
    listed = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    names = {tool["name"] for tool in listed["result"]["tools"]}
    assert {"engram_orient", "engram_model_claim", "engram_model_gap",
            "engram_model_resolve", "engram_model_refresh"} <= names

    created = srv.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "engram_model_claim", "arguments": {
            "kind": "responsibility", "about": "TokenValidator",
            "text": "validates tokens", "evidence": ["pkg/helper.py:11-18"]}}})
    assert not created["result"].get("isError")
    claim = json.loads(created["result"]["content"][0]["text"])
    expanded = srv.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "engram_orient", "arguments": {"show": claim["id"]}}})
    detail = json.loads(expanded["result"]["content"][0]["text"])
    assert detail["text"] == "validates tokens"

    malformed = srv.handle({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
        "params": {"name": "engram_model_claim", "arguments": {
            "kind": "invariant", "about": "login", "text": "always safe",
            "evidence": []}}})
    assert malformed["result"]["isError"] is True
    store.close()
