import json

from engram.cli import main as cli_main
from engram.mcp import McpServer
from engram.project.coverage import unmodeled
from engram.project.model import add_claim, add_gap
from engram.project.next import next_gap
from engram.project.orientation import build_orientation
from engram.project.refresh import refresh_model


def test_cold_orientation_exposes_unmodeled_without_writes(built):
    corpus, store, _stats = built
    data = build_orientation(store, corpus / ".engram" / "ledger.db")
    assert data["unmodeled"]
    assert data["model"]["unmodeled_callables"] > 0
    assert not (corpus / ".engram" / "ledger.db").exists()


def test_claim_covers_exact_subject_and_contained_members(built):
    corpus, store, _stats = built
    db = corpus / ".engram" / "engram.db"
    add_claim(db, "responsibility", "TokenValidator",
              "owns validation", ["pkg/helper.py:11-18"])
    keys = {item["key"] for item in unmodeled(store, db.parent / "ledger.db")[0]}
    assert "pkg/helper.py::TokenValidator" not in keys
    assert "pkg/helper.py::TokenValidator.validate" not in keys
    assert "pkg/helper.py::TokenValidator.check_signature" not in keys
    assert "pkg/auth.py::login" in keys


def test_entrypoint_unmodeled_priority_is_transparent(built):
    corpus, store, _stats = built
    login = store.conn.execute("SELECT id FROM nodes WHERE key='pkg/auth.py::login'").fetchone()
    store.conn.execute("UPDATE nodes SET meta=? WHERE id=?",
                       (json.dumps({"entrypoint": "cli"}), login["id"]))
    store.conn.commit()
    first = unmodeled(store, corpus / ".engram" / "ledger.db")[0][0]
    assert first["key"] == "pkg/auth.py::login"
    assert first["priority"] == 65
    assert "entry point +30" in first["reasons"]
    assert "production path +20" in first["reasons"]


def test_next_selects_unmodeled_then_advances(built, capsys):
    corpus, store, _stats = built
    db = corpus / ".engram" / "engram.db"
    result = next_gap(db)
    assert result["status"] == "unmodeled"
    selected_key = result["subjects"][0]["key"]
    assert result["selection"]["reasons"]
    assert not (db.parent / "ledger.db").exists()

    source = result["subjects"][0]
    claim = add_claim(db, "responsibility", selected_key, "investigated responsibility",
                      [f"{source['path']}:{source['line_start']}"])
    refresh_model(db)
    assert selected_key not in {item["key"] for item in unmodeled(store, db.parent / "ledger.db")[0]}
    add_gap(db, "question", "TokenValidator", "recorded gap", [claim["id"]], [])
    refresh_model(db)
    assert next_gap(db)["status"] == "selected"

    assert cli_main(["--db", str(db), "model", "next", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "selected"
    response = McpServer(db).handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                    "params": {"name": "engram_model_next", "arguments": {}}})
    assert not response["result"].get("isError")
    store.close()


def test_next_empty_only_when_all_callables_are_modeled(built):
    corpus, store, _stats = built
    db = corpus / ".engram" / "engram.db"
    rows = store.conn.execute(
        "SELECT key, line_start, f.path FROM nodes n JOIN files f ON f.id=n.file_id "
        "WHERE n.kind IN ('function','method')").fetchall()
    for row in rows:
        add_claim(db, "responsibility", row["key"], "documented responsibility",
                  [f"{row['path']}:{row['line_start']}"])
    refresh_model(db)
    assert next_gap(db)["status"] == "empty"
    store.close()
