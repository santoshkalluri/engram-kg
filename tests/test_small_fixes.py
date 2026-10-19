"""Note targets must be exact; ledger is owner-only; builds prune the registry;
blindspots shows stdlib imports when the linker counts them."""

import json
import os
from pathlib import Path

import pytest

from engram import registry
from engram.cli import main as cli
from engram.mcp import McpServer
from engram.memory import add_note
from engram.pipeline import build
from engram.store import Store


def _tree(tmp_path: Path) -> Path:
    (tmp_path / "a.py").write_text("def run():\n    return 1\n\ndef only_here():\n    return 2\n")
    (tmp_path / "b.py").write_text("def run():\n    return 3\n")
    build(tmp_path, use_git=False)
    return tmp_path / ".engram" / "engram.db"


def _notes(db: Path) -> int:
    s = Store(db, readonly=True)
    try:
        return s.conn.execute("SELECT COUNT(*) FROM chunks WHERE kind IN "
                              "('note','correction')").fetchone()[0]
    finally:
        s.close()


def test_note_refuses_fuzzy_and_ambiguous_about(tmp_path, capsys):
    db = _tree(tmp_path)
    s = Store(db)
    with pytest.raises(ValueError, match="nothing is named that exactly; closest: .*only_here"):
        add_note(s, "x", about="only here helper")
    with pytest.raises(ValueError, match="2 nodes share that name: .*a.py::run.*b.py::run|"
                                         "2 nodes share that name: .*b.py::run.*a.py::run"):
        add_note(s, "x", about="run")
    with pytest.raises(ValueError, match="nothing in the map"):
        add_note(s, "x", about="totally_nonexistent_zzz")
    assert add_note(s, "x", about="a.py::run") == "a.py::run"     # exact key is fine
    s.close()
    capsys.readouterr()
    assert cli(["--db", str(db), "note", "y", "--about", "run"]) == 1
    assert "share that name" in capsys.readouterr().err
    assert cli(["--db", str(db), "feedback", "corrected", "--note", "y",
                "--about", "run"]) == 1
    resp = McpServer(db).handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                 "params": {"name": "engram_note",
                                            "arguments": {"text": "y", "about": "run"}}})
    assert resp["result"]["isError"] and "share that name" in resp["result"]["content"][0]["text"]
    assert _notes(db) == 1                     # only the exact-key note landed


def test_mcp_note_writes_through_readonly_server(tmp_path):
    db = _tree(tmp_path)
    srv = McpServer(db)
    resp = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                       "params": {"name": "engram_note",
                                  "arguments": {"text": "y", "about": "only_here"}}})
    assert resp["result"]["content"][0]["text"] == "recorded on a.py::only_here"
    assert _notes(db) == 1


def test_ledger_is_owner_only(tmp_path):
    from engram import ledger
    db = _tree(tmp_path)
    ledger.open_ledger(db).close()
    assert oct(os.stat(ledger.ledger_path(db)).st_mode & 0o777) == "0o600"


def test_build_prunes_missing_maps_from_registry(tmp_path):
    one, two = tmp_path / "one", tmp_path / "two"
    one.mkdir(); two.mkdir()
    db1 = _tree(one)
    assert str(db1.resolve()) in registry.load()["maps"]
    os.remove(db1)
    _tree(two)
    assert str(db1.resolve()) not in registry.load()["maps"]


def test_blindspots_imports_stdlib_when_reported(tmp_path):
    from engram.blindspots import generate
    db = _tree(tmp_path)
    s = Store(db)
    report = {"imports_internal": 2, "imports_external": 1, "imports_unresolved": 0}
    s.set_meta("link_report", json.dumps(report))
    assert "stdlib" not in [ln for ln in generate(s).splitlines() if "imports:" in ln][0]
    report["imports_stdlib"] = 7
    s.set_meta("link_report", json.dumps(report))
    assert "7 stdlib" in [ln for ln in generate(s).splitlines() if "imports:" in ln][0]
    s.close()
