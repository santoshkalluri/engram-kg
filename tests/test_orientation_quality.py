import pytest

from engram.cli import main as cli_main
from engram.mcp import McpServer
from engram.pipeline import build
from engram.project.model import CLAIM_KINDS, GAP_KINDS, add_claim, show_item
from engram.project.orientation import orientation_item
from engram.store import Store


def test_community_expansion_bounds_members(built):
    corpus, store, _stats = built
    community = store.conn.execute(
        "SELECT id FROM communities ORDER BY size DESC LIMIT 1").fetchone()["id"]
    file_id = store.conn.execute("SELECT id FROM files WHERE path='pkg/helper.py'").fetchone()["id"]
    for i in range(60):
        store.conn.execute(
            "INSERT INTO nodes(key, name, kind, file_id, line_start, line_end, community) "
            "VALUES(?,?,?,?,?,?,?)",
            (f"pkg/helper.py::extra_{i}", f"extra_{i}", "function", file_id, 1, 1, community))
    store.conn.commit()
    detail = orientation_item(store, corpus / ".engram" / "ledger.db", f"community-{community}")
    total = store.conn.execute("SELECT COUNT(*) c FROM nodes WHERE community=?", (community,)).fetchone()["c"]
    assert len(detail["members"]) == 50
    assert detail["omitted"]["members"] == total - 50


def test_orientation_evidence_excerpt_is_line_safe_and_bounded(built):
    corpus, store, _stats = built
    (corpus / "long.md").write_text("\n".join(f"line {i}" for i in range(1, 101)))
    store.close()
    build(corpus, use_git=False)
    db = corpus / ".engram" / "engram.db"
    claim = add_claim(db, "responsibility", "long document", "contains one hundred lines",
                      ["long.md:1-100"])
    complete = show_item(db, claim["id"])
    assert len(complete["evidence"][0]["content"].splitlines()) == 100
    store = Store(db, readonly=True)
    try:
        detail = orientation_item(store, db.parent / "ledger.db", claim["id"])
        evidence = detail["evidence"][0]
        assert len(evidence["content"].splitlines()) == 80
        assert evidence["content"].splitlines()[-1] == "line 80"
        assert evidence["content_omitted_lines"] == 20
    finally:
        store.close()


def test_cli_help_exposes_model_kind_choices(capsys):
    for command, expected in ((["model", "claim", "--help"], "purpose"),
                              (["model", "gap", "--help"], "ambiguity")):
        with pytest.raises(SystemExit) as exit_info:
            cli_main(command)
        assert exit_info.value.code == 0
        assert expected in capsys.readouterr().out


def test_mcp_exposes_model_kind_choices(built):
    srv = McpServer(built[0] / ".engram" / "engram.db")
    tools = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]
    claim = next(t for t in tools if t["name"] == "engram_model_claim")
    gap = next(t for t in tools if t["name"] == "engram_model_gap")
    assert set(claim["inputSchema"]["properties"]["kind"]["enum"]) == CLAIM_KINDS
    assert set(gap["inputSchema"]["properties"]["kind"]["enum"]) == GAP_KINDS
