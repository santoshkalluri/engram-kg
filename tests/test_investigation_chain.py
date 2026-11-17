import json

from engram.cli import main as cli_main
from engram.mcp import McpServer
from engram.pipeline import build
from engram.project.chain import CHAIN_ROLES, create_chain, list_chains, show_chain
from engram.project.model import add_claim, resolve_gap
from engram.project.next import next_gap, render_next
from engram.project.refresh import refresh_model


def make_chain(db):
    return create_chain(
        db,
        title="capless privilege transition",
        objective="reach a privileged write",
        source="unprivileged socket",
        object="shared subflow context",
        transition="stale object after close",
        primitive="controlled kernel write",
        sink="credential override",
    )


def test_chain_lifecycle_uses_existing_claims_and_reopens_with_stale_evidence(built):
    corpus, _store, _stats = built
    db = corpus / ".engram" / "engram.db"
    chain = make_chain(db)

    assert [step["role"] for step in chain["steps"]] == CHAIN_ROLES
    assert chain["status"] == "incomplete"
    assert {step["status"] for step in chain["steps"]} == {"missing"}
    assert len(list_chains(db)) == 1

    claim = add_claim(db, "invariant", "subflow context",
                      "context remains valid until parent teardown",
                      ["pkg/helper.py:11-18"])
    for step in chain["steps"]:
        resolve_gap(db, step["gap_id"], claim_id=claim["id"])

    complete = show_chain(db, chain["id"])
    assert complete["status"] == "complete"
    assert {step["status"] for step in complete["steps"]} == {"proven"}

    (corpus / "pkg" / "helper.py").write_text(
        (corpus / "pkg" / "helper.py").read_text().replace(
            "len(token) > 10", "len(token) > 1"))
    build(corpus, use_git=False)
    refresh_model(db)
    reopened = show_chain(db, chain["id"])
    assert reopened["status"] == "incomplete"
    assert {step["status"] for step in reopened["steps"]} == {"missing"}


def test_next_stays_on_chain_and_interfaces_report_same_state(built, capsys):
    corpus, _store, _stats = built
    db = corpus / ".engram" / "engram.db"
    chain = make_chain(db)
    refresh_model(db)

    selected = next_gap(db)
    assert selected["status"] == "selected"
    assert selected["chain"]["id"] == chain["id"]
    assert selected["chain"]["role"] == "source"
    assert "investigation chain +50" in selected["selection"]["reasons"]
    assert chain["title"] in render_next(selected)

    assert cli_main(["--db", str(db), "model", "chain-show", "--id", chain["id"], "--json"]) == 0
    cli_result = json.loads(capsys.readouterr().out)
    assert cli_result["status"] == "incomplete"

    srv = McpServer(db)
    tools = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]
    assert "engram_model_chain" in {tool["name"] for tool in tools}
    response = srv.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                           "params": {"name": "engram_model_chain_show",
                                      "arguments": {"id": chain["id"]}}})
    assert json.loads(response["result"]["content"][0]["text"])["id"] == chain["id"]
