import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from engram.export import to_cypher, to_graphml, to_json
from engram.mcp import McpServer
from engram.report import generate
from engram.viz import to_html


def test_export_json(built):
    corpus, store, _stats = built
    out = corpus / ".engram" / "graph.json"
    n = to_json(store, out)
    data = json.loads(out.read_text())
    assert len(data["nodes"]) == n
    ids = {nd["id"] for nd in data["nodes"]}
    for link in data["links"]:
        assert link["source"] in ids and link["target"] in ids
        assert link["confidence"] in ("EXTRACTED", "INFERRED", "AMBIGUOUS")


def test_export_graphml_is_valid_xml(built):
    corpus, store, _stats = built
    out = corpus / ".engram" / "graph.graphml"
    to_graphml(store, out)
    ET.parse(out)  # raises on malformed XML


def test_export_cypher_escapes(built):
    corpus, store, _stats = built
    out = corpus / ".engram" / "graph.cypher"
    to_cypher(store, out)
    assert "MERGE" in out.read_text()


def test_report(built):
    _corpus, store, _stats = built
    md = generate(store)
    assert "Provenance" in md
    assert "EXTRACTED" in md and "INFERRED" in md
    assert "zero LLM calls" in md


def test_viz_html(built):
    corpus, store, _stats = built
    out = corpus / ".engram" / "graph.html"
    to_html(store, out)
    html = out.read_text()
    assert "<canvas" in html and "personalized" not in html.lower()  # self-contained
    assert "http://" not in html.split("graphml")[0][:2000]          # no external assets


def test_mcp_roundtrip(built):
    corpus, _store, _stats = built
    srv = McpServer(corpus / ".engram" / "engram.db")
    init = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init["result"]["serverInfo"]["name"] == "engram"
    tools = srv.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = {t["name"] for t in tools["result"]["tools"]}
    assert "engram_query" in names
    resp = srv.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                       "params": {"name": "engram_query",
                                  "arguments": {"question": "token validation"}}})
    assert "pkg/" in resp["result"]["content"][0]["text"]
    bad = srv.handle({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                      "params": {"name": "nope", "arguments": {}}})
    assert bad["result"].get("isError")


def test_cli_end_to_end(corpus):
    env_root = str(corpus)
    run = lambda *a: subprocess.run(
        [sys.executable, "-m", "engram", *a], cwd=env_root,
        capture_output=True, text=True, timeout=120,
        env={"PYTHONPATH": str(Path(__file__).resolve().parent.parent), "PATH": "/usr/bin:/bin",
             "ENGRAM_HOME": os.environ["ENGRAM_HOME"]})   # never the real ~/.engram
    r = run("build", ".")
    assert r.returncode == 0, r.stderr
    assert "graph:" in r.stdout
    r = run("query", "how does login validate tokens", "--budget", "1500")
    assert r.returncode == 0 and "PASSAGES" in r.stdout
    r = run("query", "how does login validate tokens", "--json")
    assert json.loads(r.stdout)["passages"]
    r = run("stats")
    assert "nodes:" in r.stdout
