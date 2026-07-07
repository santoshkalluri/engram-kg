"""Minimal MCP (Model Context Protocol) stdio server — pure stdlib JSON-RPC.

Exposes the graph to any MCP-capable agent:
  engram_query(question, budget) -> hybrid PPR retrieval with passages
  engram_explain(name)           -> node card with true-direction edges
  engram_path(a, b)              -> weighted shortest path
  engram_overview()              -> central nodes + communities
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from . import __version__
from .retrieve import Retriever
from .store import Store

_TOOLS = [
    {
        "name": "engram_query",
        "description": "Ask a natural-language question about the indexed codebase/corpus. "
                       "Returns ranked source passages with file:line citations plus "
                       "relation evidence from the knowledge graph.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "budget": {"type": "integer", "description": "token budget (default 2500)"},
            },
            "required": ["question"],
        },
    },
    {
        "name": "engram_explain",
        "description": "Explain one entity (function/class/file/doc section): "
                       "location, signature, community, and all its edges.",
        "inputSchema": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
    {
        "name": "engram_why",
        "description": "Intent & history of one symbol: line-precise git log, "
                       "fix-density trap score, hidden co-change coupling, and "
                       "HACK/FIXME cautions. Answers 'why is this code like this' "
                       "and 'what will I break'.",
        "inputSchema": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
    {
        "name": "engram_impact",
        "description": "Blast radius of changing a symbol: tests witnessed "
                       "reaching it (will-fail vs shielded tiers), reverse "
                       "dependency closure, entry points hit, hidden "
                       "co-change coupling, trap-score cautions. Use before "
                       "modifying anything.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "depth": {"type": "integer",
                          "description": "closure depth (default 3)"},
            },
            "required": ["name"],
        },
    },
    {
        "name": "engram_path",
        "description": "Weighted shortest path between two named entities.",
        "inputSchema": {
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
            "required": ["a", "b"],
        },
    },
    {
        "name": "engram_overview",
        "description": "Global view: PageRank-central nodes and community map.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "engram_note",
        "description": "Record knowledge the code doesn't say (tribal lore, a "
                       "discovered constraint, a correction of a wrong answer). "
                       "It will be retrieved in future queries. Use "
                       "correction=true for ground truth that overrides.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "about": {"type": "string", "description": "symbol/file it concerns"},
                "correction": {"type": "boolean"},
            },
            "required": ["text"],
        },
    },
    {
        "name": "engram_lessons",
        "description": "Distilled experience from past sessions: corrections, "
                       "notes, preferred entry points, known dead ends. "
                       "Call at session start.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class McpServer:
    def __init__(self, db_path: Path):
        self.retriever = Retriever(Store(db_path))

    def _call_tool(self, name: str, args: dict) -> str:
        r = self.retriever
        if name == "engram_query":
            return r.query(args["question"]).render(int(args.get("budget", 2500)))
        if name == "engram_explain":
            return r.explain(args["name"])
        if name == "engram_why":
            return r.why(args["name"])
        if name == "engram_impact":
            from .impact import impact
            return impact(r.store, r.graph, args["name"],
                          depth=int(args.get("depth", 3)))
        if name == "engram_path":
            return r.path(args["a"], args["b"])
        if name == "engram_overview":
            return r.overview()
        if name == "engram_note":
            from .memory import add_note
            key = add_note(r.store, args["text"], args.get("about"),
                           "correction" if args.get("correction") else "note")
            return f"recorded{' on ' + key if key else ''}"
        if name == "engram_lessons":
            from .memory import lessons
            return lessons(r.store)
        raise ValueError(f"unknown tool {name!r}")

    def handle(self, msg: dict) -> dict | None:
        mid = msg.get("id")
        method = msg.get("method", "")
        if method == "initialize":
            return {"jsonrpc": "2.0", "id": mid, "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "engram", "version": __version__},
            }}
        if method == "notifications/initialized":
            return None
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": mid, "result": {"tools": _TOOLS}}
        if method == "tools/call":
            params = msg.get("params", {})
            try:
                text = self._call_tool(params.get("name", ""),
                                       params.get("arguments", {}) or {})
                return {"jsonrpc": "2.0", "id": mid, "result": {
                    "content": [{"type": "text", "text": text}]}}
            except Exception as exc:  # tool errors go back in-band per MCP spec
                return {"jsonrpc": "2.0", "id": mid, "result": {
                    "content": [{"type": "text", "text": f"error: {exc}"}],
                    "isError": True}}
        if mid is not None:
            return {"jsonrpc": "2.0", "id": mid,
                    "error": {"code": -32601, "message": f"method not found: {method}"}}
        return None

    def serve_forever(self) -> None:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            resp = self.handle(msg)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()


def serve(db_path: Path) -> None:
    McpServer(db_path).serve_forever()
