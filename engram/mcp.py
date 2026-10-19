"""Minimal MCP (Model Context Protocol) stdio server — pure stdlib JSON-RPC.

Exposes the graph to any MCP-capable agent:
  engram_query(question, budget) -> hybrid PPR retrieval with passages
  engram_explain(name)           -> node card with true-direction edges
  engram_path(a, b, mode)        -> call chain a -> b (or any-relation path)
  engram_overview()              -> central nodes + communities

Only maps built on this machine are used (registry.trusted): a
`.engram/engram.db` that came with the code gets a one-line refusal.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from . import __version__
from .retrieve import Retriever
from .store import Store

_PATH_PROP = {"type": "string",
              "description": "a file or folder inside the repo to use (default: the "
                             "server's working directory); the nearest .engram map is used"}

_TOOLS = [
    {
        "name": "engram_query",
        "description": "Ask a natural-language question about the indexed codebase/corpus. "
                       "Returns ranked source passages with file:line citations plus "
                       "relation evidence from the knowledge graph.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": _PATH_PROP,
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
            "properties": {"name": {"type": "string"}, "path": _PATH_PROP},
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
            "properties": {"name": {"type": "string"}, "path": _PATH_PROP},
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
                "path": _PATH_PROP,
                "name": {"type": "string"},
                "depth": {"type": "integer",
                          "description": "closure depth (default 3)"},
            },
            "required": ["name"],
        },
    },
    {
        "name": "engram_path",
        "description": "Path between two named entities. For two functions: the "
                       "call chain a -> b (caller to callee, through function-pointer "
                       "slots); mode 'any' gives the weighted shortest path over every "
                       "relation in either direction.",
        "inputSchema": {
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"type": "string"},
                           "mode": {"type": "string", "enum": ["auto", "calls", "any"],
                                    "description": "auto (default): calls when both "
                                                   "ends are code"},
                           "path": _PATH_PROP},
            "required": ["a", "b"],
        },
    },
    {
        "name": "engram_overview",
        "description": "Global view: PageRank-central nodes and community map.",
        "inputSchema": {"type": "object", "properties": {"path": _PATH_PROP}},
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
                "path": _PATH_PROP,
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
        "inputSchema": {"type": "object", "properties": {"path": _PATH_PROP}},
    },
]


class McpServer:
    """One server for every session: the map is found per call (from the
    tool's optional `path`, else the server's working directory), so the
    server starts anywhere and never fails just because a folder has no map."""

    def __init__(self, db_path: Path | None = None):
        self.fixed = Path(db_path) if db_path else None
        self._open: dict[Path, Retriever] = {}
        self._note = ""
        self._refusal = ""

    def _retriever(self, args: dict) -> Retriever | None:
        db = self.fixed
        self._note = ""
        self._refusal = ""
        if db is None:
            from . import registry
            where = Path(args.get("path") or ".")
            if not where.is_absolute():
                where = Path.cwd() / where
            here = where if where.is_dir() else where.parent
            db, untrusted = registry.nearest_map(here)
            if db is None:
                # another copy's map, only once it is verified identical
                m = registry.lookup(here.resolve())
                if m.kind == "identical":
                    db = m.db
                    self._note = (f"[map of {registry.clean(m.map_root)}, verified identical "
                                  f"to this copy ({registry.clean(m.root)})]\n")
                elif untrusted is not None:
                    self._refusal = registry.untrusted_note(untrusted)
                elif m.kind in ("checking", "differs"):
                    self._note = (f" A map of {registry.clean(m.map_root)} looks like this copy ("
                                  + ("being compared file by file in the background; "
                                     "ask again shortly" if m.kind == "checking" else
                                     ("but " + ("some files differ" if m.ndiff < 0 else
                                             f"{m.ndiff} file(s) differ") + ", so it is not used"))
                                  + ").")
        if db is None or not db.is_file():
            return None
        if db not in self._open:
            self._open[db] = Retriever(Store(db, readonly=True))   # reads never write
        return self._open[db]

    def _call_tool(self, name: str, args: dict) -> str:
        if name not in {t["name"] for t in _TOOLS}:
            raise ValueError(f"unknown tool {name!r}")
        r = self._retriever(args)
        if r is None and self._refusal:
            return self._refusal
        if r is None:
            where = args.get("path") or str(Path.cwd())
            return (f"no engram map covers {where}. Build one from the repo root with "
                    f"`engram build .`, or pass `path` pointing inside a mapped repo."
                    f"{self._note}")
        return self._note + self._dispatch(r, name, args)

    def _dispatch(self, r: Retriever, name: str, args: dict) -> str:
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
            return r.path(args["a"], args["b"], mode=args.get("mode") or "auto")
        if name == "engram_overview":
            return r.overview()
        if name == "engram_note":
            from .memory import add_note
            # the only writing tool: its own short-lived read-write store
            ws = Store(r.store.db_path)
            try:
                key = add_note(ws, args["text"], args.get("about"),
                               "correction" if args.get("correction") else "note")
            finally:
                ws.close()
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


def serve(db_path: Path | None = None) -> None:
    McpServer(db_path).serve_forever()
