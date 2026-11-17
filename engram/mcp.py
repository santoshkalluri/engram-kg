"""Minimal MCP (Model Context Protocol) stdio server — pure stdlib JSON-RPC.

Exposes the graph to any MCP-capable agent:
  engram_query(question, budget) -> hybrid PPR retrieval with passages
  engram_explain(name)           -> node card with true-direction edges
  engram_path(a, b, mode)        -> call chain a -> b (or any-relation path)
  engram_overview()              -> central nodes + communities
  engram_orient(show)            -> compact or expanded persistent project model
  engram_model_*                 -> agent-authored claims, gaps, and refresh
  engram_check_*                 -> one rule -> one check per caller / writer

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
        "name": "engram_orient",
        "description": "Get compact project orientation or expand one item into its evidence.",
        "inputSchema": {"type": "object", "properties": {
            "path": _PATH_PROP, "show": {"type": "string"},
            "limit": {"type": "integer", "description": "maximum items per section (default 8)"},
            "workflow_offset": {"type": "integer", "description": "first workflow in this page"},
            "workflow_limit": {"type": "integer", "description": "workflows per page (maximum 100)"}}},
    },
    {
        "name": "engram_model_claim",
        "description": "Record agent-authored project understanding with explicit evidence.",
        "inputSchema": {"type": "object", "properties": {
            "path": _PATH_PROP,
            "kind": {"type": "string", "enum": ["assumption", "invariant", "purpose",
                                                   "responsibility", "state_ownership", "workflow"]},
            "about": {"type": "string"},
            "text": {"type": "string"},
            "evidence": {"type": "array", "items": {"type": "string"}},
            "evidence_ids": {"type": "array", "items": {"type": "string"}}},
            "required": ["kind", "about", "text"]},
    },
    {
        "name": "engram_model_gap",
        "description": "Record an open project knowledge gap linked to claims or evidence.",
        "inputSchema": {"type": "object", "properties": {
            "path": _PATH_PROP,
            "kind": {"type": "string", "enum": ["ambiguity", "assumption", "conflict",
                                                   "question", "runtime"]},
            "about": {"type": "string"},
            "question": {"type": "string"},
            "claim_ids": {"type": "array", "items": {"type": "string"}},
            "evidence_ids": {"type": "array", "items": {"type": "string"}}},
            "required": ["kind", "about", "question"]},
    },
    {
        "name": "engram_model_resolve",
        "description": "Explicitly resolve a project knowledge gap.",
        "inputSchema": {"type": "object", "properties": {
            "path": _PATH_PROP, "gap_id": {"type": "string"}, "claim_id": {"type": "string"},
            "text": {"type": "string"},
            "evidence": {"type": "array", "items": {"type": "string"}}},
            "required": ["gap_id"]},
    },
    {
        "name": "engram_model_chain",
        "description": "Record a source-to-privileged-sink investigation chain with explicit proof gaps.",
        "inputSchema": {"type": "object", "properties": {
            "path": _PATH_PROP, "title": {"type": "string"}, "objective": {"type": "string"},
            "source": {"type": "string"}, "object": {"type": "string"},
            "transition": {"type": "string"}, "primitive": {"type": "string"},
            "sink": {"type": "string"}},
            "required": ["title", "objective", "source", "object", "transition", "primitive", "sink"]},
    },
    {
        "name": "engram_model_chain_show",
        "description": "Show proof state and evidence for an investigation chain.",
        "inputSchema": {"type": "object", "properties": {
            "path": _PATH_PROP, "id": {"type": "string"}}, "required": ["id"]},
    },
    {
        "name": "engram_model_chain_list",
        "description": "List investigation chains and their proof state.",
        "inputSchema": {"type": "object", "properties": {"path": _PATH_PROP}},
    },
    {
        "name": "engram_model_next",
        "description": "Select an open gap or unmodeled component with evidence and priority reasons.",
        "inputSchema": {"type": "object", "properties": {"path": _PATH_PROP}},
    },
    {
        "name": "engram_model_review",
        "description": "Revalidate a stale claim with current evidence.",
        "inputSchema": {"type": "object", "properties": {
            "path": _PATH_PROP, "claim_id": {"type": "string"},
            "evidence": {"type": "array", "items": {"type": "string"}},
            "evidence_ids": {"type": "array", "items": {"type": "string"}}},
            "required": ["claim_id"]},
    },
    {
        "name": "engram_model_retire",
        "description": "Retire a claim and reopen dependent gaps.",
        "inputSchema": {"type": "object", "properties": {
            "path": _PATH_PROP, "claim_id": {"type": "string"}, "reason": {"type": "string"}},
            "required": ["claim_id", "reason"]},
    },
    {
        "name": "engram_model_supersede",
        "description": "Atomically replace a claim with current evidence.",
        "inputSchema": {"type": "object", "properties": {
            "path": _PATH_PROP, "claim_id": {"type": "string"}, "text": {"type": "string"},
            "kind": {"type": "string"}, "about": {"type": "string"},
            "evidence": {"type": "array", "items": {"type": "string"}},
            "evidence_ids": {"type": "array", "items": {"type": "string"}}},
            "required": ["claim_id", "text"]},
    },
    {
        "name": "engram_model_refresh",
        "description": "Refresh model evidence after a successful graph rebuild.",
        "inputSchema": {"type": "object", "properties": {"path": _PATH_PROP}},
    },
    {
        "name": "engram_check_assume",
        "description": "State a rule every caller of a function must keep (\"len never "
                       "exceeds the buffer\"). Opens one check per place that could break "
                       "it: every call site (each line of each function that calls it), "
                       "calls through an ops table / interface, lines that hand it out as "
                       "a callback, and outside callers when it is an entry point. Work "
                       "them with engram_check_next.",
        "inputSchema": {"type": "object", "properties": {
            "path": _PATH_PROP,
            "about": {"type": "string", "description": "the function (name or full key)"},
            "text": {"type": "string", "description": "the rule, as a sentence"}},
            "required": ["about", "text"]},
    },
    {
        "name": "engram_check_invariant",
        "description": "State a rule about Solidity state variables (\"totalShares equals "
                       "the sum of balances\": name both). Opens one check per function "
                       "that writes any of them, including writes through storage pointers "
                       "and library calls, plus code that can write any slot.",
        "inputSchema": {"type": "object", "properties": {
            "path": _PATH_PROP,
            "about": {"type": "array", "items": {"type": "string"},
                      "description": "every state variable in the rule"},
            "text": {"type": "string", "description": "the rule, as a sentence"}},
            "required": ["about", "text"]},
    },
    {
        "name": "engram_check_next",
        "description": "The most important check still waiting for a verdict, with the "
                       "source of the place to judge. Pass check_id to see a specific one.",
        "inputSchema": {"type": "object", "properties": {
            "path": _PATH_PROP, "check_id": {"type": "string"},
            "lines": {"type": "string", "description": "with check_id: `A-B`, show these "
                      "lines of a long checked function"},
            "rule": {"type": "string", "description": "only checks of this rule (claim id)"},
            "scope": {"type": "string", "description": "only places under this path"}}},
    },
    {
        "name": "engram_check_resolve",
        "description": "Give a verdict on a check you have been shown: holds, violated or "
                       "unclear. holds / violated need a note and evidence FILE:LINE with at "
                       "least one line inside the checked function. violated opens a "
                       "hypothesis to prove or refute. unclear keeps it on the list.",
        "inputSchema": {"type": "object", "properties": {
            "path": _PATH_PROP, "check_id": {"type": "string"},
            "verdict": {"type": "string", "enum": ["holds", "violated", "unclear"]},
            "note": {"type": "string"},
            "evidence": {"type": "array", "items": {"type": "string"}}},
            "required": ["check_id", "verdict", "note"]},
    },
    {
        "name": "engram_check_list",
        "description": "Every checked rule with its checks and whether it is validated "
                       "(a rule is validated only while every one of its checks holds).",
        "inputSchema": {"type": "object", "properties": {
            "path": _PATH_PROP, "rule": {"type": "string"},
            "status": {"type": "string",
                       "enum": ["open", "holds", "violated", "unclear", "gone"]}}},
    },
    {
        "name": "engram_audit_next",
        "description": "Audit a scope without skipping anything. The tool hands out the work "
                       "one task at a time, with the code on screen: a section of a file "
                       "(say what each function relies on that the code does not itself make "
                       "sure of, what you could not tell, what goes wrong), a check (one "
                       "caller that must keep a stated rule) or a question about other code. "
                       "Pass `start` (a folder or file, \"\" for everything) to begin; "
                       "afterwards call it with no arguments for the next task. There is no "
                       "task that asks whether the code is fine.",
        "inputSchema": {"type": "object", "properties": {
            "path": _PATH_PROP,
            "start": {"type": "string", "description": "begin (or pick up) the audit of "
                      "this folder or file; \"\" = the whole repository"},
            "show": {"type": "string", "description": "show this section again (section id "
                     "or a function name)"}}},
    },
    {
        "name": "engram_audit_answer",
        "description": "Answer the audit task you were shown. For a section: relies "
                       "(\"FUNCTION: rule every caller must keep\"; each becomes one check "
                       "per caller), invariants (Solidity, \"VARIABLE: rule\"), questions, "
                       "defects (\"LINE: what goes wrong\"), or nothing (\"LINE: why it "
                       "relies on nothing outside itself\"). For a question (id gap-...): "
                       "answer (\"LINE: the answer\", or \"open\"). Checks are answered "
                       "with engram_check_resolve.",
        "inputSchema": {"type": "object", "properties": {
            "path": _PATH_PROP, "id": {"type": "string"},
            "relies": {"type": "array", "items": {"type": "string"}},
            "invariants": {"type": "array", "items": {"type": "string"}},
            "questions": {"type": "array", "items": {"type": "string"}},
            "defects": {"type": "array", "items": {"type": "string"}},
            "nothing": {"type": "string"}, "answer": {"type": "string"}},
            "required": ["id"]},
    },
    {
        "name": "engram_audit_report",
        "description": "The audit report, written by the tool from the records: functions "
                       "examined and not examined, rules stated, checks that hold / are "
                       "violated / are unclear, hypotheses to prove or refute, open "
                       "questions. Give this to the user instead of a verdict of your own.",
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
        if name == "engram_orient":
            from .project.orientation import build_orientation, orientation_item
            ledger_db = r.store.db_path.parent / "ledger.db"
            data = (orientation_item(r.store, ledger_db, args["show"]) if args.get("show") else
                    build_orientation(r.store, ledger_db, int(args.get("limit", 8)),
                                      int(args.get("workflow_offset", 0)),
                                      args.get("workflow_limit")))
            return json.dumps(data, sort_keys=True)
        if name == "engram_model_claim":
            from .project.model import add_claim
            result = add_claim(r.store.db_path, args["kind"], args["about"], args["text"],
                               args.get("evidence", []), args.get("evidence_ids", []))
            return json.dumps(result, sort_keys=True)
        if name == "engram_model_gap":
            from .project.model import add_gap
            result = add_gap(r.store.db_path, args["kind"], args["about"], args["question"],
                             args.get("claim_ids", []), args.get("evidence_ids", []))
            return json.dumps(result, sort_keys=True)
        if name == "engram_model_resolve":
            from .project.model import resolve_gap
            result = resolve_gap(r.store.db_path, args["gap_id"], args.get("claim_id"),
                                 args.get("text"), args.get("evidence", []))
            return json.dumps(result, sort_keys=True)
        if name == "engram_model_chain":
            from .project.chain import create_chain
            result = create_chain(
                r.store.db_path, args["title"], args["objective"], args["source"],
                args["object"], args["transition"], args["primitive"], args["sink"])
            return json.dumps(result, sort_keys=True)
        if name == "engram_model_chain_show":
            from .project.chain import show_chain
            return json.dumps(show_chain(r.store.db_path, args["id"]), sort_keys=True)
        if name == "engram_model_chain_list":
            from .project.chain import list_chains
            return json.dumps(list_chains(r.store.db_path), sort_keys=True)
        if name == "engram_model_next":
            from .project.next import next_gap
            return json.dumps(next_gap(r.store.db_path), sort_keys=True)
        if name == "engram_model_review":
            from .project.model import review_claim
            result = review_claim(r.store.db_path, args["claim_id"],
                                  args.get("evidence", []), args.get("evidence_ids", []))
            return json.dumps(result, sort_keys=True)
        if name == "engram_model_retire":
            from .project.model import retire_claim
            return json.dumps(retire_claim(r.store.db_path, args["claim_id"], args["reason"]),
                              sort_keys=True)
        if name == "engram_model_supersede":
            from .project.model import supersede_claim
            result = supersede_claim(r.store.db_path, args["claim_id"], args["text"],
                                     args.get("kind"), args.get("about"),
                                     args.get("evidence", []), args.get("evidence_ids", []))
            return json.dumps(result, sort_keys=True)
        if name == "engram_model_refresh":
            from .project.refresh import refresh_model
            return json.dumps(refresh_model(r.store.db_path), sort_keys=True)
        if name.startswith("engram_check_"):
            from .project import checks
            db = r.store.db_path
            if name == "engram_check_assume":
                return checks.render_rule(checks.declare(db, "callers", args["about"],
                                                         args["text"]))
            if name == "engram_check_invariant":
                return checks.render_rule(checks.declare(db, "writers", args["about"],
                                                         args["text"]))
            if name == "engram_check_next":
                if args.get("check_id"):
                    span = None
                    if args.get("lines"):
                        lo, _, hi = str(args["lines"]).partition("-")
                        span = (int(lo), int(hi or lo))
                    return checks.render_card(checks.show_check(db, args["check_id"],
                                                                lines=span))
                return checks.render_card(checks.next_check(db, args.get("rule"),
                                                            args.get("scope")))
            if name == "engram_check_resolve":
                return checks.render_verdict(checks.resolve_check(
                    db, args["check_id"], args["verdict"], args["note"],
                    args.get("evidence", [])))
            return checks.render_status(checks.status(db, args.get("rule"),
                                                      args.get("status")))
        if name.startswith("engram_audit_"):
            from .project import audit
            db = r.store.db_path
            if name == "engram_audit_report":
                return audit.render_report(audit.report(db))
            if name == "engram_audit_next":
                if args.get("start") is not None:
                    audit.start(db, str(args["start"]))
                if args.get("show"):
                    return audit.render_task(audit.show_place(db, str(args["show"])))
                return audit.render_task(audit.next_task(db))
            item = str(args["id"])
            if item.startswith("gap-"):
                reply = str(args.get("answer") or "").strip()
                line, _, text = reply.partition(":")
                if reply == "open" or not reply:
                    audit.answer_question(db, item, None)
                    return f"{item}: left open; it stays in the report"
                if not line.strip().isdigit():
                    raise ValueError("answer is written 'LINE: the answer' (or 'open')")
                defect = (args.get("defects") or [None])[0]
                got = audit.answer_question(db, item, text.strip(), int(line), defect)
                return f"{item}: answered" + (f"; hypothesis {got['defect']} opened"
                                              if got.get("defect") else "")
            return audit.render_answer(audit.answer(
                db, item, args.get("relies") or [], args.get("invariants") or [],
                args.get("questions") or [], args.get("defects") or [],
                args.get("nothing") or None))
        if name == "engram_note":
            from .memory import add_note
            # graph writes use their own short-lived read-write store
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
