"""engram CLI.

  engram build [PATH]              build/update the graph (incremental)
  engram query "QUESTION"          hybrid PPR retrieval with passages
  engram explain NAME              node card
  engram path A B [--any]         call chain A -> B (or any-relation path)
  engram overview                  central nodes + communities
  engram orient [--show ID]        compact project model; expand one item
  engram model next|claim|gap|chain|resolve|review|supersede|retire|refresh
                                   persistent agent-developed understanding
  engram check assume|invariant|next|show|resolve|list
                                   one rule -> one check per caller / writer
  engram audit start|next|answer|report|run
                                   the tool hands out every function and every
                                   check as one task and writes the report
  engram report                    write REPORT.md
  engram viz                       write graph.html (self-contained)
  engram export json|graphml|cypher|dot
  engram serve                     MCP stdio server
  engram watch [PATH]              poll for changes, rebuild incrementally
  engram stats                     store statistics

Only maps built on this machine are used (registry.trusted); `--db` is an
explicit choice and is used as given.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

from . import __version__
from .pipeline import build, default_db_path
from .project.model import CLAIM_KINDS, GAP_KINDS
from .store import Store


def _find_db(start: Path) -> Path | None:
    """The nearest TRUSTED map covering `start` (see registry.trusted)."""
    from . import registry
    return registry.nearest_map(start)[0]


def _set_aside_unregistered(db: Path, root: Path) -> None:
    """Never build on top of a map this machine did not build: an incremental
    build keeps the old rows of every unchanged file, so a planted map's facts
    would survive and then be registered as trusted. Move it (and its ledger)
    aside and build fresh — also a planted ledger.db with no map beside it. A
    registered map of ANOTHER tree, or a new map through a symlinked `.engram`
    (a clone can ship `.engram -> ~`), is refused, never written."""
    import os
    from . import registry
    got = registry.registered(db) if db.exists() else None
    if got is not None:
        if os.path.realpath(got[0]) == os.path.realpath(root):
            return
        print(f"refusing: {registry.clean(db)} is the map of {registry.clean(got[0])}, "
              f"not of {registry.clean(root)}; pass another --db", file=sys.stderr)
        raise SystemExit(1)
    if db.parent.is_symlink():
        print(f"refusing: {registry.clean(db.parent)} is a symlink to "
              f"{registry.clean(os.path.realpath(db.parent))}; for a map stored elsewhere "
              f"pass --db there explicitly", file=sys.stderr)
        raise SystemExit(1)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    old = [f for f in (db, Path(f"{db}-wal"), Path(f"{db}-shm"), db.parent / "ledger.db")
           if f.exists() or f.is_symlink()]
    for f in old:
        f.rename(f.with_name(f"{f.name}.untrusted-{stamp}"))
    if old:
        print(f"note: {registry.clean(db.parent)} held map files this machine did not "
              f"build; moved aside (*.untrusted-{stamp}) and building a fresh map",
              file=sys.stderr)


def _copy_db(start: Path) -> Path | None:
    """No map here: another copy's map, but only once verified identical."""
    from . import registry
    m = registry.lookup(start.resolve())
    if m.kind == "identical":
        print(f"[map of {m.map_root}, verified identical to this copy ({m.root})]",
              file=sys.stderr)
        return m.db
    if m.kind == "checking":
        print(f"a map of {m.map_root} looks like this copy; it is being compared file "
              f"by file in the background — try again shortly", file=sys.stderr)
    elif m.kind == "differs":
        n = "some files" if m.ndiff < 0 else f"{m.ndiff} file(s)"
        print(f"the closest map ({m.map_root}) differs from this copy in {n}, "
              f"so it is not used", file=sys.stderr)
    return None


# commands that write to the map; every other command opens it readonly
_WRITE_CMDS = {"note", "feedback", "observe"}


def _open_store(args, readonly: bool = True) -> Store:
    if getattr(args, "db", None):
        db = Path(args.db)
    else:
        from . import registry
        db, untrusted = registry.nearest_map(Path.cwd())
        if db is None:
            db = _copy_db(Path.cwd())
        if db is None and untrusted is not None:
            print(registry.untrusted_note(untrusted), file=sys.stderr)
            raise SystemExit(1)
    if db is None or not db.exists():
        print("no graph found — run `engram build [path]` first", file=sys.stderr)
        raise SystemExit(1)
    return Store(db, readonly=readonly)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="engram", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"engram {__version__}")
    ap.add_argument("--db", help="path to engram.db (default: nearest .engram/engram.db)")
    sub = ap.add_subparsers(dest="cmd")

    p = sub.add_parser("build", help="build or incrementally update the graph")
    p.add_argument("path", nargs="?", default=".")
    p.add_argument("--no-git", action="store_true",
                   help="skip the git intent layer (history/co-change mining)")

    p = sub.add_parser("query", help="ask a question")
    p.add_argument("question")
    p.add_argument("--budget", type=int, default=2500, help="token budget for output")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.add_argument("--top", type=int, default=25, help="PPR nodes to consider")

    p = sub.add_parser("explain", help="explain one entity")
    p.add_argument("name")

    p = sub.add_parser("why", help="intent & history of one symbol: line-precise "
                                   "git log, trap score, hidden coupling, cautions")
    p.add_argument("name")

    p = sub.add_parser("impact", help="blast radius: what depends on a symbol, "
                                      "transitively, plus hidden coupling")
    p.add_argument("name")
    p.add_argument("--depth", type=int, default=3)

    p = sub.add_parser("path", help="path between two entities (call direction "
                                    "for two functions; --any for any relation)")
    p.add_argument("a")
    p.add_argument("b")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--calls", action="store_const", const="calls", dest="mode",
                   help="call direction only: caller -> callee (default for functions)")
    g.add_argument("--any", action="store_const", const="any", dest="mode",
                   help="weighted shortest path over every relation, either direction")

    sub.add_parser("overview", help="global view: central nodes + communities")

    p = sub.add_parser("orient", help="compact project understanding and open knowledge gaps")
    p.add_argument("--show", help="expand one orientation, claim, evidence, or gap ID")
    p.add_argument("--limit", type=int, default=8, help="maximum items per section")
    p.add_argument("--workflow-offset", type=int, default=0,
                   help="first workflow in this page (default 0)")
    p.add_argument("--workflow-limit", type=int,
                   help="workflows per page (default: --limit, maximum 100)")
    p.add_argument("--json", action="store_true", help="machine-readable output")

    p = sub.add_parser("model", help="record and refresh agent-developed project understanding")
    msub = p.add_subparsers(dest="model_cmd", required=True)
    mc = msub.add_parser("claim", help="record an evidence-linked architectural claim")
    mc.add_argument("--kind", required=True, choices=sorted(CLAIM_KINDS))
    mc.add_argument("--about", required=True)
    mc.add_argument("--text", required=True)
    mc.add_argument("--evidence", action="append", default=[],
                    help="source range FILE:LINE or FILE:A-B; repeat for multiple citations")
    mc.add_argument("--evidence-id", action="append", default=[],
                    help="reuse an existing evidence ID; repeat for multiple citations")
    mc.add_argument("--json", action="store_true")
    mg = msub.add_parser("gap", help="record an open project knowledge gap")
    mg.add_argument("--kind", required=True, choices=sorted(GAP_KINDS))
    mg.add_argument("--about", required=True)
    mg.add_argument("--question", required=True)
    mg.add_argument("--claim", action="append", default=[], help="linked claim ID; repeatable")
    mg.add_argument("--evidence", action="append", default=[], help="linked evidence ID; repeatable")
    mg.add_argument("--json", action="store_true")
    mr = msub.add_parser("resolve", help="resolve a knowledge gap explicitly")
    mr.add_argument("gap_id")
    mr.add_argument("--claim", help="supporting claim ID")
    mr.add_argument("--text", help="resolution text")
    mr.add_argument("--evidence", action="append", default=[], help="FILE:LINE or FILE:A-B")
    mr.add_argument("--json", action="store_true")
    mv = msub.add_parser("review", help="revalidate a stale claim with current evidence")
    mv.add_argument("claim_id")
    mv.add_argument("--evidence", action="append", default=[],
                    help="current source range; repeat for multiple citations")
    mv.add_argument("--evidence-id", action="append", default=[],
                    help="existing current evidence ID; repeatable")
    mv.add_argument("--json", action="store_true")
    mt = msub.add_parser("retire", help="retire a claim and reopen dependent gaps")
    mt.add_argument("claim_id")
    mt.add_argument("--reason", required=True)
    mt.add_argument("--json", action="store_true")
    ms = msub.add_parser("supersede", help="replace a claim atomically")
    ms.add_argument("claim_id")
    ms.add_argument("--text", required=True)
    ms.add_argument("--kind", choices=sorted(CLAIM_KINDS))
    ms.add_argument("--about")
    ms.add_argument("--evidence", action="append", default=[],
                    help="current source range; repeat for multiple citations")
    ms.add_argument("--evidence-id", action="append", default=[],
                    help="existing current evidence ID; repeatable")
    ms.add_argument("--json", action="store_true")
    mch = msub.add_parser("chain", help="record a source-to-privileged-sink investigation chain")
    mch.add_argument("--title", required=True)
    mch.add_argument("--objective", required=True)
    for role in ("source", "object", "transition", "primitive", "sink"):
        mch.add_argument(f"--{role}", required=True)
    mch.add_argument("--json", action="store_true")
    mcs = msub.add_parser("chain-show", help="show proof state for an investigation chain")
    mcs.add_argument("--id", required=True)
    mcs.add_argument("--json", action="store_true")
    mcl = msub.add_parser("chain-list", help="list investigation chains")
    mcl.add_argument("--json", action="store_true")
    mn = msub.add_parser("next", help="select the next open investigation gap")
    mn.add_argument("--json", action="store_true")
    mf = msub.add_parser("refresh", help="refresh evidence after a graph rebuild")
    mf.add_argument("--json", action="store_true")

    p = sub.add_parser("report", help="write REPORT.md")
    p.add_argument("--out", default=None)

    p = sub.add_parser("check", help="one rule -> one check per caller / writer that "
                                     "could break it; work the queue")
    csub = p.add_subparsers(dest="check_cmd", required=True)
    ca = csub.add_parser("assume", help="a rule every caller of a function must keep: "
                                        "opens one check per call site")
    ca.add_argument("--about", required=True, help="the function (name or full key)")
    ca.add_argument("--text", required=True, help="the rule, as a sentence")
    ca.add_argument("--text-limit", type=int, metavar="N",
                    help="open up to N checks for lines that spell the name with no link "
                         "in the map (default 200; more than that become one check that "
                         "can never hold)")
    ca.add_argument("--json", action="store_true")
    ci = csub.add_parser("invariant", help="a rule about Solidity state variables: "
                                           "opens one check per function that writes any")
    ci.add_argument("--about", required=True, action="append",
                    help="a state variable the rule is about (name or full key); repeat "
                         "for every variable in the rule")
    ci.add_argument("--text", required=True, help="the rule, as a sentence")
    ci.add_argument("--json", action="store_true")
    cn = csub.add_parser("next", help="the most important check still waiting, with source")
    cn.add_argument("--rule", help="only checks of this rule (claim id)")
    cn.add_argument("--scope", help="only places under this path")
    cn.add_argument("--json", action="store_true")
    cs = csub.add_parser("show", help="show one check with its source")
    cs.add_argument("id")
    cs.add_argument("--lines", metavar="A-B",
                    help="show these lines of the checked function (long functions are "
                         "shown as windows around the call line by default)")
    cs.add_argument("--json", action="store_true")
    cr = csub.add_parser("resolve", help="give a verdict on one check")
    cr.add_argument("id")
    cr.add_argument("--verdict", required=True, choices=["holds", "violated", "unclear"])
    cr.add_argument("--note", required=True, help="why, in a sentence")
    cr.add_argument("--evidence", action="append", default=[],
                    help="FILE:LINE or FILE:A-B; repeatable (holds / violated need one "
                         "inside the checked function)")
    cr.add_argument("--json", action="store_true")
    cl = csub.add_parser("list", help="every rule with its checks")
    cl.add_argument("--rule", help="only this rule (claim id)")
    cl.add_argument("--status", choices=["open", "holds", "violated", "unclear", "gone"])
    cl.add_argument("--json", action="store_true")

    p = sub.add_parser("audit", help="the tool hands out the work one task at a time "
                                     "and writes the report itself")
    asub = p.add_subparsers(dest="audit_cmd", required=True)
    aa = asub.add_parser("start", help="list every function under PATH as a place to examine")
    aa.add_argument("scope", nargs="?", default="", help="folder or file (default: everything)")
    aa.add_argument("--all", action="store_true",
                    help="include tests, examples and vendored code")
    aa.add_argument("--section-lines", type=int, metavar="N",
                    help="hand functions of one file out together up to N lines (default 350)")
    aa.add_argument("--json", action="store_true")
    an = asub.add_parser("next", help="the next task: a section of code to examine or a "
                                      "check to judge")
    an.add_argument("--run", help="audit id (default: the latest)")
    an.add_argument("--json", action="store_true")
    ah = asub.add_parser("show", help="one section again, with its code")
    ah.add_argument("id", help="the section id or a function name")
    ah.add_argument("--run", help="audit id (default: the latest)")
    ah.add_argument("--json", action="store_true")
    aw = asub.add_parser("answer", help="say what the functions of a section rely on, what "
                                        "you could not tell, and what goes wrong")
    aw.add_argument("id", help="the section id printed on the card")
    aw.add_argument("--relies", action="append", default=[], metavar="'FUNCTION: RULE'",
                    help="a rule every caller of that function must keep; repeatable")
    aw.add_argument("--answer", action="append", default=[], metavar="'GAP-ID LINE: TEXT'",
                    help="answer an open question printed on the card")
    aw.add_argument("--invariant", action="append", default=[], metavar="'VARIABLE: RULE'",
                    help="Solidity: a rule every writer of a state variable must keep")
    aw.add_argument("--question", action="append", default=[], metavar="TEXT",
                    help="something this card does not let you decide; repeatable")
    aw.add_argument("--defect", action="append", default=[], metavar="'LINE: WHAT'",
                    help="something wrong in this function; repeatable")
    aw.add_argument("--nothing", metavar="'LINE: WHY'",
                    help="it relies on nothing outside itself and nothing is wrong")
    aw.add_argument("--run", help="audit id (default: the latest)")
    aw.add_argument("--json", action="store_true")
    ar = asub.add_parser("report", help="what was examined, what is broken, what nobody "
                                        "looked at")
    ar.add_argument("--run", help="audit id (default: the latest)")
    ar.add_argument("--out", help="also write the report to this file")
    ar.add_argument("--json", action="store_true")
    au = asub.add_parser("run", help="drive an agent through the tasks, one card per call")
    au.add_argument("--agent", required=True,
                    help="`claude`, `codex`, or a command that reads a prompt on stdin and "
                         "prints the reply")
    au.add_argument("--model", help="model name passed to claude / codex")
    au.add_argument("--max", type=int, metavar="N", help="stop after N tasks")
    au.add_argument("--minutes", type=float, metavar="M", help="stop after M minutes")
    au.add_argument("--no-probes", action="store_true",
                    help="do not test attention. By default every section is first sent "
                         "with one safety check deleted and counts as read only when the "
                         "agent points at it; every `holds` is asked again with the check "
                         "it cites deleted")
    au.add_argument("--run", help="audit id (default: the latest)")
    au.add_argument("--json", action="store_true")

    p = sub.add_parser("viz", help="write interactive graph.html")
    p.add_argument("--out", default=None)

    p = sub.add_parser("export", help="export the graph")
    p.add_argument("format", choices=["json", "graphml", "cypher", "dot"])
    p.add_argument("--out", default=None)

    p = sub.add_parser("observe", help="run a command under the runtime tracer "
                                       "and merge observed calls into the graph "
                                       "(e.g. engram observe -- pytest -q)")
    p.add_argument("command", nargs=argparse.REMAINDER,
                   help="command to run (prefix with -- to pass flags)")

    p = sub.add_parser("note", help="record lore the code doesn't say "
                                    "(attached to a symbol with --about)")
    p.add_argument("text")
    p.add_argument("--about", help="symbol/file the note is about")
    p.add_argument("--correction", action="store_true",
                   help="mark as ground truth that overrides prior answers")

    p = sub.add_parser("feedback", help="mark the last query useful|dead_end|corrected")
    p.add_argument("outcome", choices=["useful", "dead_end", "corrected"])
    p.add_argument("--note", help="with corrected: what the right answer was")
    p.add_argument("--about", help="symbol the correction is about")

    sub.add_parser("lessons", help="distilled experience: corrections, notes, "
                                   "preferred entry points, dead ends")

    sub.add_parser("blindspots", help="self-audit: extraction fidelity, opaque "
                                      "files, unresolved refs, runtime coverage")

    sub.add_parser("serve", help="MCP stdio server")
    sub.add_parser("maps", help="every built map, and copies checked against them")

    p = sub.add_parser("watch", help="poll for changes and rebuild")
    p.add_argument("path", nargs="?", default=".")
    p.add_argument("--interval", type=float, default=3.0)

    sub.add_parser("stats", help="store statistics")

    p = sub.add_parser("coverage", help="how much of a scope the agent has seen / "
                       "examined, and the most important unexamined parts")
    p.add_argument("scope", nargs="?", default="", help="path prefix, e.g. net/sched")
    p.add_argument("--next", type=int, default=10, help="how many unexamined parts to list")

    p = sub.add_parser("ledger", help="record / list self-asked questions with checked evidence")
    lsub = p.add_subparsers(dest="ledger_cmd")
    a = lsub.add_parser("add", help="record a question you asked about a part")
    a.add_argument("--about", required=True, help="name, key (file::qual) or file path")
    a.add_argument("--question", required=True)
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--answer")
    g.add_argument("--open", action="store_true", help="asked but not answered yet")
    a.add_argument("--evidence", action="append", default=[], help="FILE:LINE or FILE:A-B")
    a.add_argument("--claim", action="append", default=[], help="'A -> B' (A depends on B)")
    a.add_argument("--agent", default="")
    li = lsub.add_parser("list", help="list recorded questions")
    li.add_argument("scope", nargs="?", default="")
    li.add_argument("--open", action="store_true", help="only open questions")
    se = lsub.add_parser("seen", help="mark lines as displayed (agents without the hook)")
    se.add_argument("target", help="FILE or FILE:A-B")

    args = ap.parse_args(argv)
    if not args.cmd:
        ap.print_help()
        return 0

    if args.cmd == "build":
        root = Path(args.path).resolve()
        if not root.exists():
            print(f"path not found: {root}", file=sys.stderr)
            return 1
        db = Path(args.db) if args.db else default_db_path(root)
        _set_aside_unregistered(db, root)
        stats = build(root, db, progress=print, use_git=not args.no_git)
        print(stats.summary())
        print(f"db: {db}")
        return 0

    if args.cmd == "watch":
        root = Path(args.path).resolve()
        db = Path(args.db) if args.db else default_db_path(root)
        _set_aside_unregistered(db, root)
        print(f"watching {root} (ctrl-c to stop)")
        try:
            while True:
                stats = build(root, db)
                if stats.files_extracted or stats.files_deleted:
                    print(f"[{time.strftime('%H:%M:%S')}] {stats.summary()}")
                time.sleep(args.interval)
        except KeyboardInterrupt:
            return 0

    if args.cmd == "maps":
        from . import registry
        return registry.main(["list"])
    if args.cmd == "serve":
        # an MCP server registered for every session starts in any folder:
        # the map is found per call (see mcp.McpServer), never required here
        from .mcp import serve
        serve(Path(args.db) if getattr(args, "db", None) else None)
        return 0

    store = _open_store(args, readonly=args.cmd not in _WRITE_CMDS)
    out_dir = store.db_path.parent

    if args.cmd == "query":
        from .retrieve import Retriever
        ans = Retriever(store).query(args.question, top_nodes=args.top)
        print(ans.to_json() if args.json else ans.render(args.budget))
    elif args.cmd == "explain":
        from .retrieve import Retriever
        print(Retriever(store).explain(args.name))
    elif args.cmd == "why":
        from .retrieve import Retriever
        print(Retriever(store).why(args.name))
    elif args.cmd == "impact":
        from .graphops import Graph
        from .impact import impact
        print(impact(store, Graph(store), args.name, depth=args.depth))
    elif args.cmd == "orient":
        from .project.orientation import build_orientation, orientation_item
        from .project.render import render_orientation
        ledger_db = store.db_path.parent / "ledger.db"
        data = (orientation_item(store, ledger_db, args.show) if args.show else
                build_orientation(store, ledger_db, limit=args.limit,
                                  workflow_offset=args.workflow_offset,
                                  workflow_limit=args.workflow_limit))
        if args.json:
            print(json.dumps(data, sort_keys=True))
        elif args.show:
            print(json.dumps(data, indent=2, sort_keys=True))
        else:
            print(render_orientation(data))
    elif args.cmd == "model":
        from .project.model import (
            add_claim, add_gap, resolve_gap, retire_claim, review_claim, supersede_claim,
        )
        from .project.refresh import refresh_model
        try:
            if args.model_cmd == "claim":
                result = add_claim(store.db_path, args.kind, args.about, args.text,
                                   args.evidence, args.evidence_id)
                if args.kind in ("assumption", "invariant"):
                    print("note: this records the claim as you cite it. It does NOT open a "
                          "check per call site / writer. For a rule callers or writers must "
                          f"keep, use `engram check {'assume' if args.kind == 'assumption' else 'invariant'}"
                          " --about ... --text ...`.", file=sys.stderr)
            elif args.model_cmd == "gap":
                result = add_gap(store.db_path, args.kind, args.about, args.question,
                                 args.claim, args.evidence)
            elif args.model_cmd == "resolve":
                result = resolve_gap(store.db_path, args.gap_id, args.claim,
                                     args.text, args.evidence)
            elif args.model_cmd == "review":
                result = review_claim(store.db_path, args.claim_id,
                                      args.evidence, args.evidence_id)
            elif args.model_cmd == "retire":
                result = retire_claim(store.db_path, args.claim_id, args.reason)
            elif args.model_cmd == "supersede":
                result = supersede_claim(store.db_path, args.claim_id, args.text,
                                         args.kind, args.about, args.evidence, args.evidence_id)
            elif args.model_cmd == "chain":
                from .project.chain import create_chain
                result = create_chain(store.db_path, args.title, args.objective, args.source,
                                      args.object, args.transition, args.primitive, args.sink)
            elif args.model_cmd == "chain-show":
                from .project.chain import show_chain
                result = show_chain(store.db_path, args.id)
            elif args.model_cmd == "chain-list":
                from .project.chain import list_chains
                result = list_chains(store.db_path)
            elif args.model_cmd == "next":
                from .project.next import next_gap
                result = next_gap(store.db_path)
            else:
                result = refresh_model(store.db_path)
        except (ValueError, OSError) as e:
            print(f"error: {e}", file=sys.stderr)
            store.close()
            return 1
        if args.model_cmd == "next" and not args.json:
            from .project.next import render_next
            print(render_next(result))
            from .project.checks import open_count
            waiting = open_count(store.db_path)
            if waiting:
                print(f"\nCHECKS WAITING: {waiting} (engram check next)")
        else:
            print(json.dumps(result, sort_keys=True) if args.json else
                  json.dumps(result, indent=2, sort_keys=True))
    elif args.cmd == "check":
        from .project import checks
        try:
            if args.check_cmd in ("assume", "invariant"):
                result = checks.declare(
                    store.db_path, "callers" if args.check_cmd == "assume" else "writers",
                    args.about, args.text, getattr(args, "text_limit", None))
                text = checks.render_rule(result)
            elif args.check_cmd == "next":
                result = checks.next_check(store.db_path, args.rule, args.scope,
                                           session=os.environ.get("ENGRAM_SESSION", ""))
                text = checks.render_card(result)
            elif args.check_cmd == "show":
                span = None
                if args.lines:
                    try:
                        lo, _, hi = args.lines.partition("-")
                        span = (int(lo), int(hi or lo))
                    except ValueError:
                        raise ValueError("--lines takes A-B, two line numbers") from None
                result = checks.show_check(store.db_path, args.id,
                                           session=os.environ.get("ENGRAM_SESSION", ""),
                                           lines=span)
                text = checks.render_card(result)
            elif args.check_cmd == "resolve":
                result = checks.resolve_check(store.db_path, args.id, args.verdict,
                                              args.note, args.evidence)
                text = checks.render_verdict(result)
            else:
                result = checks.status(store.db_path, args.rule, args.status)
                text = checks.render_status(result)
        except (ValueError, OSError, sqlite3.OperationalError) as e:
            what = (f"cannot write the check ledger next to {store.db_path} ({e}); checks "
                    "need a writable .engram folder"
                    if isinstance(e, sqlite3.OperationalError) else str(e))
            print(f"error: {what}", file=sys.stderr)
            store.close()
            return 1
        print(json.dumps(result, sort_keys=True, default=list) if args.json else text)
    elif args.cmd == "audit":
        from .project import audit
        try:
            if args.audit_cmd == "start":
                result = audit.start(store.db_path, args.scope, args.all, args.section_lines)
                text = audit.render_report(result) + "\n\nnext: engram audit next"
            elif args.audit_cmd == "next":
                result = audit.next_task(store.db_path, args.run,
                                         session=os.environ.get("ENGRAM_SESSION", ""))
                text = audit.render_task(result)
            elif args.audit_cmd == "show":
                result = audit.show_place(store.db_path, args.id, args.run,
                                          session=os.environ.get("ENGRAM_SESSION", ""))
                text = audit.render_task(result)
            elif args.audit_cmd == "answer":
                if args.id.startswith("gap-"):
                    if len(args.answer) != 1:
                        raise ValueError("answer a question with --answer 'LINE: text' "
                                         "(or --answer open)")
                    line, _, text = args.answer[0].partition(":")
                    if args.answer[0].strip() == "open":
                        result = audit.answer_question(store.db_path, args.id, None,
                                                       run_id=args.run)
                    else:
                        if not line.strip().isdigit():
                            raise ValueError("--answer is written 'LINE: the answer'")
                        result = audit.answer_question(
                            store.db_path, args.id, text.strip(), int(line),
                            args.defect[0] if args.defect else None, args.run)
                    print(json.dumps(result) if args.json else
                          f"{args.id}: " + ("answered" if result["type"] == "question_answered"
                                            else "left open; it stays in the report")
                          + (f"; hypothesis {result['defect']} opened"
                             if result.get("defect") else ""))
                    store.close()
                    return 0
                replies = []
                for item in args.answer:
                    gap_id, _, rest = item.strip().partition(" ")
                    replies.append({"id": gap_id, "text": rest})
                    line, _, text = rest.partition(":")
                    if line.strip().isdigit():
                        replies[-1] = {"id": gap_id, "line": int(line), "text": text.strip()}
                result = audit.answer(store.db_path, args.id, args.relies, args.invariant,
                                      args.question, args.defect, args.nothing, replies,
                                      args.run)
                text = audit.render_answer(result)
            elif args.audit_cmd == "run":
                from .project import audit_run
                agent = audit_run.make_agent(args.agent, args.model)
                stats = audit_run.run(store.db_path, agent, args.max, args.minutes,
                                      not args.no_probes, args.run,
                                      log=None if args.json else
                                      (lambda line: print(line, flush=True)))
                result = audit.report(store.db_path, args.run)
                result["this_run"] = stats
                text = (f"stopped: {stats['stopped']}   functions read: {stats['places']}   "
                        f"checks judged: {stats['checks']}   not answered: {stats['failed']}"
                        "\n\n" + audit.render_report(result))
            else:
                result = audit.report(store.db_path, args.run)
                text = audit.render_report(result)
                if args.out:
                    Path(args.out).write_text(text + "\n")
        except (ValueError, OSError, RuntimeError, sqlite3.OperationalError) as e:
            what = (f"cannot write the audit ledger next to {store.db_path} ({e})"
                    if isinstance(e, sqlite3.OperationalError) else str(e))
            print(f"error: {what}", file=sys.stderr)
            store.close()
            return 1
        try:
            print(json.dumps(result, sort_keys=True, default=list) if args.json else text)
        except BrokenPipeError:
            pass                                  # `| head` closed the pipe: not an error
    elif args.cmd == "note":
        from .memory import add_note
        try:
            key = add_note(store, args.text, args.about,
                           "correction" if args.correction else "note")
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            store.close()
            return 1
        print(f"recorded{' on ' + key if key else ''}")
    elif args.cmd == "feedback":
        from .memory import add_note, set_outcome
        key = None
        if args.outcome == "corrected" and args.note:
            try:      # a bad --about must leave nothing recorded
                key = add_note(store, args.note, args.about, "correction")
            except ValueError as e:
                print(f"error: {e}", file=sys.stderr)
                store.close()
                return 1
        row = set_outcome(store, args.outcome)
        if row is None:
            print("no queries logged yet", file=sys.stderr)
        else:
            print(f"marked #{row['id']} ({row['question'][:60]!r}) {args.outcome}")
        if key is not None:
            print(f"correction recorded{' on ' + key if key else ''}")
    elif args.cmd == "lessons":
        from .memory import lessons
        print(lessons(store))
    elif args.cmd in ("coverage", "ledger"):
        from . import ledger
        db = Path(args.db) if getattr(args, "db", None) else _find_db(Path.cwd())
        store.close()
        if args.cmd == "coverage":
            print(ledger.coverage(db, args.scope, args.next))
        elif args.ledger_cmd == "add":
            try:
                _eid, rep = ledger.add_entry(db, args.about, args.question,
                                             None if args.open else args.answer,
                                             args.evidence, args.claim, agent=args.agent)
            except ValueError as e:
                print(f"error: {e}", file=sys.stderr)
                return 1
            print(rep)
        elif args.ledger_cmd == "list":
            print(ledger.list_entries(db, args.scope, args.open))
        elif args.ledger_cmd == "seen":
            m = __import__("re").match(r"^(.+?)(?::(\d+)(?:-(\d+))?)?$", args.target)
            rel, a_, b_ = m.group(1), m.group(2), m.group(3)
            mcon = ledger.open_map(db)
            root = ledger._root(mcon, db)
            mcon.close()
            rel = ledger.rel_in_root(rel, root, str(Path.cwd())) or rel
            n = len(ledger._lines(str(Path(root) / rel)) or [""])
            lo = int(a_) if a_ else 1
            hi = int(b_) if b_ else (lo if a_ else n)
            ledger.record_seen(db, rel, lo, hi, via="cli")
            print(f"seen {rel}:{lo}-{hi}")
        else:
            print("usage: engram ledger add|list|seen ...", file=sys.stderr)
            return 1
        return 0
    elif args.cmd == "blindspots":
        from .blindspots import generate
        print(generate(store))
    elif args.cmd == "observe":
        from .observe import observe
        cmd = [c for c in args.command if c != "--"]
        if not cmd:
            print("usage: engram observe -- <command...>", file=sys.stderr)
            store.close()
            return 1
        root = Path(store.get_meta("root") or ".")
        code, ostats = observe(store, root, cmd)
        print("observe: " + ", ".join(f"{k}={v}" for k, v in sorted(ostats.items())))
        store.close()
        return code
    elif args.cmd == "path":
        from .retrieve import Retriever
        print(Retriever(store).path(args.a, args.b, mode=args.mode or "auto"))
    elif args.cmd == "overview":
        from .retrieve import Retriever
        print(Retriever(store).overview())
    elif args.cmd == "report":
        from .report import generate
        out = Path(args.out) if args.out else out_dir / "REPORT.md"
        out.write_text(generate(store), encoding="utf-8")
        print(f"wrote {out}")
    elif args.cmd == "viz":
        from .viz import to_html
        out = Path(args.out) if args.out else out_dir / "graph.html"
        mode = to_html(store, out)
        print(f"wrote {out} ({mode})")
    elif args.cmd == "export":
        from . import export as ex
        default_names = {"json": "graph.json", "graphml": "graph.graphml",
                         "cypher": "graph.cypher", "dot": "graph.dot"}
        out = Path(args.out) if args.out else out_dir / default_names[args.format]
        {"json": ex.to_json, "graphml": ex.to_graphml,
         "cypher": ex.to_cypher, "dot": ex.to_dot}[args.format](store, out)
        print(f"wrote {out}")
    elif args.cmd == "stats":
        print(f"db: {store.db_path}")
        print(f"root: {store.get_meta('root')}")
        print(f"version: {store.get_meta('engram_version')}")
        print(f"nodes: {store.node_count()}  edges: {store.edge_count()}")
        for r in store.conn.execute(
                "SELECT kind, COUNT(*) c FROM nodes GROUP BY kind ORDER BY c DESC"):
            print(f"  {r['kind']}: {r['c']}")
        for r in store.conn.execute(
                "SELECT confidence, COUNT(*) c FROM edges GROUP BY confidence"):
            print(f"  {r['confidence']}: {r['c']}")
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
