"""Self-audit: the map reports where the map is blank.

"No blind spots" is only achievable if the system can enumerate its own —
what it extracted at reduced fidelity, what it could not see into, which
references it could not resolve, and how much of the code has never been
observed running. Everything here is computed from the store's own honest
accounting; nothing is estimated.
"""

from __future__ import annotations

import json

from .store import Store


def _meta_json(store: Store, key: str) -> dict:
    raw = store.get_meta(key)
    try:
        return json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        return {}


def generate(store: Store) -> str:
    out = ["# blindspots (self-audit)", ""]

    # -- map freshness ------------------------------------------------------------
    # a map built by older engram code answers as confidently as a fresh one
    from .freshness import describe as describe_map
    out.append("map freshness:")
    out.append(f"  {describe_map(store)}")
    out.append("")

    # -- extraction fidelity ----------------------------------------------------
    fidelity = _meta_json(store, "fidelity")
    langs = store.conn.execute(
        "SELECT lang, COUNT(*) c FROM files GROUP BY lang ORDER BY c DESC").fetchall()
    out.append("extraction fidelity by language:")
    reduced = []
    for r in langs:
        f = fidelity.get(r["lang"], "unknown")
        flag = ""
        if f == "regex":
            flag = "  <- REDUCED (regex floor; install engram[treesitter] for real AST)"
            reduced.append(r["lang"])
        out.append(f"  {r['lang']}: {r['c']} files via {f}{flag}")

    # -- opaque files -------------------------------------------------------------
    opaque = store.conn.execute(
        "SELECT f.path FROM files f WHERE f.kind='code' AND "
        "(SELECT COUNT(*) FROM nodes n WHERE n.file_id=f.id) <= 1 "
        "ORDER BY f.path").fetchall()
    if opaque:
        out.append(f"\nopaque code files (no symbols extracted): {len(opaque)}")
        out.extend(f"  {r['path']}" for r in opaque[:10])
        if len(opaque) > 10:
            out.append(f"  ... and {len(opaque) - 10} more")

    # -- unresolved references ------------------------------------------------------
    link = _meta_json(store, "link_report")
    if link:
        resolved = link.get("calls_resolved", 0)
        ambiguous = link.get("calls_ambiguous", 0)
        external = link.get("calls_external", 0)
        unresolved = (link.get("calls_unresolved", 0)
                      + link.get("calls_dropped_too_many", 0))
        skipped = link.get("calls_skipped_common", 0)
        # rate over calls that could ever resolve inside the corpus
        internal_total = resolved + ambiguous + unresolved + skipped
        out.append("\ncross-file reference resolution:")
        if internal_total:
            out.append(f"  calls: {resolved} resolved, {ambiguous} ambiguous "
                       f"(kept as AMBIGUOUS edges), {external} into external "
                       f"packages/stdlib, {unresolved} unresolved, "
                       f"{skipped} skipped as too-common names "
                       f"— {100 * resolved / internal_total:.0f}% internal resolution rate")
        stdlib = (f"{link['imports_stdlib']} stdlib, "
                  if "imports_stdlib" in link else "")
        out.append(f"  imports: {link.get('imports_internal', 0)} internal, "
                   f"{link.get('imports_external', 0)} external packages, "
                   f"{stdlib}{link.get('imports_unresolved', 0)} unresolved")

    # -- runtime coverage --------------------------------------------------------------
    fn_total = store.conn.execute(
        "SELECT COUNT(*) c FROM nodes WHERE kind IN ('function', 'method')"
    ).fetchone()["c"]
    fn_observed = store.conn.execute(
        "SELECT COUNT(*) c FROM nodes WHERE kind IN ('function', 'method') "
        "AND meta LIKE '%observed_calls%'").fetchone()["c"]
    if fn_total:
        pct = 100 * fn_observed / fn_total
        out.append(f"\nruntime coverage: {fn_observed}/{fn_total} functions "
                   f"({pct:.0f}%) observed in real execution")
        if pct < 50:
            out.append("  most code has never been watched running — "
                       "run `engram observe -- <your tests>`")

    # -- intent coverage -----------------------------------------------------------------
    has_git = store.conn.execute(
        "SELECT COUNT(*) c FROM chunks WHERE kind='history'").fetchone()["c"]
    if not has_git:
        out.append("\nintent coverage: no git history mined "
                   "(not a repo, or built with --no-git) — the WHY layer is dark")
    n_notes = store.conn.execute(
        "SELECT COUNT(*) c FROM chunks WHERE kind IN ('note', 'correction')"
    ).fetchone()["c"]
    if not n_notes:
        out.append("\nexperience coverage: no notes or corrections recorded yet — "
                   "tribal knowledge is not being captured (engram note / feedback)")

    # -- scan skips -----------------------------------------------------------------------
    scan = _meta_json(store, "scan_report")
    skips = []
    if scan.get("skipped_sensitive"):
        skips.append(f"{scan['skipped_sensitive']} sensitive files (by policy)")
    if scan.get("skipped_large"):
        skips.append(f"{scan['skipped_large']} oversized files")
    if scan.get("unsupported_total"):
        top = ", ".join(f"{k} x{v}" for k, v in list(scan.get("unsupported", {}).items())[:8])
        skips.append(f"{scan['unsupported_total']} files with no extractor ({top})")
    if scan.get("extract_errors_total"):
        skips.append(f"{scan['extract_errors_total']} files whose extractor FAILED "
                     f"(indexed as plain text only): "
                     + "; ".join(scan.get("extract_errors", [])[:3]))
    if scan.get("symlinks"):
        skips.append(f"{scan['symlinks']} symlinks (not followed)")
    if scan.get("submodules_missing"):
        skips.append(f"{len(scan['submodules_missing'])} git submodules NOT checked out "
                     f"({', '.join(scan['submodules_missing'][:6])}) — run "
                     f"`git submodule update --init` to index them")
    if scan.get("source"):
        out.append(f"\nfile list source: {scan['source']}"
                   + (" (git ls-files: tracked incl. submodules + untracked-not-ignored)"
                      if scan["source"] == "git" else " (gitignore rules emulated)"))
    if scan.get("submodules_total"):
        out.append(f"vendored submodules indexed: {scan['submodules_total']} "
                   f"({', '.join(scan.get('submodules', [])[:6])})")
    if skips:
        out.append("not indexed: " + "; ".join(skips))
        for p in scan.get("large_paths", [])[:10]:
            out.append(f"  oversized: {p}")

    chunks = store.conn.execute("SELECT COUNT(*) c FROM chunks").fetchone()["c"]
    out.append("\nscale:")
    out.append(f"  nodes: {store.node_count()}, edges: {store.edge_count()}, chunks: {chunks}")
    graph_ms = store.get_meta("graph_load_ms")
    if graph_ms:
        hit = "hit" if store.get_meta("graph_cache_hit") == "1" else "miss"
        out.append(f"  last adjacency load: {graph_ms} ms ({hit})")
    query_ms = store.get_meta("last_query_ms")
    if query_ms:
        out.append(f"  last query: {query_ms} ms")

    amb = store.conn.execute(
        "SELECT COUNT(*) c FROM edges WHERE confidence='AMBIGUOUS'").fetchone()["c"]
    out.append(f"\nedges carrying visible uncertainty (AMBIGUOUS): {amb}")
    out.append("\neverything above is measured, not estimated; "
               "shrink the list and the graph sees more.")
    return "\n".join(out)
