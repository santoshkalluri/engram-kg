"""REPORT.md generation: an honest audit of what was extracted and how."""

from __future__ import annotations

from datetime import datetime, timezone

from . import __version__
from .analyze import bridges, central_nodes, suggested_questions
from .graphops import Graph
from .store import Store


def generate(store: Store, graph: Graph | None = None) -> str:
    g = graph or Graph(store, eager=True)
    s = store
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    conf_rows = s.conn.execute(
        "SELECT confidence, COUNT(*) c FROM edges GROUP BY confidence").fetchall()
    conf = {r["confidence"]: r["c"] for r in conf_rows}
    rel_rows = s.conn.execute(
        "SELECT relation, COUNT(*) c FROM edges GROUP BY relation ORDER BY c DESC").fetchall()
    lang_rows = s.conn.execute(
        "SELECT lang, COUNT(*) c FROM files GROUP BY lang ORDER BY c DESC").fetchall()

    out = [
        "# engram graph report",
        "",
        f"generated {now} by engram {__version__} — deterministic build, zero LLM calls",
        "",
        "## Corpus",
        "",
        "- files: {} ({})".format(
            s.conn.execute("SELECT COUNT(*) c FROM files").fetchone()["c"],
            ", ".join("{} {}".format(r["lang"], r["c"]) for r in lang_rows[:8])),
        f"- nodes: {s.node_count()}   edges: {s.edge_count()}   "
        f"chunks: {s.conn.execute('SELECT COUNT(*) c FROM chunks').fetchone()['c']}",
        "",
        "## Provenance (audit trail)",
        "",
        "Every edge carries its evidence class. Nothing here was invented:",
        "",
    ]
    total_e = max(s.edge_count(), 1)
    for label in ("OBSERVED", "EXTRACTED", "INFERRED", "AMBIGUOUS"):
        n = conf.get(label, 0)
        if label == "OBSERVED" and n == 0:
            continue  # only appears after an `engram observe` run
        out.append(f"- {label}: {n} edges ({100 * n / total_e:.1f}%)")
    out += ["", "By relation: " + ", ".join(f"{r['relation']}={r['c']}" for r in rel_rows), ""]

    out += ["## Central nodes (global PageRank, not raw degree)", ""]
    for c in central_nodes(s, g):
        out.append(f"- `{c['key']}` [{c['kind']}] pagerank={c['pagerank']} degree={c['degree']}")

    out += ["", "## Communities", ""]
    for r in s.conn.execute(
            "SELECT id, label, size, cohesion, summary FROM communities ORDER BY size DESC"):
        out.append(f"- [{r['id']}] **{r['label']}** — {r['size']} nodes, "
                   f"cohesion {r['cohesion']:.3f} — {r['summary']}")

    br = bridges(s, g)
    if br:
        out += ["", "## Surprising connections (cross-community bridges)", ""]
        for b in br:
            out.append(f"- `{b['src']}` --{b['relation']} [{b['confidence']}]--> `{b['dst']}` "
                       f"({b['src_community']} ↔ {b['dst_community']})")

    qs = suggested_questions(s, g)
    if qs:
        out += ["", "## Questions this graph can answer", ""]
        out += [f"- {q}" for q in qs]

    out += ["", "---", "query with: `engram query \"<question>\"`", ""]
    return "\n".join(out)
