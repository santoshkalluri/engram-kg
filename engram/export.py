"""Exports: graph.json (GraphRAG-compatible node-link), GraphML, Cypher, DOT."""

from __future__ import annotations

import json
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

from .store import Store


def _nodes_edges(store: Store):
    nodes = store.conn.execute(
        "SELECT n.*, f.path AS file_path FROM nodes n "
        "LEFT JOIN files f ON n.file_id=f.id ORDER BY n.id").fetchall()
    edges = store.conn.execute(
        "SELECT e.*, a.key AS src_key, b.key AS dst_key FROM edges e "
        "JOIN nodes a ON e.src=a.id JOIN nodes b ON e.dst=b.id ORDER BY e.id").fetchall()
    return nodes, edges


def to_json(store: Store, out_path: Path) -> int:
    nodes, edges = _nodes_edges(store)
    comm = {r["id"]: r["label"] for r in store.conn.execute("SELECT id, label FROM communities")}
    data = {
        "directed": True,
        "nodes": [{
            "id": n["key"], "label": n["name"], "kind": n["kind"],
            "source_file": n["file_path"],
            "source_location": f"L{n['line_start']}-{n['line_end']}" if n["line_start"] else None,
            "community": n["community"],
            "community_name": comm.get(n["community"]),
            "signature": n["signature"],
        } for n in nodes],
        "links": [{
            "source": e["src_key"], "target": e["dst_key"], "relation": e["relation"],
            "confidence": e["confidence"], "confidence_score": e["score"],
            "weight": e["weight"],
        } for e in edges],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    return len(nodes)


def to_graphml(store: Store, out_path: Path) -> None:
    nodes, edges = _nodes_edges(store)
    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">',
           '<key id="d0" for="node" attr.name="label" attr.type="string"/>',
           '<key id="d1" for="node" attr.name="kind" attr.type="string"/>',
           '<key id="d2" for="node" attr.name="community" attr.type="int"/>',
           '<key id="d3" for="edge" attr.name="relation" attr.type="string"/>',
           '<key id="d4" for="edge" attr.name="confidence" attr.type="string"/>',
           '<graph edgedefault="directed">']
    for n in nodes:
        out.append(f'<node id={quoteattr(n["key"])}>'
                   f'<data key="d0">{escape(n["name"])}</data>'
                   f'<data key="d1">{escape(n["kind"])}</data>'
                   f'<data key="d2">{n["community"] if n["community"] is not None else -1}</data>'
                   f'</node>')
    for e in edges:
        out.append(f'<edge source={quoteattr(e["src_key"])} target={quoteattr(e["dst_key"])}>'
                   f'<data key="d3">{escape(e["relation"])}</data>'
                   f'<data key="d4">{escape(e["confidence"])}</data></edge>')
    out += ["</graph>", "</graphml>"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out), encoding="utf-8")


def _cypher_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("'", "\\'")


def to_cypher(store: Store, out_path: Path) -> None:
    nodes, edges = _nodes_edges(store)
    out = ["// engram export — run in Neo4j or FalkorDB",
           "CREATE CONSTRAINT engram_key IF NOT EXISTS FOR (n:Entity) REQUIRE n.key IS UNIQUE;"]
    for n in nodes:
        out.append(
            "MERGE (n:Entity {key: '%s'}) SET n.label='%s', n.kind='%s', n.file='%s';" % (
                _cypher_escape(n["key"]), _cypher_escape(n["name"]),
                _cypher_escape(n["kind"]), _cypher_escape(n["file_path"] or "")))
    for e in edges:
        rel = "".join(c for c in e["relation"].upper() if c.isalnum() or c == "_") or "REL"
        out.append(
            "MATCH (a:Entity {key: '%s'}), (b:Entity {key: '%s'}) "
            "MERGE (a)-[r:%s]->(b) SET r.confidence='%s', r.score=%s;" % (
                _cypher_escape(e["src_key"]), _cypher_escape(e["dst_key"]),
                rel, e["confidence"], e["score"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out), encoding="utf-8")


def to_dot(store: Store, out_path: Path, max_nodes: int = 400) -> None:
    nodes, edges = _nodes_edges(store)
    keep = {n["key"] for n in nodes[:max_nodes]}
    out = ["digraph engram {", '  rankdir=LR; node [shape=box, fontsize=9];']
    for n in nodes[:max_nodes]:
        out.append(f'  "{n["key"]}" [label="{n["name"]}"];')
    for e in edges:
        if e["src_key"] in keep and e["dst_key"] in keep:
            out.append(f'  "{e["src_key"]}" -> "{e["dst_key"]}" [label="{e["relation"]}"];')
    out.append("}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out), encoding="utf-8")
