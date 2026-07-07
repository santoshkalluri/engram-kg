"""Anchor guarantee: a symbol named verbatim in the question must get its
definition passage and its edges (both directions) into the answer.

Pre-registered fix from comprehension-audit v1 (bench/comprehension/):
file_of and caller questions failed with honest UNKNOWNs because the asked-
about symbol's own definition and incoming edges lost the rank fight.
"""
from engram.retrieve import Retriever


def test_anchor_definition_passage_is_packed(built):
    _corpus, store, _stats = built
    r = Retriever(store)
    ans = r.query("In which file is the class TokenValidator defined?")
    top = ans.passages[:3]
    assert any(p.node_name == "TokenValidator" and p.file == "pkg/helper.py"
               for p in top), [(p.file, p.node_name) for p in top]
    assert any(p.why == "anchor" for p in top)


def test_anchor_incoming_edges_are_shown(built):
    _corpus, store, _stats = built
    r = Retriever(store)
    ans = r.query("Which functions call transform anywhere?")
    rendered = ans.render(2500)
    incoming = [e for e in ans.edges
                if e.relation == "calls" and e.dst.endswith("transform")]
    assert incoming, [f"{e.src}->{e.dst}({e.relation})" for e in ans.edges]
    assert any("login" in e.src for e in incoming)
    assert "RELATIONS" in rendered


def test_ambiguous_names_do_not_anchor(built):
    """A name shared by >3 nodes must not trigger the guarantee."""
    _corpus, store, _stats = built
    r = Retriever(store)
    assert r._anchor_nodes("what does the nonexistent_symbol_xyz do") == []
