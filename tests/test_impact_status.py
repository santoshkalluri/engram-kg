"""`engram impact` (blast radius) and per-answer epistemic status."""
from engram.graphops import Graph
from engram.impact import impact
from engram.retrieve import Retriever


def test_impact_walks_reverse_closure(built):
    _corpus, store, _stats = built
    out = impact(store, Graph(store), "check_signature", depth=3)
    # validate calls check_signature (depth 1); login calls validate (depth 2)
    assert "IMPACT of" in out
    assert "validate" in out
    assert "login" in out
    assert "blast radius:" in out


def test_impact_depth_limit(built):
    _corpus, store, _stats = built
    shallow = impact(store, Graph(store), "check_signature", depth=1)
    assert "validate" in shallow
    assert "login" not in shallow.split("blast radius:")[0]


def test_impact_unknown_symbol(built):
    _corpus, store, _stats = built
    assert "no node matching" in impact(store, Graph(store), "nope_xyz")


def test_query_reports_epistemic_status(built):
    _corpus, store, _stats = built
    ans = Retriever(store).query("how does login validate the token")
    assert ans.status, "status must be populated"
    joined = "\n".join(ans.status)
    # fixture corpus: nothing observed at runtime, no git history
    assert "static analysis only" in joined or "0 of" in joined
    rendered = ans.render(3000)
    assert "EPISTEMIC STATUS" in rendered
    assert "verify before trusting" in rendered
