import json

from engram.retrieve import Retriever


def test_query_finds_ground_truth(built):
    _corpus, store, _stats = built
    r = Retriever(store)
    ans = r.query("how does login validate the token")
    files = {p.file for p in ans.passages}
    assert "pkg/auth.py" in files
    assert "pkg/helper.py" in files          # multi-hop: reached via graph
    text = ans.render(3000)
    assert "pkg/auth.py:" in text            # real citations
    assert "PASSAGES" in text


def test_query_wording_mismatch_still_lands(built):
    """Subtoken expansion: 'JWT' appears only in a docstring, not in names."""
    _corpus, store, _stats = built
    r = Retriever(store)
    ans = r.query("where are JWT signatures checked")
    keys = {p.node_key for p in ans.passages if p.node_key}
    assert any(k and "TokenValidator" in k for k in keys)


def test_query_no_match_is_honest(built):
    _corpus, store, _stats = built
    r = Retriever(store)
    ans = r.query("kubernetes ingress annotations")
    assert not ans.passages
    assert "may not cover" in ans.note or "no matching" in ans.note


def test_query_json_shape(built):
    _corpus, store, _stats = built
    ans = Retriever(store).query("token validation")
    data = json.loads(ans.to_json())
    assert set(data) >= {"question", "seeds", "passages", "edges"}
    for p in data["passages"]:
        assert p["file"] and p["line_start"] >= 1


def test_render_respects_budget(built):
    _corpus, store, _stats = built
    ans = Retriever(store).query("token validation login session")
    small = ans.render(200)
    # header slack only; the one-line map label is header too (at 200 tokens
    # nothing cuttable is left to absorb it: the first passage always shows)
    assert ans.map and small.startswith(ans.map)
    assert len(small) - len(ans.map) < 200 * 4 * 1.6


def test_explain_and_path(built):
    _corpus, store, _stats = built
    r = Retriever(store)
    out = r.explain("TokenValidator")
    assert "pkg/helper.py" in out and "connections" in out
    out = r.path("login", "check signature")
    assert "hops" in out and "login" in out


def test_overview(built):
    _corpus, store, _stats = built
    out = Retriever(store).overview()
    assert "CENTRAL" in out and "COMMUNITIES" in out
