"""Map freshness: a map built by older engram code must say so, and a
rebuild forced by a code-fingerprint change must not keep old answers."""

from pathlib import Path

from engram.pipeline import build
from engram.store import Store


def _db(root: Path) -> Store:
    return Store(root / ".engram" / "engram.db")


def _keys(store: Store) -> set[str]:
    return {r["key"] for r in store.conn.execute("SELECT key FROM nodes")}


# -- fingerprint-triggered rebuild ----------------------------------------------

def test_fingerprint_rebuild_drops_nodes_the_new_extraction_no_longer_emits(tmp_path):
    (tmp_path / "m.py").write_text("def keep():\n    return 1\n\n"
                                   "def doomed():\n    return 2\n")
    (tmp_path / "other.py").write_text("def other():\n    return 3\n")
    build(tmp_path, use_git=False)
    s = _db(tmp_path)
    assert "m.py::doomed" in _keys(s)
    chunks_other = s.conn.execute(
        "SELECT COUNT(*) FROM chunks c JOIN files f ON c.file_id = f.id "
        "WHERE f.path = 'other.py' AND c.kind = 'code'").fetchone()[0]
    # the extractor code "changed" since this map was built
    s.set_meta("extractor_fingerprint", "old-code")
    s.close()
    (tmp_path / "m.py").write_text("def keep():\n    return 1\n")
    stats = build(tmp_path, use_git=False)
    assert stats.files_extracted == 2
    s = _db(tmp_path)
    keys = _keys(s)
    assert "m.py::keep" in keys
    assert "m.py::doomed" not in keys, "stale node from the old extraction survived"
    # an unchanged file re-extracted under new code must not double its chunks
    assert s.conn.execute(
        "SELECT COUNT(*) FROM chunks c JOIN files f ON c.file_id = f.id "
        "WHERE f.path = 'other.py' AND c.kind = 'code'").fetchone()[0] == chunks_other
    # FTS must not resurrect the purged node
    assert all(s.get_nodes([nid]).get(nid) is not None
               for nid, _sc in s.search_nodes(["doomed"]))
    s.close()


def test_fingerprint_rebuild_keeps_recorded_notes(tmp_path):
    from engram.memory import add_note
    (tmp_path / "m.py").write_text("def keep():\n    return 1\n\n"
                                   "def doomed():\n    return 2\n")
    build(tmp_path, use_git=False)
    s = _db(tmp_path)
    add_note(s, "keep() must stay pure", about="keep")
    add_note(s, "doomed() is going away", about="doomed", kind="correction")
    add_note(s, "corpus-wide lore")
    s.set_meta("extractor_fingerprint", "old-code")
    s.close()
    (tmp_path / "m.py").write_text("def keep():\n    return 1\n")
    build(tmp_path, use_git=False)
    s = _db(tmp_path)
    rows = {r["text"].split(": ", 1)[1]: r for r in s.conn.execute(
        "SELECT c.text, c.kind, n.key FROM chunks c LEFT JOIN nodes n "
        "ON c.node_id = n.id WHERE c.kind IN ('note', 'correction')")}
    assert set(rows) == {"keep() must stay pure", "doomed() is going away",
                         "corpus-wide lore"}
    assert rows["keep() must stay pure"]["key"] == "m.py::keep"     # re-attached
    assert rows["doomed() is going away"]["kind"] == "correction"
    assert rows["doomed() is going away"]["key"] == "m.py"            # symbol gone: file node
    # still retrievable by full text
    assert s.search_chunks(["pure"])
    s.close()


# -- the freshness label ----------------------------------------------------------

def test_label_current_stale_and_unknown(built):
    import sqlite3
    from engram.freshness import describe
    corpus, store, _stats = built
    label = describe(store)
    assert label.startswith(f"[map {corpus}, built 20") and label.endswith(
        ", extractor current]"), label
    store.set_meta("extractor_fingerprint", "old-code")
    assert (f"extractor STALE: code changed since the build — rebuild with "
            f"`engram build {corpus}`]") in describe(store)
    ex = store.get_meta("linker_fingerprint")
    store.conn.execute("DELETE FROM meta WHERE key LIKE '%_fingerprint'")
    store.conn.commit()
    assert describe(store).endswith(", extractor unknown (built by an older engram)]")
    # the hook may hand it a raw connection
    con = sqlite3.connect(str(corpus / ".engram" / "engram.db"))
    assert describe(con).startswith(f"[map {corpus}, built 20")
    con.close()
    assert ex


def test_label_on_every_answer_surface(built):
    import json
    from engram.blindspots import generate
    from engram.freshness import describe
    from engram.graphops import Graph
    from engram.impact import impact
    from engram.retrieve import Retriever
    _corpus, store, _stats = built
    label = describe(store)
    r = Retriever(store)
    ans = r.query("token validation login")
    assert ans.render(2500).splitlines()[0] == label
    assert json.loads(ans.to_json())["map"] == label
    for out in (r.explain("login"), r.why("login"), r.path("login", "transform"),
                impact(store, Graph(store), "check_signature", depth=1)):
        assert out.splitlines()[1] == label, out          # first line after the header
    assert label in r.overview().splitlines()
    assert generate(store).splitlines()[2:4] == ["map freshness:", f"  {label}"]


# -- overview on a lazily loaded (big) map ------------------------------------------

def test_overview_central_on_lazy_graph_uses_build_time_pagerank(built, monkeypatch):
    import json
    from engram import graphops
    from engram.retrieve import Retriever
    _corpus, store, _stats = built
    stored = json.loads(store.get_meta("global_pagerank_top"))
    assert stored and len(stored) <= 50
    monkeypatch.setattr(graphops, "LAZY_EDGE_THRESHOLD", 0)
    r = Retriever(store)
    assert r.graph.lazy and not r.graph.global_pagerank()    # nothing to compute from
    out = r.overview()
    central = out.split("CENTRAL (global PageRank):\n")[1].split("\n\n")[0].splitlines()
    top_key = store.get_nodes([stored[0][0]])[stored[0][0]]["key"]
    assert central and central[0].startswith(f"  {top_key}  ["), out
    # a big map built before this existed says so instead of an empty section
    store.conn.execute("DELETE FROM meta WHERE key='global_pagerank_top'")
    store.conn.commit()
    assert "not stored in this map" in Retriever(store).overview()
