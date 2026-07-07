from pathlib import Path

from engram.pipeline import build
from engram.store import Store


def test_build_and_link(built):
    corpus, store, stats = built
    assert stats.files_extracted >= 5
    assert stats.skipped_sensitive == 1          # .env skipped, counted, unnamed

    # graphify's documented gap: helper.transform() resolved as EXTRACTED
    a = store.node_id("pkg/auth.py::login")
    t = store.node_id("pkg/helper.py::transform")
    assert a and t
    row = store.conn.execute(
        "SELECT relation, confidence FROM edges WHERE src=? AND dst=?", (a, t)).fetchone()
    assert row and row["relation"] == "calls" and row["confidence"] == "EXTRACTED"

    # typed receiver: v = TokenValidator(); v.validate(...)
    v = store.node_id("pkg/helper.py::TokenValidator.validate")
    row = store.conn.execute(
        "SELECT confidence FROM edges WHERE src=? AND dst=? AND relation='calls'",
        (a, v)).fetchone()
    assert row is not None

    # self.check_signature within the class
    cs = store.node_id("pkg/helper.py::TokenValidator.check_signature")
    row = store.conn.execute(
        "SELECT confidence FROM edges WHERE src=? AND dst=? AND relation='calls'",
        (v, cs)).fetchone()
    assert row and row["confidence"] == "EXTRACTED"

    # doc link -> file, doc symbol -> class
    readme_auth = store.node_id("README.md#authentication")
    helper_file = store.node_id("pkg/helper.py")
    row = store.conn.execute(
        "SELECT relation FROM edges WHERE src=? AND dst=?",
        (readme_auth, helper_file)).fetchone()
    assert row and row["relation"] == "links"
    tv = store.node_id("pkg/helper.py::TokenValidator")
    row = store.conn.execute(
        "SELECT relation, confidence FROM edges WHERE src=? AND dst=?",
        (readme_auth, tv)).fetchone()
    assert row and row["relation"] == "references" and row["confidence"] == "INFERRED"

    # js call resolved within file
    ss = store.node_id("app.js::startSession")
    rd = store.node_id("app.js::renderDashboard")
    row = store.conn.execute(
        "SELECT relation FROM edges WHERE src=? AND dst=?", (ss, rd)).fetchone()
    assert row and row["relation"] == "calls"


def test_incremental_unchanged(built):
    corpus, store, _stats = built
    store.close()
    stats2 = build(corpus)
    assert stats2.files_extracted == 0
    assert stats2.files_unchanged >= 5


def test_incremental_modify_and_delete(built):
    corpus, store, _stats = built
    n_before = store.node_count()
    store.close()

    # modify: add a function to helper.py
    p = corpus / "pkg" / "helper.py"
    p.write_text(p.read_text() + "\n\ndef brand_new_fn():\n    return transform('x')\n")
    stats = build(corpus)
    assert stats.files_extracted == 1
    store = Store(corpus / ".engram" / "engram.db")
    assert store.node_id("pkg/helper.py::brand_new_fn") is not None
    assert store.node_count() == n_before + 1
    store.close()

    # delete: app.js purged with its nodes
    (corpus / "app.js").unlink()
    stats = build(corpus)
    assert stats.files_deleted == 1
    store = Store(corpus / ".engram" / "engram.db")
    assert store.node_id("app.js::startSession") is None
    # FTS must not resurrect deleted nodes
    assert all(store.get_nodes([nid]).get(nid) is not None
               for nid, _s in store.search_nodes(["dashboard"]))
    store.close()


def test_no_sensitive_content_indexed(built):
    corpus, store, _stats = built
    row = store.conn.execute(
        "SELECT COUNT(*) c FROM chunks WHERE text LIKE '%hunter2%'").fetchone()
    assert row["c"] == 0
    assert store.file_id(".env") is None
