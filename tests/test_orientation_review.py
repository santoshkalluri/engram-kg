import json

from engram.pipeline import build
from engram.project.model import add_claim
from engram.project.orientation import build_orientation
from engram.store import Store


def test_component_purpose_does_not_replace_project_purpose(built):
    corpus, store, _stats = built
    db = corpus / ".engram" / "engram.db"
    project = add_claim(db, "purpose", corpus.name, "application purpose", ["README.md:1-6"])
    add_claim(db, "purpose", "TokenValidator", "Validates token length", ["pkg/helper.py:11-18"])
    data = build_orientation(store, db.parent / "ledger.db")
    assert data["purpose"]["id"] == project["id"]
    assert data["purpose"]["text"] == "application purpose"


def test_workflow_pages_expose_every_entrypoint(built):
    corpus, store, _stats = built
    for directory, name in (("pkg", "one"), ("bench", "two"), ("tests", "three")):
        (corpus / directory).mkdir(exist_ok=True)
        (corpus / directory / f"{name}.py").write_text(f"def {name}():\n    return 0\n")
    store.close()
    build(corpus, use_git=False)
    store = Store(corpus / ".engram" / "engram.db")
    try:
        for name in ("one", "two", "three"):
            key = f"{'pkg' if name == 'one' else 'bench' if name == 'two' else 'tests'}/{name}.py::{name}"
            row = store.conn.execute("SELECT id FROM nodes WHERE key=?", (key,)).fetchone()
            store.conn.execute("UPDATE nodes SET meta=? WHERE id=?",
                               (json.dumps({"entrypoint": "script"}), row["id"]))
        store.conn.commit()
        first = build_orientation(store, corpus / ".engram" / "ledger.db",
                                  workflow_offset=0, workflow_limit=2)
        second = build_orientation(store, corpus / ".engram" / "ledger.db",
                                   workflow_offset=2, workflow_limit=2)
        assert len(first["workflows"]) == 2
        assert first["workflow_page"]["next_offset"] == 2
        assert len(second["workflows"]) == 1
        assert second["workflow_page"]["next_offset"] is None
        assert not ({w["id"] for w in first["workflows"]} & {w["id"] for w in second["workflows"]})
        assert second["workflows"][0]["entrypoint"].endswith("three")
    finally:
        store.close()


def test_documentation_excerpt_does_not_cut_markdown_link(built):
    corpus, store, _stats = built
    (corpus / "README.md").write_text(
        "# Demo\n\n" + "x" * 795 + "[read\n](https://example.com/full-url)\nnext line\n")
    store.close()
    build(corpus, use_git=False)
    store = Store(corpus / ".engram" / "engram.db", readonly=True)
    try:
        purpose = build_orientation(store, corpus / ".engram" / "ledger.db")["purpose"]
        assert "[read\n](https://example.com/full-url)" in purpose["text"]
        assert not purpose["text"].endswith("[read")
        assert purpose["omitted_lines"] == 1
    finally:
        store.close()
