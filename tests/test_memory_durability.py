"""Notes and corrections are lore, not extraction: an ordinary rebuild after
editing (or deleting) the file they hang on must not lose them."""

from pathlib import Path

import pytest

from engram.cli import main as cli
from engram.memory import add_note
from engram.pipeline import build
from engram.retrieve import Retriever
from engram.store import Store

_SRC = ("def keep():\n    return 1\n\n"
        "def doomed():\n    return 2\n")


def _tree(tmp_path: Path) -> Path:
    (tmp_path / "m.py").write_text(_SRC)
    (tmp_path / "other.py").write_text("def unrelated():\n    return 3\n")
    build(tmp_path, use_git=False)
    return tmp_path / ".engram" / "engram.db"


def _lore(db: Path) -> dict[str, dict]:
    s = Store(db, readonly=True)
    try:
        return {r["text"].split("): ", 1)[1]: dict(r) for r in s.conn.execute(
            "SELECT c.id, c.text, c.kind, n.key FROM chunks c "
            "LEFT JOIN nodes n ON c.node_id = n.id "
            "WHERE c.kind IN ('note', 'correction')")}
    finally:
        s.close()


@pytest.mark.parametrize("kind", ["note", "correction"])
def test_note_survives_edit_of_its_file(tmp_path, kind, capsys):
    db = _tree(tmp_path)
    s = Store(db)
    assert add_note(s, "keep stays pure, the billing cache relies on it",
                    about="keep", kind=kind) == "m.py::keep"
    s.close()
    (tmp_path / "m.py").write_text(_SRC + "\ndef added():\n    return 4\n")
    st = build(tmp_path, use_git=False)
    assert st.files_extracted == 1                      # an ordinary incremental rebuild

    lore = _lore(db)
    row = lore["keep stays pure, the billing cache relies on it"]
    assert row["key"] == "m.py::keep" and row["kind"] == kind
    assert len(lore) == 1                               # re-attached once, not duplicated
    s = Store(db, readonly=True)
    assert any(cid == row["id"] for cid, _ in s.search_chunks(["billing"]))
    s.close()
    capsys.readouterr()
    assert cli(["--db", str(db), "query", "why must keep stay pure billing cache"]) == 0
    assert "billing cache relies on it" in capsys.readouterr().out


@pytest.mark.parametrize("kind", ["note", "correction"])
def test_note_falls_back_to_file_node_when_symbol_removed(tmp_path, kind):
    db = _tree(tmp_path)
    s = Store(db)
    add_note(s, "doomed is called by the cron job", about="doomed", kind=kind)
    s.close()
    (tmp_path / "m.py").write_text("def keep():\n    return 1\n")
    build(tmp_path, use_git=False)
    row = _lore(db)["doomed is called by the cron job"]
    assert row["key"] == "m.py" and row["kind"] == kind


@pytest.mark.parametrize("kind", ["note", "correction"])
def test_note_survives_corpus_level_when_file_deleted(tmp_path, kind):
    db = _tree(tmp_path)
    s = Store(db)
    add_note(s, "doomed is called by the cron job", about="doomed", kind=kind)
    add_note(s, "corpus wide lore", kind=kind)
    s.close()
    (tmp_path / "m.py").unlink()
    st = build(tmp_path, use_git=False)
    assert st.files_deleted == 1
    lore = _lore(db)
    assert lore["doomed is called by the cron job"]["key"] is None
    assert lore["doomed is called by the cron job"]["kind"] == kind
    assert "corpus wide lore" in lore
    s = Store(db, readonly=True)
    assert s.search_chunks(["cron"])
    s.close()


def test_querylog_survives_rebuild(tmp_path):
    db = _tree(tmp_path)
    s = Store(db)
    Retriever(s).query("what does keep return")
    Retriever(s).query("what does doomed return")
    s.close()
    (tmp_path / "m.py").write_text("def keep():\n    return 5\n")
    (tmp_path / "other.py").unlink()
    build(tmp_path, use_git=False)
    s = Store(db, readonly=True)
    qs = [r["question"] for r in s.conn.execute("SELECT question FROM querylog")]
    s.close()
    assert qs == ["what does keep return", "what does doomed return"]
