import json
import subprocess
from pathlib import Path

import pytest

from engram.pipeline import build
from engram.retrieve import Retriever
from engram.store import Store

GIT_ENV = ["-c", "user.email=t@t", "-c", "user.name=Tester"]


def _git(root: Path, *args):
    r = subprocess.run(["git", *GIT_ENV, "-C", str(root), *args],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return r.stdout


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Two secretly-coupled files + a trap file with fix-heavy history."""
    _git(tmp_path, "init", "-q")
    api = tmp_path / "api.py"
    schema = tmp_path / "schema.py"
    trap = tmp_path / "billing.py"
    api.write_text("def endpoint():\n    return 1\n")
    schema.write_text("FIELDS = ['a']\n")
    trap.write_text(
        "def charge(amount):\n"
        "    # HACK: partner gateway rejects amounts > 999900, split manually\n"
        "    return amount\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "initial import of billing api")
    # api.py and schema.py always change together (no import between them)
    for i in range(4):
        api.write_text(api.read_text() + f"# rev{i}\n")
        schema.write_text(schema.read_text() + f"# rev{i}\n")
        _git(tmp_path, "add", "-A")
        _git(tmp_path, "commit", "-qm",
             f"add field f{i} to schema and expose it in the api")
    # billing.py accumulates fixes that touch charge() itself
    for i in range(5):
        trap.write_text(trap.read_text().replace(
            "    return amount", f"    return amount  # patch{i}", 1))
        _git(tmp_path, "add", "-A")
        _git(tmp_path, "commit", "-qm",
             f"fix billing rounding bug #{i} for partner gateway")
    return tmp_path


@pytest.fixture
def hstore(repo: Path):
    stats = build(repo)
    assert stats.git_stats, "git mining should have run"
    store = Store(repo / ".engram" / "engram.db")
    yield repo, store, stats
    store.close()


def test_cochange_edge_detected(hstore):
    _repo, store, stats = hstore
    assert stats.git_stats["co_change_edges"] >= 1
    a, b = store.node_id("api.py"), store.node_id("schema.py")
    row = store.conn.execute(
        "SELECT confidence, score FROM edges WHERE relation='co_changes' AND "
        "((src=? AND dst=?) OR (src=? AND dst=?))", (a, b, b, a)).fetchone()
    assert row is not None
    assert row["confidence"] == "INFERRED"          # honest: it's a correlation
    assert 0.55 <= row["score"] <= 0.9


def test_trap_score_and_owners(hstore):
    _repo, store, _stats = hstore
    nid = store.node_id("billing.py")
    meta = json.loads(store.conn.execute(
        "SELECT meta FROM nodes WHERE id=?", (nid,)).fetchone()["meta"])
    g = meta["git"]
    assert g["commits"] >= 6
    assert g["fix_commits"] >= 5
    assert g["trap_score"] >= 0.5
    assert g["owners"] == ["Tester"]


def test_caution_extracted_and_attached(hstore):
    _repo, store, _stats = hstore
    rows = store.conn.execute(
        "SELECT c.text, n.key FROM chunks c LEFT JOIN nodes n ON c.node_id=n.id "
        "WHERE c.kind='caution'").fetchall()
    assert any("HACK" in r["text"] and "999900" in r["text"] for r in rows)
    assert any(r["key"] == "billing.py::charge" for r in rows)


def test_caution_marker_inside_string_is_ignored():
    from engram.cautions import extract_cautions
    from engram.store import NodeRec
    text = 'MARKERS = ("# FIXME:", "# HACK:")\n# HACK: real caution here\n'
    nodes = [NodeRec("m.py", "m.py", "module", "m.py", 1, 2)]
    out = extract_cautions("m.py", text, nodes)
    assert len(out) == 1
    assert "real caution" in out[0].text


def test_why_command(hstore):
    repo, store, _stats = hstore
    out = Retriever(store).why("charge")
    assert "billing.py" in out
    assert "fix billing rounding bug" in out        # line-precise git log -L
    assert "trap score" in out
    assert "HACK" in out                            # caution surfaced


def test_why_query_surfaces_history(hstore):
    _repo, store, _stats = hstore
    ans = Retriever(store).query("why did the billing charge logic change")
    text = ans.render(3000)
    assert "fix billing rounding bug" in text       # commit messages retrieved
    assert any("TRAP" in line or "fixes" in line for line in ans.intent)


def test_how_query_not_polluted_by_history(hstore):
    _repo, store, _stats = hstore
    ans = Retriever(store).query("how does the charge endpoint compute amounts")
    top3 = ans.passages[:3]
    assert any(p.why != "history" for p in top3)
    assert not all(p.why == "history" for p in top3)


def test_no_git_flag(repo):
    import shutil
    shutil.rmtree(repo / ".engram", ignore_errors=True)
    stats = build(repo, use_git=False)
    assert stats.git_stats == {}
    store = Store(repo / ".engram" / "engram.db")
    n = store.conn.execute(
        "SELECT COUNT(*) c FROM chunks WHERE kind='history'").fetchone()["c"]
    assert n == 0
    store.close()


def test_non_git_dir_is_graceful(tmp_path):
    (tmp_path / "a.py").write_text("def f():\n    return 1\n")
    stats = build(tmp_path)
    assert stats.git_stats == {}                    # no crash, honest summary
