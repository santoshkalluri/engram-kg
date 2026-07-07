"""Test attribution: witnessed test->function reach becomes `exercises`
edges, and `impact` reports the witnessed tier."""
import textwrap
from pathlib import Path

import pytest

from engram.graphops import Graph
from engram.impact import impact
from engram.observe import _test_node_key, ingest_tested, run_observed
from engram.pipeline import build
from engram.store import Store


def test_pytest_id_to_node_key():
    assert _test_node_key("tests/test_a.py::test_x") == "tests/test_a.py::test_x"
    assert _test_node_key("tests/test_a.py::TestC::test_m") == \
        "tests/test_a.py::TestC.test_m"
    assert _test_node_key("tests/test_a.py::test_p[1-2]") == \
        "tests/test_a.py::test_p"


@pytest.fixture
def traced_project(tmp_path: Path) -> Path:
    (tmp_path / "app.py").write_text(textwrap.dedent('''
        def deep_helper():
            return 7

        def api(n):
            return deep_helper() + n
    '''))
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_app.py").write_text(textwrap.dedent('''
        import sys, pathlib
        sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
        from app import api

        def test_api_adds():
            assert api(3) == 10
    '''))
    build(tmp_path, tmp_path / ".engram" / "engram.db", use_git=False)
    return tmp_path


def test_exercises_edges_are_transitive(traced_project):
    import sys
    code, _pairs, tested, _tpairs = run_observed(
        traced_project,
        [sys.executable, "-m", "pytest", "tests/", "-q",
         "-p", "no:cacheprovider"])
    assert code == 0
    store = Store(traced_project / ".engram" / "engram.db")
    made = ingest_tested(store, tested)
    assert made >= 2   # test -> api AND test -> deep_helper (transitive)
    out = impact(store, Graph(store), "deep_helper")
    assert "witnessed by" in out
    assert "test_api_adds" in out.split("depth 1")[0]  # in witnessed tier
    store.conn.close()
