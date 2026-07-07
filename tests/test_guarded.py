"""Guard flags: try:-body call sites mark their edges guarded, and impact's
witnessed tier splits will-fail from shielded accordingly."""
import sys
import textwrap
from pathlib import Path

import pytest

from engram.extractors.python_ast import extract
from engram.graphops import Graph
from engram.impact import impact
from engram.observe import ingest_paths, ingest_tested, run_observed
from engram.pipeline import build
from engram.store import Store


def test_extractor_marks_guarded_calls():
    ex = extract("m.py", textwrap.dedent('''
        def risky():
            return helper()

        def careful():
            try:
                helper()
            except Exception:
                pass
            finally:
                cleanup()

        def helper():
            return 1

        def cleanup():
            return 2
    '''))
    flags = {(c.caller_key.split("::")[-1], c.name): c.guarded
             for c in ex.raw_calls}
    assert flags[("risky", "helper")] is False
    assert flags[("careful", "helper")] is True
    assert flags[("careful", "cleanup")] is False   # finally: propagates


@pytest.fixture
def guarded_project(tmp_path: Path) -> Path:
    (tmp_path / "app.py").write_text(textwrap.dedent('''
        def fragile():
            return 5

        def direct():
            return fragile() + 1

        def shielded():
            try:
                return fragile() + 2
            except Exception:
                return -1
    '''))
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_app.py").write_text(textwrap.dedent('''
        import sys, pathlib
        sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
        import app

        def test_direct():
            assert app.direct() == 6

        def test_shielded():
            assert app.shielded() in (7, -1)

        def test_conditional():
            if False:
                app.direct()          # static edge exists, never executed
            assert app.shielded() in (7, -1)
    '''))
    build(tmp_path, tmp_path / ".engram" / "engram.db", use_git=False)
    return tmp_path


def test_impact_splits_will_fail_from_shielded(guarded_project):
    code, _pairs, tested, tpairs = run_observed(
        guarded_project,
        [sys.executable, "-m", "pytest", "tests/", "-q",
         "-p", "no:cacheprovider"])
    assert code == 0
    store = Store(guarded_project / ".engram" / "engram.db")
    ingest_tested(store, tested)
    ingest_paths(store, tpairs)
    out = impact(store, Graph(store), "fragile")
    assert "these fail if it breaks" in out
    fail_part = out.split("witnessed but shielded")[0]
    assert "test_direct" in fail_part
    # path-specificity: test_conditional has a STATIC unguarded route
    # (the dead `app.direct()` call) but never executed it — per-test
    # paths must keep it out of the will-fail tier
    assert "test_conditional" not in fail_part
    assert "witnessed but shielded" in out
    shielded_part = out.split("witnessed but shielded")[1]
    assert "test_shielded" in shielded_part
    assert "test_conditional" in shielded_part
    store.conn.close()
