import json
import sys
import textwrap
from pathlib import Path

import pytest

from engram.observe import observe, run_observed
from engram.pipeline import build
from engram.store import Store


@pytest.fixture
def dyn_project(tmp_path: Path) -> Path:
    """A registry-dispatch project: the hot path is invisible to static AST."""
    (tmp_path / "handlers.py").write_text(textwrap.dedent('''
        class PaymentHandler:
            def handle(self, x):
                return x * 2

        class RefundHandler:
            def handle(self, x):
                return -x

        REGISTRY = {"payment": PaymentHandler, "refund": RefundHandler}
    '''))
    (tmp_path / "main.py").write_text(textwrap.dedent('''
        from handlers import REGISTRY

        def dispatch(kind, x):
            cls = REGISTRY[kind]           # dynamic: static analysis cannot
            handler = cls()                # know which handle() runs
            method = getattr(handler, "handle")
            return method(x)

        def run():
            total = 0
            for _ in range(3):
                total += dispatch("payment", 10)
            return total
    '''))
    (tmp_path / "drive.py").write_text(
        "from main import run\nassert run() == 60\n")
    return tmp_path


def test_observe_discovers_dynamic_dispatch(dyn_project):
    build(dyn_project, use_git=False)
    store = Store(dyn_project / ".engram" / "engram.db")

    caller = store.node_id("main.py::dispatch")
    callee = store.node_id("handlers.py::PaymentHandler.handle")
    assert caller and callee
    # static pass genuinely cannot see this edge
    row = store.conn.execute(
        "SELECT 1 FROM edges WHERE src=? AND dst=? AND relation='calls'",
        (caller, callee)).fetchone()
    assert row is None

    code, stats = observe(store, dyn_project, [sys.executable, "drive.py"])
    assert code == 0
    assert stats["discovered_dynamic"] >= 1

    row = store.conn.execute(
        "SELECT confidence, weight FROM edges WHERE src=? AND dst=? AND relation='calls'",
        (caller, callee)).fetchone()
    assert row is not None
    assert row["confidence"] == "OBSERVED"
    assert row["weight"] == 3.0                     # called 3 times, witnessed

    meta = json.loads(store.conn.execute(
        "SELECT meta FROM nodes WHERE id=?", (callee,)).fetchone()["meta"])
    assert meta["observed_calls"] == 3
    store.close()


def test_observe_confirms_static_edges(dyn_project):
    build(dyn_project, use_git=False)
    store = Store(dyn_project / ".engram" / "engram.db")
    _code, stats = observe(store, dyn_project, [sys.executable, "drive.py"])
    # run() -> dispatch() is a plain call: static already had it -> confirmed
    assert stats["confirmed_static"] >= 1
    a, b = store.node_id("main.py::run"), store.node_id("main.py::dispatch")
    row = store.conn.execute(
        "SELECT confidence FROM edges WHERE src=? AND dst=?", (a, b)).fetchone()
    assert row["confidence"] == "OBSERVED"
    store.close()


def test_observe_failing_command_propagates_exit(dyn_project):
    build(dyn_project, use_git=False)
    store = Store(dyn_project / ".engram" / "engram.db")
    code, _stats = observe(store, dyn_project,
                           [sys.executable, "-c", "raise SystemExit(3)"])
    assert code == 3
    store.close()


def test_tracer_ignores_files_outside_root(dyn_project, tmp_path):
    build(dyn_project, use_git=False)
    store = Store(dyn_project / ".engram" / "engram.db")
    _code, pairs, _tested, _tpairs = run_observed(dyn_project, [sys.executable, "drive.py"])
    for pf, _pq, cf, _cq in pairs:
        assert not Path(pf).is_absolute() and not Path(cf).is_absolute()
        assert "site-packages" not in pf and "site-packages" not in cf
    store.close()
