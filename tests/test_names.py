"""Exact names must win over full-text neighbours (kernel audit 2026-09-30:
`explain route4_change` returned net/ipv6/route.c::rt6_mtu_change_route)."""

from pathlib import Path

import pytest

from engram.graphops import Graph
from engram.impact import impact
from engram.pipeline import build
from engram.retrieve import Retriever
from engram.store import Store


@pytest.fixture
def kernelish(tmp_path: Path):
    (tmp_path / "net/sched").mkdir(parents=True)
    (tmp_path / "net/ipv6").mkdir(parents=True)
    (tmp_path / "net/sched/cls_route.c").write_text(
        "static int route4_change(int a)\n{\n\treturn a;\n}\n")
    # lexically denser for the words route/change: wins any full-text race
    (tmp_path / "net/ipv6/route.c").write_text(
        "/* route change route change route change */\n"
        "static int rt6_mtu_change_route(int route, int change)\n{\n"
        "\treturn route + change;\n}\n"
        "static int init(void)\n{\n\treturn rt6_mtu_change_route(1, 2);\n}\n")
    (tmp_path / "net/sched/init.c").write_text("static int init(void)\n{\n\treturn 0;\n}\n")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg/trader.py").write_text(
        "class Trader:\n    def sell(self):\n        return 1\n\n"
        "class Broker:\n    def sell(self):\n        return 2\n")
    build(tmp_path, use_git=False)
    store = Store(tmp_path / ".engram" / "engram.db")
    return store, Retriever(store, Graph(store))


def _slot(store, name):
    """Slot nodes are keyed by the RESOLVED contract (two IPools never merge);
    tests look them up by display name."""
    rows = store.conn.execute("SELECT key FROM nodes WHERE kind='slot' AND name=?",
                              (name,)).fetchall()
    assert len(rows) == 1, (name, [r[0] for r in rows])
    return rows[0][0]


def test_exact_name_beats_fulltext_neighbour(kernelish):
    store, r = kernelish
    out = r.explain("route4_change")
    assert out.startswith("NODE net/sched/cls_route.c::route4_change"), out
    assert "note:" not in out.splitlines()[1]


def test_qualified_names_pick_the_right_method(kernelish):
    store, r = kernelish
    assert r.explain("Broker.sell").startswith("NODE pkg/trader.py::Broker.sell")
    assert r.explain("trader.py::Trader.sell").startswith("NODE pkg/trader.py::Trader.sell")


def test_ambiguous_names_are_reported_not_hidden(kernelish):
    store, r = kernelish
    out = r.explain("init")
    assert "1 other definition(s) share this name" in out, out


def test_fuzzy_fallback_is_labelled(kernelish):
    store, r = kernelish
    out = r.explain("route4_chnge")
    assert "nothing is named 'route4_chnge' exactly" in out, out


def test_path_and_impact_use_exact_resolution(kernelish):
    store, r = kernelish
    assert "net/sched/cls_route.c::route4_change" in impact(store, r.graph, "route4_change")
    p = r.path("init", "rt6_mtu_change_route")
    assert "rt6_mtu_change_route" in p


def test_definition_beats_same_named_slot(tmp_path):
    (tmp_path / "Vault.sol").write_text(
        "contract Vault {\n  function take(uint a) external { }\n}\n"
        "contract User {\n  Vault vault;\n  function go() external { vault.take(1); }\n}\n")
    build(tmp_path, use_git=False)
    store = Store(tmp_path / ".engram" / "engram.db")
    r = Retriever(store, Graph(store))
    assert _slot(store, "Vault.take")          # the call target exists...
    out = r.explain("Vault.take")
    assert out.startswith("NODE Vault.sol::Vault.take"), out   # ...but code wins
    assert "share this name" not in out                       # a slot is not a definition
