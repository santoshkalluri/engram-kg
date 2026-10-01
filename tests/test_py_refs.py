"""Python functions used as values (callbacks, dispatch tables) are linked
as `registers`, so impact sees who hands them to a framework or bus."""

import textwrap
from pathlib import Path

from engram.graphops import Graph
from engram.impact import impact
from engram.pipeline import build
from engram.store import Store


def test_callbacks_tables_and_bound_methods(tmp_path: Path):
    (tmp_path / "bot.py").write_text(textwrap.dedent('''
        from bus import subscribe
        from models import Order

        def on_buy(evt):
            return evt

        def on_sell(evt):
            return evt

        HANDLERS = {"buy": on_buy}

        def deco(f):
            return f

        class Trader:
            def on_tick(self, t):
                return t

            def start(self):
                subscribe("tick", self.on_tick)
                subscribe("sell", on_sell)

            def size(self, x: "Trader") -> int:
                return 1

            def price(self, o: Order) -> int:
                return 1

        @deco
        def decorated():
            return Trader
    '''))
    (tmp_path / "bus.py").write_text("def subscribe(topic, fn):\n    return fn\n")
    (tmp_path / "models.py").write_text("class Order:\n    pass\n")
    build(tmp_path, use_git=False)
    store = Store(tmp_path / ".engram" / "engram.db")

    def rel(src, dst):
        r = store.conn.execute(
            "SELECT e.relation FROM edges e JOIN nodes a ON e.src=a.id "
            "JOIN nodes b ON e.dst=b.id WHERE a.key=? AND b.key=?", (src, dst)).fetchall()
        return {x["relation"] for x in r}

    assert "registers" in rel("bot.py", "bot.py::on_buy")                 # dispatch table
    assert "registers" in rel("bot.py::Trader.start", "bot.py::Trader.on_tick")
    assert "registers" in rel("bot.py::Trader.start", "bot.py::on_sell")
    assert rel("bot.py::Trader.start", "bus.py::subscribe") == {"calls"}   # called, not a callback
    assert not rel("bot.py::Trader.price", "models.py::Order") & {"registers"}  # imported class
    # decorators are calls, classes are not callbacks
    assert "registers" not in rel("bot.py::decorated", "bot.py::deco")
    assert not rel("bot.py::decorated", "bot.py::Trader") & {"registers"}
    out = impact(store, Graph(store), "bot.py::Trader.on_tick")
    assert "bot.py::Trader.start  --registers-->" in out, out
