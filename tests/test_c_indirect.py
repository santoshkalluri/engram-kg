"""Indirect calls in C: ops tables, callbacks, member-call dispatch.

Kernel audit pin (2026-09-30): `impact route4_change` said "0 dependents —
safe to change" although the function is registered as `.change` in
`cls_route4_ops` and called via `tp->ops->change(...)` from cls_api.c.
"""

import textwrap
from pathlib import Path

import pytest

from engram.graphops import Graph
from engram.impact import impact
from engram.pipeline import build
from engram.store import Store


def _w(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(textwrap.dedent(text))


@pytest.fixture
def tc(tmp_path: Path):
    _w(tmp_path, "include/sch.h", """
        struct tcf_proto_ops {
            int (*change)(int handle);
            int (*classify)(int skb);
        };
        struct Qdisc_ops {
            int (*change)(int opt);
        };
        struct tcf_proto {
            const struct tcf_proto_ops *ops;
        };
        int register_tcf_proto_ops(struct tcf_proto_ops *ops);
    """)
    _w(tmp_path, "net/cls_route.c", """
        #include "sch.h"
        static int route4_change(int handle)
        {
            return handle + 1;
        }
        static int route4_classify(int skb)
        {
            return skb;
        }
        static void route4_work(int w)
        {
        }
        static int route4_delete(int h)
        {
            queue_work(h, route4_work);
            return 0;
        }
        static struct tcf_proto_ops cls_route4_ops __read_mostly = {
            .change   = route4_change,
            .classify = route4_classify,
        };
        static int init_route4(void)
        {
            return register_tcf_proto_ops(&cls_route4_ops);
        }
    """)
    _w(tmp_path, "net/sch_red.c", """
        #include "sch.h"
        static int red_change(int opt)
        {
            return opt;
        }
        static struct Qdisc_ops red_qdisc_ops = {
            .change = red_change,
        };
    """)
    _w(tmp_path, "net/cls_api.c", """
        #include "sch.h"
        int register_tcf_proto_ops(struct tcf_proto_ops *ops)
        {
            return 0;
        }
        static int tc_new_tfilter(struct tcf_proto *tp, int h)
        {
            return tp->ops->change(h);
        }
        static int route4_change(int x)
        {
            return x;
        }
    """)
    _w(tmp_path, "net/cls_extra.c", """
        #include "sch.h"
        static struct tcf_proto_ops extra_ops = {
            .classify = shared_classify,
        };
    """)
    _w(tmp_path, "net/util.c", """
        int shared_classify(int skb)
        {
            return skb;
        }
    """)
    _w(tmp_path, "net/other.c", """
        static int shared_classify(int skb)
        {
            return -skb;
        }
    """)
    build(tmp_path, use_git=False)
    store = Store(tmp_path / ".engram" / "engram.db")
    return store, Graph(store)


def _edge(store, src, dst, rel):
    return store.conn.execute(
        "SELECT e.confidence FROM edges e JOIN nodes a ON e.src=a.id "
        "JOIN nodes b ON e.dst=b.id WHERE a.key=? AND b.key=? AND e.relation=?",
        (src, dst, rel)).fetchone()


def test_designated_initializer_fills_typed_slot(tc):
    store, _g = tc
    assert _edge(store, "net/cls_route.c::cls_route4_ops",
                 "net/cls_route.c::route4_change", "registers")
    row = _edge(store, "slot::tcf_proto_ops.change", "net/cls_route.c::route4_change",
                "may_call")
    assert row and row["confidence"] == "EXTRACTED"
    # the static route4_change in cls_api.c is a different, file-private function
    assert not _edge(store, "slot::tcf_proto_ops.change",
                     "net/cls_api.c::route4_change", "may_call")


def test_member_dispatch_narrowed_by_member_type(tc):
    store, _g = tc
    row = _edge(store, "net/cls_api.c::tc_new_tfilter", "slot::tcf_proto_ops.change",
                "calls_slot")
    # `struct tcf_proto *tp` is declared: tp->ops is exactly a tcf_proto_ops
    # (2026-10-01; before, only the member NAME narrowed it: INFERRED)
    assert row and row["confidence"] == "EXTRACTED"
    # `tp->ops` is a tcf_proto_ops pointer: the Qdisc_ops .change slot is excluded
    assert not _edge(store, "net/cls_api.c::tc_new_tfilter", "slot::Qdisc_ops.change",
                     "calls_slot")


def test_callbacks_and_ops_tables_passed_as_arguments(tc):
    store, _g = tc
    assert _edge(store, "net/cls_route.c::route4_delete", "net/cls_route.c::route4_work",
                 "registers")
    assert _edge(store, "net/cls_route.c::init_route4", "net/cls_route.c::cls_route4_ops",
                 "registers")


def test_impact_follows_registration_and_dispatch(tc):
    store, g = tc
    out = impact(store, g, "net/cls_route.c::route4_change")
    assert "slot::tcf_proto_ops.change" in out
    assert "net/cls_api.c::tc_new_tfilter" in out
    assert "net/cls_route.c::init_route4" in out
    assert "safe to change" not in out


def test_no_dependents_is_never_called_safe(tc):
    store, g = tc
    out = impact(store, g, "net/cls_api.c::route4_change")
    assert "safe to change" not in out
    assert "NOT proof" in out
    assert "other definition(s) share the name" in out


def test_cross_file_registration_skips_static_functions(tc):
    store, _g = tc
    row = _edge(store, "slot::tcf_proto_ops.classify", "net/util.c::shared_classify",
                "may_call")
    assert row and row["confidence"] == "INFERRED"
    # other.c's shared_classify is static: invisible outside other.c
    assert not _edge(store, "slot::tcf_proto_ops.classify", "net/other.c::shared_classify",
                     "may_call")
