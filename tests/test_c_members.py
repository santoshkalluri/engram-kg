"""C struct members are nodes, and a struct node spans its body.

Kernel audit pin (2026-10-19): `engram explain tcf_proto_ops` gave a
one-line `struct` node (sch_generic.h:338-338) with one `contains` edge, so
"what fields does this ops struct have" and "where is the `.change` slot
declared" were unanswerable from the map although c_pp already parsed
every member for the linker's typed receiver chains.
"""

import json
import textwrap
from pathlib import Path

import pytest

from engram.extractors import c_lang
from engram.pipeline import build
from engram.retrieve import Retriever
from engram.store import Store

HDR = textwrap.dedent("""\
    #ifndef TCF_LIKE_H
    #define TCF_LIKE_H
    struct tcf_like_ops;
    struct sk_buff;

    /* classifier operations */
    struct tcf_like_ops {
    \tstruct list_head\thead;
    \tchar\t\t\tkind[16];
    \tint\t\t\tprio, flags;
    \tconst struct tcf_like_ops *next;
    \tint\t\t\t(*change)(struct net *net, struct sk_buff *in_skb,
    \t\t\t\t\t  void **arg, u32 flags);
    \tvoid\t\t\t*priv;
    \tunion {
    \t\tstruct sk_buff\t*skb;
    \t\tunsigned long\tcookie;
    \t};
    \tu8\t\t\ttable[4][8];
    };

    typedef struct {
    \tint\t\tcount;
    \tvoid\t\t(*fire)(int);
    } tcf_like_counter_t;

    struct tcf_like_ops *tcf_like_lookup(const char *kind);
    #endif
""")


def _ex():
    return c_lang.extract("include/net/tcf_like.h", HDR)


def _nodes(ex):
    return {n.key: n for n in ex.nodes}


def test_struct_spans_its_body_and_has_a_chunk():
    ex = _ex()
    n = _nodes(ex)["include/net/tcf_like.h::tcf_like_ops"]
    # the body (lines 7-20), not the forward declaration on line 3
    assert (n.kind, n.line_start, n.line_end) == ("struct", 7, 20)
    assert n.signature == "struct tcf_like_ops {"
    ch = [c for c in ex.chunks if c.node_key == n.key]
    assert ch and ch[0].line_start == 6 and ch[-1].line_end == 20     # doc comment + body
    assert "(*change)" in "\n".join(c.text for c in ch)


def test_member_nodes_keys_kinds_meta_and_lines():
    ex = _ex()
    nodes = _nodes(ex)
    s = "include/net/tcf_like.h::tcf_like_ops"
    want = {
        # name: (line_start, line_end, type, pointer, fnptr, rank)
        "head": (8, 8, "list_head", False, False, 0),
        "kind": (9, 9, None, False, False, 1),
        "prio": (10, 10, None, False, False, 0),
        "flags": (10, 10, None, False, False, 0),
        "next": (11, 11, "tcf_like_ops", True, False, 0),
        "change": (12, 13, None, True, True, 0),
        "priv": (14, 14, None, True, False, 0),      # a void pointer, NOT a fn pointer
        "skb": (16, 16, "sk_buff", True, False, 0),  # anonymous union: flattened
        "cookie": (17, 17, None, False, False, 0),
        "table": (19, 19, None, False, False, 2),
    }
    got = {k[len(s) + 1:]: v for k, v in nodes.items()
           if k.startswith(s + ".")}
    assert set(got) == set(want)
    for name, (lo, hi, typ, ptr, fnp, rank) in want.items():
        m = got[name]
        assert m.kind == "member" and m.name == name
        assert (m.line_start, m.line_end) == (lo, hi), name
        assert m.meta == {"struct": "tcf_like_ops", "type": typ, "pointer": ptr,
                          "fnptr": fnp, "rank": rank}, name
    assert got["change"].signature.startswith("int\t\t\t(*change)(struct net *net,")
    contains = {(e.src, e.dst) for e in ex.edges if e.relation == "contains"}
    for name in want:
        assert (s, f"{s}.{name}") in contains
    # members hang off the struct only; no other edge touches them
    member_keys = {f"{s}.{name}" for name in want}
    assert all(e.relation == "contains" for e in ex.edges
               if e.src in member_keys or e.dst in member_keys)


def test_typedef_anonymous_struct_gets_a_node_and_members():
    nodes = _nodes(_ex())
    t = nodes["include/net/tcf_like.h::tcf_like_counter_t"]
    assert (t.kind, t.line_start, t.line_end) == ("struct", 22, 25)
    assert t.meta == {"c_kind": "struct", "typedef": True}
    fire = nodes["include/net/tcf_like.h::tcf_like_counter_t.fire"]
    assert fire.line_start == 24 and fire.meta["fnptr"] is True
    assert nodes["include/net/tcf_like.h::tcf_like_counter_t.count"].line_start == 23


def test_forward_declaration_only_struct_keeps_todays_node():
    nodes = _nodes(_ex())
    sk = nodes["include/net/tcf_like.h::sk_buff"]
    assert (sk.line_start, sk.line_end) == (4, 4)
    assert not any(k.startswith(sk.key + ".") for k in nodes)


def test_config_alternative_bodies_first_wins_and_one_line_struct():
    src = textwrap.dedent("""\
        #ifdef CONFIG_A
        struct alt { int a; int (*cb)(void); };
        #else
        struct alt { long b; };
        #endif
        struct one { int x; };
    """)
    nodes = _nodes(c_lang.extract("alt.h", src))
    mem = sorted(k for k in nodes if nodes[k].kind == "member")
    assert mem == ["alt.h::alt.a", "alt.h::alt.cb", "alt.h::one.x"]
    assert nodes["alt.h::alt.cb"].line_start == 2


def test_unplaceable_member_is_kept_at_struct_line():
    lay_src = "struct odd {\n\tint a;\n};\n"
    ex = c_lang.extract("odd.h", lay_src)
    # a layout member whose name is absent from the body text (macro-made
    # members after masking) must still be emitted, at the struct's line
    from engram.extractors import c_pp
    lay = c_pp.struct_layouts(lay_src)["odd"]
    lay.flat["ghost"] = c_pp.Field("ghost", None)
    ex2 = c_lang.Extraction()
    c_lang._member_nodes(ex2, "odd.h", "odd.h::odd", "odd", lay, lay_src,
                         c_lang._line_starts(lay_src), lay_src.splitlines(), set())
    g = {n.key: n for n in ex2.nodes}["odd.h::odd.ghost"]
    assert (g.line_start, g.line_end) == (1, 1)
    assert {n.key for n in ex.nodes} >= {"odd.h::odd", "odd.h::odd.a"}


@pytest.fixture
def built(tmp_path: Path):
    (tmp_path / "include/net").mkdir(parents=True)
    (tmp_path / "include/net/tcf_like.h").write_text(HDR)
    (tmp_path / "net/sched").mkdir(parents=True)
    (tmp_path / "net/sched/cls_like.c").write_text(textwrap.dedent("""\
        #include <net/tcf_like.h>
        static int like_change(struct net *net, struct sk_buff *s, void **a, u32 f)
        { return 0; }
        static struct tcf_like_ops cls_like_ops = { .change = like_change };
        int run(struct tcf_like_ops *ops) { return ops->change(0, 0, 0, 0); }
    """))
    build(tmp_path, use_git=False)
    store = Store(tmp_path / ".engram" / "engram.db")
    yield store
    store.close()


def test_explain_qualified_member(built):
    out = Retriever(built).explain("tcf_like_ops.change")
    assert "NODE include/net/tcf_like.h::tcf_like_ops.change" in out
    assert "kind: member" in out and "include/net/tcf_like.h:12-13" in out
    assert "signature: int\t\t\t(*change)(struct net *net," in out
    assert "<--contains [EXTRACTED 1.00]-- include/net/tcf_like.h::tcf_like_ops" in out


def test_explain_struct_lists_members_and_slot_stays_separate(built):
    out = Retriever(built).explain("tcf_like_ops")
    assert "kind: struct   file: include/net/tcf_like.h:7-20" in out
    assert "--contains [EXTRACTED 1.00]--> include/net/tcf_like.h::tcf_like_ops.change" in out
    row = built.conn.execute("SELECT kind, meta FROM nodes WHERE key = ?",
                             ("slot::tcf_like_ops.change",)).fetchone()
    assert row is not None and row["kind"] == "slot"
    member = built.conn.execute("SELECT meta FROM nodes WHERE key = ?",
                                ("include/net/tcf_like.h::tcf_like_ops.change",)).fetchone()
    assert json.loads(member["meta"])["fnptr"] is True
