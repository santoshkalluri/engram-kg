"""Tables filled by position, with the struct declared in a header.

Found on curl (2026-11-12): `struct Curl_cftype` is declared in cfilters.h and
its 21 instances are filled positionally in other files. engram knew who CALLS
through `do_recv` but answered "no implementation found (blind spot)" for which
functions SIT IN that slot — 2 of 10 on do_recv, 0 of 8 on a second table.
"""

import textwrap
from pathlib import Path

import pytest

from engram.impact import impact
from engram.pipeline import build
from engram.store import Store

_OPS_H = textwrap.dedent('''
    struct ops {
      const char *name;       /* label */
      int flags;
      int (*open)(int);
      int (*recv)(int);
      int (*send)(int);
    };
''')


def _impl(prefix: str, body: str) -> str:
    return textwrap.dedent(f'''
        #include "ops.h"
        static int {prefix}_open(int x) {{ return x; }}
        static int {prefix}_recv(int x) {{ return x; }}
        static int {prefix}_send(int x) {{ return x; }}
        {body}
    ''')


def _build(root: Path, files: dict[str, str]) -> Store:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    build(root, use_git=False)
    return Store(root / ".engram" / "engram.db")


def _slot_targets(store, slot: str) -> set[str]:
    return {r["key"] for r in store.conn.execute(
        "SELECT d.key FROM edges e JOIN nodes s ON s.id=e.src JOIN nodes d ON d.id=e.dst "
        "WHERE s.key=? AND e.relation='may_call'", (slot,))}


_CORE = '#include "ops.h"\nint core_recv(struct ops *o, int x) { return o->recv(x); }\n'


@pytest.mark.xfail(strict=True, reason="known gap 2026-11-12: positional entries of a struct declared in another file are not mapped to their slot (c_pp.walk_initializer only knows same-file layouts)")
def test_positional_entries_land_in_the_slot_of_their_position(tmp_path):
    store = _build(tmp_path, {
        "ops.h": _OPS_H,
        "tcp.c": _impl("tcp", 'struct ops tcp_ops = {\n  "tcp",\n  0,\n  tcp_open,\n  tcp_recv,\n  tcp_send\n};'),
        "udp.c": _impl("udp", 'struct ops udp_ops = { "udp", 1 | 2, udp_open, udp_recv, udp_send, };'),
        "core.c": _CORE,
    })
    assert _slot_targets(store, "slot::ops.recv") == {"tcp.c::tcp_recv", "udp.c::udp_recv"}
    assert _slot_targets(store, "slot::ops.send") == {"tcp.c::tcp_send", "udp.c::udp_send"}
    assert _slot_targets(store, "slot::ops.open") == {"tcp.c::tcp_open", "udp.c::udp_open"}
    # the caller through the slot is now a dependent of each implementation
    dependents = {d["key"] for d in impact(store, "tcp.c::tcp_recv", depth=3)["dependents"]}
    assert "core.c::core_recv" in dependents
    store.close()


@pytest.mark.xfail(strict=True, reason="known gap 2026-11-12: positional entries of a struct declared in another file are not mapped to their slot (c_pp.walk_initializer only knows same-file layouts)")
def test_array_of_structs_filled_by_position(tmp_path):
    store = _build(tmp_path, {
        "ops.h": _OPS_H,
        "all.c": _impl("a", textwrap.dedent('''
            static int b_open(int x) { return x; }
            static int b_recv(int x) { return x; }
            static int b_send(int x) { return x; }
            static const struct ops table[] = {
              { "a", 0, a_open, a_recv, a_send },
              { "b", 0, b_open, b_recv, b_send },
            };
        ''')),
        "core.c": _CORE,
    })
    assert _slot_targets(store, "slot::ops.recv") == {"all.c::a_recv", "all.c::b_recv"}
    assert "all.c::a_send" not in _slot_targets(store, "slot::ops.recv")
    store.close()


def test_no_guess_when_the_struct_holds_an_embedded_aggregate(tmp_path):
    # with a nested struct, braces may be left out and positions shift:
    # a wrong slot is worse than an honest blind spot
    header = textwrap.dedent('''
        struct inner { int a; int b; };
        struct ops {
          struct inner cfg;
          int (*open)(int);
          int (*recv)(int);
          int (*send)(int);
        };
    ''')
    store = _build(tmp_path, {
        "ops.h": header,
        "tcp.c": _impl("tcp", "struct ops tcp_ops = { 1, 2, tcp_open, tcp_recv, tcp_send };"),
        "core.c": _CORE,
    })
    assert _slot_targets(store, "slot::ops.recv") == set()
    assert _slot_targets(store, "slot::ops.open") == set()
    store.close()


def test_no_guess_when_two_different_structs_share_the_name(tmp_path):
    other = "struct ops {\n  int (*recv)(int);\n  int (*open)(int);\n  int (*send)(int);\n};\n"
    store = _build(tmp_path, {
        "ops.h": _OPS_H,
        "alt/ops.h": other,
        "tcp.c": _impl("tcp", 'struct ops tcp_ops = { "tcp", 0, tcp_open, tcp_recv, tcp_send };'),
        "core.c": _CORE,
    })
    assert _slot_targets(store, "slot::ops.recv") == set()
    store.close()


def test_designated_entries_still_work_and_stop_position_counting(tmp_path):
    store = _build(tmp_path, {
        "ops.h": _OPS_H,
        "tcp.c": _impl("tcp", 'struct ops tcp_ops = { "tcp", 0, .send = tcp_send, .recv = tcp_recv };'),
        "udp.c": _impl("udp", 'struct ops udp_ops = { "udp", .flags = 0, udp_open, udp_recv, udp_send };'),
        "core.c": _CORE,
    })
    assert "tcp.c::tcp_recv" in _slot_targets(store, "slot::ops.recv")
    assert "tcp.c::tcp_send" in _slot_targets(store, "slot::ops.send")
    # after a designator with an unknown layout the position is no longer
    # known in the extractor: no slot is guessed for what follows
    assert "udp.c::udp_open" not in _slot_targets(store, "slot::ops.recv")
    assert "udp.c::udp_recv" not in _slot_targets(store, "slot::ops.send")
    store.close()
