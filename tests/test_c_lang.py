import json
import textwrap

from engram.pipeline import build
from engram.store import Store


def test_c_first_class_headers_macros_decls_and_pointer_dispatch(tmp_path):
    (tmp_path / "api.h").write_text(textwrap.dedent("""
        #ifndef API_H
        #define API_H
        #define SCALE(x) ((x) * 2)

        typedef struct Account {
            int balance;
        } Account;

        int charge(Account *acct, int amount);
        typedef int (*op_fn)(Account *, int);
        #endif
    """))
    (tmp_path / "api.c").write_text(textwrap.dedent("""
        #include "api.h"

        static int helper(int v) {
            return SCALE(v);
        }

        int charge(Account *acct, int amount) {
            acct->balance += helper(amount);
            return acct->balance;
        }
    """))
    (tmp_path / "dispatch.c").write_text(textwrap.dedent("""
        #include "api.h"

        static op_fn OPS[] = { charge };

        int run(Account *acct) {
            return OPS[0](acct, 7);
        }
    """))

    build(tmp_path, use_git=False)
    store = Store(tmp_path / ".engram" / "engram.db")

    assert store.node_id("api.h::SCALE")
    assert store.node_id("api.h::Account")
    assert store.node_id("api.h::charge")
    assert store.node_id("api.c::charge")
    assert store.node_id("dispatch.c::run")

    macro_meta = json.loads(store.conn.execute(
        "SELECT meta FROM nodes WHERE key='api.h::SCALE'"
    ).fetchone()["meta"])
    assert macro_meta["macro"] == "function-like"

    decl = store.node_id("api.h::charge")
    impl = store.node_id("api.c::charge")
    row = store.conn.execute(
        "SELECT relation, confidence FROM edges WHERE src=? AND dst=?",
        (decl, impl),
    ).fetchone()
    assert row and row["relation"] == "decl_of" and row["confidence"] == "EXTRACTED"

    helper = store.node_id("api.c::helper")
    scale = store.node_id("api.h::SCALE")
    row = store.conn.execute(
        "SELECT relation, confidence FROM edges WHERE src=? AND dst=?",
        (helper, scale),
    ).fetchone()
    assert row and row["relation"] == "calls"

    api_c = store.node_id("api.c")
    api_h = store.node_id("api.h")
    row = store.conn.execute(
        "SELECT relation, confidence FROM edges WHERE src=? AND dst=?",
        (api_c, api_h),
    ).fetchone()
    assert row and row["relation"] == "imports" and row["confidence"] == "EXTRACTED"

    run = store.node_id("dispatch.c::run")
    rows = store.conn.execute(
        "SELECT b.key, e.confidence FROM edges e JOIN nodes b ON e.dst=b.id "
        "WHERE e.src=? AND e.relation='calls' ORDER BY b.key",
        (run,),
    ).fetchall()
    # dispatch.c includes api.h, so the table entry `charge` resolves through the
    # include to the prototype (exact), and decl_of carries it to the
    # implementation — previously both were guessed as AMBIGUOUS
    # `OPS[0](...)`: dispatch by table index through the OPS array's slot
    # (2026-10-07; before: AMBIGUOUS calls to every table entry of the file)
    assert rows == [] or "api.c::charge" not in [r["key"] for r in rows]
    slot_rows = store.conn.execute(
        "SELECT b.key, e.confidence FROM edges e JOIN nodes b ON e.dst=b.id "
        "WHERE e.src=? AND e.relation='calls_slot'", (run,)).fetchall()
    assert [(r["key"], r["confidence"]) for r in slot_rows] == \
        [("slot::dispatch.c::OPS[]", "EXTRACTED")]
    row = store.conn.execute(
        "SELECT e.confidence FROM edges e WHERE e.src=? AND e.dst=? "
        "AND e.relation='may_call'",
        (store.node_id("slot::dispatch.c::OPS[]"), store.node_id("api.h::charge"))).fetchone()
    assert row and row["confidence"] == "EXTRACTED"
    row = store.conn.execute(
        "SELECT relation FROM edges WHERE src=? AND dst=?",
        (store.node_id("api.h::charge"), store.node_id("api.c::charge"))).fetchone()
    assert row and row["relation"] == "decl_of"
    store.close()


def test_c_system_include_becomes_boundary_node(tmp_path):
    (tmp_path / "main.c").write_text(textwrap.dedent("""
        #include <stdint.h>

        int main(void) {
            return 0;
        }
    """))
    build(tmp_path, use_git=False)
    store = Store(tmp_path / ".engram" / "engram.db")
    ext = store.node_id("ext::stdint.h")
    assert ext is not None
    row = store.conn.execute(
        "SELECT relation FROM edges WHERE src=? AND dst=?",
        (store.node_id("main.c"), ext),
    ).fetchone()
    assert row and row["relation"] == "imports"
    store.close()
