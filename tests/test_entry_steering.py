"""Steering toward where a program starts and where outside data enters.

Found on OpenSSH 10.6 (2026-11-12): the map had 40 `main` functions and 378
functions registered in handler tables, yet zero marked entry points, so
`orient` showed no workflows and `model next` asked about a math helper first.
"""

import textwrap
from pathlib import Path

import pytest

from engram.pipeline import build
from engram.project.coverage import unmodeled
from engram.project.model import add_claim
from engram.project.next import next_gap
from engram.project.orientation import build_orientation
from engram.project.refresh import refresh_model
from engram.store import Store

_CALLERS = "\n".join(f"static int a{i}(int x) {{ return helper(x); }}" for i in range(16))

_SERVER_C = textwrap.dedent('''
    struct cmd { int type; int (*f)(int); };

    static int helper(int x) { return x + 1; }
    %s
    static int h_open(int x) { return x; }
    static int h_read(int x) { return x; }
    static int h_close(int x) { return x; }

    static struct cmd handlers[] = {
        {1, h_open},
        {2, h_read},
        {3, h_close},
        {0, 0}
    };

    static void on_signal(int s) { (void)s; }

    static int dispatch(int type, int arg) {
        struct cmd *c;
        for (c = handlers; c->f; c++)
            if (c->type == type)
                return c->f(arg);
        return -1;
    }

    int main(int argc, char **argv) {
        signal(2, on_signal);
        return dispatch(argc, 0);
    }
''') % _CALLERS


def _build(root: Path, files: dict[str, str]) -> Store:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    build(root, use_git=False)
    return Store(root / ".engram" / "engram.db")


def _meta(store, key):
    import json
    row = store.conn.execute("SELECT meta FROM nodes WHERE key=?", (key,)).fetchone()
    assert row is not None, f"no node {key}"
    return json.loads(row["meta"] or "{}")


def test_main_is_an_entry_point_in_compiled_languages(tmp_path):
    store = _build(tmp_path, {
        "srv.c": _SERVER_C,
        "proto.h": "int main(int argc, char **argv);\n",
        "cmd/tool.go": "package main\n\nfunc main() {\n\trun()\n}\n\nfunc run() {}\n",
        "src/main.rs": "fn main() {\n    run();\n}\n\nfn run() {}\n",
        "App.java": ("public class App {\n    public static void main(String[] args) {\n"
                     "        run();\n    }\n    static void run() {}\n}\n"),
        "script.py": "def main():\n    return 1\n",
    })
    assert "main" in _meta(store, "srv.c::main").get("entrypoint", "")
    assert "main" in _meta(store, "cmd/tool.go::main").get("entrypoint", "")
    assert "main" in _meta(store, "src/main.rs::main").get("entrypoint", "")
    java = [r["key"] for r in store.conn.execute(
        "SELECT key FROM nodes WHERE name='main' AND key LIKE 'App.java%'")]
    assert java and all("main" in _meta(store, k).get("entrypoint", "") for k in java)
    # a prototype is not where execution starts; a Python `main` is only a name
    assert "entrypoint" not in _meta(store, "proto.h::main")
    assert "entrypoint" not in _meta(store, "script.py::main")
    store.close()


def test_unmodeled_order_is_start_then_tables_then_callbacks_then_helpers(tmp_path):
    store = _build(tmp_path, {"srv.c": _SERVER_C})
    items, _total = unmodeled(store, tmp_path / ".engram" / "ledger.db", limit=100)
    rank = {item["key"]: index for index, item in enumerate(items)}
    by_key = {item["key"]: item for item in items}

    assert items[0]["key"] == "srv.c::main"
    table = by_key["srv.c::handlers"]
    assert table["handlers"] == 3
    assert any("dispatch table" in reason for reason in table["reasons"])
    callback = by_key["srv.c::on_signal"]
    assert any("table or callback" in reason for reason in callback["reasons"])
    assert any("table or callback" in reason for reason in by_key["srv.c::h_read"]["reasons"])

    assert rank["srv.c::main"] < rank["srv.c::handlers"] < rank["srv.c::on_signal"]
    assert rank["srv.c::on_signal"] < rank["srv.c::helper"]
    assert rank["srv.c::h_read"] < rank["srv.c::helper"]
    store.close()


def test_claim_about_a_table_removes_only_the_table(tmp_path):
    store = _build(tmp_path, {"srv.c": _SERVER_C})
    db = tmp_path / ".engram" / "engram.db"
    line = store.conn.execute(
        "SELECT line_start FROM nodes WHERE key='srv.c::handlers'").fetchone()["line_start"]
    add_claim(db, "responsibility", "srv.c::handlers",
              "outside requests are routed through this table", [f"srv.c:{line}"])
    keys = {item["key"] for item in unmodeled(store, db.parent / "ledger.db", limit=100)[0]}
    assert "srv.c::handlers" not in keys
    assert "srv.c::h_read" in keys          # the handlers are still not understood
    store.close()


def test_next_asks_whether_outside_data_reaches_a_table(tmp_path):
    store = _build(tmp_path, {"srv.c": _SERVER_C})
    db = tmp_path / ".engram" / "engram.db"
    # the walk reaches the table through the function that dispatches into it
    for key in ("srv.c::main", "srv.c::dispatch"):
        line = store.conn.execute(
            "SELECT line_start FROM nodes WHERE key=?", (key,)).fetchone()["line_start"]
        add_claim(db, "responsibility", key, "understood", [f"srv.c:{line}"])
    refresh_model(db)
    result = next_gap(db)
    assert result["status"] == "unmodeled"
    assert result["gap"]["about"] == "srv.c::handlers"
    assert "outside" in result["gap"]["question"]
    assert "3 handlers" in result["gap"]["question"]
    store.close()


def test_workflow_from_main_crosses_the_dispatch_table(tmp_path):
    store = _build(tmp_path, {"srv.c": _SERVER_C})
    data = build_orientation(store, tmp_path / ".engram" / "ledger.db")
    flows = {w["entrypoint"]: w for w in data["workflows"]}
    assert "srv.c::main" in flows
    reached = {c["dst_key"] for c in flows["srv.c::main"]["connections"]}
    assert "srv.c::dispatch" in reached
    assert {"srv.c::h_open", "srv.c::h_read", "srv.c::h_close"} <= reached
    relations = {c["relation"] for c in flows["srv.c::main"]["connections"]}
    assert "calls_slot" in relations
    store.close()


def test_regress_and_test_directories_are_development(tmp_path):
    store = _build(tmp_path, {
        "srv.c": _SERVER_C,
        "regress/check.c": "int main(void) { return 0; }\n",
        "test/unit.c": "int main(void) { return 0; }\n",
    })
    items, _total = unmodeled(store, tmp_path / ".engram" / "ledger.db", limit=100)
    by_key = {item["key"]: item for item in items}
    assert items[0]["key"] == "srv.c::main"
    assert by_key["regress/check.c::main"]["category"] == "development"
    assert by_key["test/unit.c::main"]["category"] == "development"
    flows = build_orientation(store, tmp_path / ".engram" / "ledger.db")["workflows"]
    assert flows[0]["entrypoint"] == "srv.c::main"
    store.close()


def test_purpose_skips_badge_lines(tmp_path):
    badges = "\n".join(
        f"[![CI {i}](https://example.invalid/badge{i}.svg)](https://example.invalid/run{i})"
        for i in range(12))
    readme = (f"# Widget\n\n{badges}\n![logo](logo.png)\n\n"
              "Widget is a small server that stores notes for a team.\n\n## Building\n\nmake\n")
    store = _build(tmp_path, {"README.md": readme, "srv.c": _SERVER_C})
    purpose = build_orientation(store, tmp_path / ".engram" / "ledger.db")["purpose"]
    assert "stores notes for a team" in purpose["text"]
    assert "badge" not in purpose["text"]
    assert "logo.png" not in purpose["text"]
    store.close()


@pytest.mark.parametrize("needle", ["    }", ""])
def test_evidence_without_content_is_rejected(tmp_path, needle):
    text = "int f(int x)\n{\n    if (x) {\n        return 1;\n    }\n\n    return 0;\n}\n"
    store = _build(tmp_path, {"f.c": text})
    store.close()
    db = tmp_path / ".engram" / "engram.db"
    line = text.splitlines().index(needle) + 1
    with pytest.raises(ValueError, match="no code or text"):
        add_claim(db, "responsibility", "f.c::f", "returns one when set", [f"f.c:{line}"])
    # a range that includes real code is still fine
    add_claim(db, "responsibility", "f.c::f", "returns one when set", ["f.c:3-5"])


# -- found on the first held-out run (dropbear, redis, git; 2026-11-12) -------

_SPLIT = {
    "src/handlers.h": "int h_open(int x);\nint h_read(int x);\nint h_close(int x);\nint shared(int x);\n",
    "src/handlers.c": ('#include "handlers.h"\n'
                       "int h_open(int x) { return x; }\n"
                       "int h_read(int x) { return x; }\n"
                       "int h_close(int x) { return x; }\n"
                       "int shared(int x) { return x; }\n"),
    "src/main.c": textwrap.dedent('''
        #include "handlers.h"
        struct cmd { int type; int (*f)(int); };
        static struct cmd table[] = {
            {1, h_open},
            {2, h_read},
            {3, h_close},
            {0, 0}
        };
        static void on_exit_cb(void) { }
        %s
        static int dispatch(int type, int arg) {
            struct cmd *c;
            for (c = table; c->f; c++)
                if (c->type == type)
                    return c->f(arg);
            return -1;
        }
        int main(int argc, char **argv) {
            atexit(on_exit_cb);
            qsort_like(shared);
            return dispatch(argc, 0);
        }
    ''') % "\n".join(f"static int b{i}(int x) {{ return shared(x); }}" for i in range(20)),
}


def test_handler_defined_in_another_file_gets_the_bonus(tmp_path):
    store = _build(tmp_path, dict(_SPLIT))
    items, _total = unmodeled(store, tmp_path / ".engram" / "ledger.db", limit=100)
    by_key = {item["key"]: item for item in items}
    body = by_key["src/handlers.c::h_read"]
    assert any("table or callback" in reason for reason in body["reasons"])
    assert "src/handlers.h::h_read" not in by_key      # a prototype is not a subject
    store.close()


def test_callback_with_many_callers_does_not_outrank_main(tmp_path):
    store = _build(tmp_path, dict(_SPLIT))
    items, _total = unmodeled(store, tmp_path / ".engram" / "ledger.db", limit=100)
    rank = {item["key"]: index for index, item in enumerate(items)}
    assert items[0]["key"] == "src/main.c::main"
    assert rank["src/main.c::main"] < rank["src/handlers.c::shared"]
    assert rank["src/main.c::table"] < rank["src/handlers.c::shared"]
    store.close()


def test_workflow_reaches_the_handler_body_through_its_prototype(tmp_path):
    store = _build(tmp_path, dict(_SPLIT))
    data = build_orientation(store, tmp_path / ".engram" / "ledger.db")
    flow = next(w for w in data["workflows"] if w["entrypoint"] == "src/main.c::main")
    reached = {c["dst_key"] for c in flow["connections"]}
    assert "src/handlers.c::h_read" in reached
    store.close()


def test_examples_demos_fuzz_are_development_and_vendored_ranks_below_own_code(tmp_path):
    tiny = "int main(void) { return 0; }\n"
    store = _build(tmp_path, {
        **_SPLIT,
        "examples/demo.c": tiny, "demos/show.c": tiny, "fuzz/harness.c": tiny, "t/check.c": tiny,
        "deps/lib/tool.c": tiny, "vendor/x/tool.c": tiny, "third_party/y/tool.c": tiny,
    })
    items, _total = unmodeled(store, tmp_path / ".engram" / "ledger.db", limit=100)
    by_key = {item["key"]: item for item in items}
    rank = {item["key"]: index for index, item in enumerate(items)}
    for key in ("examples/demo.c::main", "demos/show.c::main", "fuzz/harness.c::main", "t/check.c::main"):
        assert by_key[key]["category"] == "development", key
    for key in ("deps/lib/tool.c::main", "vendor/x/tool.c::main", "third_party/y/tool.c::main"):
        assert by_key[key]["category"] == "vendored", key
        assert any("vendored" in reason for reason in by_key[key]["reasons"])
        assert rank["src/main.c::main"] < rank[key] < rank["examples/demo.c::main"]
    flows = build_orientation(store, tmp_path / ".engram" / "ledger.db", limit=100)["workflows"]
    order = [w["entrypoint"] for w in flows]
    assert order[0] == "src/main.c::main"
    assert order.index("deps/lib/tool.c::main") < order.index("examples/demo.c::main")
    store.close()


def test_rank_unmodeled_returns_every_row(tmp_path):
    from engram.project.coverage import rank_unmodeled
    store = _build(tmp_path, dict(_SPLIT))
    ranked = rank_unmodeled(store, tmp_path / ".engram" / "ledger.db")
    top, total = unmodeled(store, tmp_path / ".engram" / "ledger.db", limit=3)
    assert len(ranked) == total and total > 3
    assert [r["key"] for r in ranked[:3]] == [r["key"] for r in top]
    store.close()


def test_main_that_starts_more_code_comes_first(tmp_path):
    # the real program is a thin `main` -> `run` -> everything; the stub next
    # to it sorts first by name but starts nothing
    work = "\n".join(f"static int w{i}(int x) {{ return x + {i}; }}" for i in range(40))
    calls = "\n".join(f"    n += w{i}(n);" for i in range(40))
    store = _build(tmp_path, {
        "aaa_stub.c": "int main(void) { return 0; }\n",
        "server.c": f"{work}\nstatic int run(int n) {{\n{calls}\n    return n;\n}}\n"
                    "int main(int argc, char **argv) { return run(argc); }\n",
    })
    items, _total = unmodeled(store, tmp_path / ".engram" / "ledger.db", limit=100)
    assert items[0]["key"] == "server.c::main"
    assert any(reason.startswith("starts ") for reason in items[0]["reasons"])
    stub = next(item for item in items if item["key"] == "aaa_stub.c::main")
    assert stub["priority"] < items[0]["priority"]
    flows = build_orientation(store, tmp_path / ".engram" / "ledger.db")["workflows"]
    assert flows[0]["entrypoint"] == "server.c::main"
    store.close()
