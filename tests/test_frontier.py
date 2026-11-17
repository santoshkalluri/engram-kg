"""Room by room: after something is understood, show what it leads to.

A flat score-sorted list of every unmodeled function is clutter (4,855 rows on
OpenSSH, an expected handler at rank 1,041 on nginx). Once the model holds
anything, the next steps are the subjects one step away from it.
"""

import textwrap
from pathlib import Path

from engram.cli import main as cli_main
from engram.pipeline import build
from engram.project.coverage import unmodeled
from engram.project.model import add_claim
from engram.project.next import next_gap
from engram.project.orientation import build_orientation
from engram.project.refresh import refresh_model
from engram.project.render import render_orientation
from engram.store import Store

_LOG_USERS = "\n".join(f"static int c{i}(int x) {{ return util_log(x); }}" for i in range(16))
_STAGES = "\n".join(f"static int s{i}(int x) {{ return x + {i}; }}" for i in range(40))
_STAGE_CALLS = "\n".join(f"    n += s{i}(n);" for i in range(40))

_APP_C = textwrap.dedent('''
    struct cmd { int type; int (*f)(int); };

    int util_log(int x) { return x; }
    %s
    %s
    static int h_open(int x) { return util_log(x); }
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

    static int serve(int n) {
        n = dispatch(n, 0);
    %s
        return n;
    }

    static int isolated(int x) { return x; }

    int main(int argc, char **argv) {
        util_log(argc);
        signal(2, on_signal);
        return serve(argc);
    }
''') % (_LOG_USERS, _STAGES, _STAGE_CALLS)

_FILES = {"app.c": _APP_C, "tool.c": "int main(void) { return 0; }\n"}


def _build(root: Path) -> tuple[Store, Path]:
    for rel, text in _FILES.items():
        (root / rel).write_text(text)
    build(root, use_git=False)
    db = root / ".engram" / "engram.db"
    return Store(db), db


def _claim(store, db, key, text="understood"):
    row = store.conn.execute(
        "SELECT n.line_start, f.path FROM nodes n JOIN files f ON f.id=n.file_id WHERE n.key=?",
        (key,)).fetchone()
    assert row is not None, key
    add_claim(db, "responsibility", key, text, [f"{row['path']}:{row['line_start']}"])
    refresh_model(db)


def _items(store, db):
    return unmodeled(store, db.parent / "ledger.db", limit=100)[0]


def test_cold_model_still_starts_at_the_front_door(tmp_path):
    store, db = _build(tmp_path)
    items = _items(store, db)
    assert items[0]["key"] == "app.c::main"
    assert all(item.get("step") != "frontier" for item in items)
    store.close()


def test_after_main_the_next_steps_are_what_main_leads_to(tmp_path):
    store, db = _build(tmp_path)
    _claim(store, db, "app.c::main")
    items = _items(store, db)
    frontier = [item for item in items if item.get("step") == "frontier"]
    assert {item["key"] for item in frontier} == {"app.c::serve", "app.c::util_log", "app.c::on_signal"}
    assert items[:len(frontier)] == frontier                 # next steps come first
    assert all(item["via"] == "app.c::main" for item in frontier)
    rank = {item["key"]: index for index, item in enumerate(items)}
    # the one that leads somewhere beats the helper everybody calls
    assert rank["app.c::serve"] < rank["app.c::util_log"]
    # another program and a table nobody has reached yet wait their turn
    assert rank["app.c::util_log"] < rank["tool.c::main"]
    assert rank["app.c::util_log"] < rank["app.c::handlers"]
    serve = frontier[0]
    assert serve["key"] == "app.c::serve"
    assert any("leads to" in reason for reason in serve["reasons"])
    store.close()


def test_a_call_through_a_table_offers_the_table_then_its_handlers(tmp_path):
    store, db = _build(tmp_path)
    for key in ("app.c::main", "app.c::serve", "app.c::dispatch"):
        _claim(store, db, key)
    frontier = {item["key"]: item for item in _items(store, db) if item.get("step") == "frontier"}
    assert frontier["app.c::handlers"]["via"] == "app.c::dispatch"
    assert frontier["app.c::handlers"]["handlers"] == 3
    assert not {"app.c::h_open", "app.c::h_read", "app.c::h_close"} & set(frontier)

    _claim(store, db, "app.c::handlers")
    frontier = {item["key"]: item for item in _items(store, db) if item.get("step") == "frontier"}
    for key in ("app.c::h_open", "app.c::h_read", "app.c::h_close"):
        assert frontier[key]["via"] == "app.c::handlers"
    store.close()


def test_callback_is_a_next_step_of_the_function_that_hands_it_over(tmp_path):
    store, db = _build(tmp_path)
    _claim(store, db, "app.c::main")
    signal = next(item for item in _items(store, db) if item["key"] == "app.c::on_signal")
    assert signal["step"] == "frontier" and signal["via"] == "app.c::main"
    assert any("callback" in reason for reason in signal["reasons"])
    store.close()


def test_steps_from_the_last_answer_get_a_small_nudge(tmp_path):
    store, db = _build(tmp_path)
    _claim(store, db, "app.c::main")
    before = {item["key"]: item for item in _items(store, db)}
    _claim(store, db, "app.c::serve")
    after = {item["key"]: item for item in _items(store, db)}
    dispatch = after["app.c::dispatch"]
    assert dispatch["step"] == "frontier" and dispatch["via"] == "app.c::serve"
    assert any("last answer +2" in reason for reason in dispatch["reasons"])
    # steps hanging off an older answer lose the nudge: it breaks ties, it
    # does not send the walk down a hole
    assert after["app.c::on_signal"]["priority"] == before["app.c::on_signal"]["priority"] - 2
    assert not any("last answer" in reason for reason in after["app.c::on_signal"]["reasons"])
    store.close()


def test_without_a_connected_next_step_it_falls_back_to_the_front_door(tmp_path):
    store, db = _build(tmp_path)
    _claim(store, db, "app.c::isolated")
    items = _items(store, db)
    assert all(item.get("step") != "frontier" for item in items)
    assert items[0]["key"] == "app.c::main"
    store.close()


def test_next_question_names_where_the_step_comes_from(tmp_path, capsys):
    store, db = _build(tmp_path)
    _claim(store, db, "app.c::main")
    result = next_gap(db)
    assert result["status"] == "unmodeled"
    assert result["gap"]["about"] == "app.c::serve"
    assert "app.c::main" in result["gap"]["question"]
    assert cli_main(["--db", str(db), "model", "next"]) == 0
    assert "app.c::main" in capsys.readouterr().out
    store.close()


def test_orientation_shows_next_steps_and_how_much_is_elsewhere(tmp_path):
    store, db = _build(tmp_path)
    _claim(store, db, "app.c::main")
    data = build_orientation(store, db.parent / "ledger.db")
    assert data["model"]["next_steps"] == 3
    text = render_orientation(data)
    assert "NEXT STEPS" in text
    assert "app.c::serve  (from app.c::main" in text
    assert "not connected to anything understood yet" in text
    store.close()


# -- found on the Lua trial walk (a project already seen, used for development) --

_LOADER = {
    "libs.h": "#define open_libs(L) open_selected(L, 1)\nint open_selected(int L, int mask);\n",
    "libs.c": textwrap.dedent('''
        #include "libs.h"
        struct reg { const char *name; int (*func)(int); };
        static int open_base(int L);
        static int open_io(int L) { return L; }
        static int open_os(int L) { return L; }
        static int b_print(int L) { return L; }
        static int b_type(int L) { return L; }
        static int b_next(int L) { return L; }
        static const struct reg base_funcs[] = {
            {"print", b_print},
            {"type", b_type},
            {"next", b_next},
            {0, 0}
        };
        static int open_base(int L) { return set_funcs(L, base_funcs); }
        static const struct reg stdlibs[] = {
            {"base", open_base},
            {"io", open_io},
            {"os", open_os},
            {0, 0}
        };
        int open_selected(int L, int mask) {
            const struct reg *lib;
            for (lib = stdlibs; lib->func; lib++)
                require_lib(L, lib->name, lib->func, mask);
            return L;
        }
    '''),
    "prog.c": '#include "libs.h"\nint main(int argc, char **argv) { return open_libs(argc); }\n',
}


def _build_loader(root: Path) -> tuple[Store, Path]:
    for rel, text in _LOADER.items():
        (root / rel).write_text(text)
    build(root, use_git=False)
    db = root / ".engram" / "engram.db"
    return Store(db), db


def test_a_macro_call_leads_to_the_function_it_expands_to(tmp_path):
    store, db = _build_loader(tmp_path)
    _claim(store, db, "prog.c::main")
    frontier = {item["key"]: item for item in _items(store, db) if item.get("step") == "frontier"}
    assert frontier["libs.c::open_selected"]["via"] == "prog.c::main"
    store.close()


def test_a_function_that_walks_a_table_by_hand_leads_to_that_table(tmp_path):
    store, db = _build_loader(tmp_path)
    for key in ("prog.c::main", "libs.c::open_selected"):
        _claim(store, db, key)
    frontier = {item["key"]: item for item in _items(store, db) if item.get("step") == "frontier"}
    assert frontier["libs.c::stdlibs"]["via"] == "libs.c::open_selected"
    assert frontier["libs.c::stdlibs"]["link"] == "table used by"
    assert "libs.c::base_funcs" not in frontier          # nothing understood names it yet
    store.close()


def test_a_table_handed_to_a_registration_call_is_offered_as_a_table(tmp_path):
    store, db = _build_loader(tmp_path)
    for key in ("prog.c::main", "libs.c::open_selected", "libs.c::stdlibs", "libs.c::open_base"):
        _claim(store, db, key)
    frontier = {item["key"]: item for item in _items(store, db) if item.get("step") == "frontier"}
    assert frontier["libs.c::base_funcs"]["link"] == "table used by"
    assert frontier["libs.c::base_funcs"]["via"] == "libs.c::open_base"
    assert "libs.c::b_print" not in frontier             # the table comes before its handlers
    store.close()


def test_a_call_that_could_land_anywhere_ranks_below_a_plain_call(tmp_path):
    # twelve functions stored one by one in the same slot (no table to ask
    # about): the call through that slot says little about any single one
    hooks = "\n".join(f"static int hook{i}(int x) {{ return x; }}" for i in range(12))
    sets = "\n".join(f"    if (n == {i}) m->run = hook{i};" for i in range(12))
    text = (f"struct mod {{ int (*run)(int); }};\n{hooks}\n"
            f"static void pick(struct mod *m, int n) {{\n{sets}\n}}\n"
            "static int plain(int x) { return x; }\n"
            "static int start(struct mod *m, int n) { plain(n); return m->run(n); }\n"
            "int main(int argc, char **argv) { struct mod m; pick(&m, argc); return start(&m, argc); }\n")
    (tmp_path / "mods.c").write_text(text)
    build(tmp_path, use_git=False)
    db = tmp_path / ".engram" / "engram.db"
    store = Store(db)
    for key in ("mods.c::main", "mods.c::start"):
        _claim(store, db, key)
    items = {item["key"]: item for item in _items(store, db) if item.get("step") == "frontier"}
    hooks_via_start = [item for key, item in items.items()
                       if key.startswith("mods.c::hook") and item["via"] == "mods.c::start"]
    assert len(hooks_via_start) == 12
    assert all("one of 12 possible targets" in item["link"] for item in hooks_via_start)
    assert all(item["priority"] < items["mods.c::plain"]["priority"] for item in hooks_via_start)
    store.close()
