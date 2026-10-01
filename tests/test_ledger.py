"""Coverage ledger: seen / examined / open, with checked evidence."""

import io
import json
import textwrap

import pytest

from engram import hook, ledger
from engram.cli import main as cli_main
from engram.pipeline import build


@pytest.fixture(autouse=True)
def _state_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(hook, "STATE_DIR", tmp_path / "hookstate")


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "gfx"
    files = {
        "include/gfx/shape.h": """
            struct shape_ops { int (*resize)(int x); };
            struct shape { const struct shape_ops *ops; };
        """,
        "gfx/shapes/circle.c": "#include <gfx/shape.h>\nstatic int circle_resize(int x)\n{\n"
                               "\treturn x * 2;\n}\nstatic struct shape_ops circle_ops = {\n"
                               "\t.resize = circle_resize,\n};\n",
        "gfx/core/canvas.c": "#include <gfx/shape.h>\nint canvas_apply(struct shape *s, int h)\n"
                             "{\n\treturn s->ops->resize(h);\n}\n"
                             "int canvas_clear(int h)\n{\n\treturn canvas_apply(0, h);\n}\n"
                             "static int lonely(int x)\n{\n\treturn x;\n}\n",
    }
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(text))
    build(root, use_git=False)
    return root


def _db(repo):
    return repo / ".engram" / "engram.db"


def _hook(payload, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    monkeypatch.setattr("sys.stdout", io.StringIO())
    hook.main(["post-tool-use"])


@pytest.mark.parametrize("cmd,expected", [
    ("sed -n '10,40p' net/a.c", [("net/a.c", 10, 40)]),
    ("cat lib/a.c", [("lib/a.c", 1, None)]),
    ("head -n 50 x.c", [("x.c", 1, 50)]),
    ("tail -20 y.c", [("y.c", -20, None)]),
    ("frostkeep run -- sed -n 5,9p z.c", [("z.c", 5, 9)]),
    ("nl -ba q.c | sed -n 3,4p", [("q.c", 3, 4)]),
    ("cat -n big.c | head -30 | tail -5", [("big.c", 26, 30)]),
    ("cat a.c | grep foo", []),                       # filtered: lines NOT displayed
    ("cd sub && sed -n 1,5p a.c && cat b.h", [("sub/a.c", 1, 5), ("sub/b.h", 1, None)]),
    ("grep -n foo a.c", []),
])
def test_read_parser(cmd, expected):
    assert hook.reads({"tool_name": "Bash", "tool_input": {"command": cmd}}) == expected


def test_hook_records_reads_and_coverage_counts_them(repo, monkeypatch):
    before = ledger.coverage(_db(repo), "gfx")
    assert "seen (lines displayed to the agent): 0 (0%)" in before
    _hook({"session_id": "s", "cwd": str(repo), "tool_name": "Read",
           "tool_input": {"file_path": str(repo / "gfx/core/canvas.c"), "offset": 1, "limit": 5}},
          monkeypatch)
    _hook({"session_id": "s", "cwd": str(repo), "tool_name": "Bash",
           "tool_input": {"command": "cat gfx/shapes/circle.c | grep resize"}}, monkeypatch)
    cov = ledger.coverage(_db(repo), "gfx")
    assert "seen (lines displayed to the agent): 1 (25%)" in cov      # canvas_apply only
    # the file changes: what was seen was an older version -> no longer counts
    f = repo / "gfx/core/canvas.c"
    f.write_text(f.read_text() + "\n")
    assert "seen (lines displayed to the agent): 0 (0%)" in ledger.coverage(_db(repo), "gfx")


def test_evidence_and_claims_are_checked(repo):
    db = _db(repo)
    _id, rep = ledger.add_entry(
        db, "circle_resize", "Who can call circle_resize?",
        "canvas_apply, through the shape_ops.resize slot",
        ["gfx/shapes/circle.c:7", "gfx/core/canvas.c:4"],
        ["canvas_apply -> circle_resize", "canvas_clear -> circle_resize"])
    assert "[answered]" in rep
    assert "evidence gfx/shapes/circle.c:7: ok — exists; mentions circle_resize" in rep
    assert "evidence gfx/core/canvas.c:4: ok — exists; does NOT mention the subject" in rep
    assert "claim canvas_apply -> circle_resize: ok — map: calls via shape_ops.resize (certain)" in rep
    assert "claim canvas_clear -> circle_resize: UNCONFIRMED — no such link in the map" in rep

    _id, rep = ledger.add_entry(db, "canvas_clear", "Does it validate h?", "yes",
                                ["gfx/core/canvas.c:999"], [])
    assert "[evidence-broken]" in rep and "outside the file" in rep
    _id, rep = ledger.add_entry(db, "canvas_clear", "Is h ever negative?", "no", [], [])
    assert "[answered-unsupported]" in rep
    _id, rep = ledger.add_entry(db, "lonely", "Why is this unused?", None, [], [])
    assert "[open]" in rep
    _id, rep = ledger.add_entry(db, "x", "q", "a", [], ["no_such_fn -> circle_resize"])
    assert "'no_such_fn' is not in the map" in rep
    with pytest.raises(ValueError):
        ledger.add_entry(db, "x", "  ", "a", [], [])


def test_coverage_ranks_unexamined_and_marks_stale_answers(repo):
    db = _db(repo)
    cov = ledger.coverage(db, "gfx", next_n=4)
    order = [ln.split()[0] for ln in cov.splitlines() if ln.startswith("  gfx/")]
    assert order[0] in ("gfx/core/canvas.c::canvas_apply", "gfx/shapes/circle.c::circle_resize")
    assert order[-1] == "gfx/core/canvas.c::lonely"                  # nothing depends on it
    # reachable through an ops table outranks code nobody outside calls
    assert order.index("gfx/shapes/circle.c::circle_resize") < order.index("gfx/core/canvas.c::canvas_clear")
    assert "circle_resize  (gfx/shapes/circle.c:2)  — called through an ops table / callback" in cov
    ledger.add_entry(db, "canvas_apply", "What does it dispatch?", "shape_ops.resize",
                     ["gfx/core/canvas.c:4"], [])
    ledger.add_entry(db, "lonely", "Dead code?", None, [], [])
    cov = ledger.coverage(db, "gfx", next_n=10)
    assert "examined (a question answered with evidence): 1 (25%)" in cov
    assert "open questions: 1" in cov and "has an OPEN question" in cov
    assert "gfx/core/canvas.c::canvas_apply  (" not in cov           # done: not suggested
    f = repo / "gfx/core/canvas.c"
    f.write_text(f.read_text().replace("return s->ops->resize(h);", "return 0;"))
    assert "STALE: cited code changed" in ledger.list_entries(db, "gfx")
    assert "Dead code?" in ledger.list_entries(db, "", only_open=True)
    assert "What does it dispatch?" not in ledger.list_entries(db, "", only_open=True)


def test_cli_and_ledger_survives_a_rebuild(repo, capsys, monkeypatch):
    db = str(_db(repo))
    monkeypatch.chdir(repo)
    assert cli_main(["--db", db, "ledger", "add", "--about", "circle_resize",
                     "--question", "Who calls it?", "--answer", "canvas_apply",
                     "--evidence", "gfx/core/canvas.c:4",
                     "--claim", "canvas_apply -> circle_resize"]) == 0
    assert "[answered]" in capsys.readouterr().out
    assert cli_main(["--db", db, "ledger", "seen", "gfx/core/canvas.c:6-9"]) == 0
    build(repo, use_git=False)                                       # map rebuilt
    assert cli_main(["--db", db, "coverage", "gfx"]) == 0
    out = capsys.readouterr().out
    assert "examined (a question answered with evidence): 1" in out
    assert "seen (lines displayed to the agent): 1" in out
    assert cli_main(["--db", db, "ledger", "list"]) == 0
    assert "Who calls it?" in capsys.readouterr().out
