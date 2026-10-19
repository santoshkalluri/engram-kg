"""The agent hook: what Claude Code / Codex see after a code search."""

import io
import json
import os
import textwrap
import time
from pathlib import Path

import pytest

from engram import hook
from engram.pipeline import build


@pytest.fixture(autouse=True)
def _state_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(hook, "STATE_DIR", tmp_path / "hookstate")


def _run(event, payload, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    out = io.StringIO()
    monkeypatch.setattr("sys.stdout", out)
    hook.main([event])
    return json.loads(out.getvalue())


def _ctx(res):
    return res.get("hookSpecificOutput", {}).get("additionalContext", "")


@pytest.fixture
def kern(tmp_path):
    root = tmp_path / "kern"
    files = {
        "include/net/sch.h": """
            struct tcf_proto_ops { int (*change)(int x); };
            struct tcf_proto { const struct tcf_proto_ops *ops; };
        """,
        "net/sched/cls_route.c": "#include <net/sch.h>\nstatic int route4_change(int x)\n{\n"
                                 "\treturn x;\n}\nstatic struct tcf_proto_ops cls_route4_ops = {\n"
                                 "\t.change = route4_change,\n};\n",
        "net/sched/cls_api.c": "#include <net/sch.h>\nint tc_new_tfilter(struct tcf_proto *tp)\n{\n"
                               "\treturn tp->ops->change(1);\n}\n",
        "net/core/dev.c": "void synchronize_net(void)\n{\n}\nvoid dev_close(void)\n{\n"
                          "\tsynchronize_net();\n}\n",
        "lib/unused.c": "int lonely_helper(int x)\n{\n\treturn x;\n}\n",
    }
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(text))
    build(root, use_git=False)
    return root


# -- parsing -----------------------------------------------------------------------

@pytest.mark.parametrize("cmd,expected", [
    ('grep -rn "route4_change" net/sched/', [("route4_change", "net/sched/")]),
    ("rg -n -g '*.c' -t c kmalloc drivers", [("kmalloc", "drivers")]),
    ("git grep -n synchronize_net -- net/", [("synchronize_net", "net/")]),
    ("cd net && grep -e foo -e bar_baz . | head", [("foo", "net"), ("bar_baz", "net")]),
    ("grep -A 3 -m 5 tcf_proto_ops include/", [("tcf_proto_ops", "include/")]),
    ("ls -la && cat x.c", []),
    ("git log --grep route4", []),
    ("frostkeep run -- grep -rn circle_resize . --include=*.c", [("circle_resize", ".")]),
    ("timeout 30 nice -n 5 rg foo_bar src", [("foo_bar", "src")]),
    ("env LC_ALL=C grep -n baz_qux lib/", [("baz_qux", "lib/")]),
    ("find . -name '*.c' | xargs grep -n qux_one", [("qux_one", None)]),
    ("codex exec 'x' 2>&1 | grep -iE 'hook|fail'", []),          # filtering output
    ("dmesg | grep -i oops_handler", []),
    ("cat net/a.c | grep route4_change", [("route4_change", None)]),   # still code
    ("git log --oneline | grep fix_this", []),
])
def test_parses_claude_bash_searches(cmd, expected):
    got = hook.searches({"tool_name": "Bash", "tool_input": {"command": cmd}})
    assert got == expected


def test_parses_codex_argv_and_claude_grep_tool():
    codex = {"tool_name": "shell", "tool_input": {"command": ["bash", "-lc", "rg -n route4_change net"]}}
    assert hook.searches(codex) == [("route4_change", "net")]
    grep_tool = {"tool_name": "Grep", "tool_input": {"pattern": "route4_\\w+", "path": "net"}}
    assert hook.searches(grep_tool) == [("route4_\\w+", "net")]


def test_identifiers_skip_regex_syntax_and_keywords():
    assert hook.identifiers(r"\broute4_change\b") == ["route4_change"]
    assert hook.identifiers(r"static int\s+(\w+)_init") == ["_init"]
    assert hook.identifiers("kmalloc(") == ["kmalloc"]


# -- facts ---------------------------------------------------------------------------

def test_reports_what_grep_cannot_see(kern, monkeypatch):
    res = _run("post-tool-use", {
        "session_id": "s1", "cwd": str(kern), "tool_name": "Bash",
        "tool_input": {"command": 'grep -rn "route4_change" net/sched/'}}, monkeypatch)
    ctx = _ctx(res)
    assert ctx.startswith(f"[engram map of {kern}")
    assert "function route4_change  at net/sched/cls_route.c:2" in ctx
    assert "cls_route4_ops" in ctx and "grep for calls will NOT show" in ctx
    assert "INDIRECTLY through tcf_proto_ops.change" in ctx and "tc_new_tfilter" in ctx
    assert "engram impact 'route4_change'" in ctx
    assert "systemMessage" not in res                    # never on the user's screen


def test_direct_callers_unused_names_and_unknown_names(kern, monkeypatch):
    ctx = _ctx(_run("post-tool-use", {
        "session_id": "s2", "cwd": str(kern), "tool_name": "Grep",
        "tool_input": {"pattern": "synchronize_net|lonely_helper|no_such_symbol_xyz"}},
        monkeypatch))
    assert "synchronize_net" in ctx and "direct callers: 1 (1 certain)" in ctx
    assert "dev_close" in ctx
    assert "lonely_helper" in ctx and "NOT proof it is unused" in ctx
    assert "no_such_symbol_xyz" not in ctx


def test_once_per_session_and_cap(kern, monkeypatch):
    p = {"session_id": "s3", "cwd": str(kern), "tool_name": "Bash",
         "tool_input": {"command": "grep -rn synchronize_net ."}}
    assert _ctx(_run("post-tool-use", p, monkeypatch))
    assert _run("post-tool-use", p, monkeypatch) == {}              # already told
    other = dict(p, session_id="s4")
    assert _ctx(_run("post-tool-use", other, monkeypatch))           # new session: tell again
    monkeypatch.setattr(hook, "MAX_REPORTS_PER_SESSION", 1)
    q = dict(p, session_id="s4", tool_input={"command": "grep -rn route4_change ."})
    assert _run("post-tool-use", q, monkeypatch) == {}               # cap reached


def test_no_map_says_so_once_and_bad_input_is_silent(tmp_path, kern, monkeypatch):
    plain = tmp_path / "plain"
    plain.mkdir()
    p = {"session_id": "s5", "cwd": str(plain), "tool_name": "Bash",
         "tool_input": {"command": "grep -rn synchronize_net ."}}
    ctx = _ctx(_run("post-tool-use", p, monkeypatch))
    assert f"No code map covers {plain}" in ctx and "direct callers" not in ctx
    assert _run("post-tool-use", p, monkeypatch) == {}            # once per session
    assert _run("user-prompt-submit", {"session_id": "s5b", "cwd": str(plain)},
                monkeypatch) == {}                               # no up-front noise
    assert _run("post-tool-use", {"tool_name": "Bash", "tool_input": "not-a-dict"},
                monkeypatch) == {}
    monkeypatch.setattr("sys.stdin", io.StringIO("{{{ not json"))
    out = io.StringIO()
    monkeypatch.setattr("sys.stdout", out)
    assert hook.main(["post-tool-use"]) == 0 and json.loads(out.getvalue()) == {}


def test_newest_covering_map_wins_over_a_stale_nearer_one(kern, monkeypatch):
    sub = kern / "net" / "sched"
    (sub / ".engram").mkdir()
    import sqlite3
    old = sqlite3.connect(sub / ".engram" / "engram.db")
    old.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
    old.execute("INSERT INTO meta VALUES ('last_build', '1000'), ('root', ?)", (str(sub),))
    old.commit()
    old.close()
    assert hook.find_map("net/sched", str(kern)) == kern / ".engram" / "engram.db"


def test_flags_files_changed_since_the_map_was_built(kern, monkeypatch):
    f = kern / "net" / "core" / "dev.c"
    later = time.time() + 120
    os.utime(f, (later, later))
    ctx = _ctx(_run("post-tool-use", {
        "session_id": "s6", "cwd": str(kern), "tool_name": "Bash",
        "tool_input": {"command": "grep -n synchronize_net net/core/dev.c"}}, monkeypatch))
    assert "[file changed since the map was built]" in ctx


def test_prompt_hint_once_per_session(kern, tmp_path, monkeypatch):
    p = {"session_id": "s7", "cwd": str(kern / "net")}
    ctx = _ctx(_run("user-prompt-submit", p, monkeypatch))
    assert "engram impact NAME" in ctx and "engram blindspots" in ctx
    assert _run("user-prompt-submit", p, monkeypatch) == {}
    assert _run("user-prompt-submit", {"session_id": "s8", "cwd": str(tmp_path)},
                monkeypatch) == {}


def test_mcp_server_starts_anywhere_and_finds_the_map_per_call(kern, tmp_path, monkeypatch):
    from engram.mcp import McpServer
    plain = tmp_path / "plain"
    plain.mkdir()
    monkeypatch.chdir(plain)
    srv = McpServer()                                   # no map here: must still start
    init = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init["result"]["serverInfo"]["name"] == "engram"
    call = lambda args: srv.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                                    "params": {"name": "engram_impact", "arguments": args}})
    out = call({"name": "route4_change"})["result"]["content"][0]["text"]
    assert out.startswith("no engram map covers")
    out = call({"name": "route4_change", "path": str(kern / "net" / "sched")})
    assert "tc_new_tfilter" in out["result"]["content"][0]["text"]
    monkeypatch.chdir(kern)
    assert "tc_new_tfilter" in call({"name": "route4_change"})["result"]["content"][0]["text"]
