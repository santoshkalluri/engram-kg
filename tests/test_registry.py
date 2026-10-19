"""A copy of the source without its own map: served from another copy's map
only when it is verified identical; otherwise told plainly that it has none."""

import json
import os
import shutil
import time

import pytest

from engram import hook, registry
from engram.pipeline import build
from tests.test_hook import _ctx, _run, kern  # noqa: F401  (fixture)


@pytest.fixture(autouse=True)
def _state_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(hook, "STATE_DIR", tmp_path / "hookstate")


def _copy(kern, dst):
    shutil.copytree(kern, dst, ignore=shutil.ignore_patterns(".engram"))
    return dst


def _wait_checked(copy_root, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        for c in registry.load()["copies"].values():
            if c["root"] == str(copy_root) and c["status"] != "checking":
                return c
        time.sleep(0.2)
    raise AssertionError("background check never finished")


def _grep(cwd, session, name="route4_change", where="."):
    return {"session_id": session, "cwd": str(cwd), "tool_name": "Bash",
            "tool_input": {"command": f"grep -rn {name} {where}"}}


def test_build_registers_the_map(kern):
    maps = registry.load()["maps"]
    info = maps[str((kern / ".engram" / "engram.db").resolve())]
    assert info["root"] == str(kern.resolve()) and info["n_files"] == 5
    assert all((kern / rel).stat().st_size == size for rel, size in info["anchors"])


def test_identical_copy_is_checked_in_background_then_served(kern, tmp_path, monkeypatch):
    copy = _copy(kern, tmp_path / "copy")
    ctx = _ctx(_run("post-tool-use", _grep(copy / "net", "c1"), monkeypatch))
    assert "compared file by file in the background" in ctx and "direct callers" not in ctx
    rec = _wait_checked(copy)
    assert rec["status"] == "identical" and rec["ndiff"] == 0
    ctx = _ctx(_run("post-tool-use", _grep(copy / "net", "c1"), monkeypatch))
    assert f"verified identical to this copy ({copy})" in ctx
    assert "tc_new_tfilter" in ctx                      # ops-slot caller: the map's value
    hint = _ctx(_run("user-prompt-submit", {"session_id": "c2", "cwd": str(copy)}, monkeypatch))
    assert "another copy, verified identical" in hint


@pytest.mark.parametrize("change,expect", [
    ("same_size_edit", "net/sched/cls_api.c (content)"),
    ("extra_file", "net/new.c (only here)"),
    ("missing_file", "lib/unused.c (only in map)"),
    ("size_edit", "net/core/dev.c (size)"),
])
def test_a_differing_copy_never_gets_the_other_maps_facts(kern, tmp_path, monkeypatch,
                                                           change, expect):
    copy = _copy(kern, tmp_path / "copy")
    if change == "same_size_edit":
        f = copy / "net/sched/cls_api.c"
        f.write_text(f.read_text().replace("change(1)", "change(2)"))
    elif change == "extra_file":
        (copy / "net/new.c").write_text("int fresh(void)\n{\n\treturn 0;\n}\n")
    elif change == "missing_file":
        (copy / "lib/unused.c").unlink()
    else:
        f = copy / "net/core/dev.c"
        f.write_text(f.read_text() + "\n/* local edit */\n")
    ctx = _ctx(_run("post-tool-use", _grep(copy, "d1"), monkeypatch))
    if change in ("size_edit", "missing_file"):    # a sample file shows it at once
        assert "is NOT the same code (some files differ" in ctx and expect in ctx
    else:
        assert "compared file by file" in ctx
        rec = _wait_checked(copy)
        assert rec["status"] == "differs" and rec["ndiff"] == 1 and rec["examples"] == [expect]
        ctx = _ctx(_run("post-tool-use", _grep(copy, "d2"), monkeypatch))
        assert "is NOT the same code (1 file(s) differ" in ctx and expect in ctx
    assert "tc_new_tfilter" not in ctx and "direct callers" not in ctx
    assert registry.check(copy, kern / ".engram" / "engram.db")["examples"] == [expect]
    last = "d1" if change in ("size_edit", "missing_file") else "d2"
    assert _run("post-tool-use", _grep(copy, last), monkeypatch) == {}     # said once


def test_rebuilt_map_invalidates_the_verdict(kern, tmp_path, monkeypatch):
    copy = _copy(kern, tmp_path / "copy")
    registry.check(copy, kern / ".engram" / "engram.db")
    assert registry.lookup(copy, start_check=False).kind == "identical"
    f = kern / "net/core/dev.c"
    f.write_text(f.read_text().replace("dev_close", "dev_clos2"))     # same size
    time.sleep(0.01)
    build(kern, use_git=False)
    assert registry.lookup(copy, start_check=False).kind == "checking"
    rec = registry.check(copy, kern / ".engram" / "engram.db")
    assert rec["status"] == "differs"


def test_copy_edited_after_verification_is_flagged(kern, tmp_path, monkeypatch):
    copy = _copy(kern, tmp_path / "copy")
    registry.check(copy, kern / ".engram" / "engram.db")
    later = time.time() + 120
    os.utime(copy / "net/sched/cls_route.c", (later, later))
    ctx = _ctx(_run("post-tool-use", _grep(copy, "e1"), monkeypatch))
    assert "verified identical" in ctx and "[file changed since the map was built]" in ctx


def test_own_map_wins_and_the_maps_own_tree_is_never_a_copy(kern, tmp_path, monkeypatch):
    assert registry.lookup(kern / "net", start_check=False).kind == "none"
    copy = _copy(kern, tmp_path / "copy")
    build(copy, use_git=False)
    db, root, _b, note = hook.resolve(None, str(copy / "net"))
    assert db == copy / ".engram" / "engram.db" and note is None


def test_deep_start_finds_the_copy_root_not_a_parent(kern, tmp_path, monkeypatch):
    copy = _copy(kern, tmp_path / "a" / "b" / "copy")
    m = registry.lookup(copy / "net" / "sched", start_check=False)
    assert m.kind == "checking" and m.root == str(copy)


def test_registry_file_is_private_to_ENGRAM_HOME(kern):
    assert (registry.home() / "maps.json").is_file()
    assert str(registry.home()) != str(os.path.expanduser("~/.engram"))
    json.loads((registry.home() / "maps.json").read_text())


def test_mcp_serves_only_a_verified_copy(kern, tmp_path, monkeypatch):
    from engram.mcp import McpServer
    copy = _copy(kern, tmp_path / "copy")
    srv = McpServer()
    call = lambda: srv.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
        "name": "engram_impact", "arguments": {"name": "route4_change", "path": str(copy)}}}
    )["result"]["content"][0]["text"]
    out = call()
    assert out.startswith("no engram map covers") and "being compared" in out
    _wait_checked(copy)
    out = call()
    assert out.startswith(f"[map of {kern.resolve()}, verified identical to this copy ({copy})]")
    assert "tc_new_tfilter" in out
    (copy / "lib/unused.c").write_text("int lonely_helper(int y)\n{\n\treturn y;\n}\n")
    registry.check(copy, kern / ".engram" / "engram.db")
    out = call()
    assert out.startswith("no engram map covers") and "1 file(s) differ" in out


def test_cli_uses_a_verified_copy_and_refuses_a_differing_one(kern, tmp_path, monkeypatch,
                                                              capsys):
    from engram import cli
    copy = _copy(kern, tmp_path / "copy")
    registry.check(copy, kern / ".engram" / "engram.db")
    monkeypatch.chdir(copy / "net")
    cli.main(["impact", "route4_change"])
    out = capsys.readouterr()
    assert "tc_new_tfilter" in out.out and "verified identical" in out.err
    (copy / "net/new.c").write_text("int x;\n")
    registry.check(copy, kern / ".engram" / "engram.db")
    with pytest.raises(SystemExit):
        cli.main(["impact", "route4_change"])
    assert "differs from this copy in 1 file(s)" in capsys.readouterr().err
    cli.main(["maps"])
    out = capsys.readouterr().out
    assert f"map   {kern.resolve()}" in out and f"copy  {copy}" in out and "differs" in out


def test_a_failed_check_is_never_identical(kern, tmp_path, monkeypatch):
    copy = _copy(kern, tmp_path / "copy")
    def boom(*a):
        raise PermissionError("unreadable")
    monkeypatch.setattr(registry, "compare", boom)
    rec = registry.check(copy, kern / ".engram" / "engram.db")
    assert rec["status"] == "differs" and "check failed" in rec["examples"][0]
    assert registry.lookup(copy, start_check=False).kind == "differs"


def test_unreadable_file_counts_as_different(kern, tmp_path):
    copy = _copy(kern, tmp_path / "copy")
    f = copy / "net/core/dev.c"
    f.chmod(0)
    try:
        if os.access(f, os.R_OK):
            pytest.skip("running as root")
        rec = registry.check(copy, kern / ".engram" / "engram.db")
    finally:
        f.chmod(0o644)
    assert rec["status"] == "differs" and rec["examples"] == ["net/core/dev.c (content)"]


def test_rebuild_updates_the_registry_entry(kern):
    db = str((kern / ".engram" / "engram.db").resolve())
    before = registry.load()["maps"][db]["built"]
    (kern / "lib/unused.c").write_text("int lonely_helper(int z)\n{\n\treturn z;\n}\n")
    time.sleep(0.01)
    build(kern, use_git=False)
    import sqlite3
    con = sqlite3.connect(db)
    built = float(con.execute("SELECT value FROM meta WHERE key='last_build'").fetchone()[0])
    con.close()
    assert registry.load()["maps"][db]["built"] == built > before


def test_a_verified_copy_never_triggers_a_rebuild(kern, tmp_path, monkeypatch):
    import subprocess
    copy = _copy(kern, tmp_path / "copy")
    for cmd in (["init", "-q"], ["add", "."],
                ["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x"]):
        subprocess.run(["git", "-C", str(copy), *cmd], check=True)
    registry.check(copy, kern / ".engram" / "engram.db")
    f = copy / "net/sched/cls_route.c"
    later = time.time() + 120
    f.write_text(f.read_text() + "\n")
    os.utime(f, (later, later))
    spawned = []
    monkeypatch.setattr(hook.subprocess, "Popen", lambda *a, **k: spawned.append(a))
    ctx = _ctx(_run("post-tool-use", _grep(copy, "r1"), monkeypatch))
    assert "verified identical" in ctx and "refresh" not in ctx and not spawned


def test_sample_files_of_another_size_mean_different_at_once(kern, tmp_path, monkeypatch):
    copy = _copy(kern, tmp_path / "copy")
    for rel in ("net/core/dev.c", "lib/unused.c", "net/sched/cls_api.c"):
        f = copy / rel
        f.write_text(f.read_text() + "/* v2 */\n")
    spawned = []
    monkeypatch.setattr(registry, "_start_check", lambda *a: spawned.append(a))
    m = registry.lookup(copy)
    assert m.kind == "differs" and m.ndiff == -1 and not spawned
    assert "net/core/dev.c (size)" in m.examples
    ctx = _ctx(_run("post-tool-use", _grep(copy, "q1"), monkeypatch))
    assert "is NOT the same code (some files differ" in ctx and "direct callers" not in ctx


def test_the_true_twin_is_found_among_look_alikes(kern, tmp_path, monkeypatch):
    """Two versions can share every sampled file: all look-alikes get checked,
    and the identical one is served even when the other map is newer."""
    near = _copy(kern, tmp_path / "near")
    f = near / "net/sched/cls_api.c"
    f.write_text(f.read_text().replace("change(1)", "change(9)"))       # same size
    time.sleep(0.01)
    build(near, use_git=False)
    copy = _copy(kern, tmp_path / "copy")
    first = registry.lookup(copy)
    assert first.kind == "checking"
    end = time.time() + 30
    while registry.lookup(copy, start_check=False).kind == "checking" and time.time() < end:
        time.sleep(0.2)
    m = registry.lookup(copy, start_check=False)
    assert m.kind == "identical" and m.map_root == str(kern.resolve())


def test_tracked_file_hidden_by_ignore_rules_in_a_plain_copy_counts_as_same(
        tmp_path, monkeypatch):
    import subprocess
    root = tmp_path / "repo"
    (root / "tools/tags").mkdir(parents=True)
    (root / ".gitignore").write_text("tags\n")
    (root / "tools/tags/t.c").write_text("int tagged(void)\n{\n\treturn 1;\n}\n")
    (root / "main.c").write_text("int main(void)\n{\n\treturn tagged();\n}\n")
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], check=True,
                                    capture_output=True)
    git("init", "-q")
    git("add", "-f", ".")
    git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x")
    build(root)
    from engram.store import Store
    assert "tools/tags/t.c" in Store(root / ".engram" / "engram.db").manifest()
    copy = tmp_path / "copy"
    shutil.copytree(root, copy, ignore=shutil.ignore_patterns(".engram", ".git"))
    assert registry.check(copy, root / ".engram" / "engram.db")["status"] == "identical"
    (copy / "tools/tags/t.c").write_text("int tagged(void)\n{\n\treturn 2;\n}\n")
    rec = registry.check(copy, root / ".engram" / "engram.db")
    assert rec["status"] == "differs" and rec["examples"] == ["tools/tags/t.c (content)"]


def test_old_registry_entries_are_upgraded_on_use(kern, monkeypatch):
    data = registry.load()
    db = str((kern / ".engram" / "engram.db").resolve())
    data["maps"][db].pop("anchors_v")
    data["maps"][db]["anchors"] = data["maps"][db]["anchors"][:1]
    registry._save(data)
    _run("post-tool-use", _grep(kern, "u1"), monkeypatch)
    assert registry.load()["maps"][db]["anchors_v"] == registry.ANCHORS_V
    assert len(registry.load()["maps"][db]["anchors"]) == 5
