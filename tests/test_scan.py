"""File discovery must index exactly what git considers part of the repo.

Regression pins for the kernel audit (2026-09-30): the old scanner stripped the
leading '/' from `/linux` and pruned every directory named `linux`, so
include/linux/ (kmalloc, copy_from_user, ...) was never indexed; it also
pruned every `target/` and `build/` directory at any depth and skipped source
files whose names contain "secret" (mm/secretmem.c).
"""

import random
import shutil
import subprocess
from pathlib import Path

import pytest

from engram.scan import _walk_paths, scan

HAVE_GIT = shutil.which("git") is not None
needs_git = pytest.mark.skipif(not HAVE_GIT, reason="git not installed")


def _tree(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)


KERNEL_LIKE = {
    ".gitignore": "/linux\n*.o\n.*\n!.gitignore\n",
    "linux": "built kernel image",
    "include/linux/slab.h": "static inline void *kmalloc_noprof(int s) { return 0; }\n",
    "include/linux/uaccess.h": "static inline int copy_from_user(void *t) { return 0; }\n",
    "drivers/target/target_core.c": "int target_init(void) { return 0; }\n",
    "tools/build/fixdep.c": "int main(void) { return 0; }\n",
    "mm/secretmem.c": "int secretmem_init(void) { return 0; }\n",
    "mm/secretmem.o": "obj",
    "secrets.yaml": "token: x\n",
    "Documentation/security/credentials.rst": "Credentials in Linux\n====\n",
    "deploy.pem": "-----BEGIN-----\n",
    ".env": "KEY=1\n",
}


def _rels(res) -> set[str]:
    return {f.rel for f in res.files}


def _check_kernel_like(res) -> None:
    rels = _rels(res)
    for must in ("include/linux/slab.h", "include/linux/uaccess.h",
                 "drivers/target/target_core.c", "tools/build/fixdep.c",
                 "mm/secretmem.c", "Documentation/security/credentials.rst"):
        assert must in rels, must
    for never in ("linux", "mm/secretmem.o", "secrets.yaml", "deploy.pem", ".env"):
        assert never not in rels, never
    # secrets.yaml + deploy.pem; .env never reaches the check: `.*` ignores it
    assert res.skipped_sensitive == 2


def test_walk_mode_follows_gitignore_semantics(tmp_path: Path):
    _tree(tmp_path, KERNEL_LIKE)
    res = scan(tmp_path)
    assert res.source == "walk"
    _check_kernel_like(res)


@needs_git
def test_git_mode_uses_git_file_list(tmp_path: Path):
    _tree(tmp_path, KERNEL_LIKE)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    res = scan(tmp_path)
    assert res.source == "git"
    _check_kernel_like(res)


@needs_git
def test_git_mode_applies_nested_engramignore(tmp_path: Path):
    _tree(tmp_path, {
        "src/a.py": "x = 1\n",
        "src/gen/big.py": "y = 2\n",
        "src/.engramignore": "/gen/\n",
        "other/gen/keep.py": "z = 3\n",
    })
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    rels = _rels(scan(tmp_path))
    assert "src/a.py" in rels and "other/gen/keep.py" in rels
    assert "src/gen/big.py" not in rels          # anchored to src/, not every gen/


def test_walk_mode_skips_only_root_output_dirs(tmp_path: Path):
    _tree(tmp_path, {
        "build/out.py": "x = 1\n",               # root build/: tool output
        "pkg/build/real.py": "y = 2\n",          # nested build/: real source
        "node_modules/dep/index.js": "a()\n",
        "pkg/target/t.rs": "fn t() {}\n",
    })
    rels = _rels(scan(tmp_path))
    assert "pkg/build/real.py" in rels and "pkg/target/t.rs" in rels
    assert "build/out.py" not in rels and "node_modules/dep/index.js" not in rels


@needs_git
def test_git_mode_indexes_checked_out_submodules(tmp_path: Path):
    """Foundry keeps OpenZeppelin/forge-std in lib/ submodules: contracts
    inherit from them, so they must be in the map (cold attack H2)."""
    sub = tmp_path / "lib" / "dep"
    _tree(sub, {"src/Base.sol": "contract Base {}\n"})
    git = ["git", "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run(["git", "init", "-q", str(sub)], check=True)
    subprocess.run(git + ["-C", str(sub), "add", "."], check=True)
    subprocess.run(git + ["-C", str(sub), "commit", "-q", "-m", "s"], check=True)
    _tree(tmp_path, {"src/Main.sol": "contract M {}\n"})
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "src/Main.sol"], check=True)
    head = subprocess.run(["git", "-C", str(sub), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    subprocess.run(["git", "-C", str(tmp_path), "update-index", "--add", "--cacheinfo",
                    f"160000,{head},lib/dep"], check=True)
    res = scan(tmp_path)
    assert {"src/Main.sol", "lib/dep/src/Base.sol"} <= _rels(res), _rels(res)
    assert res.submodules == ["lib/dep"]


@needs_git
def test_root_ignored_by_enclosing_repo_falls_back_to_walk(tmp_path: Path):
    """A project inside a folder the parent repo ignores (scratch/, a dotfiles
    repo ignoring `*`) used to index zero files silently (cold attack C6)."""
    _tree(tmp_path, {".gitignore": "scratch/\n", "scratch/proj/src/real.py": "x = 1\n"})
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    res = scan(tmp_path / "scratch" / "proj")
    assert "src/real.py" in _rels(res)
    assert res.source.startswith("walk") and "ignores" in res.source


def test_walk_mode_respects_reincluded_root_build(tmp_path: Path):
    _tree(tmp_path, {".gitignore": "*.log\n", "build/keep.py": "x = 1\n"})
    assert "build/keep.py" in _rels(scan(tmp_path))


def test_unsupported_types_and_symlinks_are_counted(tmp_path: Path):
    _tree(tmp_path, {"arch/entry.S": "nop\n", "Makefile": "all:\n", "a.py": "x = 1\n"})
    (tmp_path / "link.py").symlink_to("/etc/hostname")
    res = scan(tmp_path)
    assert res.unsupported.get(".S") == 1 and res.unsupported.get("Makefile") == 1
    assert res.symlinks == 1 and "link.py" not in _rels(res)


# --- differential test: the walk emulation must agree with git itself --------

_NAMES = ["a", "b", "linux", "x", "keep.o", "y.o", "z.c", "doc.md", "tmp", "sub",
          "foo bar", "#h", "!bang", "a.log"]
_PATS = ["/linux", "linux", "linux/", "/x/", "x", "*.o", "!keep.o", "!*.o", "sub/**/z.c",
         "**/tmp", "a/**", "a/**/b", "/a/b", "b/z.c", "[ab]", "[!ab].c", "?.c", "\\#h",
         "\\!bang", "*.log", "!a.log", "doc.md", "/doc.md", "**/sub/", "foo\\ bar", "sub/",
         "!sub/", "*", "!*/", "!z.c", "tmp/**", "x/*", "**", "a*", "*/z.c", "/*/*.o"]


def _random_tree(root: Path, rnd: random.Random, depth: int = 0, rel: str = "") -> None:
    for _ in range(rnd.randint(1, 4)):
        name = rnd.choice(_NAMES)
        p = root / rel / name
        if p.exists():
            continue
        if depth < 3 and rnd.random() < 0.45 and "." not in name:
            p.mkdir()
            _random_tree(root, rnd, depth + 1, f"{rel}/{name}".lstrip("/"))
        else:
            p.write_text("x")
    if rnd.random() < (0.9 if depth == 0 else 0.35):
        (root / rel / ".gitignore").write_text(
            "\n".join(rnd.sample(_PATS, rnd.randint(1, 5))) + "\n")


@needs_git
def test_walk_emulation_matches_git_on_random_trees(tmp_path: Path):
    mismatches = []
    for seed in range(150):
        d = tmp_path / f"t{seed}"
        d.mkdir()
        _random_tree(d, random.Random(seed))
        subprocess.run(["git", "init", "-q", str(d)], check=True)
        out = subprocess.run(["git", "-C", str(d), "ls-files", "-z", "-co", "--exclude-standard"],
                             capture_output=True).stdout.decode()
        git = {p for p in out.split("\0") if p}
        mine = set(_walk_paths(d))
        if git != mine:
            mismatches.append((seed, sorted(git - mine)[:3], sorted(mine - git)[:3]))
    assert not mismatches, mismatches[:5]


@needs_git
def test_git_mode_filters_junk_but_keeps_committed_source(tmp_path: Path):
    _tree(tmp_path, {
        "app.py": "x = 1\n",
        "build/gen.py": "tracked = True\n",          # committed root build/: kept
        "dist/out.py": "untracked = True\n",         # untracked, not ignored: git keeps it
        "env1/pyvenv.cfg": "home = /usr\n",
        "env1/lib/mod.py": "venv = True\n",          # committed virtualenv: dropped
        "env2/pyvenv.cfg": "home = /usr\n",
        "env2/lib/mod.py": "venv = True\n",          # untracked virtualenv: dropped
        "web/node_modules/dep/i.js": "a()\n",        # untracked deps: dropped
    })
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "app.py", "build/gen.py",
                    "env1/pyvenv.cfg", "env1/lib/mod.py"], check=True)
    rels = _rels(scan(tmp_path))
    # git's own rules decide in git mode: an un-ignored root dist/ is kept
    # (cold attack 2026-09-30: a fresh `git init` repo indexed nothing)
    assert rels == {"app.py", "build/gen.py", "dist/out.py"}, rels
