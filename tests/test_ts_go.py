"""Go call graph through the tree-sitter backend: import paths resolve to
package directories (via go.mod), bare calls stay inside the caller's package,
method receivers type `s.f()`. Unknown receivers stay absent, never a wrong
EXTRACTED edge."""

import json
import textwrap
from pathlib import Path

import pytest

from engram.extractors import treesitter
from engram.pipeline import build
from engram.store import Store

pytestmark = pytest.mark.skipif(
    not treesitter.AVAILABLE, reason="tree-sitter-language-pack not installed")

FILES = {
    "go.mod": "module example.com/app\n\ngo 1.22\n",
    "main.go": """
        package main

        import (
            "fmt"

            "example.com/app/auth"
            st "example.com/app/store"
        )

        func main() {
            s := auth.NewServer()
            s.Start()
            auth.Login("u")
            st.Save("k")
            fmt.Println("x")
            run()
        }
    """,
    "cmd.go": """
        package main

        import "example.com/app/auth"

        func run() {
            helperInMain()
            auth.Logout()
        }
    """,
    "util.go": """
        package main

        func helperInMain() {}
    """,
    "auth/server.go": """
        package auth

        type Server struct{}

        func NewServer() *Server { return &Server{} }

        func (s *Server) Start() {
            s.listen()
            validate("x")
        }
    """,
    "auth/listen.go": """
        package auth

        func (s *Server) listen() {
            logEvent()
        }
    """,
    "auth/login.go": """
        package auth

        import "example.com/app/store"

        func Login(u string) bool {
            return validate(u) && store.Load(u)
        }

        func validate(u string) bool { return u != "" }

        func Logout() {}
    """,
    "auth/log.go": """
        package auth

        func logEvent() {}
    """,
    "auth/login_test.go": """
        package auth

        import "testing"

        func TestLogin(t *testing.T) {
            Login("x")
        }
    """,
    # same function name in another package: the import path decides
    "legacy/auth/login.go": """
        package auth

        func Login(u string) bool { return false }

        func Logout() {}
    """,
    "store/store.go": """
        package store

        func Save(k string) {
            platformPath()
        }

        func Load(k string) bool { return true }
    """,
    # build-tag variants: both are candidates
    "store/path_linux.go": """
        package store

        func platformPath() string { return "/var" }
    """,
    "store/path_windows.go": """
        package store

        func platformPath() string { return "C:" }
    """,
}

EXPECTED = {
    ("main.go::main", "auth/server.go::NewServer", "EXTRACTED"),
    ("main.go::main", "auth/login.go::Login", "EXTRACTED"),
    ("main.go::main", "store/store.go::Save", "EXTRACTED"),
    ("main.go::main", "cmd.go::run", "EXTRACTED"),
    ("cmd.go::run", "util.go::helperInMain", "EXTRACTED"),
    ("cmd.go::run", "auth/login.go::Logout", "EXTRACTED"),
    ("auth/server.go::Server.Start", "auth/listen.go::Server.listen", "EXTRACTED"),
    ("auth/server.go::Server.Start", "auth/login.go::validate", "EXTRACTED"),
    ("auth/listen.go::Server.listen", "auth/log.go::logEvent", "EXTRACTED"),
    ("auth/login.go::Login", "auth/login.go::validate", "EXTRACTED"),
    ("auth/login.go::Login", "store/store.go::Load", "EXTRACTED"),
    ("auth/login_test.go::TestLogin", "auth/login.go::Login", "EXTRACTED"),
    ("store/store.go::Save", "store/path_linux.go::platformPath", "AMBIGUOUS"),
    ("store/store.go::Save", "store/path_windows.go::platformPath", "AMBIGUOUS"),
}


def _build(tmp_path: Path, files: dict) -> Store:
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(text).lstrip("\n"))
    build(tmp_path, use_git=False)
    return Store(tmp_path / ".engram" / "engram.db")


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return _build(tmp_path, FILES)


def _calls(store: Store) -> set[tuple[str, str, str]]:
    return {(r[0], r[1], r[2]) for r in store.conn.execute(
        "SELECT a.key, b.key, e.confidence FROM edges e JOIN nodes a ON e.src=a.id "
        "JOIN nodes b ON e.dst=b.id WHERE e.relation='calls'")}


def test_go_call_edges_exact(store):
    assert _calls(store) == EXPECTED


def test_go_methods_keyed_by_receiver_type(store):
    kinds = {r[0]: r[1] for r in store.conn.execute("SELECT key, kind FROM nodes")}
    assert kinds["auth/server.go::Server"] == "class"
    assert kinds["auth/server.go::Server.Start"] == "method"
    assert kinds["auth/listen.go::Server.listen"] == "method"


def test_go_imports_and_accounting(store):
    imports = {(r[0], r[1]) for r in store.conn.execute(
        "SELECT a.key, b.key FROM edges e JOIN nodes a ON e.src=a.id "
        "JOIN nodes b ON e.dst=b.id WHERE e.relation='imports'")}
    # a Go import is the whole package directory (test files excluded)
    assert ("main.go", "auth/login.go") in imports
    assert ("main.go", "auth/server.go") in imports
    assert ("main.go", "auth/login_test.go") not in imports
    rep = json.loads(store.get_meta("link_report"))
    assert rep["calls_external"] >= 1          # fmt.Println: the standard library
    assert rep["imports_stdlib"] == 2          # fmt, testing


def test_go_without_go_mod_import_paths_are_guesses(tmp_path):
    """No go.mod: the package directory is found by import-path suffix, a
    guess (INFERRED). Same-package calls need no import path: still certain."""
    calls = _calls(_build(tmp_path, {k: v for k, v in FILES.items() if k != "go.mod"}))
    assert ("main.go::main", "auth/server.go::NewServer", "INFERRED") in calls
    assert ("main.go::main", "auth/login.go::Login", "INFERRED") in calls
    assert ("cmd.go::run", "util.go::helperInMain", "EXTRACTED") in calls
    assert not any(dst.startswith("legacy/") for _src, dst, _c in calls)
