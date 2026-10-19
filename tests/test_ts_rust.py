"""Rust call graph through the tree-sitter backend: `use crate::/super::/
self::` paths resolve to module files (a.rs / a/mod.rs), `Type::f()` through
an imported type, `self.f()` / `Self::f()` inside an impl. Unknown receivers
keep the old name rules, never a wrong EXTRACTED edge."""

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
    "src/lib.rs": """
        mod auth;
        mod store;
        pub mod util;

        use crate::auth::login;
        use crate::store::{Store, save as persist};
        use std::collections::HashMap;

        pub fn run() {
            login("u");
            persist("k");
            let s = Store::new();
            s.flush();
            util::helper();
            crate::util::other();
            auth::session::start();
            let _m: HashMap<u8, u8> = HashMap::with_capacity(4);
        }
    """,
    "src/auth/mod.rs": """
        pub mod session;

        use super::util;

        pub fn login(u: &str) -> bool {
            util::helper();
            self::session::start();
            check(u)
        }

        fn check(u: &str) -> bool { !u.is_empty() }
    """,
    "src/auth/session.rs": """
        use crate::store::Store;

        pub fn start() {
            let st = Store::open();
            st.flush();
            super::check("x");
        }
    """,
    "src/store.rs": """
        pub struct Store;

        impl Store {
            pub fn new() -> Self { Self::open() }
            pub fn open() -> Self { Store }
            pub fn flush(&self) { self.write_all(); }
            fn write_all(&self) {}
        }

        pub fn save(k: &str) {}
    """,
    "src/util.rs": """
        pub fn helper() {}
        pub fn other() {}
    """,
    # same names in a module nobody imports: must not receive edges
    "src/legacy.rs": """
        pub fn helper() {}
        pub fn save(k: &str) {}
    """,
}

EXPECTED = {
    # import-guided, cross-file
    ("src/lib.rs::run", "src/auth/mod.rs::login", "EXTRACTED"),
    ("src/lib.rs::run", "src/store.rs::save", "EXTRACTED"),          # `save as persist`
    ("src/lib.rs::run", "src/store.rs::Store.new", "EXTRACTED"),     # imported type
    ("src/lib.rs::run", "src/util.rs::helper", "EXTRACTED"),         # child module path
    ("src/lib.rs::run", "src/util.rs::other", "EXTRACTED"),          # crate:: path
    ("src/lib.rs::run", "src/auth/session.rs::start", "EXTRACTED"),  # a/b/mod.rs layout
    ("src/auth/mod.rs::login", "src/util.rs::helper", "EXTRACTED"),  # use super::util
    ("src/auth/mod.rs::login", "src/auth/session.rs::start", "EXTRACTED"),  # self::
    ("src/auth/session.rs::start", "src/store.rs::Store.open", "EXTRACTED"),
    ("src/auth/session.rs::start", "src/auth/mod.rs::check", "EXTRACTED"),  # super::
    # Self:: / self. inside the impl
    ("src/store.rs::Store.new", "src/store.rs::Store.open", "EXTRACTED"),
    ("src/store.rs::Store.flush", "src/store.rs::Store.write_all", "EXTRACTED"),
    # untyped receivers / bare names: the old name rules, honestly INFERRED
    ("src/lib.rs::run", "src/store.rs::Store.flush", "INFERRED"),
    ("src/auth/session.rs::start", "src/store.rs::Store.flush", "INFERRED"),
    ("src/auth/mod.rs::login", "src/auth/mod.rs::check", "INFERRED"),
}


@pytest.fixture
def store(tmp_path: Path) -> Store:
    for rel, text in FILES.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(text).lstrip("\n"))
    build(tmp_path, use_git=False)
    return Store(tmp_path / ".engram" / "engram.db")


def _calls(store: Store) -> set[tuple[str, str, str]]:
    return {(r[0], r[1], r[2]) for r in store.conn.execute(
        "SELECT a.key, b.key, e.confidence FROM edges e JOIN nodes a ON e.src=a.id "
        "JOIN nodes b ON e.dst=b.id WHERE e.relation='calls'")}


def test_rust_call_edges_exact(store):
    assert _calls(store) == EXPECTED


def test_rust_impl_functions_keyed_by_type(store):
    kinds = {r[0]: r[1] for r in store.conn.execute("SELECT key, kind FROM nodes")}
    assert kinds["src/store.rs::Store.open"] == "function"
    assert "src/store.rs::open" not in kinds


def test_rust_use_imports_and_accounting(store):
    imports = {(r[0], r[1]) for r in store.conn.execute(
        "SELECT a.key, b.key FROM edges e JOIN nodes a ON e.src=a.id "
        "JOIN nodes b ON e.dst=b.id WHERE e.relation='imports'")}
    assert ("src/lib.rs", "src/auth/mod.rs") in imports
    assert ("src/lib.rs", "src/store.rs") in imports
    assert ("src/auth/mod.rs", "src/util.rs") in imports
    rep = json.loads(store.get_meta("link_report"))
    assert rep["imports_stdlib"] == 1          # std::collections::HashMap
    assert rep["calls_external"] == 1          # HashMap::with_capacity
