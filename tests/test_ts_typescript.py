"""TS/JS call graph through the tree-sitter backend: named / namespace /
default / require imports, barrel re-exports (`export * from`), ESM `.js`
specifiers that name `.ts` files, `this.` calls. Unknowns stay absent or
AMBIGUOUS, never a wrong EXTRACTED edge."""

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
    "src/auth/session.ts": """
        import { hash } from '../util/crypto';

        export class Session {
          start(user: string) { return this.render(user); }
          render(u: string) { return format(hash(u)); }
          static create() { return new Session(); }
        }

        function format(u: string) { return u.trim(); }
    """,
    "src/auth/login.ts": """
        import { Session } from './session';
        import { hash as digest } from '../util/crypto';

        export function login(user: string) {
          const s = Session.create();
          s.start(user);
          return digest(user);
        }

        export const logout = () => { clearAll(); };

        function clearAll() {}
    """,
    "src/auth/index.ts": """
        export * from './login';
        export { Session as Sess } from './session';
    """,
    "src/util/crypto.ts": """
        export function hash(x: string) { return salt(x); }
        export function salt(x: string) { return x + '!'; }
    """,
    # same name, never imported by anyone: must not receive edges
    "src/admin/login.ts": """
        export function login() { return 0; }
    """,
    "src/app.ts": """
        import * as auth from './auth';
        import { Sess } from './auth/index.js';
        import * as crypto from './util/crypto.js';
        import express from 'express';
        import { login as doLogin } from './auth/login';

        export function main() {
          auth.login('a');
          auth.logout();
          Sess.create();
          crypto.salt('s');
          express.json();
          auth.missing();
          unknownThing();
        }

        export function boot() { return doLogin('b'); }
    """,
    "src/legacy.js": """
        const crypto = require('./util/crypto');
        const { salt } = require('./util/crypto');

        function legacy() {
          crypto.hash('x');
          salt('y');
        }

        module.exports = { legacy };
    """,
}

EXPECTED = {
    # this.
    ("src/auth/session.ts::Session.start", "src/auth/session.ts::Session.render", "EXTRACTED"),
    # import-guided, cross-file
    ("src/auth/session.ts::Session.render", "src/util/crypto.ts::hash", "EXTRACTED"),
    ("src/auth/login.ts::login", "src/auth/session.ts::Session.create", "EXTRACTED"),
    ("src/auth/login.ts::login", "src/util/crypto.ts::hash", "EXTRACTED"),
    ("src/app.ts::main", "src/auth/login.ts::login", "EXTRACTED"),       # via barrel
    ("src/app.ts::main", "src/auth/login.ts::logout", "EXTRACTED"),      # arrow const
    ("src/app.ts::main", "src/auth/session.ts::Session.create", "EXTRACTED"),  # renamed
    ("src/app.ts::main", "src/util/crypto.ts::salt", "EXTRACTED"),       # ./x.js -> x.ts
    ("src/app.ts::boot", "src/auth/login.ts::login", "EXTRACTED"),
    ("src/legacy.js::legacy", "src/util/crypto.ts::hash", "EXTRACTED"),  # require
    ("src/legacy.js::legacy", "src/util/crypto.ts::salt", "EXTRACTED"),
    # bare same-file names: unchanged rules (a guess for a name-only match)
    ("src/auth/session.ts::Session.render", "src/auth/session.ts::format", "INFERRED"),
    ("src/auth/session.ts::Session.create", "src/auth/session.ts::Session", "INFERRED"),
    ("src/auth/login.ts::logout", "src/auth/login.ts::clearAll", "INFERRED"),
    ("src/util/crypto.ts::hash", "src/util/crypto.ts::salt", "INFERRED"),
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


def test_ts_call_edges_exact(store):
    assert _calls(store) == EXPECTED


def test_ts_imports_resolve_js_specifiers_and_requires(store):
    imports = {(r[0], r[1]) for r in store.conn.execute(
        "SELECT a.key, b.key FROM edges e JOIN nodes a ON e.src=a.id "
        "JOIN nodes b ON e.dst=b.id WHERE e.relation='imports'")}
    assert ("src/app.ts", "src/util/crypto.ts") in imports       # './util/crypto.js'
    assert ("src/app.ts", "src/auth/index.ts") in imports
    assert ("src/auth/index.ts", "src/auth/login.ts") in imports  # re-export
    assert ("src/legacy.js", "src/util/crypto.ts") in imports     # require()
    assert ("src/app.ts", "ext::express") in imports
    rep = json.loads(store.get_meta("link_report"))
    assert rep["calls_external"] == 1           # express.json()
