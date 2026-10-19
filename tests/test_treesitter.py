import pytest

from engram.extractors import treesitter

pytestmark = pytest.mark.skipif(
    not treesitter.AVAILABLE, reason="tree-sitter-language-pack not installed")


def test_typescript_ast():
    ex = treesitter.extract("app.ts", (
        "import { api } from './api';\n"
        "export class Session {\n"
        "  start(user: string) { return this.render(user); }\n"
        "  render(u: string) { return u; }\n"
        "}\n"
        "export function boot() { const s = new Session(); return s.start('x'); }\n"
    ), "typescript")
    keys = {n.key: n.kind for n in ex.nodes}
    assert keys.get("app.ts::Session") == "class"
    assert keys.get("app.ts::Session.start") == "method"
    assert keys.get("app.ts::boot") == "function"
    assert any(c.name == "render" for c in ex.raw_calls)
    assert any(i.module == "./api" for i in ex.raw_imports)


def test_rust_ast():
    ex = treesitter.extract("lib.rs", (
        "use crate::io;\n"
        "pub struct Engine { n: u32 }\n"
        "pub fn run() { helper(); }\n"
        "fn helper() {}\n"
    ), "rust")
    keys = {n.key: n.kind for n in ex.nodes}
    assert keys.get("lib.rs::Engine") == "class"
    assert keys.get("lib.rs::run") == "function"
    assert any(c.name == "helper" for c in ex.raw_calls)


def test_strings_do_not_leak_calls():
    """The regex extractor's classic failure mode; AST must not have it."""
    ex = treesitter.extract("s.go", (
        'package main\n'
        'func main() {\n'
        '    s := "fake_call(x) inside a string"\n'
        '    _ = s\n'
        '}\n'
    ), "go")
    assert not any(c.name == "fake_call" for c in ex.raw_calls)


def test_grammar_signature_tracks_installed_grammars():
    sig = treesitter.grammar_signature()
    assert len(sig) == 12 and sig == treesitter.grammar_signature()


def test_grammar_signature_empty_without_tree_sitter(monkeypatch):
    monkeypatch.setattr(treesitter, "AVAILABLE", False)
    assert treesitter.grammar_signature() == ""
