import textwrap

from engram.extractors import python_ast, markdown, regexlang
from engram.ids import subtokens, node_key


def test_subtokens():
    assert subtokens("validateJWTToken") == ["validate", "jwt", "token"]
    assert subtokens("snake_case_name") == ["snake", "case", "name"]
    assert "auth" in subtokens("src/auth/session.py")


def test_python_defs_and_docs():
    ex = python_ast.extract("pkg/mod.py", textwrap.dedent('''
        """Module doc."""
        class Foo:
            """Foo doc."""
            def bar(self):
                pass

        def baz():
            pass
    '''))
    keys = {n.key: n for n in ex.nodes}
    assert "pkg/mod.py::Foo" in keys
    assert keys["pkg/mod.py::Foo"].kind == "class"
    assert keys["pkg/mod.py::Foo"].doc == "Foo doc."
    assert "pkg/mod.py::Foo.bar" in keys
    assert keys["pkg/mod.py::Foo.bar"].kind == "method"
    assert "pkg/mod.py::baz" in keys
    contains = [(e.src, e.dst) for e in ex.edges if e.relation == "contains"]
    assert ("pkg/mod.py", "pkg/mod.py::Foo") in contains
    assert ("pkg/mod.py::Foo", "pkg/mod.py::Foo.bar") in contains


def test_python_receiver_aware_calls():
    """The exact case graphify documents as unresolvable."""
    ex = python_ast.extract("pkg/auth.py", textwrap.dedent('''
        import pkg.helper as helper
        from pkg.helper import TokenValidator

        def login(token):
            v = TokenValidator()
            v.validate(token)
            return helper.transform(token)
    '''))
    calls = {(c.name, c.module, c.cls) for c in ex.raw_calls}
    # module-qualified call resolved through the alias table
    assert ("transform", "pkg.helper", None) in calls
    # symbol import constructor call
    assert ("TokenValidator", "pkg.helper", None) in calls
    # typed-receiver method call: v = TokenValidator(); v.validate(...)
    assert ("validate", None, "TokenValidator") in calls


def test_python_self_and_inheritance():
    ex = python_ast.extract("m.py", textwrap.dedent('''
        class Base: pass
        class Child(Base):
            def a(self):
                self.b()
            def b(self): pass
    '''))
    inh = [c for c in ex.raw_calls if c.cls == "__inherits__"]
    assert len(inh) == 1 and inh[0].name == "Base"
    # `self.` calls are marked: they may run an override in a subclass
    self_calls = [c for c in ex.raw_calls if c.cls == "self:Child"]
    assert any(c.name == "b" for c in self_calls)


def test_python_relative_import():
    ex = python_ast.extract("pkg/sub/mod.py", "from ..core import thing\n")
    imp = ex.raw_imports[0]
    assert imp.module == "core" and imp.relative_level == 2 and imp.symbol == "thing"


def test_python_syntax_error_is_survivable():
    ex = python_ast.extract("bad.py", "def broken(:\n")
    assert any(n.kind == "module" for n in ex.nodes)


def test_markdown_sections_links_symbols():
    ex = markdown.extract("README.md", textwrap.dedent('''
        # Title

        intro text

        ## Auth

        uses `TokenValidator` — see [helper](pkg/helper.py) and [[notes]]

        ```python
        code_in_fence()
        ```
    '''), "markdown")
    keys = {n.key for n in ex.nodes}
    assert "README.md#title" in keys and "README.md#auth" in keys
    kinds = {(l.kind, l.target) for l in ex.raw_links}
    assert ("path", "pkg/helper.py") in kinds
    assert ("wikilink", "notes") in kinds
    assert ("symbol", "TokenValidator") in kinds
    # fenced code must not leak symbol refs
    assert not any(l.target == "code_in_fence" for l in ex.raw_links)


def test_regexlang_js():
    ex = regexlang.extract("app.js", textwrap.dedent('''
        import { login } from './auth';
        export function startSession(user) {
          return renderDashboard(user);
        }
        const helper = (x) => x * 2;
        class Widget {}
    '''), "javascript")
    names = {n.name for n in ex.nodes}
    assert {"startSession", "helper", "Widget"} <= names
    assert any(c.name == "renderDashboard" for c in ex.raw_calls)
    assert any(i.module == "./auth" for i in ex.raw_imports)


def test_regexlang_go():
    ex = regexlang.extract("main.go", textwrap.dedent('''
        package main
        import "fmt"
        type Server struct {}
        func (s *Server) Run() {}
        func main() {
            NewServer()
        }
    '''), "go")
    names = {n.name for n in ex.nodes}
    assert {"Server", "Run", "main"} <= names
    assert any(c.name == "NewServer" for c in ex.raw_calls)


def test_node_key_format():
    assert node_key("a/b.py", "C.m") == "a/b.py::C.m"
    assert node_key("d.md", anchor="intro") == "d.md#intro"


def test_regex_floor_go_calls_are_never_certain(tmp_path, monkeypatch):
    """Without tree-sitter the regex floor cannot tell `f()` from `x.f()`:
    the Go same-package rule (EXTRACTED) must not fire on its calls."""
    import textwrap
    from engram.extractors import treesitter
    from engram.pipeline import build
    from engram.store import Store
    monkeypatch.setattr(treesitter, "AVAILABLE", False)
    (tmp_path / "go.mod").write_text("module example.com/app\n")
    (tmp_path / "a.go").write_text(textwrap.dedent("""
        package app

        func Run(c *Cmd) {
            c.Flagset()
            helperFn()
        }
    """))
    (tmp_path / "b.go").write_text(textwrap.dedent("""
        package app

        type Cmd struct{}

        func (c *Cmd) Flagset() {}

        func helperFn() {}
    """))
    build(tmp_path, use_git=False)
    s = Store(tmp_path / ".engram" / "engram.db")
    confs = {r[0] for r in s.conn.execute(
        "SELECT e.confidence FROM edges e WHERE e.relation='calls'")}
    assert confs and "EXTRACTED" not in confs, confs
