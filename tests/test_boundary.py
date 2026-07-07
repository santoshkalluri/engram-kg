import textwrap

from engram.boundary import scan_boundary
from engram.extractors import python_ast
from engram.pipeline import build
from engram.retrieve import Retriever
from engram.store import Store
from engram.blindspots import generate as blindspots


def _boundary(rel, text, lang="python"):
    ex = python_ast.extract(rel, text) if lang == "python" else None
    nodes = ex.nodes if ex else []
    return scan_boundary(rel, text, lang, nodes), nodes


def test_env_vars_attach_to_symbol():
    (nodes, edges), _ = _boundary("cfg.py", textwrap.dedent('''
        import os
        def load():
            url = os.environ["DATABASE_URL"]
            key = os.getenv("API_KEY", "fallback")
            return url, key
    '''))
    keys = {n.key for n in nodes}
    assert {"env::DATABASE_URL", "env::API_KEY"} <= keys
    assert all(e.relation == "reads_env" and e.confidence == "EXTRACTED"
               for e in edges)
    assert all(e.src == "cfg.py::load" for e in edges)


def test_env_vars_js():
    (nodes, _edges), _ = _boundary(
        "app.js", 'const port = process.env.PORT;\nconst x = process.env["HOST"];\n',
        lang="javascript")
    assert {"env::PORT", "env::HOST"} <= {n.key for n in nodes}


def test_entrypoint_main_guard_and_route():
    text = textwrap.dedent('''
        from flask import app

        @app.route("/users/<id>")
        def get_user(id):
            return id

        if __name__ == "__main__":
            get_user(1)
    ''')
    ex = python_ast.extract("srv.py", text)
    scan_boundary("srv.py", text, "python", ex.nodes)
    meta = {n.key: n.meta for n in ex.nodes}
    assert meta["srv.py"].get("entrypoint") == "script (__main__ guard)"
    assert meta["srv.py::get_user"].get("entrypoint") == "http /users/<id>"


def test_external_deps_and_stdlib_skip(tmp_path):
    (tmp_path / "m.py").write_text(
        "import os\nimport requests\nfrom numpy import array\n\n"
        "def go():\n    return requests.get('x')\n")
    build(tmp_path, use_git=False)
    store = Store(tmp_path / ".engram" / "engram.db")
    assert store.node_id("ext::requests") is not None
    assert store.node_id("ext::numpy") is not None
    assert store.node_id("ext::os") is None          # stdlib is not a dependency
    row = store.conn.execute(
        "SELECT confidence FROM edges e JOIN nodes a ON e.src=a.id "
        "JOIN nodes b ON e.dst=b.id WHERE a.key='m.py' AND b.key='ext::requests'"
    ).fetchone()
    assert row and row["confidence"] == "EXTRACTED"
    store.close()


def test_ambiguous_calls_are_visible_not_dropped(tmp_path):
    # two same-named candidates in *different* dirs: no proximity winner
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "one.py").write_text("def render_widget():\n    return 1\n")
    (tmp_path / "b" / "two.py").write_text("def render_widget():\n    return 2\n")
    (tmp_path / "use.py").write_text("def go():\n    return render_widget()\n")
    build(tmp_path, use_git=False)
    store = Store(tmp_path / ".engram" / "engram.db")
    caller = store.node_id("use.py::go")
    rows = store.conn.execute(
        "SELECT confidence FROM edges WHERE src=? AND relation='calls'",
        (caller,)).fetchall()
    assert len(rows) == 2
    assert all(r["confidence"] == "AMBIGUOUS" for r in rows)
    store.close()


def test_blindspots_report(built):
    _corpus, store, _stats = built
    out = blindspots(store)
    assert "extraction fidelity" in out
    assert "python" in out and "ast" in out
    assert "resolution rate" in out
    assert "runtime coverage" in out
    assert "never been watched running" in out       # nothing observed yet
    assert "scale:" in out
    assert "nodes:" in out and "edges:" in out
    assert "measured, not estimated" in out


def test_overview_shows_boundary(tmp_path):
    (tmp_path / "srv.py").write_text(textwrap.dedent('''
        import os, requests

        def handler():
            return os.environ["DATABASE_URL"]

        if __name__ == "__main__":
            handler()
    '''))
    build(tmp_path, use_git=False)
    store = Store(tmp_path / ".engram" / "engram.db")
    out = Retriever(store).overview()
    assert "ENTRY POINTS" in out and "srv.py" in out
    assert "EXTERNAL DEPENDENCIES" in out and "requests" in out
    assert "ENVIRONMENT VARIABLES" in out and "DATABASE_URL" in out
    store.close()
