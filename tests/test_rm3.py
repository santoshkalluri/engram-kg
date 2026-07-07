import textwrap

from engram.pipeline import build
from engram.retrieve import Retriever
from engram.store import Store


def test_query_expansion_reaches_synonym_implementation(tmp_path):
    (tmp_path / "notes.md").write_text(textwrap.dedent("""
        # Authentication operations

        Auth throttling incidents are handled by the brake controller.
        The implementation uses rate limiting terminology in code.
    """))
    (tmp_path / "brakes.py").write_text(textwrap.dedent('''
        """Rate limiting guard for session requests."""

        def apply_brake(user_id):
            """Reject excess requests before the login path is overloaded."""
            return user_id is not None
    '''))
    build(tmp_path, use_git=False)
    store = Store(tmp_path / ".engram" / "engram.db")

    ans = Retriever(store).query("auth throttling", max_passages=6)
    rendered = ans.render(1800)
    assert "brakes.py" in rendered
    assert "apply_brake" in rendered
    store.close()
