import os
import textwrap
from pathlib import Path

import pytest

from engram.pipeline import build
from engram.store import Store

# the build skips (and reports) a file whose extractor crashes; under test a
# crash must FAIL instead, or extractor bugs hide behind the fallback
os.environ["ENGRAM_STRICT"] = "1"


@pytest.fixture(autouse=True)
def _private_registry(tmp_path_factory, monkeypatch):
    """Builds register their maps; tests must never touch the real ~/.engram."""
    monkeypatch.setenv("ENGRAM_HOME", str(tmp_path_factory.mktemp("engram-home")))


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    """A small multi-language corpus with known ground truth."""
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("")
    (tmp_path / "pkg" / "helper.py").write_text(textwrap.dedent('''
        """Helpers for token validation."""

        def transform(data):
            """Transform raw payload into canonical form."""
            return data.strip()

        def unused_helper():
            return 42

        class TokenValidator:
            """Validates JWT tokens against the signing key."""

            def validate(self, token):
                return self.check_signature(token)

            def check_signature(self, token):
                return len(token) > 10
    '''))
    (tmp_path / "pkg" / "auth.py").write_text(textwrap.dedent('''
        """Authentication flow."""
        import pkg.helper as helper
        from pkg.helper import TokenValidator

        def login(username, token):
            """Login: validates the token then transforms the session payload."""
            v = TokenValidator()
            if not v.validate(token):
                raise ValueError("bad token")
            return helper.transform(username)
    '''))
    (tmp_path / "app.js").write_text(textwrap.dedent('''
        import { login } from './pkg/auth';

        export function startSession(user) {
          return renderDashboard(user);
        }

        function renderDashboard(user) {
          return `<div>${user}</div>`;
        }
    '''))
    (tmp_path / "README.md").write_text(textwrap.dedent('''
        # Demo project

        ## Authentication

        Login uses `TokenValidator` from [helper](pkg/helper.py).

        ## Frontend

        The dashboard is rendered by `renderDashboard`.
    '''))
    (tmp_path / ".env").write_text("SECRET=hunter2")
    return tmp_path


@pytest.fixture
def built(corpus: Path):
    stats = build(corpus)
    store = Store(corpus / ".engram" / "engram.db")
    yield corpus, store, stats
    store.close()
