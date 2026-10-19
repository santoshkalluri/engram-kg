"""Java (and Kotlin) call graph through the tree-sitter backend: `import a.b.C`
resolves to a/b/C.java, static imports, `this.f()` and implicit-this `f()`,
same-package classes need no import. Unknowns stay absent, never a wrong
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

J = "src/main/java/com/acme/"

FILES = {
    J + "auth/AuthService.java": """
        package com.acme.auth;

        import com.acme.store.UserStore;
        import static com.acme.util.Strings.normalize;

        public class AuthService {
            private UserStore store = new UserStore();

            public static String version() { return "1"; }

            public boolean login(String u) {
                String n = normalize(u);
                TokenService.issue(n);
                return this.check(n) && UserStore.exists(n);
            }

            boolean check(String n) {
                audit(n);
                return Validator.valid(n);
            }

            void audit(String n) {}
        }
    """,
    J + "auth/Validator.java": """
        package com.acme.auth;

        public class Validator {
            public static boolean valid(String n) { return Rules.ok(n); }
        }
    """,
    J + "auth/TokenService.java": """
        package com.acme.auth;

        public class TokenService {
            public static String issue(String n) { return n; }
        }
    """,
    J + "store/UserStore.java": """
        package com.acme.store;

        import com.acme.util.Strings;

        public class UserStore {
            public static boolean exists(String n) { return Strings.isBlank(n); }
            public void save(String n) { Strings.normalize(n); }
        }
    """,
    J + "util/Strings.java": """
        package com.acme.util;

        public class Strings {
            public static String normalize(String s) { return s.trim(); }
            public static boolean isBlank(String s) { return s.isEmpty(); }
        }
    """,
    # same simple class name in another package: the import decides
    J + "legacy/Strings.java": """
        package com.acme.legacy;

        public class Strings {
            public static String normalize(String s) { return s; }
        }
    """,
    J + "App.java": """
        package com.acme;

        import com.acme.auth.AuthService;
        import com.acme.store.UserStore;
        import com.acme.util.Strings;
        import java.util.List;

        public class App {
            public static void main(String[] a) {
                AuthService svc = new AuthService();
                svc.login("x");
                Strings.normalize("y");
                AuthService.version();
                new UserStore();
                List.of();
                run();
            }

            static void run() { helperX(); }

            static void helperX() {}
        }
    """,
    "src/main/kotlin/com/acme/Tools.kt": """
        package com.acme

        import com.acme.util.Strings

        class Tools {
            fun go() {
                this.step()
                Strings.normalize("k")
            }

            fun step() {}
        }
    """,
}

A = J + "auth/AuthService.java::"
EXPECTED = {
    (A + "AuthService", J + "store/UserStore.java::UserStore", "EXTRACTED"),   # field init
    (A + "AuthService.login", J + "util/Strings.java::Strings.normalize", "EXTRACTED"),
    (A + "AuthService.login", J + "auth/TokenService.java::TokenService.issue", "EXTRACTED"),
    (A + "AuthService.login", A + "AuthService.check", "EXTRACTED"),           # this.
    (A + "AuthService.login", J + "store/UserStore.java::UserStore.exists", "EXTRACTED"),
    (A + "AuthService.check", A + "AuthService.audit", "EXTRACTED"),           # implicit this
    (A + "AuthService.check", J + "auth/Validator.java::Validator.valid", "EXTRACTED"),
    (J + "store/UserStore.java::UserStore.exists",
     J + "util/Strings.java::Strings.isBlank", "EXTRACTED"),
    (J + "store/UserStore.java::UserStore.save",
     J + "util/Strings.java::Strings.normalize", "EXTRACTED"),
    (J + "App.java::App.main", J + "auth/AuthService.java::AuthService", "EXTRACTED"),
    (J + "App.java::App.main", J + "util/Strings.java::Strings.normalize", "EXTRACTED"),
    (J + "App.java::App.main", A + "AuthService.version", "EXTRACTED"),
    (J + "App.java::App.main", J + "store/UserStore.java::UserStore", "EXTRACTED"),
    (J + "App.java::App.main", J + "App.java::App.run", "EXTRACTED"),
    (J + "App.java::App.run", J + "App.java::App.helperX", "EXTRACTED"),
    ("src/main/kotlin/com/acme/Tools.kt::Tools.go",
     "src/main/kotlin/com/acme/Tools.kt::Tools.step", "EXTRACTED"),
    ("src/main/kotlin/com/acme/Tools.kt::Tools.go",
     J + "util/Strings.java::Strings.normalize", "EXTRACTED"),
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


def test_java_call_edges_exact(store):
    assert _calls(store) == EXPECTED


def test_java_imports_and_accounting(store):
    imports = {(r[0], r[1]) for r in store.conn.execute(
        "SELECT a.key, b.key FROM edges e JOIN nodes a ON e.src=a.id "
        "JOIN nodes b ON e.dst=b.id WHERE e.relation='imports'")}
    assert (J + "App.java", J + "util/Strings.java") in imports
    assert (J + "App.java", J + "legacy/Strings.java") not in imports
    # `import static a.b.C.f` is a dependency on C.java
    assert (A[:-2], J + "util/Strings.java") in imports
    rep = json.loads(store.get_meta("link_report"))
    assert rep["calls_external"] == 1           # List.of(): java.util
