"""Regression pins from cold attack #3 (2026-09-30)."""

import textwrap
from pathlib import Path

from engram.graphops import Graph
from engram.impact import impact
from engram.pipeline import build
from engram.store import Store


def _corpus(root: Path, files: dict[str, str]) -> Store:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(text))
    build(root, use_git=False)
    return Store(root / ".engram" / "engram.db")


def _out(store, src, rels=("calls",)):
    return {(r[0], r[2]) for r in store.conn.execute(
        "SELECT b.key, e.relation, e.confidence FROM edges e JOIN nodes a ON e.src=a.id "
        "JOIN nodes b ON e.dst=b.id WHERE a.key=?", (src,)) if r[1] in rels}


def _deps(store, name):
    out = impact(store, Graph(store), name)
    return out, [ln.split()[0] for ln in out.splitlines()
                 if ln.startswith("  ") and "  --" in ln]


# -- C ------------------------------------------------------------------------

def test_definition_wins_over_prototype_and_prototype_impact_includes_it(tmp_path):
    s = _corpus(tmp_path, {
        "api.h": "int api(int x);\n",
        "a.c": '#include "api.h"\nint api(int x) { return x; }\nint internal_user(void) { return api(1); }\n',
        "b.c": "".join(f'#include "api.h"\nint ext{i}(void) {{ return api({i}); }}\n' for i in range(3)),
    })
    for q in ("api", "api.h::api"):
        _o, deps = _deps(s, q)
        assert "a.c::internal_user" in deps and "b.c::ext0" in deps, (q, deps)
    from engram.retrieve import Retriever
    assert Retriever(s, Graph(s)).explain("api").startswith("NODE a.c::api\n")


def test_table_call_plus_registration_still_expands(tmp_path):
    s = _corpus(tmp_path, {"d.c": """
        static void op_a(void) { }
        void dispatch(int i)
        {
            static void (*const tbl[])(void) = { op_a };
            tbl[i]();
        }
        void top(void) { dispatch(0); }
    """})
    _o, deps = _deps(s, "d.c::op_a")
    assert "d.c::top" in deps, deps


def test_weak_default_and_strong_override_are_both_candidates(tmp_path):
    s = _corpus(tmp_path, {
        "kernel/fork.c": """
            int __weak arch_dup(int x)
            {
                return x;
            }
            int dup_task(int x) { return arch_dup(x); }
        """,
        "arch/x86/process.c": "int arch_dup(int x)\n{\n\treturn x + 1;\n}\n",
    })
    assert _out(s, "kernel/fork.c::dup_task") == {
        ("kernel/fork.c::arch_dup", "AMBIGUOUS"), ("arch/x86/process.c::arch_dup", "AMBIGUOUS")}


def test_c_corner_cases(tmp_path):
    s = _corpus(tmp_path, {
        "upper.c": """
            static int ADD_ONE(int v)
            {
                return v + 1;
            }
            int use_upper(void) { return ADD_ONE(1); }
        """,
        "fp.c": """
            typedef void (*handler_t)(int);
            void handler(int x) { }
            handler_t lookup(int k);
            void run(int k)
            {
                handler_t handler = lookup(k);
                handler(k);
            }
        """,
        "elif.c": """
            #if 0
            static int dead(void) { return 0; }
            #elif defined(CONFIG_A)
            static int mode_a(void) { return 1; }
            #else
            static int mode_default(void) { return 2; }
            #endif
        """,
        "apos.c": """
            #warning this driver doesn't support it
            static int hidden_one(int a) { return a + 1; }
        """,
        "ops.h": """
            struct gameport {
                unsigned char (*read)(struct gameport *);
                bool (*is_valid)(void);
            };
        """,
    })
    assert ("upper.c::ADD_ONE", "EXTRACTED") in _out(s, "upper.c::use_upper")
    assert ("fp.c::handler", "EXTRACTED") not in _out(s, "fp.c::run")
    names = {r[0] for r in s.conn.execute("SELECT key FROM nodes WHERE kind='function'")}
    assert {"elif.c::mode_a", "elif.c::mode_default", "apos.c::hidden_one"} <= names
    assert "elif.c::dead" not in names, names
    assert not {n for n in names if n.startswith("ops.h::")}, names   # a member pointer


def test_cpp_methods_extracted_but_never_certain(tmp_path):
    s = _corpus(tmp_path, {
        "engine.h": "class Engine {\npublic:\n    void start();\n    int step(int n) const;\n};\n",
        "engine.cpp": """
            #include "engine.h"
            void Engine::start()
            {
                step(1'000);
            }
            int Engine::step(int n) const
            {
                return n;
            }
        """,
    })
    assert s.node_id("engine.cpp::Engine.start") and s.node_id("engine.cpp::Engine.step")
    confs = {c for _d, c in _out(s, "engine.cpp::Engine.start")}
    assert confs and "EXTRACTED" not in confs, confs
    assert '"cpp": "regex"' in s.get_meta("fidelity")


# -- Solidity -------------------------------------------------------------------

SOL = {
    "src/Ownable.sol": """
        abstract contract Ownable {
            address internal owner_;
            function _checkOwner() internal view { require(msg.sender == owner_, "no"); }
            modifier onlyOwner() { _checkOwner(); _; }
        }
    """,
    "src/Pool.sol": """
        library Pool {
            struct State { int256 bal; }
            function swapInner(State storage self, int256 amt) internal returns (int256) { return amt; }
        }
    """,
    "src/Vault.sol": """
        import "./Ownable.sol";
        import "./Pool.sol";
        interface IVault { function settle(uint256 a) external; }
        contract Vault is Ownable, IVault {
            using Pool for Pool.State;
            mapping(uint256 => Pool.State) internal pools;
            function sweep(address to) external onlyOwner { }
            function settle(uint256 a) external {}
            function swap(uint256 id, int256 amt) external returns (int256) {
                Pool.State storage pool = pools[id];
                return pool.swapInner(amt);
            }
            modifier checkDeadline(uint256 deadline) { require(block.timestamp <= deadline); _; }
            function timed(uint256 deadline) external checkDeadline(deadline) {}
        }
        abstract contract Base { IVault public vault; }
        contract Manager is Base {
            function close() external { vault.settle(1); }
            function encoded() external { bytes memory c = abi.encodeCall(IVault.settle, (1)); }
        }
    """,
    "src/Two.sol": """
        library LibA { function scale(uint256 x) internal pure returns (uint256) { return x * 2; } }
        library LibB { function scale(uint256 x) internal pure returns (uint256) { return x * 3; } }
        contract UsesA { using LibA for uint256; function f(uint256 v) external pure returns (uint256) { return v.scale(); } }
        contract UsesB { using LibB for uint256; function g(uint256 v) external pure returns (uint256) { return v.scale(); } }
    """,
    "src/other/Free.sol": "function _mint(address to, uint256 x) pure returns (uint256) { return x; }\n",
    "src/Token.sol": """
        import {ERC20} from "@openzeppelin/contracts/token/ERC20/ERC20.sol";
        contract Token is ERC20 { function mintTo(address to) external { _mint(to, 1); } }
    """,
}


def test_modifiers_inherited_state_vars_and_scoped_using(tmp_path):
    s = _corpus(tmp_path, SOL)
    _o, deps = _deps(s, "src/Ownable.sol::Ownable._checkOwner")
    assert "src/Ownable.sol::Ownable.onlyOwner" in deps and "src/Vault.sol::Vault.sweep" in deps
    assert not s.conn.execute("SELECT 1 FROM nodes WHERE key='src/Vault.sol::Vault.onlyOwner'"
                              ).fetchone()                       # no lingering placeholder
    assert ("src/Pool.sol::Pool.swapInner", "EXTRACTED") in _out(s, "src/Vault.sol::Vault.swap")
    _o, deps = _deps(s, "src/Vault.sol::Vault.settle")
    assert "src/Vault.sol::Manager.close" in deps and "src/Vault.sol::Manager.encoded" in deps
    # `vault` typed from the INHERITED state variable: a slot call, and the
    # bare-name guess is withdrawn
    assert {d for d, _c in _out(s, "src/Vault.sol::Manager.close", ("calls_slot",))} == {
        "slot::src/Vault.sol::IVault.settle"}
    assert not _out(s, "src/Vault.sol::Manager.close", ("calls",))
    assert _out(s, "src/Two.sol::UsesA.f") == {("src/Two.sol::LibA.scale", "EXTRACTED")}
    assert not _out(s, "src/Token.sol::Token.mintTo")              # never-imported free fn
    guards = {r[0] for r in s.conn.execute(
        "SELECT b.key FROM edges e JOIN nodes a ON e.src=a.id JOIN nodes b ON e.dst=b.id "
        "WHERE e.relation='guarded_by' AND a.key='src/Vault.sol::Vault.timed'")}
    assert guards == {"src/Vault.sol::Vault.checkDeadline"}, guards


# -- Python -------------------------------------------------------------------

def test_python_branches_rebinding_params_externals_siblings(tmp_path):
    s = _corpus(tmp_path, {
        "pkg/__init__.py": "",
        "pkg/_win.py": "def helper(x):\n    return 1\n",
        "pkg/_posix.py": "def helper(x):\n    return 2\n",
        "pkg/lib_a.py": "def process(x):\n    return 'a'\n",
        "pkg/lib_b.py": "def process(x):\n    return 'b'\n",
        "pkg/models.py": "class RealDB:\n    def commit(self):\n        return 1\n"
                         "class Fast:\n    def go(self):\n        return 1\n"
                         "class Slow:\n    def go(self):\n        return 2\n",
        "pkg/plat.py": """
            import sys
            if sys.platform == "win32":
                from ._win import helper
            else:
                from ._posix import helper
            def use_helper(v):
                return helper(v)
        """,
        "pkg/seq.py": """
            from .lib_a import process
            def early():
                return process(1)
            from .lib_b import process
        """,
        "pkg/override.py": """
            from .lib_a import process
            def process(x):
                return 'local'
            def caller():
                return process(2)
        """,
        "pkg/svc.py": """
            from .models import RealDB, Fast, Slow
            db = RealDB()
            def save(db):
                db.commit()
            def pick(flag):
                if flag:
                    runner = Fast()
                else:
                    runner = Slow()
                return runner.go()
        """,
        "codec.py": """
            try:
                from fast import encode
            except ImportError:
                def encode(x):
                    return 'fallback'
            def user(v):
                return encode(v)
        """,
        "fast.py": "def encode(x):\n    return 'fast'\n",
        "views.py": """
            class Base:
                def pop(self, k):
                    return k
            class Store(dict, Base):
                def take(self):
                    return self.pop('k')
            class Child(Base):
                def pop(self, k):
                    return 0
            def build():
                b = Base()
                return b.pop(1)
        """,
        "a/utils.py": "def norm(x):\n    return x\n",
        "c/utils.py": "def norm(x):\n    return -x\n",
        "a/main.py": "import utils\ndef run():\n    return utils.norm(1)\n",
    })
    assert _out(s, "pkg/plat.py::use_helper") == {
        ("pkg/_win.py::helper", "AMBIGUOUS"), ("pkg/_posix.py::helper", "AMBIGUOUS")}
    assert _out(s, "pkg/seq.py::early") == {("pkg/lib_b.py::process", "EXTRACTED")}
    assert _out(s, "pkg/override.py::caller") == {("pkg/override.py::process", "EXTRACTED")}
    assert not _out(s, "pkg/svc.py::save")
    picks = {d for d, c in _out(s, "pkg/svc.py::pick") if d.endswith(".go") and c == "AMBIGUOUS"}
    assert picks == {"pkg/models.py::Fast.go", "pkg/models.py::Slow.go"}
    assert _out(s, "codec.py::user") == {("codec.py::encode", "AMBIGUOUS"),
                                         ("fast.py::encode", "AMBIGUOUS")}
    assert _out(s, "views.py::Store.take") == {("views.py::Base.pop", "AMBIGUOUS")}
    # `b = Base(); b.pop()` is exactly Base.pop — only self./cls. calls dispatch
    assert _out(s, "views.py::build") >= {("views.py::Base.pop", "EXTRACTED")}
    assert not any("Child.pop" in d for d, _c in _out(s, "views.py::build"))
    assert _out(s, "a/main.py::run") == {("a/utils.py::norm", "EXTRACTED")}


def test_python_function_scope_import_alternatives_and_packages(tmp_path):
    s = _corpus(tmp_path, {
        "fast.py": "def enc(x):\n    return 1\n",
        "slow.py": "def enc(x):\n    return 2\n",
        "pkg/__init__.py": "",
        "pkg/impl.py": "def helper():\n    return 1\n",
        "pkg/other.py": "def helper():\n    return 2\n",
        "user.py": """
            def f(v):
                try:
                    from fast import enc
                except ImportError:
                    from slow import enc
                return enc(v)
            def g():
                import pkg.impl
                import pkg.other
                return pkg.impl.helper() + pkg.other.helper()
        """,
    })
    assert _out(s, "user.py::f") == {("fast.py::enc", "AMBIGUOUS"), ("slow.py::enc", "AMBIGUOUS")}
    assert _out(s, "user.py::g") == {("pkg/impl.py::helper", "EXTRACTED"),
                                     ("pkg/other.py::helper", "EXTRACTED")}


def test_comprehension_and_lambda_scopes_do_not_crash(tmp_path):
    s = _corpus(tmp_path, {"m.py": """
        def h():
            return 1
        def f(xs):
            out = [cb() for cb in xs]
            g = lambda h: h()
            return out, g, {k: k() for k in xs}
    """})
    assert s.node_id("m.py::f")
    assert not _out(s, "m.py::f")              # every call there is to a local binding


def test_one_failing_file_does_not_kill_the_build(tmp_path, monkeypatch):
    import engram.pipeline as pipeline
    monkeypatch.delenv("ENGRAM_STRICT", raising=False)   # the user-facing behaviour
    real = pipeline.extract_file

    def boom(path, rel, lang, kind, text):
        if rel == "bad.py":
            raise RuntimeError("extractor bug")
        return real(path, rel, lang, kind, text)
    monkeypatch.setattr(pipeline, "extract_file", boom)
    s = _corpus(tmp_path, {"bad.py": "def a():\n    return 1\n", "good.py": "def b():\n    return 2\n"})
    assert s.node_id("good.py::b") and s.node_id("bad.py")
    from engram.blindspots import generate
    assert "extractor FAILED" in generate(s)


# -- cold attack #4 -------------------------------------------------------------

def test_sol_using_for_picks_by_arg_types_mapping_receivers_and_params(tmp_path):
    s = _corpus(tmp_path, {"src/U.sol": """
        library Packed {
            function add(bytes32 x, bytes32 y) internal pure returns (bytes32) { return x; }
            function enc(uint128 a, uint128 b) internal pure returns (bytes32) { return 0; }
            function enc(uint128 a, bool first) internal pure returns (bytes32) { return 0; }
        }
        library Tree {
            function add(bytes32 x, uint24 id) internal pure returns (bytes32) { return x; }
            function add(bytes32 l0, mapping(bytes32 => bytes32) storage l1,
                         mapping(bytes32 => bytes32) storage l2, uint24 id) internal returns (bool) { return true; }
        }
        library Fee { function check(uint24 self) internal pure returns (bool) { return true; } }
        library Pos {
            struct Info { uint128 liquidity; }
            function get(mapping(bytes32 => Info) storage self, address owner) internal view returns (Info storage p) {
                p = self[bytes32(0)];
            }
        }
        library Tick {
            struct Info { uint128 gross; }
            function bump(mapping(int24 => Info) storage self, int24 t) internal { }
        }
        contract Pool {
            using Packed for bytes32;
            using Packed for uint128;
            using Tree for bytes32;
            using Fee for uint24;
            using Pos for mapping(bytes32 => Pos.Info);
            using Tick for mapping(int24 => Tick.Info);
            struct State { mapping(int24 => Tick.Info) ticks; }
            mapping(bytes32 => Pos.Info) positions;
            State st;
            function swap(bytes32 reserves, bytes32 amountIn, uint128 a, uint128 b) external pure returns (bytes32) {
                return reserves.add(amountIn);
            }
            function tree(bytes32 r, uint24 id) external pure returns (bytes32) { return r.add(id); }
            function both(uint128 a, uint128 b) external pure returns (bytes32) { return a.enc(b); }
            function fee(uint256 raw) external pure returns (bool) { return uint24(raw).check(); }
            function read(address o) external view returns (uint128) { return positions.get(o).liquidity; }
            function tick(int24 t) external { st.ticks.bump(t); }
            function withdraw(mapping(uint256 => uint256) storage m, address to) internal { }
        }
    """})
    o = lambda f: _out(s, f"src/U.sol::Pool.{f}")
    assert o("swap") == {("src/U.sol::Packed.add", "EXTRACTED")}
    assert o("tree") == {("src/U.sol::Tree.add", "EXTRACTED")}
    assert {d.split("@")[0] for d, c in o("both") if c == "EXTRACTED"} == {"src/U.sol::Packed.enc"}
    assert len(o("both")) == 1
    assert o("fee") == {("src/U.sol::Fee.check", "EXTRACTED")}
    assert o("read") == {("src/U.sol::Pos.get", "EXTRACTED")}
    assert o("tick") == {("src/U.sol::Tick.bump", "INFERRED")}    # receiver is a struct field
    meta = s.conn.execute("SELECT meta FROM nodes WHERE key LIKE 'src/U.sol::Tree.add@%' "
                          "AND meta LIKE '%\"arity\": 4%'").fetchone()
    assert meta, "mapping parameters must not cut the parameter list"
    assert not s.conn.execute("SELECT 1 FROM edges e JOIN nodes a ON e.src=a.id "
                              "WHERE e.relation='guarded_by' AND a.key LIKE '%withdraw%'").fetchone()


def test_c_keywords_never_become_functions(tmp_path):
    s = _corpus(tmp_path, {"k.h": """
        static inline void barrier_like(void)
        {
            asm volatile("" ::: "memory");
            __asm__ __volatile__("nop");
        }
        #define instr_end(c) ({ asm volatile("nop" ::: "memory"); })
        static inline int width(int x)
        {
            typeof(x) y = x;
            return y;
        }
    """})
    names = {r[0] for r in s.conn.execute("SELECT name FROM nodes WHERE kind='function'")}
    assert names == {"barrier_like", "width"}, names
    assert not _out(s, "k.h::barrier_like") and not _out(s, "k.h::width")


def test_c_arch_overrides_and_arch_isolation(tmp_path):
    s = _corpus(tmp_path, {
        "include/linux/prefetch.h": """
            #include <asm/processor.h>
            #ifndef ARCH_HAS_PREFETCHW
            static inline void prefetchw(const void *x) { }
            #endif
        """,
        "arch/x86/include/asm/processor.h": """
            #include <asm/compiler.h>
            static inline void prefetchw(const void *x)
            {
                hint(x);
            }
        """,
        "arch/arm64/include/asm/processor.h": "static inline void prefetchw(const void *x)\n{\n}\n",
        "arch/arm64/include/asm/compiler.h": "static inline void hint(const void *x)\n{\n}\n",
        "include/asm-generic/compiler.h": "static inline void hint(const void *x)\n{\n}\n",
        "mm/slub.c": '#include <linux/prefetch.h>\nvoid alloc(void *p)\n{\n\tprefetchw(p);\n}\n',
    })
    got = _out(s, "mm/slub.c::alloc")
    assert {d for d, _c in got} == {"include/linux/prefetch.h::prefetchw",
                                    "arch/x86/include/asm/processor.h::prefetchw",
                                    "arch/arm64/include/asm/processor.h::prefetchw"}, got
    assert {c for _d, c in got} == {"AMBIGUOUS"}
    # x86 code: its own asm/ (here: asm-generic fallback), never arm64's
    assert _out(s, "arch/x86/include/asm/processor.h::prefetchw") == {
        ("include/asm-generic/compiler.h::hint", "EXTRACTED")}


def test_c_local_generic_fallback_vs_arch_and_prototypes_stay_certain(tmp_path):
    s = _corpus(tmp_path, {
        "include/net/checksum.h": """
            #include <asm/checksum.h>
            #include <linux/api.h>
            #ifndef HAVE_ARCH_CSUM_ADD
            static inline int csum_add(int a, int b) { return a + b; }
            #endif
            static inline int csum_sub(int a, int b) { return csum_add(a, -b); }
            static inline int use_api(void) { return api(1); }
        """,
        "arch/x86/include/asm/checksum.h": "#define HAVE_ARCH_CSUM_ADD\nstatic inline int csum_add(int a, int b)\n{\n\treturn a;\n}\n",
        "include/linux/api.h": "int api(int x);\n",
        "include/linux/api2.h": "int api(int x);\n",
        "lib/api.c": '#include <linux/api.h>\nint api(int x)\n{\n\treturn x;\n}\n',
    })
    assert _out(s, "include/net/checksum.h::csum_sub") == {
        ("include/net/checksum.h::csum_add", "AMBIGUOUS"),
        ("arch/x86/include/asm/checksum.h::csum_add", "AMBIGUOUS")}
    confs = {c for _d, c in _out(s, "include/net/checksum.h::use_api")}
    assert confs and "AMBIGUOUS" not in confs, _out(s, "include/net/checksum.h::use_api")


def test_python_c3_mixins_rebinding_annotations_variants_star_and_imports(tmp_path):
    s = _corpus(tmp_path, {
        "app/__init__.py": "",
        "app/ast.py": "def parse(x):\n    return x\n",
        "app/util.py": "from ast import parse\ndef go(s):\n    return parse(s)\n",
        "vendor/yaml.py": "def safe_load(p):\n    return 1\n",
        "app/yamluse.py": "import yaml\ndef load(p):\n    return yaml.safe_load(p)\n",
        "app/models.py": """
            class A:
                def f(self):
                    return "A"
            class B(A):
                pass
            class C(A):
                def f(self):
                    return "C"
            class D(B, C):
                def go(self):
                    return self.f()
            class LoggingMixin:
                def log_and_save(self):
                    return self.save()
            class Storage:
                def save(self):
                    return 1
            class Final(LoggingMixin, Storage):
                pass
            class Square(A):
                def f(self):
                    return 4
        """,
        "app/use.py": """
            import sys
            from app.models import A, C, Square
            h = A()
            def loop_rebind(items):
                x = A()
                for x in items:
                    x.f()
            def while_loop(n):
                x = A()
                while n:
                    x.f()
                    x = C()
            def unpack(pair):
                x = A()
                x, n = pair
                return x.f()
            def total(s: A):
                return s.f()
            class K:
                h = C()
                def m(self):
                    return h.f()
            if sys.platform == "win32":
                def helper():
                    return 1
            else:
                def helper():
                    return 2
            def redefined():
                return 1
            def redefined():
                return 2
            def user():
                return helper() + redefined() + K().m()
        """,
        "pkg/__init__.py": "from .impl import *\n",
        "pkg/impl.py": "def exported():\n    return 1\n",
        "main.py": "from pkg import exported\nimport pkg\ndef a():\n    return exported() + pkg.exported()\n",
        "fast.py": "def tgt():\n    return 1\n",
        "slow.py": "def tgt():\n    return 2\n",
        "chain.py": """
            import fast
            try:
                from fast import tgt
            except ImportError:
                from slow import tgt
            HANDLERS = []
            def via_t():
                return fast.tgt()
            def u():
                return tgt()
            def n():
                HANDLERS.append(via_t)
                return u()
        """,
    })
    M = "app/models.py::"
    assert _out(s, M + "D.go") == {(M + "C.f", "EXTRACTED")}                # C3, not DFS
    assert _out(s, M + "LoggingMixin.log_and_save") == {(M + "Storage.save", "INFERRED")}
    U = "app/use.py::"
    assert not any(d.endswith(".f") for d, _c in _out(s, U + "loop_rebind"))   # x is the item
    assert {(d, c) for d, c in _out(s, U + "while_loop") if d.endswith(".f")} == {
        (M + "A.f", "AMBIGUOUS"), (M + "C.f", "AMBIGUOUS")}
    assert not any(d.endswith(".f") for d, _c in _out(s, U + "unpack"))
    assert _out(s, U + "total") >= {(M + "A.f", "EXTRACTED"), (M + "C.f", "INFERRED"),
                                    (M + "Square.f", "INFERRED")}
    assert _out(s, U + "K.m") == {(M + "A.f", "EXTRACTED")}                 # not the class body's h
    got = _out(s, U + "user")
    assert {(U + "helper", "AMBIGUOUS"), (U + "helper@28", "AMBIGUOUS")} <= got, got
    assert (U + "redefined@32", "EXTRACTED") in got and (U + "redefined", "EXTRACTED") not in got
    assert (U + "K.m", "EXTRACTED") in got                                  # K().m()
    assert _out(s, "main.py::a") == {("pkg/impl.py::exported", "EXTRACTED")}
    assert not _out(s, "app/util.py::go")                    # stdlib ast, not app/ast.py
    assert _out(s, "app/yamluse.py::load") == {("vendor/yaml.py::safe_load", "INFERRED")}
    out, deps = _deps(s, "fast.py::tgt")
    assert "chain.py::n  --calls--> [AMBIGUOUS]" in out, out        # never upgraded by a registration


def test_ts_bare_specifiers_and_cross_language_stems(tmp_path):
    s = _corpus(tmp_path, {
        "programs/src/state/events.rs": "pub fn emit() {}\n",
        "sdk/src/assert/assert.ts": "export function check() {}\n",
        "sdk/src/user.ts": "import { EventEmitter } from 'events';\nimport assert from 'assert';\n"
                           "export function u() { }\n",
        "sdk/src/rel.ts": "import { check } from './assert/assert';\nexport function r() { check(); }\n",
        "sdk/src/deep.ts": "import { emit } from 'src/state/events';\nexport function d() { }\n",
    })
    imps = lambda f: {r[0] for r in s.conn.execute(
        "SELECT b.key FROM edges e JOIN nodes a ON e.src=a.id JOIN nodes b ON e.dst=b.id "
        "WHERE e.relation='imports' AND a.key=?", (f,))}
    assert not {i for i in imps("sdk/src/user.ts") if not i.startswith("ext::")}, imps("sdk/src/user.ts")
    assert "sdk/src/assert/assert.ts" in imps("sdk/src/rel.ts")
    assert "programs/src/state/events.rs" not in imps("sdk/src/deep.ts")  # other language


def test_sol_bare_fallback_respects_imports(tmp_path):
    s = _corpus(tmp_path, {
        "src/Pool.sol": "import './Base.sol';\ncontract Pool is Base { function init() external { tick.setTick(1); } }\n",
        "src/Base.sol": "abstract contract Base { }\n",
        "test/TickTest.sol": "contract TickTest { function setTick(int24 t) external {} }\n",
    })
    assert not _out(s, "src/Pool.sol::Pool.init")


def test_c_doc_comment_joins_chunk_and_big_comment_blocks_are_fast(tmp_path):
    import time
    from engram.extractors import c_lang
    big = "/*\n" + " * words words words\n" * 20000 + " */\n"
    src = (big + "/**\n * frob() - frobs things\n */\n"
           "int frob(int x)\n{\n\treturn x;\n}\n"
           "// helper note\n// second line\nstatic int h(void)\n{\n\treturn 0;\n}\n")
    t0 = time.time()
    ex = c_lang.extract("big.h", src, "c")
    assert time.time() - t0 < 5, "big comment blocks must not be quadratic"
    lines = src.splitlines()
    node = {n.key: n for n in ex.nodes}
    assert lines[node["big.h::frob"].line_start - 1].startswith("int frob")
    chunk = [c for c in ex.chunks if c.node_key == "big.h::frob"][0]
    assert "frobs things" in chunk.text
    hchunk = [c for c in ex.chunks if c.node_key == "big.h::h"][0]
    assert "helper note" in hchunk.text and "frobs" not in hchunk.text


def test_c_stray_quote_in_disabled_prose_does_not_hide_code(tmp_path):
    from engram.extractors import c_lang
    src = ("static int a(void) { return 1; }\n#if 0\nThis doesn't work.\n#endif\n"
           "static int b(void) { return a(); }\nint c(void) { return b(); }\n"
           'static const char *s = "two\\\nlines";\nint d(void) { return c(); }\n')
    names = {n.name for n in c_lang.extract("q.c", src, "c").nodes if n.kind == "function"}
    assert names == {"a", "b", "c", "d"}, names


def test_round4_mutant_gaps(tmp_path):
    from engram.extractors import c_lang
    # Solidity: function-type params carry commas; two fitting libraries -> AMBIGUOUS;
    # untyped receiver: only ATTACHED libraries; nested modifier args
    s = _corpus(tmp_path / "sol", {"src/X.sol": """
        library L1 { function bump(bytes32 x, uint24 i) internal pure returns (bytes32) { return x; } }
        library L2 { function bump(bytes32 x, uint24 i) internal pure returns (bytes32) { return x; } }
        library Lt { struct Info { uint128 g; }
            function poke(mapping(int24 => Info) storage self, int24 t) internal { } }
        library Lo { function poke(uint256 a, int24 t) internal { } }
        contract X {
            using L1 for bytes32;
            using L2 for bytes32;
            using Lt for mapping(int24 => Lt.Info);
            struct S { mapping(int24 => Lt.Info) ticks; }
            S st;
            function cb(function(uint256, uint256) external returns (bool) f, uint256 a) internal { }
            function both(bytes32 r, uint24 i) external pure returns (bytes32) { return r.bump(i); }
            function tick(int24 t) external { st.ticks.poke(t); }
            modifier checkDeadline(uint256 d) { _; }
            function g(uint256 d) internal pure returns (uint256) { return d; }
            function timed(uint256 d) external checkDeadline(g(d) + 1) { }
        }
    """})
    meta = s.conn.execute("SELECT meta FROM nodes WHERE key='src/X.sol::X.cb'").fetchone()[0]
    assert '"arity": 2' in meta, meta
    assert _out(s, "src/X.sol::X.both") == {("src/X.sol::L1.bump", "AMBIGUOUS"),
                                            ("src/X.sol::L2.bump", "AMBIGUOUS")}
    assert _out(s, "src/X.sol::X.tick") == {("src/X.sol::Lt.poke", "INFERRED")}
    guards = {r[0] for r in s.conn.execute(
        "SELECT b.key FROM edges e JOIN nodes a ON e.src=a.id JOIN nodes b ON e.dst=b.id "
        "WHERE e.relation='guarded_by' AND a.key='src/X.sol::X.timed'")}
    assert guards == {"src/X.sol::X.checkDeadline"}, guards
    # C: a PROTOTYPE in an arch header is not an alternative definition
    s = _corpus(tmp_path / "c", {
        "include/linux/h.h": "#include <asm/h.h>\nstatic inline int helper(int x) { return x; }\n"
                             "static inline int user(void) { return helper(1); }\n",
        "arch/x86/include/asm/h.h": "int helper(int x);\n",
        "arch/arm64/include/asm/h.h": "int helper(int x);\n",
    })
    assert _out(s, "include/linux/h.h::user") == {("include/linux/h.h::helper", "EXTRACTED")}
    # C keywords: `asm inline(...)` on a macro continuation line; no raw keyword calls
    ex = c_lang.extract("k.h", "#define barrier_x() \\\n\tasm inline(\"nop\")\n"
                        "static int w(int x)\n{\n\ttypeof(x) y = x;\n\tasm volatile(\"\");\n"
                        "\treturn y;\n}\n", "c")
    assert {n.name for n in ex.nodes if n.kind == "function"} == {"w"}
    assert not {c.name for c in ex.raw_calls} & {"typeof", "asm", "volatile", "inline"}
    # Python: match cases are alternatives; `except E as x` body; variant defs own their calls;
    # class-level conditional method variants
    s = _corpus(tmp_path / "py", {"m.py": """
        import sys
        class A:
            def f(self):
                return 1
        class B:
            def f(self):
                return 2
        def win_impl():
            return 1
        def posix_impl():
            return 2
        def by_match(k):
            match k:
                case 1:
                    x = A()
                case _:
                    x = B()
            return x.f()
        def by_except():
            x = A()
            try:
                pass
            except Exception as x:
                x.f()
        if sys.platform == "win32":
            def helper():
                return win_impl()
        else:
            def helper():
                return posix_impl()
        class K:
            if sys.version_info >= (3, 8):
                def run(self):
                    return 1
            else:
                def run(self):
                    return 2
        def user():
            k = K()
            return k.run()
    """})
    assert {(d, c) for d, c in _out(s, "m.py::by_match") if d.endswith(".f")} == {
        ("m.py::A.f", "AMBIGUOUS"), ("m.py::B.f", "AMBIGUOUS")}
    assert not any(d.endswith(".f") for d, _c in _out(s, "m.py::by_except"))
    variant = [k for (k,) in s.conn.execute("SELECT key FROM nodes WHERE key LIKE 'm.py::helper@%'")]
    assert len(variant) == 1
    assert _out(s, "m.py::helper") == {("m.py::win_impl", "EXTRACTED")}
    assert _out(s, variant[0]) == {("m.py::posix_impl", "EXTRACTED")}
    runs = {(d, c) for d, c in _out(s, "m.py::user") if ".run" in d}
    assert len(runs) == 2 and {c for _d, c in runs} == {"AMBIGUOUS"}, runs


def test_c_warning_text_with_comment_opener_and_py_inconsistent_mro(tmp_path):
    from engram.extractors import c_lang
    src = ("#warning use the /* new */ API, old /* one is gone\n"
           "static int kept(void)\n{\n\treturn 1;\n}\n")
    assert "kept" in {n.name for n in c_lang.extract("w.c", src, "c").nodes}
    # bases that C3 cannot order (only possible when bases are partly unknown):
    # resolution must still walk them instead of giving up
    s = _corpus(tmp_path, {"m.py": """
        class A:
            def f(self):
                return 1
        class B:
            pass
        class X(A, B):
            pass
        class Y(B, A):
            pass
        class Z(X, Y):
            def go(self):
                return self.f()
    """})
    assert ("m.py::A.f", "EXTRACTED") in _out(s, "m.py::Z.go")


def test_python_def_inside_loop_is_a_nested_target(tmp_path):
    s = _corpus(tmp_path, {"m.py": """
        def outer(xs):
            for x in xs:
                def take(v):
                    return v
                take(x)
    """})
    assert _out(s, "m.py::outer") == {("m.py::outer.take", "EXTRACTED")}


def test_c_subproject_include_roots_and_weak_overrides_stay_in_arch(tmp_path):
    s = _corpus(tmp_path, {
        "include/linux/slab.h": "static inline void *kmalloc(int n) { return 0; }\n",
        "tools/include/linux/slab.h": "static inline void *kmalloc(int n) { return 0; }\n",
        "tools/virtio/linux/slab.h": "static inline void *kmalloc(int n) { return 0; }\n",
        "drivers/x/a.c": '#include <linux/slab.h>\nvoid *get(void)\n{\n\treturn kmalloc(1);\n}\n',
        "tools/perf/t.c": '#include <linux/slab.h>\nvoid *tget(void)\n{\n\treturn kmalloc(1);\n}\n',
        "kernel/setup.c": "void __weak plat_setup(void)\n{\n}\nvoid boot(void)\n{\n\tplat_setup();\n}\n",
        "arch/sh/mm/init.c": "void sh_boot(void)\n{\n\tplat_setup();\n}\n",
        "arch/x86/include/asm/io.h": "static inline int inb(int p) { return p; }\n",
        "arch/arm64/include/asm/io.h": "static inline int inb(int p) { return p; }\n",
        "tools/arch/x86/include/asm/io.h": "static inline int inb(int p) { return p; }\n",
        "drivers/x/b.c": '#include <asm/io.h>\nint probe(void)\n{\n\treturn inb(1);\n}\n',
        "arch/x86/include/asm/msr.h": "static inline int rdmsr(int m) { return m; }\n",
        "tools/arch/x86/include/asm/msr.h": "static inline int rdmsr(int m) { return m; }\n",
        "drivers/x/m.c": '#include <asm/msr.h>\nint rd(void)\n{\n\treturn rdmsr(1);\n}\n',
        "include/linux/resource.h": "static inline int res(int r) { return r; }\n",
        "include/kunit/resource.h": "static inline int res(int r) { return r; }\n",
        "drivers/gpu/dc/inc/resource.h": "static inline int res(int r) { return r; }\n",
        "arch/alpha/include/uapi/asm/resource.h": "static inline int res(int r) { return r; }\n",
        "drivers/gpu/dc/core/dc_resource.c": '#include "resource.h"\nint use_res(void)\n{\n\treturn res(1);\n}\n',
        "include/asm-generic/barrier.h": "static inline void mb(void) { }\n",
        "tools/include/asm/barrier.h": "static inline void mb(void) { }\n",
        "arch/hexagon/include/asm/atomic.h": '#include <asm/barrier.h>\nstatic inline void at(void) { mb(); }\n',
        "arch/mips/setup.c": "void plat_setup(void)\n{\n}\n",
    })
    assert _out(s, "drivers/x/a.c::get") == {("include/linux/slab.h::kmalloc", "EXTRACTED")}
    assert all(d.startswith("tools/") or d.startswith("include/")
               for d, _c in _out(s, "tools/perf/t.c::tget"))       # tools/ may see both
    assert not any(d.startswith("arch/mips") for d, _c in _out(s, "arch/sh/mm/init.c::sh_boot"))
    assert ("arch/mips/setup.c::plat_setup", "AMBIGUOUS") in _out(s, "kernel/setup.c::boot")
    assert _out(s, "arch/sh/mm/init.c::sh_boot") == {("kernel/setup.c::plat_setup", "INFERRED")}
    assert _out(s, "drivers/x/b.c::probe") == {                 # never the tools/ copy
        ("arch/x86/include/asm/io.h::inb", "AMBIGUOUS"), ("arch/arm64/include/asm/io.h::inb", "AMBIGUOUS")}
    # "resource.h" means the driver's own -I dir (nearest), never include/linux/
    assert {d for d, _c in _out(s, "drivers/gpu/dc/core/dc_resource.c::use_res")} == {
        "drivers/gpu/dc/inc/resource.h::res"}
    # an arch without its own asm/barrier.h gets asm-generic, never a tools/ copy
    assert _out(s, "arch/hexagon/include/asm/atomic.h::at") == {
        ("include/asm-generic/barrier.h::mb", "EXTRACTED")}
    # one arch + its tools/ copy: the tools/ root is not on drivers' path
    assert _out(s, "drivers/x/m.c::rd") == {("arch/x86/include/asm/msr.h::rdmsr", "EXTRACTED")}


def test_c_ops_dispatch_follows_declared_types(tmp_path):
    s = _corpus(tmp_path, {
        "include/net/sch.h": """
            struct Qdisc_ops { int (*change)(int x); };
            struct tcf_proto_ops { int (*change)(int x); };
            struct Qdisc { const struct Qdisc_ops *ops; };
            struct tcf_proto { const struct tcf_proto_ops *ops; };
        """,
        "net/sched/cls_route.c": '#include <net/sch.h>\nstatic int route4_change(int x)\n{\n\treturn x;\n}\n'
                                 "static struct tcf_proto_ops cls_route4_ops = {\n\t.change = route4_change,\n};\n",
        "net/sched/sch_fifo.c": '#include <net/sch.h>\nstatic int fifo_change(int x)\n{\n\treturn x;\n}\n'
                                "static struct Qdisc_ops fifo_ops = {\n\t.change = fifo_change,\n};\n"
                                "int fifo_set_limit(struct Qdisc *q)\n{\n\treturn q->ops->change(1);\n}\n",
        "net/sched/cls_api.c": '#include <net/sch.h>\n'
                               "int tc_new(struct tcf_proto *tp, const struct tcf_proto_ops *ops)\n{\n"
                               "\ttp->ops->change(1);\n\treturn ops->change(2);\n}\n"
                               "int untyped(void *p)\n{\n\treturn ((struct tcf_proto *)p)->ops->change(3);\n}\n"
                               "struct Qdisc *get_q(void);\n"
                               "int shadow(const struct tcf_proto_ops *ops)\n{\n\treturn get_q()->ops->change(4);\n}\n",
    })
    slots = lambda f: {d for d, _c in _out(s, f, ("calls_slot",))}
    assert slots("net/sched/sch_fifo.c::fifo_set_limit") == {"slot::Qdisc_ops.change"}
    assert slots("net/sched/cls_api.c::tc_new") == {"slot::tcf_proto_ops.change"}
    assert {c for _d, c in _out(s, "net/sched/cls_api.c::tc_new", ("calls_slot",))} == {"EXTRACTED"}
    # `get_q()->ops`: the member `ops`, not the parameter `ops` — never typed from it
    assert "slot::Qdisc_ops.change" in {d for d, _c in _out(s, "net/sched/cls_api.c::shadow", ("calls_slot",))}
    # receiver type unknown (a cast): only the member NAME narrows -> both, INFERRED
    assert _out(s, "net/sched/cls_api.c::untyped", ("calls_slot",)) == {
        ("slot::Qdisc_ops.change", "INFERRED"), ("slot::tcf_proto_ops.change", "INFERRED")}
    _o, deps = _deps(s, "net/sched/cls_route.c::route4_change")
    assert "net/sched/cls_api.c::tc_new" in deps and "net/sched/sch_fifo.c::fifo_set_limit" not in deps


def test_c_system_headers_are_not_repo_files(tmp_path):
    s = _corpus(tmp_path, {
        "arch/powerpc/boot/stdio.h": "int printf(const char *f, ...);\n",
        "tools/include/nolibc/stdio.h": "static int printf(const char *f, ...) { return 0; }\n",
        "include/linux/string.h": "static inline int strlen2(const char *s) { return 0; }\n",
        "samples/x/demo.c": "#include <stdio.h>\n#include <string.h>\nint main(void)\n{\n\treturn printf(\"x\");\n}\n",
        "include/linux/slab.h": "static inline void *kmalloc(int n) { return 0; }\n",
        "drivers/y/d.c": "#include <linux/slab.h>\nvoid *g(void)\n{\n\treturn kmalloc(1);\n}\n",
        "tools/include/linux/types.h": "typedef int u32;\n",
        "tools/arch/x86/include/uapi/asm/unistd_32.h": "#define __NR_read 3\n",
        "arch/alpha/include/uapi/asm/unistd.h": "#include <asm/unistd_32.h>\n",
        "src/util/foo.h": "static inline int foo(void) { return 1; }\n",
        "tests/t.c": '#include "foo.h"\nint t(void)\n{\n\treturn foo();\n}\n',
    })
    imps = {r[0] for r in s.conn.execute(
        "SELECT b.key FROM edges e JOIN nodes a ON e.src=a.id JOIN nodes b ON e.dst=b.id "
        "WHERE e.relation='imports' AND a.key='samples/x/demo.c'")}
    assert not {i for i in imps if not i.startswith("ext::")}, imps
    assert _out(s, "drivers/y/d.c::g") == {("include/linux/slab.h::kmalloc", "EXTRACTED")}
    gen = {r[0] for r in s.conn.execute(
        "SELECT b.key FROM edges e JOIN nodes a ON e.src=a.id JOIN nodes b ON e.dst=b.id "
        "WHERE e.relation='imports' AND a.key='arch/alpha/include/uapi/asm/unistd.h'")}
    assert not any(g.startswith("tools/") for g in gen), gen      # generated, not tools' copy
    # a plain project (no include/ trees): the nearby-file fallback still links tests to src
    assert "src/util/foo.h::foo" in {d for d, _c in _out(s, "tests/t.c::t")}


def test_c_include_search_order(tmp_path):
    s = _corpus(tmp_path, {
        "include/linux/module.h": "static inline int mod_get(int m) { return m; }\n",
        "include/uapi/linux/module.h": "#define MODULE_INIT_X 1\n",
        "include/linux/io2.h": "static inline int rd2(int p) { return p; }\n",
        "arch/x86/include/linux/io2.h": "static inline int rd2(int p) { return p + 1; }\n",
        "drivers/z/a.c": "#include <linux/module.h>\n#include <linux/io2.h>\n"
                         "int a(void)\n{\n\treturn mod_get(1) + rd2(2);\n}\n",
    })
    imps = {(r[0], r[1]) for r in s.conn.execute(
        "SELECT b.key, e.confidence FROM edges e JOIN nodes a ON e.src=a.id JOIN nodes b ON e.dst=b.id "
        "WHERE e.relation='imports' AND a.key='drivers/z/a.c'")}
    # include/ is searched before include/uapi/: certain, never a depth guess
    assert ("include/linux/module.h", "EXTRACTED") in imps
    assert not any(k.startswith("include/uapi/") for k, _c in imps)
    # an arch root precedes include/: which copy is a build choice -> both, AMBIGUOUS
    assert {(k, c) for k, c in imps if k.endswith("io2.h")} == {
        ("include/linux/io2.h", "AMBIGUOUS"), ("arch/x86/include/linux/io2.h", "AMBIGUOUS")}
