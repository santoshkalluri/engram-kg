"""Regression pins from cold attack #2 (2026-09-30). Finding ids refer to the
attack report in the project notes; corpora mirror the attacker's repros."""

import subprocess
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


def _out(store, src, rels=("calls", "calls_slot", "registers", "expands")):
    return {(r[0], r[1], r[2]) for r in store.conn.execute(
        "SELECT b.key, e.relation, e.confidence FROM edges e JOIN nodes a ON e.src=a.id "
        "JOIN nodes b ON e.dst=b.id WHERE a.key=?", (src,)) if r[1] in rels}


def _deps(store, name, depth=3):
    out = impact(store, Graph(store), name, depth=depth)
    return out, [ln.split()[0] for ln in out.splitlines()
                 if ln.startswith("  ") and "  --" in ln]


# -- C ------------------------------------------------------------------------

C_A = {
    "include/linux/ops.h": """
        struct thing_ops { int (*do_thing)(int x); };
        int do_thing(int x);
    """,
    "include/linux/slab.h": """
        void *kmalloc_noprof(unsigned long size, int flags);
        #define kmalloc(...) kmalloc_noprof(__VA_ARGS__)
    """,
    "include/linux/workqueue.h": """
        #define DECLARE_WORK(n, f) struct work_struct n = { .func = (f) }
        #define LIST_HEAD(name) struct list_head name = { &(name), &(name) }
    """,
    "kernel/thing.c": '#include <linux/ops.h>\nint do_thing(int x) { return x + 1; }\n',
    "lib/slab.c": "#include <linux/slab.h>\nvoid *kmalloc_noprof(unsigned long s, int f) { return 0; }\n",
    "drivers/user.c": """
        #include <linux/ops.h>
        int drv_dispatch(const struct thing_ops *ops)
        {
            return ops->do_thing(3);
        }
        int via_param(int (*do_thing)(int))
        {
            return do_thing(4);
        }
    """,
    "drivers/alloc.c": "#include <linux/slab.h>\nint drv_alloc(void) { return kmalloc(8, 0) != 0; }\n",
    "drivers/dead.c": """
        #include <linux/ops.h>
        #if 0
        int dead_caller(void)
        {
            return do_thing(5);
        }
        #endif
    """,
    "drivers/work.c": """
        #include <linux/workqueue.h>
        static void my_work_fn(int w) { }
        static DECLARE_WORK(my_work, my_work_fn);
        static LIST_HEAD(global_list);
        int use_list(void) { LIST_HEAD(local); return 0; }
    """,
    "kernel/bpf.c": """
        BPF_CALL_2(bpf_map_lookup_elem, struct bpf_map *, map, void *, key)
        {
            return do_thing(1);
        }
    """,
}


def test_c_member_calls_and_pointer_params_are_not_direct_calls(tmp_path):
    s = _corpus(tmp_path, C_A)
    assert not any(d == "kernel/thing.c::do_thing" or d == "include/linux/ops.h::do_thing"
                   for d, _r, _c in _out(s, "drivers/user.c::drv_dispatch"))
    assert not _out(s, "drivers/user.c::via_param", ("calls",))


def test_c_macro_expansion_reaches_the_function(tmp_path):
    s = _corpus(tmp_path, C_A)
    out, deps = _deps(s, "lib/slab.c::kmalloc_noprof")
    assert "drivers/alloc.c::drv_alloc" in deps, out
    assert ("include/linux/slab.h::kmalloc_noprof", "expands", "EXTRACTED") in _out(
        s, "include/linux/slab.h::kmalloc")


def test_c_if0_dead_code_is_not_a_caller(tmp_path):
    s = _corpus(tmp_path, C_A)
    assert not s.node_id("drivers/dead.c::dead_caller")


def test_c_macro_invocations_are_not_functions_and_keep_registrations(tmp_path):
    s = _corpus(tmp_path, C_A)
    fake = s.conn.execute("SELECT key FROM nodes WHERE kind='function' AND name IN "
                          "('DECLARE_WORK','LIST_HEAD')").fetchall()
    assert not fake, fake
    _o, deps = _deps(s, "drivers/work.c::my_work_fn")
    assert "drivers/work.c" in deps                         # registered at file scope
    assert ("include/linux/workqueue.h::LIST_HEAD", "calls", "EXTRACTED") in _out(
        s, "drivers/work.c::use_list")


def test_c_generated_functions_are_indexed(tmp_path):
    s = _corpus(tmp_path, C_A)
    meta = s.conn.execute("SELECT meta FROM nodes WHERE key='kernel/bpf.c::bpf_map_lookup_elem'"
                          ).fetchone()
    assert meta and "BPF_CALL_2" in meta[0]


def test_c_same_file_ifdef_alternatives_are_ambiguous(tmp_path):
    s = _corpus(tmp_path, {"a.c": """
        #ifdef CONFIG_FAST
        static int pick(int x)
        {
            return x * 2;
        }
        #else
        static int pick(int x)
        {
            return 0;
        }
        #endif
        int user(int x) { return pick(x); }
    """})
    calls = _out(s, "a.c::user", ("calls",))
    assert len(calls) == 2 and {c for _d, _r, c in calls} == {"AMBIGUOUS"}, calls


def test_prototype_hops_do_not_use_up_depth(tmp_path):
    files = {}
    names = ["fa", "fb", "fc", "fd"]
    for i, n in enumerate(names):
        h = f"{n[1]}.h"
        files[h] = f"int {n}(int x);\n"
        inc = f'#include "{h}"\n' + (f'#include "{names[i - 1][1]}.h"\n' if i else "")
        body = f"return {names[i - 1]}(x);" if i else "return x;"
        files[f"{n[1]}.c"] = inc + f"int {n}(int x)\n{{\n\t{body}\n}}\n"
    s = _corpus(tmp_path, files)
    _o, deps = _deps(s, "a.c::fa", depth=3)
    assert {"b.c::fb", "c.c::fc", "d.c::fd"} <= set(deps), deps


# -- Python -------------------------------------------------------------------

def test_python_call_shadowing_scoped_imports_alternatives(tmp_path):
    s = _corpus(tmp_path, {
        "shadow.py": """
            def helper2():
                return 2
            def helper3():
                return 3
            def param_shadow(helper2):
                return helper2()
            def nested_shadow():
                def helper3():
                    return 33
                return helper3()
            def local_assign_shadow():
                helper2 = lambda: 5
                return helper2()
        """,
        "jobs_a.py": "def run_job():\n    return 'a'\n",
        "jobs_b.py": "def run_job():\n    return 'b'\n",
        "import_shadow.py": """
            from jobs_a import run_job
            def f1():
                from jobs_b import run_job
                return run_job()
            def f2():
                return run_job()
        """,
        "fastimpl.py": "def encode(x):\n    return x\n",
        "slowimpl.py": "def encode(x):\n    return x\n",
        "tryimport.py": """
            try:
                from fastimpl import encode
            except ImportError:
                from slowimpl import encode
            def use_encode():
                return encode(1)
        """,
    })
    assert not _out(s, "shadow.py::param_shadow")
    assert not _out(s, "shadow.py::local_assign_shadow")
    assert _out(s, "shadow.py::nested_shadow") == {
        ("shadow.py::nested_shadow.helper3", "calls", "EXTRACTED")}
    assert _out(s, "import_shadow.py::f1") == {("jobs_b.py::run_job", "calls", "EXTRACTED")}
    assert _out(s, "import_shadow.py::f2") == {("jobs_a.py::run_job", "calls", "EXTRACTED")}
    assert _out(s, "tryimport.py::use_encode") == {
        ("fastimpl.py::encode", "calls", "AMBIGUOUS"),
        ("slowimpl.py::encode", "calls", "AMBIGUOUS")}


def test_python_stdlib_builtins_reexports_and_packages(tmp_path):
    s = _corpus(tmp_path, {
        "myproj/logging.py": "def getLogger(name):\n    return None\n",
        "stdlib_user.py": "import logging\ndef setup():\n    return logging.getLogger('x')\n",
        "fmtlib.py": "def format(v, s):\n    return 'c'\ndef sorted(xs):\n    return xs\n",
        "builtin_user.py": "def p(x):\n    return format(x, '.2f')\ndef o(xs):\n    return sorted(xs)\n",
        "pkg/__init__.py": "from .impl import helper\ndef setup():\n    return 'pkg'\n",
        "pkg/impl.py": "def helper():\n    return 1\n",
        "pkg/other.py": "def helper():\n    return 2\n",
        "reexport_user.py": """
            from pkg import helper
            import pkg
            import pkg.other
            def use_from():
                return helper()
            def use_attr():
                return pkg.helper()
            def use_setup():
                return pkg.setup()
            def use_other():
                return pkg.other.helper()
        """,
    })
    assert not _out(s, "stdlib_user.py::setup")
    assert not _out(s, "builtin_user.py::p") and not _out(s, "builtin_user.py::o")
    for fn in ("use_from", "use_attr"):
        assert _out(s, f"reexport_user.py::{fn}") == {("pkg/impl.py::helper", "calls", "EXTRACTED")}
    assert ("pkg/__init__.py::setup", "calls", "EXTRACTED") in _out(s, "reexport_user.py::use_setup")
    assert ("pkg/other.py::helper", "calls", "EXTRACTED") in _out(s, "reexport_user.py::use_other")


def test_python_classes_mro_super_overrides_and_external_types(tmp_path):
    s = _corpus(tmp_path, {
        "svc/base.py": """
            class Base:
                def __init__(self, a):
                    self.a = a
                def run(self):
                    return self.hook()
                def hook(self):
                    raise NotImplementedError
                def save(self):
                    return 1
                @classmethod
                def build(cls):
                    return cls(1)
                @staticmethod
                def util():
                    return 2
        """,
        "svc/sub.py": """
            from svc.base import Base
            class Sub(Base):
                def hook(self):
                    return 42
                def go(self):
                    return self.run()
                def save(self):
                    return super().save() + 1
                def run(self):
                    return 0
                def again(self):
                    return super().run()
            def make():
                return Base(1)
            def static():
                return Base.util()
        """,
        "db/session.py": "class Session:\n    def get(self, k):\n        return k\n",
        "http_user.py": """
            from requests import Session
            def fetch(u):
                s = Session()
                return s.get(u)
        """,
        "reassign.py": """
            from db.session import Session
            def make():
                return object()
            def g():
                s = Session()
                s = make()
                return s.get(1)
            def h():
                s = Session()
                return s.get(1)
        """,
    })
    run = _out(s, "svc/base.py::Base.run", ("calls",))
    assert ("svc/base.py::Base.hook", "calls", "EXTRACTED") in run
    assert ("svc/sub.py::Sub.hook", "calls", "INFERRED") in run       # override may run
    # Sub overrides run: self.run() in Sub resolves to Sub.run (MRO), not Base.run
    assert _out(s, "svc/sub.py::Sub.go", ("calls",)) == {("svc/sub.py::Sub.run", "calls", "EXTRACTED")}
    assert ("svc/base.py::Base.save", "calls", "EXTRACTED") in _out(s, "svc/sub.py::Sub.save")
    # super() skips the subclass's own override
    assert _out(s, "svc/sub.py::Sub.again", ("calls",)) == {("svc/base.py::Base.run", "calls", "EXTRACTED")}
    assert ("svc/base.py::Base.__init__", "calls", "EXTRACTED") in _out(s, "svc/sub.py::make")
    assert ("svc/base.py::Base.__init__", "calls", "EXTRACTED") in _out(s, "svc/base.py::Base.build")
    assert ("svc/base.py::Base.util", "calls", "EXTRACTED") in _out(s, "svc/sub.py::static")
    assert not any("db/session.py" in d for d, _r, _c in _out(s, "http_user.py::fetch"))
    assert ("db/session.py::Session.get", "calls", "EXTRACTED") not in _out(s, "reassign.py::g")
    assert ("db/session.py::Session.get", "calls", "EXTRACTED") in _out(s, "reassign.py::h")


# -- Solidity -------------------------------------------------------------------

SOL_A = {
    "src/Types.sol": """
        interface IFoo { function run() external returns (uint256); }
        interface IBar { function run() external returns (uint256); }
        contract Foo is IFoo { function run() external returns (uint256) { return 1; } }
        contract Bar is IBar { function run() external returns (uint256) { return 2; } }
        contract User {
            function a(address p) external returns (uint256) { IFoo x = IFoo(p); return x.run(); }
            function b(address p) external returns (uint256) { IBar x = IBar(p); return x.run(); }
        }
        contract Holder {
            function c(address p) external returns (uint256) { IFoo y = IFoo(p); return y.run(); }
            function d() external returns (uint256) { return y.run(); }
            IBar y;
        }
    """,
    "src/v2/IPool.sol": "interface IPool { function settle() external; }\ncontract PoolV2 is IPool { function settle() external {} }\n",
    "src/v2/UseV2.sol": 'import "./IPool.sol";\ncontract UseV2 { function go(address p) external { IPool(p).settle(); } }\n',
    "src/v3/IPool.sol": "interface IPool { function settle() external; }\ncontract PoolV3 is IPool { function settle() external {} }\n",
    "src/v3/UseV3.sol": 'import "./IPool.sol";\ncontract UseV3 { function go(address p) external { IPool(p).settle(); } }\n',
    "src/Free.sol": """
        function mulDivFree(uint256 a, uint256 b, uint256 d) pure returns (uint256) { return a * b / d; }
        contract UsesFree { function f(uint256 a) external pure returns (uint256) { return mulDivFree(a, 2, 3); } }
    """,
    "src/Token.sol": """
        import "@openzeppelin/contracts/token/ERC20/ERC20.sol";
        contract MyToken is ERC20 { function mintTo(address to) external { _mint(to, 1); } }
    """,
    "src/Unrelated.sol": "contract NFTThing { function _mint(address to, uint256 id) internal {} }\n",
    "src/Over.sol": """
        interface IPoolO { function swap(uint256 a) external; function swap(uint256 a, uint256 b) external; }
        contract PoolO is IPoolO { function swap(uint256 a) external {} function swap(uint256 a, uint256 b) external {} }
        contract CallerTwo { function two(address p) external { IPoolO(p).swap(1, 2); } }
    """,
    "src/Strategy.sol": """
        abstract contract Strategy {
            function _harvest() internal virtual;
            function withdrawAll() external { _sendFunds(); }
            function _sendFunds() internal {}
        }
    """,
    "src/Delta.sol": """
        type BalanceDelta is int256;
        using BalanceDeltaLibrary for BalanceDelta global;
        library BalanceDeltaLibrary { function amount0(BalanceDelta d) internal pure returns (int128 a) {} }
    """,
    "src/Swap.sol": """
        import {BalanceDelta} from "./Delta.sol";
        contract Swapper { function swap(BalanceDelta d) external { d.amount0(); } }
    """,
    "src/S.sol": """
        contract A2 { function f() public virtual returns (uint) { return 2; } }
        contract A { function f() public virtual returns (uint) { return 1; } }
        contract B is A2 { function f() public virtual override returns (uint) { return 3; } }
        contract C is A { }
        contract D is B, C { function f() public override(B, A) returns (uint) { return super.f(); } }
    """,
}


def _slots(store, src):
    return {d for d, r, _c in _out(store, src, ("calls_slot",))}


def test_solidity_types_slots_free_functions_global_using(tmp_path):
    s = _corpus(tmp_path, SOL_A)
    assert _slots(s, "src/Types.sol::User.a") == {"slot::src/Types.sol::IFoo.run"}
    assert _slots(s, "src/Types.sol::User.b") == {"slot::src/Types.sol::IBar.run"}
    # state var `IBar y` declared after a function with a local `IFoo y`
    assert _slots(s, "src/Types.sol::Holder.d") == {"slot::src/Types.sol::IBar.run"}
    _o, deps = _deps(s, "src/v3/IPool.sol::PoolV3.settle")
    assert "src/v3/UseV3.sol::UseV3.go" in deps and "src/v2/UseV2.sol::UseV2.go" not in deps
    assert _out(s, "src/Free.sol::UsesFree.f") == {("src/Free.sol::mulDivFree", "calls", "EXTRACTED")}
    # base not in the repo: never "found" in an unrelated contract
    assert not _out(s, "src/Token.sol::MyToken.mintTo")
    assert ("src/Delta.sol::BalanceDeltaLibrary.amount0", "calls", "EXTRACTED") in _out(
        s, "src/Swap.sol::Swapper.swap")


def test_solidity_overload_slots_bodiless_and_c3_super(tmp_path):
    s = _corpus(tmp_path, SOL_A)
    (slot,) = _slots(s, "src/Over.sol::CallerTwo.two")
    assert slot.endswith("/2")
    impls = {d for d, r, _c in _out(s, slot, ("may_call",))}
    assert impls and all("@" in k for k in impls), impls        # the 2-arg overloads only
    row = s.conn.execute("SELECT line_start, line_end FROM nodes "
                         "WHERE key='src/Strategy.sol::Strategy._harvest'").fetchone()
    assert row[0] == row[1] and not _out(s, "src/Strategy.sol::Strategy._harvest")
    assert _out(s, "src/S.sol::D.f", ("calls",)) == {("src/S.sol::A.f", "calls", "EXTRACTED")}


# -- maps, scanner, impact ------------------------------------------------------

def test_maps_built_by_older_code_are_rebuilt(tmp_path):
    s = _corpus(tmp_path, {"m.py": "def f():\n    return 1\n"})
    s.set_meta("extractor_fingerprint", "old-code")
    s.close()
    stats = build(tmp_path, use_git=False)
    assert stats.files_extracted == 1 and stats.files_unchanged == 0


def test_unchecked_out_submodules_are_not_reported_indexed(tmp_path):
    from engram.scan import scan
    (tmp_path / "src").mkdir()
    (tmp_path / "src/a.sol").write_text("contract A {}\n")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "src/a.sol"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "update-index", "--add", "--cacheinfo",
                    "160000," + "1" * 40 + ",lib/oz"], check=True)
    res = scan(tmp_path)
    assert res.submodules == [] and res.submodules_missing == ["lib/oz"]


def test_impact_refuses_fuzzy_matches_and_name_only_languages_are_not_certain(tmp_path):
    s = _corpus(tmp_path, {"m.rs": """
        impl U192 {
            fn try_to_u64(&self) -> u64 {
                0
            }
            fn to_u64(&self) -> u64 {
                self.try_to_u64()
            }
        }
        impl U256 {
            fn try_to_u64(&self) -> u64 {
                1
            }
        }
    """})
    assert "impact not computed" in impact(s, Graph(s), "try to u64")
    confs = {c for _d, _r, c in _out(s, "m.rs::U192.to_u64", ("calls",))}
    assert confs == {"EXTRACTED"}, confs   # self. inside impl U192: receiver type known
    one = _corpus(tmp_path / "one", {"n.rs": "fn helper() -> u8 {\n    1\n}\nfn main() {\n    helper();\n}\n"})
    assert _out(one, "n.rs::main", ("calls",)) == {("n.rs::helper", "calls", "INFERRED")}
