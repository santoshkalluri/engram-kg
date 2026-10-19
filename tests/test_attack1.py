"""Regression pins from cold attack #1 (2026-09-30). Each test is one of the
attacker's reproductions; finding ids (C1..C6, H1..H6, M1..M5) refer to the
attack report recorded in the project notes."""

import textwrap
from pathlib import Path

import pytest

from engram.graphops import Graph
from engram.impact import impact
from engram.pipeline import build
from engram.retrieve import Retriever
from engram.store import Store


def _slot(store, name):
    """Slot nodes are keyed by the RESOLVED contract (two IPools never merge);
    tests look them up by display name."""
    rows = store.conn.execute("SELECT key FROM nodes WHERE kind='slot' AND name=?",
                              (name,)).fetchall()
    assert len(rows) == 1, (name, [r[0] for r in rows])
    return rows[0][0]


def _corpus(root: Path, files: dict[str, str]) -> Store:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(text))
    build(root, use_git=False)
    return Store(root / ".engram" / "engram.db")


def _edges(store, src, dst=None, rel=None):
    q = ("SELECT a.key s, b.key d, e.relation r, e.confidence c FROM edges e "
         "JOIN nodes a ON e.src=a.id JOIN nodes b ON e.dst=b.id WHERE a.key=?")
    rows = store.conn.execute(q, (src,)).fetchall()
    return {(r["d"], r["r"], r["c"]) for r in rows
            if (dst is None or r["d"] == dst) and (rel is None or r["r"] == rel)}


def _deps(store, name):
    out = impact(store, Graph(store), name)
    return out, [ln.split()[0] for ln in out.splitlines()
                 if "  --" in ln and ln.startswith("  ")]


# -- C ------------------------------------------------------------------------

def test_c1_ifdef_stub_keeps_real_function_callers(tmp_path):
    s = _corpus(tmp_path, {
        "include/linux/feat.h": """
            #ifdef CONFIG_FEAT
            int feat_enable(int level);
            #else
            static inline int feat_enable(int level)
            {
                return 0;
            }
            #endif
        """,
        "kernel/feat.c": "#include <linux/feat.h>\nint feat_enable(int level) { return level; }\n",
        "drivers/d.c": "#include <linux/feat.h>\nint d_probe(void) { return feat_enable(3); }\n"
                       "int d_outer(void) { return d_probe(); }\n",
    })
    # the call links to BOTH configurations, never certainly to the stub.
    # 2026-10-07 (G5): the real prototype is preferred; it holds only when
    # CONFIG_FEAT is on, so INFERRED (D5) — never EXTRACTED. The config-off
    # stub stays linked, AMBIGUOUS. Before, every caller of the real function
    # was AMBIGUOUS (kvm_hv_vcpu_init)
    calls = _edges(s, "drivers/d.c::d_probe", rel="calls")
    assert ("include/linux/feat.h::feat_enable@3", "calls", "INFERRED") in calls, calls
    assert ("include/linux/feat.h::feat_enable", "calls", "AMBIGUOUS") in calls, calls
    out, deps = _deps(s, "kernel/feat.c::feat_enable")
    assert "drivers/d.c::d_probe" in deps, out
    assert "[INFERRED]" in out.split("drivers/d.c::d_probe")[1].splitlines()[0]
    # d_outer -> d_probe is an EXTRACTED call, but the path to feat_enable is
    # only as strong as its weakest link (M2)
    assert "drivers/d.c::d_outer" in deps
    assert "[INFERRED]" in out.split("drivers/d.c::d_outer")[1].splitlines()[0]
    assert "may be incomplete" in out                                   # M1
    # the stub itself still shows its (possible) callers, flagged
    out, deps = _deps(s, "include/linux/feat.h::feat_enable")
    assert "config stub" in out and "!CONFIG_FEAT" in out
    assert "[AMBIGUOUS]" in out.split("drivers/d.c::d_probe")[1].splitlines()[0]


def test_c2_tied_arch_headers_are_ambiguous_not_alphabetical(tmp_path):
    s = _corpus(tmp_path, {
        "arch/alpha/include/asm/io.h": "static inline void *ioremap(long a) { return 0; }\n",
        "arch/x86/include/asm/io.h": "void *ioremap(long a);\n",
        "lib/ioremap.c": "#include <asm/io.h>\nvoid *ioremap(long a) { return 0; }\n",
        "drivers/foo.c": "#include <asm/io.h>\nint foo_probe(void) { return ioremap(1) != 0; }\n",
    })
    imports = _edges(s, "drivers/foo.c", rel="imports")
    assert {d for d, _r, _c in imports} == {"arch/alpha/include/asm/io.h",
                                             "arch/x86/include/asm/io.h"}
    assert {c for _d, _r, c in imports} == {"AMBIGUOUS"}
    assert all(c != "EXTRACTED" for _d, _r, c in _edges(s, "drivers/foo.c::foo_probe",
                                                        rel="calls"))
    _out, deps = _deps(s, "lib/ioremap.c::ioremap")
    assert "drivers/foo.c::foo_probe" in deps


def test_c3_callback_hubs_do_not_create_dependents(tmp_path):
    files = {"include/wq.h": "#define INIT_WORK(w, f) do { (w)->func = (f); } while (0)\n"}
    for i in range(3):
        files[f"drivers/bar{i}.c"] = f"""
            #include "../include/wq.h"
            static void bar{i}_fn(int w) {{ }}
            int bar{i}_init(void) {{ INIT_WORK(&w, bar{i}_fn); return 0; }}
        """
    files["drivers/foo.c"] = """
        #include "../include/wq.h"
        static void foo_work_fn(int w) { }
        int foo_probe(void) { INIT_WORK(&w, foo_work_fn); return 0; }
        int foo_main(void) { return foo_probe(); }
    """
    s = _corpus(tmp_path, files)
    out, deps = _deps(s, "drivers/foo.c::foo_work_fn")
    assert deps == ["drivers/foo.c::foo_probe"], out
    assert "its callers are not followed" in out


def test_h1_decl_links_ignore_other_files_statics(tmp_path):
    s = _corpus(tmp_path, {
        "include/api.h": "int do_thing(int x);\n",
        "core/api.c": '#include "../include/api.h"\nint do_thing(int x) { return x; }\n',
        "drv/other.c": "static int do_thing(int x) { return -x; }\n",
        "drv/user.c": '#include "../include/api.h"\nint user_fn(void) { return do_thing(1); }\n',
    })
    out, deps = _deps(s, "core/api.c::do_thing")
    assert "drv/user.c::user_fn" in deps
    assert "[" not in out.split("drv/user.c::user_fn")[1].splitlines()[0], out


def test_h1_forward_declared_static_binds_to_body(tmp_path):
    s = _corpus(tmp_path, {"a.c": """
        static void update_stats(int x);
        int a_entry(int v) { update_stats(v); return 0; }
        static void update_stats(int x) { }
    """})
    assert s.node_id("a.c::update_stats") and s.conn.execute(
        "SELECT line_start FROM nodes WHERE key='a.c::update_stats'").fetchone()[0] == 4
    assert ("a.c::update_stats", "calls", "EXTRACTED") in _edges(s, "a.c::a_entry")


def test_m4_m5_tables_entry_macros_syscalls(tmp_path):
    s = _corpus(tmp_path, {"drv.c": """
        static int d_open(int x) { return 0; }
        static int d_read(int x) { return 0; }
        static int (*handlers[])(int) = { d_open, d_read };
        int fire(int i) { return handlers[i](2); }
        static int __init foo_init(void) { return 0; }
        module_init(foo_init);
        SYSCALL_DEFINE3(read, unsigned int, fd, char *, buf, long, count)
        {
            return d_read(fd);
        }
    """})
    assert s.node_id("drv.c::handlers") and not s.node_id("drv.c::int")
    # 2026-10-07: `handlers[i](...)` dispatches through that array's slot
    # (which entry runs is the slot's uncertainty), not AMBIGUOUS calls to
    # every table entry in the file
    assert ("slot::drv.c::handlers[]", "calls_slot", "EXTRACTED") in _edges(s, "drv.c::fire")
    assert {d for d, r, _c in _edges(s, "slot::drv.c::handlers[]") if r == "may_call"} \
        == {"drv.c::d_open", "drv.c::d_read"}
    meta = lambda k: s.conn.execute("SELECT meta FROM nodes WHERE key=?", (k,)).fetchone()[0]
    assert "module_init" in meta("drv.c::foo_init")
    assert "syscall read" in meta("drv.c::sys_read")
    assert ("drv.c::d_read", "calls", "EXTRACTED") in _edges(s, "drv.c::sys_read")


def test_unbalanced_ifdef_branches_do_not_swallow_functions(tmp_path):
    s = _corpus(tmp_path, {"tcp.c": """
        static int timewait_ack(int k)
        {
        #ifdef CONFIG_TCP_AO
            if (k) {
        #else
            if (0) {
        #endif
            } else if (k > 1) {
                k++;
            }
            return k;
        }
        int send_synack(int x)
        {
            return timewait_ack(x);
        }
    """})
    row = s.conn.execute("SELECT line_start, line_end FROM nodes "
                         "WHERE key='tcp.c::timewait_ack'").fetchone()
    assert row[1] < 14, tuple(row)
    assert s.node_id("tcp.c::send_synack")


# -- Python -------------------------------------------------------------------

def test_c5_h6_python_shadowing_and_forward_callbacks(tmp_path):
    s = _corpus(tmp_path, {
        "pkg/core.py": """
            import functools

            def run(cb):
                return cb()

            def main():
                run(handler)
                run(functools.partial(worker, 1))

            def price(x):
                return x * 2

            def report(rows):
                price = sum(rows)
                return price + 1

            def total(price):
                return price

            def comp(items):
                return [price for price in items]

            def handler():
                return 1

            def worker(n):
                return n
        """,
        "pkg/other.py": """
            from pkg.core import price

            def use():
                return [price]

            def shadow(items):
                for price in items:
                    print(price)
        """,
    })
    _out, deps = _deps(s, "pkg/core.py::price")
    assert deps == ["pkg/other.py::use"], deps
    assert ("pkg/core.py::handler", "registers", "EXTRACTED") in _edges(s, "pkg/core.py::main")
    assert any(d == "pkg/core.py::worker" for d, _r, _c in _edges(s, "pkg/core.py::main"))


def test_h5_dotted_python_names_and_modules(tmp_path):
    s = _corpus(tmp_path, {"memehound/pulsecheck.py": "SERVICE = 1\n\ndef run_check():\n    return 1\n\ndef run_health_checks():\n    return 2\n"})
    r = Retriever(s, Graph(s))
    for q in ("memehound.pulsecheck.run_check", "pulsecheck.run_check"):
        out = r.explain(q)
        assert out.startswith("NODE memehound/pulsecheck.py::run_check"), q
        assert "nothing is named" not in out, out
    out = r.explain("pulsecheck")
    assert out.startswith("NODE memehound/pulsecheck.py\n") and "nothing is named" not in out


# -- Solidity -------------------------------------------------------------------

SOL2 = {
    "src/Base.sol": """
        abstract contract Base {
            function deposit(uint256 a) external { _beforeDeposit(a); }
            function _beforeDeposit(uint256 a) internal virtual {}
            function settle() external {}
        }
    """,
    "src/Ownable.sol": "contract Ownable { function checkOwner() internal view {} }\n",
    "test/Ownable.sol": "contract Ownable { function checkOwner() internal view {} }\n",
    "src/Pool.sol": """
        import {Base} from "./Base.sol";
        import {Ownable} from "./Ownable.sol";
        contract Pool is Base, Ownable {
            function _beforeDeposit(uint256 a) internal override { checkOwner(); }
        }
    """,
    "src/Router.sol": """
        import {Pool} from "./Pool.sol";
        contract Router {
            Pool pool;
            function go() external {
                pool.settle();
                Pool(address(pool)).deposit(1);
            }
        }
    """,
}


def test_c4_h3_h4_solidity_concrete_types_overrides_duplicates(tmp_path):
    s = _corpus(tmp_path, SOL2)
    for target in ("src/Base.sol::Base.settle", "src/Base.sol::Base.deposit"):
        _out, deps = _deps(s, target)
        assert "src/Router.sol::Router.go" in deps, (target, deps)
    _out, deps = _deps(s, "src/Pool.sol::Pool._beforeDeposit")      # override hook
    assert "src/Base.sol::Base.deposit" in deps
    assert ("src/Ownable.sol::Ownable", "inherits", "EXTRACTED") in _edges(
        s, "src/Pool.sol::Pool", rel="inherits")                    # import picks src/


SOL1 = {
    "lib/Base.sol": """
        abstract contract Base {
            function _update(address f, address t, uint256 v) internal virtual {}
            function transferOwnership(address n) public {}
        }
    """,
    "src/Helper.sol": "contract Helper { function inheritedPay(uint256 x) external {} }\n",
    "src/Token.sol": """
        import {Base} from "../lib/Base.sol";
        import {Helper as H} from "./Helper.sol";
        interface IVault { function take(uint256 a) external; }
        contract Token is Base, H {
            mapping(address => IVault) public vaults;
            mapping(uint256 id => IVault vault) private named;
            IVault[] public list;
            function _safeMint(address to, uint256 id) internal { _safeMint(to, id, ""); }
            function _safeMint(address to, uint256 id, bytes memory d) internal {}
            function DOMAIN_SEPARATOR() public view returns (bytes32) { return bytes32(0); }
            struct S { IVault v; }
            S s;
            function permit() external { bytes32 d = DOMAIN_SEPARATOR(); }
            function viaMapping() external { vaults[msg.sender].take(1); }
            function viaArray() external { list[0].take(2); }
            function viaReturn() external { getVault().take(3); }
            function viaNamedMapping() external { named[1].take(4); }
            function viaUnknown() external { s.v.take(5); }
            function mint(uint a) internal {}
            function mint(uint a, uint b) internal {}
            function mint(uint a, uint b, uint c) internal {}
            function useMint() external { mint(1, 2); }
            function getVault() internal view returns (IVault) { return vaults[msg.sender]; }
        }
    """,
    "src/Vault.sol": """
        import "./Token.sol";
        contract Vault is IVault { function take(uint256 a) external override {} }
        contract Payer {
            function pay(address t) external {
                Token(t).inheritedPay(5);
                Token(t).transferOwnership(address(0));
            }
        }
    """,
}


def test_c4_receivers_aliases_overloads_uppercase(tmp_path):
    s = _corpus(tmp_path, SOL1)
    permit = "src/Token.sol::Token.permit"
    assert ("src/Token.sol::Token.DOMAIN_SEPARATOR", "calls", "EXTRACTED") in _edges(s, permit)
    for fn in ("viaMapping", "viaArray", "viaReturn", "viaNamedMapping"):
        assert (_slot(s, "IVault.take"), "calls_slot", "EXTRACTED") in _edges(
            s, f"src/Token.sol::Token.{fn}"), fn
    _out, deps = _deps(s, "src/Vault.sol::Vault.take")
    assert "src/Token.sol::Token.viaMapping" in deps
    # receiver type unknown (`s.v.take`): the bare-name link is kept, not dropped
    assert any(d.endswith(".take") for d, _r, _c in _edges(s, "src/Token.sol::Token.viaUnknown"))
    # three overloads: the 2-argument call picks mint(a, b) by arity
    two = [k for (k,) in s.conn.execute("SELECT key FROM nodes WHERE name='mint'")]
    assert len(two) == 3
    calls = _edges(s, "src/Token.sol::Token.useMint", rel="calls")
    assert len(calls) == 1 and next(iter(calls))[2] == "EXTRACTED", calls
    line = s.conn.execute("SELECT signature FROM nodes WHERE key=?",
                          (next(iter(calls))[0],)).fetchone()[0]
    assert "uint a, uint b)" in line, line
    for target in ("src/Helper.sol::Helper.inheritedPay", "lib/Base.sol::Base.transferOwnership"):
        _out, deps = _deps(s, target)
        assert "src/Vault.sol::Payer.pay" in deps, target
    # overloads are two nodes; the 2-arg call picks the 3-arg overload by arity
    keys = {r[0] for r in s.conn.execute("SELECT key FROM nodes WHERE name='_safeMint'")}
    assert len(keys) == 2
    three = [k for k in keys if "@" in k][0]
    assert (three, "calls", "EXTRACTED") in _edges(s, "src/Token.sol::Token._safeMint")
    # `returns (bytes32)` is not a modifier
    assert not s.conn.execute("SELECT 1 FROM nodes WHERE name='bytes32'").fetchone()


def test_super_follows_c3_and_using_for_elementary(tmp_path):
    s = _corpus(tmp_path, {"A.sol": """
        contract A { function f() public virtual returns (uint) { return 1; } }
        contract B is A { function f() public virtual override returns (uint) { return 2; } }
        contract C is A { function f() public virtual override returns (uint) { return 3; } }
        contract D is B, C { function f() public override(B, C) returns (uint) { return super.f(); } }
        library L { function inc(uint x) internal pure returns (uint) { return x + 1; } }
        contract E { using L for uint; function k(uint a) public pure returns (uint) { return a.inc(); } }
    """})
    assert ("A.sol::C.f", "calls", "EXTRACTED") in _edges(s, "A.sol::D.f")
    assert ("A.sol::L.inc", "calls", "EXTRACTED") in _edges(s, "A.sol::E.k")
