"""Solidity state variables: every declaration is a node, every writer is linked.

Pin (2026-11-14): a plain vault had ONE `writes` edge. Mappings were not
state variables at all (`mapping(...)` has parentheses), a declaration after
a struct was swallowed, `balances[k] += x` was not a write, `owner ==
msg.sender` WAS one, and a write to a base contract's variable was dropped.
An invariant check fans out over the writers: a missing writer is a function
nobody is asked to look at.
"""

import textwrap
from pathlib import Path

from engram.pipeline import build
from engram.store import Store


def _w(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(textwrap.dedent(text))


def _writers(root: Path) -> dict[str, dict[str, str]]:
    """{variable (Contract.name): {writer (Contract.fn): confidence}}"""
    build(root, use_git=False)
    store = Store(root / ".engram" / "engram.db")
    out: dict[str, dict[str, str]] = {}
    try:
        for r in store.conn.execute(
                "SELECT s.key src, d.key dst, e.confidence FROM edges e "
                "JOIN nodes s ON s.id=e.src JOIN nodes d ON d.id=e.dst "
                "WHERE e.relation='writes'"):
            out.setdefault(r["dst"].split("::")[1], {})[r["src"].split("::")[1]] = r["confidence"]
    finally:
        store.close()
    return out


def _state_vars(root: Path) -> dict[str, dict]:
    import json
    build(root, use_git=False)
    store = Store(root / ".engram" / "engram.db")
    try:
        return {r["key"].split("::")[1]: {"line": r["line_start"], **json.loads(r["meta"])}
                for r in store.conn.execute(
                    "SELECT key, line_start, meta FROM nodes WHERE kind='state_var'")}
    finally:
        store.close()


DECLS = """\
pragma solidity ^0.8.20;
interface IERC20 { function transfer(address to, uint256 a) external returns (bool); }
contract Decls {
    using Lib for uint256;
    event Moved(address indexed who, uint256 amount);
    error Bad(uint256 code);
    enum Kind { A, B }
    struct Pos { uint256 amt; uint256 debt; }
    mapping(address => Pos) public positions;
    mapping(address => mapping(uint256 => bool)) internal nested;
    uint256 public constant FEE = 1e4;
    bytes32 private constant SLOT = keccak256("some.slot = here;");
    IERC20 public immutable token;
    uint256[] public queue;
    bool public flag = FEE == 1e4;
    Kind public kind;
    modifier only() { require(msg.sender == address(token)); _; }
    address
        public
        owner;
    function f(uint256 localOnly) external { uint256 inner = localOnly; inner; }
    uint256 internal afterFunction;
    function g() external view returns (uint256 named) { named = 1; }
    uint256 private last;
}
library Lib { function id(uint256 x) internal pure returns (uint256) { return x; } }
"""


def test_every_state_variable_is_a_node_with_its_own_line(tmp_path):
    _w(tmp_path, "Decls.sol", DECLS)
    got = _state_vars(tmp_path)
    assert {k: v["line"] for k, v in got.items()} == {
        "Decls.positions": 9, "Decls.nested": 10, "Decls.FEE": 11, "Decls.SLOT": 12,
        "Decls.token": 13, "Decls.queue": 14, "Decls.flag": 15, "Decls.kind": 16,
        "Decls.owner": 18, "Decls.afterFunction": 22, "Decls.last": 24}
    assert got["Decls.positions"]["type"] == "mapping"
    assert got["Decls.positions"]["decl_type"] == "mapping(address => Pos)"
    assert got["Decls.queue"]["type"] == "uint256[]"
    assert got["Decls.FEE"].get("constant") is True
    assert got["Decls.token"].get("immutable") is True
    assert "constant" not in got["Decls.flag"]
    # locals, parameters, struct fields, enum members, events are NOT state
    for name in ("localOnly", "inner", "named", "amt", "debt", "A", "Moved", "Bad"):
        assert f"Decls.{name}" not in got


WRITES = """\
pragma solidity ^0.8.20;
interface IERC20 { function transfer(address to, uint256 a) external returns (bool); }
library Set { function add(uint256[] storage s, uint256 v) internal { s.push(v); } }
contract W {
    using Set for uint256[];
    enum Mode { Off, On }
    struct Pos { uint256 amt; uint256 debt; }
    mapping(address => uint256) public balances;
    mapping(address => Pos) public positions;
    uint256[] public queue;
    uint256 public total;
    uint256 public counter;
    uint256 public flags;
    address public owner;
    IERC20 public token;
    Mode public mode;
    bool private locked;
    uint256 public immutable start;
    uint256 public constant FEE = 3;
    event Sent(uint256[] q, uint256 t);

    constructor() { start = block.timestamp; }
    modifier guard() { require(!locked); locked = true; _; locked = false; }

    function w_index() external { balances[msg.sender] += 1; }
    function w_member() external { positions[msg.sender].debt = 5; }
    function w_plain() external { total = 7; }
    function w_post() external { counter++; }
    function w_pre() external { ++counter; }
    function w_delete() external { delete balances[msg.sender]; }
    function w_push() external { queue.push(1); }
    function w_pop() external { queue.pop(); }
    function w_or() external { flags |= 4; }
    function w_shift() external { flags <<= 1; }
    function w_tuple() external { (total, counter) = pair(); }
    function w_alias() external { Pos storage p = positions[msg.sender]; p.amt = 1; }
    function w_alias2() external {
        Pos storage p = positions[msg.sender];
        Pos storage q = p;
        q.debt += 2;
    }
    function w_accessor() external { _pos(msg.sender).debt = 9; }
    function w_accessor_alias() external { Pos storage p = _pos(msg.sender); p.amt++; }
    function w_lib() external { queue.add(3); }
    function w_passed() external { _bump(positions[msg.sender]); }
    function w_sstore() external { assembly { sstore(total.slot, 1) } }
    function w_slot() external { assembly { mstore(0, balances.slot) } }
    function w_guarded() external guard { total -= 1; }

    function w_if(bool c) external { if (c) total = 1; }
    function w_else(bool c) external { if (c) { c = false; } else counter = 2; }
    function w_for() external { for (uint256 i; i < 3; ++i) flags += i; }

    // none of these is `view`: nothing but the scan itself may clear them
    function r_compare() external returns (bool) { return owner == msg.sender; }
    function r_ge() external returns (bool) { return total >= counter && total <= 9; }
    function r_ne() external returns (bool) { return total != counter; }
    function r_local() external returns (uint256) { uint256 total = 5; total += 1; return total; }
    function r_param(uint256 counter) external returns (uint256) { counter = 3; return counter; }
    function r_named() external returns (uint256 flags) { flags = 2; }
    function r_label() external returns (Pos memory) { return Pos({amt: total, debt: counter}); }
    function r_named_arg() external { _two({total: 1, counter: 2}); }
    function r_tuple() external { (bool ok, ) = owner.call(""); require(ok); }
    function r_rebind() external {
        Pos storage p = positions[msg.sender];
        p = positions[owner];
        p;
    }
    function r_storage_param(Pos storage p) internal { p.amt = 1; }
    function r_external_call() external { token.transfer(owner, total); }
    function r_require() external { require(balances[msg.sender] > 0, "total = 1;"); }
    function r_emit() external { emit Sent(queue, total); }
    function r_hash() external returns (bytes32) { return keccak256(abi.encode(queue, total)); }
    function r_value_arg() external { _see(total); _mode(mode); _who(owner); }
    function r_sload() external returns (uint256 v) { assembly { v := sload(total.slot) } }
    // total = 99; positions[x].amt = 1;
    function r_comment() external { /* counter++; delete balances[a]; */ }
    function _two(uint256 total, uint256 counter) internal {}
    function _who(address) internal {}

    function pair() internal pure returns (uint256, uint256) { return (1, 2); }
    function _pos(address a) internal view returns (Pos storage) { return positions[a]; }
    function _bump(Pos storage p) internal { p.debt += 1; }
    function _see(uint256) internal {}
    function _mode(Mode) internal {}
}
"""


def test_each_kind_of_write_is_linked_and_no_read_is(tmp_path):
    _w(tmp_path, "W.sol", WRITES)
    got = _writers(tmp_path)
    X, I, A = "EXTRACTED", "INFERRED", "AMBIGUOUS"
    assert got["W.balances"] == {"W.w_index": X, "W.w_delete": X, "W.w_slot": A}
    assert got["W.positions"] == {
        "W.w_member": X, "W.w_alias": I, "W.w_alias2": I, "W.w_accessor": I,
        "W.w_accessor_alias": I, "W.w_passed": A}
    assert got["W.queue"] == {"W.w_push": X, "W.w_pop": X, "W.w_lib": A}
    assert got["W.total"] == {"W.w_plain": X, "W.w_tuple": X, "W.w_sstore": X,
                              "W.w_guarded": X, "W.w_if": X}
    assert got["W.counter"] == {"W.w_post": X, "W.w_pre": X, "W.w_tuple": X, "W.w_else": X}
    assert got["W.flags"] == {"W.w_or": X, "W.w_shift": X, "W.w_for": X}
    assert got["W.locked"] == {"W.guard": X}
    assert got["W.start"] == {"W.constructor": X}
    for never in ("W.owner", "W.token", "W.mode", "W.FEE"):
        assert never not in got, (never, got.get(never))


def test_reads_are_real_uses_not_labels(tmp_path):
    """`_two({total: 1, counter: 2})` names two PARAMETERS, `Pos({amt: total})`
    reads the variable: only the second is a read of `total`."""
    _w(tmp_path, "W.sol", WRITES)
    build(tmp_path, use_git=False)
    store = Store(tmp_path / ".engram" / "engram.db")
    try:
        def readers_of(var: str) -> set[str]:
            return {r["src"].split("::")[1] for r in store.conn.execute(
                "SELECT s.key src FROM edges e JOIN nodes s ON s.id=e.src JOIN nodes d "
                "ON d.id=e.dst WHERE e.relation='reads' AND d.key=?", (f"W.sol::W.{var}",))}
        readers = readers_of("total")
        assert "W.r_label" in readers_of("counter")
        assert "W.r_named_arg" not in readers_of("counter")      # second label, after a comma
    finally:
        store.close()
    assert {"W.r_label", "W.r_emit", "W.r_ge", "W.r_value_arg", "W.r_sload"} <= readers
    assert "W.r_named_arg" not in readers and "W.r_comment" not in readers
    assert "W.r_local" not in readers            # its `total` is a local


def test_view_code_is_never_a_writer(tmp_path):
    """`pools[id].getSlot0()` hands the mapping to a library: a candidate
    writer, unless the caller or every library function of that name is
    view / pure (the compiler forbids a write there)."""
    _w(tmp_path, "P.sol", """
        library Pool {
            struct State { uint256 fee; }
            function getFee(State storage s) internal view returns (uint256) { return s.fee; }
            function setFee(State storage s, uint256 f) internal { s.fee = f; }
        }
        contract P {
            using Pool for Pool.State;
            mapping(bytes32 => Pool.State) internal pools;
            function readInView(bytes32 id) external view returns (uint256) { return pools[id].setFeeLike(); }
            function readViaViewLib(bytes32 id) external returns (uint256) { return pools[id].getFee(); }
            function writeViaLib(bytes32 id) external { pools[id].setFee(1); }
            function unknownLib(bytes32 id) external { pools[id].notInTheMap(); }
            function readThenWrite(bytes32 id) external { pools[id].getFee(); pools[id].setFee(2); }
        }
    """)
    assert _writers(tmp_path)["P.pools"] == {"P.writeViaLib": "AMBIGUOUS",
                                             "P.unknownLib": "AMBIGUOUS",
                                             "P.readThenWrite": "AMBIGUOUS"}


def test_write_to_a_base_contracts_variable_in_another_file(tmp_path):
    _w(tmp_path, "src/Base.sol", """
        pragma solidity ^0.8.20;
        contract Base {
            struct Pos { uint256 debt; }
            uint256 public totalShares;
            mapping(address => Pos) internal book;
            address internal admin;
            function _mint(uint256 n) internal { totalShares += n; }
            function _entry(address a) internal view returns (Pos storage) { return book[a]; }
        }
    """)
    _w(tmp_path, "src/Mid.sol", """
        pragma solidity ^0.8.20;
        import {Base} from "./Base.sol";
        abstract contract Mid is Base {
            uint256 internal midOnly;
        }
    """)
    _w(tmp_path, "src/Vault.sol", """
        pragma solidity ^0.8.20;
        import {Mid} from "./Mid.sol";
        contract Vault is Mid {
            function burn(uint256 n) external { totalShares -= n; }
            function setAdmin(address a) external { admin = a; }
            function touch() external { midOnly = 1; }
            function borrow(address a) external { _entry(a).debt += 1; }
            function viaMint() external { _mint(1); }
            function unknownName() external { notAStateVar = 1; }
        }
        contract Stranger {
            uint256 public totalShares;
            function set() external { totalShares = 1; }
        }
    """)
    got = _writers(tmp_path)
    assert got["Base.totalShares"] == {"Base._mint": "EXTRACTED", "Vault.burn": "EXTRACTED"}
    assert got["Base.admin"] == {"Vault.setAdmin": "EXTRACTED"}
    assert got["Mid.midOnly"] == {"Vault.touch": "EXTRACTED"}
    assert got["Base.book"] == {"Vault.borrow": "INFERRED"}
    # an unrelated contract's variable of the same name is its own
    assert got["Stranger.totalShares"] == {"Stranger.set": "EXTRACTED"}


def test_write_link_goes_away_when_the_inheritance_does(tmp_path):
    """Vault.sol is untouched; Mid.sol stops inheriting Base. The old link
    from Vault.burn to Base.totalShares must not survive the rebuild."""
    _w(tmp_path, "Base.sol", "contract Base { uint256 public totalShares; }\n")
    _w(tmp_path, "Mid.sol", 'import "./Base.sol";\nabstract contract Mid is Base {}\n')
    _w(tmp_path, "Vault.sol", 'import "./Mid.sol";\ncontract Vault is Mid {\n'
                              '    function burn(uint256 n) external { totalShares -= n; }\n}\n')
    assert _writers(tmp_path) == {"Base.totalShares": {"Vault.burn": "EXTRACTED"}}
    _w(tmp_path, "Mid.sol", "abstract contract Mid { uint256 internal totalShares; }\n")
    assert _writers(tmp_path) == {"Mid.totalShares": {"Vault.burn": "EXTRACTED"}}


def test_library_call_on_an_inherited_variable_keeps_its_link(tmp_path):
    """`vault` is declared in a base contract in another file and typed
    IVault; `vault.settleAll()` is a `using Lib for IVault` call. The call
    must stay linked to the library, and no `IVault.settleAll` slot invented."""
    _w(tmp_path, "IVault.sol", "interface IVault { function lock() external; }\n")
    _w(tmp_path, "Lib.sol", 'import "./IVault.sol";\nlibrary Lib {\n'
                            '    function settleAll(IVault v) internal { v.lock(); }\n}\n')
    _w(tmp_path, "Fees.sol", 'import "./IVault.sol";\nabstract contract Fees {\n'
                             '    struct Cfg { uint256 a; }\n    IVault public immutable vault;\n}\n')
    _w(tmp_path, "Pool.sol", 'import "./Fees.sol";\nimport "./Lib.sol";\n'
                             'contract Pool is Fees {\n    using Lib for IVault;\n'
                             '    function swap() external { vault.settleAll(); vault.lock(); }\n}\n')
    build(tmp_path, use_git=False)
    store = Store(tmp_path / ".engram" / "engram.db")
    try:
        out = {(r["relation"], r["dst"]) for r in store.conn.execute(
            "SELECT e.relation, d.key dst FROM edges e JOIN nodes s ON s.id=e.src "
            "JOIN nodes d ON d.id=e.dst WHERE s.key='Pool.sol::Pool.swap' "
            "AND e.relation IN ('calls','calls_slot')")}
        slots = {r[0] for r in store.conn.execute("SELECT name FROM nodes WHERE kind='slot'")}
    finally:
        store.close()
    assert ("calls", "Lib.sol::Lib.settleAll") in out
    assert "IVault.settleAll" not in slots
    assert ("calls_slot", "slot::IVault.sol::IVault.lock") in out       # the real method is typed


def test_writers_survive_a_relink_and_follow_an_edit(tmp_path):
    _w(tmp_path, "A.sol", """
        contract A {
            uint256 public total;
            function one() external { total = 1; }
            function two() external view returns (uint256) { return total; }
        }
    """)
    assert _writers(tmp_path)["A.total"] == {"A.one": "EXTRACTED"}
    assert _writers(tmp_path)["A.total"] == {"A.one": "EXTRACTED"}      # rebuild: same
    _w(tmp_path, "A.sol", """
        contract A {
            uint256 public total;
            function one() external view returns (uint256) { return total; }
            function two() external { total += 2; }
        }
    """)
    assert _writers(tmp_path)["A.total"] == {"A.two": "EXTRACTED"}


# -- found by a cold attack on 2026-11-14 ------------------------------------------------

FORMS = """\
pragma solidity ^0.8.20;
library PosLib {
    struct Pos { uint256 debt; uint256 coll; uint256[] hist; }
    function get(mapping(address => Pos) storage self, address a) internal view returns (Pos storage p) { p = self[a]; }
    function update(Pos storage self, uint256 x) internal { self.debt = x; }
    function peek(Pos storage self) internal view returns (uint256) { return self.debt; }
}
contract Base {
    using PosLib for PosLib.Pos;
    using PosLib for mapping(address => PosLib.Pos);
    uint256 public total;
    address public owner;
    uint256 internal a1;
    uint256 internal a2;
    uint256 internal leave;
    mapping(address => PosLib.Pos) internal positions;
    mapping(bytes32 => PosLib.Pos) internal pools;
    function(uint256) internal returns (uint256) handler;
}
contract C is Base {
    function _getPool(bytes32 id) internal view returns (PosLib.Pos storage) { return pools[id]; }
    function _two(address a) internal view returns (PosLib.Pos storage p, uint256 x) { p = positions[a]; x = 1; }
    function _upd(PosLib.Pos storage p, uint256 x) internal { p.debt = x; }
    function _id(uint256 x) internal returns (uint256) { return x; }

    function q_base(uint256 x) external { Base.total = x; }
    function q_retlib(bytes32 id) external { _getPool(id).update(5); }
    function q_getfield(address a) external { positions.get(a).debt = 1; }
    function q_getupdate(address a) external { positions.get(a).update(2); }
    function q_tupleptr(address a) external { (PosLib.Pos storage p, ) = _two(a); p.debt = 3; }
    function q_iftuple(bool c) external { if (c) (total, owner) = (1, msg.sender); }
    function q_elsetuple(bool c) external { if (c) a1 = 1; else (a1, a2) = (a2, a1); }
    function q_named(address a) external { _upd({p: positions[a], x: 4}); }
    function q_ternarg(address a, address b, bool f) external { _upd(f ? positions[a] : positions[b], 5); }
    function q_pushret(bytes32 id) external { _getPool(id).hist.push(1); }
    function q_fn() external { handler = _id; }
    function q_leave() external { leave = 1; }
    function q_delparen() external { delete (total); }
    function q_incparen() external { (total)++; }
    function q_late(uint256 x) external returns (uint256) { owner = msg.sender; { address owner = address(0); x = uint160(owner); } return x; }
    function q_inner(uint256 x) external { { uint256 total = x; x = total + 1; } a2 = x; }

    function q_passget(address a) external { _upd(positions.get(a), 7); }
    function q_afterblock(uint256 x) external { { uint256 total = x; x = total; } total = x; }

    function n_peek(address a) external returns (uint256) { return positions[a].peek(); }
    function n_notbase(uint256 x) external { Other.total = x; }
}
library Other { }
"""


def test_write_forms_a_cold_attack_found(tmp_path):
    _w(tmp_path, "F.sol", FORMS)
    got = _writers(tmp_path)

    def writers(var: str) -> set[str]:
        return {k.split(".")[-1] for k in got.get(f"Base.{var}", {})}
    assert writers("total") == {"q_base", "q_iftuple", "q_delparen", "q_incparen",
                                "q_afterblock"}
    assert writers("owner") == {"q_iftuple", "q_late"}
    assert writers("a1") == {"q_elsetuple"}
    assert writers("a2") == {"q_elsetuple", "q_inner"}
    assert writers("leave") == {"q_leave"}
    assert writers("handler") == {"q_fn"}
    assert writers("positions") == {"q_getfield", "q_getupdate", "q_tupleptr", "q_named",
                                    "q_ternarg", "q_passget"}
    assert writers("pools") == {"q_retlib", "q_pushret"}
    assert got["Base.positions"]["C.q_getfield"] == "INFERRED"
    assert got["Base.pools"]["C.q_pushret"] == "INFERRED"


def test_same_named_pure_function_does_not_hide_a_library_write(tmp_path):
    """`holders.add(x)` is an imported library call; the repo also has an
    unrelated pure `add(uint, uint)`. That one takes no storage: it says
    nothing about what `holders.add` can do."""
    _w(tmp_path, "Club.sol", """
        import {EnumerableSet} from "@openzeppelin/contracts/utils/structs/EnumerableSet.sol";
        library MathUtil { function add(uint256 a, uint256 b) internal pure returns (uint256) { return a + b; } }
        library Lens { function cross(mapping(int24 => uint256) storage t, int24 i) internal view returns (uint256) { return t[i]; } }
        contract Club {
            using EnumerableSet for EnumerableSet.AddressSet;
            EnumerableSet.AddressSet private holders;
            mapping(int24 => uint256) internal ticks;
            function join() external { holders.add(msg.sender); }
            function look(int24 i) external returns (uint256) { return Lens.cross(ticks, i); }
            function sum(uint256 a) external returns (uint256) { return MathUtil.add(a, 1); }
        }
    """)
    got = _writers(tmp_path)
    assert got["Club.holders"] == {"Club.join": "AMBIGUOUS"}
    assert "Club.ticks" not in got               # every `cross` that takes storage is view


def test_function_header_with_a_struct_literal_keeps_its_own_body(tmp_path):
    _w(tmp_path, "H.sol", """
        contract H {
            struct Cfg { uint256 fee; address to; }
            uint256 public total;
            uint256 public other;
            modifier chk(Cfg memory c) { require(c.fee < 10); _; }
            function withLit(uint256 x) external chk(Cfg({fee: 1, to: msg.sender})) { total = x; }
            function next(uint256 x) external { other = x; }
        }
    """)
    assert _writers(tmp_path) == {"H.total": {"H.withLit": "EXTRACTED"},
                                  "H.other": {"H.next": "EXTRACTED"}}


def test_inheritance_through_a_file_alias(tmp_path):
    """Two contracts are called Store. `import "./core/Store.sol" as St2`
    says which one W5 inherits: the write lands on that one."""
    _w(tmp_path, "core/Store.sol", "contract Store { uint256 public total; }\n")
    _w(tmp_path, "other/Store.sol", "contract Store { uint256 public total; }\n")
    _w(tmp_path, "W.sol", 'import "./core/Store.sol" as St2;\n'
                          "contract W5 is St2.Store { function w5() external { total = 5; } }\n")
    build(tmp_path, use_git=False)
    store = Store(tmp_path / ".engram" / "engram.db")
    try:
        written = [r[0] for r in store.conn.execute(
            "SELECT d.key FROM edges e JOIN nodes d ON d.id=e.dst WHERE e.relation='writes'")]
    finally:
        store.close()
    assert written == ["core/Store.sol::Store.total"]


def test_odd_declarations(tmp_path):
    _w(tmp_path, "D.sol", """
        type Id is bytes32;
        function eq(Id a, Id b) pure returns (bool) { return Id.unwrap(a) == Id.unwrap(b); }
        contract D {
            using {eq} for Id;
            Id private first;
            function (uint256) external returns (uint256) cb;
            uint256 internal last;
        }
    """)
    assert set(_state_vars(tmp_path)) == {"D.first", "D.cb", "D.last"}


def test_library_call_on_an_inherited_mapping_keeps_its_link(tmp_path):
    """`bal.credit(a, x)`: `bal` is a mapping declared in a base contract in
    another file. A mapping has no methods: this is the `using` library."""
    _w(tmp_path, "Lib.sol", "library Ledger { function credit(mapping(address => uint256) storage b, "
                            "address a, uint256 x) internal { b[a] += x; } }\n")
    _w(tmp_path, "Base.sol", "contract Base { mapping(address => uint256) internal bal; }\n")
    _w(tmp_path, "Token.sol", 'import "./Base.sol";\nimport "./Lib.sol";\n'
                              "contract Token is Base {\n"
                              "    using Ledger for mapping(address => uint256);\n"
                              "    function mint(address a, uint256 x) external { bal.credit(a, x); }\n}\n")
    build(tmp_path, use_git=False)
    store = Store(tmp_path / ".engram" / "engram.db")
    try:
        calls = {(r["relation"], r["dst"]) for r in store.conn.execute(
            "SELECT e.relation, d.key dst FROM edges e JOIN nodes s ON s.id=e.src "
            "JOIN nodes d ON d.id=e.dst WHERE s.key='Token.sol::Token.mint' "
            "AND e.relation IN ('calls','calls_slot')")}
        slots = [r[0] for r in store.conn.execute("SELECT name FROM nodes WHERE kind='slot'")]
    finally:
        store.close()
    assert ("calls", "Lib.sol::Ledger.credit") in calls
    assert slots == []
    assert _writers(tmp_path)["Base.bal"] == {"Token.mint": "AMBIGUOUS"}


# -- found by a second cold attack on 2026-11-16 -------------------------------------------

def test_modifier_without_parentheses_and_old_fallback(tmp_path):
    _w(tmp_path, "L.sol", """
        contract L {
            uint256 internal locked;
            uint256 public hits;
            mapping(address => mapping(uint256 => mapping(bytes32 => uint256))) internal deep;
            modifier lock {
                require(locked == 0);
                locked = 1;
                _;
                locked = 0;
            }
            function () external payable { hits += 1; }
            function nested(mapping(address => mapping(uint256 => mapping(bytes32 => uint256))) storage m) internal { m[msg.sender][1][0] = 2; }
            function viaNested() external lock { nested(deep); }
        }
    """)
    got = _writers(tmp_path)
    store = Store(tmp_path / ".engram" / "engram.db")
    try:
        assert store.conn.execute("SELECT kind FROM nodes WHERE key='L.sol::L.nested'"
                                  ).fetchone()["kind"] == "function"
    finally:
        store.close()
    assert got["L.locked"] == {"L.lock": "EXTRACTED"}
    assert got["L.hits"] == {"L.fallback": "EXTRACTED"}
    assert got["L.deep"] == {"L.viaNested": "AMBIGUOUS"}


def test_bytes_and_string_state_is_written_through_pointers_and_casts(tmp_path):
    _w(tmp_path, "B.sol", """
        library BytesLib { function append(bytes storage b, bytes1 v) internal { b.push(v); } }
        contract B {
            bytes internal data;
            string internal name;
            bytes32 internal fixed32;
            function ptr() external { bytes storage b = data; b.push(0x01); }
            function lib() external { BytesLib.append(data, 0x02); }
            function idx() external { data[0] = 0x03; }
            function str() external { bytes(name)[0] = "a"; }
            function value() external { keccak256(abi.encode(fixed32)); _see(fixed32); }
            function _see(bytes32) internal {}
        }
    """)
    got = _writers(tmp_path)
    assert got["B.data"] == {"B.ptr": "INFERRED", "B.lib": "AMBIGUOUS", "B.idx": "EXTRACTED"}
    assert got["B.name"] == {"B.str": "EXTRACTED"}
    assert "B.fixed32" not in got


def test_struct_type_stays_a_reference_type_when_a_contract_shares_its_name(tmp_path):
    """The Foundry template adds `contract Counter`. A struct called Counter
    in another file must keep its writers."""
    _w(tmp_path, "src/Nft.sol", """
        library Counters {
            struct Counter { uint256 v; }
            function increment(Counter storage c) internal { c.v += 1; }
        }
        contract Nft {
            using Counters for Counters.Counter;
            struct Position { uint256 debt; }
            Counters.Counter private _ids;
            mapping(uint256 => Position) internal pos;
            Position internal one;
            function mint() external { _ids.increment(); }
            function borrow() external { _bump(one); }
            function _bump(Position storage p) internal { p.debt += 1; }
        }
    """)
    before = _writers(tmp_path)
    assert before["Nft._ids"] == {"Nft.mint": "AMBIGUOUS"}
    assert before["Nft.one"] == {"Nft.borrow": "AMBIGUOUS"}
    _w(tmp_path, "test/Counter.sol", "enum Position { A, B }\n"
                                     "contract Counter { uint256 public number; }\n")
    after = _writers(tmp_path)
    assert after["Nft._ids"] == before["Nft._ids"] and after["Nft.one"] == before["Nft.one"]


def test_ambiguous_base_name_links_every_candidate(tmp_path):
    """Two contracts are called Base and the imports reach both. The write to
    the inherited `total` must not vanish: it is linked to each, as a guess."""
    _w(tmp_path, "src/Base.sol", "contract Base { uint256 public total; }\n")
    _w(tmp_path, "mocks/Base.sol", "contract Base { uint256 public total; }\n")
    _w(tmp_path, "src/Vault.sol", 'import "./Base.sol";\nimport "../mocks/Base.sol";\n'
                                  "contract Vault is Base { function drain() external { total = 0; } }\n")
    build(tmp_path, use_git=False)
    store = Store(tmp_path / ".engram" / "engram.db")
    try:
        rows = {(r["dst"], r["confidence"]) for r in store.conn.execute(
            "SELECT d.key dst, e.confidence FROM edges e JOIN nodes d ON d.id=e.dst "
            "WHERE e.relation='writes'")}
    finally:
        store.close()
    assert rows == {("src/Base.sol::Base.total", "AMBIGUOUS"),
                    ("mocks/Base.sol::Base.total", "AMBIGUOUS")}


def test_scopes_of_try_catch_and_loop_names_and_odd_variable_names(tmp_path):
    _w(tmp_path, "S.sol", """
        interface IFeed { function read() external returns (uint256); }
        contract S {
            uint256 public price;
            string public name;
            uint256 public i;
            address public from;
            uint256 public error;
            struct Pos { uint256 debt; }
            mapping(uint256 => Pos) internal positions;
            function tryShadow(IFeed f) external {
                try f.read() returns (uint256 price) { price; } catch Error(string memory name) { name; }
                price = 1;
                name = "x";
            }
            function loopShadow() external { for (uint256 i = 0; i < 2; i++) {} i = 7; }
            function odd(address a) external { from = a; error = 1; }
            function paren(uint256 k) external { _bump((positions[k])); }
            function _bump(Pos storage p) internal { p.debt += 1; }
        }
    """)
    got = _writers(tmp_path)
    assert got["S.price"] == {"S.tryShadow": "EXTRACTED"}
    assert got["S.name"] == {"S.tryShadow": "EXTRACTED"}
    assert got["S.i"] == {"S.loopShadow": "EXTRACTED"}
    assert got["S.from"] == {"S.odd": "EXTRACTED"} and got["S.error"] == {"S.odd": "EXTRACTED"}
    assert got["S.positions"] == {"S.paren": "AMBIGUOUS"}


# -- found by a fourth cold attack on 2026-11-17 -------------------------------------------

def test_function_types_and_yul_functions_are_not_declarations(tmp_path):
    """`function(uint256, uint256) view returns (uint256) op` in a parameter
    list and `function mix(x) -> value {` inside assembly declare nothing in
    the contract. They must not turn real functions and variables into junk."""
    _w(tmp_path, "V.sol", """
        contract Votes {
            uint256 public totalSupplyCheckpoint;
            uint256 public value;
            function _add(uint256 a, uint256 b) private pure returns (uint256) { return a + b; }
            function _push(
                function(uint256, uint256) view returns (uint256) op,
                uint256 delta
            ) private returns (uint256) {
                totalSupplyCheckpoint = op(totalSupplyCheckpoint, delta);
                return totalSupplyCheckpoint;
            }
            function mint(address to, uint256 amount) external { to; _push(_add, amount); }
            function yul(uint256 x) external {
                assembly {
                    function mix(a) -> value { value := add(a, 1) }
                    x := mix(x)
                }
                value = x;
            }
        }
    """)
    build(tmp_path, use_git=False)
    store = Store(tmp_path / ".engram" / "engram.db")
    try:
        kinds = {r["key"].split("::")[1]: r["kind"] for r in store.conn.execute(
            "SELECT key, kind FROM nodes WHERE kind NOT IN ('module', 'contract')")}
    finally:
        store.close()
    assert kinds == {"Votes.totalSupplyCheckpoint": "state_var", "Votes.value": "state_var",
                     "Votes._add": "function", "Votes._push": "function",
                     "Votes.mint": "function", "Votes.yul": "function"}
    got = _writers(tmp_path)
    assert got["Votes.totalSupplyCheckpoint"] == {"Votes._push": "EXTRACTED"}
    assert got["Votes.value"] == {"Votes.yul": "EXTRACTED"}


def test_tuple_pointers_scoped_names_and_nested_tuples(tmp_path):
    _w(tmp_path, "S.sol", """
        contract S {
            struct Pos { uint256 debt; }
            mapping(uint256 => Pos) internal positions;
            uint256 public total;
            uint256 public other;
            function tuplePtr() external {
                Pos storage p;
                Pos storage q;
                (p, q) = (positions[1], positions[2]);
                p.debt = 1;
                q.debt = 2;
            }
            function scopes(uint256 x) external {
                { uint256 positions = x; positions; }
                { uint256 total = x; total; }
                Pos storage p = positions[x];
                p.debt = 3;
            }
            function nested() external { uint256 x; ((total, other), x) = ((1, 2), 3); x; }
        }
    """)
    got = _writers(tmp_path)
    assert got["S.positions"] == {"S.tuplePtr": "INFERRED", "S.scopes": "INFERRED"}
    assert got["S.total"] == {"S.nested": "EXTRACTED"}
    assert got["S.other"] == {"S.nested": "EXTRACTED"}
