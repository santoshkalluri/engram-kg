"""Solidity call resolution: inheritance chains, interface slots, libraries.

Audit pin (2026-09-30): cross-file inheritance never linked (contract kinds
were not treated as classes), and `IERC20(t).transfer(...)` was a bare-name
call that the linker dropped once more than four `transfer`s existed.
"""

import textwrap
from pathlib import Path

import pytest

from engram.graphops import Graph
from engram.impact import impact
from engram.pipeline import build
from engram.store import Store


def _slot(store, name):
    """Slot nodes are keyed by the RESOLVED contract (two IPools never merge);
    tests look them up by display name."""
    rows = store.conn.execute("SELECT key FROM nodes WHERE kind='slot' AND name=?",
                              (name,)).fetchall()
    assert len(rows) == 1, (name, [r[0] for r in rows])
    return rows[0][0]


def _w(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(textwrap.dedent(text))


@pytest.fixture
def sol(tmp_path: Path):
    _w(tmp_path, "src/IERC20.sol", """
        interface IERC20 {
            function transfer(address to, uint256 amt) external returns (bool);
        }
    """)
    _w(tmp_path, "src/Token.sol", """
        import "./IERC20.sol";
        contract Token is IERC20 {
            function transfer(address to, uint256 amt) external returns (bool) { return true; }
        }
        contract Other {
            function transfer(address to, uint256 amt) external returns (bool) { return false; }
        }
    """)
    _w(tmp_path, "src/Ownable.sol", """
        abstract contract Ownable {
            function _checkOwner() internal view { }
        }
    """)
    _w(tmp_path, "src/SafeLib.sol", """
        import "./IERC20.sol";
        library SafeLib {
            function safeTransfer(IERC20 t, address to, uint256 a) internal { t.transfer(to, a); }
        }
    """)
    _w(tmp_path, "src/Child.sol", """
        contract Child {
            constructor() { }
        }
    """)
    _w(tmp_path, "src/Vault.sol", """
        import "./Ownable.sol";
        import "./IERC20.sol";
        import "./SafeLib.sol";
        contract Vault is Ownable {
            using SafeLib for IERC20;
            IERC20 public token;
            function pay(address to) external {
                _checkOwner();
                IERC20(token).transfer(to, 1);
                token.transfer(to, 2);
                token.safeTransfer(to, 3);
                bytes memory x = abi.encode(to);
                (bool ok, ) = address(to).call(x);
                new Child();
            }
            function payRaw(address t) external {
                IERC20(t).transfer(msg.sender, 1);
            }
        }
    """)
    _w(tmp_path, "src/Codec.sol", """
        contract Codec {
            function encode(address a) external pure returns (bytes memory) { }
            function call(bytes memory b) external { }
        }
    """)
    build(tmp_path, use_git=False)
    store = Store(tmp_path / ".engram" / "engram.db")
    return store


def _rels(store, src, dst):
    return {r["relation"]: r["confidence"] for r in store.conn.execute(
        "SELECT e.relation, e.confidence FROM edges e JOIN nodes a ON e.src=a.id "
        "JOIN nodes b ON e.dst=b.id WHERE a.key=? AND b.key=?", (src, dst))}


def test_cross_file_inheritance_links(sol):
    assert "inherits" in _rels(sol, "src/Vault.sol::Vault", "src/Ownable.sol::Ownable")
    assert "inherits" in _rels(sol, "src/Token.sol::Token", "src/IERC20.sol::IERC20")


def test_internal_call_walks_inheritance_chain(sol):
    assert _rels(sol, "src/Vault.sol::Vault.pay",
                 "src/Ownable.sol::Ownable._checkOwner").get("calls") == "EXTRACTED"


def test_interface_calls_reach_implementations_only(sol):
    assert _rels(sol, "src/Vault.sol::Vault.pay", _slot(sol, "IERC20.transfer")).get(
        "calls_slot") == "EXTRACTED"
    assert "may_call" in _rels(sol, _slot(sol, "IERC20.transfer"), "src/Token.sol::Token.transfer")
    # Other.transfer has the same name but does not implement IERC20
    assert not _rels(sol, _slot(sol, "IERC20.transfer"), "src/Token.sol::Other.transfer")


def test_using_for_library_and_constructor_calls(sol):
    assert _rels(sol, "src/Vault.sol::Vault.pay",
                 "src/SafeLib.sol::SafeLib.safeTransfer").get("calls") == "EXTRACTED"
    assert "calls" in _rels(sol, "src/Vault.sol::Vault.pay", "src/Child.sol::Child.constructor")


def test_builtins_are_not_call_targets(sol):
    keys = {r["key"] for r in sol.conn.execute("SELECT key FROM nodes WHERE kind='slot'")}
    assert not any(k.startswith(("slot::abi.", "slot::address.")) for k in keys), keys
    # abi.encode / address(x).call are builtins, not Codec's same-named functions
    assert not _rels(sol, "src/Vault.sol::Vault.pay", "src/Codec.sol::Codec.encode")
    assert not _rels(sol, "src/Vault.sol::Vault.pay", "src/Codec.sol::Codec.call")


def test_interface_cast_alone_reaches_slot(sol):
    assert _rels(sol, "src/Vault.sol::Vault.payRaw", _slot(sol, "IERC20.transfer")).get(
        "calls_slot") == "EXTRACTED"


def test_impact_of_implementation_reaches_interface_callers(sol):
    out = impact(sol, Graph(sol), "src/Token.sol::Token.transfer")
    assert _slot(sol, "IERC20.transfer") in out and "src/Vault.sol::Vault.pay" in out, out
