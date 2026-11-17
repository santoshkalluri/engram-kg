import json
import textwrap

from engram.extractors import solidity
from engram.pipeline import build
from engram.scan import scan
from engram.store import Store


CONTRACT = textwrap.dedent("""
    // SPDX-License-Identifier: MIT
    pragma solidity ^0.8.20;

    import "@openzeppelin/contracts/access/Ownable.sol";

    contract Vault is Ownable {
        uint256 public totalAssets;
        event Deposit(address indexed user, uint256 amount);

        modifier onlyPositive(uint256 amount) {
            require(amount > 0, "zero");
            _;
        }

        constructor(address owner) Ownable(owner) {}

        function deposit(uint256 amount) external payable onlyOwner onlyPositive(amount) {
            totalAssets += amount;
            emit Deposit(msg.sender, amount);
        }

        function sweep(address target, bytes calldata data) external onlyOwner {
            (bool ok,) = target.delegatecall(data);
            require(ok, "delegate failed");
        }

        fallback() external payable {}
        receive() external payable {}
    }
""")


def test_solidity_file_is_discovered_as_code(tmp_path):
    (tmp_path / "Vault.sol").write_text(CONTRACT)
    res = scan(tmp_path)
    assert [(f.rel, f.lang, f.kind) for f in res.files] == [
        ("Vault.sol", "solidity", "code")
    ]


def test_solidity_extractor_models_contract_surface():
    ex = solidity.extract("contracts/Vault.sol", CONTRACT)
    by_key = {n.key: n for n in ex.nodes}

    assert by_key["contracts/Vault.sol"].kind == "module"
    assert by_key["contracts/Vault.sol::Vault"].kind == "contract"
    assert by_key["contracts/Vault.sol::Vault.deposit"].kind == "function"
    assert by_key["contracts/Vault.sol::Vault.onlyPositive"].kind == "modifier"
    assert by_key["contracts/Vault.sol::Vault.Deposit"].kind == "event"
    assert by_key["contracts/Vault.sol::Vault.totalAssets"].kind == "state_var"
    assert by_key["contracts/Vault.sol::Vault.constructor"].kind == "constructor"
    assert by_key["contracts/Vault.sol::Vault.fallback"].kind == "fallback"
    assert by_key["contracts/Vault.sol::Vault.receive"].kind == "receive"

    deposit = by_key["contracts/Vault.sol::Vault.deposit"]
    meta = deposit.meta
    assert meta["visibility"] == "external"
    assert meta["mutability"] == "payable"
    assert meta["entrypoint"] == "external function"

    # modifier invocations are recorded for the linker, which resolves them
    # through the inheritance chain (a modifier may live in a base contract)
    guards = {(c.caller_key, c.name) for c in ex.raw_calls if c.guard}
    assert ("contracts/Vault.sol::Vault.deposit", "onlyOwner") in guards
    assert ("contracts/Vault.sol::Vault.deposit", "onlyPositive") in guards

    emits = {(e.src, e.dst) for e in ex.edges if e.relation == "emits"}
    assert ("contracts/Vault.sol::Vault.deposit",
            "contracts/Vault.sol::Vault.Deposit") in emits

    # a write is a reference the linker resolves: the variable may be declared
    # in a base contract in another file (tests/test_sol_state.py)
    writes = {(r.src_key, r.name, r.value) for r in ex.raw_refs if r.kind == "sol_state"}
    assert ("contracts/Vault.sol::Vault.deposit", "totalAssets", "direct") in writes

    assert any(c.name == "Ownable" and c.cls == "__inherits__"
               for c in ex.raw_calls)
    assert any(i.module == "@openzeppelin/contracts/access/Ownable.sol"
               for i in ex.raw_imports)


def test_solidity_pipeline_links_boundary_and_cautions(tmp_path):
    (tmp_path / "Vault.sol").write_text(CONTRACT)
    build(tmp_path, use_git=False)
    store = Store(tmp_path / ".engram" / "engram.db")

    vault = store.node_id("Vault.sol::Vault")
    ownable = store.node_id("ext::@openzeppelin/contracts/access/Ownable.sol")
    assert vault and ownable
    row = store.conn.execute(
        "SELECT relation, confidence FROM edges WHERE src=? AND dst=?",
        (store.node_id("Vault.sol"), ownable),
    ).fetchone()
    assert row and row["relation"] == "imports" and row["confidence"] == "EXTRACTED"

    sweep = store.node_id("Vault.sol::Vault.sweep")
    assert sweep
    cautions = [r["text"] for r in store.conn.execute(
        "SELECT text FROM chunks WHERE kind='caution' ORDER BY text")]
    assert any("DELEGATECALL" in c and "delegatecall" in c for c in cautions)

    meta = json.loads(store.conn.execute(
        "SELECT meta FROM nodes WHERE key='Vault.sol::Vault.deposit'"
    ).fetchone()["meta"])
    assert meta["entrypoint"] == "external function"
    store.close()


def test_guards_link_to_declared_or_placeholder_modifiers(tmp_path):
    from engram.pipeline import build
    from engram.store import Store
    (tmp_path / "contracts").mkdir()
    (tmp_path / "contracts/Vault.sol").write_text(CONTRACT)
    build(tmp_path, use_git=False)
    store = Store(tmp_path / ".engram" / "engram.db")
    guarded = {(r[0], r[1]) for r in store.conn.execute(
        "SELECT a.key, b.key FROM edges e JOIN nodes a ON e.src=a.id JOIN nodes b "
        "ON e.dst=b.id WHERE e.relation='guarded_by'")}
    # onlyPositive is declared here; onlyOwner comes from the (external)
    # OpenZeppelin Ownable, so it links to this file's placeholder
    assert ("contracts/Vault.sol::Vault.deposit", "contracts/Vault.sol::Vault.onlyPositive") in guarded
    assert ("contracts/Vault.sol::Vault.deposit", "contracts/Vault.sol::Vault.onlyOwner") in guarded
