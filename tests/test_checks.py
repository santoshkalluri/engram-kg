"""Check queue: one rule -> one check per caller / writer that could break it.

What must hold:
  * nothing that calls / writes the subject is left out of the list (direct
    callers, callers through an ops table, callback hand-outs, outside
    callers, writers through pointers and libraries, raw storage access)
  * a verdict cannot be given blind (not shown, no evidence, evidence that
    does not point into the checked function)
  * a verdict does not outlive the code it was about
  * a rule counts as validated only while EVERY check holds
"""

import json
import textwrap
from pathlib import Path

import pytest

from engram import ledger
from engram.mcp import McpServer
from engram.pipeline import build
from engram.project import checks
from engram.project.model import add_claim, retire_claim
from engram.project.refresh import refresh_model

RULE = "len is never larger than the size of dst"


def _w(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(textwrap.dedent(text).lstrip("\n"))


BUF_H = """
    #ifndef BUF_H
    #define BUF_H
    #include <stddef.h>
    struct buf_ops {
    	int (*fill)(char *dst, size_t len);
    	int (*flush)(void);
    };
    int buf_copy(char *dst, const char *src, size_t len);
    int buf_register(struct buf_ops *ops);
    #endif
"""
BUF_C = """
    #include <string.h>
    #include "buf.h"

    static struct buf_ops *active;

    int buf_copy(char *dst, const char *src, size_t len)
    {
    	memcpy(dst, src, len);
    	return 0;
    }

    int buf_register(struct buf_ops *ops)
    {
    	active = ops;
    	return 0;
    }

    int buf_dispatch(char *dst, size_t len)
    {
    	if (!active)
    		return -1;
    	return active->fill(dst, len);
    }

    static int never_called(int x)
    {
    	return x + 1;
    }
"""
A_C = """
    #include "../core/buf.h"

    static char small[16];

    static int a_fill(char *dst, size_t len)
    {
    	return buf_copy(dst, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", len);
    }

    static int a_flush(void)
    {
    	return 0;
    }

    static struct buf_ops a_ops = {
    	.fill = a_fill,
    	.flush = a_flush,
    };

    int a_init(void)
    {
    	return buf_register(&a_ops);
    }

    int a_read(const char *user, size_t n)
    {
    	if (n > sizeof(small))
    		return -1;
    	return buf_copy(small, user, n);
    }
"""
B_C = """
    #include "../core/buf.h"

    static char page[64];

    int b_read(const char *user, size_t n)
    {
    	return buf_copy(page, user, n);
    }

    int b_twice(const char *user, size_t n)
    {
    	buf_copy(page, user, 8);
    	return buf_copy(page, user, n);
    }
"""


@pytest.fixture
def crepo(tmp_path: Path):
    _w(tmp_path, "core/buf.h", BUF_H)
    _w(tmp_path, "core/buf.c", BUF_C)
    _w(tmp_path, "drv/a.c", A_C)
    _w(tmp_path, "drv/b.c", B_C)
    build(tmp_path, use_git=False)
    return tmp_path


def _db(root: Path) -> Path:
    return root / ".engram" / "engram.db"


def _by_site(rule: dict) -> dict[str, dict]:
    """Checks by the function they are in; `name#n` when a function has
    several call sites."""
    per_fn: dict[str, int] = {}
    for c in rule["checks"]:
        per_fn[c["site_in"] or ""] = per_fn.get(c["site_in"] or "", 0) + 1
    out = {}
    for c in rule["checks"]:
        if not c["site_in"] or c["site_kind"] in ("outside", "unlisted", "slot", "unmapped"):
            out[c["site_kind"]] = c
        elif per_fn[c["site_in"]] == 1:
            out[c["site_in"].split("::")[-1]] = c
        else:
            out[c["site_key"].split("::")[-1]] = c
    return out


def _line(root: Path, rel: str, needle: str, nth: int = 1) -> int:
    hits = [i for i, text in enumerate((root / rel).read_text().splitlines(), 1)
            if needle in text]
    return hits[nth - 1]


def _settle(root: Path, check: dict, verdict: str = "holds",
            note: str = "the length is bounded right here") -> dict:
    """Look at a check, then give a verdict citing the first line of the
    place that uses the subject."""
    card = checks.show_check(_db(root), check["id"])
    return checks.resolve_check(_db(root), check["id"], verdict, note,
                                [f"{card['site_file']}:{card['lines'][0]}"])


# -- the list is complete ------------------------------------------------------------

def test_assume_opens_one_check_per_call_site(crepo):
    rule = checks.declare(_db(crepo), "callers", "buf_copy", RULE)
    assert rule["about"] == "core/buf.c::buf_copy"          # the definition, not the prototype
    sites = _by_site(rule)
    # b_twice calls it twice with different arguments: two questions, not one
    assert set(sites) == {"a_fill", "a_read", "b_read", "b_twice#1", "b_twice#2"}
    assert all(c["status"] == "open" for c in sites.values())
    assert rule["state"] == "not validated" and rule["claim_status"] == "unsupported"
    first = _line(crepo, "drv/b.c", "buf_copy(page, user, 8)")
    second = _line(crepo, "drv/b.c", "buf_copy(page, user, n)", 2)
    assert (sites["b_twice#1"]["lines"], sites["b_twice#1"]["others"]) == ([first], [second])
    assert (sites["b_twice#2"]["lines"], sites["b_twice#2"]["others"]) == ([second], [first])
    assert sites["b_twice#2"]["site_in"] == "drv/b.c::b_twice"
    assert sites["a_read"]["site_file"] == "drv/a.c"
    assert sites["a_read"]["how"] == [{"relation": "calls", "confidence": "EXTRACTED",
                                       "via": None}]


def test_a_name_in_a_comment_or_string_is_not_a_call_site(tmp_path):
    _w(tmp_path, "c.c", """
        int sink(int v);
        int user(int v)
        {
        	/* sink(v) used to be called twice here */
        	const char *msg = "sink(v) failed";   // sink(0)
        	(void)msg;
        	return sink(v);
        }
    """)
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "sink", "v is never negative here")
    assert [c["lines"] for c in rule["checks"]] == [[_line(tmp_path, "c.c", "return sink(v);")]]


def test_caller_through_an_ops_table_is_listed(crepo):
    """a_fill is never called by name: buf_dispatch runs it through buf_ops.fill."""
    sites = _by_site(checks.declare(_db(crepo), "callers", "a_fill", RULE))
    # the code that calls through the slot, and the table line that stores it
    assert set(sites) == {"buf_dispatch", "a_ops"}
    assert sites["a_ops"]["lines"] == [_line(crepo, "drv/a.c", ".fill = a_fill,")]
    assert sites["buf_dispatch"]["how"][0]["relation"] == "calls_slot"
    assert sites["buf_dispatch"]["how"][0]["via"] == "buf_ops.fill"
    assert sites["buf_dispatch"]["lines"] == [_line(crepo, "core/buf.c", "active->fill")]


def test_no_caller_is_a_question_not_a_pass(crepo):
    rule = checks.declare(_db(crepo), "callers", "never_called",
                          "x is small enough that x + 1 cannot overflow")
    assert [c["site_kind"] for c in rule["checks"]] == ["unlisted"]
    assert rule["state"] == "not validated"


def test_callback_hand_out_and_slot_without_caller(tmp_path):
    _w(tmp_path, "t.c", """
        struct ops { int (*run)(int v); };
        void later(int (*cb)(int), int v);
        static int on_event(int v) { return v * 2; }
        static int on_run(int v) { return v + 1; }
        static struct ops table = { .run = on_run };
        void setup(void)
        {
        	later(on_event, 3);
        }
    """)
    build(tmp_path, use_git=False)
    cb = _by_site(checks.declare(_db(tmp_path), "callers", "on_event", "v is never negative"))
    assert set(cb) == {"setup"}
    assert {h["relation"] for h in cb["setup"]["how"]} == {"registers"}
    assert "hands out on_event" in cb["setup"]["question"]
    # in an ops table that nothing in the map calls through: still a check
    slot = checks.declare(_db(tmp_path), "callers", "on_run", "v is never negative")
    kinds = {c["site_kind"] for c in slot["checks"]}
    assert "slot" in kinds or "caller" in kinds
    assert slot["checks"] and slot["state"] == "not validated"


def test_callers_through_a_macro_and_a_prototype_are_listed(tmp_path):
    _w(tmp_path, "m.h", """
        void *raw_alloc(unsigned long n);
        #define alloc_two(n) raw_alloc((n) * 2)
    """)
    _w(tmp_path, "m.c", """
        #include "m.h"
        void *raw_alloc(unsigned long n) { return (void *)n; }
        void *direct(unsigned long n) { return raw_alloc(n); }
        void *wrapped(unsigned long n) { return alloc_two(n); }
    """)
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "raw_alloc", "n is never zero here")
    assert rule["about"] == "m.c::raw_alloc"
    sites = _by_site(rule)
    assert {"direct", "wrapped"} <= set(sites)
    # the line that spells the macro, not the top of the function
    assert sites["wrapped"]["lines"] == [_line(tmp_path, "m.c", "alloc_two(n)")]


def test_call_under_another_name_keeps_its_line(tmp_path):
    """`from lib import clamp as c`: the caller never spells `clamp`. The
    check still points at the calling line the map recorded."""
    _w(tmp_path, "lib.py", "def clamp(v):\n    return v\n")
    _w(tmp_path, "app.py", "from lib import clamp as c\n\n\ndef run(v):\n"
                           "    v = v + 1\n    v = v * 2\n    return c(v)\n")
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "clamp", "v is never negative here")
    sites = _by_site(rule)
    assert set(sites) == {"run"}
    assert sites["run"]["lines"] == [_line(tmp_path, "app.py", "return c(v)")]


def test_name_matched_language_adds_the_search_by_text_check(tmp_path):
    _w(tmp_path, "lib.go", """
        package lib

        func clamp(v int) int { return v }

        func use(v int) int { return clamp(v) }
    """)
    build(tmp_path, use_git=False)
    import sqlite3
    con = sqlite3.connect(_db(tmp_path))
    fidelity = json.loads(con.execute(
        "SELECT value FROM meta WHERE key='fidelity'").fetchone()[0])
    con.close()
    rule = checks.declare(_db(tmp_path), "callers", "clamp", "v is never negative here")
    kinds = [c["site_kind"] for c in rule["checks"]]
    assert fidelity["go"] not in ("ast", "dedicated")
    assert sorted(kinds) == ["caller", "unlisted"]
    assert "matched by name only" in next(
        c["question"] for c in rule["checks"] if c["site_kind"] == "unlisted")


VAULT = """
    pragma solidity ^0.8.20;
    library Book { function bump(mapping(address => uint256) storage b, address a) internal { b[a] += 1; } }
    contract Base {
        uint256 public totalShares;
        address public owner;
        uint256 public constant FEE = 3;
        uint256 public immutable start;
        constructor() { start = block.timestamp; }
        function _mint(uint256 n) internal { totalShares += n; }
    }
    contract Vault is Base {
        using Book for mapping(address => uint256);
        mapping(address => uint256) public balances;
        function deposit() external payable {
            balances[msg.sender] += msg.value;
            _mint(msg.value);
        }
        function withdraw(uint256 a) external {
            (bool ok,) = msg.sender.call{value: a}("");
            require(ok);
            balances[msg.sender] -= a;
        }
        function gift(address a) external { balances.bump(a); }
        function burn(uint256 n) external { totalShares -= n; }
        function upgrade(address impl, bytes calldata data) external {
            (bool ok,) = impl.delegatecall(data);
            require(ok);
        }
        function shares() external view returns (uint256) { return totalShares; }
        function setOwner(address o) external { owner = o; }
    }
"""


@pytest.fixture
def solrepo(tmp_path: Path):
    _w(tmp_path, "Vault.sol", VAULT)
    build(tmp_path, use_git=False)
    return tmp_path


def test_invariant_opens_one_check_per_writer_of_any_named_variable(solrepo):
    rule = checks.declare(_db(solrepo), "writers", ["totalShares", "balances"],
                          "totalShares equals the sum of all balances")
    sites = _by_site(rule)
    # writers of totalShares AND of balances; the delegatecall; what the map cannot list
    assert set(sites) == {"Base._mint", "Vault.burn", "Vault.deposit", "Vault.withdraw",
                          "Vault.gift", "Vault.upgrade", "unlisted"}
    assert sites["Vault.upgrade"]["site_kind"] == "raw"
    assert sites["Vault.gift"]["how"][0]["confidence"] == "AMBIGUOUS"     # via the library
    assert sites["Vault.withdraw"]["how"] == [{"relation": "writes",
                                               "confidence": "EXTRACTED", "via": "balances"}]
    assert "Vault.shares" not in sites and "Vault.setOwner" not in sites
    # only one of the two named: the writers of the other are NOT asked
    one = _by_site(checks.declare(_db(solrepo), "writers", "totalShares",
                                  "totalShares never exceeds the ether held"))
    assert set(one) == {"Base._mint", "Vault.burn", "Vault.upgrade", "unlisted"}


def test_raw_storage_in_a_comment_is_not_a_writer(tmp_path):
    _w(tmp_path, "C.sol", """
        contract C {
            uint256 public total;
            function set(uint256 v) external { total = v; }
            function quiet() external returns (uint256) {
                // delegatecall(x) was removed here; sstore(0, 1) too
                return 1; /* tstore(0, 1) */
            }
            function loud(address t) external { assembly { sstore(0, t) } }
        }
    """)
    build(tmp_path, use_git=False)
    sites = _by_site(checks.declare(_db(tmp_path), "writers", "total", "total never goes down"))
    assert set(sites) == {"C.set", "C.loud", "unlisted"}
    assert sites["C.loud"]["site_kind"] == "raw"


def test_invariant_subject_must_be_a_writable_state_variable(solrepo):
    with pytest.raises(ValueError, match="constant"):
        checks.declare(_db(solrepo), "writers", "FEE", "FEE is always three percent")
    with pytest.raises(ValueError, match="not a Solidity state variable"):
        checks.declare(_db(solrepo), "writers", "burn", "burn is always safe to call")
    with pytest.raises(ValueError, match="not a name in the map"):
        checks.declare(_db(solrepo), "writers", "nothingLikeThis", "it stays zero forever")
    imm = _by_site(checks.declare(_db(solrepo), "writers", "start", "start is set only once"))
    assert set(imm) == {"Base.constructor"}       # no storage slot: nothing else can write it


def test_assume_on_external_function_asks_about_outside_callers(solrepo):
    rule = checks.declare(_db(solrepo), "callers", "Vault.burn", "n is at most totalShares")
    assert [c["site_kind"] for c in rule["checks"]] == ["outside"]
    assert "outside caller" in rule["checks"][0]["question"]


def test_subject_errors_and_idempotent_declare(crepo):
    with pytest.raises(ValueError, match="not a name in the map"):
        checks.declare(_db(crepo), "callers", "no_such_fn", RULE)
    with pytest.raises(ValueError, match="sentence"):
        checks.declare(_db(crepo), "callers", "buf_copy", "ok")
    with pytest.raises(ValueError, match="one function"):
        checks.declare(_db(crepo), "callers", ["buf_copy", "a_fill"], RULE)
    first = checks.declare(_db(crepo), "callers", "buf_copy", RULE)
    again = checks.declare(_db(crepo), "callers", "core/buf.h::buf_copy", RULE)
    assert again["claim_id"] == first["claim_id"] and again["already_declared"]
    assert [c["id"] for c in again["checks"]] == [c["id"] for c in first["checks"]]


def test_ambiguous_name_is_refused_with_the_candidates(tmp_path):
    _w(tmp_path, "x.c", "static int helper(int a) { return a; }\nint x(void) { return helper(1); }\n")
    _w(tmp_path, "y.c", "static int helper(int a) { return -a; }\nint y(void) { return helper(2); }\n")
    build(tmp_path, use_git=False)
    with pytest.raises(ValueError) as err:
        checks.declare(_db(tmp_path), "callers", "helper", "a is never zero here")
    assert "x.c::helper" in str(err.value) and "y.c::helper" in str(err.value)
    rule = checks.declare(_db(tmp_path), "callers", "y.c::helper", "a is never zero here")
    assert set(_by_site(rule)) == {"y"}


# -- no blind verdicts ---------------------------------------------------------------

def test_verdict_needs_the_check_to_have_been_shown(crepo):
    sites = _by_site(checks.declare(_db(crepo), "callers", "buf_copy", RULE))
    line = _line(crepo, "drv/a.c", "if (n > sizeof(small))")
    with pytest.raises(ValueError, match="look at it first"):
        checks.resolve_check(_db(crepo), sites["a_read"]["id"], "holds",
                             "n is checked against small", [f"drv/a.c:{line}"])
    card = checks.show_check(_db(crepo), sites["a_read"]["id"])
    assert "buf_copy(small, user, n)" in card["source"]
    done = checks.resolve_check(_db(crepo), sites["a_read"]["id"], "holds",
                                "n is checked against small", [f"drv/a.c:{line}"])
    assert done["status"] == "holds"


def test_verdict_needs_a_note_and_evidence_inside_the_checked_function(crepo):
    sites = _by_site(checks.declare(_db(crepo), "callers", "buf_copy", RULE))
    cid = sites["b_read"]["id"]
    checks.show_check(_db(crepo), cid)
    inside = f"drv/b.c:{_line(crepo, 'drv/b.c', 'buf_copy(page, user, n)')}"
    elsewhere = f"drv/a.c:{_line(crepo, 'drv/a.c', 'if (n > sizeof(small))')}"
    with pytest.raises(ValueError, match="needs a note"):
        checks.resolve_check(_db(crepo), cid, "holds", "ok", [inside])
    with pytest.raises(ValueError, match="needs --evidence"):
        checks.resolve_check(_db(crepo), cid, "holds", "n is bounded by the caller", [])
    with pytest.raises(ValueError, match="needs --evidence"):
        checks.resolve_check(_db(crepo), cid, "violated", "n is not bounded at all", [])
    with pytest.raises(ValueError, match="inside it"):
        checks.resolve_check(_db(crepo), cid, "holds", "n is bounded in a_read", [elsewhere])
    with pytest.raises(ValueError, match="outside the file"):
        checks.resolve_check(_db(crepo), cid, "holds", "n is bounded somewhere", ["drv/b.c:999"])
    # the right FILE is not enough: b_twice's lines say nothing about b_read
    neighbour = f"drv/b.c:{_line(crepo, 'drv/b.c', 'buf_copy(page, user, 8)')}"
    with pytest.raises(ValueError, match="inside it"):
        checks.resolve_check(_db(crepo), cid, "holds", "n is bounded in b_twice", [neighbour])
    with pytest.raises(ValueError, match="verdict must be"):
        checks.resolve_check(_db(crepo), cid, "fine", "n is bounded somewhere", [inside])
    assert _by_site(checks.rule(_db(crepo), sites["b_read"]["claim_id"]))["b_read"]["status"] == "open"
    # a proof elsewhere is welcome next to a line of the place itself
    done = checks.resolve_check(_db(crepo), cid, "violated",
                                "n comes straight from the caller, page is 64 bytes",
                                [elsewhere, inside])
    assert done["status"] == "violated" and len(done["evidence"]) == 2


def test_unclear_needs_no_evidence_but_stays_in_the_queue_last(crepo):
    rule = checks.declare(_db(crepo), "callers", "buf_copy", RULE)
    first = checks.next_check(_db(crepo))
    checks.resolve_check(_db(crepo), first["id"], "unclear",
                         "cannot tell where dst comes from without the dispatcher")
    seen = []
    for _ in range(4):
        card = checks.next_check(_db(crepo))
        assert card["status"] == "open" and card["id"] != first["id"]
        seen.append(card["id"])
        _settle(crepo, card)
    assert len(set(seen)) == 4
    last = checks.next_check(_db(crepo))
    assert last["id"] == first["id"] and last["status"] == "unclear"
    assert checks.rule(_db(crepo), rule["claim_id"])["state"] == "not validated"


def test_rule_is_validated_only_when_every_check_holds(crepo):
    rule = checks.declare(_db(crepo), "callers", "buf_copy", RULE)
    sites = _by_site(rule)
    for name in ("a_fill", "a_read", "b_read", "b_twice#1"):
        _settle(crepo, sites[name])
    mid = checks.rule(_db(crepo), rule["claim_id"])
    assert mid["state"] == "not validated" and mid["claim_status"] == "unsupported"
    _settle(crepo, sites["b_twice#2"])                       # the LAST call site
    done = checks.rule(_db(crepo), rule["claim_id"])
    assert done["state"] == "validated" and done["claim_status"] == "active"
    assert checks.next_check(_db(crepo))["status"] == "empty"
    # one verdict flips: the rule is not validated any more
    _settle(crepo, sites["b_read"], "violated", "n is never compared to page")
    flipped = checks.rule(_db(crepo), rule["claim_id"])
    assert flipped["state"] == "violated" and flipped["claim_status"] == "unsupported"


def test_violated_opens_a_hypothesis_linked_to_the_rule(crepo):
    rule = checks.declare(_db(crepo), "callers", "buf_copy", RULE)
    done = _settle(crepo, _by_site(rule)["b_read"], "violated",
                   "n is passed through unchecked, page is 64 bytes")
    con = ledger.open_ledger(_db(crepo))
    gap = con.execute("SELECT * FROM model_gaps WHERE id=?", (done["gap_id"],)).fetchone()
    links = {(r["claim_id"], r["dependency"]) for r in con.execute(
        "SELECT claim_id, dependency FROM model_gap_links WHERE gap_id=? "
        "AND claim_id IS NOT NULL", (done["gap_id"],))}
    con.close()
    assert gap["status"] == "open" and gap["kind"] == "conflict"
    assert gap["about"] == "drv/b.c::b_read" and RULE in gap["question"]
    assert links == {(rule["claim_id"], "contradicts")}
    # saying it again does not pile up hypotheses
    again = _settle(crepo, _by_site(rule)["b_read"], "violated",
                    "n is passed through unchecked, page is 64 bytes")
    assert again["gap_id"] == done["gap_id"]


def test_next_puts_the_code_in_front_of_the_agent_and_records_it(crepo):
    checks.declare(_db(crepo), "callers", "buf_copy", RULE)
    card = checks.next_check(_db(crepo), session="s1")
    text = checks.render_card(card)
    assert card["site_in"] in text and RULE in text and "VERDICT" in text
    assert f">{card['lines'][0]:6d}  " in text
    con = ledger.open_ledger(_db(crepo))
    rows = con.execute("SELECT file, line_start, line_end, via, session FROM seen").fetchall()
    con.close()
    assert [(r["file"], r["line_start"], r["line_end"], r["via"], r["session"]) for r in rows] \
        == [(card["site_file"], card["site_start"], card["site_end"], "check", "s1")]


def test_next_filters_by_rule_and_scope(crepo):
    one = checks.declare(_db(crepo), "callers", "buf_copy", RULE)
    two = checks.declare(_db(crepo), "callers", "a_fill", RULE)
    assert checks.next_check(_db(crepo), rule_id=two["claim_id"])["site_in"] == "core/buf.c::buf_dispatch"
    assert checks.next_check(_db(crepo), scope="drv/b.c")["site_file"] == "drv/b.c"
    empty = checks.next_check(_db(crepo), rule_id=one["claim_id"], scope="core/")
    assert empty["status"] == "empty" and empty["remaining_elsewhere"] == 7


def test_long_function_shows_windows_and_says_what_is_hidden(tmp_path):
    filler = "\n".join(f"\tx += {i};" for i in range(400))
    _w(tmp_path, "big.c", "int sink(int v) { return v; }\n"
       f"int big(int x)\n{{\n{filler}\n\tx = sink(x);\n{filler}\n\treturn x;\n}}\n")
    build(tmp_path, use_git=False)
    checks.declare(_db(tmp_path), "callers", "sink", "v is never negative here")
    card = checks.next_check(_db(tmp_path))
    call = _line(tmp_path, "big.c", "x = sink(x);")
    assert card["lines"] == [call]
    assert f">{call:6d}  " in card["source"] and "not shown" in card["source"]
    assert len(card["source"].splitlines()) < 60


# -- a verdict does not outlive its code ----------------------------------------------

def _validated(root: Path) -> dict:
    rule = checks.declare(_db(root), "callers", "buf_copy", RULE)
    for check in rule["checks"]:
        _settle(root, check)
    assert checks.rule(_db(root), rule["claim_id"])["state"] == "validated"
    return rule


def test_changing_the_checked_function_reopens_only_that_check(crepo):
    rule = _validated(crepo)
    text = (crepo / "drv/a.c").read_text()
    (crepo / "drv/a.c").write_text(text.replace("if (n > sizeof(small))", "if (n > 4096)"))
    build(crepo, use_git=False)
    sites = _by_site(checks.status(_db(crepo), rule["claim_id"])["rules"][0])
    assert sites["a_read"]["status"] == "open"
    assert "the code this verdict was about changed" in sites["a_read"]["reopened"]
    assert {n: sites[n]["status"] for n in ("a_fill", "b_read", "b_twice#1", "b_twice#2")} == {
        "a_fill": "holds", "b_read": "holds", "b_twice#1": "holds", "b_twice#2": "holds"}
    after = checks.rule(_db(crepo), rule["claim_id"])
    assert after["state"] == "not validated" and after["claim_status"] == "unsupported"
    # and the old "shown" does not count for the new code
    with pytest.raises(ValueError, match="look at it first"):
        checks.resolve_check(_db(crepo), sites["a_read"]["id"], "holds",
                             "still bounded I think",
                             [f"drv/a.c:{_line(crepo, 'drv/a.c', 'buf_copy(small')}"])


def test_a_reopened_check_is_served_before_the_untouched_ones(crepo):
    rule = checks.declare(_db(crepo), "callers", "buf_copy", RULE)
    _settle(crepo, _by_site(rule)["b_twice#2"])
    text = (crepo / "drv/b.c").read_text()
    (crepo / "drv/b.c").write_text(text.replace("buf_copy(page, user, 8);",
                                                "buf_copy(page, user, 80);"))
    build(crepo, use_git=False)
    card = checks.next_check(_db(crepo))
    assert card["site_key"] == "drv/b.c::b_twice#2" and "OPEN AGAIN" in checks.render_card(card)


def test_changing_code_cited_from_elsewhere_voids_the_verdict(crepo):
    """b_read "holds because a_read bounds n": when a_read changes, b_read's
    own code did not, but the verdict rests on lines that are gone."""
    rule = checks.declare(_db(crepo), "callers", "buf_copy", RULE)
    b_read = _by_site(rule)["b_read"]
    checks.show_check(_db(crepo), b_read["id"])
    checks.resolve_check(
        _db(crepo), b_read["id"], "holds", "n is bounded before it gets here",
        [f"drv/b.c:{b_read['lines'][0]}",
         f"drv/a.c:{_line(crepo, 'drv/a.c', 'if (n > sizeof(small))')}"])
    # cited lines only MOVE: verdict kept
    text = (crepo / "drv/a.c").read_text()
    (crepo / "drv/a.c").write_text(text.replace("static char small[16];",
                                                "static char small[16];\nstatic int pad;"))
    build(crepo, use_git=False)
    assert _by_site(checks.status(_db(crepo))["rules"][0])["b_read"]["status"] == "holds"
    # cited lines CHANGE: verdict void
    text = (crepo / "drv/a.c").read_text()
    (crepo / "drv/a.c").write_text(text.replace("if (n > sizeof(small))", "if (n > 4096)"))
    build(crepo, use_git=False)
    after = _by_site(checks.status(_db(crepo))["rules"][0])["b_read"]
    assert after["status"] == "open" and "lines cited" in after["reopened"]


def test_moving_a_function_without_changing_it_keeps_the_verdict(crepo):
    rule = _validated(crepo)
    text = (crepo / "drv/b.c").read_text()
    (crepo / "drv/b.c").write_text(text.replace(
        "static char page[64];", "static char page[64];\n\n/* moved down */\n\n\n"))
    build(crepo, use_git=False)
    after = checks.status(_db(crepo), rule["claim_id"])["rules"][0]
    assert after["state"] == "validated"
    assert _by_site(after)["b_read"]["site_start"] == _line(crepo, "drv/b.c", "int b_read")


def test_a_new_caller_gets_a_check_and_unvalidates_the_rule(crepo):
    rule = _validated(crepo)
    with open(crepo / "drv/b.c", "a") as fh:
        fh.write("\nint b_new(const char *user, size_t n)\n{\n\treturn buf_copy(page, user, n * 2);\n}\n")
    build(crepo, use_git=False)
    data = checks.status(_db(crepo), rule["claim_id"])
    after = data["rules"][0]
    assert data["sync"]["added"] == 1
    assert _by_site(after)["b_new"]["status"] == "open"
    assert after["state"] == "not validated" and after["claim_status"] == "unsupported"
    assert checks.next_check(_db(crepo))["site_in"] == "drv/b.c::b_new"


def test_a_removed_caller_is_marked_gone_and_does_not_block(crepo):
    rule = checks.declare(_db(crepo), "callers", "buf_copy", RULE)
    sites = _by_site(rule)
    for name in ("a_fill", "a_read", "b_read"):
        _settle(crepo, sites[name])
    text = (crepo / "drv/b.c").read_text()
    (crepo / "drv/b.c").write_text(text[:text.index("int b_twice")])
    build(crepo, use_git=False)
    after = checks.status(_db(crepo), rule["claim_id"])["rules"][0]
    assert {c["status"] for c in after["checks"]
            if c["site_in"] == "drv/b.c::b_twice"} == {"gone"}
    assert after["state"] == "validated" and after["counts"]["gone"] == 2
    assert after["claim_status"] == "active"
    with pytest.raises(ValueError, match="nothing to judge"):
        checks.resolve_check(_db(crepo), sites["b_twice#1"]["id"], "holds",
                             "it was fine before", ["drv/b.c:5"])


def test_changing_the_subject_reopens_every_check(crepo):
    rule = _validated(crepo)
    text = (crepo / "core/buf.c").read_text()
    (crepo / "core/buf.c").write_text(text.replace("memcpy(dst, src, len);",
                                                   "memcpy(dst, src, len + 1);"))
    build(crepo, use_git=False)
    after = checks.status(_db(crepo), rule["claim_id"])["rules"][0]
    assert {c["status"] for c in after["checks"]} == {"open"}
    assert all("what the rule is about" in c["reopened"] for c in after["checks"])


def test_edit_without_rebuild_blocks_verdicts_and_judges_nothing(crepo):
    rule = checks.declare(_db(crepo), "callers", "buf_copy", RULE)
    sites = _by_site(rule)
    _settle(crepo, sites["a_read"])
    checks.show_check(_db(crepo), sites["a_fill"]["id"])
    text = (crepo / "drv/a.c").read_text()
    (crepo / "drv/a.c").write_text("/* new first line */\n" + text)
    data = checks.status(_db(crepo), rule["claim_id"])
    assert data["sync"]["stale_files"] == ["drv/a.c"]
    assert "MAP OUT OF DATE" in checks.render_status(data)
    assert _by_site(data["rules"][0])["a_read"]["status"] == "holds"     # not judged
    with pytest.raises(ValueError, match="engram build"):
        checks.resolve_check(_db(crepo), sites["a_fill"]["id"], "holds",
                             "the literal is short", ["drv/a.c:8"])
    with pytest.raises(ValueError, match="engram build"):
        checks.declare(_db(crepo), "callers", "a_flush", "it is never run twice")
    build(crepo, use_git=False)                  # only shifted by one line: verdict kept
    assert _by_site(checks.status(_db(crepo))["rules"][0])["a_read"]["status"] == "holds"


def test_subject_removed_from_the_code_voids_the_verdicts(crepo):
    rule = _validated(crepo)
    for rel in ("drv/a.c", "drv/b.c", "core/buf.c", "core/buf.h"):
        text = (crepo / rel).read_text()
        (crepo / rel).write_text(text.replace("buf_copy", "buf_move"))
    build(crepo, use_git=False)
    data = checks.status(_db(crepo), rule["claim_id"])
    assert data["sync"]["missing_subjects"] == ["core/buf.c::buf_copy"]
    assert data["rules"][0]["state"] == "not validated"
    assert "SUBJECT GONE" in checks.render_status(data)


# -- living next to the rest of the model ----------------------------------------------

def test_model_refresh_keeps_checked_rules_and_syncs_them(crepo):
    rule = _validated(crepo)
    plain = add_claim(_db(crepo), "assumption", "buf_register", "ops is never NULL", [])
    assert plain["status"] == "unsupported" and "gap_id" in plain       # old flow untouched
    stats = refresh_model(_db(crepo))
    assert stats["reopened_checks"] == 0
    assert checks.rule(_db(crepo), rule["claim_id"])["claim_status"] == "active"
    text = (crepo / "drv/a.c").read_text()
    (crepo / "drv/a.c").write_text(text.replace("if (n > sizeof(small))", "if (n > 4096)"))
    build(crepo, use_git=False)
    stats = refresh_model(_db(crepo))
    assert stats["reopened_checks"] == 1
    assert checks.rule(_db(crepo), rule["claim_id"])["claim_status"] == "unsupported"


def test_retired_rule_leaves_the_queue(crepo):
    rule = checks.declare(_db(crepo), "callers", "buf_copy", RULE)
    retire_claim(_db(crepo), rule["claim_id"], "the rule was stated wrongly")
    assert checks.next_check(_db(crepo))["status"] == "empty"
    assert checks.open_count(_db(crepo)) == 0
    data = checks.status(_db(crepo))
    assert data["rules"][0]["state"] == "retired" and data["counts"]["open"] == 0
    check = rule["checks"][0]
    checks.show_check(_db(crepo), check["id"])
    with pytest.raises(ValueError, match="retired"):
        checks.resolve_check(_db(crepo), check["id"], "holds", "bounded right here",
                             [f"{check['site_file']}:{check['lines'][0]}"])
    again = checks.declare(_db(crepo), "callers", "buf_copy", RULE)      # a fresh rule
    assert again["claim_id"] != rule["claim_id"] and not again["already_declared"]


def test_two_agents_share_one_queue(crepo):
    rule = checks.declare(_db(crepo), "callers", "buf_copy", RULE)
    a = checks.next_check(_db(crepo), session="a")
    _settle(crepo, a)
    b = checks.next_check(_db(crepo), session="b")
    assert b["id"] != a["id"]
    assert checks.rule(_db(crepo), rule["claim_id"])["counts"]["holds"] == 1


# -- interfaces ------------------------------------------------------------------------

def test_cli_round_trip(crepo, capsys, monkeypatch):
    from engram.cli import main
    monkeypatch.chdir(crepo)
    assert main(["check", "assume", "--about", "buf_copy", "--text", RULE]) == 0
    assert "5 open" in capsys.readouterr().out
    assert main(["check", "next", "--json"]) == 0
    card = json.loads(capsys.readouterr().out)
    line = card["lines"][0]
    assert main(["check", "resolve", card["id"], "--verdict", "holds", "--note",
                 "the length is bounded here", "--evidence",
                 f"{card['site_file']}:{line}"]) == 0
    assert "-> holds" in capsys.readouterr().out
    assert main(["check", "resolve", card["id"], "--verdict", "holds", "--note",
                 "the length is bounded here"]) == 1
    assert "needs --evidence" in capsys.readouterr().err
    assert main(["check", "list", "--status", "open"]) == 0
    out = capsys.readouterr().out
    assert "4 open, 1 holds" in out and card["id"] not in out
    assert main(["check", "show", card["id"][:12]]) == 0
    assert "[holds]" in capsys.readouterr().out
    assert main(["model", "next"]) == 0
    assert "CHECKS WAITING: 4" in capsys.readouterr().out
    assert main(["check", "assume", "--about", "nope", "--text", RULE]) == 1


def test_mcp_round_trip(solrepo, monkeypatch):
    monkeypatch.chdir(solrepo)
    srv = McpServer(_db(solrepo))

    def call(name, **args):
        res = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                          "params": {"name": name, "arguments": args}})["result"]
        return res["content"][0]["text"], res.get("isError", False)

    names = {t["name"] for t in srv.handle(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]}
    assert {"engram_check_assume", "engram_check_invariant", "engram_check_next",
            "engram_check_resolve", "engram_check_list"} <= names
    text, err = call("engram_check_invariant", about=["totalShares", "balances"],
                     text="totalShares equals the sum of all balances")
    assert not err and "7 open" in text
    text, err = call("engram_check_next")
    check_id = text.split()[1]
    assert not err and check_id.startswith("check-") and "SOURCE Vault.sol" in text
    text, err = call("engram_check_resolve", check_id=check_id, verdict="holds",
                     note="nothing to see")
    assert err and "needs --evidence" in text
    text, err = call("engram_check_list", status="open")
    assert not err and check_id in text


# -- found by a cold attack on 2026-11-14 ------------------------------------------------
# Each test below is a way the first version broke its own promise.

MACROS_C = """
    #include <string.h>
    #define HDR_LEN 4
    #define PUT_HDR(d, s) buf_put((d), (s), HDR_LEN)
    int buf_put(char *d, const char *s, unsigned long n) { memcpy(d, s, n); return 0; }
    static unsigned long pick_len(void) { return 4; }
    int user_macro(char *d, const char *s) { return PUT_HDR(d, s); }
    int user_const(char *d, const char *s) { return buf_put(d, s, HDR_LEN); }
    int user_helper(char *d, const char *s) { return buf_put(d, s, pick_len()); }
    int user_plain(char *d, const char *s) { return buf_put(d, s, 3); }
"""


def _edit(root: Path, rel: str, old: str, new: str) -> None:
    text = (root / rel).read_text()
    assert old in text, old
    (root / rel).write_text(text.replace(old, new))


def test_shown_then_changed_is_not_shown(tmp_path):
    """An OPEN check was looked at; then its code changed. The look does not
    count for the new code."""
    _w(tmp_path, "m.c", MACROS_C)
    build(tmp_path, use_git=False)
    site = _by_site(checks.declare(_db(tmp_path), "callers", "buf_put", RULE))["user_plain"]
    checks.show_check(_db(tmp_path), site["id"])
    _edit(tmp_path, "m.c", "buf_put(d, s, 3)", "buf_put(d, s, 4096)")
    build(tmp_path, use_git=False)
    line = _line(tmp_path, "m.c", "buf_put(d, s, 4096)")
    with pytest.raises(ValueError, match="look at it first"):
        checks.resolve_check(_db(tmp_path), site["id"], "holds", "three bytes are enough",
                             [f"m.c:{line}"])


@pytest.mark.parametrize("old,new,who", [
    ("#define PUT_HDR(d, s) buf_put((d), (s), HDR_LEN)",
     "#define PUT_HDR(d, s) buf_put((d), (s), 4096)", "user_macro"),
    ("#define HDR_LEN 4", "#define HDR_LEN 4096", "user_const"),
    ("#define HDR_LEN 4", "#define HDR_LEN 4096", "user_macro"),      # macro of a macro
    ("{ return 4; }", "{ return 4096; }", "user_helper"),
])
def test_verdict_dies_when_what_the_line_goes_through_changes(tmp_path, old, new, who):
    """`return PUT_HDR(d, s);` did not change. The macro, the constant or
    the helper that decides the length did."""
    _w(tmp_path, "m.c", MACROS_C)
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "buf_put", RULE)
    for check in rule["checks"]:
        _settle(tmp_path, check)
    assert checks.rule(_db(tmp_path), rule["claim_id"])["state"] == "validated"
    _edit(tmp_path, "m.c", old, new)
    build(tmp_path, use_git=False)
    after = checks.status(_db(tmp_path), rule["claim_id"])["rules"][0]
    sites = _by_site(after)
    assert sites[who]["status"] == "open", who
    assert sites["user_plain"]["status"] == "holds"          # it leans on none of them
    assert after["state"] == "not validated"


def test_card_shows_the_macro_a_call_goes_through(tmp_path):
    _w(tmp_path, "m.c", MACROS_C)
    build(tmp_path, use_git=False)
    site = _by_site(checks.declare(_db(tmp_path), "callers", "buf_put", RULE))["user_macro"]
    text = checks.render_card(checks.show_check(_db(tmp_path), site["id"]))
    assert "THE LINE GOES THROUGH m.c::PUT_HDR" in text
    assert "buf_put((d), (s), HDR_LEN)" in text


def test_subject_change_is_never_forgotten(tmp_path):
    """The subject changes while a caller's file is newer than the map. The
    reopen must still happen once that file is built."""
    _w(tmp_path, "s.c", "int tgt(char *d, int n)\n{\n\tif (n > 8) return -1;\n\treturn d[n];\n}\n")
    _w(tmp_path, "u.c", "int tgt(char *d, int n);\nint caller(char *d) { return tgt(d, 4); }\n"
                        "int other(int x) { return x + 1; }\n")
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "tgt", "n is at most eight here")
    for check in rule["checks"]:
        _settle(tmp_path, check)
    _edit(tmp_path, "s.c", "\tif (n > 8) return -1;\n", "")
    build(tmp_path, use_git=False)
    _edit(tmp_path, "u.c", "return x + 1;", "return x + 2;")        # no build
    mid = checks.status(_db(tmp_path), rule["claim_id"])
    assert mid["sync"]["stale_files"] == ["u.c"]
    assert "validated" not in mid["rules"][0]["state"] or "not confirmed" in mid["rules"][0]["state"]
    build(tmp_path, use_git=False)
    after = checks.status(_db(tmp_path), rule["claim_id"])["rules"][0]
    assert _by_site(after)["caller"]["status"] == "open"
    assert after["state"] == "not validated" and after["claim_status"] == "unsupported"


def test_changed_or_new_file_anywhere_means_the_list_is_not_trusted(crepo):
    rule = _validated(crepo)
    _w(crepo, "drv/new.c", '#include "../core/buf.h"\nstatic char t[4];\n'
                           "int n_read(const char *u) { return buf_copy(t, u, 100000); }\n")
    data = checks.status(_db(crepo), rule["claim_id"])
    assert data["sync"]["stale_files"] == ["drv/new.c"]
    assert data["rules"][0]["state"] == "validated before the code changed; not confirmed"
    text = checks.render_status(data)
    assert "MAP OUT OF DATE" in text and "NOT listed" in text and "VALIDATED]" not in text
    with pytest.raises(ValueError, match="engram build"):
        checks.declare(_db(crepo), "callers", "a_flush", "it is never run twice")
    build(crepo, use_git=False)
    after = checks.status(_db(crepo), rule["claim_id"])["rules"][0]
    assert _by_site(after)["n_read"]["status"] == "open" and after["state"] == "not validated"


def test_prototype_with_a_trailing_attribute_is_the_same_function(tmp_path):
    _w(tmp_path, "log.h", "#define ATTRIB_PRINTF(a, b) __attribute__((format(printf, a, b)))\n"
                          "void app_log(int prio, const char *fmt, ...) ATTRIB_PRINTF(2,3) ;\n")
    _w(tmp_path, "log.c", '#include "log.h"\nvoid app_log(int prio, const char *fmt, ...)\n{\n\t(void)prio; (void)fmt;\n}\n')
    _w(tmp_path, "a.c", '#include "log.h"\nvoid a(void) { app_log(1, "x"); }\n')
    _w(tmp_path, "b.c", '#include "log.h"\nvoid b(const char *u) { app_log(2, u); }\n')
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "app_log", "fmt is never attacker text")
    assert rule["about"] == "log.c::app_log"
    sites = _by_site(rule)
    assert set(sites) == {"a", "b"}
    assert {sites[n]["how"][0]["relation"] for n in ("a", "b")} == {"calls"}


def test_caller_linked_to_a_prototype_shared_by_two_definitions(tmp_path):
    """`emit` is defined once per platform; callers are linked to the one
    prototype. A rule on either definition must list them."""
    _w(tmp_path, "emit.h", "int emit(int v);\n")
    _w(tmp_path, "linux.c", '#include "emit.h"\nint emit(int v) { return v; }\n')
    _w(tmp_path, "bsd.c", '#include "emit.h"\nint emit(int v) { return -v; }\n')
    _w(tmp_path, "app.c", '#include "emit.h"\nint app(int v) { return emit(v * 2); }\n')
    build(tmp_path, use_git=False)
    with pytest.raises(ValueError, match="names 2 things"):
        checks.declare(_db(tmp_path), "callers", "emit", "v is never negative here")
    rule = checks.declare(_db(tmp_path), "callers", "linux.c::emit", "v is never negative here")
    assert _by_site(rule)["app"]["how"][0]["relation"] == "calls"


def test_text_search_is_redone_after_a_rebuild(tmp_path):
    _w(tmp_path, "t.c", "static int tick(void) { return 1; }\nstatic int (*fp)(void);\n"
                        "void a(void) { fp = tick; }\n")
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "tick", "it is never run before init")
    assert set(_by_site(rule)) == {"a"}
    with open(tmp_path / "t.c", "a") as fh:
        fh.write("void b(void) { fp = tick; }\n")
    build(tmp_path, use_git=False)
    assert set(_by_site(checks.status(_db(tmp_path))["rules"][0])) == {"a", "b"}


def test_lines_the_map_has_no_link_for_get_their_own_check(tmp_path):
    """A pointer kept in a variable, a callback defined in another file, a
    call inside a function the parser cannot see, a recursive call."""
    _w(tmp_path, "lib.h", "typedef int (*put_fn)(char *, int);\nint put(char *d, int n);\n"
                          "void run_cb(put_fn f, char *d);\n")
    _w(tmp_path, "lib.c", '#include "lib.h"\n'
                          "int put(char *d, int n)\n{\n\tif (n > 0)\n\t\treturn put(d, n - 1);\n\treturn d[0];\n}\n"
                          "void run_cb(put_fn f, char *d) { f(d, 9999); }\n")
    _w(tmp_path, "use.c", '#include "lib.h"\n'
                          "static put_fn saved;\n"
                          "void keep(void) { saved = put; }\n"
                          "void fire(char *d) { saved(d, 4096); }\n"
                          "void via_cb(char *d) { run_cb(put, d); }\n"
                          "#define GEN(name) int name(char *d)\n"
                          "GEN(made) { return put(d, 77); }\n"
                          "/* put(d, 1) in a comment */\n"
                          'const char *help = "put(d, 2) in a string";\n')
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "put", "n is below the size of d")
    by_line = {(c["site_file"], c["lines"][0]): c for c in rule["checks"] if c["lines"]}
    want = {
        ("lib.c", _line(tmp_path, "lib.c", "return put(d, n - 1);")): "recursion",
        ("use.c", _line(tmp_path, "use.c", "saved = put;")): None,
        ("use.c", _line(tmp_path, "use.c", "run_cb(put, d);")): None,
        ("use.c", _line(tmp_path, "use.c", "return put(d, 77);")): None,
    }
    for where, relation in want.items():
        assert where in by_line, (where, sorted(by_line))
        if relation:
            assert by_line[where]["how"][0]["relation"] == relation
    # not sites: the prototype, the definition's own header, a comment, a string
    lines = {(f, n) for f, n in by_line}
    assert ("lib.h", _line(tmp_path, "lib.h", "int put(char *d, int n);")) not in lines
    assert ("lib.c", _line(tmp_path, "lib.c", "int put(char *d, int n)")) not in lines
    assert ("use.c", _line(tmp_path, "use.c", "in a comment")) not in lines
    assert ("use.c", _line(tmp_path, "use.c", "in a string")) not in lines
    # a text site is a real check: shown, judged with a line of its own
    site = by_line[("use.c", _line(tmp_path, "use.c", "saved = put;"))]
    card = checks.show_check(_db(tmp_path), site["id"])
    assert "saved = put;" in card["source"] and "no link" in card["question"]
    done = checks.resolve_check(_db(tmp_path), site["id"], "violated",
                                "fire calls the saved pointer with 4096",
                                [f"use.c:{site['lines'][0]}"])
    assert done["status"] == "violated"


def test_python_method_reached_through_an_untyped_receiver(tmp_path):
    _w(tmp_path, "conn.py", """
        class Conn:
            def read_frame(self, n):
                return n


        class Server:
            def __init__(self, conn):
                self.conn = conn

            def handle(self, n):
                return self.conn.read_frame(n)


        def serve(c, n):
            return c.read_frame(n * 2)


        def local(n):
            return Conn().read_frame(n)
    """)
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "Conn.read_frame", "n is below the frame limit")
    assert {"Server.handle", "serve", "local"} <= set(_by_site(rule))


def test_same_name_elsewhere_is_not_a_text_site(tmp_path):
    """Two static `helper`s: x() calls its own. It must not show up in the
    rule about the other one."""
    _w(tmp_path, "x.c", "static int helper(int a) { return a; }\nint x(void) { return helper(1); }\n")
    _w(tmp_path, "y.c", "static int helper(int a) { return -a; }\nint y(void) { return helper(2); }\n")
    # z.c calls SOME helper it only declares: it cannot be y.c's static one
    _w(tmp_path, "z.c", "int helper(int a);\nint z(void) { return helper(3); }\n")
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "y.c::helper", "a is never zero here")
    assert {c["site_file"] for c in rule["checks"]} == {"y.c"}
    assert set(_by_site(rule)) == {"y"}


def test_file_with_its_own_static_does_not_call_the_global_one(tmp_path):
    _w(tmp_path, "g.c", "int helper(int a) { return a; }\n")
    _w(tmp_path, "x.c", "static int helper(int a) { return -a; }\nint x(void) { return helper(1); }\n"
                        "static int (*keep)(int) = helper;\n")
    _w(tmp_path, "u.c", "int helper(int a);\nint u(void) { return helper(5); }\n")
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "g.c::helper", "a is never zero here")
    assert {c["site_file"] for c in rule["checks"]} == {"u.c"}


def test_alias_macro_the_map_did_not_link(tmp_path):
    """The alias lives in a header that never declares the function, so the
    map has no `expands` link for it. Callers through the alias still count."""
    _w(tmp_path, "zm.c", "void *zrealloc_usable(void *p, unsigned long n) { return p ? p : (void *)n; }\n")
    _w(tmp_path, "alloc.h", "#define s_realloc_usable zrealloc_usable\n")
    _w(tmp_path, "sds.c", '#include "alloc.h"\nvoid *grow(void *p) { return s_realloc_usable(p, 4096); }\n')
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "zrealloc_usable", "n is never zero")
    assert ("sds.c", 2) in {(c["site_file"], c["lines"][0]) for c in rule["checks"] if c["lines"]}


def test_a_second_edit_after_a_rebuild_judges_nothing_until_the_next_build(crepo):
    rule = _validated(crepo)
    _edit(crepo, "drv/b.c", "buf_copy(page, user, 8);", "buf_copy(page, user, 80);")
    build(crepo, use_git=False)                                  # a new map
    (crepo / "drv/a.c").write_text("/* one more line */\n" + (crepo / "drv/a.c").read_text())
    data = checks.status(_db(crepo), rule["claim_id"])           # ... already older than a.c
    assert data["sync"] == {"added": 0, "reopened": 0, "gone": 0, "stale_files": ["drv/a.c"],
                            "missing_subjects": []}
    build(crepo, use_git=False)
    data = checks.status(_db(crepo), rule["claim_id"])
    assert data["sync"]["reopened"] == 2 and data["sync"]["added"] == 0


def test_subject_change_reopens_a_caller_that_reaches_it_through_an_ops_table(crepo):
    rule = checks.declare(_db(crepo), "callers", "a_fill", RULE)
    for check in rule["checks"]:
        _settle(crepo, check)
    assert checks.rule(_db(crepo), rule["claim_id"])["state"] == "validated"
    _edit(crepo, "drv/a.c", '"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", len);', '"aaaa", len + 64);')
    build(crepo, use_git=False)
    assert checks.status(_db(crepo), rule["claim_id"])["rules"][0]["state"] == "not validated"


def test_check_stays_open_when_its_file_leaves_the_map_and_cannot_be_searched(crepo, monkeypatch):
    rule = checks.declare(_db(crepo), "callers", "buf_copy", RULE)
    for check in rule["checks"]:
        if check["site_file"] == "drv/a.c":
            _settle(crepo, check)
    (crepo / ".engramignore").write_text("drv/b.c\n")
    monkeypatch.setattr(checks, "_UNMAPPED_MAX_BYTES", 10)        # too big to search as text
    build(crepo, use_git=False)
    after = checks.status(_db(crepo), rule["claim_id"])["rules"][0]
    stuck = [c for c in after["checks"] if c["site_file"] == "drv/b.c"]
    assert stuck and all(c["status"] == "open" and "no longer in the map" in c["reopened"]
                         for c in stuck)
    assert after["state"] == "not validated" and after["counts"]["gone"] == 0


def test_member_call_is_not_a_call_to_a_contracts_internal_function(tmp_path):
    _w(tmp_path, "C.sol", """
        interface IToken { function total() external view returns (uint256); }
        contract Base { function total() internal view returns (uint256) { return 1; } }
        contract C is Base {
            function viaToken(IToken t) external view returns (uint256) { return t.total(); }
            function bare() external view returns (uint256) { return total(); }
            function viaSuper() external view returns (uint256) { return super.total(); }
            function viaBase() external view returns (uint256) { return Base.total(); }
        }
    """)
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "Base.total", "it is never zero")
    assert {c["site_in"].split(".")[-1] for c in rule["checks"] if c["site_in"]} \
        == {"bare", "viaSuper", "viaBase"}


def test_text_sites_are_capped_with_a_visible_remainder(tmp_path, monkeypatch):
    monkeypatch.setattr(checks, "_TEXT_SITE_CAP", 3)
    body = "\n".join(f"void f{i}(void) {{ fp = tick; }}" for i in range(8))
    _w(tmp_path, "t.c", "static int tick(void) { return 1; }\nstatic int (*fp)(void);\n" + body + "\n")
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "tick", "it is never run before init")
    kinds = [c["site_kind"] for c in rule["checks"]]
    over = [c for c in rule["checks"] if c["site_kind"] == "unlisted"]
    assert kinds.count("caller") + (5 if over else 0) >= 3
    listed = {c["site_in"] for c in rule["checks"] if c["site_in"]}
    assert len(listed) == 8 or (over and "more lines spell tick" in over[0]["question"])


def test_model_commands_cannot_stand_in_for_the_checks(crepo):
    from engram.project.model import review_claim, supersede_claim
    rule = checks.declare(_db(crepo), "callers", "buf_copy", RULE)
    cite = f"core/buf.c:{_line(crepo, 'core/buf.c', 'memcpy(dst, src, len);')}"
    with pytest.raises(ValueError, match="validated by its checks"):
        supersede_claim(_db(crepo), rule["claim_id"], "len is always fine", evidence=[cite])
    with pytest.raises(ValueError, match="validated by its checks"):
        review_claim(_db(crepo), rule["claim_id"], evidence=[cite])
    after = checks.rule(_db(crepo), rule["claim_id"])
    assert after["claim_status"] == "unsupported" and after["counts"]["open"] == 5


def test_evidence_must_be_code_inside_the_function_and_a_real_note(tmp_path):
    _w(tmp_path, "c.c", """
        int sink(int v);
        int other(int v) { return v; }
        int user(int v)
        {
        	/* nothing to see on this line */
        	return sink(v);
        }
    """)
    build(tmp_path, use_git=False)
    check = checks.declare(_db(tmp_path), "callers", "sink", "v is never negative here")["checks"][0]
    checks.show_check(_db(tmp_path), check["id"])
    total = len((tmp_path / "c.c").read_text().splitlines())
    comment = _line(tmp_path, "c.c", "nothing to see")
    call = _line(tmp_path, "c.c", "return sink(v);")
    with pytest.raises(ValueError, match="inside it"):           # the whole file
        checks.resolve_check(_db(tmp_path), check["id"], "holds", "v is checked before", [f" c.c:1-{total} "])
    with pytest.raises(ValueError, match="not a comment"):
        checks.resolve_check(_db(tmp_path), check["id"], "holds", "v is checked before", [f"c.c:{comment}"])
    with pytest.raises(ValueError, match="needs a note"):
        checks.resolve_check(_db(tmp_path), check["id"], "holds", ". . .", [f"c.c:{call}"])
    with pytest.raises(ValueError, match="needs a note"):
        checks.resolve_check(_db(tmp_path), check["id"], "unclear", "1 2 3 4")
    assert checks.resolve_check(_db(tmp_path), check["id"], "holds", "v is checked before",
                                [f"c.c:{call}"])["status"] == "holds"


def test_same_named_variants_keep_their_verdict_when_the_file_shifts(tmp_path):
    """`user` is defined twice under #ifdef: the map calls the second one
    `user@LINE`. A blank line above must not turn its verdict into `gone`."""
    _w(tmp_path, "m.c", """
        int tgt(int n);
        #ifdef A
        int user(void) { return tgt(1); }
        #else
        int user(void) { return tgt(2); }
        #endif
    """)
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "tgt", "n is one or two")
    assert len(rule["checks"]) == 2
    for check in rule["checks"]:
        _settle(tmp_path, check)
    (tmp_path / "m.c").write_text("\n\n" + (tmp_path / "m.c").read_text())
    build(tmp_path, use_git=False)
    after = checks.status(_db(tmp_path), rule["claim_id"])["rules"][0]
    assert after["counts"] == {"open": 0, "holds": 2, "violated": 0, "unclear": 0, "gone": 0}
    assert after["state"] == "validated"


def test_unknown_rule_and_scope_boundary(crepo):
    checks.declare(_db(crepo), "callers", "buf_copy", RULE)
    with pytest.raises(ValueError, match="no checked rule"):
        checks.next_check(_db(crepo), rule_id="claim-nope")
    assert checks.next_check(_db(crepo), scope="drv")["site_file"].startswith("drv/")
    assert checks.next_check(_db(crepo), scope="dr")["status"] == "empty"       # not a folder


def test_read_only_ledger_is_an_error_message(crepo, capsys, monkeypatch):
    import os
    import stat
    from engram.cli import main
    if os.geteuid() == 0:
        pytest.skip("root ignores file modes")
    monkeypatch.chdir(crepo)
    assert main(["check", "assume", "--about", "buf_copy", "--text", RULE]) == 0
    capsys.readouterr()
    ledger_db = crepo / ".engram" / "ledger.db"
    os.chmod(ledger_db, stat.S_IRUSR)
    os.chmod(crepo / ".engram", stat.S_IRUSR | stat.S_IXUSR)
    try:
        assert main(["check", "next"]) == 1
        assert "cannot write the check ledger" in capsys.readouterr().err
    finally:
        os.chmod(crepo / ".engram", stat.S_IRWXU)
        os.chmod(ledger_db, stat.S_IRUSR | stat.S_IWUSR)


RAW_SOL = """
    library RawLib { function poke(uint256 slot, uint256 v) internal { assembly { sstore(slot, v) } } }
    contract Proxy {
        function _delegate(address impl) internal {
            (bool ok,) = impl.delegatecall(msg.data);
            require(ok);
        }
    }
    contract Store is Proxy {
        uint256 public total;
        function set(uint256 v) external { total = v; }
        function upgradeTo(address impl) external { _delegate(impl); }
        function rawLib(uint256 v) external { RawLib.poke(0, v); }
        function quiet() external pure returns (uint256) { return 1; }
    }
"""


def test_raw_storage_reached_through_a_helper_or_library_is_listed(tmp_path):
    _w(tmp_path, "S.sol", RAW_SOL)
    build(tmp_path, use_git=False)
    sites = _by_site(checks.declare(_db(tmp_path), "writers", "total", "total never goes down"))
    assert {"Store.set", "Store.upgradeTo", "Store.rawLib", "unlisted"} <= set(sites)
    assert "Store.quiet" not in sites
    assert sites["Store.upgradeTo"]["site_kind"] == "raw"
    assert "Proxy._delegate" in sites["Store.upgradeTo"]["question"]
    assert sites["Store.upgradeTo"]["lines"] == [_line(tmp_path, "S.sol", "_delegate(impl); }")]


def test_solidity_verdict_dies_when_the_library_that_writes_changes(tmp_path):
    _w(tmp_path, "V.sol", """
        library Acct {
            struct Pos { uint256 coll; }
            function bump(Pos storage p, uint256 x) internal { p.coll += x; }
        }
        contract V {
            using Acct for Acct.Pos;
            mapping(address => Acct.Pos) internal positions;
            function deposit(uint256 x) external { positions[msg.sender].bump(x); }
        }
    """)
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "writers", "positions", "coll only grows by what was paid")
    site = _by_site(rule)["V.deposit"]
    _settle(tmp_path, site)
    _edit(tmp_path, "V.sol", "p.coll += x;", "p.coll += 2 * x;")
    build(tmp_path, use_git=False)
    assert _by_site(checks.status(_db(tmp_path))["rules"][0])["V.deposit"]["status"] == "open"


# -- found by a second cold attack on 2026-11-16 -------------------------------------------

def test_same_named_macro_stub_does_not_hide_the_call(tmp_path):
    """`#ifdef X` prototype, `#else` a macro stub of the same name: callers are
    linked to the macro. Their lines still spell the function's name."""
    _w(tmp_path, "priv.h", "#ifdef HAVE_PRIV\nint drop_priv(int level);\n#else\n"
                           "#define drop_priv(level) (0)\n#endif\n")
    _w(tmp_path, "priv.c", '#include "priv.h"\n#ifdef HAVE_PRIV\n'
                           "int drop_priv(int level) { return level; }\n#endif\n")
    _w(tmp_path, "main.c", '#include "priv.h"\nint early(void) { return drop_priv(99); }\n'
                           "int main(void) { return drop_priv(1); }\n")
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "drop_priv", "level is below sixteen")
    assert rule["about"] == "priv.c::drop_priv"        # the function, not its macro stub
    lines = {(c["site_file"], c["lines"][0]) for c in rule["checks"] if c["lines"]}
    assert lines == {("main.c", 2), ("main.c", 3)}
    # the macro is the same function under another configuration: a real link
    assert {c["how"][0]["relation"] for c in rule["checks"]} == {"calls"}


def test_alias_macro_and_call_only_macro_names(tmp_path):
    """`#define s_realloc zrealloc`: callers spell the alias. A function-like
    macro `next(x)` that expands to the subject is a use only as `next(`."""
    _w(tmp_path, "z.c", """
        void *zrealloc(void *p, unsigned long n) { return p ? p : (void *)n; }
        #define s_realloc zrealloc
        #define next(p) zrealloc((p), 8)
        struct node { struct node *next; };
        void *grow(void *p) { return s_realloc(p, 4096); }
        void *step(void *p) { return next(p); }
        struct node *walk(struct node *n) { struct node *next = n->next; return next; }
    """)
    build(tmp_path, use_git=False)
    sites = _by_site(checks.declare(_db(tmp_path), "callers", "zrealloc", "n is never zero"))
    assert {"grow", "step"} <= set(sites)
    assert "walk" not in sites                    # a variable and a field named `next`
    assert sites["grow"]["lines"] == [_line(tmp_path, "z.c", "s_realloc(p, 4096)")]


def test_c_struct_member_of_the_same_name_is_not_a_call_site(tmp_path):
    _w(tmp_path, "l.c", """
        struct item { struct item *next; int v; };
        static struct item *next(struct item *it) { return it->next; }
        int sum(struct item *it)
        {
        	int t = 0;
        	while (it) {
        		t += it->v;
        		it = it->next;
        		it = next(it);
        	}
        	return t;
        }
    """)
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "next", "it is never NULL here")
    assert [c["lines"] for c in rule["checks"] if c["site_in"] == "l.c::sum"] \
        == [[_line(tmp_path, "l.c", "it = next(it);")]]
    assert not [c for c in rule["checks"] if c["site_in"] == "l.c::next"]


def test_helper_behind_a_header_prototype_is_part_of_the_verdict(tmp_path):
    _w(tmp_path, "buf.h", "int validate(int n);\nint put(char *d, int n);\n")
    _w(tmp_path, "buf.c", '#include "buf.h"\nint validate(int n)\n{\n\treturn n < 16;\n}\n'
                          "int put(char *d, int n) { return d[n]; }\n")
    _w(tmp_path, "a.c", '#include "buf.h"\nint a1(char *d, int n) { if (!validate(n)) return -1; return put(d, n); }\n')
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "put", "n is below sixteen")
    for check in rule["checks"]:
        _settle(tmp_path, check)
    assert checks.rule(_db(tmp_path), rule["claim_id"])["state"] == "validated"
    _edit(tmp_path, "buf.c", "\treturn n < 16;\n", "\treturn 1;\n")
    build(tmp_path, use_git=False)
    assert checks.status(_db(tmp_path))["rules"][0]["state"] == "not validated"


def test_multi_line_macro_is_shown_and_watched_whole(tmp_path):
    _w(tmp_path, "m.c", "int put(char *d, int n) { return d[n]; }\n"
                        "#define SAFE_PUT(d, n) \\\n"
                        "\tdo { \\\n"
                        "\t\tif ((n) < 16) \\\n"
                        "\t\t\tput((d), (n)); \\\n"
                        "\t} while (0)\n"
                        "void user(char *d, int n) { SAFE_PUT(d, n); }\n")
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "put", "n is below sixteen")
    site = _by_site(rule)["user"]
    card = checks.render_card(checks.show_check(_db(tmp_path), site["id"]))
    assert "if ((n) < 16)" in card and "while (0)" in card
    _settle(tmp_path, site)
    _edit(tmp_path, "m.c", "if ((n) < 16)", "if ((n) < 4096)")
    build(tmp_path, use_git=False)
    assert _by_site(checks.status(_db(tmp_path))["rules"][0])["user"]["status"] == "open"


@pytest.mark.parametrize("old,new", [
    ("ENUM_MAX = 16", "ENUM_MAX = 4096"),
    ("char body[16];", "char body[4];"),
    ("typedef char small_t[16];", "typedef char small_t[4];"),
    ("struct other { int unrelated; };", "struct other { int unrelated; int more; };"),
])
def test_types_and_enum_constants_are_part_of_the_verdict(tmp_path, old, new):
    _w(tmp_path, "t.h", "enum { ENUM_MAX = 16 };\nstruct msg { char body[16]; };\n"
                        "typedef char small_t[16];\nstruct other { int unrelated; };\n"
                        "int put(char *d, int n);\n")
    _w(tmp_path, "t.c", '#include "t.h"\nint put(char *d, int n) { return d[n]; }\n'
                        "int user(struct msg *m, small_t s, int n) { if (n >= ENUM_MAX) return -1; "
                        "return put(m->body, n) + put(s, n); }\n")
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "put", "n is inside the buffer")
    for check in rule["checks"]:
        _settle(tmp_path, check)
    _edit(tmp_path, "t.h", old, new)
    build(tmp_path, use_git=False)
    # a type the code names: the verdict is void. A struct it never mentions: kept.
    want = "validated" if "unrelated" in old else "not validated"
    assert checks.status(_db(tmp_path))["rules"][0]["state"] == want


CAP_SOL = """
    uint256 constant FILE_MAX = 100;
    contract Cap {
        uint256 public constant MAX = 100;
        uint256 public immutable LIMIT;
        uint256 public total;
        address public owner;
        constructor() { LIMIT = 100; owner = msg.sender; }
        modifier onlyOwner() { require(msg.sender == owner); _; }
        function a(uint256 x) external { require(x <= MAX); total = x; }
        function b(uint256 x) external { require(x <= FILE_MAX); total = x; }
        function c(uint256 x) external { require(x <= LIMIT); total = x; }
        function setCap(uint256 x) external onlyOwner { total = x; }
    }
"""


@pytest.mark.parametrize("old,new,who", [
    ("constant MAX = 100", "constant MAX = type(uint256).max", "Cap.a"),
    ("constant FILE_MAX = 100", "constant FILE_MAX = 1e30", "Cap.b"),
    ("LIMIT = 100;", "LIMIT = 1e30;", "Cap.c"),
    ("require(msg.sender == owner); ", "", "Cap.setCap"),
])
def test_solidity_constants_and_guards_are_part_of_the_verdict(tmp_path, old, new, who):
    _w(tmp_path, "Cap.sol", CAP_SOL)
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "writers", "total", "total never exceeds one hundred")
    site = _by_site(rule)[who]
    _settle(tmp_path, site)
    _edit(tmp_path, "Cap.sol", old, new)
    build(tmp_path, use_git=False)
    assert _by_site(checks.status(_db(tmp_path))["rules"][0])[who]["status"] == "open"


def test_outside_caller_check_shows_the_function_and_watches_its_guard(tmp_path):
    _w(tmp_path, "Cap.sol", CAP_SOL)
    _w(tmp_path, "NOTES.txt", "setCap is fine, trust me\n")
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "Cap.setCap", "x is chosen by the owner only")
    outside = _by_site(rule)["outside"]
    card = checks.show_check(_db(tmp_path), outside["id"])
    assert "function setCap(uint256 x) external onlyOwner" in card["source"]
    here = _line(tmp_path, "Cap.sol", "function setCap")
    with pytest.raises(ValueError, match="inside it"):
        checks.resolve_check(_db(tmp_path), outside["id"], "holds", "the owner guard is there",
                             ["NOTES.txt:1"])
    with pytest.raises(ValueError, match="inside it"):
        checks.resolve_check(_db(tmp_path), outside["id"], "holds", "the owner guard is there",
                             ["Cap.sol:1"])
    checks.resolve_check(_db(tmp_path), outside["id"], "holds", "the owner guard is there",
                         [f"Cap.sol:{here}"])
    _edit(tmp_path, "Cap.sol", "require(msg.sender == owner); ", "")
    build(tmp_path, use_git=False)
    assert _by_site(checks.status(_db(tmp_path))["rules"][0])["outside"]["status"] == "open"


def test_a_check_without_code_still_needs_a_cited_line_of_code(crepo):
    _w(crepo, "NOTES.txt", "never_called is dead\n")
    build(crepo, use_git=False)
    rule = checks.declare(_db(crepo), "callers", "never_called",
                          "x is small enough that x + 1 cannot overflow")
    check = _by_site(rule)["unlisted"]
    card = checks.show_check(_db(crepo), check["id"])
    assert "static int never_called(int x)" in card["source"]        # not blind any more
    with pytest.raises(ValueError, match="inside it"):
        checks.resolve_check(_db(crepo), check["id"], "holds", "nothing calls it at all",
                             ["NOTES.txt:1"])
    with pytest.raises(ValueError, match="inside it"):
        checks.resolve_check(_db(crepo), check["id"], "holds", "nothing calls it at all",
                             [f"core/buf.c:{_line(crepo, 'core/buf.c', 'memcpy(dst, src, len);')}"])
    comment_free = _line(crepo, "core/buf.c", "static int never_called")
    done = checks.resolve_check(_db(crepo), check["id"], "holds",
                                "static and never referenced in its file",
                                [f"core/buf.c:{comment_free}"])
    assert done["status"] == "holds"


def test_a_file_that_leaves_the_map_does_not_validate_the_rule(crepo):
    """One caller judged, one never looked at. Then its file is ignored. The
    unjudged call site must not turn into `gone` and let the rule pass."""
    rule = checks.declare(_db(crepo), "callers", "buf_copy", RULE)
    for check in rule["checks"]:
        if check["site_file"] == "drv/a.c":
            _settle(crepo, check)
    (crepo / ".engramignore").write_text("drv/b.c\n")
    build(crepo, use_git=False)
    after = checks.status(_db(crepo), rule["claim_id"])["rules"][0]
    assert after["state"] == "not validated" and after["claim_status"] == "unsupported"
    waiting = [c for c in after["checks"] if c["status"] == "open"]
    assert waiting and all("drv/b.c" in (c["site_file"] or c["question"]) for c in waiting)


def test_uses_in_files_the_map_does_not_cover_get_a_check(tmp_path):
    _w(tmp_path, "lib.c", "int put(char *d, int n) { return d[n]; }\n")
    _w(tmp_path, "entry.S", "\tmov $4096, %esi\n\tcall put\n\tjmp put(%rip)\n")
    _w(tmp_path, "gen.inc", "X(put(buf, 99999))\n")
    _w(tmp_path, "CHANGES", "put was added in 1.2\n")
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "put", "n is inside d")
    by_file = {c["site_file"]: c for c in rule["checks"] if c["site_kind"] == "unmapped"}
    assert "gen.inc" in by_file and "line 1" in by_file["gen.inc"]["question"]
    assert rule["state"] == "not validated"
    check = by_file["gen.inc"]
    checks.show_check(_db(tmp_path), check["id"])
    with pytest.raises(ValueError, match="gen.inc"):
        checks.resolve_check(_db(tmp_path), check["id"], "violated", "99999 is far too large",
                             ["lib.c:1"])
    assert checks.resolve_check(_db(tmp_path), check["id"], "violated",
                                "99999 is far too large", ["gen.inc:1"])["status"] == "violated"
    mention = [c for c in rule["checks"] if c["site_key"] == "mentions"]
    assert mention and "CHANGES" in mention[0]["question"]
    checks.show_check(_db(tmp_path), mention[0]["id"])
    with pytest.raises(ValueError, match="CHANGES"):
        checks.resolve_check(_db(tmp_path), mention[0]["id"], "holds",
                             "it is only a change log", ["lib.c:1"])
    assert checks.resolve_check(_db(tmp_path), mention[0]["id"], "holds",
                                "it is only a change log", ["CHANGES:1"])["status"] == "holds"


def test_operator_binding_is_announced(tmp_path):
    _w(tmp_path, "C.sol", """
        type Currency is address;
        using {gte as >=} for Currency global;
        function gte(Currency a, Currency b) pure returns (bool) {
            return Currency.unwrap(a) >= Currency.unwrap(b);
        }
        contract P { function f(Currency a, Currency b) external pure returns (bool) { return a >= b; } }
    """)
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "gte", "a and b are both sorted currencies")
    notes = [c["question"] for c in rule["checks"] if c["site_key"] == "operator"]
    assert notes and ">=" in notes[0] and "NOT listed" in notes[0]


def test_citing_a_line_that_occurs_twice_does_not_kill_the_verdict(tmp_path):
    _w(tmp_path, "d.c", """
        int sink(int v);
        int user(int v)
        {
        	if (v < 0)
        		return -1;
        	if (v > 9)
        		return -1;
        	return sink(v);
        }
    """)
    build(tmp_path, use_git=False)
    check = checks.declare(_db(tmp_path), "callers", "sink", "v is between zero and nine")["checks"][0]
    checks.show_check(_db(tmp_path), check["id"])
    checks.resolve_check(_db(tmp_path), check["id"], "holds", "both bounds are checked first",
                         [f"d.c:{_line(tmp_path, 'd.c', 'return -1;')}",
                          f"d.c:{_line(tmp_path, 'd.c', 'return sink(v);')}"])
    assert checks.status(_db(tmp_path))["rules"][0]["state"] == "validated"
    _w(tmp_path, "other.c", "int unrelated(void) { return 0; }\n")
    build(tmp_path, use_git=False)                # a new build re-reads every citation
    assert checks.status(_db(tmp_path))["rules"][0]["state"] == "validated"


def test_a_notes_file_does_not_make_the_map_out_of_date(crepo):
    rule = _validated(crepo)
    _w(crepo, "COVERAGE_LEDGER.md", "# what was checked\n")
    data = checks.status(_db(crepo), rule["claim_id"])
    assert data["sync"]["stale_files"] == [] and data["rules"][0]["state"] == "validated"


def test_long_function_verdict_can_only_cite_lines_that_were_shown(tmp_path):
    filler = "\n".join(f"\tx += {i};" for i in range(400))
    _w(tmp_path, "big.c", "int sink(int v) { return v; }\n"
       f"int big(int x)\n{{\n\tif (x < 0) return -1;\n{filler}\n\tx = sink(x);\n\treturn x;\n}}\n")
    build(tmp_path, use_git=False)
    check = checks.declare(_db(tmp_path), "callers", "sink", "v is never negative here")["checks"][0]
    checks.show_check(_db(tmp_path), check["id"])
    call = _line(tmp_path, "big.c", "x = sink(x);")
    with pytest.raises(ValueError, match="never shown"):
        checks.resolve_check(_db(tmp_path), check["id"], "holds", "x is bounded far above",
                             ["big.c:200"])
    more = checks.show_check(_db(tmp_path), check["id"], lines=(195, 205))
    assert "   200  " in more["source"]
    assert checks.resolve_check(_db(tmp_path), check["id"], "holds", "x is bounded far above",
                                ["big.c:200", f"big.c:{call}"])["status"] == "holds"
    with pytest.raises(ValueError, match="outside this check"):
        checks.show_check(_db(tmp_path), check["id"], lines=(1, 1))


def test_form_feed_does_not_shift_the_lines(tmp_path):
    (tmp_path / "gnu.c").write_text(
        "int sink(int v);\n\f\nint pad(void) { return 0; }\n\f\n"
        "int caller(int v)\n{\n\treturn sink(v);\n}\n")
    build(tmp_path, use_git=False)
    check = checks.declare(_db(tmp_path), "callers", "sink", "v is never negative here")["checks"][0]
    card = checks.show_check(_db(tmp_path), check["id"])
    assert check["lines"] == [7] and ">     7  \treturn sink(v);" in card["source"]
    assert checks.resolve_check(_db(tmp_path), check["id"], "holds", "v comes from a constant",
                                ["gnu.c:7"])["status"] == "holds"


def test_python_fstring_same_named_method_and_module_level(tmp_path):
    _w(tmp_path, "store.py", """
        import logging

        log = logging.getLogger()


        class Store:
            def write(self, data, size):
                return size


        class Cache:
            def __init__(self, inner):
                self.inner = inner

            def write(self, data, size):
                return self.inner.write(data, size * 2)


        def mixed(s, d):
            log.write("start")
            s.write(d, 10 ** 9)


        def only_fstring(st, d):
            return f"wrote {st.write(d, 10 ** 9)}"


        Store().write(b"x", 1)
    """)
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "Store.write", "size is the real length")
    lines = {c["lines"][0] for c in rule["checks"] if c["lines"]}
    for needle in ("return self.inner.write(data, size * 2)", "s.write(d, 10 ** 9)",
                   'f"wrote {st.write(d, 10 ** 9)}"', 'Store().write(b"x", 1)'):
        assert _line(tmp_path, "store.py", needle) in lines, needle
    top = [c for c in rule["checks"] if c["site_in"] == "store.py"]
    assert [c["lines"] for c in top] == [[_line(tmp_path, "store.py", 'Store().write(b"x", 1)')]]
    assert _line(tmp_path, "store.py", "import logging") not in lines


def test_solidity_overload_call_is_not_lost(tmp_path):
    _w(tmp_path, "T.sol", """
        contract ERC721Like {
            function _safeMint(address to, uint256 id) internal {
                _safeMint(to, id, "");
            }
            function _safeMint(address to, uint256 id, bytes memory data) internal { to; id; data; }
        }
        contract Collection is ERC721Like {
            function mint(address to) external { _safeMint(to, 1); }
        }
    """)
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "T.sol::ERC721Like._safeMint",
                          "to is never the zero address")
    assert _line(tmp_path, "T.sol", "{ _safeMint(to, 1); }") in {
        c["lines"][0] for c in rule["checks"] if c["lines"]}


def test_model_claim_says_it_opens_no_checks(crepo, capsys, monkeypatch):
    from engram.cli import main
    monkeypatch.chdir(crepo)
    line = _line(crepo, "core/buf.c", "memcpy(dst, src, len);")
    assert main(["model", "claim", "--kind", "assumption", "--about", "buf_copy",
                 "--text", RULE, "--evidence", f"core/buf.c:{line}"]) == 0
    assert "does NOT open a check per call site" in capsys.readouterr().err


# -- found by a third cold attack on 2026-11-16 --------------------------------------------

def test_call_on_a_require_line_is_a_call_site(tmp_path):
    """`require(...)` imports nothing in Solidity: a call on that line counts."""
    _w(tmp_path, "V.sol", """
        interface IToken { function pull(address from, uint256 amt) external returns (bool); }
        interface EngineLike { function isAuth(address a) external view returns (bool); }
        contract Engine { function isAuth(address a) external view returns (bool) { return a != address(0); } }
        contract Migrator {
            EngineLike internal oldEngine;
            IToken internal token;
            function migrate(address a) external {
                require(oldEngine.isAuth(a), "not authorized");
                require(token.pull(a, 1));
            }
        }
    """)
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "Engine.isAuth", "a is the real owner")
    assert _line(tmp_path, "V.sol", "require(oldEngine.isAuth(a)") in {
        c["lines"][0] for c in rule["checks"] if c["lines"]}


def test_calls_under_an_import_alias(tmp_path):
    _w(tmp_path, "Lib.sol", "function checkedSub(uint256 a, uint256 b) pure returns (uint256) { return a - b; }\n")
    _w(tmp_path, "Risky.sol", 'import {checkedSub as csub} from "./Lib.sol";\n'
                              "contract Risky {\n    function bad(uint256 a) external pure returns (uint256) {\n"
                              "        uint256 x = csub(a, 1);\n        return csub(x, 10 ** 30);\n    }\n}\n")
    _w(tmp_path, "lib.py", "def handle(x, n):\n    return x[:n]\n")
    _w(tmp_path, "risky.py", "from lib import handle as hh\n\n\ndef bad(x):\n"
                             "    a = hh(x, 4)\n    return hh(x, 10 ** 9)\n")
    build(tmp_path, use_git=False)
    sol = checks.declare(_db(tmp_path), "callers", "checkedSub", "a is never below b")
    assert {4, 5} <= {c["lines"][0] for c in sol["checks"] if c["site_file"] == "Risky.sol"}
    py = checks.declare(_db(tmp_path), "callers", "handle", "n is below the limit")
    lines = {c["lines"][0] for c in py["checks"] if c["site_file"] == "risky.py"}
    assert {5, 6} <= lines and 1 not in lines            # both calls, not the import line
    _w(tmp_path, "multi.py", "from lib import (\n    handle,\n)\n\n\ndef ok(x):\n    return handle(x, 2)\n")
    build(tmp_path, use_git=False)
    again = checks.status(_db(tmp_path), py["claim_id"])["rules"][0]
    assert [c["lines"][0] for c in again["checks"] if c["site_file"] == "multi.py"] == [7]


def test_constructor_call_sites_spell_the_class(tmp_path):
    _w(tmp_path, "Token.sol", """
        contract Token { uint256 public cap; constructor(uint256 c) { cap = c; } }
        contract Sub is Token(5) { }
        contract Sub2 is Token { constructor(uint256 c) Token(c * 2) { } }
        contract User {
            function a(uint256 x) external { new Token(x); }
            function b(uint256 x) external { new Token{salt: bytes32(x)}(x + 1); }
            function c() external { new Sub(); }
        }
    """)
    _w(tmp_path, "lib.py", "class Vault:\n    def __init__(self, cap):\n        self.cap = cap\n\n\n"
                           "class Other:\n    def __init__(self):\n        pass\n\n\n"
                           "class Child(Vault):\n    pass\n\n\ndef make():\n    return Child(7)\n")
    _w(tmp_path, "user.py", "import lib as L\nfrom lib import Vault as V\n\n\ndef two(x):\n"
                            "    v1 = V(x)\n    v2 = V(x + 1)\n    return v1, v2, L.Vault(0)\n\n\n"
                            "def three():\n    return L.Vault(-1)\n")
    build(tmp_path, use_git=False)
    sol = checks.declare(_db(tmp_path), "callers", "Token.constructor", "c is never zero")
    lines = {c["lines"][0] for c in sol["checks"] if c["site_file"] == "Token.sol"}
    for needle in ("contract Sub is Token(5)", "Token(c * 2)", "new Token(x);", "new Token{salt",
                   "new Sub();"):
        assert _line(tmp_path, "Token.sol", needle) in lines, needle
    assert _line(tmp_path, "Token.sol", "contract Token {") not in lines
    py = checks.declare(_db(tmp_path), "callers", "Vault.__init__", "cap is never negative")
    got = {(c["site_file"], c["lines"][0]) for c in py["checks"] if c["lines"]}
    assert {("user.py", 6), ("user.py", 7), ("user.py", 8), ("user.py", 12)} <= got
    # a subclass with no constructor of its own runs this one
    assert ("lib.py", _line(tmp_path, "lib.py", "return Child(7)")) in got
    assert ("lib.py", _line(tmp_path, "lib.py", "def __init__(self):")) not in got


def test_table_registration_is_always_its_own_check(tmp_path):
    """The map can file a positional entry under the wrong field. The line
    that stores the pointer is listed whatever the slot says."""
    _w(tmp_path, "cmd.c", """
        struct cmd { const char *name; int (*func)(char *arg); };
        struct file_ops { int (*read)(char *b, int n); };
        static int do_get(char *arg) { return arg[0]; }
        static int my_read(char *b, int n) { return b[n]; }
        static struct cmd cmdtab[] = {
        	{ "get", do_get },
        };
        static struct file_ops fops = { .read = my_read };
        struct outer { int tag; struct { int (*cbs[2])(char *, int); } inner; };
        static struct outer g_outer = { 1, { { my_read, 0 } } };
        int run_cmd(int i, char *a) { return cmdtab[i].func(a); }
        int do_read(char *b) { return fops.read(b, 3); }
    """)
    build(tmp_path, use_git=False)
    get = checks.declare(_db(tmp_path), "callers", "do_get", "arg is never empty")
    assert _line(tmp_path, "cmd.c", '{ "get", do_get },') in {
        c["lines"][0] for c in get["checks"] if c["lines"]}
    read = checks.declare(_db(tmp_path), "callers", "my_read", "n is below the size of b")
    lines = {c["lines"][0] for c in read["checks"] if c["lines"] and c["site_kind"] == "caller"}
    for needle in (".read = my_read", "{ my_read, 0 }", "fops.read(b, 3)"):
        assert _line(tmp_path, "cmd.c", needle) in lines, needle


def test_ifdef_bodies_of_one_static_are_one_function(tmp_path):
    _w(tmp_path, "tf.c", """
        #ifdef FAST
        static void rs_mult(const unsigned char *in, unsigned char *out) { out[0] = in[0]; }
        #else
        static void rs_mult(const unsigned char *in, unsigned char *out)
        {
        	out[0] = in[1];
        }
        #endif
        #ifdef CLEAN_STACK
        static int _tf_setup(const unsigned char *key, int keylen)
        #else
        int tf_setup(const unsigned char *key, int keylen)
        #endif
        {
        	unsigned char S[4];
        	rs_mult(key + keylen, S);
        	return S[0];
        }
    """)
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "rs_mult", "in has at least two bytes")
    assert _line(tmp_path, "tf.c", "rs_mult(key + keylen, S);") in {
        c["lines"][0] for c in rule["checks"] if c["lines"]}


def test_no_caller_warning_says_when_lines_were_ruled_out(tmp_path):
    _w(tmp_path, "a.c", "struct s { int next; };\nstatic int next(struct s *p) { return p->next; }\n"
                        "int f(struct s *p) { return p->next; }\n")
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "next", "p is never NULL here")
    q = _by_site(rule)["unlisted"]["question"]
    assert "ruled out" in q and "no other line in the tree spells" not in q


def test_files_outside_the_map_are_watched_like_code(tmp_path):
    _w(tmp_path, "lib.c", "int put(char *d, int n) { return d[n]; }\n")
    _w(tmp_path, "entry.S", "\tmov $4, %esi\n\tcall put\n")
    _w(tmp_path, "README.md", "put copies bytes\n")
    _w(tmp_path, "setup.cfg", "[entry]\ntool = lib:put\n")
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "put", "n is inside d")
    files = {c["site_file"] for c in rule["checks"] if c["site_kind"] == "unmapped"}
    assert {"entry.S", "setup.cfg"} <= files                 # assembly and config count
    asm = next(c for c in rule["checks"] if c["site_file"] == "entry.S")
    card = checks.show_check(_db(tmp_path), asm["id"])
    assert "call put" in card["source"]
    with pytest.raises(ValueError, match="entry.S"):
        checks.resolve_check(_db(tmp_path), asm["id"], "holds", "four bytes is inside d",
                             ["lib.c:1"])
    checks.resolve_check(_db(tmp_path), asm["id"], "holds", "four bytes is inside d",
                         ["entry.S:2"])
    # the file changes: no build needed to notice, and the verdict is void
    _edit(tmp_path, "entry.S", "mov $4,", "mov $4096,")           # the cited line is untouched
    after = checks.status(_db(tmp_path), rule["claim_id"])["rules"][0]
    assert next(c for c in after["checks"] if c["site_file"] == "entry.S")["status"] == "open"
    # a new file outside the map that uses it: a new check, without a build
    _w(tmp_path, "gen.inc", "X(put(buf, 99999))\n")
    after = checks.status(_db(tmp_path), rule["claim_id"])["rules"][0]
    assert "gen.inc" in {c["site_file"] for c in after["checks"]}


def test_git_ignored_generated_code_is_searched(tmp_path):
    import subprocess
    _w(tmp_path, "lib.py", "def handle(x, n):\n    return x[:n]\n")
    _w(tmp_path, ".gitignore", "gen/\n")
    _w(tmp_path, "gen/dispatch.txt.in", "handle(x, 10**9)\n")
    subprocess.run(["git", "init", "-q", "."], cwd=tmp_path, check=True)
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "handle", "n is below the limit")
    assert "gen/dispatch.txt.in" in {c["site_file"] for c in rule["checks"]}


@pytest.mark.parametrize("edit,who", [
    (("return n <= 16;", "return n <= 4096;"), "send_b"),            # through an ops table
])
def test_verdict_depends_on_what_a_slot_call_runs(tmp_path, edit, who):
    _w(tmp_path, "v.c", """
        struct ops { int (*validate)(int n); };
        static int validate16(int n) { return n <= 16; }
        static struct ops g_ops = { .validate = validate16 };
        int put(char *d, int n) { return d[n]; }
        int send_b(char *d, int n) { if (!g_ops.validate(n)) return -1; return put(d, n); }
    """)
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "put", "n is at most sixteen")
    site = _by_site(rule)[who]
    _settle(tmp_path, site)
    _edit(tmp_path, "v.c", *edit)
    build(tmp_path, use_git=False)
    assert _by_site(checks.status(_db(tmp_path))["rules"][0])[who]["status"] == "open"


def test_verdict_depends_on_unlinked_callees_and_decorators(tmp_path):
    _w(tmp_path, "p.py", """
        def guard(limit):
            def wrap(fn):
                def inner(buf, n):
                    if n > limit:
                        raise ValueError(n)
                    return fn(buf, n)
                return inner
            return wrap


        class Validator:
            def ok(self, n):
                return n <= 16


        def put(buf, n):
            return buf[:n]


        def send_a(v, buf, n):
            if not v.ok(n):
                return None
            return put(buf, n)


        @guard(16)
        def send_d(buf, n):
            return put(buf, n)
    """)
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "put", "n is at most sixteen")
    sites = _by_site(rule)
    for name in ("send_a", "send_d"):
        _settle(tmp_path, sites[name])
    _edit(tmp_path, "p.py", "return n <= 16", "return True")
    build(tmp_path, use_git=False)
    after = _by_site(checks.status(_db(tmp_path))["rules"][0])
    assert after["send_a"]["status"] == "open" and after["send_d"]["status"] == "holds"
    _settle(tmp_path, after["send_a"])
    _edit(tmp_path, "p.py", "@guard(16)", "@guard(4096)")
    build(tmp_path, use_git=False)
    after = _by_site(checks.status(_db(tmp_path))["rules"][0])
    assert after["send_d"]["status"] == "open" and after["send_a"]["status"] == "holds"


def test_types_behind_an_umbrella_header_are_part_of_the_verdict(tmp_path):
    _w(tmp_path, "proto.h", "struct pkt { char sname[64]; char file[128]; };\n")
    _w(tmp_path, "all.h", '#include "proto.h"\nint put(char *d, int n);\n')
    _w(tmp_path, "lib.c", '#include "all.h"\nint put(char *d, int n) { return d[n]; }\n')
    _w(tmp_path, "use.c", '#include "all.h"\nint use(struct pkt *p) { return put(p->sname, 63); }\n')
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "put", "n is inside the buffer")
    for check in rule["checks"]:
        _settle(tmp_path, check)
    _edit(tmp_path, "proto.h", "char sname[64];", "char sname[1];")
    build(tmp_path, use_git=False)
    assert checks.status(_db(tmp_path))["rules"][0]["state"] == "not validated"


def test_comment_and_blank_line_edits_keep_the_verdict(crepo):
    rule = _validated(crepo)
    _edit(crepo, "drv/b.c", "\treturn buf_copy(page, user, n);\n}\n\nint b_twice",
          "\t/* same call as before */\n\n\treturn buf_copy(page, user, n);\n}\n\nint b_twice")
    _edit(crepo, "core/buf.c", "\tmemcpy(dst, src, len);", "\t// copies\n\tmemcpy(dst, src, len);")
    build(crepo, use_git=False)
    data = checks.status(_db(crepo), rule["claim_id"])
    assert data["sync"]["reopened"] == 0 and data["rules"][0]["state"] == "validated"
    _edit(crepo, "drv/b.c", "buf_copy(page, user, n);\n}\n\nint b_twice",
          "buf_copy(page, user, n + 1);\n}\n\nint b_twice")
    build(crepo, use_git=False)
    assert checks.status(_db(crepo), rule["claim_id"])["sync"]["reopened"] == 1


def test_showing_other_lines_is_not_showing_the_call(tmp_path):
    filler = "\n".join(f"\tx += {i};" for i in range(300))
    _w(tmp_path, "big.c", "int sink(int v) { return v; }\n"
       f"int big(int x)\n{{\n\tif (x < 0) return -1;\n{filler}\n\tx = -5;\n\tx = sink(x);\n\treturn x;\n}}\n")
    build(tmp_path, use_git=False)
    check = checks.declare(_db(tmp_path), "callers", "sink", "v is never negative here")["checks"][0]
    checks.show_check(_db(tmp_path), check["id"], lines=(2, 6))
    with pytest.raises(ValueError, match="look at it first"):
        checks.resolve_check(_db(tmp_path), check["id"], "holds", "negative x returns early",
                             ["big.c:4"])
    checks.show_check(_db(tmp_path), check["id"])                # the default view: the call
    assert checks.resolve_check(_db(tmp_path), check["id"], "holds", "negative x returns early",
                                ["big.c:4"])["status"] == "holds"


def test_too_many_name_only_lines_cannot_be_waved_through(tmp_path, monkeypatch):
    monkeypatch.setattr(checks, "_TEXT_SITE_CAP", 3)
    body = "\n".join(f"void f{i}(void) {{ fp = tick; }}" for i in range(8))
    _w(tmp_path, "t.c", "static int tick(void) { return 1; }\nstatic int (*fp)(void);\n" + body + "\n")
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "tick", "it is never run before init")
    over = next(c for c in rule["checks"] if c["site_key"] == "text-overflow")
    checks.show_check(_db(tmp_path), over["id"])
    with pytest.raises(ValueError, match="cannot hold"):
        checks.resolve_check(_db(tmp_path), over["id"], "holds", "the rest look the same",
                             ["t.c:1"])
    wider = checks.declare(_db(tmp_path), "callers", "tick", "it is never run before init",
                           text_limit=50)
    assert wider["claim_id"] == rule["claim_id"]
    assert len([c for c in wider["checks"] if c["site_kind"] == "caller"
                and c["status"] != "gone"]) == 8
    assert not [c for c in wider["checks"] if c["site_key"] == "text-overflow"
                and c["status"] != "gone"]


def test_violated_cannot_be_overwritten_while_its_hypothesis_is_open(crepo):
    from engram.project.model import resolve_gap
    rule = checks.declare(_db(crepo), "callers", "buf_copy", RULE)
    site = _by_site(rule)["b_read"]
    done = _settle(crepo, site, "violated", "n is passed through unchecked")
    with pytest.raises(ValueError, match="hypothesis"):
        _settle(crepo, site, "holds", "on second thought it is fine")
    resolve_gap(_db(crepo), done["gap_id"], text="refuted: the caller clamps n",
                evidence=[f"drv/b.c:{site['lines'][0]}"])
    assert _settle(crepo, site, "holds", "the hypothesis was refuted")["status"] == "holds"


RAW2_SOL = """
    contract Upgradeable {
        function upgradeToAndCall(address impl, bytes calldata data) external {
            (bool ok,) = impl.delegatecall(data);
            require(ok);
        }
    }
    contract Pausable {
        bool private _paused;
        function paused() public view returns (bool p) { assembly { p := sload(_paused.slot) } }
        function pause() external { _paused = true; }
    }
    contract Vault is Upgradeable, Pausable {
        uint256 public totalShares;
        function deposit() external { require(!paused()); totalShares += 1; }
    }
    contract Mixin { function rescue(uint256 slot, uint256 v) external { assembly { sstore(slot, v) } } }
    contract VaultV2 is Vault, Mixin { }
"""


def test_raw_storage_of_every_contract_sharing_the_storage_but_not_view_code(tmp_path):
    _w(tmp_path, "V.sol", RAW2_SOL)
    build(tmp_path, use_git=False)
    sites = _by_site(checks.declare(_db(tmp_path), "writers", "totalShares", "shares only grow"))
    assert {"Vault.deposit", "Upgradeable.upgradeToAndCall", "Mixin.rescue"} <= set(sites)
    paused = _by_site(checks.declare(_db(tmp_path), "writers", "_paused", "only pause() sets it"))
    assert "Pausable.paused" not in paused and "Vault.deposit" not in paused
    assert "Pausable.pause" in paused


def test_solidity_names_bind_inside_their_own_contract_family(tmp_path):
    """Every contract has its own `auth`. Uses in unrelated contracts, and
    `engine.lock(...)` calls, are not uses of THIS modifier."""
    _w(tmp_path, "A.sol", """
        contract Wards { modifier auth { require(msg.sender != address(0)); _; } }
        contract Clip is Wards {
            uint256 internal locked;
            modifier lock { require(locked == 0); locked = 1; _; locked = 0; }
            function kick() external auth lock { }
        }
        contract Other {
            modifier auth { _; }
            modifier lock { _; }
            function f() external auth lock { }
        }
        interface IEngine { function lock(uint256 x) external; }
        contract User { function g(IEngine engine) external { engine.lock(1); } }
    """)
    build(tmp_path, use_git=False)
    for subject in ("Wards.auth", "Clip.lock"):
        rule = checks.declare(_db(tmp_path), "callers", subject, "the caller is known")
        assert {c["site_in"] for c in rule["checks"] if c["site_kind"] == "caller"} \
            == {"A.sol::Clip.kick"}, subject


def test_implicit_python_protocol_methods_are_announced(tmp_path):
    _w(tmp_path, "b.py", "class Box:\n    def __getitem__(self, k):\n        return k\n\n\n"
                         "def use(b):\n    return b[10 ** 9]\n")
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "Box.__getitem__", "k is a small index")
    notes = [c["question"] for c in rule["checks"] if c["site_key"] == "implicit"]
    assert notes and "obj[k]" in notes[0] and "NOT listed" in notes[0]


def test_one_line_recursion_and_deep_macro_chain(tmp_path):
    _w(tmp_path, "r.c", "int walk(int n) { return n ? walk(n - 1) : 0; }\n"
                        "int put(char *d, int n) { return d[n]; }\n"
                        "#define L1(d) put((d), 9)\n#define L2(d) L1(d)\n#define L3(d) L2(d)\n"
                        "#define L4(d) L3(d)\n#define L5(d) L4(d)\n#define L6(d) L5(d)\n"
                        "int deep(char *d) { return L6(d); }\n")
    build(tmp_path, use_git=False)
    walk = checks.declare(_db(tmp_path), "callers", "walk", "n is small and positive")
    assert [c["how"][0]["relation"] for c in walk["checks"] if c["lines"] == [1]] == ["recursion"]
    put = checks.declare(_db(tmp_path), "callers", "put", "n is below the size of d")
    assert "deep" in _by_site(put)


# -- found by a fourth cold attack on 2026-11-17 -------------------------------------------

def test_an_invariant_can_be_fully_validated(solrepo):
    """Every check must accept a verdict, the last one included."""
    rule = checks.declare(_db(solrepo), "writers", "owner", "only the owner hands it over")
    for check in rule["checks"]:
        card = checks.show_check(_db(solrepo), check["id"])
        assert card["source"], check["site_kind"]
        checks.resolve_check(_db(solrepo), check["id"], "holds", "the writer checks the sender",
                             [f"{card['site_file']}:{card['lines'][0]}"])
    done = checks.rule(_db(solrepo), rule["claim_id"])
    assert done["state"] == "validated" and done["claim_status"] == "active"
    assert checks.next_check(_db(solrepo))["status"] == "empty"


def test_python_dedent_out_of_a_guard_voids_the_verdict(tmp_path):
    _w(tmp_path, "buf.py", """
        LIMIT = 16


        def put(buf, data, n):
            buf[:n] = data[:n]


        def caller(buf, data, n):
            if n <= LIMIT:
                print(n)
                put(buf, data, n)
    """)
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "put", "n is at most LIMIT")
    guard = _line(tmp_path, "buf.py", "if n <= LIMIT:")
    for check in rule["checks"]:
        checks.show_check(_db(tmp_path), check["id"])
        # the verdict cites the guard, not the call: only the fingerprint can see the move
        checks.resolve_check(_db(tmp_path), check["id"], "holds", "the call sits under the guard",
                             [f"buf.py:{guard}"])
    _edit(tmp_path, "buf.py", "        put(buf, data, n)\n", "    put(buf, data, n)\n")
    build(tmp_path, use_git=False)
    assert checks.status(_db(tmp_path))["rules"][0]["state"] == "not validated"


def test_alias_macro_defined_under_several_if_branches(tmp_path):
    """The map keeps one definition of a macro. Both targets get its users."""
    _w(tmp_path, "util.c", "int to_ull(const char *s) { return s[0]; }\n"
                           "int to_ul(const char *s) { return s[1]; }\n")
    _w(tmp_path, "util.h", "int to_ull(const char *s);\nint to_ul(const char *s);\n"
                           "#if BIG\n#define to_flags to_ull\n#else\n#define to_flags to_ul\n#endif\n")
    _w(tmp_path, "parse.c", '#include "util.h"\nint parse(const char *s) { return to_flags(s); }\n')
    build(tmp_path, use_git=False)
    for subject in ("to_ull", "to_ul"):
        rule = checks.declare(_db(tmp_path), "callers", subject, "s is never empty")
        assert ("parse.c", 2) in {(c["site_file"], c["lines"][0])
                                  for c in rule["checks"] if c["lines"]}, subject
        assert not [c for c in rule["checks"] if c["site_file"] == "util.h"]   # the #define


def test_class_handed_on_as_a_value_is_a_constructor_site(tmp_path):
    _w(tmp_path, "pkg/__init__.py", "from .core import Vault as Safe\n")
    _w(tmp_path, "pkg/core.py", "class Vault:\n    def __init__(self, owner, cap):\n        self.cap = cap\n")
    _w(tmp_path, "pkg/users.py", """
        from collections import defaultdict

        from pkg import Safe
        from pkg.core import Vault


        def a():
            return Safe("o", 3)


        def b():
            return defaultdict(Vault)


        def c(make):
            return make(factory=Vault)


        K2 = Vault
        TABLE = {"vault": Vault}


        def typed(v: Vault) -> Vault:
            return v if isinstance(v, Vault) else None
    """)
    _w(tmp_path, "T.sol", "contract Token { constructor(uint256 c) { c; } }\n"
                          "contract F { function f() external pure returns (bytes memory) "
                          "{ return type(Token).creationCode; } }\n")
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "Vault.__init__", "cap is never negative")
    lines = {c["lines"][0] for c in rule["checks"] if c["site_file"] == "pkg/users.py"}
    for needle in ('return Safe("o", 3)', "defaultdict(Vault)", "make(factory=Vault)",
                   "K2 = Vault", '{"vault": Vault}'):
        assert _line(tmp_path, "pkg/users.py", needle) in lines, needle
    for needle in ("def typed(v: Vault)", "isinstance(v, Vault)", "from pkg.core import Vault"):
        assert _line(tmp_path, "pkg/users.py", needle) not in lines, needle
    assert [c for c in rule["checks"] if c["site_key"] == "implicit-ctor"]
    sol = checks.declare(_db(tmp_path), "callers", "Token.constructor", "c is never zero")
    assert 2 in {c["lines"][0] for c in sol["checks"] if c["site_file"] == "T.sol" and c["lines"]}


def test_verdict_follows_what_a_macro_calls_and_a_property(tmp_path):
    _w(tmp_path, "m.c", """
        static int validate_len(int n) { return n <= 16; }
        #define CHECK_LEN(n) validate_len(n)
        int put(char *d, int n) { return d[n]; }
        int send(char *d, int n) { if (!CHECK_LEN(n)) return -1; return put(d, n); }
    """)
    _w(tmp_path, "p.py", """
        class Policy:
            @property
            def cap(self):
                return 16


        def put(buf, n):
            return buf[:n]


        def send(policy, buf, n):
            if n <= policy.cap:
                return put(buf, n)
    """)
    build(tmp_path, use_git=False)
    c_rule = checks.declare(_db(tmp_path), "callers", "m.c::put", "n is at most sixteen")
    py_rule = checks.declare(_db(tmp_path), "callers", "p.py::put", "n is at most sixteen")
    for rule in (c_rule, py_rule):
        for check in rule["checks"]:
            _settle(tmp_path, check)
    _edit(tmp_path, "m.c", "return n <= 16;", "return n <= 4096;")
    _edit(tmp_path, "p.py", "return 16", "return 4096")
    build(tmp_path, use_git=False)
    states = {r["about"]: r["state"] for r in checks.status(_db(tmp_path))["rules"]}
    assert states == {"m.c::put": "not validated", "p.py::put": "not validated"}


def test_outside_file_verdict_needs_a_shown_line_and_ledger_seen_is_not_showing(tmp_path, monkeypatch):
    from engram.cli import main
    body = "; generated table, not C\n" + "".join(f"call put ; len = {i}\n" for i in range(600))
    _w(tmp_path, "lib.c", "int put(char *d, int n) { return d[n]; }\n"
                          "int big(char *d)\n{\n" + "\td[0] = 1;\n" * 300 + "\treturn put(d, 1);\n}\n")
    (tmp_path / "gen.inc").write_text(body)
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "put", "n is inside d")
    gen = next(c for c in rule["checks"] if c["site_file"] == "gen.inc")
    card = checks.show_check(_db(tmp_path), gen["id"])
    assert "more use(s) not shown" in card["source"]
    with pytest.raises(ValueError, match="never shown"):
        checks.resolve_check(_db(tmp_path), gen["id"], "holds", "every length is small",
                             ["gen.inc:590"])
    checks.show_check(_db(tmp_path), gen["id"], lines=(585, 595))
    assert checks.resolve_check(_db(tmp_path), gen["id"], "violated",
                                "length 588 is far past the buffer",
                                ["gen.inc:590"])["status"] == "violated"
    # `engram ledger seen` is the agent's word, not a display
    big = next(c for c in rule["checks"] if c["site_in"] == "lib.c::big")
    checks.show_check(_db(tmp_path), big["id"])
    monkeypatch.chdir(tmp_path)
    assert main(["ledger", "seen", "lib.c:1-400"]) == 0
    with pytest.raises(ValueError, match="never shown"):
        checks.resolve_check(_db(tmp_path), big["id"], "holds", "index one is inside d",
                             ["lib.c:150"])


def test_definition_header_on_two_lines_is_not_recursion(tmp_path):
    _w(tmp_path, "s.c", "void\nstr_reserve(char *p, int n)\n{\n\tp[n] = 0;\n}\n"
                        "void\nuse(char *p)\n{\n\tstr_reserve(p, 4);\n}\n")
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "str_reserve", "n is inside p")
    assert [c["lines"] for c in rule["checks"] if c["site_kind"] == "caller"] == [[9]]


def test_conditional_static_copy_does_not_hide_the_caller(tmp_path):
    _w(tmp_path, "compat.c", "int my_strlcpy(char *d, const char *s, int n) { return d[n] + s[0]; }\n")
    _w(tmp_path, "user.c", "#ifndef HAVE_STRLCPY\n"
                           "static int my_strlcpy(char *d, const char *s, int n) { return n; }\n"
                           "#endif\nint f(char *d) { return my_strlcpy(d, \"x\", 4096); }\n")
    _w(tmp_path, "always.c", "static int my_strlcpy(char *d, const char *s, int n) { return n; }\n"
                             "int g(char *d) { return my_strlcpy(d, \"x\", 1); }\n")
    build(tmp_path, use_git=False)
    rule = checks.declare(_db(tmp_path), "callers", "compat.c::my_strlcpy", "n is inside d")
    files = {c["site_file"] for c in rule["checks"] if c["site_kind"] == "caller"}
    assert "user.c" in files and "always.c" not in files
    assert any(r[0] == "always.c" for r in rule["ruled_out"])
    assert "ruled out as something else" in checks.render_rule(rule)


def test_other_language_and_strings_that_run(tmp_path):
    _w(tmp_path, "l.c", "static int error(int c) { return c; }\nint f(void) { return error(1); }\n")
    _w(tmp_path, "t.lua", "error('boom')\nerror('again')\n")
    _w(tmp_path, "p.py", "class Sink:\n    def put(self, b, d, n):\n        return b\n\n\n"
                         "def show(sink, b, d):\n"
                         '    return f"""\n    {sink.put(b, d, 8)}\n    """\n')
    _w(tmp_path, "run.sh", 'get_val() { echo "$1"; }\nX="$(get_val $IP)"\n')
    build(tmp_path, use_git=False)
    c_rule = checks.declare(_db(tmp_path), "callers", "error", "c is a known code")
    assert {c["site_file"] for c in c_rule["checks"] if c["site_kind"] == "caller"} == {"l.c"}
    assert any(r[2] == "another language" for r in c_rule["ruled_out"])
    py = checks.declare(_db(tmp_path), "callers", "Sink.put", "n is inside b")
    assert _line(tmp_path, "p.py", "{sink.put(b, d, 8)}") in {
        c["lines"][0] for c in py["checks"] if c["lines"]}
    sh = checks.declare(_db(tmp_path), "callers", "get_val", "the argument is an address")
    assert 2 in {c["lines"][0] for c in sh["checks"] if c["lines"]}


DEEP_SOL = """
    contract Deep {
        uint256 public total;
        mapping(uint256 => uint256) internal cache;
        function set(uint256 v) external { total = v; }
        function _d() internal { assembly { sstore(0, 1) } }
        function d1() internal { _d(); }
        function d2() internal { d1(); }
        function d3() internal { d2(); }
        function d4() internal { d3(); }
        function d5() external { d4(); }
        function transientOnly() external { assembly { tstore(0, 1) } }
    }
"""


def test_raw_storage_reach_goes_deep_and_transient_storage_is_not_storage(tmp_path):
    _w(tmp_path, "D.sol", DEEP_SOL)
    build(tmp_path, use_git=False)
    sites = _by_site(checks.declare(_db(tmp_path), "writers", "total", "total never goes down"))
    assert {"Deep.set", "Deep._d", "Deep.d5", "unlisted"} <= set(sites)
    assert "Deep.transientOnly" not in sites
