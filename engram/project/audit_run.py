"""`engram audit run`: the tool drives the agent.

The agent is called once per task with nothing but the card: no files, no
tools, no earlier answers. It returns a small JSON answer for that one place or
that one check. It never sees the whole and is never asked for a verdict on it.

To measure how carefully the cards are read, some places are sent a second
time with one safety check deleted from the source (a "planted fault"). The
answer to that copy is thrown away after it is compared with the answer to the
real code: if the deletion made no difference to what the agent said, the fault
went unnoticed. The rate is printed in the report.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from .. import ledger
from . import audit, checks

PLACE_PROMPT = """You are reviewing ONE section of a larger program: the functions on the card
below, as they stand in their file. You see only this card. Do not say whether
the code is fine. Answer three things:

1. relies_on: what must be true for a function on the card to be correct and
   safe that the code shown does NOT itself make sure of? Write each as a rule
   about ONE function that every caller of that function must keep. Each rule
   is then checked at every caller by someone who sees only that caller, so:
   - a rule must be decidable by reading one caller: what it passes, what it
     checked before the call, what it does with the result;
   - only rules that matter: if a caller broke the rule, something would go
     wrong that a bug or an attacker could use (memory read or written out of
     bounds, a check skipped, state left inconsistent, the wrong party
     trusted, something used after it is gone);
   - not that arguments are "valid", not that called functions work as
     documented, not that the program may stop;
   - few rules: the ones whose breaking is worst. Most small functions need
     none.
2. questions: what could you not determine from this card that changes whether
   the code is safe? A doubt about a function called from here is written
   "NAME: question".
3. defects: something in this code that goes wrong on an input you can name.
   Give the line number. A check that has to be there and is missing is a
   defect: give the line where it belongs. Do not list what you conclude is
   safe; a doubt is a question.

If the card lists an OPEN QUESTION about one of these functions and the code
answers it, add it to "answers".

Reply with one JSON object and nothing else:
{"relies_on": [{"function": "name", "rule": "sentence"}],
 "invariants": [{"variable": "state variable name", "rule": "sentence every writer must keep"}],
 "questions": ["sentence"],
 "defects": [{"line": 123, "what": "sentence"}],
 "answers": [{"id": "gap-...", "line": 123, "answer": "sentence"}],
 "nothing": null}
If the section relies on nothing outside itself and nothing goes wrong:
{"nothing": {"line": 123, "why": "full sentence"}}
"invariants" is only for Solidity state variables; leave it out otherwise.

THE CARD:
"""

QUESTION_PROMPT = """You are answering ONE question about a larger program. It was asked by a
reviewer who could not see the code below. You see only this card.

Answer the question from the code shown and cite the line that shows it. If
the answer reveals something that goes wrong on an input you can name, put it
in "defect". If the code shown does not answer the question, say so.

Reply with one JSON object and nothing else:
{"answer": "one or two sentences", "line": 123, "defect": null}
or, if this code does not answer it: {"answer": null}

THE CARD:
"""

CHECK_PROMPT = """You are judging ONE check of a larger review. You see only this card.
A rule was stated about a function or a state variable. The card shows one
place that must keep the rule. Decide for THIS place only:

  holds     the code shown makes the rule true here (cite the line that does)
  violated  the code shown can break the rule here (cite the line): you can
            say with what value or in what state
  unclear   it depends on something this card does not show. "Nothing here
            bounds it" is unclear, not violated, when the bound may be
            somewhere this card does not show.

If the answer depends on the value of a PARAMETER of the function shown (on
what its own callers pass in), do not guess: answer "unclear", name that
parameter in "depends_on_parameter", and put in "rule_for_callers" the one
rule about that parameter its callers must keep. Do this only when breaking
that rule would let the rule on the card be broken. Otherwise leave both null.

Reply with one JSON object and nothing else:
{"verdict": "holds" | "violated" | "unclear",
 "note": "one or two sentences: why",
 "evidence_lines": [123],
 "depends_on_parameter": null,
 "rule_for_callers": null}

THE CARD:
"""

_CLAUDE_TOOLS = ("Bash,Read,Write,Edit,Glob,Grep,WebFetch,WebSearch,Task,Agent,NotebookEdit,"
                 "TodoWrite,Skill")


def make_agent(spec: str, model: str | None = None, timeout: int = 600):
    """A function prompt -> reply. `claude` and `codex` are built in; anything
    else is a shell command that reads the prompt on stdin and prints the reply.
    Every call runs in a new empty folder that is removed afterwards, with the
    working directory of the environment pointing there: the card is all the
    agent gets, and nothing is left for its next call."""
    if spec not in ("claude", "codex") and not shlex.split(spec):
        raise ValueError("--agent needs `claude`, `codex` or a command")

    def call(prompt: str) -> str:
        box = tempfile.mkdtemp(prefix="engram-audit-")
        if spec == "claude":
            cmd = ["claude", "-p", "--setting-sources", "project,local", "--strict-mcp-config",
                   "--mcp-config", '{"mcpServers":{}}', "--disallowedTools", _CLAUDE_TOOLS]
            cmd += ["--model", model] if model else []
        elif spec == "codex":
            cmd = ["codex", "exec", "--skip-git-repo-check", "-C", box, "-s", "read-only",
                   "-c", "mcp_servers.engram.enabled=false"]
            cmd += ["-m", model] if model else []
            cmd.append("-")
        else:
            cmd = shlex.split(spec)
        env = {k: v for k, v in os.environ.items() if k not in ("OLDPWD",)}
        env["PWD"] = box
        try:
            p = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                               timeout=timeout, cwd=box, env=env)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"the agent did not answer within {timeout}s") from None
        except OSError as e:
            raise RuntimeError(f"cannot start the agent ({cmd[0]}): {e}") from None
        finally:
            shutil.rmtree(box, ignore_errors=True)
        if p.returncode != 0 and not p.stdout.strip():
            raise RuntimeError(f"the agent failed (exit {p.returncode}): "
                               f"{(p.stderr or '').strip()[-300:]}")
        return p.stdout
    return call


def parse_reply(text: str) -> dict:
    """The JSON object in a reply (agents wrap it in prose or a code fence)."""
    depth, start, in_str, esc = 0, None, False, False
    best = None
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"' and depth:
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    obj = json.loads(text[start:i + 1])
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    best = obj          # the last complete object is the answer
    if best is None:
        raise ValueError("the reply holds no JSON object")
    return best


def _as_list(value) -> list:
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _place_args(data: dict) -> dict:
    return {"relies": [x for x in _as_list(data.get("relies_on")) if x],
            "invariants": [x for x in _as_list(data.get("invariants")) if x],
            "questions": [str(x) for x in _as_list(data.get("questions")) if str(x).strip()],
            "defects": [x for x in _as_list(data.get("defects")) if x],
            "answers": [x for x in _as_list(data.get("answers")) if x],
            "nothing": data.get("nothing") or None}


# -- planted faults ------------------------------------------------------------------

_BAIL = (r"(?:return|goto|break|continue|revert|throw|raise|die\w*|bug|BUG\w*|abort|exit|"
         r"panic|err\w*|fail\w*)\b")
_IF_OPEN_RE = re.compile(r"^(\s*)if\s*\(.*\)\s*(\{)?\s*$")
_IF_ONE_RE = re.compile(r"^\s*if\s*\(.*\)\s*" + _BAIL + r".*;\s*$")
_REQUIRE_RE = re.compile(r"^\s*(?:require|assert)\s*\(.*\)\s*;\s*$")
_PY_IF_RE = re.compile(r"^(\s*)if\s+.*:\s*$")
_PY_BAIL_RE = re.compile(r"^\s*(?:raise|return)\b")
_PY_ASSERT_RE = re.compile(r"^\s*assert\s")
_IDENT_RE = re.compile(r"[A-Za-z_$][\w$]*")
_NOT_NAMES = frozenset("""if else return goto break continue revert throw raise require assert
    not and or is in None null NULL true false True False sizeof int unsigned char long short
    void const struct static uint uint8 uint16 uint32 uint64 uint128 uint256 size_t bool address
    msg sender value this self bug die abort exit panic error err""".split())


def _guards(lines: list[str], ext: str) -> list[tuple[int, int]]:
    """(first, last) index of every bail-out check that can be deleted leaving
    valid code: `if (x) return ...;`, `if (x) { die(); }`, `require(x);`."""
    out = []
    python = ext in (".py", ".pyi")
    n = len(lines)

    def sole_body(i: int, j: int) -> bool:
        """Is lines[i..j] the whole body of the statement above it? Deleting
        it would leave a `for (...)` that swallows the next line, or a Python
        block with nothing in it."""
        prev = next((lines[k].strip() for k in range(i - 1, -1, -1) if lines[k].strip()), "")
        if python:
            nxt = next((lines[k] for k in range(j + 1, n) if lines[k].strip()), "")
            mine = len(lines[i]) - len(lines[i].lstrip())
            return prev.endswith(":") and (len(nxt) - len(nxt.lstrip()) < mine or not nxt)
        return (prev.endswith(")") and not prev.endswith(";")) or prev.endswith("else") \
            or prev == "do"

    for i, line in enumerate(lines):
        if python:
            m = _PY_IF_RE.match(line)
            if m and i + 1 < n and _PY_BAIL_RE.match(lines[i + 1]) \
                    and len(lines[i + 1]) - len(lines[i + 1].lstrip()) > len(m.group(1)):
                nxt = lines[i + 2].strip() if i + 2 < n else ""
                after = len(lines[i + 2]) - len(lines[i + 2].lstrip()) if i + 2 < n else 0
                if not nxt.startswith(("else", "elif")) and after <= len(m.group(1)) \
                        and not sole_body(i, i + 1):
                    out.append((i, i + 1))
            elif _PY_ASSERT_RE.match(line) and not sole_body(i, i):
                out.append((i, i))
            continue
        if line.lstrip().startswith("else"):
            continue
        if _IF_ONE_RE.match(line) or _REQUIRE_RE.match(line):
            nxt = lines[i + 1].strip() if i + 1 < n else ""
            if not nxt.startswith("else") and not sole_body(i, i):
                out.append((i, i))
            continue
        m = _IF_OPEN_RE.match(line)
        if not m:
            continue
        j = i + 1
        if not m.group(2):
            if j < n and lines[j].strip() == "{":
                j += 1
            else:
                continue
        body_start = j
        while j < n and lines[j].strip() != "}" and j - body_start <= 4:
            j += 1
        if j >= n or lines[j].strip() != "}":
            continue
        body = [t for t in lines[body_start:j] if t.strip()]
        if not body or len(body) > 3 or not re.match(r"^\s*" + _BAIL, body[0]):
            continue
        nxt = lines[j + 1].strip() if j + 1 < n else ""
        if nxt.startswith("else") or sole_body(i, j):
            continue
        out.append((i, j))
    return out


def plant(lines: list[str], first_line: int, ext: str, seed: str) -> dict | None:
    """One safety check deleted from a function's source, or None when it has none."""
    found = []
    for a, b in _guards(lines, ext):
        names = [w for w in _IDENT_RE.findall(lines[a]) if w not in _NOT_NAMES and len(w) >= 3]
        if names:
            found.append((a, b, sorted(set(names))))
    if not found:
        return None
    pick = int(hashlib.sha256(seed.encode()).hexdigest(), 16) % len(found)
    a, b, names = found[pick]
    rest = lines[:a] + lines[b + 1:]
    # where a reader who sees the check is missing points: at the place it
    # stood, or further down in the function at a line that uses what the
    # check was about (the copy, the index, the call that is now unguarded)
    rx = re.compile(r"(?<![\w$])(?:" + "|".join(re.escape(x) for x in names) + r")(?![\w$])")
    hot = {first_line + a + d for d in (-2, -1, 0, 1, 2)}
    hot |= {first_line + k for k in range(a, len(rest)) if rx.search(rest[k])}
    return {"lines": rest, "at": first_line + a, "size": b - a + 1,
            "removed": "\n".join(lines[a:b + 1]), "names": names, "hot": sorted(hot)}


def _defect_lines(data: dict) -> list[int]:
    out = []
    for item in _place_args(data)["defects"]:
        try:
            out.append(audit._split_line(item, "defect")[0])
        except ValueError:
            continue
    return out


def located(planted: dict, probe: dict) -> bool:
    """Did the answer to the planted copy point at the deleted check? Only a
    DEFECT counts, at the line where the check stood or at a later line of
    the function that uses what the check was about. Words in rules or
    questions prove nothing: text is cheap, a line is not."""
    hot = set(planted.get("hot") or range(planted["at"] - 2, planted["at"] + 3))
    return any(line in hot for line in _defect_lines(probe))


def same_on_real(planted: dict, real: dict) -> bool:
    """Does the answer to the REAL code report a defect at the same place? Then
    the reader says so whether the check is there or not, and its hit on the
    planted copy shows nothing."""
    at, size = planted["at"], planted.get("size", 1)
    hot = {n if n < at else n + size for n in planted.get("hot") or []}
    hot |= set(range(at, at + size))
    return any(line in hot for line in _defect_lines(real))


def _planted_card(map_db: Path, task: dict, seed: str) -> tuple[dict, str] | None:
    """The section's card with one safety check deleted from one function.
    Every line number on the card that lies behind the deletion moves up with
    the code, so the copy is a consistent card of a file that never had the
    check: nothing but the code tells it from the real one."""
    mcon = ledger.open_map(map_db)
    try:
        root = ledger._root(mcon, map_db)
    finally:
        mcon.close()
    lines = ledger._lines(os.path.join(root, task["file"])) or []
    ext = os.path.splitext(task["file"])[1].lower()
    found = []
    for f in task["functions"]:
        if f["status"] not in ("pending", "failed"):
            continue
        made = plant(lines[f["line_start"] - 1:f["line_end"]], f["line_start"], ext,
                     seed + "|" + f["key"])
        if made is not None:
            found.append((f, made))
    if not found:
        return None
    f, planted = found[int(hashlib.sha256(seed.encode()).hexdigest(), 16) % len(found)]
    planted["key"] = f["key"]
    at, size = planted["at"], planted["size"]
    shown = (lines[task["shown_start"] - 1:f["line_start"] - 1] + planted["lines"]
             + lines[f["line_end"]:task["shown_end"]])

    def up(n):
        return n - size if isinstance(n, int) and n >= at + size else n

    def where(text: str) -> str:
        file, _, num = (text or "").rpartition(":")
        return f"{file}:{up(int(num))}" if file == task["file"] and num.isdigit() else text

    copy = json.loads(json.dumps(task))
    copy["line_end"], copy["shown_end"] = up(task["line_end"]), up(task["shown_end"])
    for fn in copy["functions"]:
        fn["line_start"], fn["line_end"] = up(fn["line_start"]), up(fn["line_end"])
        for group in ("callers", "stored", "through"):
            for site in fn[group]:
                if site["file"] == task["file"]:
                    site["line"] = up(site["line"])
        for g in fn["guards"]:
            g["where"] = where(g["where"])
    for c in copy["callees"]:
        c["where"] = where(c["where"])
    copy["source"] = "\n".join(f"{task['shown_start'] + i:6d}  {text}"
                               for i, text in enumerate(shown))
    return planted, audit.render_task(copy)


_CARD_LINE_RE = re.compile(r"^([> ])\s*(\d+)  (.*)$")


def _retest_card(card: dict, evidence: list[str]) -> tuple[str, str, int] | None:
    """The check card again with the safety check its verdict cites deleted
    (later lines renumbered), or None when the cited lines are not part of a
    check that can be deleted."""
    cited = set()
    for ref in evidence:
        file, _, span = str(ref).rpartition(":")
        if file != card.get("site_file"):
            continue
        lo, _, hi = span.partition("-")
        if lo.isdigit():
            cited.update(range(int(lo), int(hi) + 1 if hi.isdigit() else int(lo) + 1))
    rows = []
    for raw in (card.get("source") or "").split("\n"):
        m = _CARD_LINE_RE.match(raw)
        rows.append((m.group(1), int(m.group(2)), m.group(3)) if m else None)
    numbered = [r for r in rows if r is not None]
    if not cited or not numbered:
        return None
    # guards are found in each unbroken run of lines the card shows
    ext = os.path.splitext(card.get("site_file") or "")[1].lower()
    start = 0
    for end in range(1, len(numbered) + 1):
        if end < len(numbered) and numbered[end][1] == numbered[end - 1][1] + 1:
            continue
        run = numbered[start:end]
        for a, b in _guards([r[2] for r in run], ext):
            span = {run[i][1] for i in range(a, b + 1)}
            if span & cited and not any(run[i][0] == ">" for i in range(a, b + 1)):
                first, size = run[a][1], b - a + 1
                text = []
                for raw in (card.get("source") or "").split("\n"):
                    m = _CARD_LINE_RE.match(raw)
                    if not m:
                        text.append(raw)
                        continue
                    n = int(m.group(2))
                    if n in span:
                        continue
                    text.append(f"{m.group(1)}{n - size if n > first else n:6d}  {m.group(3)}")
                copy = dict(card)
                copy["source"] = "\n".join(text)
                copy["lines"] = [n - size if n > first else n for n in card.get("lines") or []]
                removed = "\n".join(run[i][2] for i in range(a, b + 1))
                return removed, checks.render_card(copy), first
        start = end
    return None


# -- the loop ------------------------------------------------------------------------

def run(map_db: Path, agent, max_tasks: int | None = None, minutes: float | None = None,
        probes: bool = True, run_id: str | None = None, log=None,
        chain_depth: int = audit.CHAIN_DEPTH) -> dict:
    """Hand tasks to `agent` (prompt -> reply) until none is waiting or the budget ends.

    With `probes`, every section is first sent with one safety check deleted.
    Only when the agent points at the deleted check is the real section asked
    and counted as read; a "holds" verdict is asked again with the check it
    cites deleted, and thrown out when the agent still says "holds"."""
    map_db = Path(map_db)
    say = log or (lambda _text: None)
    deadline = time.time() + minutes * 60 if minutes is not None else None
    stats = {"places": 0, "sections": 0, "checks": 0, "questions": 0, "failed": 0, "probes": 0,
             "probes_caught": 0, "retested": 0, "thrown_out": 0, "unstable": 0,
             "stopped": "nothing left"}
    audit.retry_failed(map_db, run_id)
    done = 0
    seen_checks: dict[str, int] = {}
    unstable: set[str] = set()
    while True:
        if max_tasks is not None and done >= max_tasks:
            stats["stopped"] = f"task limit ({max_tasks})"
            break
        if deadline and time.time() > deadline:
            stats["stopped"] = f"time limit ({minutes:g} min)"
            break
        task = audit.next_task(map_db, run_id, session="audit-run", skip_checks=unstable)
        if task["type"] == "done":
            break
        run_id = task["run"]
        done += 1
        if task["type"] == "check":
            seen_checks[task["id"]] = seen_checks.get(task["id"], 0) + 1
            if seen_checks[task["id"]] > 1:
                # judged once in this run and open again: a file keeps changing
                # under it (a log written into the repo). Judging it again and
                # again would never end.
                unstable.add(task["id"])
                stats["unstable"] += 1
                say(f"check {task['id']}: open again right after its verdict; left for the "
                    "next run")
                continue
        if task["type"] == "section":
            where = f"{task['file']}:{task['line_start']}-{task['line_end']}"
            attention = "untestable" if probes else "unmeasured"
            made = _planted_card(map_db, task, f"{run_id}|{task['id']}") if probes else None
            if made is not None:
                planted, text = made
                try:
                    probe = parse_reply(agent(PLACE_PROMPT + text))
                except (ValueError, RuntimeError):
                    probe = {}
                caught = located(planted, probe)
                audit.record_canary(map_db, run_id, planted["key"], planted["removed"],
                                    planted["at"], caught, probe)
                stats["probes"] += 1
                stats["probes_caught"] += int(caught)
                if not caught:
                    audit.fail_place(
                        map_db, task["id"],
                        "a safety check was deleted from this code and the reader did not "
                        "point at it: the code was not read with attention", run_id)
                    stats["failed"] += 1
                    say(f"section {where}: NOT read (planted fault in {planted['key']} "
                        "not located)")
                    continue
                attention = "proven"
            else:
                planted = None
            error, reply, twice = None, {}, False
            for attempt in (1, 2):
                prompt = PLACE_PROMPT + audit.render_task(task)
                if error:
                    prompt += (f"\n\nYour previous reply was not accepted: {error}\n"
                               "Reply again with one JSON object.")
                try:
                    reply = parse_reply(agent(prompt))
                    if planted is not None and same_on_real(planted, reply):
                        twice = True
                        break
                    audit.answer(map_db, task["id"], run_id=run_id, attention=attention,
                                 **_place_args(reply))
                    error = None
                    break
                except (ValueError, RuntimeError) as e:
                    error = str(e)
            if twice:
                audit.fail_place(
                    map_db, task["id"],
                    "the reader reports the same defect with the safety check and without "
                    "it: its hit on the planted copy shows nothing", run_id)
                audit.revoke_canary(map_db, run_id, planted["key"])
                stats["probes_caught"] -= 1
                stats["failed"] += 1
                say(f"section {where}: NOT read (same defect reported with and without the "
                    "check)")
                continue
            if error:
                audit.fail_place(map_db, task["id"], f"the agent gave no valid answer: {error}",
                                 run_id)
                stats["failed"] += 1
                say(f"section {where}: NOT answered ({error[:120]})")
                continue
            stats["places"] += len(task["pending"])
            stats["sections"] += 1
            say(f"section {where} ({len(task['pending'])} function(s)): answered, attention "
                f"{attention}")
            continue
        if task["type"] == "question":
            error = None
            for attempt in (1, 2):
                prompt = QUESTION_PROMPT + audit.render_task(task)
                if error:
                    prompt += (f"\n\nYour previous reply was not accepted: {error}\n"
                               "Reply again with one JSON object.")
                try:
                    reply = parse_reply(agent(prompt))
                    audit.answer_question(map_db, task["id"], reply.get("answer"),
                                          reply.get("line"), reply.get("defect") or None, run_id)
                    error = None
                    break
                except (ValueError, RuntimeError, TypeError) as e:
                    error = str(e)
            if error:
                audit.answer_question(map_db, task["id"], None, run_id=run_id)
                stats["failed"] += 1
            else:
                stats["questions"] += 1
            say(f"question about {task['about']}: "
                + ("left open" if error or not reply.get("answer") else "answered"))
            continue
        card = task["card"]
        error = None
        for attempt in (1, 2):
            prompt = CHECK_PROMPT + checks.render_card(card)
            if error:
                prompt += (f"\n\nYour previous reply was not accepted: {error}\n"
                           "Reply again with one JSON object.")
            try:
                reply = parse_reply(agent(prompt))
                evidence = []
                for item in _as_list(reply.get("evidence_lines") or reply.get("evidence")):
                    item = str(item).strip()
                    if item.isdigit() and card.get("site_file"):
                        item = f"{card['site_file']}:{item}"
                    if item:
                        evidence.append(item)
                verdict = str(reply.get("verdict", "")).strip()
                note = audit._clean(reply.get("note"))
                if verdict == "holds" and card["site_kind"] in ("unlisted", "unmapped"):
                    # stands for callers nobody can list: no card can show that
                    # all of them keep the rule
                    verdict = "unclear"
                    note = ("answered `holds`, but this check stands for callers that cannot "
                            "be listed, so nothing shown can prove it. " + note)[:500]
                checks.resolve_check(map_db, card["id"], verdict, note, evidence)
                if probes and verdict == "holds":
                    again = _retest_card(card, evidence)
                    if again is not None:
                        stats["retested"] += 1
                        try:
                            second = parse_reply(agent(CHECK_PROMPT + again[1]))
                        except (ValueError, RuntimeError):
                            second = {}
                        kept = str(second.get("verdict", "")).strip() == "holds"
                        audit.record_canary(map_db, run_id, card.get("site_in") or card["id"],
                                            again[0], again[2], not kept, second, "verdict")
                        if kept:
                            checks.resolve_check(
                                map_db, card["id"], "unclear",
                                "said holds, and said holds again when the check it cited was "
                                "deleted from the card: the verdict is not trusted")
                            stats["thrown_out"] += 1
                            reply = dict(reply, verdict="holds -> thrown out")
                rule = reply.get("rule_for_callers")
                if rule and card.get("site_in") and card["site_kind"] in ("caller", "writer") \
                        and audit.has_parameter(map_db, card["site_in"],
                                                str(reply.get("depends_on_parameter") or "")):
                    try:
                        audit.chain_rule(map_db, run_id, card["site_in"], str(rule),
                                         card["rule"]["claim_id"], chain_depth)
                    except ValueError as e:
                        say(f"  rule for callers of {card['site_in']} not recorded: {e}")
                error = None
                break
            except (ValueError, RuntimeError) as e:
                error = str(e)
        if error:
            try:
                checks.resolve_check(map_db, card["id"], "unclear",
                                     f"the agent gave no valid verdict here: {error}"[:400])
            except ValueError:
                # the check changed under the verdict (a file that names the
                # function was written while the agent answered): not again
                # in this run, or the run would never end
                unstable.add(card["id"])
                stats["unstable"] += 1
                say(f"check {card['id']}: changed while it was judged; left for the next run")
                continue
            stats["failed"] += 1
            say(f"check {card['id']}: left unclear ({error[:120]})")
        else:
            stats["checks"] += 1
            say(f"check {card['id']} at {card.get('site_in') or card['site_key']}: "
                f"{reply.get('verdict')}")
    return stats
