"""Name -> node resolution shared by explain / why / path / impact / note.

Exact before fuzzy, always. The old single-node lookup went straight to the
full-text index, so `explain route4_change` on the Linux kernel returned
net/ipv6/route.c::rt6_mtu_change_route although an exact
net/sched/cls_route.c::route4_change node existed. Order now:

  1. exact key            "net/sched/cls_route.c::route4_change"
  2. exact name           "route4_change"
  3. qualified suffix     "Trader.sell", "trader.py::Trader.sell"
  4. full-text search     (only when 1-3 find nothing; reported as fuzzy)

Among several exact hits: code definitions beat docs/sections, which beat
boundary stubs; test/fixture/vendor paths lose to real source; then the
most-connected node wins. Callers get the runner-up count so they can say
"N other definitions share this name" instead of hiding the ambiguity.
"""

from __future__ import annotations

from dataclasses import dataclass, field

NON_CODE_KINDS = {"section", "document", "config", "module", "community",
                  "slot"}              # slots: call targets, not definitions
BOUNDARY_KINDS = {"external", "envvar"}
DEMOTED_PATH_MARKERS = ("test", "fixture", "example", "sample", "vendor",
                        "third_party", "mock", "demo")
_DEGREE_RANK_CAP = 200          # beyond this many same-named nodes, skip degree


@dataclass
class Resolution:
    nid: int
    how: str                      # exact-key | exact-name | module-path | qualified | fuzzy
    others: list[int] = field(default_factory=list)   # other exact candidates, ranked


_CODE_TIER = 1                  # 0 = definitions, 1 = struct members: both are code


def _tier(kind: str) -> int:
    if kind in BOUNDARY_KINDS:
        return 3
    if kind in NON_CODE_KINDS:
        return 2
    if kind == "member":
        return 1              # `explain init`: the function, not struct X's .init field
    return 0


def _degree(store, nid: int) -> int:
    c = store.conn
    return (c.execute("SELECT COUNT(*) FROM edges WHERE src=?", (nid,)).fetchone()[0]
            + c.execute("SELECT COUNT(*) FROM edges WHERE dst=?", (nid,)).fetchone()[0])


def _rank(store, rows) -> list[int]:
    def demoted(r) -> int:
        fp = (r["path"] or "").lower()
        return 1 if any(m in fp for m in DEMOTED_PATH_MARKERS) else 0
    rows = list(rows)
    with_degree = len(rows) <= _DEGREE_RANK_CAP
    keyed = []
    for r in rows:
        deg = _degree(store, r["id"]) if with_degree else 0
        # a C prototype must never win over the definition it declares: impact
        # from the prototype would miss the definition's (same-file) callers
        is_decl = 1 if '"declaration": true' in (r["meta"] or "") else 0
        keyed.append(((_tier(r["kind"]), demoted(r), is_decl, -deg, r["key"]), r["id"]))
    keyed.sort()
    return [(nid, k[0]) for k, nid in keyed]


_SELECT = ("SELECT n.id, n.key, n.kind, n.meta, f.path FROM nodes n "
           "LEFT JOIN files f ON f.id = n.file_id ")


_MODULE_EXTS = (".py", "/__init__.py", ".pyi", ".sol", ".c", ".h", ".rs", ".go",
                ".ts", ".js")


def _dotted_module_matches(store, q: str) -> list:
    parts = q.split(".")
    out = []
    # a module itself: `pulsecheck` / `memehound.pulsecheck`
    path = "/".join(parts)
    for ext in _MODULE_EXTS:
        # module nodes are keyed by their file path: search the (small) files
        # table, not 4M nodes (kernel scale)
        for f in store.conn.execute(
                "SELECT path FROM files WHERE path = ? OR path LIKE ? ESCAPE '\\'",
                (path + ext, "%/" + _like(path + ext))).fetchall():
            out += store.conn.execute(_SELECT + "WHERE n.key = ? AND n.kind = 'module'",
                                      (f["path"],)).fetchall()
    # a symbol inside a module: split at every dot
    for i in range(len(parts) - 1, 0, -1):
        mod, sym = "/".join(parts[:i]), ".".join(parts[i:])
        cand = store.conn.execute(_SELECT + "WHERE n.name = ?", (parts[-1],)).fetchall()
        for r in cand:
            k = r["key"]
            for ext in _MODULE_EXTS:
                tail = f"{mod}{ext}::{sym}"
                if k == tail or k.endswith("/" + tail):
                    out.append(r)
                    break
        if out:
            break
    seen, uniq = set(), []
    for r in out:
        if r["id"] not in seen:
            seen.add(r["id"])
            uniq.append(r)
    return uniq


def _like(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def resolve(store, name: str, fuzzy=None) -> Resolution | None:
    """Resolve a user-supplied name. `fuzzy(name) -> nid | None` is the
    full-text fallback (Retriever supplies it); omitted = exact only."""
    q = (name or "").strip()
    if not q:
        return None
    row = store.conn.execute("SELECT id FROM nodes WHERE key = ?", (q,)).fetchone()
    if row:
        return Resolution(row["id"], "exact-key")

    rows = store.conn.execute(_SELECT + "WHERE n.name = ?", (q,)).fetchall()
    how = "exact-name"
    if not any(_tier(r["kind"]) <= _CODE_TIER for r in rows) and "::" not in q:
        # dotted module paths: `memehound.pulsecheck.run_check`,
        # `pulsecheck.run_check`, `memehound.pulsecheck` (Python-style names)
        dotted = _dotted_module_matches(store, q)
        if dotted:
            rows, how = dotted + rows, "module-path"
    if not any(_tier(r["kind"]) <= _CODE_TIER for r in rows):
        # no code definition carries this exact name: a qualified match
        # ("Vault.take" -> src/Vault.sol::Vault.take) beats a slot/doc node
        leaf = q.rsplit("::", 1)[-1].rsplit(".", 1)[-1]
        if leaf and leaf != q:
            cand = store.conn.execute(_SELECT + "WHERE n.name = ?", (leaf,)).fetchall()
            qual = [r for r in cand
                    if r["key"].endswith("::" + q) or r["key"].endswith("/" + q)
                    or r["key"].endswith("." + q)]
            if any(_tier(r["kind"]) <= _CODE_TIER for r in qual) or not rows:
                rows, how = qual + rows, "qualified"
    if rows:
        ranked = _rank(store, rows)
        best, tier = ranked[0]
        # alternatives = other nodes of the same tier (a slot or a doc section
        # sharing the name is not "another definition")
        return Resolution(best, how, [n for n, t in ranked[1:] if t == tier])

    if fuzzy is not None:
        nid = fuzzy(q)
        if nid is not None:
            return Resolution(nid, "fuzzy")
    return None


def describe(store, res: Resolution, name: str, show: int = 5) -> list[str]:
    """Honest one-liners about how a name was resolved (empty when exact
    and unique)."""
    out: list[str] = []
    if res.how == "fuzzy":
        out.append(f"  note: nothing is named {name!r} exactly — showing the "
                   f"closest full-text match; it may be unrelated")
    if res.others:
        rows = store.get_nodes(res.others[:show])
        keys = [rows[i]["key"] for i in res.others[:show] if i in rows]
        more = len(res.others) - len(keys)
        out.append(f"  note: {len(res.others)} other definition(s) share this name"
                   + (f" (pass a qualified name to pick one): {', '.join(keys)}"
                      if keys else "")
                   + (f", +{more} more" if more > 0 else ""))
    return out
