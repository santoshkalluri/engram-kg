"""Cross-file resolution: raw calls/imports/links -> typed, provenance-stamped
edges. Runs after every extraction pass over the whole rawref set (pure dict
lookups, fast). Conservative by design: unique matches or nothing.

Confidence policy
- import-guided call to a symbol that exists in the target file  -> EXTRACTED 1.0
- self./typed-receiver method on a class found in scope          -> EXTRACTED 1.0
- Go bare call to a function of the caller's own package (dir)   -> EXTRACTED 1.0
- bare-name call, unique global definition                       -> INFERRED 0.8
- bare-name call, few candidates, one in the same directory      -> INFERRED 0.6
- doc path link to an existing file                              -> EXTRACTED 1.0
- doc symbol mention, unique definition                          -> INFERRED 0.75
- same-name symbols in different files (synonym layer for PPR)   -> INFERRED 0.5
"""

from __future__ import annotations

import json
import posixpath
import re
import sys
from collections import defaultdict

from .extractors.c_lang import STATIC_CALL_PRIMS
from .ids import normalize
from .store import EdgeRec, NodeRec, Store

_STDLIB = getattr(sys, "stdlib_module_names", frozenset())

_COMMON_NAMES = {
    "main", "init", "new", "run", "start", "stop", "setup", "test", "get",
    "set", "update", "close", "open", "read", "write", "load", "save",
    "render", "handle", "process", "create", "delete", "add", "remove",
    "parse", "build", "execute", "call", "apply", "toString", "equals",
    "__init__", "__str__", "__repr__", "index",
}
_MAX_SIMILAR_FANOUT = 5
_SOL_CONTRACT_KINDS = ("contract", "interface", "library")
_C_EXTS = (".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh")
_C_MAX_ALTERNATIVES = 32       # config/arch alternatives kept per ambiguous choice
_CPP_EXTS = (".cc", ".cpp", ".cxx", ".hpp", ".hh")
# Static-call idioms as data (see extractors/c_lang.py STATIC_CALL_*). Wrapper
# macros and key->slot rules are normally learned from the #defines in the map;
# these fallbacks cover maps that do not include the header defining them
# (a map of arch/x86/kvm alone lacks asm/kvm_host.h).
_CALL_WRAPPERS_FALLBACK = {
    "kvm_x86_call": "kvm_x86_{}",
    "kvm_pmu_call": "kvm_x86_pmu_{}",
    "kvm_nested_call": "kvm_x86_nested_{}",
}
_STATIC_KEY_FALLBACK = (            # key prefix -> struct whose members the keys mirror
    ("kvm_x86_pmu_", "kvm_pmu_ops"),
    ("kvm_x86_nested_", "kvm_x86_nested_ops"),
    ("kvm_x86_", "kvm_x86_ops"),
)


_SOL_CATS = (("uint", re.compile(r"uint\d*")), ("int", re.compile(r"int\d*")),
             ("bytesN", re.compile(r"bytes\d+")), ("bytes", re.compile(r"bytes")),
             ("address", re.compile(r"address(?:payable)?")), ("bool", re.compile(r"bool")),
             ("string", re.compile(r"string")), ("mapping", re.compile(r"mapping")))


# tree-sitter languages whose calls carry an import-guided `module` or a
# receiver `cls` (extractors/treesitter.py); everything they cannot place
# falls back to the bare-name rules
_RECV_FAMS = ("js", "go", "rs", "java")
_RS_EXTERNAL = ("std", "core", "alloc")
_JS_EXT_SWAP = {".js": (".ts", ".tsx", ".d.ts"), ".jsx": (".tsx",), ".mjs": (".mts",),
                ".cjs": (".cts",)}

_FAMILIES = {
    "js": (".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".vue", ".svelte"),
    "rb": (".rb",), "lua": (".lua",), "rs": (".rs",), "go": (".go",),
    "java": (".java", ".kt", ".scala"), "php": (".php",), "cs": (".cs",),
    "swift": (".swift",), "sol": (".sol",), "py": (".py", ".pyi"),
}


def _family(path: str) -> str:
    low = path.lower()
    for fam, exts in _FAMILIES.items():
        if low.endswith(exts):
            return fam
    return posixpath.splitext(low)[1]


def _arch_dir(path: str) -> tuple[str, str] | None:
    """`arch/x86/kernel/x.c` -> ("", "x86"); `sys/arch/arm/...` -> ("sys/", "arm")."""
    parts = path.split("/")
    for i, part in enumerate(parts[:-2]):
        if part == "arch":
            return "/".join(parts[:i]), parts[i + 1]
    return None


def _prefixes(path: str) -> list[str]:
    """`a/b/c.h` -> ["a", "a/b"]: every directory containing the file."""
    parts = path.split("/")[:-1]
    return ["/".join(parts[:i]) for i in range(1, len(parts) + 1)]


def _include_root_visible(root: str, from_file: str) -> bool:
    """Is include root `root` ("include/", "tools/include/", "arch/x86/include/")
    on the search path of `from_file`? The repo root and the top-level
    `include/` tree: yes. An arch root: yes (which arch is a build choice;
    `_arch_ok` and ties handle that). Any other root: only for files inside
    the directory that owns it (`tools/include/` -> `tools/**`)."""
    if root in ("", "include/", "include/uapi/"):
        return True                              # NOT include/linux/ for "resource.h"
    arch = _ARCH_ROOT_RE.match(root)
    if arch:
        # exactly arch/X/include[/uapi|/generated]/ — never arch/X/include/uapi/asm/;
        # `arch/` for everyone, `tools/arch/` only for tools/
        return from_file.startswith(arch.group(1)) if arch.group(1) else True
    owner = root[:-len("include/")] if root.endswith("/include/") else root
    return from_file.startswith(owner)


# names the C11 and POSIX standards reserve for the system's own headers
_STD_C_HEADERS = frozenset("""
assert.h complex.h ctype.h errno.h fenv.h float.h inttypes.h iso646.h limits.h locale.h
math.h setjmp.h signal.h stdalign.h stdarg.h stdatomic.h stdbool.h stddef.h stdint.h
stdio.h stdlib.h stdnoreturn.h string.h tgmath.h threads.h time.h uchar.h wchar.h wctype.h
aio.h arpa/inet.h cpio.h dirent.h dlfcn.h fcntl.h fmtmsg.h fnmatch.h ftw.h glob.h grp.h
iconv.h langinfo.h libgen.h monetary.h mqueue.h ndbm.h netdb.h nl_types.h poll.h pthread.h
pwd.h regex.h sched.h search.h semaphore.h spawn.h strings.h stropts.h syslog.h tar.h
termios.h trace.h ulimit.h unistd.h utime.h utmpx.h wordexp.h getopt.h malloc.h alloca.h
endian.h byteswap.h err.h error.h execinfo.h ifaddrs.h libintl.h link.h paths.h sysexits.h
""".split())
_STD_C_DIRS = ("sys/", "netinet/", "arpa/", "net/if", "bits/", "gnu/")

def _root_rank(root: str) -> int | None:
    """Search-order rank of a visible include root (lower = searched first):
    0 arch/X/include[/generated], 1 include/ (and the repo root), 2 arch uapi,
    3 include/uapi/. None for a sub-project's own root: order unknown."""
    if root in ("", "include/"):
        return 1
    if root == "include/uapi/":
        return 3
    m = _ARCH_ROOT_RE.match(root)
    if m and not m.group(1):
        return 2 if root.endswith("uapi/") else 0
    return None


_ARCH_ROOT_RE = re.compile(r"^(.*?)arch/[^/]+/include/(?:uapi/|generated/(?:uapi/)?)?$")


def _arch_ok(src: str, other: str) -> bool:
    """Code under one architecture directory never uses another's files."""
    a, b = _arch_dir(src), _arch_dir(other)
    return not (a and b and a[0] == b[0] and a[1] != b[1])


def _sol_cat(t: str) -> str | None:
    for cat, rx in _SOL_CATS:
        if rx.fullmatch(t):
            return t if cat == "bytesN" else cat
    return None


def _sol_compat(want: str | None, have: str | None) -> bool:
    """Could an argument of static type `want` bind to a parameter `have`?
    Only CERTAIN mismatches return False (bytes32 vs uint24, array vs scalar,
    mapping vs value, elementary vs struct/contract); anything unclear stays."""
    if not want or not have:
        return True
    if want.endswith("]") != have.endswith("]"):
        return False
    want, have = want.split("[")[0], have.split("[")[0]
    cw, ch = _sol_cat(want), _sol_cat(have)
    if want == "uint":                           # number literal
        return ch in ("uint", "int") or (ch is None and have[:1].isupper())
    if cw is None and ch is None:
        return True                              # user types: may be related by inheritance
    return cw == ch                              # elementary vs elementary / vs user type


class Linker:
    def __init__(self, store: Store):
        self.store = store
        self._load_index()

    def _load_index(self) -> None:
        s = self.store
        self.node_keys: dict[str, int] = {}
        self.by_name: dict[str, list[str]] = defaultdict(list)     # name -> node keys
        self.by_class: dict[str, list[str]] = defaultdict(list)    # class name -> class node keys
        self.file_keys: set[str] = set()                            # file-level node keys
        self.files: set[str] = set()
        self.kind_of: dict[str, str] = {}
        self.var_by_name: dict[str, list[str]] = defaultdict(list)  # C ops tables etc.
        self.c_defs: set[str] = set()          # C function nodes that are definitions
        self.c_static: set[str] = set()        # file-private (static) C functions
        self.c_weak: set[str] = set()          # `__weak` defaults (overridable at link time)
        self.c_stub: set[str] = set()          # `#else` stubs of a CONFIG_ option (compiled when OFF)
        for r in s.conn.execute(
                "SELECT n.key, n.id, n.name, n.kind, f.path AS fp, "
                "CASE WHEN n.kind='function' AND n.meta LIKE '%\"definition\": true%' "
                "THEN 1 ELSE 0 END AS isdef, "
                "CASE WHEN n.kind='function' AND n.meta LIKE '%\"static\": true%' "
                "THEN 1 ELSE 0 END AS isstatic, "
                "CASE WHEN n.kind='function' AND n.meta LIKE '%\"weak\": true%' "
                "THEN 1 ELSE 0 END AS isweak, "
                "CASE WHEN n.kind='function' AND n.meta LIKE '%\"config_stub\"%' "
                "THEN 1 ELSE 0 END AS isstub FROM nodes n "
                "LEFT JOIN files f ON n.file_id=f.id"):
            self.node_keys[r["key"]] = r["id"]
            self.kind_of[r["key"]] = r["kind"]
            if r["isdef"]:
                self.c_defs.add(r["key"])
            if r["isstatic"]:
                self.c_static.add(r["key"])
            if r["isweak"]:
                self.c_weak.add(r["key"])
            if r["isstub"]:
                self.c_stub.add(r["key"])
            if r["kind"] in ("function", "method", "class", "macro"):
                self.by_name[r["name"]].append(r["key"])
            elif r["kind"] == "variable":
                self.var_by_name[r["name"]].append(r["key"])
            if r["kind"] in ("class",) + _SOL_CONTRACT_KINDS:
                self.by_class[r["name"]].append(r["key"])
            if r["kind"] in ("module", "document", "config") and "::" not in r["key"] and "#" not in r["key"]:
                self.file_keys.add(r["key"])
        for r in s.conn.execute("SELECT path FROM files"):
            self.files.add(r["path"])
        # `Cls.meth@LINE`: conditional / repeated definitions of `Cls.meth`
        self.py_variants: dict[str, list[str]] = defaultdict(list)
        for k in self.node_keys:
            if "@" in k and k.endswith(tuple("0123456789")) and k.split("::")[0].endswith(".py"):
                self.py_variants[k.rsplit("@", 1)[0]].append(k)
        # python module path -> file
        self.py_modules: dict[str, str] = {}
        for f in self.files:
            if f.endswith(".py"):
                mod = f[:-3]
                if mod.endswith("/__init__"):
                    mod = mod[: -len("/__init__")]
                self.py_modules[mod.replace("/", ".")] = f
        # basename stem -> files (for includes / doc wikilinks)
        self.by_stem: dict[str, list[str]] = defaultdict(list)
        for f in self.files:
            stem = posixpath.basename(f)
            self.by_stem[stem].append(f)
            self.by_stem[stem.rsplit(".", 1)[0]].append(f)

    # -- python module resolution ---------------------------------------------
    def _resolve_py_module(self, module: str, from_file: str) -> str | None:
        """Dotted module (possibly .relative) -> repo-relative file, or None."""
        if module.startswith("."):
            level = len(module) - len(module.lstrip("."))
            rest = module.lstrip(".")
            base = posixpath.dirname(from_file)
            for _ in range(level - 1):
                base = posixpath.dirname(base)
            dotted = (base.replace("/", ".") + ("." + rest if rest else "")).strip(".")
        else:
            dotted = module
        # exact, then a sibling of the importing file (scripts run from their
        # own directory: `import utils` next to a/main.py), then suffix match
        self._py_last_guess = False
        if dotted in self.py_modules:
            return self.py_modules[dotted]
        base = posixpath.dirname(from_file)
        if not module.startswith(".") and posixpath.join(base, "__init__.py") not in self.files:
            # only a SCRIPT's directory is on sys.path; inside a package
            # `from ast import parse` is the stdlib, never pkg/ast.py
            for cand in (posixpath.join(base, *dotted.split(".")) + ".py",
                         posixpath.join(base, *dotted.split("."), "__init__.py")):
                if cand in self.files:
                    return cand
        if not module.startswith(".") and dotted.split(".")[0] in _STDLIB:
            return None                       # `import types` is the stdlib, not research/types.py
        matches = [f for m, f in self.py_modules.items()
                   if m == dotted or m.endswith("." + dotted)]
        if len(matches) == 1:
            # `import yaml` -> vendor/yaml.py only if vendor/ is on sys.path:
            # a guess, never certain
            self._py_last_guess = True
            return matches[0]
        return None

    def _py_conf(self) -> tuple[str, float]:
        return ("INFERRED", 0.8) if getattr(self, "_py_last_guess", False) else ("EXTRACTED", 1.0)

    def _find_symbol(self, file: str, name: str) -> str | None:
        """Find `file::name` or `file::Class.name` (unique) in the corpus."""
        key = f"{file}::{name}"
        if key in self.node_keys:
            return key
        hits = [k for k in self.by_name.get(name, ())
                if k.startswith(file + "::")]
        return hits[0] if len(hits) == 1 else None

    # -- resolution passes -------------------------------------------------------
    def resolve(self) -> dict[str, int]:
        """Re-derive all cross-file edges from stored rawrefs."""
        s = self.store
        s.delete_edges_by_relation(["calls", "imports", "inherits", "links",
                                    "decl_of", "references", "similar",
                                    "registers", "may_call", "calls_slot", "expands",
                                    "writes"])
        s.delete_nodes_by_kind("slot")          # re-derived below from rawrefs
        edges: list[EdgeRec] = []
        stats: dict[str, int] = defaultdict(int)
        self.report: dict[str, int] = defaultdict(int)   # honest accounting
        self.ext_nodes: dict[str, NodeRec] = {}

        regs: list[dict] = []
        fnargs: list[dict] = []
        dispatches: list[dict] = []
        members: list[dict] = []
        usings: list[dict] = []
        c_extra: dict[str, list[dict]] = {"slotcopy": [], "gvar": [], "static_call": [],
                                          "call_wrapper": [], "typedef": [], "paramfill": [],
                                          "chainarg": []}
        indirect = {"register": regs, "fnarg": fnargs, "dispatch": dispatches,
                    "member": members, "using_global": usings, **c_extra}
        all_refs = s.all_rawrefs()
        self.c_includes: dict[str, list] = defaultdict(list)
        self._c_incl_rev = None
        self._c_vis_cache: dict = {}
        self.sol_imports: dict[str, set[str]] = defaultdict(set)
        self.sol_aliases: dict[str, dict[str, str]] = defaultdict(dict)
        self._sol_fallbacks: list = []
        self._sol_typed_sites: set = set()
        self.py_reexports: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
        self.js_reexports: dict[str, list] = defaultdict(list)   # barrel `export ... from`
        for kind, d in all_refs:              # pass 1: imports (calls need the import graph)
            if kind == "import" and d.get("file", "").endswith((".py", ".pyi")) and d.get("symbol"):
                self.py_reexports[d["file"]][d.get("alias") or d["symbol"]].append(
                    (d.get("module") or "", d["symbol"], d.get("relative_level", 0)))
            if kind == "import" and d.get("reexport"):
                self.js_reexports[d["file"]].append((d["module"], d["reexport"]))
            if kind == "import":
                for e in self._resolve_import(d):
                    edges.append(e)
                    stats[e.relation] += 1
        self._sol_clos: dict[str, set[str]] = {}   # import graph is complete now
        self._sol_index([d for k, d in all_refs if k == "call"
                         and d.get("cls") == "__inherits__"
                         and d.get("file", "").endswith(".sol")])
        self._py_index([d for k, d in all_refs if k == "call"
                        and d.get("cls") == "__inherits__"
                        and d.get("file", "").endswith((".py", ".pyi"))])
        self.sol_value_types = {d["name"] for k, d in all_refs if k == "sol_valtype"}
        self.sol_struct_names = {d["name"] for k, d in all_refs if k == "sol_struct"}
        for kind, d in all_refs:
            if kind in indirect:
                indirect[kind].append(d)
                continue
            got: list[EdgeRec] = []
            if kind == "import":
                continue                      # resolved in pass 1
            elif kind == "sol_state":
                got = self._resolve_sol_state(d)
            elif kind == "call" and d.get("guard"):
                got = self._resolve_sol_guard(d)
            elif kind == "call" and d.get("fallback"):
                # held back: dropped if the receiver gets typed by an inherited
                # state variable (see _resolve_sol_dispatch)
                self._sol_fallbacks.append((d, self._resolve_call(dict(d, fallback=False))))
                continue
            elif kind == "call" and d.get("expands"):
                got = self._resolve_call(d)
                for e in got:
                    e.relation = "expands"       # macro expansion, not a runtime call
            elif kind == "call":
                if d.get("ref"):
                    # a function used as a value: same resolution, different
                    # relation, and kept out of the call-resolution accounting
                    real_report, self.report = self.report, defaultdict(int)
                    got = self._resolve_call(d)
                    self.report = real_report
                    got = [e for e in got
                           if self.kind_of.get(e.dst) in ("function", "method")]
                    for e in got:
                        e.relation = "registers"
                        self.report["references"] += 1
                else:
                    got = self._resolve_call(d)
                for e in got:
                    e.guarded = bool(d.get("guarded"))
                    if d.get("ambiguous"):        # one of several import alternatives
                        e.confidence, e.score, e.weight = "AMBIGUOUS", 0.4, 0.4
            elif kind == "link":
                e = self._resolve_link(d)
                got = [e] if e else []
            for e in got:
                edges.append(e)
                stats[e.relation] += 1

        sol_disp = [d for d in dispatches if d.get("file", "").endswith(".sol")]
        c_disp = [d for d in dispatches if not d.get("file", "").endswith(".sol")]
        for e in (self._resolve_indirect(regs, fnargs, c_disp, members, c_extra)
                  + self._resolve_sol_dispatch(sol_disp, usings)):
            edges.append(e)
            stats[e.relation] += 1
        for d, got in self._sol_fallbacks:    # bare-name guesses not superseded
            if (d["caller_key"], d.get("line", 0), d["name"]) in self._sol_typed_sites:
                continue
            for e in got:
                edges.append(e)
                stats[e.relation] += 1
        decl_edges = self._c_decl_edges()
        edges.extend(decl_edges)
        stats["decl_of"] += len(decl_edges)
        edges.extend(self._similarity_edges(stats))
        if self.ext_nodes:
            s.insert_nodes(list(self.ext_nodes.values()))
        # dedupe on (src, dst, relation), keep highest confidence
        best: dict[tuple[str, str, str], EdgeRec] = {}
        for e in edges:
            k = (e.src, e.dst, e.relation)
            if k not in best or e.score > best[k].score:
                best[k] = e
        s.insert_edges(list(best.values()))
        # unresolved-modifier placeholders nothing points at (the invocation
        # resolved to the real, inherited modifier) must not linger
        dead = [r["id"] for r in s.conn.execute(
            "SELECT n.id FROM nodes n WHERE n.kind = 'modifier' "
            "AND n.meta LIKE '%\"unresolved\": true%' "
            "AND NOT EXISTS (SELECT 1 FROM edges e WHERE e.dst = n.id "
            "AND e.relation = 'guarded_by')")]
        for i in range(0, len(dead), 500):
            b = dead[i:i + 500]
            qm = ",".join("?" * len(b))
            s.conn.execute(f"DELETE FROM node_fts WHERE rowid IN ({qm})", b)
            s.conn.execute(f"DELETE FROM edges WHERE src IN ({qm}) OR dst IN ({qm})", b + b)
            s.conn.execute(f"DELETE FROM chunks WHERE node_id IN ({qm})", b)
            s.conn.execute(f"DELETE FROM nodes WHERE id IN ({qm})", b)
        s.conn.commit()
        s.set_meta("link_report", json.dumps(dict(self.report)))
        return dict(stats)

    def _resolve_import(self, d: dict) -> list[EdgeRec]:
        src_file, module = d["file"], d["module"]
        lang = "python" if src_file.endswith((".py", ".pyi")) else None
        target: str | None = None
        if lang == "python":
            mod = ("." * d.get("relative_level", 0)) + module if d.get("relative_level") else module
            target = self._resolve_py_module(mod, src_file)
            if target is None and d.get("symbol"):
                # `from pkg import mod` where mod is a module
                target = self._resolve_py_module(
                    (mod + "." if mod and mod != "." else mod) + d["symbol"], src_file)
            if target and target != src_file and target in self.file_keys:
                conf, score = self._py_conf()
                self.report["imports_internal"] += 1
                return [EdgeRec(src_file, target, "imports", conf, score, score,
                                src_file, d.get("line", 0))]
        elif src_file.endswith(".sol"):
            target = self._resolve_sol_import(module, src_file)
            if d.get("symbol") and d.get("alias"):
                self.sol_aliases[src_file][d["alias"]] = d["symbol"]
                return []                     # alias record; the import edge exists already
            if target and target != src_file and target in self.file_keys:
                self.sol_imports[src_file].add(target)
                self.report["imports_internal"] += 1
                return [EdgeRec(src_file, target, "imports", "EXTRACTED", 1.0, 1.0,
                                src_file, d.get("line", 0))]
            return self._external_import(src_file, module, d)
        elif src_file.endswith(_C_EXTS):
            got = [(t, c) for t, c in self._resolve_c_include(module, src_file)
                   if t != src_file and t in self.file_keys]
            if not got:
                return self._external_import(src_file, module, d)
            self.report["imports_internal"] += 1
            out = []
            for target, conf in got:
                self.c_includes[src_file].append((target, conf == "EXTRACTED"))
                score = {"EXTRACTED": 1.0, "INFERRED": 0.8}.get(conf, 0.4)
                out.append(EdgeRec(src_file, target, "imports", conf, score, score,
                                   src_file, d.get("line", 0)))
            return out
        else:
            fam = _family(src_file)
            if fam == "go":
                got = self._go_import_edges(src_file, module, d)
                if got is not None:
                    return got
            elif fam in ("rs", "java"):
                hit = self._rs_import_file(module, src_file) if fam == "rs" \
                    else self._java_import_file(module)
                if hit and hit != src_file and hit in self.file_keys:
                    self.report["imports_internal"] += 1
                    return [EdgeRec(src_file, hit, "imports", "EXTRACTED", 1.0, 1.0,
                                    src_file, d.get("line", 0))]
            target = self._resolve_pathish(module, src_file)
        if target and target != src_file and target in self.file_keys:
            self.report["imports_internal"] += 1
            conf, score = ("INFERRED", 0.8) if getattr(self, "_pathish_guess", False) \
                and lang != "python" else ("EXTRACTED", 1.0)
            return [EdgeRec(src_file, target, "imports", conf, score, score,
                            src_file, d.get("line", 0))]
        return self._external_import(src_file, module, d)

    def _external_import(self, src_file: str, module: str, d: dict) -> list[EdgeRec]:
        """Unresolved import -> the system boundary: an external package node.
        The import statement is literal source, so the edge is EXTRACTED."""
        pkg: str | None = None
        if src_file.endswith((".py", ".pyi")):
            if not d.get("relative_level") and module:
                top = module.split(".")[0]
                if top in _STDLIB:
                    # the language's own library: a boundary, not a failure
                    self.report["imports_stdlib"] += 1
                    return []
                if top:
                    pkg = top
                if pkg and any(m == top or m.endswith("." + top) for m in self.py_modules):
                    # the repo HAS modules of that name (just not uniquely
                    # resolvable from here): it is not an external package
                    self.report["imports_ambiguous_internal"] += 1
                    return []
        elif src_file.endswith((".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".mts")):
            if module and not module.startswith((".", "/")):
                parts = module.split("/")
                pkg = "/".join(parts[:2]) if module.startswith("@") else parts[0]
        elif src_file.endswith((".c", ".h", ".cpp", ".cc", ".cxx", ".hpp", ".hh")):
            if module:
                pkg = module
        elif src_file.endswith(".sol"):
            if module and not module.startswith((".", "/")):
                pkg = module
        elif src_file.endswith(".rb"):
            if module and not module.startswith("."):
                pkg = module.split("/")[0]
        elif src_file.endswith(".rs"):
            top = module.split("::")[0]
            if top in _RS_EXTERNAL:
                self.report["imports_stdlib"] += 1
                return []
            if top and top not in ("crate", "self", "super"):
                pkg = top
        elif src_file.endswith(".go"):
            if module and "." not in module.split("/")[0]:
                self.report["imports_stdlib"] += 1   # `fmt`, `net/http`
                return []
            if "." in module.split("/")[0]:      # domain-style import path
                pkg = module
        if not pkg:
            self.report["imports_unresolved"] += 1
            return []
        self.report["imports_external"] += 1
        key = f"ext::{pkg}"
        if key not in self.ext_nodes:
            self.ext_nodes[key] = NodeRec(key, pkg, "external", None, None, None,
                                          None, None, {"boundary": "dependency"})
            self.node_keys[key] = -1  # placeholder; real id assigned on insert
        return [EdgeRec(src_file, key, "imports", "EXTRACTED", 1.0, 1.0,
                        src_file, d.get("line", 0))]

    def _resolve_pathish(self, spec: str, from_file: str) -> str | None:
        """Resolve JS/ruby/lua-style path imports to a corpus file OF THE SAME
        LANGUAGE FAMILY. Relative paths are exact; anything else is a guess
        (`self._pathish_guess`). A bare one-word JS/TS specifier (`'events'`,
        `'assert'`, `'react'`) is a package or a Node builtin — never a repo
        file that happens to share the stem (events.rs, assert.ts)."""
        self._pathish_guess = False
        base = posixpath.dirname(from_file)
        fam = _family(from_file)
        if spec.startswith("."):
            cand = posixpath.normpath(posixpath.join(base, spec))
            for suffix in ("", ".js", ".ts", ".jsx", ".tsx", ".mjs", ".cjs", ".d.ts",
                           ".rb", ".lua", ".sol", "/index.js", "/index.ts", "/index.tsx"):
                if cand + suffix in self.files:
                    return cand + suffix
            # ESM TypeScript imports the COMPILED name: `./schemas.js` is schemas.ts
            stem, ext = posixpath.splitext(cand)
            for alt in _JS_EXT_SWAP.get(ext, ()):
                if stem + alt in self.files:
                    return stem + alt
            return None
        if fam == "js" and "/" not in spec.lstrip("@").split("/", 1)[-1] and not spec.startswith("/"):
            return None                           # 'events', '@scope/pkg': a package
        stem = posixpath.basename(spec)
        hits = sorted({h for h in self.by_stem.get(stem, []) if _family(h) == fam})
        if "/" in spec:
            # baseUrl / alias style `src/utils/x`: the whole path must match
            tail = spec.lstrip("@~/")
            hits = [h for h in hits if posixpath.splitext(h)[0].endswith(tail)
                    or posixpath.dirname(h).endswith(tail)]
        if len(hits) > 1:
            same_dir = [h for h in hits if posixpath.dirname(h) == base]
            hits = same_dir if len(same_dir) == 1 else hits
        if len(hits) == 1:
            self._pathish_guess = True
            return hits[0]
        return None

    # -- receiver-aware calls: Go / JS / TS / Rust / Java / Kotlin ---------------
    def _repo_root(self) -> str | None:
        """The repo root, for go.mod / package.json. The build records the
        `root` meta only AFTER linking, so a first build falls back to the
        default map location (<root>/.engram/engram.db), checked against a
        file the map holds."""
        import os
        root = self.store.get_meta("root")
        if root:
            return root
        db = getattr(self.store, "db_path", None)
        if db is not None and db.parent.name == ".engram":
            cand = str(db.parent.parent)
            probe = next(iter(sorted(self.files)), None)
            if probe and os.path.isfile(os.path.join(cand, probe)):
                return cand
        return None

    def _recv_edges(self, caller: str, hits: list[str], exact: bool,
                    src_file: str, line: int) -> list[EdgeRec]:
        """One target -> EXTRACTED (or INFERRED through a guessed path);
        several (build-tag variants, star re-exports) -> AMBIGUOUS each."""
        hits = sorted(set(hits))
        if len(hits) > 1:
            self.report["calls_ambiguous"] += 1
            return [EdgeRec(caller, k, "calls", "AMBIGUOUS", 0.4, 0.4, src_file, line)
                    for k in hits if k != caller]
        self.report["calls_resolved"] += 1
        if hits[0] == caller:
            return []                         # recursion: resolved, no edge
        conf, score = ("EXTRACTED", 1.0) if exact else ("INFERRED", 0.8)
        return [EdgeRec(caller, hits[0], "calls", conf, score, score, src_file, line)]

    def _resolve_recv_call(self, d: dict, fam: str) -> list[EdgeRec] | None:
        """Import-guided (`module`) or receiver-typed (`cls`) call of a
        tree-sitter language. None = not placed; the caller falls back to the
        bare-name rules. [] with `calls_external` = outside the repo."""
        caller, name = d["caller_key"], d["name"]
        src_file, line = d.get("file", ""), d.get("line", 0)
        module, cls = d.get("module"), d.get("cls")
        if module:
            if fam == "js":
                target = self._resolve_pathish(module, src_file)
                if target is None:
                    if self._js_outside(module):
                        self.report["calls_external"] += 1
                        return []
                    return None
                exact = not self._pathish_guess
                hits = self._js_find(target, name, cls, 4)
            elif fam == "go":
                pkg, exact = self._go_pkg_dir(module)
                if pkg is None:
                    if exact is None:             # stdlib / third-party package
                        self.report["calls_external"] += 1
                        return []
                    return None
                hits = [f"{f}::{name}" for f in self._go_pkg_files(pkg, src_file)
                        if f"{f}::{name}" in self.node_keys]
            elif fam == "rs":
                hits, exact = self._rs_find(module, name, src_file)
                if hits is None:
                    self.report["calls_external"] += 1
                    return []
            else:
                hits, exact = self._java_find(module, cls, name)
                if hits is None:
                    self.report["calls_external"] += 1
                    return []
            return self._recv_edges(caller, hits, exact, src_file, line) if hits else None
        # receiver class: `this.f()`, Rust `self.f()` / `Self::f()`, Go `s.f()`
        # on the method receiver, Java `Cls.f()` / implicit-this `f()`
        local = f"{src_file}::{cls}.{name}"
        if local in self.node_keys:
            return self._recv_edges(caller, [local], True, src_file, line)
        src_dir = posixpath.dirname(src_file)
        if fam == "go":
            # Go methods live in the receiver type's package = this directory
            hits = [f"{f}::{cls}.{name}" for f in self._go_pkg_files(src_dir, src_file)
                    if f"{f}::{cls}.{name}" in self.node_keys]
            return self._recv_edges(caller, hits, True, src_file, line) if hits else None
        if fam == "java":
            # same package needs no import: `Helper.run()` -> ./Helper.java
            for ext in (".java", ".kt"):
                k = f"{posixpath.join(src_dir, cls)}{ext}::{cls}.{name}"
                if k in self.node_keys:
                    return self._recv_edges(caller, [k], True, src_file, line)
        tail = f"::{cls}.{name}"
        hits = [k for k in self.by_name.get(name, ()) if k.endswith(tail)]
        if len(hits) == 1:
            # a same-named class elsewhere: the right one only if names are unique
            return self._recv_edges(caller, hits, False, src_file, line)
        return None

    # JS / TS
    def _js_outside(self, spec: str) -> bool:
        """A bare specifier of a package that is not part of this repo."""
        if spec.startswith((".", "/")):
            return False
        parts = spec.split("/")
        pkg = "/".join(parts[:2]) if spec.startswith("@") else parts[0]
        if pkg in self._js_workspace():
            return False                      # a workspace package: ours, unplaced
        return f"ext::{pkg}" in self.ext_nodes or pkg.startswith("node:")

    def _js_workspace(self) -> set[str]:
        got = getattr(self, "_js_ws", None)
        if got is not None:
            return got
        import os
        names: set[str] = set()
        root = self._repo_root()
        for f in sorted(self.files):
            if root and posixpath.basename(f) == "package.json" and "node_modules" not in f:
                try:
                    with open(os.path.join(root, f), encoding="utf-8") as fh:
                        n = json.load(fh).get("name")
                except (OSError, ValueError, AttributeError):
                    continue
                if isinstance(n, str):
                    names.add(n)
        self._js_ws = names
        return names

    def _js_find(self, file: str, name: str, cls: str | None, depth: int) -> list[str]:
        """`name` (or `cls.name`) defined in `file`, else followed through the
        file's `export ... from` re-exports (barrel index files)."""
        key = f"{file}::{cls}.{name}" if cls else f"{file}::{name}"
        if key in self.node_keys:
            return [key]
        if depth == 0:
            return []
        want = cls or name
        out: list[str] = []
        for spec, names in self.js_reexports.get(file, ()):
            for orig, exported in names:
                if orig != "*" and exported != want:
                    continue
                target = self._resolve_pathish(spec, file)
                if not target or target == file:
                    continue
                if orig == "*":                   # `export * from`: same name there
                    out += self._js_find(target, name, cls, depth - 1)
                elif cls:                         # `export {Impl as Cls}`
                    out += self._js_find(target, name, orig, depth - 1)
                else:                             # `export {impl as name}`
                    out += self._js_find(target, orig, None, depth - 1)
        return out

    # Go
    def _go_dirs(self) -> dict[str, list[str]]:
        got = getattr(self, "_go_dir_files", None)
        if got is None:
            got = defaultdict(list)
            for f in sorted(self.files):
                if f.endswith(".go"):
                    got[posixpath.dirname(f)].append(f)
            self._go_dir_files = got
        return got

    def _go_pkg_files(self, pkg_dir: str, src_file: str) -> list[str]:
        """The package's files; `_test.go` files only for a test caller
        (production code cannot see them)."""
        files = self._go_dirs().get(pkg_dir, [])
        if src_file.endswith("_test.go"):
            return files
        return [f for f in files if not f.endswith("_test.go")]

    def _go_modules(self) -> list[tuple[str, str]]:
        """(module path, dir) from every go.mod above a Go file; longest first."""
        got = getattr(self, "_go_mods", None)
        if got is not None:
            return got
        import os
        root = self._repo_root()
        seen: set[str] = set()
        out: list[tuple[str, str]] = []
        for d in self._go_dirs():
            parts = d.split("/") if d else []
            for i in range(len(parts), -1, -1):
                anc = "/".join(parts[:i])
                if anc in seen:
                    break
                seen.add(anc)
                gm = os.path.join(root, anc, "go.mod") if root else None
                if gm and os.path.isfile(gm):
                    try:
                        with open(gm, encoding="utf-8", errors="replace") as fh:
                            m = re.search(r"(?m)^\s*module\s+\"?([^\s\"]+)", fh.read())
                    except OSError:
                        m = None
                    if m:
                        out.append((m.group(1), anc))
        out.sort(key=lambda t: -len(t[0]))
        self._go_mods = out
        return out

    def _go_pkg_dir(self, spec: str) -> tuple[str | None, bool | None]:
        """(directory, exact) of a Go import path. exact None with no dir =
        outside the repo (stdlib or another module); False = suffix guess."""
        dirs = self._go_dirs()
        for modpath, mdir in self._go_modules():
            if spec == modpath or spec.startswith(modpath + "/"):
                rest = spec[len(modpath):].strip("/")
                cand = posixpath.join(mdir, rest) if mdir and rest else (mdir or rest)
                return (cand, True) if cand in dirs else (None, False)
        if "." not in spec.split("/")[0]:
            return None, None                 # `fmt`, `net/http`: the standard library
        # no go.mod covers it: the directory whose path ends the import path
        hits = [d for d in dirs if d and (spec == d or spec.endswith("/" + d))]
        if hits:
            best = max(len(h) for h in hits)
            hits = [h for h in hits if len(h) == best]
            if len(hits) == 1:
                return hits[0], False
            return None, False
        return None, None

    def _go_import_edges(self, src_file: str, spec: str, d: dict) -> list[EdgeRec] | None:
        pkg, exact = self._go_pkg_dir(spec)
        if pkg is None:
            return None
        files = [f for f in self._go_pkg_files(pkg, src_file)
                 if f != src_file and f in self.file_keys]
        if not files:
            return None
        self.report["imports_internal"] += 1
        conf, score = ("EXTRACTED", 1.0) if exact else ("INFERRED", 0.8)
        # a Go import is the whole package: every file of it
        return [EdgeRec(src_file, f, "imports", conf, score, score, src_file, d.get("line", 0))
                for f in files]

    # Rust
    def _rs_crate(self, file: str) -> tuple[str, list[str]] | None:
        """(crate root dir, module path) of a Rust file: the nearest directory
        above it holding lib.rs / main.rs is the crate root."""
        d = posixpath.dirname(file)
        while True:
            if (posixpath.join(d, "lib.rs") in self.files
                    or posixpath.join(d, "main.rs") in self.files):
                break
            if not d:
                return None
            d = posixpath.dirname(d)
        rel = file[len(d) + 1:] if d else file
        segs = rel[:-3].split("/")
        if segs[-1] == "mod" or (len(segs) == 1 and segs[0] in ("lib", "main")):
            segs = segs[:-1]
        return d, segs

    def _rs_file(self, root: str, segs: list[str]) -> str | None:
        if not segs:
            cands = ["lib.rs", "main.rs"]
        else:
            p = "/".join(segs)
            cands = [p + ".rs", p + "/mod.rs"]
        for c in cands:
            f = posixpath.join(root, c) if root else c
            if f in self.files:
                return f
        return None

    def _rs_workspace(self) -> dict[str, str]:
        """Library crates of this repo: crate name (`grep-matcher` is written
        `grep_matcher` in paths) -> crate root dir, from the Cargo.toml next
        to each `src/lib.rs`. A sibling crate is not an external dependency."""
        got = getattr(self, "_rs_ws", None)
        if got is not None:
            return got
        import os
        root = self._repo_root()
        out: dict[str, str] = {}
        for f in sorted(self.files):
            if posixpath.basename(f) != "lib.rs" or not root:
                continue
            croot = posixpath.dirname(f)
            pkg = posixpath.dirname(croot) if posixpath.basename(croot) == "src" else croot
            try:
                with open(os.path.join(root, pkg, "Cargo.toml"), encoding="utf-8",
                          errors="replace") as fh:
                    text = fh.read()
            except OSError:
                continue
            # `[lib] name` overrides the package name in paths
            for sect in ("lib", "package"):
                body = re.search(rf"(?ms)^\[{sect}\][ \t]*$(.*?)(?=^\[|\Z)", text)
                m = body and re.search(r'(?m)^\s*name\s*=\s*"([^"]+)"', body.group(1))
                if m:
                    out.setdefault(m.group(1).replace("-", "_"), croot)
                    break
        self._rs_ws = out
        return out

    def _rs_paths(self, path: str, src_file: str) -> list[tuple[str, list[str], bool]]:
        """Candidate (crate root, absolute module path, exact) for a `crate::` /
        `self::` / `super::` / sibling-crate / bare path written in src_file."""
        segs = [x for x in path.split("::") if x]
        got = self._rs_crate(src_file)
        if not segs:
            return [(got[0], [], True)] if got else []
        ws = self._rs_workspace()
        if segs[0] in ws and (got is None or ws[segs[0]] != got[0]):
            return [(ws[segs[0]], segs[1:], True)]       # `grep_matcher::Match`
        if got is None:
            return []
        root, cur = got
        if segs[0] == "crate":
            return [(root, segs[1:], True)]
        if segs[0] in ("self", "super"):
            base = list(cur)
            while segs and segs[0] in ("self", "super"):
                if segs.pop(0) == "super":
                    if not base:
                        return []
                    base.pop()
            return [(root, base + segs, True)]
        # 2018 paths: a child module of this one first; the crate root is a guess
        return [(root, cur + segs, True), (root, segs, False)]

    def _rs_find(self, module: str, name: str, src_file: str) -> tuple[list[str] | None, bool]:
        """Targets of `module::name(...)`. module is a module path, or a path
        ending in a type (`models::User` -> models.rs::User.new)."""
        top = module.split("::")[0]
        for root, segs, exact in self._rs_paths(module, src_file):
            f = self._rs_file(root, segs)
            if f and f"{f}::{name}" in self.node_keys:
                return [f"{f}::{name}"], exact
            if segs:
                f = self._rs_file(root, segs[:-1])
                k = f"{f}::{segs[-1]}.{name}" if f else None
                if k and k in self.node_keys:
                    return [k], exact
        if top in self._rs_workspace():
            return [], False                  # ours (a `pub use` re-export): name rules
        if top in _RS_EXTERNAL or f"ext::{top}" in self.ext_nodes:
            return None, True
        return [], False

    def _rs_import_file(self, spec: str, src_file: str) -> str | None:
        path = spec.split("::{")[0].split(" as ")[0].strip()
        if path.endswith("::*"):
            path = path[:-3]
        for root, segs, _exact in self._rs_paths(path, src_file):
            # `use crate::a::b;`: module b, or item b of module a
            f = self._rs_file(root, segs) or (self._rs_file(root, segs[:-1]) if segs else None)
            if f:
                return f
        return None

    # Java / Kotlin
    def _jvm_file(self, dotted: str) -> list[str]:
        """Files whose path ends with the dotted class path (`a.b.C` -> a/b/C.java)."""
        p = dotted.replace(".", "/")
        stem = posixpath.basename(p)
        return sorted(f for f in self.by_stem.get(stem, ())
                      if f.endswith((".java", ".kt"))
                      and (posixpath.splitext(f)[0] == p
                           or posixpath.splitext(f)[0].endswith("/" + p)))

    def _java_import_file(self, spec: str) -> str | None:
        for cand in (spec, spec.rsplit(".", 1)[0] if "." in spec else None):
            files = self._jvm_file(cand) if cand else []
            if len(files) == 1:
                return files[0]
        return None

    def _java_find(self, module: str, cls: str | None,
                   name: str) -> tuple[list[str] | None, bool]:
        """Targets of a call through a Java/Kotlin import: `C.f()` (module
        a.b, cls C), `new C()` (module a.b, name C), a static import
        (module a.b.C, name f), a Kotlin top-level function (module a.b)."""
        tries = ([(f"{module}.{cls}", f"{cls}.{name}")] if cls else
                 [(f"{module}.{name}", name),
                  (module, f"{module.rsplit('.', 1)[-1]}.{name}")])
        for dotted, qual in tries:
            hits = [f"{f}::{qual}" for f in self._jvm_file(dotted)
                    if f"{f}::{qual}" in self.node_keys]
            if hits:
                return hits, True
        if not cls:
            # Kotlin top-level functions: any file of the package directory
            # (a convention, not a rule: a guess)
            pdir = module.replace(".", "/")
            hits = [k for k in self.by_name.get(name, ())
                    if k.endswith(f"::{name}") and k.split("::")[0].endswith(".kt")
                    and posixpath.dirname(k.split("::")[0]).endswith(pdir)]
            if hits:
                return hits, False
        pdir = module.replace(".", "/")
        if module.split(".")[0] in ("java", "javax", "kotlin", "android", "kotlinx") or not any(
                posixpath.dirname(f).endswith(pdir) for f in self.files
                if f.endswith((".java", ".kt"))):
            return None, True                 # a package this repo does not contain
        return [], False

    def _resolve_call(self, d: dict) -> list[EdgeRec]:
        caller, name = d["caller_key"], d["name"]
        src_file, line = d.get("file", ""), d.get("line", 0)
        module, cls = d.get("module"), d.get("cls")

        if cls == "__inherits__":
            e = self._resolve_inherit(d)
            return [e] if e else []
        if cls and src_file.endswith(".sol"):
            got = self._resolve_sol_call(d)
            if got is not None:
                return got
            d = dict(d, cls=None)             # free function / global: bare-name rules
            cls = None

        fam = _family(src_file)
        if (module or cls) and fam in _RECV_FAMS:
            got = self._resolve_recv_call(d, fam)
            if got is not None:
                return got
            # not where the receiver/import says (inherited, re-exported out of
            # reach, a grammar shape we do not model): today's name rules
            module = cls = None
            d = dict(d, module=None, cls=None)

        if module:
            # import-guided: helper.transform() / from pkg import f; f()
            target_file = self._resolve_py_module(module, src_file)
            conf, score = self._py_conf()
            if target_file:
                tkey = self._find_symbol_py(target_file, name)
                if tkey and tkey != caller:
                    self.report["calls_resolved"] += 1
                    return [EdgeRec(caller, tkey, "calls", conf, score, score,
                                    src_file, line)]
                self.report["calls_unresolved"] += 1
                return []
            # module might be "pkg.mod.Class" from `from pkg.mod import Class`
            parts = module.lstrip(".").rsplit(".", 1)
            if len(parts) == 2:
                target_file = self._resolve_py_module(
                    ("." * (len(module) - len(module.lstrip(".")))) + parts[0], src_file)
                conf, score = self._py_conf()
                if target_file:
                    tkey = self._find_symbol(target_file, f"{parts[1]}.{name}")
                    if tkey and tkey != caller:
                        self.report["calls_resolved"] += 1
                        return [EdgeRec(caller, tkey, "calls", conf, score, score,
                                        src_file, line)]
            # not in the corpus: a boundary crossing, not a failure
            top = module.lstrip(".").split(".")[0]
            if not module.startswith(".") and (top in _STDLIB
                                               or f"ext::{top}" in self.ext_nodes
                                               or f"ext::{top}" in self.node_keys):
                self.report["calls_external"] += 1
            else:
                self.report["calls_unresolved"] += 1
            return []

        if cls and src_file.endswith((".py", ".pyi")):
            return self._resolve_py_method(d)
        if cls:
            # self.method() or typed receiver: same file first, then unique class
            key = f"{src_file}::{cls}.{name}"
            if key in self.node_keys and key != caller:
                self.report["calls_resolved"] += 1
                return [EdgeRec(caller, key, "calls", "EXTRACTED", 1.0, 1.0,
                                src_file, line)]
            classes = self.by_class.get(cls, [])
            if len(classes) == 1:
                ckey = classes[0]
                mkey = f"{ckey}.{name}"
                if mkey in self.node_keys and mkey != caller:
                    self.report["calls_resolved"] += 1
                    return [EdgeRec(caller, mkey, "calls", "INFERRED", 0.8, 0.8,
                                    src_file, line)]
            self.report["calls_unresolved"] += 1
            return []

        if src_file.endswith(_C_EXTS):
            return self._resolve_c_call(d)

        if fam == "go" and d.get("bare"):
            # a bare Go call names a function (or a type conversion) of the
            # caller's own package, which is its directory: certain, not a guess
            # (regex-extracted calls cannot tell `f()` from `x.f()`: not bare)
            hits = [k for f in self._go_pkg_files(posixpath.dirname(src_file), src_file)
                    for k in (f"{f}::{name}",)
                    if self.kind_of.get(k) in ("function", "class")]
            if hits:
                return self._recv_edges(caller, hits, True, src_file, line)

        # bare name: local file first, then unique global (INFERRED)
        local = f"{src_file}::{name}"
        if fam in ("go", "rs") and (local not in self.node_keys or local == caller) \
                and not d.get("bare"):
            # Go/Rust methods are keyed Type.name; an untyped `x.name()` still
            # matches them by name in the same file, as before they were qualified
            same = [k for k in self.by_name.get(name, ())
                    if k.split("::")[0] == src_file and k != caller]
            if same:
                self.report["calls_resolved"] += 1
                if len(same) > 1:
                    return [EdgeRec(caller, k, "calls", "AMBIGUOUS", 0.4, 0.4, src_file, line)
                            for k in sorted(same)]
                return [EdgeRec(caller, same[0], "calls", "INFERRED", 0.8, 0.8, src_file, line)]
        if local in self.node_keys and local != caller:
            self.report["calls_resolved"] += 1
            if src_file.endswith((".py", ".pyi")):
                return [EdgeRec(caller, local, "calls", "EXTRACTED", 1.0, 1.0,
                                src_file, line)]
            # name-only extractors (Rust, TS, Go, ... without a type model):
            # a same-file name match is a guess, never EXTRACTED; with several
            # same-named definitions in the file (`impl A {fn f}` / `impl B {fn f}`)
            # every one is a candidate
            twins = [k for k in self.by_name.get(name, ())
                     if k.split("::")[0] == src_file and k != caller]
            if len(twins) > 1:
                return [EdgeRec(caller, k, "calls", "AMBIGUOUS", 0.4, 0.4, src_file, line)
                        for k in sorted(twins)]
            return [EdgeRec(caller, local, "calls", "INFERRED", 0.8, 0.8, src_file, line)]
        if name in _COMMON_NAMES or len(name) < 3:
            self.report["calls_skipped_common"] += 1
            return []
        cands = [k for k in self.by_name.get(name, ())
                 if self.kind_of.get(k) in ("function", "class", "macro") and k != caller]
        if src_file.endswith(".sol"):
            # Solidity sees only what its import graph brings in: a test
            # contract's `setTick` is never a candidate for CLPool's call
            reach = self._sol_import_closure(src_file)
            cands = [k for k in cands if k.split("::")[0] in reach]
        if len(cands) == 1:
            self.report["calls_resolved"] += 1
            return [EdgeRec(caller, cands[0], "calls", "INFERRED", 0.8, 0.8,
                            src_file, line)]
        if 2 <= len(cands) <= 4:
            src_dir = posixpath.dirname(src_file)
            near = [k for k in cands if posixpath.dirname(k.split("::")[0]) == src_dir]
            if len(near) == 1:
                self.report["calls_resolved"] += 1
                return [EdgeRec(caller, near[0], "calls", "INFERRED", 0.6, 0.6,
                                src_file, line)]
            # can't pick a winner: emit the candidates as AMBIGUOUS instead of
            # silently dropping — visible uncertainty beats a blind spot
            self.report["calls_ambiguous"] += 1
            return [EdgeRec(caller, k, "calls", "AMBIGUOUS", 0.25, 0.25,
                            src_file, line) for k in sorted(cands)]
        if cands:
            self.report["calls_dropped_too_many"] += 1
        else:
            self.report["calls_unresolved"] += 1
        return []

    # -- indirect calls: registrations, callbacks, slot dispatch -----------------
    def _c_function(self, name: str, src_file: str,
                    kinds: tuple[str, ...] = ("function",)) -> tuple[list[str], str, float]:
        """Resolve a C identifier used as a VALUE (registered, passed as an
        argument) with the same include-visibility rules as calls."""
        keys, conf, score, _how = self._resolve_c_name(name, src_file, kinds)
        return keys, conf, score

    def _resolve_indirect(self, regs: list[dict], fnargs: list[dict],
                          dispatches: list[dict], members: list[dict],
                          extra: dict[str, list[dict]] | None = None) -> list[EdgeRec]:
        extra = extra or {}
        out: list[EdgeRec] = []
        slots: dict[str, set[str]] = defaultdict(set)       # field -> struct types
        slot_size: dict[tuple[str, str], int] = defaultdict(int)

        def slot(stype: str | None, field: str) -> str:
            st = stype or "?"
            key = f"slot::{st}.{field}"
            if key not in self.ext_nodes:
                what = ("static call key" if stype == "static_call" else
                        f"function-pointer slot .{field}"
                        + (f" of struct {stype}" if stype else " (struct type unknown)"))
                self.ext_nodes[key] = NodeRec(
                    key, f"{st}.{field}", "slot", None, None, None, what,
                    None, {"struct": stype, "field": field})
            return key

        def table_slot(holder: str) -> str:
            key = f"slot::{holder}[]"
            if key not in self.ext_nodes:
                name = holder.rsplit("::", 1)[-1]
                self.ext_nodes[key] = NodeRec(
                    key, f"{name}[]", "slot", None, None, None,
                    f"function-pointer array {name} (any entry may run)", None,
                    {"table": holder})
            return key

        # -- types first: struct members and global variables type the
        # receiver chains of registrations, copies and dispatches
        member_types: dict[str, set[str]] = defaultdict(set)
        member_of: dict[tuple[str, str], set[str]] = defaultdict(set)   # (struct, field) -> type
        for d in members:
            member_types[d["field"]].add(d["name"])
            if d.get("stype"):
                member_of[(d["stype"], d["field"])].add(d["name"])
        td: dict[str, set[str]] = defaultdict(set)          # typedef name -> struct
        for d in extra.get("typedef", []):
            if d.get("stype") and d["stype"] != d["name"]:
                td[d["name"]].add(d["stype"])

        def norm(t: str | None) -> str | None:
            """Struct name for a declared type: `~item_t` (a typedef'd local)
            -> item when the typedef is known, else None; struct names as is."""
            if not t:
                return None
            if t.startswith("~"):
                got = td.get(t[1:])
                return next(iter(got)) if got and len(got) == 1 else None
            got = td.get(t)
            return next(iter(got)) if got and len(got) == 1 else t

        member_of = {(norm(k[0]) or k[0], k[1]): {norm(t) or t for t in v}
                     for k, v in member_of.items()}
        gvar_types: dict[str, set[str]] = defaultdict(set)
        gvar_here: dict[tuple[str, str], set[str]] = defaultdict(set)   # (file, name)
        for d in extra.get("gvar", []):
            gvar_types[d["name"]].add(norm(d["stype"]))
            gvar_here[(d.get("file", ""), d["name"])].add(norm(d["stype"]))

        def chain_type(stype: str | None, recv: str | None, base: str | None,
                       file: str = "") -> str | None:
            """Declared type at the end of `root(.hop)*`, or None. A global
            root is typed by its declaration in the same file, else by the
            single type every declaration of that name agrees on."""
            if stype:
                if not norm(stype):
                    return None
                cur = {norm(stype)}
            elif base and len(gvar_here.get((file, base), ())) == 1:
                cur = set(gvar_here[(file, base)])
            elif base and len(gvar_types.get(base, ())) == 1:
                cur = set(gvar_types[base])
            else:
                return None
            for hop in [h for h in (recv or "").split(".") if h]:
                cur = set().union(*(member_of.get((t, hop), set()) for t in cur))
                if len(cur) != 1:
                    return None
            return next(iter(cur))

        def owner_of(d: dict) -> str | None:
            if d.get("recv") or d.get("base"):
                return chain_type(d.get("stype"), d.get("recv"), d.get("base"),
                                  d.get("file", ""))
            return norm(d.get("stype"))

        # `link->doit = doit;` (doit = parameter i of F): F's callers fill that slot
        fills: dict[tuple[str, int], list[tuple[str | None, str, str, bool]]] = defaultdict(list)
        for d in extra.get("paramfill", []):
            if d["src_key"] in self.node_keys and d.get("arity") is not None:
                fills[(d["name"], d["arity"])].append(
                    (owner_of(d), d["field"], d.get("file", ""), d["src_key"] in self.c_static))

        def fill_slots(callee: str | None, idx: int | None, file: str):
            if callee is None or idx is None:
                return []
            return [(st, fld) for st, fld, ffile, static in fills.get((callee, idx), ())
                    if not static or ffile == file]

        tables: dict[str, list[str]] = defaultdict(list)      # var name -> table slots
        for d in regs:
            holder, src_file = d["src_key"], d.get("file", "")
            if holder not in self.node_keys:
                continue
            keys, conf, score = self._c_function(d["name"], src_file)
            if not keys:
                self.report["registrations_unresolved"] += 1
                continue
            self.report["registrations"] += 1
            if d.get("alt") and conf == "EXTRACTED":
                # a value only another configuration's macro produces
                conf, score = "INFERRED", 0.7
            for k in keys:
                out.append(EdgeRec(holder, k, "registers", conf, score, score,
                                   src_file, d.get("line", 0)))
            if d.get("table"):
                sk = table_slot(holder)
                if sk not in tables[d["table"]]:
                    tables[d["table"]].append(sk)
                for k in keys:
                    out.append(EdgeRec(sk, k, "may_call", conf, min(score, 0.9),
                                       min(score, 0.9), src_file, d.get("line", 0)))
            if d.get("field"):
                st = owner_of(d)
                sk = slot(st, d["field"])
                slots[d["field"]].add(st or "?")
                slot_size[(st or "?", d["field"])] += 1
                for k in keys:
                    sconf = conf if st else ("INFERRED" if conf == "EXTRACTED" else conf)
                    out.append(EdgeRec(sk, k, "may_call", sconf, min(score, 0.9),
                                       min(score, 0.9), src_file, d.get("line", 0)))

        for d in fnargs:
            caller, src_file = d["src_key"], d.get("file", "")
            if caller not in self.node_keys:
                continue
            keys, conf, score = self._c_function(d["name"], src_file,
                                                 ("function", "variable"))
            if not keys:
                continue
            self.report["callbacks"] += 1
            for k in keys:
                out.append(EdgeRec(caller, k, "registers", conf, score, score,
                                   src_file, d.get("line", 0)))
            # NOTE: no `recv --may_call--> fn` edge. The callee a callback is
            # handed to (INIT_WORK, request_irq, register_*_ops) is a hub with
            # thousands of callers; linking through it made every one of them a
            # false "dependent" of fn (cold attack 2026-09-30, finding C3).
            # Only a parameter the callee demonstrably stores into a slot
            # (`link->doit = doit;`, below) carries the callback on.
            for st, fld in fill_slots(d.get("recv"), d.get("arity"), src_file):
                sk = slot(st, fld)
                slots[fld].add(st or "?")
                slot_size[(st or "?", fld)] += 1
                for k in keys:
                    if self.kind_of.get(k) != "function":
                        continue              # an ops TABLE passed along is data, not a target
                    self.report["param_fills"] += 1
                    out.append(EdgeRec(sk, k, "may_call", "INFERRED", 0.7, 0.7,
                                       src_file, d.get("line", 0)))

        # -- slot-to-slot copies `ctxt->execute = opcode.u.execute;`: the
        # destination slot runs whatever the source slot holds (to a fixpoint:
        # copies of copies)
        live = {(t, f) for f, ts in slots.items() for t in ts}
        copies = []
        for d in extra.get("slotcopy", []):
            if d["src_key"] not in self.node_keys:
                continue
            sx = d.get("extra") or {}
            f = d.get("file", "")
            copies.append((chain_type(d.get("stype"), d.get("recv"), d.get("base"), f),
                           d["field"],
                           chain_type(sx.get("stype"), sx.get("recv"), sx.get("base"), f),
                           d["name"], d))
        for d in extra.get("chainarg", []):
            if d["src_key"] not in self.node_keys:
                continue
            sx = d.get("extra") or {}
            f = d.get("file", "")
            st = chain_type(sx.get("stype"), sx.get("recv"), sx.get("base"), f)
            for dt, dfld in fill_slots(d["name"], d.get("arity"), f):
                copies.append((dt, dfld, st, d["field"], dict(d, via_param=True)))
        done: set[tuple] = set()
        for _round in range(6):
            grew = False
            for dt, df, st, sf, d in copies:
                if st:
                    if (st, sf) not in live:
                        continue
                    conf, score = ("EXTRACTED", 0.9) if dt else ("INFERRED", 0.6)
                elif ("?", sf) in live:
                    st, conf, score = "?", "AMBIGUOUS", 0.3
                else:
                    continue
                if d.get("via_param") and conf == "EXTRACTED":
                    conf, score = "INFERRED", 0.7      # through a parameter: interprocedural
                k = (dt or "?", df, st, sf)
                if k in done or (dt or "?", df) == (st, sf):
                    continue
                done.add(k)
                grew = True
                live.add((dt or "?", df))
                slots[df].add(dt or "?")
                slot_size[(dt or "?", df)] += 1
                self.report["slot_copies"] += 1
                out.append(EdgeRec(slot(dt, df), slot(None if st == "?" else st, sf),
                                   "may_call", conf, score, score, d.get("file", ""),
                                   d.get("line", 0)))
            if not grew:
                break

        # -- static calls: key -> slot(s), from static_call_update /
        # DEFINE_STATIC_CALL* templates found in the map
        rules: list[tuple[str, str, bool, dict]] = []
        for d in extra.get("static_call", []):
            tpl = d["name"]
            if "{}" in tpl:
                pre, suf = tpl.split("{}", 1)
                rules.append((pre, suf, True, d))
            elif d.get("value"):
                sk = slot("static_call", tpl)
                keys, conf, score = self._c_function(d["value"], d.get("file", ""))
                for k in keys:
                    out.append(EdgeRec(sk, k, "may_call", conf, min(score, 0.9),
                                       min(score, 0.9), d.get("file", ""), d.get("line", 0)))
                if keys:
                    live.add(("static_call", tpl))
            else:
                rules.append((tpl, "", False, d))
        wrappers = dict(_CALL_WRAPPERS_FALLBACK)
        wrappers.update({d["name"]: d["field"] for d in extra.get("call_wrapper", [])
                         if d.get("field")})
        key_cache: dict[str, list[tuple[str, str, float]]] = {}

        def static_targets(key: str) -> list[tuple[str, str, float]]:
            if key in key_cache:
                return key_cache[key]
            cands: list[tuple[int, str, str]] = []
            for pre, suf, param, d in rules:
                if param:
                    if not (key.startswith(pre) and key.endswith(suf)
                            and len(key) > len(pre) + len(suf)):
                        continue
                    arg = key[len(pre):len(key) - len(suf)]
                elif key == pre:
                    arg = ""
                else:
                    continue
                fld = (d.get("field") or "").replace("{}", arg)
                t = d.get("stype") or chain_type(None, d.get("recv"), d.get("base"),
                                                 d.get("file", ""))
                if t and fld:
                    cands.append((len(pre) + len(suf), t, fld))
            cands.sort(key=lambda c: -c[0])
            got: list[tuple[str, str, float]] = []
            pick = [c for c in cands if (c[1], c[2]) in live] or cands[:1]
            if pick:
                best = pick[0][0]
                for _n, t, fld in pick:
                    if _n == best and slot(t, fld) not in [g[0] for g in got]:
                        got.append((slot(t, fld), "EXTRACTED", 0.9))
            elif not cands:
                for pre, t in _STATIC_KEY_FALLBACK:
                    if key.startswith(pre) and len(key) > len(pre):
                        got.append((slot(t, key[len(pre):]), "INFERRED", 0.6))
                        break
            if ("static_call", key) in live:
                got.append((slot("static_call", key), "EXTRACTED", 0.9))
            key_cache[key] = got
            return got

        for d in dispatches:
            caller, field_name = d["src_key"], d["field"]
            if caller not in self.node_keys:
                continue
            src_file, line = d.get("file", ""), d.get("line", 0)
            if d.get("wrap"):
                w = d["wrap"]
                if w in STATIC_CALL_PRIMS:
                    key = d["name"]
                elif w in wrappers:
                    key = wrappers[w].replace("{}", d["name"])
                else:
                    continue                  # `f(x)(y)`: not a static call
                got = static_targets(key)
                self.report["static_calls" if got else "static_calls_unresolved"] += 1
                for sk, conf, score in got:
                    out.append(EdgeRec(caller, sk, "calls_slot", conf, score, score,
                                       src_file, line))
                continue
            if d.get("table"):
                same = f"slot::{src_file}::{d['table']}[]"
                cands = tables.get(d["table"], [])
                pick = [same] if same in cands else (cands if len(cands) == 1 else [])
                if pick:
                    self.report["table_dispatches"] += 1
                    out.append(EdgeRec(caller, pick[0], "calls_slot", "EXTRACTED", 1.0, 1.0,
                                       src_file, line))
                continue
            types = slots.get(field_name) or set()
            typed = sorted(t for t in types if t != "?")
            prev = d.get("prev")
            exact = None
            if d.get("stype") or d.get("base"):
                # declared types all the way: `struct Qdisc *q; q->ops->change()`,
                # `vcpu->arch.cb(` (kvm_vcpu.arch is a kvm_vcpu_arch), globals
                exact = chain_type(d.get("stype"), d.get("recv"), d.get("base"), src_file)
            if exact:
                # the receiver's type is known: exactly that struct's slot. If
                # nothing in the map fills it, the call still points at the
                # (empty) typed slot — a visible blind spot, never a guess at
                # other structs' same-named slots or untyped `?` fills
                sk = slot(exact, field_name)
                if exact not in types:
                    node = self.ext_nodes[sk]
                    node.meta = dict(node.meta or {}, unfilled=True)
                    node.signature = (f"function-pointer slot .{field_name} of struct {exact}: "
                                      f"no implementation found in the map (blind spot)")
                    self.report["dispatch_unfilled"] += 1
                else:
                    self.report["dispatches"] += 1
                out.append(EdgeRec(caller, sk, "calls_slot", "EXTRACTED", 0.9, 0.9,
                                   src_file, line))
                continue
            if not types:
                self.report["dispatch_no_slot"] += 1
                continue
            narrowed = sorted(set(typed) & member_types.get(prev, set())) if prev else []
            if narrowed:
                targets, conf, score = narrowed, "INFERRED", 0.6
            else:
                targets, conf, score = typed, "AMBIGUOUS", 0.3
            if len(targets) > 8:
                self.report["dispatch_capped"] += 1
                targets = sorted(targets, key=lambda t: -slot_size[(t, field_name)])[:8]
            if "?" in types:
                targets = targets + ["?"]
            self.report["dispatches"] += 1
            for t in targets:
                tconf, tscore = (conf, score) if t != "?" else ("AMBIGUOUS", 0.3)
                out.append(EdgeRec(caller, f"slot::{t}.{field_name}", "calls_slot",
                                   tconf, tscore, tscore, src_file, line))
        return out

    # -- Python: classes, MRO, re-exports ------------------------------------------
    def _py_index(self, inherits: list[dict]) -> None:
        self.py_bases: dict[str, list[str]] = defaultdict(list)
        self.py_children: dict[str, list[str]] = defaultdict(list)
        self.py_external_base: set[str] = set()   # classes with a base outside the repo
        for d in inherits:
            e = self._resolve_inherit(d)
            if e is not None:
                self.py_bases[e.src].append(e.dst)
                self.py_children[e.dst].append(e.src)
            elif d["name"] != "object":
                self.py_external_base.add(d["caller_key"])

    def _py_mro(self, start: str, _depth: int = 0) -> list[str]:
        """Python's method resolution order: C3 linearization (a diamond
        `D(B, C)`, `B(A)`, `C(A)` gives D, B, C, A — not depth-first D, B, A, C).
        Inconsistent or very deep hierarchies fall back to depth-first."""
        cache = self.__dict__.setdefault("_py_mro_cache", {})
        if start in cache:
            return cache[start]
        bases = list(self.py_bases.get(start, []))
        if not bases or _depth > 40:
            out = [start]
        else:
            seqs = [list(self._py_mro(b_, _depth + 1)) for b_ in bases] + [bases]
            out = [start]
            while True:
                seqs = [q for q in seqs if q]
                if not seqs:
                    break
                for q in seqs:
                    head = q[0]
                    if not any(head in r[1:] for r in seqs):
                        break
                else:
                    out = None                          # inconsistent: DFS fallback
                    break
                out.append(head)
                for q in seqs:
                    if q and q[0] == head:
                        q.pop(0)
            if out is None or start in out[1:]:
                out, seen, stack = [], set(), [start]
                while stack:
                    c = stack.pop(0)
                    if c in seen:
                        continue
                    seen.add(c)
                    out.append(c)
                    stack = list(self.py_bases.get(c, [])) + stack
        cache[start] = out
        return out

    def _py_descendants(self, start: str) -> list[str]:
        out, seen, todo = [], {start}, [start]
        while todo:
            for ch in self.py_children.get(todo.pop(), []):
                if ch not in seen:
                    seen.add(ch)
                    out.append(ch)
                    todo.append(ch)
        return out

    def _py_class(self, cls: str, src_file: str, cls_module: str | None) -> tuple[str | None, str]:
        """(class key, how) for a receiver class: imported module first, then
        this file, then a unique class of that name ("guess")."""
        if cls_module:
            target = self._resolve_py_module(cls_module, src_file)
            if target is None:
                parts = cls_module.lstrip(".").rsplit(".", 1)
                if len(parts) == 2:
                    target = self._resolve_py_module(
                        "." * (len(cls_module) - len(cls_module.lstrip("."))) + parts[0],
                        src_file)
            if target is None:
                return None, "external"           # requests.Session is not ours
            how = "guess" if getattr(self, "_py_last_guess", False) else "import"
            k = self._find_symbol(target, cls)
            return (k, how) if k and self.kind_of.get(k) == "class" else (None, "missing")
        local = f"{src_file}::{cls}"
        if self.kind_of.get(local) == "class":
            return local, "local"
        classes = self.by_class.get(cls, [])
        if len(classes) == 1:
            return classes[0], "guess"
        return None, "missing"

    def _resolve_py_method(self, d: dict) -> list[EdgeRec]:
        caller, name = d["caller_key"], d["name"]
        src_file, line, cls = d.get("file", ""), d.get("line", 0), d.get("cls")
        sup = cls.startswith("super:")
        via_self = cls.startswith("self:")   # only self./cls. calls can hit an override
        cname = cls[6:] if sup else (cls[5:] if via_self else cls)
        start, how = self._py_class(cname, src_file, d.get("cls_module"))
        if start is None:
            self.report["calls_external" if how == "external" else "calls_unresolved"] += 1
            return []
        chain = self._py_mro(start)
        if sup:
            chain = chain[1:]
        conf, score = ("INFERRED", 0.8) if how == "guess" else ("EXTRACTED", 1.0)
        out: list[EdgeRec] = []
        for i, c in enumerate(chain):
            mkey = f"{c}.{name}"
            variants = self.py_variants.get(mkey)
            if variants and mkey in self.node_keys:
                # `if PY38: def run() / else: def run()` inside the class body
                self.report["calls_ambiguous"] += 1
                return [EdgeRec(caller, k, "calls", "AMBIGUOUS", 0.4, 0.4, src_file, line)
                        for k in [mkey] + variants if k != caller]
            if mkey in self.node_keys and mkey != caller:
                # a base outside the repo (dict, threading.Thread) earlier in
                # the MRO may define it first: then this is only a candidate
                if any(x in self.py_external_base for x in chain[:i + 1]) and c != start:
                    conf, score = "AMBIGUOUS", 0.4
                out.append(EdgeRec(caller, mkey, "calls", conf, score, score, src_file, line))
                break
        if not out and any(x in self.py_external_base for x in chain):
            self.report["calls_external"] += 1   # inherited from an external base
        if via_self and not sup:
            # `self.hook()` in Base runs whatever the INSTANCE's class resolves:
            # an override in a subclass, or a method a sibling base supplies
            # (`class Final(LoggingMixin, Storage)`: LoggingMixin's self.save()
            # runs Storage.save) — walk each descendant's own MRO
            have = {e.dst for e in out}
            for c in self._py_descendants(start):
                for m in self._py_mro(c):
                    mkey = f"{m}.{name}"
                    if mkey in self.node_keys:
                        if mkey != caller and mkey not in have:
                            have.add(mkey)
                            out.append(EdgeRec(caller, mkey, "calls", "INFERRED", 0.7, 0.7,
                                               src_file, line))
                        break
        self.report["calls_resolved" if out else "calls_unresolved"] += 1
        return out

    def _find_symbol_py(self, file: str, name: str, depth: int = 4) -> str | None:
        """`name` defined in `file`, or re-exported by it (`from .impl import
        helper` in pkg/__init__.py), followed up to `depth` hops."""
        k = self._find_symbol(file, name)
        if k or depth == 0:
            return k
        for mod, sym, level in self.py_reexports.get(file, {}).get(name, []):
            target = self._resolve_py_module(("." * level) + mod, file) if mod or level else None
            if target is None and sym:
                target = self._resolve_py_module(
                    ("." * level) + (f"{mod}.{sym}" if mod else sym), file)
                if target:
                    return target if target in self.file_keys else None
            if target:
                got = self._find_symbol_py(target, sym, depth - 1)
                if got:
                    return got
        if not name.startswith("_"):
            # `from .impl import *` in pkg/__init__.py re-exports impl's public names
            for mod, _sym, level in self.py_reexports.get(file, {}).get("*", []):
                target = self._resolve_py_module(("." * level) + mod, file)
                if target and target != file:
                    got = self._find_symbol_py(target, name, depth - 1)
                    if got:
                        return got
        return None

    # -- Solidity: inheritance-aware internal calls and interface slots -------
    def _sol_remappings(self) -> list[tuple[str, str]]:
        got = getattr(self, "_sol_remaps", None)
        if got is not None:
            return got
        out: list[tuple[str, str]] = []
        root = self.store.get_meta("root")
        if root:
            import os
            import re as _re
            texts = []
            for fname in ("remappings.txt", "foundry.toml"):
                p = os.path.join(root, fname)
                if os.path.isfile(p):
                    try:
                        texts.append(open(p, encoding="utf-8", errors="replace").read())
                    except OSError:
                        pass
            for t in texts:
                for m in _re.finditer(r"""['"]?([@\w./-]+/?)=([\w./-]+)['"]?""", t):
                    out.append((m.group(1), m.group(2)))
        out.sort(key=lambda pr: -len(pr[0]))         # longest prefix wins
        self._sol_remaps = out
        return out

    def _resolve_sol_import(self, spec: str, src_file: str) -> str | None:
        if spec.startswith("."):
            cand = posixpath.normpath(posixpath.join(posixpath.dirname(src_file), spec))
            return cand if cand in self.files else None
        for prefix, target in self._sol_remappings():
            if spec.startswith(prefix):
                cand = posixpath.normpath(target + spec[len(prefix):])
                if cand in self.files:
                    return cand
        if spec in self.files:
            return spec
        # node_modules / lib layouts: the longest unique path suffix
        parts = spec.split("/")
        for i in range(len(parts) - 1):
            suffix = "/".join(parts[i:])
            hits = [f for f in self.files if f.endswith("/" + suffix)]
            if len(hits) == 1:
                return hits[0]
            if hits:
                return None
        return None

    def _sol_import_closure(self, src_file: str) -> set[str]:
        cache = getattr(self, "_sol_clos", None)
        if cache is not None and src_file in cache:
            return cache[src_file]
        seen, todo = {src_file}, [src_file]
        while todo:
            f = todo.pop()
            for g in self.sol_imports.get(f, ()):
                if g not in seen:
                    seen.add(g)
                    todo.append(g)
        if cache is not None:
            cache[src_file] = seen
        return seen

    def _sol_contract(self, name: str, src_file: str) -> str | None:
        """Contract/interface/library key for `name` as seen from `src_file`:
        import aliases first; with several same-named contracts (a test copy
        of IERC20), the one reachable through the file's imports."""
        name = self.sol_aliases.get(src_file, {}).get(name, name)
        local = f"{src_file}::{name}"
        if self.kind_of.get(local) in _SOL_CONTRACT_KINDS:
            return local
        cands = [k for k in self.by_class.get(name, ())
                 if self.kind_of.get(k) in _SOL_CONTRACT_KINDS]
        if len(cands) == 1:
            return cands[0]
        if cands:
            reach = self._sol_import_closure(src_file)
            near = [k for k in cands if k.split("::")[0] in reach]
            if len(near) == 1:
                return near[0]
            self.report["sol_contract_ambiguous"] += 1
        return None

    def _sol_index(self, inherits: list[dict]) -> None:
        """child contract -> base contracts (literal `is A, B` lists)."""
        self.sol_bases: dict[str, list[str]] = defaultdict(list)
        self.sol_children: dict[str, list[str]] = defaultdict(list)
        self._sol_lin_cache: dict[str, list[str]] = {}
        self.sol_unresolved_base: set[str] = set()
        self.sol_guessed_base: set[str] = set()      # children with an ambiguous base
        for d in inherits:
            child = d["caller_key"]
            base = self._sol_contract(d["name"], d.get("file", ""))
            bases = [base] if base else []
            if not base:
                # several contracts carry that name and the imports do not
                # decide: each may be the base. Link all of them (a write to an
                # inherited variable must land somewhere), marked as a guess.
                name = self.sol_aliases.get(d.get("file", ""), {}).get(d["name"], d["name"])
                bases = sorted(k for k in self.by_class.get(name, ())
                               if self.kind_of.get(k) in _SOL_CONTRACT_KINDS)
                if bases:
                    self.sol_guessed_base.add(child)
                else:
                    self.sol_unresolved_base.add(child)
            for base in bases:
                if base != child:
                    self.sol_bases[child].append(base)
                    self.sol_children[base].append(child)
        self.sol_free: dict[str, list[str]] = defaultdict(list)
        self.sol_state_type: dict[str, str] = {}
        self.sol_state_decl: dict[str, str] = {}     # state var -> declared type text
        self.sol_returns_storage: dict[str, list[str]] = {}   # accessor fn -> names
        self.sol_readonly: set[str] = set()          # `view` / `pure` functions
        self.sol_storage_fn: set[str] = set()        # functions with a `storage` parameter
        self.sol_fn_by_name: dict[str, list[str]] = defaultdict(list)
        for r in self.store.conn.execute(
                "SELECT n.key, n.meta FROM nodes n WHERE n.kind = 'state_var'"):
            try:
                t = json.loads(r["meta"]).get("type", "") if r["meta"] else ""
            except json.JSONDecodeError:
                t = ""
            words = [w for w in t.split() if w not in (
                "public", "private", "internal", "immutable", "constant", "override")]
            if words:
                self.sol_state_type[r["key"]] = words[-1]
            try:
                vmeta = json.loads(r["meta"]) if r["meta"] else {}
            except json.JSONDecodeError:
                vmeta = {}
            self.sol_state_decl[r["key"]] = vmeta.get("decl_type") or t
        # (contract, method) -> [(key, arity)] incl. overloads `C.f@12`
        self.sol_methods: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
        self.sol_ptypes: dict[str, list[str]] = {}
        for r in self.store.conn.execute(
                "SELECT n.key, n.meta FROM nodes n JOIN files f ON n.file_id=f.id "
                "WHERE f.path LIKE '%.sol' AND n.kind IN "
                "('function','modifier','constructor','fallback','receive') "
                "AND (n.meta IS NULL OR n.meta NOT LIKE '%\"unresolved\": true%')"):
            path, _, qual = r["key"].partition("::")
            cname, _, meth = qual.rpartition(".")
            meth = meth.split("@")[0]
            self.sol_fn_by_name[meth].append(r["key"])
            if r["meta"] and ('"mutability": "view"' in r["meta"]
                              or '"mutability": "pure"' in r["meta"]):
                self.sol_readonly.add(r["key"])
            if r["meta"] and '"storage_params": true' in r["meta"]:
                self.sol_storage_fn.add(r["key"])
            if not cname:                          # free (file-level) function
                self.sol_free[meth].append(r["key"])
                continue
            try:
                arity = int(json.loads(r["meta"]).get("arity", -1)) if r["meta"] else -1
            except (ValueError, json.JSONDecodeError):
                arity = -1
            self.sol_methods[(f"{path}::{cname}", meth)].append((r["key"], arity))
            try:
                pt = json.loads(r["meta"]).get("param_types") if r["meta"] else None
            except json.JSONDecodeError:
                pt = None
            if pt:
                self.sol_ptypes[r["key"]] = pt
            if r["meta"] and '"returns_storage"' in r["meta"]:
                try:
                    self.sol_returns_storage[r["key"]] = list(
                        json.loads(r["meta"]).get("returns_storage") or [])
                except json.JSONDecodeError:
                    pass

    _SOL_WRITE_CONF = {"direct": ("EXTRACTED", 1.0), "alias": ("INFERRED", 0.7),
                       "slot": ("AMBIGUOUS", 0.4), "call": ("AMBIGUOUS", 0.4)}
    _SOL_VALUE_RE = re.compile(r"^(?:u?int\d*|address(?: payable)?|bool|bytes\d*|string|"
                               r"u?fixed\w*)$")
    # `bytes` and `string` state can be written through a storage pointer
    _SOL_SCALAR_RE = re.compile(r"^(?:u?int\d*|address(?: payable)?|bool|bytes\d+|"
                                r"u?fixed\w*)$")

    def _sol_ref_type(self, var_key: str) -> bool:
        """Can other code write this state variable through a reference to it?
        True for a mapping, an array, a struct; False for a value type (number,
        address, bool, contract / interface, enum). Unknown user types count
        as True: an extra candidate writer is cheaper than a hidden one."""
        t = self.sol_state_decl.get(var_key, "")
        if not t:
            return True
        if t.startswith("mapping") or t.endswith("]"):
            return True
        if self._SOL_SCALAR_RE.match(t):
            return False
        leaf = t.rsplit(".", 1)[-1]
        if leaf in self.sol_struct_names:
            return True                           # also when a contract / enum shares the name
        if leaf in self.sol_value_types:
            return False
        if any(self.kind_of.get(k) in ("contract", "interface")
               for k in self.by_class.get(leaf, [])):
            return False
        return True

    def _resolve_sol_state(self, d: dict, _depth: int = 0) -> list[EdgeRec]:
        """`sol_state`: function `src_key` of contract `recv` writes `name`.
        The name is looked up through the contract's linearization: its own
        state variables first, then each base contract's. A name that is a
        function handing out a storage reference (`returns (T storage)`)
        stands for the variables that function returns."""
        contract, name, how = d.get("recv") or "", d["name"], d.get("value") or "direct"
        if contract not in self.node_keys or d["src_key"] not in self.node_keys:
            return []
        if d["src_key"] in self.sol_readonly:
            return []                             # the compiler forbids it
        if how == "call" and _depth == 0:
            # handed to `via(...)`. Only a function that takes a `storage`
            # parameter can receive it; if every such function of that name is
            # view / pure and returns no reference, nothing can be written
            # through the call. No such function in the map (an imported
            # library): the hand-off stays a candidate write.
            targets = [t for t in self.sol_fn_by_name.get(d.get("field") or "", [])
                       if t in self.sol_storage_fn]
            if targets and all(t in self.sol_readonly and t not in self.sol_returns_storage
                               for t in targets):
                return []
        chain = self._sol_linearized(contract)
        if d.get("prev"):
            # `Base.total = x`: only when Base really is this contract or a base
            chain = [c for c in chain if c.rsplit("::", 1)[-1] == d["prev"]]
            chain = self._sol_linearized(chain[0]) if chain else []
            if not chain:
                return []
        conf, score = self._SOL_WRITE_CONF.get(how, ("AMBIGUOUS", 0.4))
        for c in chain:
            key = f"{c}.{name}"
            if self.kind_of.get(key) == "state_var":
                if how in ("alias", "call") and not self._sol_ref_type(key):
                    return []
                self.report["sol_state_writes"] += 1
                if c != contract and any(x in self.sol_guessed_base for x in chain):
                    conf, score = "AMBIGUOUS", 0.4    # which base it inherits is a guess
                    more = [f"{o}.{name}" for o in chain
                            if o != c and self.kind_of.get(f"{o}.{name}") == "state_var"]
                    return [EdgeRec(d["src_key"], k, "writes", conf, score, score,
                                    d.get("file"), d.get("line", 0)) for k in [key] + more]
                return [EdgeRec(d["src_key"], key, "writes", conf, score, score,
                                d.get("file"), d.get("line", 0))]
            if _depth < 3:
                for mkey, _arity in self.sol_methods.get((c, name), []):
                    roots = self.sol_returns_storage.get(mkey)
                    if roots is None:
                        continue
                    out: list[EdgeRec] = []
                    for root in roots:
                        out += self._resolve_sol_state(
                            dict(d, name=root, recv=c,
                                 value="call" if how == "call" else "alias"), _depth + 1)
                    if out:
                        return out
        if how != "call" and any(x in self.sol_unresolved_base for x in chain):
            # a base contract is not in the map: the name may be its variable
            self.report["sol_state_unresolved_base"] += 1
        return []

    def _sol_descendants(self, start: str) -> list[str]:
        out, seen, todo = [], {start}, [start]
        while todo:
            c = todo.pop()
            for ch in self.sol_children.get(c, []):
                if ch not in seen:
                    seen.add(ch)
                    out.append(ch)
                    todo.append(ch)
        return out

    def _sol_linearized(self, start: str) -> list[str]:
        """Solidity's C3 linearization (most derived first). Bases are listed
        "most base-like" first in source, so they are merged right-to-left:
        L(X) = X + merge(L(Bn), ..., L(B1), [Bn, ..., B1]). Falls back to a
        breadth-first order if the hierarchy cannot be linearized."""
        cache = self._sol_lin_cache
        if start in cache:
            return cache[start]
        cache[start] = [start]                    # cycle guard
        bases = list(reversed(self.sol_bases.get(start, [])))
        seqs = [list(self._sol_linearized(b)) for b in bases] + [list(bases)]
        out = [start]
        while any(seqs):
            seqs = [q for q in seqs if q]
            for q in seqs:
                head = q[0]
                if not any(head in r[1:] for r in seqs):
                    break
            else:                                  # inconsistent: BFS fallback
                rest, seen = [], set(out)
                for q in seqs:
                    for x in q:
                        if x not in seen:
                            seen.add(x)
                            rest.append(x)
                out += rest
                break
            out.append(head)
            for q in seqs:
                if q and q[0] == head:
                    q.pop(0)
        cache[start] = out
        return out

    def _sol_pick(self, overloads: list[tuple[str, int]], arity: int | None,
                  caller: str) -> tuple[list[str], str]:
        cands = [(k, a) for k, a in overloads if k != caller]
        if not cands:
            return [], ""
        if len(cands) == 1:
            return [cands[0][0]], "EXTRACTED"
        if arity is not None:
            by_arity = [k for k, a in cands if a == arity]
            if len(by_arity) == 1:
                return by_arity, "EXTRACTED"
        return sorted(k for k, _a in cands), "AMBIGUOUS"

    def _resolve_sol_lib(self, d: dict, libs: list[str]) -> list[EdgeRec]:
        """`x.f(a)` under `using L1 for T; using L2 for T`: candidates are every
        attached library's `f` whose arity and parameter types fit `(x, a)`,
        as the compiler would pick. One left = that one; several = AMBIGUOUS;
        receiver of unknown type = never better than INFERRED."""
        caller, name = d["caller_key"], d["name"]
        src_file, line, arity = d.get("file", ""), d.get("line", 0), d.get("arity")
        types = d.get("types") or []
        cands: list[str] = []
        for lib in libs:
            lk = self._sol_contract(lib, src_file)
            for k, a in self.sol_methods.get((lk, name), []) if lk else []:
                if k == caller or (arity is not None and a >= 0 and a != arity):
                    continue
                pt = self.sol_ptypes.get(k, [])
                if all(_sol_compat(want, have) for want, have in zip(types, pt)):
                    cands.append(k)
        cands = sorted(set(cands))
        if not cands:
            return []
        self._sol_typed_sites.add((caller, line, name))
        if len(cands) == 1:
            conf = "EXTRACTED" if types and types[0] else "INFERRED"
        else:
            conf = "AMBIGUOUS"
        self.report["calls_resolved" if conf != "AMBIGUOUS" else "calls_ambiguous"] += 1
        score = {"EXTRACTED": 1.0, "INFERRED": 0.8}.get(conf, 0.4)
        return [EdgeRec(caller, k, "calls", conf, score, score, src_file, line) for k in cands]

    def _resolve_sol_call(self, d: dict) -> list[EdgeRec] | None:
        """Internal / inherited / super / library / constructor calls in .sol.
        None = not handled here (fall back to bare-name resolution)."""
        caller, name, cls = d["caller_key"], d["name"], d.get("cls")
        src_file, line, arity = d.get("file", ""), d.get("line", 0), d.get("arity")
        mode = "internal"
        if cls and cls.startswith("lib:"):
            return self._resolve_sol_lib(d, cls[4:].split(","))
        elif cls and cls.startswith("super:"):
            mode, cls = "super", cls[6:]
        start = self._sol_contract(cls, src_file) if cls else None
        if start:
            chain = self._sol_linearized(start)
            if mode == "super":
                chain = chain[1:]
            for c in chain:
                overloads = self.sol_methods.get((c, name))
                if not overloads:
                    continue
                keys, conf = self._sol_pick(overloads, arity, caller)
                if not keys:
                    continue
                self.report["calls_resolved" if conf == "EXTRACTED" else "calls_ambiguous"] += 1
                score = 1.0 if conf == "EXTRACTED" else 0.4
                out = [EdgeRec(caller, k, "calls", conf, score, score, src_file, line)
                       for k in keys]
                if mode == "internal":
                    # a virtual hook called from contract X runs the override of
                    # whichever descendant of X the instance is (H3)
                    for desc in self._sol_descendants(start):
                        for k, _a in self.sol_methods.get((desc, name), []):
                            if k != caller and k not in keys:
                                out.append(EdgeRec(caller, k, "calls", "INFERRED", 0.7,
                                                   0.7, src_file, line))
                return out
        if mode == "lib":
            return []                         # speculative `using L for T` probe: silent
        # not in the inheritance chain: only a FREE function can be meant —
        # never another contract's internal function (an unresolved base, e.g.
        # an uninitialized OpenZeppelin submodule, must not be "found" elsewhere)
        frees = self.sol_free.get(name, [])
        if frees:
            reach = self._sol_import_closure(src_file)
            pick = [k for k in frees if k.split("::")[0] in reach]   # must be imported
            if not pick:
                self.report["calls_unresolved"] += 1
                return []
            conf = "EXTRACTED" if len(pick) == 1 else "AMBIGUOUS"
            score = {"EXTRACTED": 1.0, "INFERRED": 0.8}.get(conf, 0.4)
            self.report["calls_resolved"] += 1
            return [EdgeRec(caller, k, "calls", conf, score, score, src_file, line)
                    for k in sorted(pick) if k != caller]
        self.report["calls_unresolved"] += 1
        return []

    def _resolve_sol_guard(self, d: dict) -> list[EdgeRec]:
        """`function f() onlyOwner` -> the modifier visible from the contract
        (own or inherited); the per-file placeholder only if none is."""
        got = self._resolve_sol_call(dict(d, guard=False))
        got = [e for e in got if self.kind_of.get(e.dst) == "modifier"]
        if not got:
            contract = d["caller_key"].rpartition(".")[0]
            ph = f"{contract}.{d['name']}"
            if ph in self.node_keys:
                got = [EdgeRec(d["caller_key"], ph, "guarded_by", "EXTRACTED", 1.0, 1.0,
                               d.get("file", ""), d.get("line", 0))]
        for e in got:
            e.relation = "guarded_by"
        return got

    def _resolve_sol_dispatch(self, dispatches: list[dict],
                              usings: list[dict]) -> list[EdgeRec]:
        """`IERC20(t).transfer(` / `pool.settle(` -> slot T.method -> the
        definition visible on T (T itself or inherited) plus every override /
        implementation in contracts deriving from T. Slots are keyed by the
        RESOLVED contract (two `IPool`s never merge) and, when T overloads the
        method, by argument count. `using L for T global` from any file adds
        the library / free-function targets."""
        out: list[EdgeRec] = []
        global_using: dict[str, list[str]] = defaultdict(list)
        for u in usings:
            global_using[u.get("stype") or ""].append(u["name"])
        impls_done: set[str] = set()
        for d in dispatches:
            caller, stype, meth = d["src_key"], d.get("stype"), d["field"]
            src_file, line, arity = d.get("file", ""), d.get("line", 0), d.get("arity")
            inherited = False
            if not stype and d.get("prev") and caller in self.node_keys:
                # `vault.settle()`: `vault` may be a state variable of this
                # contract or of any base — its declared type types the call
                contract = caller.rpartition(".")[0]
                for c in self._sol_linearized(contract) if contract in self.node_keys else []:
                    t = self.sol_state_type.get(f"{c}.{d['prev']}")
                    if t:
                        stype = t
                        inherited = True
                        break
            if caller not in self.node_keys or not stype:
                continue
            lib_edges: list[EdgeRec] = []
            for lib in global_using.get(stype, []):
                lk = self._sol_contract(lib, src_file)
                if lk and (lk, meth) in self.sol_methods:
                    keys, conf = self._sol_pick(self.sol_methods[(lk, meth)],
                                                None if arity is None else arity + 1, caller)
                    lib_edges += [EdgeRec(caller, k, "calls", conf, 1.0, 1.0, src_file, line)
                                  for k in keys]
                elif lib == meth and self.sol_free.get(meth):
                    lib_edges += [EdgeRec(caller, k, "calls", "INFERRED", 0.8, 0.8,
                                          src_file, line) for k in self.sol_free[meth]]
            out += lib_edges
            base = self._sol_contract(stype, src_file)
            chain = self._sol_linearized(base) if base else []
            overloads = [x for c in chain for x in self.sol_methods.get((c, meth), [])]
            if inherited and not base and (
                    stype == "mapping" or "[" in stype or self._SOL_VALUE_RE.match(stype)):
                # `bal.credit(a, x)` on a mapping / array / number: it can only be
                # a `using L for ...` library call — keep the bare-name link
                self.report["dispatch_not_on_type"] += 1
                continue
            if inherited:
                # the type came from a base contract's variable. If that type is
                # in the map and neither it nor a contract deriving from it has
                # the method, the call is a `using L for T` library call the
                # caller's file declares: keep the bare-name link, never
                # invent `slot::T.method`
                if (base and not overloads and not lib_edges and not any(
                        self.sol_methods.get((c, meth)) for c in self._sol_descendants(base))):
                    self.report["dispatch_not_on_type"] += 1
                    continue
                self._sol_typed_sites.add((caller, line, meth))
            suffix = f"/{arity}" if arity is not None and len(overloads) > 1 else ""
            sk = f"slot::{base or stype}.{meth}{suffix}"
            tname = base.split("::")[-1] if base else stype
            if sk not in self.ext_nodes:
                self.ext_nodes[sk] = NodeRec(
                    sk, f"{tname}.{meth}", "slot", None, None, None,
                    f"external call target {tname}.{meth}"
                    + (f" ({arity} args)" if suffix else ""), None,
                    {"struct": tname, "field": meth, "language": "solidity",
                     "contract": base})
            self.report["dispatches"] += 1
            out.append(EdgeRec(caller, sk, "calls_slot", "EXTRACTED", 1.0, 1.0, src_file, line))
            if sk in impls_done:
                continue
            impls_done.add(sk)
            if not base:
                self.report["dispatch_external_type"] += 1   # interface not in repo
                continue
            want = None if not suffix else arity
            for c in chain:                                  # T itself or inherited
                ov = self.sol_methods.get((c, meth))
                if ov:
                    keys, conf = self._sol_pick(ov, want, "")
                    for k in keys:
                        out.append(EdgeRec(sk, k, "may_call", conf, 0.9, 0.9, None, None))
                    break
            for c in self._sol_descendants(base):            # overrides / implementations
                ov = self.sol_methods.get((c, meth), [])
                if want is not None:
                    ov = [x for x in ov if x[1] == want] or ov
                for k, _a in ov:
                    out.append(EdgeRec(sk, k, "may_call", "INFERRED", 0.8, 0.8, None, None))
        return out

    # -- C/C++: include-graph-aware resolution ------------------------------------
    def _c_header_index(self) -> dict[str, list[str]]:
        """'linux/slab.h' -> every file ending in /linux/slab.h (all path suffixes)."""
        idx = getattr(self, "_c_suffix_idx", None)
        if idx is None:
            idx = defaultdict(list)
            for f in self.files:
                if f.endswith(_C_EXTS):
                    parts = f.split("/")
                    for i in range(len(parts)):
                        idx["/".join(parts[i:])].append(f)
            self._c_suffix_idx = idx
        return idx

    def _resolve_c_include(self, spec: str, from_file: str) -> list[tuple[str, str]]:
        """`#include "x.h"` / `<linux/slab.h>` -> [(repo file, confidence)].
        Relative to the includer first; otherwise every file whose path ends in
        the spec, ranked by directory prefix shared with the includer
        (arch/x86/... -> arch/x86/include/asm/...) then path depth
        (include/linux/x.h beats tools/include/linux/x.h). A tie means the
        build configuration decides (`<asm/io.h>` from drivers/: one per
        arch): ALL tied files are kept, AMBIGUOUS — never an alphabetical pick."""
        spec = posixpath.normpath(spec.strip())
        rel = posixpath.normpath(posixpath.join(posixpath.dirname(from_file), spec))
        if rel in self.files:
            return [(rel, "EXTRACTED")]
        cands = [p for p in self._c_header_index().get(spec, []) if _arch_ok(from_file, p)]
        if not cands and spec.startswith("asm/"):
            # arch without its own copy: the build maps it to asm-generic
            cands = [p for p in self._c_header_index().get("asm-generic/" + spec[4:], [])
                     if _arch_ok(from_file, p)]
        if not cands:
            return []
        # a sub-project's private include root (`tools/include/`,
        # `tools/virtio/`) is searched only by code INSIDE that sub-project;
        # the top-level `include/` and arch roots are searched by everyone
        seen_by_src = [p for p in cands if _include_root_visible(p[:-len(spec)], from_file)]
        if not seen_by_src and spec.startswith("asm/"):
            # arch/hexagon has no asm/barrier.h: the build maps it to asm-generic,
            # never to a tools/ copy
            seen_by_src = [p for p in self._c_header_index().get("asm-generic/" + spec[4:], [])
                           if _arch_ok(from_file, p)
                           and _include_root_visible(p[:-len(spec) - 8], from_file)]
        if seen_by_src:
            cands = seen_by_src
            if len(cands) > 1:
                # the compiler searches roots IN ORDER (arch/X/include, include/,
                # arch/X/include/uapi, include/uapi): the first root holding the
                # file wins — include/linux/module.h beats include/uapi/linux/module.h.
                # Arch roots stay a build choice (one per arch), so they keep the
                # generic include/ copy as an alternative.
                ranked = sorted(((_root_rank(p[:-len(spec)]), p) for p in cands),
                                key=lambda x: (x[0] is None, x[0] or 0, x[1]))
                best = ranked[0][0]
                if any(r is None for r, _p in ranked):
                    best = None           # a sub-project root is involved: order unknown
                if best is not None:
                    if best == 0:
                        cands = [p for r, p in ranked if r in (0, 1)]
                    else:
                        cands = [p for r, p in ranked if r == best]
                    if len(cands) > 1:            # a build choice, never a depth guess
                        self.report["c_includes_config_dependent"] += 1
                        return [(p, "AMBIGUOUS") for p in cands[:_C_MAX_ALTERNATIVES]]
        elif spec in _STD_C_HEADERS or spec.startswith(_STD_C_DIRS):
            # `<stdio.h>` in a userspace sample: the C library's header, not
            # a same-named repo file (arch/powerpc/boot/stdio.h, nolibc)
            return []
        else:
            # nothing on a known search path: a nearby file may still be meant
            # (a driver's own -I dir: dc/inc/resource.h), but never a file
            # inside a SEPARATE sub-project (tools/: it has its own include/)
            # — `asm/unistd_32.h` is generated at build time, not tools' copy
            subs = self._c_subprojects()
            cands = [p for p in cands if not any(
                d in subs and not from_file.startswith(d + "/")
                for d in _prefixes(p))]
            if not cands:
                return []
        if len(cands) == 1:
            return [(cands[0], "EXTRACTED")]
        src_parts = from_file.split("/")

        def shared(p: str) -> int:
            n = 0
            for a, b in zip(src_parts[:-1], p.split("/")[:-1]):
                if a != b:
                    break
                n += 1
            return n
        rank = {p: (-shared(p), p.count("/")) for p in cands}
        best = min(rank.values())
        top = sorted(p for p in cands if rank[p] == best)
        if len(top) == 1:
            return [(top[0], "INFERRED")]
        self.report["c_includes_config_dependent"] += 1
        return [(p, "AMBIGUOUS") for p in top[:_C_MAX_ALTERNATIVES]]

    def _c_includers(self) -> dict[str, set[str]]:
        """header -> the .c files that #include it directly."""
        got = getattr(self, "_c_incl_rev", None)
        if got is None:
            got = defaultdict(set)
            for src, targets in self.c_includes.items():
                if src.endswith((".c", ".cc", ".cpp", ".cxx")):
                    for t, _certain in targets:
                        got[t].add(src)
            self._c_incl_rev = got
        return got

    def _c_subprojects(self) -> set[str]:
        """Directories that carry their own `include/` tree (`tools`,
        `tools/testing/selftests/kvm`, `arch/x86`): separate sub-projects."""
        got = getattr(self, "_c_subs", None)
        if got is None:
            got = set()
            for f in self.files:
                i = f.find("/include/")
                if i > 0:
                    got.add(f[:i])
            self._c_subs = got
        return got

    def _c_visible(self, src_file: str) -> tuple[set[str], set[str]]:
        """(certain, all): files whose declarations `src_file` sees through its
        transitive #include closure. `certain` follows only includes that were
        resolved without a choice; `all` also follows inferred/ambiguous ones."""
        cache = self._c_vis_cache
        got = cache.get(src_file)
        if got is not None:
            return got
        out = []
        for only_certain in (True, False):
            seen = {src_file}
            todo = [src_file]
            while todo:
                f = todo.pop()
                for g, certain in self.c_includes.get(f, ()):
                    # arch/x86 code never sees arch/arm64 headers, however a
                    # generic header in between resolved `<asm/...>`
                    if (certain or not only_certain) and g not in seen \
                            and _arch_ok(src_file, g):
                        seen.add(g)
                        todo.append(g)
            out.append(seen)
        if len(cache) > 256:
            cache.clear()
        cache[src_file] = (out[0], out[1])
        return cache[src_file]

    def _c_config_alts(self, pool: list[str], kinds: tuple[str, ...], src_file: str,
                       chosen: list[str]) -> list[str]:
        """Other DEFINITIONS (bodies or macros, never prototypes) of the name in
        the files `src_file` may include. C allows one definition per
        translation unit, so any such alternative means a preprocessor choice."""
        _certain, reach = self._c_visible(src_file)
        chosen_files = {k.split("::")[0] for k in chosen}
        return [k for k in pool
                if self.kind_of.get(k) in kinds and k.split("::")[0] in reach
                and k.split("::")[0] not in chosen_files
                and (k in self.c_defs or self.kind_of.get(k) == "macro")
                and _arch_ok(src_file, k.split("::")[0])]

    def _c_collapse(self, keys: list[str]) -> list[str]:
        """Same-file declaration + definition of one function: a forward
        declaration (`static f();` ... `static f() {}`) is the same function —
        keep the definition. A non-static prototype next to a static stub is
        the `#ifdef CONFIG_X int f(); #else static inline int f() {} #endif`
        pattern — two configurations, keep both."""
        by_file: dict[str, list[str]] = defaultdict(list)
        for k in keys:
            by_file[k.split("::")[0]].append(k)
        out: list[str] = []
        for f, ks in by_file.items():
            defs = [k for k in ks if k in self.c_defs or self.kind_of.get(k) == "macro"]
            decls = [k for k in ks if k not in defs]
            if defs and decls and all((k in self.c_static) == (defs[0] in self.c_static)
                                      for k in decls):
                out.extend(defs)              # forward declaration(s) + body
            else:
                out.extend(ks)
        return sorted(out)

    def _drop_stubs(self, keys: list[str]) -> list[str]:
        """`#ifdef CONFIG_X int f(); #else static inline int f() { return 0; }`:
        when the real declaration/definition is a candidate too, the config-off
        stub is not what a normal build calls. Dropped stubs are remembered so
        the call can still be linked to them, labelled."""
        real = [k for k in keys if k not in self.c_stub]
        if not real or len(real) == len(keys):
            return keys
        # two BODIES in one file (`#ifdef FAST f(){..} #else f(){..}`) are two
        # configurations of the same code, not a stub and its real function
        f = lambda k: k.split("::")[0]
        drop = [k for k in keys if k in self.c_stub
                and not any(r in self.c_defs and f(r) == f(k) for r in real)]
        if not drop:
            return keys
        self._last_stubs = drop
        return [k for k in keys if k not in drop]

    def _resolve_c_name(self, name: str, src_file: str,
                        kinds: tuple[str, ...]) -> tuple[list[str], str, float, str]:
        """(keys, confidence, score, how) for a C identifier used in `src_file`.
        A target chosen over a config-off stub holds only when that config
        is on: never better than INFERRED."""
        keys, conf, score, how = self._resolve_c_name_inner(name, src_file, kinds)
        if self._last_stubs and conf == "EXTRACTED":
            conf, score = "INFERRED", min(score, 0.7)
        return keys, conf, score, how

    def _resolve_c_name_inner(self, name: str, src_file: str,
                              kinds: tuple[str, ...]) -> tuple[list[str], str, float, str]:
        pool = list(self.by_name.get(name, ()))
        if "variable" in kinds:
            pool += self.var_by_name.get(name, [])
        self._last_stubs = []
        here = self._c_collapse([k for k in pool if self.kind_of.get(k) in kinds
                                 and k.split("::")[0] == src_file])
        if len(here) >= 1:
            alts = self._c_config_alts(pool, kinds, src_file, here)
            real = self._drop_stubs(here + alts)
            if len(real) == 1:
                return real, "EXTRACTED", 1.0, "local"
            here = [k for k in here if k in real]
            alts = [k for k in alts if k in real]
        if len(here) == 1:
            if alts:
                # `#ifndef HAVE_ARCH_CSUM_ADD csum_add() {..}` here, and an
                # included arch header defines csum_add too: one is compiled out
                return sorted(here + alts)[:_C_MAX_ALTERNATIVES], "AMBIGUOUS", 0.4, "local-config"
            return here, "EXTRACTED", 1.0, "local"
        if len(here) > 1:
            # one file, several definitions: `#ifdef A f(){..} #else f(){..}`
            return here[:_C_MAX_ALTERNATIVES], "AMBIGUOUS", 0.4, "local-ambiguous"
        cands = [k for k in pool if self.kind_of.get(k) in kinds
                 and k.split("::")[0] != src_file and _arch_ok(src_file, k.split("::")[0])]
        if not cands:
            return [], "", 0.0, "none"
        certain, reach = self._c_visible(src_file)
        # `static` = private to the translation unit, which INCLUDES its headers:
        # a static inline in an included header is visible (copy_from_user),
        # a static in another .c file never is
        for tier, files in (("include", certain), ("include-inferred", reach)):
            seen = self._c_collapse([k for k in cands if k.split("::")[0] in files])
            if not seen:
                continue
            if tier == "include":
                # a definition reached through an include whose target is a
                # CHOICE (`<asm/processor.h>`: one per arch) may replace the
                # certain one: `#ifndef ARCH_HAS_PREFETCHW` generic fallbacks
                alts = self._c_config_alts(pool, kinds, src_file, seen)
                real = self._drop_stubs(seen + alts)
                if alts and len(real) > 1:
                    return sorted(real)[:_C_MAX_ALTERNATIVES], "AMBIGUOUS", 0.4, \
                        "include-config"
                seen = real
            else:
                seen = self._drop_stubs(seen)
            if len(seen) == 1:
                return (seen, "EXTRACTED", 0.95, tier) if tier == "include" \
                    else (seen, "INFERRED", 0.7, tier)
            return seen[:_C_MAX_ALTERNATIVES], "AMBIGUOUS", 0.4, tier + "-ambiguous"
        # a header compiled inside ONE .c file (a template like paging_tmpl.h,
        # #included by mmu.c only): its bodies see that file's own (static)
        # functions and everything that file includes before it
        if src_file.endswith((".h", ".hh", ".hpp")):
            inc = self._c_includers().get(src_file, set())
            if len(inc) == 1:
                host = next(iter(inc))
                files = {host} | self._c_visible(host)[0]
                seen = self._drop_stubs(self._c_collapse(
                    [k for k in pool if self.kind_of.get(k) in kinds
                     and k.split("::")[0] in files and k.split("::")[0] != src_file]))
                bodies = [k for k in seen if k in self.c_defs or self.kind_of.get(k) == "macro"]
                if len(bodies) == 1 and all(k in self.c_defs or k == bodies[0]
                                            or k not in self.c_static for k in seen):
                    # `mmu.c: int f() {}` + `mmu_internal.h: int f();`: one function
                    seen = bodies
                if len(seen) == 1:
                    return seen, "EXTRACTED", 0.9, "includer"
                if seen:
                    return seen[:_C_MAX_ALTERNATIVES], "AMBIGUOUS", 0.4, "includer-ambiguous"
        # not visible through includes: link-time resolution by symbol name
        cands = [k for k in cands if k not in self.c_static]
        if name in _COMMON_NAMES or len(name) < 3:
            return [], "", 0.0, "common"
        defs = self._drop_stubs([k for k in cands if k in self.c_defs] or cands)
        if len(defs) == 1:
            return defs, "INFERRED", 0.8, "global"
        if 2 <= len(defs) <= 4:
            src_dir = posixpath.dirname(src_file)
            near = [k for k in defs if posixpath.dirname(k.split("::")[0]) == src_dir]
            if len(near) == 1:
                return near, "INFERRED", 0.6, "near"
            return sorted(defs), "AMBIGUOUS", 0.25, "global-ambiguous"
        return [], "", 0.0, "too-many"

    def _resolve_c_call(self, d: dict) -> list[EdgeRec]:
        caller, name = d["caller_key"], d["name"]
        src_file, line = d.get("file", ""), d.get("line", 0)
        if d.get("target") in self.node_keys:
            # the extractor pinned the definition (a template instance's own
            # branch of a macro defined once per `#if PTTYPE == ...`)
            self.report["calls_resolved"] += 1
            return [EdgeRec(caller, d["target"], "calls", "EXTRACTED", 1.0, 1.0,
                            src_file, line)]
        keys, conf, score, how = self._resolve_c_name(
            name, src_file, ("function", "macro"))
        keys = [k for k in keys if k != caller]
        if any(k in self.c_weak for k in keys):
            # a `__weak` default: any non-static strong definition of the same
            # name (arch/x86/... override) replaces it at link time
            strong = [k for k in self.by_name.get(name, ()) if self.kind_of.get(k) == "function"
                      and k in self.c_defs and k not in self.c_static
                      and k not in self.c_weak and k != caller
                      and _arch_ok(src_file, k.split("::")[0])]
            if strong:
                keys = sorted(set(keys) | set(strong))[:_C_MAX_ALTERNATIVES]
                conf, score = "AMBIGUOUS", 0.4
        if src_file.endswith(_CPP_EXTS) and conf == "EXTRACTED":
            # C++ overloads / namespaces / templates are not modelled
            conf, score = "INFERRED", 0.7
        if not keys:
            self.report["calls_dropped_too_many" if how == "too-many"
                        else "calls_skipped_common" if how == "common"
                        else "calls_unresolved"] += 1
            return []
        if d.get("via_table"):                # `table[i](...)`: any entry may run
            conf, score = "AMBIGUOUS", min(score, 0.3)
        self.report["calls_ambiguous" if conf == "AMBIGUOUS" else "calls_resolved"] += 1
        if how.startswith("include"):
            self.report["c_calls_via_include"] += 1
        out = [EdgeRec(caller, k, "calls", conf, score, score, src_file, line)
               for k in keys]
        stubs = [k for k in getattr(self, "_last_stubs", []) if k != caller and k not in keys]
        if stubs:
            # the config-off stub stays linked, clearly below the real target
            self.report["c_calls_stub_demoted"] += 1
            out += [EdgeRec(caller, k, "calls", "AMBIGUOUS", 0.2, 0.2, src_file, line)
                    for k in stubs]
        return out

    def _resolve_inherit(self, d: dict) -> EdgeRec | None:
        child, name = d["caller_key"], d["name"]
        src_file, line = d.get("file", ""), d.get("line", 0)
        if src_file.endswith(".sol"):
            base = self._sol_contract(name, src_file)
            if base and base != child:
                return EdgeRec(child, base, "inherits", "EXTRACTED", 1.0, 1.0, src_file, line)
            return None
        module = d.get("module")
        if module:
            target_file = self._resolve_py_module(module, src_file)
            if target_file is None:
                # `from svc.base import Base` arrives as module "svc.base.Base"
                parts = module.lstrip(".").rsplit(".", 1)
                if len(parts) == 2 and parts[1] == name:
                    target_file = self._resolve_py_module(
                        "." * (len(module) - len(module.lstrip("."))) + parts[0], src_file)
            conf, score = self._py_conf()
            if target_file:
                tkey = self._find_symbol_py(target_file, name)
                if tkey and tkey != child:
                    return EdgeRec(child, tkey, "inherits", conf, score, score,
                                   src_file, line)
            return None
        local = f"{src_file}::{name}"
        if local in self.node_keys and local != child:
            return EdgeRec(child, local, "inherits", "EXTRACTED", 1.0, 1.0, src_file, line)
        classes = [k for k in self.by_class.get(name, ()) if k != child]
        if len(classes) == 1:
            return EdgeRec(child, classes[0], "inherits", "INFERRED", 0.8, 0.8,
                           src_file, line)
        return None

    def _c_decl_edges(self) -> list[EdgeRec]:
        """Prototype -> implementation edges for C/C++ functions (name+arity).

        Candidate bodies: definitions in the declaring file, plus non-static
        definitions anywhere (a static in another .c file can never be it).
        One candidate = EXTRACTED. Several (`#ifdef` stub + real body, one
        body per arch) = AMBIGUOUS edges to each, up to the alternatives cap,
        instead of no edge at all.
        """
        decls: dict[tuple[str, int], list[tuple[str, str]]] = defaultdict(list)
        defs: dict[tuple[str, int], list[tuple[str, str]]] = defaultdict(list)
        for r in self.store.conn.execute(
                "SELECT n.key, n.name, n.meta, f.path AS fp FROM nodes n "
                "JOIN files f ON n.file_id=f.id WHERE n.kind='function'"):
            if not r["fp"].endswith(_C_EXTS):
                continue
            try:
                meta = json.loads(r["meta"]) if r["meta"] else {}
            except json.JSONDecodeError:
                meta = {}
            sig = (r["name"], int(meta.get("arity", -1)))
            if meta.get("declaration"):
                decls[sig].append((r["key"], r["fp"]))
            if meta.get("definition"):
                defs[sig].append((r["key"], r["fp"]))
        out: list[EdgeRec] = []
        for sig, ds in decls.items():
            for decl, fp in ds:
                impls = [k for k, f in defs.get(sig, [])
                         if f == fp or k not in self.c_static]
                if not impls:
                    continue
                if len(impls) > 1:
                    impls = [k for k in impls if k not in self.c_stub] or impls
                if len(impls) == 1:
                    if impls[0] != decl:
                        out.append(EdgeRec(decl, impls[0], "decl_of", "EXTRACTED",
                                           1.0, 1.0, fp, 0))
                    continue
                for impl in sorted(impls)[:_C_MAX_ALTERNATIVES]:
                    out.append(EdgeRec(decl, impl, "decl_of", "AMBIGUOUS",
                                       0.5, 0.5, fp, 0))
        return out

    def _resolve_link(self, d: dict) -> EdgeRec | None:
        src_key, target, lk = d["src_key"], d["target"], d["kind"]
        src_file, line = d.get("file", ""), d.get("line", 0)
        if lk == "url":
            return None  # external; kept in rawrefs for future use
        if lk == "path":
            cand = posixpath.normpath(posixpath.join(posixpath.dirname(src_file), target))
            for c in (cand, target.lstrip("./")):
                if c in self.files and c != src_file:
                    return EdgeRec(src_key, c, "links", "EXTRACTED", 1.0, 1.0,
                                   src_file, line)
            return None
        if lk == "wikilink":
            hits = sorted(set(self.by_stem.get(target, [])))
            if len(hits) == 1 and hits[0] != src_file:
                return EdgeRec(src_key, hits[0], "links", "INFERRED", 0.8, 0.8,
                               src_file, line)
            return None
        if lk == "symbol":
            name = target.split(".")[-1] if "." in target else target
            cands = self.by_name.get(name, [])
            if "." in target:  # Class.method or module.func narrows the match
                prefix = target.rsplit(".", 1)[0]
                narrowed = [k for k in cands
                            if f"::{target}" in k or f"/{prefix}." in k or f"::{prefix}." in k]
                cands = narrowed or cands
            if len(cands) == 1 and cands[0] != src_key:
                return EdgeRec(src_key, cands[0], "references", "INFERRED", 0.75, 0.75,
                               src_file, line)
            return None
        return None

    def _similarity_edges(self, stats: dict[str, int]) -> list[EdgeRec]:
        """Synonym layer: same-named symbols across files (HippoRAG-style)."""
        out: list[EdgeRec] = []
        for name, keys in self.by_name.items():
            if name in _COMMON_NAMES or len(name) < 4:
                continue
            uniq_files = {k.split("::")[0] for k in keys}
            if len(uniq_files) < 2 or len(keys) > _MAX_SIMILAR_FANOUT:
                continue
            ks = sorted(keys)
            for i in range(len(ks) - 1):
                a, b = ks[i], ks[i + 1]
                if a.split("::")[0] != b.split("::")[0]:
                    out.append(EdgeRec(a, b, "similar", "INFERRED", 0.5, 0.5, None, None))
                    stats["similar"] += 1
        return out
