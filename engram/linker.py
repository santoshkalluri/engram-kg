"""Cross-file resolution: raw calls/imports/links -> typed, provenance-stamped
edges. Runs after every extraction pass over the whole rawref set (pure dict
lookups, fast). Conservative by design: unique matches or nothing.

Confidence policy
- import-guided call to a symbol that exists in the target file  -> EXTRACTED 1.0
- self./typed-receiver method on a class found in scope          -> EXTRACTED 1.0
- bare-name call, unique global definition                       -> INFERRED 0.8
- bare-name call, few candidates, one in the same directory      -> INFERRED 0.6
- doc path link to an existing file                              -> EXTRACTED 1.0
- doc symbol mention, unique definition                          -> INFERRED 0.75
- same-name symbols in different files (synonym layer for PPR)   -> INFERRED 0.5
"""

from __future__ import annotations

import posixpath
from collections import defaultdict

from .ids import normalize
from .store import EdgeRec, Store

_COMMON_NAMES = {
    "main", "init", "new", "run", "start", "stop", "setup", "test", "get",
    "set", "update", "close", "open", "read", "write", "load", "save",
    "render", "handle", "process", "create", "delete", "add", "remove",
    "parse", "build", "execute", "call", "apply", "toString", "equals",
    "__init__", "__str__", "__repr__", "index",
}
_MAX_SIMILAR_FANOUT = 5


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
        for r in s.conn.execute(
                "SELECT n.key, n.id, n.name, n.kind, f.path AS fp FROM nodes n "
                "LEFT JOIN files f ON n.file_id=f.id"):
            self.node_keys[r["key"]] = r["id"]
            self.kind_of[r["key"]] = r["kind"]
            if r["kind"] in ("function", "method", "class"):
                self.by_name[r["name"]].append(r["key"])
            if r["kind"] == "class":
                self.by_class[r["name"]].append(r["key"])
            if r["kind"] in ("module", "document", "config") and "::" not in r["key"] and "#" not in r["key"]:
                self.file_keys.add(r["key"])
        for r in s.conn.execute("SELECT path FROM files"):
            self.files.add(r["path"])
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
        # exact, then suffix match (repo root may not be the package root)
        if dotted in self.py_modules:
            return self.py_modules[dotted]
        matches = [f for m, f in self.py_modules.items()
                   if m == dotted or m.endswith("." + dotted)]
        return matches[0] if len(matches) == 1 else None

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
                                    "references", "similar"])
        edges: list[EdgeRec] = []
        stats: dict[str, int] = defaultdict(int)

        for kind, d in s.all_rawrefs():
            if kind == "import":
                e = self._resolve_import(d)
            elif kind == "call":
                e = self._resolve_call(d)
            elif kind == "link":
                e = self._resolve_link(d)
            else:
                e = None
            if e is not None:
                edges.append(e)
                stats[e.relation] += 1

        edges.extend(self._similarity_edges(stats))
        # dedupe on (src, dst, relation), keep highest confidence
        best: dict[tuple[str, str, str], EdgeRec] = {}
        for e in edges:
            k = (e.src, e.dst, e.relation)
            if k not in best or e.score > best[k].score:
                best[k] = e
        s.insert_edges(list(best.values()))
        return dict(stats)

    def _resolve_import(self, d: dict) -> EdgeRec | None:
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
        else:
            target = self._resolve_pathish(module, src_file)
        if target and target != src_file and target in self.file_keys:
            return EdgeRec(src_file, target, "imports", "EXTRACTED", 1.0, 1.0,
                           src_file, d.get("line", 0))
        return None

    def _resolve_pathish(self, spec: str, from_file: str) -> str | None:
        """Resolve JS/C/ruby-style path imports and lone stems to a corpus file."""
        base = posixpath.dirname(from_file)
        if spec.startswith("."):
            cand = posixpath.normpath(posixpath.join(base, spec))
            for suffix in ("", ".js", ".ts", ".jsx", ".tsx", ".mjs", ".rb", ".lua",
                           "/index.js", "/index.ts"):
                if cand + suffix in self.files:
                    return cand + suffix
            return None
        stem = posixpath.basename(spec)
        hits = sorted(set(self.by_stem.get(stem, [])))
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            same_dir = [h for h in hits if posixpath.dirname(h) == base]
            if len(same_dir) == 1:
                return same_dir[0]
        return None

    def _resolve_call(self, d: dict) -> EdgeRec | None:
        caller, name = d["caller_key"], d["name"]
        src_file, line = d.get("file", ""), d.get("line", 0)
        module, cls = d.get("module"), d.get("cls")

        if cls == "__inherits__":
            return self._resolve_inherit(d)

        if module:
            # import-guided: helper.transform() / from pkg import f; f()
            target_file = self._resolve_py_module(module, src_file)
            if target_file:
                tkey = self._find_symbol(target_file, name)
                if tkey and tkey != caller:
                    return EdgeRec(caller, tkey, "calls", "EXTRACTED", 1.0, 1.0,
                                   src_file, line)
                return None
            # module might be "pkg.mod.Class" from `from pkg.mod import Class`
            parts = module.lstrip(".").rsplit(".", 1)
            if len(parts) == 2:
                target_file = self._resolve_py_module(
                    ("." * (len(module) - len(module.lstrip(".")))) + parts[0], src_file)
                if target_file:
                    tkey = self._find_symbol(target_file, f"{parts[1]}.{name}")
                    if tkey and tkey != caller:
                        return EdgeRec(caller, tkey, "calls", "EXTRACTED", 1.0, 1.0,
                                       src_file, line)
            return None

        if cls:
            # self.method() or typed receiver: same file first, then unique class
            key = f"{src_file}::{cls}.{name}"
            if key in self.node_keys and key != caller:
                return EdgeRec(caller, key, "calls", "EXTRACTED", 1.0, 1.0, src_file, line)
            classes = self.by_class.get(cls, [])
            if len(classes) == 1:
                ckey = classes[0]
                mkey = f"{ckey}.{name}"
                if mkey in self.node_keys and mkey != caller:
                    return EdgeRec(caller, mkey, "calls", "INFERRED", 0.8, 0.8,
                                   src_file, line)
            return None

        # bare name: local file first (EXTRACTED), then unique global (INFERRED)
        local = f"{src_file}::{name}"
        if local in self.node_keys and local != caller:
            return EdgeRec(caller, local, "calls", "EXTRACTED", 1.0, 1.0, src_file, line)
        if name in _COMMON_NAMES or len(name) < 3:
            return None
        cands = [k for k in self.by_name.get(name, ())
                 if self.kind_of.get(k) in ("function", "class") and k != caller]
        if len(cands) == 1:
            return EdgeRec(caller, cands[0], "calls", "INFERRED", 0.8, 0.8, src_file, line)
        if 2 <= len(cands) <= 4:
            src_dir = posixpath.dirname(src_file)
            near = [k for k in cands if posixpath.dirname(k.split("::")[0]) == src_dir]
            if len(near) == 1:
                return EdgeRec(caller, near[0], "calls", "INFERRED", 0.6, 0.6, src_file, line)
        return None  # ambiguous: bail, never guess

    def _resolve_inherit(self, d: dict) -> EdgeRec | None:
        child, name = d["caller_key"], d["name"]
        src_file, line = d.get("file", ""), d.get("line", 0)
        module = d.get("module")
        if module:
            target_file = self._resolve_py_module(module, src_file)
            if target_file:
                tkey = self._find_symbol(target_file, name)
                if tkey and tkey != child:
                    return EdgeRec(child, tkey, "inherits", "EXTRACTED", 1.0, 1.0,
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
