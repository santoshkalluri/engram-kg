"""Build pipeline: scan -> extract -> store -> link -> cluster.

Incremental by content hash: unchanged files are skipped entirely, deleted
files are purged (nodes/chunks/edges cascade), and cross-file resolution
re-runs over the persisted rawref set so late-appearing definitions capture
previously-dangling references.
"""

from __future__ import annotations

import dataclasses
import json
import os
import time
from pathlib import Path

from . import __version__
from .boundary import scan_boundary
from .cautions import extract_cautions
from .extractors import extract_file, treesitter
from .gitmine import mine
from .graphops import LAZY_EDGE_THRESHOLD, Graph
from .community import detect_and_store
from .linker import Linker
from . import registry
from .scan import ScanResult, scan, read_text, sha256_file
from .store import Store


@dataclasses.dataclass
class BuildStats:
    files_total: int = 0
    files_extracted: int = 0
    files_unchanged: int = 0
    files_deleted: int = 0
    skipped_sensitive: int = 0
    extract_errors: list = dataclasses.field(default_factory=list)
    nodes: int = 0
    edges: int = 0
    chunks: int = 0
    communities: int = 0
    link_stats: dict = dataclasses.field(default_factory=dict)
    git_stats: dict = dataclasses.field(default_factory=dict)
    seconds: float = 0.0

    def summary(self) -> str:
        lines = [
            f"files: {self.files_extracted} extracted, {self.files_unchanged} unchanged, "
            f"{self.files_deleted} deleted"
            + (f", {self.skipped_sensitive} sensitive skipped" if self.skipped_sensitive else ""),
            f"graph: {self.nodes} nodes, {self.edges} edges, {self.chunks} chunks, "
            f"{self.communities} communities",
            "links: " + ", ".join(f"{k}={v}" for k, v in sorted(self.link_stats.items())),
            ("intent: " + ", ".join(f"{k}={v}" for k, v in sorted(self.git_stats.items()))
             if self.git_stats else "intent: no git history"),
            f"took {self.seconds:.1f}s",
        ]
        return "\n".join(lines)


def default_db_path(root: Path) -> Path:
    return root / ".engram" / "engram.db"


def code_fingerprints() -> tuple[str, str]:
    """(extractor, linker) fingerprints: hashes of the code that produced a
    map. Optional backends count (installing tree-sitter changes extraction)."""
    import hashlib
    pkg = Path(__file__).parent
    ex = hashlib.sha256()
    for p in sorted([*pkg.glob("extractors/*.py"), pkg / "scan.py",
                     pkg / "boundary.py", pkg / "cautions.py"]):
        if p.is_file():
            ex.update(p.name.encode())
            ex.update(p.read_bytes())
    ex.update(f"treesitter={int(bool(treesitter.AVAILABLE))}".encode())
    # a grammar upgrade changes what tree-sitter extracts (absent / empty:
    # fingerprint unchanged, so existing maps are not needlessly re-extracted)
    grammars = getattr(treesitter, "grammar_signature", lambda: "")()
    if grammars:
        ex.update(f"grammars={grammars}".encode())
    ln = hashlib.sha256((pkg / "linker.py").read_bytes())
    ln.update(ex.hexdigest().encode())
    return ex.hexdigest()[:16], ln.hexdigest()[:16]


_LORE_KINDS = ("note", "correction")


def _stash_lore(store: Store, where: str, params: tuple = ()) -> list[dict]:
    """Take recorded notes/corrections matching `where` out of the store (rows
    and index entries) with the node key / file they hang on. They are lore,
    not extraction: a rebuild must never lose them."""
    qm = ",".join("?" * len(_LORE_KINDS))
    rows = [dict(r) for r in store.conn.execute(
        f"SELECT c.id, c.text, c.kind, c.line_start, c.line_end, n.key AS node_key, "
        f"f.path AS file_path FROM chunks c JOIN files f ON c.file_id = f.id "
        f"LEFT JOIN nodes n ON c.node_id = n.id WHERE c.kind IN ({qm}) AND ({where}) "
        f"ORDER BY c.id", (*_LORE_KINDS, *params))]
    for r in rows:
        store.conn.execute("DELETE FROM chunk_fts WHERE rowid=?", (r["id"],))
        store.conn.execute("DELETE FROM chunks WHERE id=?", (r["id"],))
    return rows


def _purge(store: Store, path: str, lore: list[dict]) -> None:
    """purge_file, with the file's notes/corrections set aside first (a note
    rides on its node: the node's file, or the file it is parked on)."""
    fid = store.file_id(path)
    if fid is not None:
        lore.extend(_stash_lore(
            store, "c.file_id = ? OR c.node_id IN (SELECT id FROM nodes WHERE file_id = ?)",
            (fid, fid)))
    store.purge_file(path)


def _restore_lore(store: Store, lore: list[dict]) -> None:
    """Re-attach set-aside lore: to its node when the key still exists, else
    to the node of the file it was about, else corpus-level (parked on any
    file). Indexed exactly like memory.add_note."""
    from .memory import about_of, insert_lore
    first = store.conn.execute("SELECT path FROM files ORDER BY id LIMIT 1").fetchone()
    for r in sorted(lore, key=lambda r: r["id"]):
        key, fpath = r["node_key"], r["file_path"]
        nid = store.node_id(key) if key else None
        path = store.get_nodes([nid])[nid]["file_path"] if nid is not None else None
        if key and nid is None and (key == fpath or key.startswith(fpath + "::")
                                    or key.startswith(fpath + "#")):
            nid = store.node_id(fpath)            # symbol gone: its file's node
            path = fpath if nid is not None else None
        if path is None:                          # file-less node, or gone
            path = (fpath if store.file_id(fpath) is not None
                    else first["path"] if first else None)
        fid = store.file_id(path) if path else None
        if fid is None:
            continue                              # empty corpus: nothing to hang it on
        insert_lore(store, nid, fid, r["text"], r["kind"], about_of(r["text"]),
                    r["line_start"], r["line_end"])
    store.conn.commit()


def build(root: Path, db_path: Path | None = None,
          progress=None, use_git: bool = True) -> BuildStats:
    t0 = time.time()
    root = root.resolve()
    store = Store(db_path or default_db_path(root))
    store.set_meta("root", str(root))    # the linker reads go.mod / remappings here
    stats = BuildStats()

    res: ScanResult = scan(root)
    stats.files_total = len(res.files)
    stats.skipped_sensitive = res.skipped_sensitive
    old_manifest = store.manifest()
    # a map built by older extractor / linker code must not keep old answers:
    # re-extract everything when the extractor code changed, re-link when the
    # linker changed (cold attack 2026-09-30: fixes never reached old maps)
    ex_fp, link_fp = code_fingerprints()
    current = {f.rel for f in res.files}
    # notes/corrections of every purged file are set aside and re-attached
    # after extraction + linking (they used to cascade away with the file)
    lore: list[dict] = []
    if store.get_meta("extractor_fingerprint") != ex_fp:
        # blanking the manifest alone purged nothing: symbols the new code no
        # longer emits stayed and every chunk was inserted twice. Purge all
        # that the old code extracted
        for path in sorted(old_manifest):
            _purge(store, path, lore)
        stats.files_deleted += len(set(old_manifest) - current)
        old_manifest = {}
    relink = store.get_meta("linker_fingerprint") != link_fp

    # purge deleted files first
    for gone in sorted(set(old_manifest) - current):
        _purge(store, gone, lore)
        stats.files_deleted += 1

    for i, f in enumerate(res.files):
        digest = sha256_file(f.path)
        if old_manifest.get(f.rel) == digest:
            stats.files_unchanged += 1
            continue
        if old_manifest.get(f.rel):
            _purge(store, f.rel, lore)  # re-extract cleanly
        store.upsert_file(f.rel, f.lang, f.kind, digest, f.mtime, f.size)
        text = read_text(f.path)
        try:
            ex = extract_file(f.path, f.rel, f.lang, f.kind, text)
        except Exception as exc:              # one bad file must never kill a build
            if os.environ.get("ENGRAM_STRICT"):
                raise                         # tests: an extractor crash must fail loudly
            stats.extract_errors.append(f"{f.rel}: {type(exc).__name__}: {exc}"[:300])
            from .extractors import generic
            ex = generic.extract(f.rel, text, f.lang)
        if f.kind == "code":
            ex.chunks.extend(extract_cautions(f.rel, text, ex.nodes))
            bnodes, bedges = scan_boundary(f.rel, text, f.lang, ex.nodes)
            ex.nodes.extend(bnodes)
            ex.edges.extend(bedges)
        store.insert_nodes(ex.nodes)
        store.insert_edges(ex.edges)
        store.insert_chunks(ex.chunks)
        refs: list[tuple[str, dict]] = []
        refs += [("call", dataclasses.asdict(c)) for c in ex.raw_calls]
        refs += [("import", dataclasses.asdict(m)) for m in ex.raw_imports]
        refs += [("link", dataclasses.asdict(l)) for l in ex.raw_links]
        refs += [(r.kind, dataclasses.asdict(r)) for r in ex.raw_refs]
        store.replace_rawrefs(f.rel, refs)
        stats.files_extracted += 1
        if progress and (i + 1) % 50 == 0:
            progress(f"  extracted {i + 1}/{len(res.files)} files")
    graph = None
    if stats.files_extracted or stats.files_deleted or relink:
        if progress:
            progress("  linking cross-file references...")
        # the linker re-derives slot nodes (and drops dead modifier stubs):
        # lore on them is set aside too and re-attached by key afterwards
        lore.extend(_stash_lore(store, "n.kind IN ('slot', 'modifier')"))
        stats.link_stats = Linker(store).resolve()
    if lore:
        _restore_lore(store, lore)
    if stats.files_extracted or stats.files_deleted or relink:
        if use_git:
            if progress:
                progress("  mining git history (intent layer)...")
            stats.git_stats = mine(store, root)
        if progress:
            progress("  detecting communities...")
        graph = Graph(store, eager=True, use_cache=False)
        assignment = detect_and_store(store, graph)
        stats.communities = len(set(assignment.values())) if assignment else 0
        # big maps load lazily at query time (no full adjacency), so overview
        # cannot compute global PageRank then: store the top of it now
        top = sorted(graph.global_pagerank().items(), key=lambda kv: -kv[1])[:50]
        store.set_meta("global_pagerank_top",
                       json.dumps([[nid, round(sc, 8)] for nid, sc in top]))
    else:
        stats.communities = store.conn.execute(
            "SELECT COUNT(*) c FROM communities").fetchone()["c"]

    stats.nodes = store.node_count()
    stats.edges = store.edge_count()
    stats.chunks = store.conn.execute("SELECT COUNT(*) c FROM chunks").fetchone()["c"]
    # record extraction fidelity + scan skips for the blindspots self-audit
    fidelity: dict[str, str] = {}
    for f in res.files:
        if f.lang == "python":
            fidelity[f.lang] = "ast"
        elif f.lang in ("c", "solidity"):
            fidelity[f.lang] = "dedicated"     # extractors/c_lang.py, solidity.py
        elif f.lang == "cpp":
            fidelity[f.lang] = "regex"         # C extractor + Class::method only
        elif f.kind != "code":
            fidelity[f.lang] = "structural"
        elif treesitter.AVAILABLE and f.lang in treesitter._LANGS:
            fidelity[f.lang] = "tree-sitter"
        else:
            fidelity[f.lang] = "regex"
    store.set_meta("fidelity", json.dumps(fidelity))
    store.set_meta("scan_report", json.dumps(
        {"skipped_sensitive": res.skipped_sensitive,
         "skipped_large": res.skipped_large,
         "source": res.source,
         "large_paths": res.large_paths[:50],
         "submodules": res.submodules[:50],
         "submodules_total": len(res.submodules),
         "submodules_missing": res.submodules_missing[:50],
         "unsupported": dict(sorted(res.unsupported.items(), key=lambda kv: -kv[1])[:15]),
         "unsupported_total": sum(res.unsupported.values()),
         "symlinks": res.symlinks,
         "extract_errors": stats.extract_errors[:50],
         "extract_errors_total": len(stats.extract_errors)}))
    store.set_meta("engram_version", __version__)
    store.set_meta("extractor_fingerprint", ex_fp)
    store.set_meta("linker_fingerprint", link_fp)
    store.set_meta("root", str(root))
    old_stamp = Graph.cache_stamp(store)
    store.touch_build_stamp()
    # the adjacency cache is written here, never at query time (reading a map
    # must not write it): this build's graph, or the unchanged one re-stamped
    if (graph is None and store.edge_count() <= LAZY_EDGE_THRESHOLD
            and not store.restamp_graph_cache(old_stamp, Graph.cache_stamp(store))):
        graph = Graph(store, eager=True, use_cache=False)   # map from older code
    if graph is not None:
        graph.save_cache(store)
    stats.seconds = time.time() - t0
    store.close()
    registry.register(store.db_path)     # lets identical copies of this tree use the map
    return stats
