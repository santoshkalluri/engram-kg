"""Build pipeline: scan -> extract -> store -> link -> cluster.

Incremental by content hash: unchanged files are skipped entirely, deleted
files are purged (nodes/chunks/edges cascade), and cross-file resolution
re-runs over the persisted rawref set so late-appearing definitions capture
previously-dangling references.
"""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path

from . import __version__
from .boundary import scan_boundary
from .cautions import extract_cautions
from .extractors import extract_file, treesitter
from .gitmine import mine
from .graphops import Graph
from .community import detect_and_store
from .linker import Linker
from .scan import ScanResult, scan, read_text, sha256_file
from .store import Store


@dataclasses.dataclass
class BuildStats:
    files_total: int = 0
    files_extracted: int = 0
    files_unchanged: int = 0
    files_deleted: int = 0
    skipped_sensitive: int = 0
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


def build(root: Path, db_path: Path | None = None,
          progress=None, use_git: bool = True) -> BuildStats:
    t0 = time.time()
    root = root.resolve()
    store = Store(db_path or default_db_path(root))
    stats = BuildStats()

    res: ScanResult = scan(root)
    stats.files_total = len(res.files)
    stats.skipped_sensitive = res.skipped_sensitive
    old_manifest = store.manifest()
    current = {f.rel for f in res.files}

    # purge deleted files first
    for gone in sorted(set(old_manifest) - current):
        store.purge_file(gone)
        stats.files_deleted += 1

    for i, f in enumerate(res.files):
        digest = sha256_file(f.path)
        if old_manifest.get(f.rel) == digest:
            stats.files_unchanged += 1
            continue
        if old_manifest.get(f.rel):
            store.purge_file(f.rel)  # re-extract cleanly
        store.upsert_file(f.rel, f.lang, f.kind, digest, f.mtime, f.size)
        text = read_text(f.path)
        ex = extract_file(f.path, f.rel, f.lang, f.kind, text)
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
        store.replace_rawrefs(f.rel, refs)
        stats.files_extracted += 1
        if progress and (i + 1) % 50 == 0:
            progress(f"  extracted {i + 1}/{len(res.files)} files")

    if stats.files_extracted or stats.files_deleted:
        if progress:
            progress("  linking cross-file references...")
        stats.link_stats = Linker(store).resolve()
        if use_git:
            if progress:
                progress("  mining git history (intent layer)...")
            stats.git_stats = mine(store, root)
        if progress:
            progress("  detecting communities...")
        graph = Graph(store, eager=True)
        assignment = detect_and_store(store, graph)
        stats.communities = len(set(assignment.values())) if assignment else 0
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
        elif f.kind != "code":
            fidelity[f.lang] = "structural"
        elif treesitter.AVAILABLE and f.lang in treesitter._LANGS:
            fidelity[f.lang] = "tree-sitter"
        else:
            fidelity[f.lang] = "regex"
    import json as _json
    store.set_meta("fidelity", _json.dumps(fidelity))
    store.set_meta("scan_report", _json.dumps(
        {"skipped_sensitive": res.skipped_sensitive,
         "skipped_large": res.skipped_large}))
    store.set_meta("engram_version", __version__)
    store.set_meta("root", str(root))
    store.touch_build_stamp()
    stats.seconds = time.time() - t0
    store.close()
    return stats
