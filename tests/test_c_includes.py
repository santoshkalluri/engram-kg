"""C calls resolve through the #include graph, like the compiler sees them.

Kernel audit pin (2026-09-30): `<linux/slab.h>` was resolved by bare
basename (several slab.h files -> treated as external), and calls to names
defined in >4 places (kmalloc) were dropped, so kmalloc showed 14 callers.
"""

import textwrap
from pathlib import Path

import pytest

from engram.pipeline import build
from engram.store import Store


def _w(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(textwrap.dedent(text))


@pytest.fixture
def kern(tmp_path: Path):
    _w(tmp_path, "include/linux/slab.h", """
        void *__kmalloc_noprof(int size, int flags);
        #define kmalloc(...) __kmalloc_noprof(__VA_ARGS__)
    """)
    _w(tmp_path, "tools/include/linux/slab.h", """
        #define kmalloc(s, f) malloc(s)
    """)
    _w(tmp_path, "arch/x86/include/asm/io.h", "static inline int inb(int p) { return p; }\n")
    _w(tmp_path, "arch/arm/include/asm/io.h", "static inline int inb(int p) { return -p; }\n")
    _w(tmp_path, "mm/slub.c", """
        #include <linux/slab.h>
        void *__kmalloc_noprof(int size, int flags) { return 0; }
    """)
    for i in range(6):          # >4 same-named helpers: the old linker dropped the call
        _w(tmp_path, f"drivers/d{i}/helper.c", f"""
            static void *kmalloc(int s, int f) {{ return 0; }}
            int use{i}(void) {{ return kmalloc(1, 2) != 0; }}
        """)
    _w(tmp_path, "net/sched/cls_route.c", """
        #include <linux/slab.h>
        int route4_alloc(void) { return kmalloc(8, 0) != 0; }
        int route4_global(void) { return elsewhere(); }
    """)
    _w(tmp_path, "lib/elsewhere.c", "int elsewhere(void) { return 1; }\n")
    _w(tmp_path, "lib/shared.c", "int shared_fn(void) { return 1; }\n")
    _w(tmp_path, "drivers/x/shared.c", "static int shared_fn(void) { return 2; }\n")
    _w(tmp_path, "net/core/user.c", "int user(void) { return shared_fn(); }\n")
    _w(tmp_path, "tools/perf/util.c", """
        #include <linux/slab.h>
        int perf_alloc(void) { return kmalloc(8, 0) != 0; }
    """)
    _w(tmp_path, "arch/x86/kernel/port.c", """
        #include <asm/io.h>
        int probe(void) { return inb(3); }
    """)
    build(tmp_path, use_git=False)
    return Store(tmp_path / ".engram" / "engram.db")


def _edge(store, src, dst, rel):
    return store.conn.execute(
        "SELECT e.confidence FROM edges e JOIN nodes a ON e.src=a.id "
        "JOIN nodes b ON e.dst=b.id WHERE a.key=? AND b.key=? AND e.relation=?",
        (src, dst, rel)).fetchone()


def test_angle_includes_resolve_by_path_suffix(kern):
    assert _edge(kern, "net/sched/cls_route.c", "include/linux/slab.h", "imports")
    # tools/ code gets the tools/include copy (shared directory prefix)
    assert _edge(kern, "tools/perf/util.c", "tools/include/linux/slab.h", "imports")
    # arch code gets its own arch's asm header
    assert _edge(kern, "arch/x86/kernel/port.c", "arch/x86/include/asm/io.h", "imports")


def test_calls_resolve_through_includes_not_same_named_statics(kern):
    row = _edge(kern, "net/sched/cls_route.c::route4_alloc",
                "include/linux/slab.h::kmalloc", "calls")
    # <linux/slab.h> matched include/ and tools/include/; tools/include/ is
    # a sub-project's private root, never on net/sched's search path, so
    # include/ is the only candidate (2026-10-01; was a depth guess, INFERRED)
    assert row and row["confidence"] == "EXTRACTED"
    assert _edge(kern, "tools/perf/util.c::perf_alloc",
                 "tools/include/linux/slab.h::kmalloc", "calls")
    assert _edge(kern, "arch/x86/kernel/port.c::probe",
                 "arch/x86/include/asm/io.h::inb", "calls")
    assert not _edge(kern, "arch/x86/kernel/port.c::probe",
                     "arch/arm/include/asm/io.h::inb", "calls")
    # each driver's static kmalloc stays private to its own file
    assert _edge(kern, "drivers/d0/helper.c::use0", "drivers/d0/helper.c::kmalloc", "calls")
    assert not _edge(kern, "net/sched/cls_route.c::route4_alloc",
                     "drivers/d0/helper.c::kmalloc", "calls")


def test_link_time_fallback_for_undeclared_globals(kern):
    row = _edge(kern, "net/sched/cls_route.c::route4_global", "lib/elsewhere.c::elsewhere",
                "calls")
    assert row and row["confidence"] == "INFERRED"
    # a static of the same name elsewhere can never be the link-time target
    row = _edge(kern, "net/core/user.c::user", "lib/shared.c::shared_fn", "calls")
    assert row and row["confidence"] == "INFERRED"
    assert not _edge(kern, "net/core/user.c::user", "drivers/x/shared.c::shared_fn", "calls")


def test_function_shapes_kernel_style(tmp_path: Path):
    """Pointer returns, return type on its own line, attribute macros before
    the name, trailing attributes, callback parameters (checked against a
    tree-sitter oracle on 400 kernel files: 94.9% -> 99.9% of definitions)."""
    _w(tmp_path, "slab.h", """
        static inline __alloc_size(1) void *kmalloc_noprof(int size, int flags)
        {
            return 0;
        }
        void *__kmalloc_noprof(int size, int flags) __assume_kmalloc_alignment __alloc_size(1);
        static inline struct kmem_cache *
        kmem_cache_create(const char *name, void (*ctor)(void *))
        {
            return 0;
        }
        struct sk_buff *alloc_skb(unsigned int size) __malloc;
        int (*fp_variable)(int);
        int plain(int a) { return a; }
    """)
    build(tmp_path, use_git=False)
    store = Store(tmp_path / ".engram" / "engram.db")
    names = {r["name"] for r in store.conn.execute(
        "SELECT name FROM nodes WHERE kind='function'")}
    assert {"kmalloc_noprof", "__kmalloc_noprof", "kmem_cache_create", "alloc_skb",
            "plain"} <= names, names
    assert "fp_variable" not in names
