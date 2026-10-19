"""C function-pointer dispatch gaps found on the Linux KVM map (2026-10-07).

G1 static calls  `kvm_x86_call(handle_exit)(vcpu)` -> slot kvm_x86_ops.handle_exit
G2 macro tables  `I(flags, em_mov)` opcode tables + `ctxt->execute = opcode.u.execute`
G3 runtime ptrs  `vcpu->arch.cb = fn;` typed through member chains; local fp copies
G4 impact/path   impact continues through slots; `path` follows call direction
G5 #ifdef stubs  the real definition wins over a `!CONFIG_X` static-inline stub
plus handler arrays `[EXIT_X] = handle_x` dispatched by `handlers[i](...)`.
"""

import textwrap
from pathlib import Path

from engram.graphops import Graph
from engram.impact import impact
from engram.pipeline import build
from engram.retrieve import Retriever
from engram.store import Store


def _corpus(root: Path, files: dict[str, str]) -> Store:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(text))
    build(root, use_git=False)
    return Store(root / ".engram" / "engram.db")


def _edge(store, src, dst, rel):
    row = store.conn.execute(
        "SELECT e.confidence FROM edges e JOIN nodes a ON e.src=a.id "
        "JOIN nodes b ON e.dst=b.id WHERE a.key=? AND b.key=? AND e.relation=?",
        (src, dst, rel)).fetchone()
    return row["confidence"] if row else None


def _out(store, src, rel):
    return {(r["k"], r["c"]) for r in store.conn.execute(
        "SELECT b.key k, e.confidence c FROM edges e JOIN nodes a ON e.src=a.id "
        "JOIN nodes b ON e.dst=b.id WHERE a.key=? AND e.relation=?", (src, rel))}


KVM_HOST_H = """
    struct kvm_vcpu;
    struct kvm_x86_ops {
        int (*handle_exit)(struct kvm_vcpu *vcpu, int fastpath);
        void (*flush_tlb)(struct kvm_vcpu *vcpu);
        int (*mem_enc_ioctl)(struct kvm_vcpu *vcpu);
    };
    struct kvm_pmu_ops {
        void (*refresh)(struct kvm_vcpu *vcpu);
    };
    extern struct kvm_x86_ops kvm_x86_ops;
    #define KVM_X86_OP(func) \\
        DECLARE_STATIC_CALL(kvm_x86_##func, *(((struct kvm_x86_ops *)0)->func));
    #define kvm_x86_call(func) static_call(kvm_x86_##func)
    #define kvm_pmu_call(func) static_call(kvm_x86_pmu_##func)
"""

X86_C = """
    #include <asm/kvm_host.h>
    struct kvm_x86_ops kvm_x86_ops __read_mostly;
    struct kvm_pmu_ops kvm_pmu_ops __read_mostly;
    #define __KVM_X86_OP(func) \\
        static_call_update(kvm_x86_##func, kvm_x86_ops.func);
    #define __KVM_X86_PMU_OP(func) \\
        static_call_update(kvm_x86_pmu_##func, kvm_pmu_ops.func);
    static int vcpu_enter_guest(struct kvm_vcpu *vcpu)
    {
        static_call_cond(kvm_x86_flush_tlb)(vcpu);
        kvm_pmu_call(refresh)(vcpu);
        return kvm_x86_call(handle_exit)(vcpu, 0);
    }
    static int vcpu_run(struct kvm_vcpu *vcpu)
    {
        return vcpu_enter_guest(vcpu);
    }
    int kvm_arch_vcpu_ioctl_run(struct kvm_vcpu *vcpu)
    {
        return vcpu_run(vcpu);
    }
    int kvm_arch_vcpu_ioctl(struct kvm_vcpu *vcpu)
    {
        return kvm_x86_ops.mem_enc_ioctl(vcpu);
    }
"""

SVM_C = """
    #include <asm/kvm_host.h>
    static int svm_handle_exit(struct kvm_vcpu *vcpu, int fastpath)
    {
        return 1;
    }
    static void svm_flush_tlb(struct kvm_vcpu *vcpu)
    {
    }
    static int sev_mem_enc_ioctl(struct kvm_vcpu *vcpu)
    {
        return 0;
    }
    static void amd_pmu_refresh(struct kvm_vcpu *vcpu)
    {
    }
    static struct kvm_x86_ops svm_x86_ops __initdata = {
        .handle_exit = svm_handle_exit,
        .flush_tlb = svm_flush_tlb,
        .mem_enc_ioctl = sev_mem_enc_ioctl,
    };
    struct kvm_pmu_ops amd_pmu_ops __initdata = {
        .refresh = amd_pmu_refresh,
    };
"""


# -- G1 ------------------------------------------------------------------------------

def test_g1_static_call_wrappers_dispatch_to_typed_slot(tmp_path):
    s = _corpus(tmp_path, {"arch/x86/include/asm/kvm_host.h": KVM_HOST_H,
                           "arch/x86/kvm/x86.c": X86_C, "arch/x86/kvm/svm/svm.c": SVM_C})
    enter = "arch/x86/kvm/x86.c::vcpu_enter_guest"
    assert _edge(s, enter, "slot::kvm_x86_ops.handle_exit", "calls_slot") == "EXTRACTED"
    assert _edge(s, enter, "slot::kvm_x86_ops.flush_tlb", "calls_slot") == "EXTRACTED"
    # the longer key prefix wins: kvm_x86_pmu_refresh is kvm_pmu_ops.refresh,
    # never kvm_x86_ops.pmu_refresh
    assert _edge(s, enter, "slot::kvm_pmu_ops.refresh", "calls_slot") == "EXTRACTED"
    assert not _edge(s, enter, "slot::kvm_x86_ops.pmu_refresh", "calls_slot")
    # a global ops variable typed by its declaration: `kvm_x86_ops.mem_enc_ioctl(`
    assert _edge(s, "arch/x86/kvm/x86.c::kvm_arch_vcpu_ioctl",
                 "slot::kvm_x86_ops.mem_enc_ioctl", "calls_slot") == "EXTRACTED"
    out = impact(s, Graph(s), "arch/x86/kvm/svm/svm.c::svm_handle_exit")
    assert "arch/x86/kvm/x86.c::vcpu_enter_guest" in out.split("depth 2")[0], out
    assert "arch/x86/kvm/x86.c::kvm_arch_vcpu_ioctl_run" in out


def test_g1_wrapper_fallback_without_header(tmp_path):
    # map without asm/kvm_host.h: the wrapper is known from the linker's table
    x86 = X86_C.replace("#include <asm/kvm_host.h>",
                        "struct kvm_x86_ops { int (*handle_exit)(int); };\n"
                        "    struct kvm_pmu_ops { void (*refresh)(int); };")
    svm = SVM_C.replace("#include <asm/kvm_host.h>", "")
    s = _corpus(tmp_path, {"kvm/x86.c": x86, "kvm/svm/svm.c": svm})
    assert _edge(s, "kvm/x86.c::vcpu_enter_guest", "slot::kvm_x86_ops.handle_exit",
                 "calls_slot") == "EXTRACTED"
    assert _edge(s, "slot::kvm_x86_ops.handle_exit", "kvm/svm/svm.c::svm_handle_exit",
                 "may_call") == "EXTRACTED"


# -- G2 ------------------------------------------------------------------------------

EMULATE_C = """
    struct x86_emulate_ctxt {
        int (*execute)(struct x86_emulate_ctxt *ctxt);
        int (*check_perm)(struct x86_emulate_ctxt *ctxt);
    };
    struct opcode {
        unsigned long flags;
        union {
            int (*execute)(struct x86_emulate_ctxt *ctxt);
            const struct opcode *group;
        } u;
        int (*check_perm)(struct x86_emulate_ctxt *ctxt);
    };
    struct group_dual {
        struct opcode mod012[8];
        struct opcode mod3[8];
    };
    #define X2(x...) x, x
    #define X4(x...) X2(x), X2(x)
    #define D(_y) { .flags = (_y) }
    #define N    D(0)
    #define I(_f, _e) { .flags = (_f), .u.execute = (_e) }
    #define IIP(_f, _e, _p) { .flags = (_f), .u.execute = (_e), .check_perm = (_p) }
    #define I2bv(_f, _e)  I((_f) | 1, _e), I(_f, _e)
    static int em_mov(struct x86_emulate_ctxt *ctxt) { return 0; }
    static int em_add(struct x86_emulate_ctxt *ctxt) { return 0; }
    static int em_cmpxchg8b(struct x86_emulate_ctxt *ctxt) { return 0; }
    static int em_in(struct x86_emulate_ctxt *ctxt) { return 0; }
    static int check_perm_in(struct x86_emulate_ctxt *ctxt) { return 0; }
    static int emulate_ud(struct x86_emulate_ctxt *ctxt) { return 0; }
    static const struct opcode ud = I(0, emulate_ud);
    static const struct group_dual group9 = { {
        N, I(4, em_cmpxchg8b), N, N, N, N, N, N,
    }, {
        X4(N), X4(N),
    } };
    static const struct opcode opcode_table[8] = {
        I2bv(2, em_add), X2(N),
        I(8, em_mov), IIP(16, em_in, check_perm_in), N,
    };
    int x86_decode_insn(struct x86_emulate_ctxt *ctxt, int b)
    {
        struct opcode opcode;
        opcode = opcode_table[b];
        ctxt->execute = opcode.u.execute;
        ctxt->check_perm = opcode.check_perm;
        return 0;
    }
    int x86_emulate_insn(struct x86_emulate_ctxt *ctxt)
    {
        int rc = 0;
        if (ctxt->check_perm)
            rc = ctxt->check_perm(ctxt);
        if (ctxt->execute)
            rc = ctxt->execute(ctxt);
        return rc;
    }
"""


def test_g2_macro_built_opcode_tables_and_slot_copies(tmp_path):
    s = _corpus(tmp_path, {
        "kvm/emulate.c": EMULATE_C,
        "kvm/x86.c": "int x86_emulate_insn(struct x86_emulate_ctxt *ctxt);\n"
                     "int x86_emulate_instruction(struct x86_emulate_ctxt *c)\n"
                     "{\n\treturn x86_emulate_insn(c);\n}\n",
    })
    for fn in ("em_mov", "em_add", "em_in", "em_cmpxchg8b", "emulate_ud"):
        # nested braces typed by the struct layouts (group_dual.mod012 is an
        # array of struct opcode); `.u.execute` lands in opcode.execute
        assert _edge(s, "slot::opcode.execute", f"kvm/emulate.c::{fn}", "may_call") \
            == "EXTRACTED", fn
    assert _edge(s, "kvm/emulate.c::opcode_table", "kvm/emulate.c::em_mov", "registers")
    assert _edge(s, "slot::opcode.check_perm", "kvm/emulate.c::check_perm_in", "may_call")
    assert _edge(s, "slot::x86_emulate_ctxt.execute", "slot::opcode.execute",
                 "may_call") == "EXTRACTED"
    assert _edge(s, "kvm/emulate.c::x86_emulate_insn", "slot::x86_emulate_ctxt.execute",
                 "calls_slot") == "EXTRACTED"
    assert not _edge(s, "slot::?.execute", "kvm/emulate.c::em_cmpxchg8b", "may_call")
    out = impact(s, Graph(s), "kvm/emulate.c::em_mov")
    assert "kvm/emulate.c::opcode_table" in out and "kvm/emulate.c::x86_emulate_insn" in out
    p = Retriever(s).path("kvm/x86.c::x86_emulate_instruction", "kvm/emulate.c::em_mov")
    assert p.startswith("call path"), p
    assert "<--" not in p and "contains" not in p and "imports" not in p, p


def test_g2_config_alternative_macro_registers_both(tmp_path):
    s = _corpus(tmp_path, {"vmx/main.c": """
        struct kvm_x86_ops { int (*handle_exit)(int); };
        int vmx_handle_exit(int v);
        static int vt_handle_exit(int v) { return vmx_handle_exit(v); }
        #ifdef CONFIG_KVM_INTEL_TDX
        #define vt_op(name) vt_##name
        #else
        #define vt_op(name) vmx_##name
        #endif
        struct kvm_x86_ops vt_x86_ops = {
            .handle_exit = vt_op(handle_exit),
        };
    """, "vmx/vmx.c": "int vmx_handle_exit(int v) { return v; }\n"})
    assert _edge(s, "slot::kvm_x86_ops.handle_exit", "vmx/main.c::vt_handle_exit",
                 "may_call") == "EXTRACTED"
    # the other configuration's expansion: present, but not certain
    assert _edge(s, "slot::kvm_x86_ops.handle_exit", "vmx/main.c::vmx_handle_exit",
                 "may_call") == "INFERRED"


# -- G3 ------------------------------------------------------------------------------

KVM_HOST_GENERIC_H = """
    struct kvm_vcpu;
    struct kvm_vcpu_arch {
        int (*complete_userspace_io)(struct kvm_vcpu *vcpu);
    };
    struct kvm_vcpu {
        int cpu;
        struct kvm_vcpu_arch arch;
    };
    struct other_ops {
        int (*complete_userspace_io)(struct kvm_vcpu *vcpu);
    };
"""

G3_X86_C = """
    #include <linux/kvm_host.h>
    static int complete_emulated_mmio(struct kvm_vcpu *vcpu) { return 1; }
    static int other_complete(struct kvm_vcpu *vcpu) { return 2; }
    static struct other_ops oops = { .complete_userspace_io = other_complete };
    static int emulate_mmio(struct kvm_vcpu *vcpu)
    {
        vcpu->arch.complete_userspace_io = complete_emulated_mmio;
        return 0;
    }
    int kvm_arch_vcpu_ioctl_run(struct kvm_vcpu *vcpu)
    {
        int r = 0;
        if (vcpu->arch.complete_userspace_io) {
            int (*cui)(struct kvm_vcpu *) = vcpu->arch.complete_userspace_io;
            vcpu->arch.complete_userspace_io = NULL;
            r = cui(vcpu);
        }
        return r;
    }
"""


def test_g3_member_chain_assignment_and_local_pointer_call(tmp_path):
    s = _corpus(tmp_path, {"include/linux/kvm_host.h": KVM_HOST_GENERIC_H,
                           "arch/x86/kvm/x86.c": G3_X86_C})
    run = "arch/x86/kvm/x86.c::kvm_arch_vcpu_ioctl_run"
    slot = "slot::kvm_vcpu_arch.complete_userspace_io"
    # vcpu is a struct kvm_vcpu *, .arch is a struct kvm_vcpu_arch
    assert _edge(s, slot, "arch/x86/kvm/x86.c::complete_emulated_mmio",
                 "may_call") == "EXTRACTED"
    assert _edge(s, run, slot, "calls_slot") == "EXTRACTED"
    # the receiver type is known: another struct's same-named slot is excluded
    assert not _edge(s, run, "slot::other_ops.complete_userspace_io", "calls_slot")
    p = Retriever(s).path(run, "arch/x86/kvm/x86.c::complete_emulated_mmio")
    assert p.startswith("call path (2 hops"), p


def test_g3_without_struct_definitions_matches_by_field_name(tmp_path):
    s = _corpus(tmp_path, {"kvm/x86.c": G3_X86_C.replace(
        "#include <linux/kvm_host.h>", "").replace(
        "static struct other_ops oops = { .complete_userspace_io = other_complete };", "")})
    run = "kvm/x86.c::kvm_arch_vcpu_ioctl_run"
    assert _edge(s, run, "slot::?.complete_userspace_io", "calls_slot") == "AMBIGUOUS"
    assert _edge(s, "slot::?.complete_userspace_io", "kvm/x86.c::complete_emulated_mmio",
                 "may_call") == "INFERRED"


# -- G4 ------------------------------------------------------------------------------

def test_g4_path_follows_call_direction_only(tmp_path):
    s = _corpus(tmp_path, {"arch/x86/include/asm/kvm_host.h": KVM_HOST_H,
                           "arch/x86/kvm/x86.c": X86_C.replace(
                               "static int vcpu_run(struct kvm_vcpu *vcpu)\n    {",
                               "static int vcpu_run(struct kvm_vcpu *vcpu)\n    {\n"
                               "        is_guest_mode(vcpu);"),
                           "arch/x86/kvm/regs.h": "static inline int is_guest_mode(int v)"
                                                  " { return v; }\n",
                           "arch/x86/kvm/svm/svm.c": SVM_C.replace(
                               "        return 1;\n    }",
                               "        return is_guest_mode(1);\n    }", 1)})
    r = Retriever(s)
    p = r.path("arch/x86/kvm/x86.c::kvm_arch_vcpu_ioctl_run",
               "arch/x86/kvm/svm/svm.c::svm_handle_exit")
    lines = p.splitlines()
    assert lines[0] == "call path (4 hops, caller -> callee, weakest link: EXTRACTED):", p
    assert "<--" not in p and "is_guest_mode" not in p, p
    assert "slot::kvm_x86_ops.handle_exit" in p
    # the reverse direction has no call path: say so, and label the undirected link
    p = r.path("arch/x86/kvm/svm/svm.c::svm_handle_exit",
               "arch/x86/kvm/x86.c::kvm_arch_vcpu_ioctl_run")
    assert p.startswith("no call path"), p
    assert "the other direction exists" in p and "NOT a call chain" in p
    # the any-relation mode is still available
    assert r.path("arch/x86/kvm/svm/svm.c::svm_handle_exit",
                  "arch/x86/kvm/x86.c::kvm_arch_vcpu_ioctl_run", mode="any").startswith("path (")


def test_g4_impact_slot_hops_are_transparent(tmp_path):
    s = _corpus(tmp_path, {"arch/x86/include/asm/kvm_host.h": KVM_HOST_H,
                           "arch/x86/kvm/x86.c": X86_C, "arch/x86/kvm/svm/svm.c": SVM_C})
    out = impact(s, Graph(s), "arch/x86/kvm/svm/svm.c::svm_handle_exit", depth=1)
    assert "slot::kvm_x86_ops.handle_exit" in out
    assert "arch/x86/kvm/x86.c::vcpu_enter_guest  --calls_slot-->" in out, out


# -- G5 ------------------------------------------------------------------------------

def test_g5_real_definition_beats_config_off_stub(tmp_path):
    s = _corpus(tmp_path, {
        "kvm/hyperv.h": """
            #ifndef __KVM_HYPERV_H__
            #define __KVM_HYPERV_H__
            #ifdef CONFIG_KVM_HYPERV
            int kvm_hv_vcpu_init(int vcpu);
            #else /* CONFIG_KVM_HYPERV */
            static inline int kvm_hv_vcpu_init(int vcpu)
            {
                return 0;
            }
            #endif /* CONFIG_KVM_HYPERV */
            #endif
        """,
        "kvm/hyperv.c": '#include "hyperv.h"\nint kvm_hv_vcpu_init(int vcpu) { return vcpu; }\n'
                        "int kvm_hv_activate_synic(int v) { return kvm_hv_vcpu_init(v); }\n",
        "kvm/cpuid.c": '#include "hyperv.h"\nint kvm_set_cpuid(int v) { return kvm_hv_vcpu_init(v); }\n',
    })
    stub = "kvm/hyperv.h::kvm_hv_vcpu_init"
    meta = s.conn.execute("SELECT meta FROM nodes WHERE key=?", (stub,)).fetchone()[0]
    assert '"config_stub": "!CONFIG_KVM_HYPERV"' in meta
    proto = [k for k, _c in _out(s, "kvm/cpuid.c::kvm_set_cpuid", "calls")
             if k.startswith("kvm/hyperv.h::kvm_hv_vcpu_init@")][0]
    # the real target holds only with CONFIG_KVM_HYPERV on: INFERRED (D5);
    # the stub is AMBIGUOUS
    assert _edge(s, "kvm/cpuid.c::kvm_set_cpuid", proto, "calls") == "INFERRED"
    assert _edge(s, "kvm/cpuid.c::kvm_set_cpuid", stub, "calls") == "AMBIGUOUS"
    assert _edge(s, "kvm/hyperv.c::kvm_hv_activate_synic", "kvm/hyperv.c::kvm_hv_vcpu_init",
                 "calls") == "INFERRED"
    assert _edge(s, proto, "kvm/hyperv.c::kvm_hv_vcpu_init", "decl_of") == "EXTRACTED"
    assert not _edge(s, proto, stub, "decl_of")
    out = impact(s, Graph(s), "kvm/hyperv.c::kvm_hv_vcpu_init")
    assert "[AMBIGUOUS]" not in out.split("blast radius")[0], out
    assert "config stub" in Retriever(s).explain(stub)


# -- handler arrays ------------------------------------------------------------------

def test_designated_handler_array_dispatch(tmp_path):
    s = _corpus(tmp_path, {"vmx/vmx.c": """
        int kvm_emulate_cpuid(int v);
        static int handle_triple_fault(int v) { return v; }
        static int (*const kvm_vmx_exit_handlers[])(int vcpu) = {
            [2]  = handle_triple_fault,
            [10] = kvm_emulate_cpuid,
        };
        static int __vmx_handle_exit(int idx)
        {
            return kvm_vmx_exit_handlers[idx](idx);
        }
    """, "kvm/cpuid.c": "int kvm_emulate_cpuid(int v) { return v; }\n"})
    tbl = "slot::vmx/vmx.c::kvm_vmx_exit_handlers[]"
    assert _edge(s, "vmx/vmx.c::__vmx_handle_exit", tbl, "calls_slot") == "EXTRACTED"
    assert _edge(s, tbl, "vmx/vmx.c::handle_triple_fault", "may_call") == "EXTRACTED"
    assert _edge(s, tbl, "vmx/vmx.c::kvm_emulate_cpuid", "may_call")
    out = impact(s, Graph(s), "vmx/vmx.c::handle_triple_fault")
    assert "vmx/vmx.c::__vmx_handle_exit" in out


# -- review round 1 (D1..D6, template headers, variable nodes) ------------------------

SYNTH1_H = """
    struct a_ops { int (*cb)(int); int (*go)(int); };
    struct dev { struct a_ops *ops; int (*cb)(int); };
    struct other { int (*cb)(int); };
    typedef struct other other_t;
    extern struct a_ops ops;
"""
SYNTH1_C = """
    #include "a.h"
    struct a_ops ops;
    static int f_if(int x) { return x; }
    static int f_td(int x) { return x + 2; }
    void setup_if(struct dev *d, int c)
    {
        if (c) d->cb = f_if;
    }
    void setup_td(other_t *ops)
    {
        ops->cb = f_td;
    }
    int run_dev(struct dev *d) { return d->cb(1); }
    int run_other(struct other *o) { return o->cb(2); }
    int run_ops(void) { return ops.cb(3); }
"""


def test_d1_assignment_after_control_paren_is_typed(tmp_path):
    s = _corpus(tmp_path, {"a.h": SYNTH1_H, "a.c": SYNTH1_C})
    assert _edge(s, "slot::dev.cb", "a.c::f_if", "may_call") == "EXTRACTED"
    assert not _edge(s, "slot::?.cb", "a.c::f_if", "may_call")
    assert _edge(s, "a.c::run_dev", "slot::dev.cb", "calls_slot") == "EXTRACTED"


def test_d2_parameter_is_never_typed_as_same_named_global(tmp_path):
    s = _corpus(tmp_path, {"a.h": SYNTH1_H, "a.c": SYNTH1_C})
    # `other_t *ops` (a typedef'd parameter) shadows the global `struct a_ops ops`
    assert not _edge(s, "slot::a_ops.cb", "a.c::f_td", "may_call")
    assert _edge(s, "slot::other.cb", "a.c::f_td", "may_call") == "EXTRACTED"
    assert _edge(s, "a.c::run_other", "slot::other.cb", "calls_slot") == "EXTRACTED"


def test_d3_forward_declaration_is_not_a_global_variable(tmp_path):
    s = _corpus(tmp_path, {"fwd.h": "struct net_device;\n", "b.c": """
        #include "fwd.h"
        struct item { int (*cb)(int); };
        typedef struct item item_t;
        static int handler(int x) { return x; }
        void install(item_t *list, int n)
        {
            item_t *e = &list[n];
            e->cb = handler;
            n = sizeof(struct item);
        }
        int fire(struct item *it) { return it->cb(1); }
    """})
    gv = [r[0] for r in s.conn.execute("SELECT data FROM rawrefs WHERE kind='gvar'")]
    assert not any('"net_devic"' in g or '"name": "e"' in g for g in gv), gv
    assert _edge(s, "slot::item.cb", "b.c::handler", "may_call") == "EXTRACTED"
    assert _edge(s, "b.c::fire", "slot::item.cb", "calls_slot") == "EXTRACTED"


def test_d4_parameter_fill_and_typed_fallback(tmp_path):
    s = _corpus(tmp_path, {"rtnl.c": """
        typedef int (*rtnl_doit_func)(int skb);
        struct rtnl_link { rtnl_doit_func doit; };
        struct rtnl_msg_handler { int msgtype; rtnl_doit_func doit; };
        struct unfilled { int (*doit)(int skb); };
        static struct rtnl_link links[4];
        static int rtnl_newlink(int skb) { return skb; }
        static int rtnl_register_internal(int msgtype, rtnl_doit_func doit)
        {
            struct rtnl_link *link = &links[msgtype];
            if (doit)
                link->doit = doit;
            return 0;
        }
        static const struct rtnl_msg_handler rtnetlink_rtnl_msg_handlers[] = {
            {.msgtype = 16, .doit = rtnl_newlink},
        };
        int rtnl_register_many(const struct rtnl_msg_handler *handler)
        {
            return rtnl_register_internal(handler->msgtype, handler->doit);
        }
        int rtnetlink_rcv_msg(struct rtnl_link *link, int skb)
        {
            return link->doit(skb);
        }
        int other_rcv(struct unfilled *u, int skb)
        {
            return u->doit(skb);
        }
    """})
    assert _edge(s, "slot::rtnl_link.doit", "slot::rtnl_msg_handler.doit",
                 "may_call") == "INFERRED"
    p = Retriever(s).path("rtnl.c::rtnetlink_rcv_msg", "rtnl.c::rtnl_newlink")
    assert p.startswith("call path"), p
    # typed receiver whose slot nothing fills: the call points at its own
    # (empty) typed slot, marked a blind spot — never at other structs'
    # same-named slots (review round 2, item 4)
    assert _edge(s, "rtnl.c::other_rcv", "slot::unfilled.doit", "calls_slot") == "EXTRACTED"
    assert not _edge(s, "rtnl.c::other_rcv", "slot::rtnl_link.doit", "calls_slot")
    assert not _edge(s, "rtnl.c::other_rcv", "slot::rtnl_msg_handler.doit", "calls_slot")
    meta = s.conn.execute("SELECT meta FROM nodes WHERE key='slot::unfilled.doit'").fetchone()[0]
    assert '"unfilled": true' in meta
    assert Retriever(s).path("rtnl.c::other_rcv", "rtnl.c::rtnl_newlink").startswith("no call path")


def test_d6_no_registers_from_array_size_or_static_call_keys(tmp_path):
    s = _corpus(tmp_path, {"x.c": """
        static int vcpu_run(int v) { return v; }
        static int h(int v) { return v; }
        static int (*const handlers[])(int) = { h };
        int enter(int code)
        {
            if (code >= ARRAY_SIZE(handlers))
                return 0;
            return kvm_x86_call(vcpu_run)(code) + vcpu_run(code);
        }
        static struct meta_type_ops __meta_type_ops[2] = { { .get = h } };
    """})
    regs = _out(s, "x.c::enter", "registers")
    assert ("x.c::handlers", "EXTRACTED") not in regs, regs
    assert not any(k == "x.c::vcpu_run" for k, _c in regs), regs
    assert _edge(s, "x.c::enter", "x.c::vcpu_run", "calls")      # the direct call stays
    assert s.node_id("x.c::__meta_type_ops")


def test_template_header_functions_are_instantiated(tmp_path):
    s = _corpus(tmp_path, {
        "mmu/paging_tmpl.h": """
            #if PTTYPE == 64
                #define FNAME(name) paging##64_##name
            #elif PTTYPE == 32
                #define FNAME(name) paging##32_##name
            #elif PTTYPE == PTTYPE_EPT
                #define FNAME(name) ept_##name
            #endif
            #define gpte_ok FNAME(gpte_ok)
            static bool FNAME(gpte_ok)(int g) { return g; }
            static int FNAME(walk_addr)(int a) { return gpte_ok(a); }
            static int FNAME(page_fault)(struct kvm_vcpu *vcpu, int f)
            {
                return FNAME(walk_addr)(f);
            }
            #undef FNAME
        """,
        "mmu/mmu.c": """
            struct kvm_mmu { int (*page_fault)(struct kvm_vcpu *vcpu, int f); };
            #define PTTYPE_EPT 18
            #define PTTYPE PTTYPE_EPT
            #include "paging_tmpl.h"
            #undef PTTYPE
            #define PTTYPE 64
            #include "paging_tmpl.h"
            #undef PTTYPE
            static void paging64_init_context(struct kvm_mmu *context)
            {
                context->page_fault = paging64_page_fault;
            }
            static void init_ept(struct kvm_mmu *context)
            {
                context->page_fault = ept_page_fault;
            }
            int kvm_mmu_do_page_fault(struct kvm_vcpu *vcpu, struct kvm_mmu *mmu)
            {
                return mmu->page_fault(vcpu, 0);
            }
        """})
    for inst in ("paging64", "paging32", "ept"):
        row = s.conn.execute("SELECT line_start FROM nodes WHERE key=?",
                             (f"mmu/paging_tmpl.h::{inst}_page_fault",)).fetchone()
        assert row and row[0] == 12, inst                     # lines point into the template
        assert _edge(s, f"mmu/paging_tmpl.h::{inst}_page_fault",
                     f"mmu/paging_tmpl.h::{inst}_walk_addr", "calls") == "EXTRACTED"
        assert _edge(s, f"mmu/paging_tmpl.h::{inst}_walk_addr",
                     f"mmu/paging_tmpl.h::{inst}_gpte_ok", "calls") == "EXTRACTED"
    assert not _edge(s, "mmu/paging_tmpl.h::ept_page_fault",
                     "mmu/paging_tmpl.h::paging64_walk_addr", "calls")
    assert _edge(s, "slot::kvm_mmu.page_fault", "mmu/paging_tmpl.h::paging64_page_fault",
                 "may_call") == "EXTRACTED"
    assert _edge(s, "slot::kvm_mmu.page_fault", "mmu/paging_tmpl.h::ept_page_fault",
                 "may_call") == "EXTRACTED"
    p = Retriever(s).path("mmu/mmu.c::kvm_mmu_do_page_fault",
                          "mmu/paging_tmpl.h::ept_walk_addr")
    assert p.startswith("call path"), p


def test_initialized_tables_without_functions_keep_variable_nodes(tmp_path):
    s = _corpus(tmp_path, {"n.c": """
        struct shadow_vmcs_field { unsigned short encoding; unsigned short offset; };
        static struct shadow_vmcs_field shadow_read_only_fields[] = {
        #define SHADOW_FIELD_RO(x, y) { x, y },
            { 1, 2 },
        };
        static const struct instr_dual instr_dual_8d = {
            { 0 }, { 1 }
        };
    """})
    assert s.node_id("n.c::shadow_read_only_fields")
    assert s.node_id("n.c::instr_dual_8d")


def test_template_instance_drops_code_of_other_instances(tmp_path):
    s = _corpus(tmp_path, {"mmu/paging_tmpl.h": """
        #if PTTYPE == 64
            #define FNAME(name) paging##64_##name
        #elif PTTYPE == 32
            #define FNAME(name) paging##32_##name
        #elif PTTYPE == PTTYPE_EPT
            #define FNAME(name) ept_##name
        #endif
        static int pse36_gfn_delta(int p) { return p; }
        static int ept_only(int p) { return p; }
        static int FNAME(walk)(int pte)
        {
            int gfn = 0;
        #if PTTYPE == 32
            gfn += pse36_gfn_delta(pte);
        #endif
        #if PTTYPE != PTTYPE_EPT
            gfn += 1;
        #else
            gfn += ept_only(pte);
        #endif
            return gfn;
        }
    """})
    w = "mmu/paging_tmpl.h::"
    assert _edge(s, w + "paging32_walk", w + "pse36_gfn_delta", "calls")
    assert not _edge(s, w + "paging64_walk", w + "pse36_gfn_delta", "calls")
    assert not _edge(s, w + "ept_walk", w + "pse36_gfn_delta", "calls")
    assert _edge(s, w + "ept_walk", w + "ept_only", "calls")
    assert not _edge(s, w + "paging64_walk", w + "ept_only", "calls")


# -- review round 2 ----------------------------------------------------------------

SYNTH3_H = """
    typedef int (*cb_t)(int);
    struct A { cb_t x; };
    struct B { cb_t y; };
    struct C { cb_t z; };
    struct D { cb_t w; };
    struct obj { int (*reg)(cb_t); };
    extern struct A a_g;
    extern struct B b_g;
    extern struct C c_g;
    extern struct D d_g;
    #define MAX2(a, b) ((a) > (b) ? (a) : (b))
"""
SYNTH3_C = """
    #include "s.h"
    struct A a_g;
    struct B b_g;
    struct C c_g;
    struct D d_g;
    static int dflt(int v) { return v; }
    int f1(int v) { return v + 1; }
    int f2(int v) { return v + 2; }
    int f3(int v) { return v + 3; }
    int f4(int v) { return v + 4; }
    int f5(int v) { return v + 5; }
    int f6(int v) { return v + 6; }
    int f7(int v) { return v + 7; }
    int f8(int v) { return v + 8; }
    static int g(int p, int q) { return p + q; }
    void reg(cb_t cb) { a_g.x = cb; }
    void reg_over(cb_t cb) { cb = dflt; b_g.y = cb; }
    void reg_dflt(cb_t cb) { if (!cb) cb = dflt; c_g.z = cb; }
    void reg2(int n, cb_t cb) { c_g.z = cb; }
    void reg_two(cb_t keep, cb_t use_now) { d_g.w = keep; use_now(0); }
    void use_method(struct obj *o) { o->reg(f1); }
    void use_over(void) { reg_over(f2); }
    void use_nested(void) { reg2(MAX2(1, 2), f3); reg2(g(1, 2), f4); }
    void use_two(void) { reg_two(f5, f6); }
    void use_plain(void) { reg(f7); }
    void use_dflt(void) { reg_dflt(f8); }
    int run_a(void) { return a_g.x(1); }
"""


def _targets(s, slot):
    return {k.split("::")[-1] for k, _c in _out(s, slot, "may_call")}


def test_r2_synth3_parameter_fills_are_honest(tmp_path):
    s = _corpus(tmp_path, {"s.h": SYNTH3_H, "s.c": SYNTH3_C})
    # item 1: `o->reg(f1)` is the member reg, not the function reg()
    assert _targets(s, "slot::A.x") == {"f7"}
    # item 2: the parameter is overwritten before the store: dflt, never f2
    assert _targets(s, "slot::B.y") == {"dflt"}
    # conditional default (`if (!cb) cb = dflt;`): both the caller's and dflt
    assert {"f8", "dflt", "f3", "f4"} <= _targets(s, "slot::C.z")
    # nested macro / call arguments do not shift the position; only the
    # stored parameter of a two-callback function fills the slot
    assert _targets(s, "slot::D.w") == {"f5"}


def test_r2_parameter_fill_never_targets_data(tmp_path):
    s = _corpus(tmp_path, {"act.c": """
        struct tc_action_ops { int (*act)(int); };
        struct tc_action { const struct tc_action_ops *ops; int (*cb)(int); };
        static int gact_act(int v) { return v; }
        static struct tc_action_ops act_gact_ops = { .act = gact_act };
        static int tcf_idr_create(struct tc_action *a, const struct tc_action_ops *ops,
                                  int (*cb)(int))
        {
            a->ops = ops;
            a->cb = cb;
            return 0;
        }
        int gact_init(struct tc_action *a)
        {
            return tcf_idr_create(a, &act_gact_ops, gact_act);
        }
    """})
    assert not _edge(s, "slot::tc_action.ops", "act.c::act_gact_ops", "may_call")
    assert _edge(s, "slot::tc_action.cb", "act.c::gact_act", "may_call") == "INFERRED"


def test_r2_known_receiver_type_never_guesses(tmp_path):
    s = _corpus(tmp_path, {"igb.c": """
        struct phy_ops { int (*release)(int); };
        struct phy { struct phy_ops ops; };
        struct hw { struct phy phy; };
        struct napi_ops { int (*release)(int); };
        static int napi_release(int v) { return v; }
        static struct napi_ops nops = { .release = napi_release };
        static int other_release(int v) { return v; }
        void set(void *p) { ((struct napi_ops *)p)->release = other_release; }
        void fill_q(int *q, int v);
        void untyped(struct unknown *u) { u->x->release = other_release; }
        int igb_release(struct hw *hw)
        {
            return hw->phy.ops.release(1);
        }
    """})
    rows = _out(s, "igb.c::igb_release", "calls_slot")
    # item 4: no other struct's same-named slot; item 5: no untyped `?` fill;
    # the typed (empty) slot is the honest answer
    assert rows == {("slot::phy_ops.release", "EXTRACTED")}, rows
    meta = s.conn.execute("SELECT meta FROM nodes WHERE key='slot::phy_ops.release'").fetchone()[0]
    assert '"unfilled": true' in meta
    p = Retriever(s).path("igb.c::igb_release", "igb.c::napi_release")
    assert p.startswith("no call path"), p


def test_r2_template_macros_resolve_per_instance(tmp_path):
    s = _corpus(tmp_path, {"mmu/paging_tmpl.h": """
        #if PTTYPE == 64
            #define FNAME(name) paging##64_##name
            #define PT_HAVE_AD(w) true
        #elif PTTYPE == 32
            #define FNAME(name) paging##32_##name
            #define PT_HAVE_AD(w) true
        #elif PTTYPE == PTTYPE_EPT
            #define FNAME(name) ept_##name
            #define PT_HAVE_AD(w) ((w)->ad)
        #endif
        static int FNAME(walk)(int w)
        {
            return PT_HAVE_AD(w);
        }
    """})
    t = "mmu/paging_tmpl.h::"
    assert _edge(s, t + "paging64_walk", t + "PT_HAVE_AD", "calls") == "EXTRACTED"
    assert _edge(s, t + "paging32_walk", t + "PT_HAVE_AD@7", "calls") == "EXTRACTED"
    assert _edge(s, t + "ept_walk", t + "PT_HAVE_AD@10", "calls") == "EXTRACTED"
    assert not _edge(s, t + "paging64_walk", t + "PT_HAVE_AD@10", "calls")


def test_r2_template_body_sees_the_including_file(tmp_path):
    s = _corpus(tmp_path, {
        "mmu/spte.h": "static inline int make_spte(int v) { return v; }\n",
        "mmu/paging_tmpl.h": """
            #if PTTYPE == 64
                #define FNAME(name) paging##64_##name
            #elif PTTYPE == PTTYPE_EPT
                #define FNAME(name) ept_##name
            #endif
            static int FNAME(fetch)(int v)
            {
                return mmu_set_spte(v) + make_spte(v);
            }
            static int FNAME(page_fault)(int v)
            {
                return FNAME(fetch)(v);
            }
        """,
        "mmu/mmu.c": """
            #include "spte.h"
            static int mmu_set_spte(int v) { return v; }
            #define PTTYPE_EPT 18
            #define PTTYPE PTTYPE_EPT
            #include "paging_tmpl.h"
            #undef PTTYPE
            #define PTTYPE 64
            #include "paging_tmpl.h"
            #undef PTTYPE
        """,
        "other/x.c": "static int mmu_set_spte(int v) { return -v; }\n",
    })
    for inst in ("paging64", "ept"):
        assert _edge(s, f"mmu/paging_tmpl.h::{inst}_fetch", "mmu/mmu.c::mmu_set_spte",
                     "calls") == "EXTRACTED"
        assert _edge(s, f"mmu/paging_tmpl.h::{inst}_fetch", "mmu/spte.h::make_spte",
                     "calls") == "EXTRACTED"
    assert not _edge(s, "mmu/paging_tmpl.h::ept_fetch", "other/x.c::mmu_set_spte", "calls")
    out = impact(s, Graph(s), "mmu/mmu.c::mmu_set_spte")
    assert "paging64_fetch" in out and "ept_fetch" in out
    p = Retriever(s).path("mmu/paging_tmpl.h::paging64_page_fault", "mmu/mmu.c::mmu_set_spte")
    assert p.startswith("call path (2 hops"), p


def test_r2_alias_macro_keeps_its_callers(tmp_path):
    s = _corpus(tmp_path, {
        "x86.h": "#define KVM_NESTED_VMENTER_CONSISTENCY_CHECK(c) (c)\n",
        "nested.c": """
            #include "x86.h"
            #define CC KVM_NESTED_VMENTER_CONSISTENCY_CHECK
            static int check(int a)
            {
                if (CC(a > 1))
                    return -1;
                return 0;
            }
        """})
    assert _edge(s, "nested.c::check", "nested.c::CC", "calls") == "EXTRACTED"
    assert _edge(s, "nested.c::check", "x86.h::KVM_NESTED_VMENTER_CONSISTENCY_CHECK", "calls")


def test_r2_path_uses_only_sure_links_and_names_the_weakest(tmp_path):
    s = _corpus(tmp_path, {
        "a/one.c": "int helper(int v) { return v; }\n",
        "b/two.c": "int helper(int v) { return -v; }\n",
        "c/top.c": "int top(int v) { return mid(v); }\n",
        "c/mid.c": "int mid(int v) { return helper(v); }\n",
    })
    r = Retriever(s)
    # mid -> helper has two candidates: AMBIGUOUS, so not a default answer
    p = r.path("c/top.c::top", "a/one.c::helper")
    assert p.startswith("no call path"), p
    assert "only through AMBIGUOUS links" in p and "[AMBIGUOUS]" in p
    p = r.path("c/top.c::top", "c/mid.c::mid")
    assert "weakest link: INFERRED" in p.splitlines()[0], p


def test_r2_alias_named_template_function_and_includer_prototype(tmp_path):
    s = _corpus(tmp_path, {
        "mmu/mmu_internal.h": "int kvm_mmu_hugepage_adjust(int v);\n",
        "mmu/paging_tmpl.h": """
            #if PTTYPE == 64
                #define FNAME(name) paging##64_##name
            #elif PTTYPE == 32
                #define FNAME(name) paging##32_##name
            #endif
            #define gpte_to_gfn_lvl FNAME(gpte_to_gfn_lvl)
            static int gpte_to_gfn_lvl(int g, int lvl)
            {
                return g + lvl;
            }
            static int FNAME(walk)(int g)
            {
                return gpte_to_gfn_lvl(g, 1) + kvm_mmu_hugepage_adjust(g);
            }
        """,
        "mmu/mmu.c": """
            #include "mmu_internal.h"
            int kvm_mmu_hugepage_adjust(int v) { return v; }
            #define PTTYPE 64
            #include "paging_tmpl.h"
            #undef PTTYPE
        """})
    t = "mmu/paging_tmpl.h::"
    for inst in ("paging64", "paging32"):
        assert s.node_id(f"{t}{inst}_gpte_to_gfn_lvl"), inst
        assert _edge(s, f"{t}{inst}_walk", f"{t}{inst}_gpte_to_gfn_lvl", "calls") == "EXTRACTED"
        # the alias macro keeps its caller too (round 2, item 8)
        assert _edge(s, f"{t}{inst}_walk", f"{t}gpte_to_gfn_lvl", "calls") == "EXTRACTED"
        # mmu.c defines it, mmu_internal.h declares it: one function, not AMBIGUOUS
        assert _edge(s, f"{t}{inst}_walk", "mmu/mmu.c::kvm_mmu_hugepage_adjust",
                     "calls") == "EXTRACTED"
    assert not _edge(s, f"{t}paging64_walk", f"{t}paging32_gpte_to_gfn_lvl", "calls")
