"""Head-to-head: graphify query vs engram query on graphify's own repo.

Scoring: for each question with a verified ground-truth (file, symbol),
check whether each tool's output (same 2000-token budget) mentions the
ground-truth file and the ground-truth symbol. Recall-style, favors neither
tool's output format.
"""
import json
import subprocess
import sys
import time

REPO = "/tmp/claude-1000/-tmp/3453f291-4c2e-4932-9443-1ba48d18dd2a/scratchpad/graphify-repo"

QUESTIONS = [
    ("Where is the trigram inverted index built for query scoring?",
     "serve.py", ["_get_trigram_index", "trigram"]),
    ("How are oversized communities split after clustering?",
     "cluster.py", ["_split_community", "split"]),
    ("Where are node labels sanitized to strip control characters?",
     "security.py", ["sanitize_label"]),
    ("How does the semantic cache decide which files still need extraction?",
     "cache.py", ["check_semantic_cache"]),
    ("Where is MinHash LSH used to find duplicate entities?",
     "dedup.py", ["minhash", "MinHash", "lsh", "LSH"]),
    ("How are node ids normalized to a canonical form?",
     "ids.py", ["normalize", "canonical"]),
    ("Where are import cycles detected in the graph?",
     "analyze.py", ["find_import_cycles", "cycle"]),
    ("How does watch mode debounce file change events before rebuilding?",
     "watch.py", ["debounce", "cooldown", "delay"]),
    ("Where is the graph file size cap enforced?",
     "security.py", ["check_graph_file_size_cap", "size_cap", "cap"]),
    ("How does Ruby member call resolution infer receiver types?",
     "ruby_resolution.py", ["receiver", "infer"]),
]


def run(cmd, cwd=REPO):
    t0 = time.time()
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=180)
    return r.stdout + r.stderr, time.time() - t0


def score(out, gt_file, gt_syms):
    file_hit = gt_file in out
    sym_hit = any(s in out for s in gt_syms)
    return file_hit, sym_hit


results = []
for q, gt_file, gt_syms in QUESTIONS:
    g_out, g_t = run(["graphify", "query", q, "--budget", "2000"])
    e_out, e_t = run([sys.executable, "-m", "engram", "query", q, "--budget", "2000"],)
    gf, gs = score(g_out, gt_file, gt_syms)
    ef, es = score(e_out, gt_file, gt_syms)
    results.append({
        "q": q, "gt": gt_file,
        "graphify": {"file": gf, "symbol": gs, "sec": round(g_t, 2), "chars": len(g_out)},
        "engram": {"file": ef, "symbol": es, "sec": round(e_t, 2), "chars": len(e_out)},
    })
    print(f"[{'GF' if gf else '--'}{'S' if gs else ' '}|"
          f"{'EF' if ef else '--'}{'S' if es else ' '}] {q[:60]}  (gt={gt_file})")

gf_files = sum(r["graphify"]["file"] for r in results)
gf_syms = sum(r["graphify"]["symbol"] for r in results)
ef_files = sum(r["engram"]["file"] for r in results)
ef_syms = sum(r["engram"]["symbol"] for r in results)
gt_time = sum(r["graphify"]["sec"] for r in results)
et_time = sum(r["engram"]["sec"] for r in results)
n = len(results)
print(f"\ngraphify: file recall {gf_files}/{n}, symbol recall {gf_syms}/{n}, total {gt_time:.1f}s")
print(f"engram:   file recall {ef_files}/{n}, symbol recall {ef_syms}/{n}, total {et_time:.1f}s")
json.dump(results, open("/tmp/claude-1000/-tmp/3453f291-4c2e-4932-9443-1ba48d18dd2a/scratchpad/h2h.json", "w"), indent=1)
