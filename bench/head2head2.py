"""Round 2: evidence recall. Does the tool's output contain the actual
implementation (the def line of the ground-truth symbol), so an agent could
answer WITHOUT a follow-up file read?"""
import subprocess
import sys
import time

REPO = "/tmp/claude-1000/-tmp/3453f291-4c2e-4932-9443-1ba48d18dd2a/scratchpad/graphify-repo"

# (question, evidence string that must appear verbatim in the output)
QUESTIONS = [
    ("Where is the trigram inverted index built for query scoring?",
     "def _get_trigram_index"),
    ("How are oversized communities split after clustering?",
     "def _split_community"),
    ("Where are node labels sanitized to strip control characters?",
     "def sanitize_label"),
    ("How does the semantic cache decide which files still need extraction?",
     "def check_semantic_cache"),
    ("Where are import cycles detected in the graph?",
     "def find_import_cycles"),
]


def run(cmd):
    t0 = time.time()
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=180)
    return r.stdout + r.stderr, time.time() - t0


g_hits = e_hits = 0
for q, ev in QUESTIONS:
    g_out, _ = run(["graphify", "query", q, "--budget", "2000"])
    e_out, _ = run([sys.executable, "-m", "engram", "query", q, "--budget", "2000"])
    g = ev in g_out
    e = ev in e_out
    g_hits += g
    e_hits += e
    print(f"[{'G' if g else '-'}|{'E' if e else '-'}] {q[:58]}  needs: {ev}")

n = len(QUESTIONS)
print(f"\nevidence recall (implementation visible in answer):")
print(f"  graphify: {g_hits}/{n}")
print(f"  engram:   {e_hits}/{n}")
