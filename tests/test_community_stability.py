from pathlib import Path

from engram.community import stabilize_communities
from engram.pipeline import build
from engram.store import NodeRec, Store


def _communities_by_key(store):
    return {
        r["key"]: r["community"]
        for r in store.conn.execute(
            "SELECT key, community FROM nodes WHERE community IS NOT NULL")
    }


def _labels(store):
    return {
        r["id"]: r["label"]
        for r in store.conn.execute("SELECT id, label FROM communities")
    }


def test_stabilize_communities_reuses_previous_ids_and_labels(tmp_path):
    store = Store(tmp_path / ".engram" / "engram.db")
    store.upsert_file("a.py", "python", "code", "a", 0, 10)
    store.insert_nodes([
        NodeRec("a.py::alpha_one", "alpha_one", "function", file="a.py"),
        NodeRec("a.py::alpha_two", "alpha_two", "function", file="a.py"),
        NodeRec("a.py::beta_one", "beta_one", "function", file="a.py"),
        NodeRec("a.py::beta_two", "beta_two", "function", file="a.py"),
        NodeRec("a.py::gamma_new", "gamma_new", "function", file="a.py"),
    ])
    ids = store.node_ids([
        "a.py::alpha_one", "a.py::alpha_two", "a.py::beta_one",
        "a.py::beta_two", "a.py::gamma_new",
    ])
    store.set_communities({
        ids["a.py::alpha_one"]: 7,
        ids["a.py::alpha_two"]: 7,
        ids["a.py::beta_one"]: 8,
        ids["a.py::beta_two"]: 8,
    }, [
        (7, "Alpha Stable", 2, 1.0, "alpha_one, alpha_two"),
        (8, "Beta Stable", 2, 1.0, "beta_one, beta_two"),
    ])

    provisional = {
        ids["a.py::alpha_one"]: 1,
        ids["a.py::alpha_two"]: 1,
        ids["a.py::beta_one"]: 0,
        ids["a.py::beta_two"]: 0,
        ids["a.py::gamma_new"]: 2,
    }
    stable, labels = stabilize_communities(store, provisional, {
        0: "Fresh Beta",
        1: "Fresh Alpha",
        2: "Fresh Gamma",
    })

    assert stable[ids["a.py::alpha_one"]] == 7
    assert stable[ids["a.py::alpha_two"]] == 7
    assert stable[ids["a.py::beta_one"]] == 8
    assert stable[ids["a.py::beta_two"]] == 8
    assert stable[ids["a.py::gamma_new"]] == 9
    assert labels[7] == "Alpha Stable"
    assert labels[8] == "Beta Stable"
    assert labels[9] == "Fresh Gamma"
    store.close()


def test_incremental_build_keeps_existing_community_ids_and_labels(corpus: Path):
    (corpus / "pkg" / "stable_auth.py").write_text(
        "from pkg.auth import login\n\n"
        + "\n".join(
            f"def stable_auth_{i}(username, token):\n"
            f"    return login(username, token)\n"
            for i in range(20)
        )
    )
    build(corpus, use_git=False)
    store = Store(corpus / ".engram" / "engram.db")
    before = _communities_by_key(store)
    labels_before = _labels(store)
    store.close()

    (corpus / "pkg" / "audit.py").write_text("""
from pkg.auth import login

def audit_login(username, token):
    return login(username, token)
""")
    build(corpus, use_git=False)
    store = Store(corpus / ".engram" / "engram.db")
    after = _communities_by_key(store)
    labels_after = _labels(store)

    old_keys = [k for k in before if k in after]
    kept = sum(1 for k in old_keys if before[k] == after[k])
    assert old_keys
    assert kept / len(old_keys) >= 0.9
    for cid, label in labels_before.items():
        if cid in labels_after:
            assert labels_after[cid] == label
    store.close()
