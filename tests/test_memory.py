from engram.memory import add_note, lessons, log_query, set_outcome
from engram.retrieve import Retriever


def test_note_attaches_to_symbol_and_is_retrieved(built):
    _corpus, store, _stats = built
    key = add_note(store,
                   "partner gateway rejects tokens shorter than 11 chars — "
                   "that is why check_signature uses len > 10",
                   about="check_signature")
    assert key == "pkg/helper.py::TokenValidator.check_signature"

    ans = Retriever(store).query("why does the signature check use a length limit")
    text = ans.render(3000)
    assert "partner gateway rejects" in text
    assert any(p.why == "note" for p in ans.passages)


def test_correction_outranks_ordinary_passages(built):
    _corpus, store, _stats = built
    add_note(store,
             "login does NOT hash the token — earlier answer was wrong, "
             "validation is length-only via check_signature",
             about="login", kind="correction")
    ans = Retriever(store).query("does login hash the token before validation")
    assert ans.passages, "correction should be retrievable"
    top_kinds = [p.why for p in ans.passages[:3]]
    assert "correction" in top_kinds


def test_query_log_and_feedback(built):
    _corpus, store, _stats = built
    r = Retriever(store)
    r.query("how does login validate the token")
    row = set_outcome(store, "useful")
    assert row is not None and row["outcome"] == "useful"

    r.query("what is the kubernetes ingress setup")   # will find nothing useful
    set_outcome(store, "dead_end")

    out = lessons(store)
    assert "preferred entry points" in out
    assert "kubernetes ingress" in out                # recorded as dead end
    assert "queries logged" in out


def test_lessons_includes_corrections_and_notes(built):
    _corpus, store, _stats = built
    add_note(store, "deploys happen from the ops repo, not this one")
    add_note(store, "the js frontend is legacy, ignore for new work",
             kind="correction")
    out = lessons(store)
    assert "ops repo" in out
    assert "legacy" in out
    assert "corrections" in out


def test_memory_never_breaks_retrieval(built):
    """Query logging failure must not surface to the caller."""
    _corpus, store, _stats = built
    store.conn.execute("DROP TABLE IF EXISTS querylog")
    ans = Retriever(store).query("token validation")   # must not raise
    assert ans.passages
