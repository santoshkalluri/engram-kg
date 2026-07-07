"""Doc-vs-source ranking: prose describing code must not outrank the code
unless the query asks for documentation.

Hypothesis from the SWE-bench Lite v1 run (bench/swe/results_v1.jsonl):
issue-shaped queries rank docs/*.rst hubs above the gold source file in
6/6 diagnosed misses. Docs are lexically dense in exactly the API
vocabulary issues use, and doc hubs soak PPR restart mass.
"""
import textwrap
from pathlib import Path

import pytest

from engram.pipeline import build
from engram.retrieve import Retriever
from engram.store import Store


@pytest.fixture
def doc_heavy(tmp_path: Path) -> Path:
    (tmp_path / "src").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "src" / "payments.py").write_text(textwrap.dedent('''
        """Payment processing."""

        def refund_charge(charge_id, amount):
            """Refund a charge; negative amounts are rejected."""
            if amount < 0:
                raise ValueError("negative refund amount")
            return {"charge": charge_id, "refunded": amount}
    '''))
    # docs mention the same vocabulary more densely than the source does
    (tmp_path / "docs" / "refunds.md").write_text(textwrap.dedent('''
        # Refunds guide

        Use `refund_charge` to refund a charge. A refund of a charge with a
        negative amount is rejected. Refund amount must be positive; the
        refund charge amount flows to the gateway.

        ## Refund charge errors

        Negative amount refund charge raises an error about the amount.
    '''))
    (tmp_path / "docs" / "changelog.md").write_text(textwrap.dedent('''
        # Changes

        - 1.2: refund_charge rejects negative amount
        - 1.1: refund charge added, amount validated
    '''))
    build(tmp_path, tmp_path / ".engram" / "engram.db")
    return tmp_path


def _files_in_order(ans):
    seen = {}
    for p in ans.passages:
        seen.setdefault(p.file, None)
    return list(seen)


def test_code_query_ranks_source_above_docs(doc_heavy):
    r = Retriever(Store(doc_heavy / ".engram" / "engram.db"))
    ans = r.query("refund_charge fails with negative amount error")
    files = _files_in_order(ans)
    assert "src/payments.py" in files
    src_rank = files.index("src/payments.py")
    for doc in ("docs/refunds.md", "docs/changelog.md"):
        if doc in files:
            assert src_rank < files.index(doc), files


def test_docs_query_still_surfaces_docs(doc_heavy):
    r = Retriever(Store(doc_heavy / ".engram" / "engram.db"))
    ans = r.query("documentation guide for refunds")
    files = _files_in_order(ans)
    assert "docs/refunds.md" in files[:3], files
