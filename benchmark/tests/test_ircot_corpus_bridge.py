"""IRCoT's second retrieval must reach the corpus, not re-rank the first one.

In corpus mode `context_docs` is the first retrieval's own top-50, which lacks
the hop-2 passage for ~47% of questions. Re-ranking it could only re-find what
the first retrieval already had. Simulated on 148 questions with a missing link:
the shortlist filled it 33.8% of the time, a corpus search on the bridge entity
57.4%.
"""
import sys
from pathlib import Path

AI_SERVICE = Path(__file__).resolve().parents[3]
if str(AI_SERVICE) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE))
BENCH = AI_SERVICE / "model-development" / "benchmark"
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

import pytest  # noqa: E402

from api.services.trace_cag.benchmark import qa_generation as qa  # noqa: E402
from tracecag_bench.catalog import MODES  # noqa: E402

CORPUS = [
    {"title": "Lockheed Vega", "text": "The Vega was powered by a Pratt & Whitney Wasp."},
    {"title": "Pratt & Whitney", "text": "Pratt & Whitney is an engine maker."},
    {"title": "Atlantic Ocean", "text": "An ocean."},
]


@pytest.fixture
def corpus_hook(monkeypatch):
    calls = []

    def search(query, k):
        calls.append((query, k))
        return CORPUS[:k]

    monkeypatch.setattr(qa, "_BENCHMARK_CORPUS_SEARCH", search)
    return calls


def test_corpus_search_skips_passages_the_reader_already_has(corpus_hook):
    out = qa._ircot_corpus_bridge_passages("Lockheed Vega", {"lockheed vega"}, k=2)
    assert [d["title"] for d in out] == ["Pratt & Whitney", "Atlantic Ocean"]


def test_the_query_is_the_entity_alone(corpus_hook):
    """Adding the question pulled top-1 recall of the missing hop from 45.9% to 9.5%."""
    qa._ircot_corpus_bridge_passages("Lockheed Vega", set(), k=2)
    assert corpus_hook[0][0] == "Lockheed Vega"


def test_no_hook_means_no_corpus_passages(monkeypatch):
    monkeypatch.setattr(qa, "_BENCHMARK_CORPUS_SEARCH", None)
    assert qa._ircot_corpus_bridge_passages("Lockheed Vega", set(), k=2) == []


def test_the_corpus_arm_differs_in_exactly_one_field():
    child, parent = MODES["rag_topk_ircot_think_guess_cx"], MODES["rag_topk_ircot_think_guess"]
    a, b = parent.comparable_fields(), child.comparable_fields()
    assert {k for k in a if str(a[k]) != str(b.get(k))} == {"ircot_corpus"}
