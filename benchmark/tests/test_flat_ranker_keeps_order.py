"""A flat ranker must not re-rank what the retriever already ranked.

Measured on 200 MuSiQue questions: the shared retriever's top-5 held the whole
support chain for 0.265 of them, the window the reader received held it for
0.145. `ranker == "flat"` was overwriting BM25 + dense + cross-encoder output
with a max() of eight lexical-overlap formulas.
"""
import sys
from pathlib import Path

AI_SERVICE = Path(__file__).resolve().parents[3]
if str(AI_SERVICE) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE))

from api.services.trace_cag.benchmark.ranking import (  # noqa: E402
    _build_benchmark_candidates,
    _rank_benchmark_candidates,
)

# Deliberately adversarial: the question's words appear in the LAST passage, so
# any lexical re-scoring promotes it and a rank-preserving flat ranker does not.
QUESTION = "Who manufactured the engine of the aircraft?"
DOCS = [
    {"title": "Engine Maker", "text": "A short note about a turbine supplier."},
    {"title": "Second Hop", "text": "Another passage with little surface overlap."},
    {"title": "Lexical Trap", "text": "Who manufactured the engine of the aircraft? engine aircraft manufactured"},
]


def _state(docs, **extra):
    return {
        "benchmark_task": "multihop_qa",
        "benchmark_metadata": {"context_docs": docs, **extra},
    }


def test_flat_ranker_preserves_retriever_order():
    candidates, _ = _build_benchmark_candidates(_state(DOCS))
    assert [c["retrieval_rank"] for c in candidates] == [0, 1, 2]

    scored = _rank_benchmark_candidates(QUESTION, candidates, "flat")
    order = [c["item_id"] for c in sorted(scored, key=lambda c: c["vec_sim"], reverse=True)]
    assert order == ["engine maker", "second hop", "lexical trap"], (
        f"flat ranker reordered the retriever's output: {order}"
    )


def test_lexical_trap_would_win_under_the_old_scoring():
    """Proves the test above is actually adversarial, not vacuously passing."""
    candidates, _ = _build_benchmark_candidates(_state(DOCS))
    for c in candidates:
        c.pop("retrieval_rank")
    scored = _rank_benchmark_candidates(QUESTION, candidates, "flat")
    top = max(scored, key=lambda c: c["vec_sim"])["item_id"]
    assert top == "lexical trap", f"expected the lexical score to promote the trap, got {top}"


def test_candidate_pool_mode_keeps_the_lexical_score():
    """No retriever upstream means there is no order to preserve."""
    candidates, _ = _build_benchmark_candidates(_state(DOCS))
    for c in candidates:
        c.pop("retrieval_rank")
    scored = _rank_benchmark_candidates(QUESTION, candidates, "flat")
    assert len({c["vec_sim"] for c in scored}) > 1, "lexical scores collapsed to one value"
