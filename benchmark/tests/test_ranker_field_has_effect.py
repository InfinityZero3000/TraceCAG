"""A declared ranker must change the window, and the harness must see it.

Both halves failed once today. `ranker` varied across `rag_topk`,
`memory_ranker` and `tracecag` and `fairness_report` called the comparison
attributable, but `retrieval_lab.window()` ordered candidates by `vec_sim`,
which every branch sets to the same `base_score` -- so three rankers looked
byte-identical on 40/40 questions. Production orders by `fusion_score` first.

A field that varies without changing anything is not a fair comparison, it is a
relabelled copy. This test fails on either cause: a dead field, or a harness
blind to it.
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

QUESTION = "Which company manufactured the engine of the aircraft flown by Amelia Earhart?"
# Enough candidates, with varied title/body overlap, that the graph and memory
# terms have something to disagree with the lexical base score about.
DOCS = [
    {"title": "Amelia Earhart", "text": "Amelia Earhart flew a Lockheed Vega 5B across the Atlantic."},
    {"title": "Lockheed Vega", "text": "The Lockheed Vega was powered by a Pratt & Whitney Wasp engine."},
    {"title": "Pratt & Whitney", "text": "Pratt & Whitney is an American aerospace manufacturer of engines."},
    {"title": "Atlantic Ocean", "text": "The Atlantic Ocean separates Europe from the Americas."},
    {"title": "Aviation History", "text": "Early aviation relied on radial engines built by several firms."},
    {"title": "Kansas", "text": "Amelia Earhart was born in Atchison, Kansas."},
    {"title": "Wasp Engine", "text": "The Wasp is a radial aircraft engine produced from 1925."},
]


def _order(ranker: str) -> list[str]:
    cands, _ = _build_benchmark_candidates(
        {"benchmark_task": "multihop_qa", "benchmark_metadata": {"context_docs": DOCS}}
    )
    scored = _rank_benchmark_candidates(QUESTION, cands, ranker)
    # The key production uses: retrieve.py reads fusion_score, then vec_sim.
    return [
        str(c["item_id"])
        for c in sorted(
            scored,
            key=lambda c: float(c.get("fusion_score", c.get("vec_sim", 0.0)) or 0.0),
            reverse=True,
        )
    ]


def test_graph_and_memory_rankers_are_not_relabelled_copies():
    flat, graph, memory = _order("flat"), _order("graph"), _order("memory")
    assert not (flat == graph == memory), (
        "flat, graph and memory produced one identical order -- either the "
        "`ranker` field is dead or this ordering key is blind to it"
    )
    assert graph != memory, "the graph and memory rankers produced the same order"


def test_every_ranker_scores_every_candidate():
    for ranker in ("flat", "graph", "memory"):
        order = _order(ranker)
        assert len(order) == len(DOCS), f"{ranker} dropped candidates: {len(order)} of {len(DOCS)}"
        assert len(set(order)) == len(order), f"{ranker} duplicated a candidate"


def test_graph_and_memory_expose_their_own_signal():
    """If the signal is constant it cannot reorder anything, whatever the blend."""
    cands, _ = _build_benchmark_candidates(
        {"benchmark_task": "multihop_qa", "benchmark_metadata": {"context_docs": DOCS}}
    )
    graph = _rank_benchmark_candidates(QUESTION, cands, "graph")
    memory = _rank_benchmark_candidates(QUESTION, cands, "memory")
    assert len({round(float(c["graph_score"]), 6) for c in graph}) > 1, "graph_score is constant"
    assert len({round(float(c["memory_score"]), 6) for c in memory}) > 1, "memory_score is constant"
