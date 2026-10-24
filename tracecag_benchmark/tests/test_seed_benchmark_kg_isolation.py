import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "seed_benchmark_kg", ROOT / "scripts" / "seed_benchmark_kg.py"
)
assert SPEC and SPEC.loader
seed_benchmark_kg = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(seed_benchmark_kg)


@pytest.mark.parametrize(
    ("db_path", "output_path"),
    [
        (ROOT.parent / "data" / "kuzu_runtime.db", ROOT / "benchmark" / "entities.json"),
        (ROOT / "benchmark" / "kuzu", ROOT.parent / "data" / "kg" / "entities.json"),
        (ROOT.parent / "data" / "kg" / "benchmark.kuzu", ROOT / "benchmark" / "entities.json"),
    ],
)
def test_benchmark_seed_refuses_runtime_destinations(db_path, output_path):
    with pytest.raises(ValueError, match="runtime"):
        seed_benchmark_kg._validate_benchmark_destinations(db_path, output_path)


def test_benchmark_seed_accepts_physically_separate_destinations(tmp_path):
    seed_benchmark_kg._validate_benchmark_destinations(
        tmp_path / "benchmark" / "kuzu",
        tmp_path / "benchmark" / "sources" / "entities.json",
    )


def _sample() -> dict:
    return {
        "text": "Were Scott Derrickson and Ed Wood of the same nationality?",
        "task": "multihop_qa",
        "output": {
            # Deliberately a string that appears in NO passage: if it turns up
            # as a node, the seeder read the answer field rather than the corpus.
            "answer": "Zzyzx Unattested Gold",
            "supporting_facts": {"title": ["Scott Derrickson", "Ed Wood"], "sent_id": [0, 0]},
        },
        "metadata": {
            "context_docs": [
                {"title": "Scott Derrickson", "text": "Scott Derrickson is an American director."},
                {"title": "Ed Wood", "text": "Ed Wood was an American filmmaker."},
                {"title": "Tyler Bates", "text": "Tyler Bates is a Californian composer."},
            ]
        },
    }


def test_seed_never_writes_gold_answer_or_gold_bridge_into_the_graph():
    """The graph must be derivable from the passages a live system can retrieve.

    The snapshot this replaced held every non-boolean gold answer as a node plus
    answer_for/co_evidence edges, which encoded the bridge the benchmark asks the
    system to find. Any score measured on it was the oracle's, not retrieval's.
    """
    nodes, edges = seed_benchmark_kg._collect_entity_edges([_sample()])

    assert "Zzyzx Unattested Gold" not in nodes
    assert {relation for _, relation, _ in edges} == {"mentioned_in"}

    gold = {"Scott Derrickson", "Ed Wood"}
    gold_to_gold = [e for e in edges if e[0] in gold and e[2] in gold]
    assert gold_to_gold == [], f"gold-to-gold edge leaks the bridge: {gold_to_gold}"


def test_seed_keeps_distractor_passages_and_the_shared_entity_bridge():
    nodes, edges = seed_benchmark_kg._collect_entity_edges([_sample()])

    # The distractor title is a node: the pool a live system ranks includes it.
    assert "Tyler Bates" in nodes
    # "American" appears in both gold passages, leaving them two hops apart
    # through it — the legitimate bridge, built from passage text alone.
    bridged = {target for source, _, target in edges if source == "American"}
    assert {"Scott Derrickson", "Ed Wood"} <= bridged
