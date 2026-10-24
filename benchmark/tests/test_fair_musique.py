"""The comparable MuSiQue benchmark must reproduce HippoRAG 2's protocol.

Three defects made every earlier number incomparable, pulling in opposite
directions: the corpus was keyed by title (deleting 23.9% of gold passages on
HippoRAG's set), answer aliases were never loaded (F1 understated ~0.02), and
the old file held only 2-hop questions on a 500-question corpus.
"""
import json
import sys
from pathlib import Path

import pytest

MODEL_DEV = Path(__file__).resolve().parents[2]
BENCH = MODEL_DEV / "benchmark"
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

from tracecag_bench.corpus import build_corpus  # noqa: E402
from tracecag_bench.datasets.public_qa import load_public_qa  # noqa: E402

HIPPO = MODEL_DEV / "datasets" / "benchmarks" / "musique_hipporag"


def _row(title_texts, supporting=()):
    return {
        "text": "q?",
        "output": {"answer": "a", "answer_aliases": ["alias one"]},
        "metadata": {
            "source_id": "2hop__1",
            "context_docs": [{"title": t, "text": x} for t, x in title_texts],
            "supporting_titles": list(supporting),
        },
    }


def test_two_paragraphs_of_one_article_both_survive(tmp_path):
    path = tmp_path / "v.jsonl"
    path.write_text(json.dumps(_row([("FC Barcelona", "Founded 1899."), ("FC Barcelona", "Plays at Camp Nou.")])) + "\n")
    passages = build_corpus(path)
    assert len(passages) == 2, "title keying merged two distinct paragraphs"
    assert len({p.item_id for p in passages}) == 2, "the two paragraphs share an id"


def test_a_unique_title_keeps_its_bare_id(tmp_path):
    path = tmp_path / "v.jsonl"
    path.write_text(json.dumps(_row([("Camp Nou", "A stadium.")])) + "\n")
    assert build_corpus(path)[0].item_id == "camp nou"


def test_answer_aliases_are_loaded(tmp_path):
    path = tmp_path / "v.jsonl"
    path.write_text(json.dumps(_row([("T", "x")])) + "\n")
    sample = load_public_qa(path, dataset="d", n=None, seed=0)[0]
    assert "alias one" in sample.answers, f"aliases dropped: {sample.answers}"


@pytest.mark.skipif(not (HIPPO / "raw_musique_corpus.json").exists(), reason="HippoRAG files not downloaded")
def test_corpus_equals_hipporag_published_corpus():
    official = {
        (c["title"].strip(), " ".join(c["text"].split()))
        for c in json.loads((HIPPO / "raw_musique_corpus.json").read_text())
    }
    ours = {(p.title, p.text) for p in build_corpus(HIPPO / "validation.jsonl")}
    assert ours == official, f"ours={len(ours)} official={len(official)} diff={len(ours ^ official)}"
