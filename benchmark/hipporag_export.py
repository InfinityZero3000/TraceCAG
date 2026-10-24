"""Write the corpus and the questions for the official-HippoRAG container (which cannot import this repo).

    python -m benchmark.hipporag_export --out reports/hipporag/data --n 500 --seed 42        # the sample
    python -m benchmark.hipporag_export --out reports/hipporag/data --all                    # all 1,000, for recall

The corpus is built by the same function every other arm uses, so a passage has the same `item_id` here, in the
index, and in the retrieval file; that identity is what lets recall be measured per passage and not per title.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .tracecag_bench.catalog import get_dataset
from .tracecag_bench.corpus import build_corpus
from .tracecag_bench.datasets.public_qa import load_public_qa

DATASET = "musique_hipporag"


def export(out: Path, n: int | None, seed: int) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    spec = get_dataset(DATASET)
    corpus = build_corpus(spec.path)
    (out / "corpus.jsonl").write_text("\n".join(json.dumps({"item_id": p.item_id, "title": p.title, "text": p.text}, ensure_ascii=False) for p in corpus))
    samples = load_public_qa(spec.path, dataset=DATASET, n=n, seed=seed)
    (out / "queries.jsonl").write_text("\n".join(json.dumps({"sample_id": s.sample_id, "question": s.question}, ensure_ascii=False) for s in samples))
    return {"passages": len(corpus), "queries": len(samples), "seed": seed}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    print(export(args.out, None if args.all else args.n, args.seed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
