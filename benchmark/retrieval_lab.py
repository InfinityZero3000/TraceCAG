"""One measurement point for every retrieval variant.

Why this file exists: the ad-hoc sweeps that produced all-support@5 values of
0.175, 0.245, 0.250, 0.260, 0.265 and 0.270 were each measuring something
slightly different -- a different fusion depth, a shortlist of 50 against one of
~100, the retriever's own ranking against the window the reader received -- and,
worst of all, **a different set of questions**. They read the first N rows of
`validation.jsonl` in file order, while the benchmark shuffles with
`random.Random(seed)` first. Numbers from the two were never comparable.

Everything here goes through `load_public_qa`, the same loader the benchmark CLI
uses, with the same default seed. A variant is a named function from question to
an ordered list of item_ids; the harness applies all of them to the same
questions and prints one table.

Costs no provider quota: BM25, the dense encoder and the cross-encoder are local.
The reader is not called at all -- `--project` converts all-support@5 into an F1
estimate using the reader's measured conditional accuracy instead.

    python benchmark/retrieval_lab.py --n 200
    python benchmark/retrieval_lab.py --n 200 --variants fusion rerank window_flat
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_DEV = HERE.parent
for candidate in (str(MODEL_DEV), str(MODEL_DEV.parent)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)
# Running this as a script puts `benchmark/` itself on sys.path, which makes
# `benchmark` resolve to that directory rather than to the package under
# model-development. `benchmark/tracecag_bench/datasets/` additionally shadows
# HuggingFace `datasets`, which sentence_transformers imports.
sys.path = [p for p in sys.path if p not in {str(HERE), ""} and not p.endswith("tracecag_bench")]

from benchmark.tracecag_bench.config import DATASETS_DIR  # noqa: E402
from benchmark.tracecag_bench.corpus import RRF_K, HybridRetriever, _tokenize, build_corpus  # noqa: E402
from benchmark.tracecag_bench.datasets.public_qa import load_public_qa  # noqa: E402

# The reader's measured conditional token-F1, from the n=200 corpus run
# (`rerank200.json` inside `writing_outputs/20261005_f1_literature_survey/data/runs.tar.gz`):
# 0.682 on the questions whose full support chain reached its window, 0.228 on
# the rest. Used only to express a retrieval number in F1 terms; it is an
# estimate under the assumption that these two conditionals hold as coverage
# changes, which is exactly what a confirming run has to check.
F1_WITH_CHAIN = 0.682
F1_WITHOUT_CHAIN = 0.228


def rrf(rank_lists: list[list[str]], weights: list[float] | None = None) -> list[str]:
    weights = weights or [1.0] * len(rank_lists)
    acc: dict[str, float] = {}
    for w, lst in zip(weights, rank_lists):
        for rank, pid in enumerate(lst):
            acc[pid] = acc.get(pid, 0.0) + w / (RRF_K + rank + 1)
    return [pid for pid, _ in sorted(acc.items(), key=lambda kv: kv[1], reverse=True)]


class Lab:
    """Every variant shares one index, so a difference is never the index."""

    def __init__(self, dataset: str, depth: int) -> None:
        self.depth = depth
        path = DATASETS_DIR / dataset / "validation.jsonl"
        self.retriever = HybridRetriever(build_corpus(path), cache_dir=".cache/bench_embed", rerank=False)
        assert self.retriever.dense_enabled, "dense arm off -- variants would compare BM25 to itself"
        self._cross = None

    def bm25(self, q: str) -> list[str]:
        scores = self.retriever._bm25.get_scores(_tokenize(q))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: self.depth]
        return [self.retriever.passages[i].item_id for i in order]

    def dense(self, q: str) -> list[str]:
        import numpy as np

        v = self.retriever._dense.encode(
            [q], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
        )[0]
        sims = self.retriever._embeddings @ v
        return [self.retriever.passages[int(i)].item_id for i in np.argsort(-sims)[: self.depth]]

    def fusion(self, q: str) -> list[str]:
        """RRF, truncated to `depth`. The truncation matters: fusing two lists of
        `depth` yields up to 2*depth ids, and reranking 100 scored worse than
        reranking 50."""
        return rrf([self.bm25(q), self.dense(q)])[: self.depth]

    def cross(self):
        if self._cross is None:
            from sentence_transformers import CrossEncoder

            self._cross = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="mps", max_length=384)
        return self._cross

    def rerank(self, q: str, pids: list[str]) -> list[str]:
        by_id = self.retriever._by_id
        pairs = [[q, f"{by_id[p].title}. {by_id[p].text[:1200]}"] for p in pids]
        scores = self.cross().predict(pairs, batch_size=32, show_progress_bar=False)
        return [p for _, p in sorted(zip(scores, pids), key=lambda kv: kv[0], reverse=True)]

    def reranked(self, q: str) -> list[str]:
        return self.rerank(q, self.fusion(q))

    def window(self, q: str, ranker: str, *, keep_order: bool) -> list[str]:
        """What the reader actually receives: the pipeline's own ranker applied
        to the shortlist, which is the stage the ad-hoc sweeps never measured."""
        from api.services.trace_cag.benchmark.ranking import (
            _build_benchmark_candidates,
            _rank_benchmark_candidates,
        )

        by_id = self.retriever._by_id
        docs = [{"item_id": p, "title": by_id[p].title, "text": by_id[p].text} for p in self.reranked(q)]
        cands, _ = _build_benchmark_candidates(
            {"benchmark_task": "multihop_qa", "benchmark_metadata": {"context_docs": docs}}
        )
        if not keep_order:
            for c in cands:
                c.pop("retrieval_rank", None)
        scored = _rank_benchmark_candidates(q, cands, ranker)
        # The SAME key production orders by (`retrieve.py`: fusion_score, then
        # vec_sim). Ordering by vec_sim alone made the graph and memory rankers
        # look byte-identical to flat on 40/40 questions, because both write
        # `vec_sim = base_score` and put their own signal in `fusion_score`.
        # That was a bug in this harness, not a property of the system.
        ordered = sorted(
            scored,
            key=lambda c: float(c.get("fusion_score", c.get("vec_sim", 0.0)) or 0.0),
            reverse=True,
        )
        return [str(c["item_id"]) for c in ordered]


def variants(lab: Lab) -> dict:
    return {
        "bm25": lab.bm25,
        "dense": lab.dense,
        "fusion": lab.fusion,
        "rerank": lab.reranked,
        "window_flat_old": lambda q: lab.window(q, "flat", keep_order=False),
        "window_flat": lambda q: lab.window(q, "flat", keep_order=True),
        "window_graph": lambda q: lab.window(q, "graph", keep_order=True),
        "window_memory": lambda q: lab.window(q, "memory", keep_order=True),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="musique")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42, help="must match the benchmark CLI's seed")
    ap.add_argument("--depth", type=int, default=50)
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    path = DATASETS_DIR / args.dataset / "validation.jsonl"
    # The benchmark's own loader and seed. Reading the file in order instead is
    # the mistake this file was written to stop repeating.
    samples = load_public_qa(path, dataset=args.dataset, n=args.n, seed=args.seed)
    qs = [(s.sample_id, s.question, {t.strip().lower() for t in s.supporting_titles}) for s in samples]
    qs = [q for q in qs if q[2]]

    lab = Lab(args.dataset, args.depth)
    chosen = variants(lab)
    if args.variants:
        chosen = {k: v for k, v in chosen.items() if k in args.variants}

    print(f"dataset={args.dataset} seed={args.seed} n={len(qs)}/{args.n} depth={args.depth}")
    print(f"corpus={lab.retriever.version}")
    print(f"first qid={qs[0][0]}  (same seed => same questions as the benchmark CLI)\n")
    print(f"{'variant':18s} {'R@5':>6s} {'allsup@5':>9s} {'allsup@10':>10s} {'projF1@5':>9s} {'ms/q':>7s}")

    results = {}
    for name, fn in chosen.items():
        t0 = time.time()
        hits = tot = full5 = full10 = 0
        for _, question, gold in qs:
            got = fn(question)
            tot += len(gold)
            hits += len(gold & set(got[:5]))
            full5 += int(gold <= set(got[:5]))
            full10 += int(gold <= set(got[:10]))
        n = len(qs)
        a5 = full5 / n
        proj = a5 * F1_WITH_CHAIN + (1 - a5) * F1_WITHOUT_CHAIN
        results[name] = {
            "recall@5": hits / tot, "allsup@5": a5, "allsup@10": full10 / n,
            "projected_f1": proj, "ms_per_q": (time.time() - t0) / n * 1000,
        }
        print(
            f"{name:18s} {hits/tot:6.3f} {a5:9.3f} {full10/n:10.3f} {proj:9.3f} "
            f"{results[name]['ms_per_q']:7.0f}",
            flush=True,
        )

    if args.out:
        Path(args.out).write_text(json.dumps({
            "dataset": args.dataset, "seed": args.seed, "n": len(qs), "depth": args.depth,
            "corpus_version": lab.retriever.version, "qids": [q[0] for q in qs],
            "f1_conditionals": {"with_chain": F1_WITH_CHAIN, "without_chain": F1_WITHOUT_CHAIN},
            "results": results,
        }, indent=2))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
