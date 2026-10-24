"""Retriever sweep: which configuration gets the full support chain into the window?

No provider quota is spent here. all_support@5 is the metric that matters --
F1 cannot exceed what the reader can see, and the n=100 fair_compare run
measured it at 0.17-0.23 for every arm, which is why no arm beat another.

Every configuration below reuses the SAME BM25 + dense index, so a difference
between rows is the fusion/rerank step, not a different corpus.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path("/Users/nguyenhuuthang/Documents/RepoGitHub/LexiLingo/ai-service/model-development")
sys.path.insert(0, str(ROOT))
# `benchmark/tracecag_bench/datasets/` shadows HuggingFace `datasets`.
sys.path = [p for p in sys.path if not p.endswith("tracecag_bench")]

from benchmark.tracecag_bench.corpus import RRF_K, HybridRetriever, build_corpus, _tokenize  # noqa: E402

DATA = ROOT / "datasets/benchmarks/musique/validation.jsonl"
CACHE = ROOT / ".cache/bench_embed"
N_Q = int(sys.argv[1]) if len(sys.argv) > 1 else 200


def rrf_merge(rank_lists: list[list[str]], weights: list[float] | None = None) -> list[str]:
    weights = weights or [1.0] * len(rank_lists)
    acc: dict[str, float] = {}
    for w, lst in zip(weights, rank_lists):
        for rank, pid in enumerate(lst):
            acc[pid] = acc.get(pid, 0.0) + w / (RRF_K + rank + 1)
    return [pid for pid, _ in sorted(acc.items(), key=lambda kv: kv[1], reverse=True)]


class Arms:
    def __init__(self, r: HybridRetriever) -> None:
        self.r = r
        self._ce = None

    # --- single-arm rank lists, computed once per question -----------------
    def bm25_rank(self, query: str, depth: int) -> list[str]:
        scores = self.r._bm25.get_scores(_tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:depth]
        return [self.r.passages[i].item_id for i in order]

    def dense_rank(self, query: str, depth: int) -> list[str]:
        import numpy as np

        q = self.r._dense.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
        sims = self.r._embeddings @ q
        return [self.r.passages[int(i)].item_id for i in np.argsort(-sims)[:depth]]

    def hybrid_rank(self, query: str, depth: int) -> list[str]:
        return rrf_merge([self.bm25_rank(query, depth), self.dense_rank(query, depth)])

    # --- second hop: the bridge entity is in the hop-1 passage, not the question
    def twohop_rank(self, query: str, depth: int, seeds: int = 3) -> list[str]:
        first = self.hybrid_rank(query, depth)
        lists = [first]
        for pid in first[:seeds]:
            p = self.r._by_id[pid]
            # The follow-up query carries the seed's own content, which is where
            # MuSiQue hides the entity the second supporting passage is about.
            lists.append(self.hybrid_rank(f"{query} {p.title}. {p.text[:400]}", depth))
        # Round 1 outranks its own expansions: an expansion that disagrees with
        # the question should not displace a passage the question itself found.
        return rrf_merge(lists, [2.0] + [1.0] * (len(lists) - 1))

    # --- cross-encoder rerank over a shortlist -----------------------------
    def ce(self):
        if self._ce is None:
            from sentence_transformers import CrossEncoder

            self._ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="mps", max_length=384)
        return self._ce

    def rerank(self, query: str, pids: list[str]) -> list[str]:
        pairs = [[query, f"{self.r._by_id[p].title}. {self.r._by_id[p].text[:1200]}"] for p in pids]
        scores = self.ce().predict(pairs, batch_size=64, show_progress_bar=False)
        return [p for _, p in sorted(zip(scores, pids), key=lambda kv: kv[0], reverse=True)]


def main() -> None:
    passages = build_corpus(DATA)
    r = HybridRetriever(passages, cache_dir=CACHE)
    assert r.dense_enabled, "dense arm off -- the sweep would compare BM25 against itself"
    print(f"corpus {len(passages)} passages, dense on", flush=True)

    rows = [json.loads(l) for l in DATA.read_text().splitlines() if l.strip()]
    qs = []
    for row in rows:
        gold = {t.strip().lower() for t in (row.get("metadata") or {}).get("supporting_titles") or []}
        if gold:
            qs.append((row["text"], gold))
        if len(qs) >= N_Q:
            break
    print(f"{len(qs)} questions with gold titles", flush=True)

    a = Arms(r)
    configs = {
        "bm25":            lambda q: a.bm25_rank(q, 50),
        "dense":           lambda q: a.dense_rank(q, 50),
        "hybrid":          lambda q: a.hybrid_rank(q, 50),
        "hybrid+ce":       lambda q: a.rerank(q, a.hybrid_rank(q, 50)[:50]),
        "2hop":            lambda q: a.twohop_rank(q, 50),
        "2hop+ce":         lambda q: a.rerank(q, a.twohop_rank(q, 50)[:50]),
    }

    out = {}
    for name, fn in configs.items():
        t0 = time.time()
        agg = {k: 0 for k in (1, 5, 10, 20)}
        full = {k: 0 for k in (5, 10, 20)}
        tot_gold = 0
        for query, gold in qs:
            ranked = fn(query)
            tot_gold += len(gold)
            for k in agg:
                agg[k] += len(gold & set(ranked[:k]))
            for k in full:
                full[k] += int(gold <= set(ranked[:k]))
        n = len(qs)
        res = {
            **{f"recall@{k}": agg[k] / tot_gold for k in agg},
            **{f"allsup@{k}": full[k] / n for k in full},
            "sec_per_q": (time.time() - t0) / n,
        }
        out[name] = res
        print(
            f"{name:12s} R@5={res['recall@5']:.3f} R@10={res['recall@10']:.3f} "
            f"allsup@5={res['allsup@5']:.3f} allsup@10={res['allsup@10']:.3f} "
            f"allsup@20={res['allsup@20']:.3f}  {res['sec_per_q']*1000:.0f}ms/q",
            flush=True,
        )

    Path(__file__).with_name("sweep_results.json").write_text(json.dumps({"n": len(qs), "configs": out}, indent=2))
    base = out["hybrid"]["allsup@5"]
    best = max(out.items(), key=lambda kv: kv[1]["allsup@5"])
    print(f"\nbaseline hybrid allsup@5={base:.3f} -> best {best[0]} {best[1]['allsup@5']:.3f}")


if __name__ == "__main__":
    main()
