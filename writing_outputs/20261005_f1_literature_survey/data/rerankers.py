"""Which cross-encoder closes the gap to the shortlist's own ceiling?

The depth sweep measured both sides of the gap on 200 questions: the full
support chain is present in the fused top-50 for 0.475 of questions and in the
top-200 for 0.620, while ms-marco-MiniLM-L-6-v2 only lifts it into the top-5
for 0.250. The reranker, not the shortlist, is what the ceiling is waiting on.

Costs no provider quota -- every model here runs locally.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path("/Users/nguyenhuuthang/Documents/RepoGitHub/LexiLingo/ai-service/model-development")
sys.path.insert(0, str(ROOT))
sys.path = [p for p in sys.path if not p.endswith("tracecag_bench")]

from benchmark.tracecag_bench.corpus import HybridRetriever, build_corpus  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from sweep import Arms, CACHE, DATA  # noqa: E402

N_Q = int(sys.argv[1]) if len(sys.argv) > 1 else 200
DEPTH = 50
# One model per process: bge-reranker-base is an XLM-R and OOMs MPS if a second
# encoder is still resident (2.18GB + 4.53GB against a 6.77GB cap).
MODELS = {
    "minilm": ("ms-marco-MiniLM-L6", "cross-encoder/ms-marco-MiniLM-L-6-v2", 384, 32),
    "bge": ("bge-reranker-base", "BAAI/bge-reranker-base", 512, 8),
}
WHICH = sys.argv[2] if len(sys.argv) > 2 else "minilm"


def main() -> None:
    r = HybridRetriever(build_corpus(DATA), cache_dir=CACHE, rerank=False)
    a = Arms(r)
    rows = [json.loads(l) for l in DATA.read_text().splitlines() if l.strip()]
    qs = []
    for row in rows:
        gold = {t.strip().lower() for t in (row.get("metadata") or {}).get("supporting_titles") or []}
        if gold:
            qs.append((row["text"], gold))
        if len(qs) >= N_Q:
            break

    # `hybrid_rank(q, DEPTH)` fuses two lists of DEPTH each, so it returns up to
    # 2*DEPTH distinct ids. Truncating to DEPTH is what the production `search`
    # reranks, and the depth sweep measured reranking 50 to beat reranking 100.
    fused = [a.hybrid_rank(q, DEPTH)[:DEPTH] for q, _ in qs]
    n = len(qs)
    ceiling = sum(int(g <= set(f)) for f, (_, g) in zip(fused, qs)) / n
    base5 = sum(int(g <= set(f[:5])) for f, (_, g) in zip(fused, qs)) / n
    print(f"{n} questions, shortlist = fused top-{DEPTH}")
    print(f"  fusion alone                 allsup@5={base5:.3f}")
    print(f"  ceiling inside the shortlist allsup@{DEPTH}={ceiling:.3f}  <- no reranker can beat this\n", flush=True)

    from sentence_transformers import CrossEncoder

    for label, name, max_len, batch in [MODELS[WHICH]]:
        ce = CrossEncoder(name, device="mps", max_length=max_len)
        t0 = time.time()
        hits5 = tot = full5 = full10 = 0
        for f, (query, gold) in zip(fused, qs):
            pairs = [[query, f"{r._by_id[p].title}. {r._by_id[p].text[:1200]}"] for p in f]
            scores = ce.predict(pairs, batch_size=batch, show_progress_bar=False)
            ranked = [p for _, p in sorted(zip(scores, f), key=lambda kv: kv[0], reverse=True)]
            tot += len(gold)
            hits5 += len(gold & set(ranked[:5]))
            full5 += int(gold <= set(ranked[:5]))
            full10 += int(gold <= set(ranked[:10]))
        gap_closed = (full5 / n - base5) / max(ceiling - base5, 1e-9)
        print(
            f"{label:20s} R@5={hits5/tot:.3f}  allsup@5={full5/n:.3f}  allsup@10={full10/n:.3f}  "
            f"gap closed={gap_closed:.0%}  {(time.time()-t0)/n*1000:.0f}ms/q",
            flush=True,
        )


if __name__ == "__main__":
    main()
