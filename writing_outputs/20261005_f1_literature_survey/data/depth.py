"""How deep should the cross-encoder shortlist be?

RERANK_DEPTH=50 was the sweep's value, not a measured optimum. A deeper
shortlist can only help recall if the fusion ranked a gold passage below 50,
and costs linear cross-encoder time, so the question is where it stops paying.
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
from sweep import Arms, DATA, CACHE  # noqa: E402

N_Q = int(sys.argv[1]) if len(sys.argv) > 1 else 200
DEPTHS = [25, 50, 100, 200]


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
    print(f"{len(qs)} questions", flush=True)

    # The fused ranking is identical for every depth, so compute it once: a
    # per-depth re-fusion would also re-measure the fusion's own variance.
    fused = [a.hybrid_rank(q, max(DEPTHS)) for q, _ in qs]

    # Ceiling: what fraction of questions have the whole chain anywhere in the
    # shortlist. The reranker cannot beat this however good it is.
    for d in DEPTHS:
        avail = sum(int(g <= set(f[:d])) for f, (_, g) in zip(fused, qs)) / len(qs)
        print(f"  depth {d:3d}  all-support available in shortlist = {avail:.3f}", flush=True)

    for d in DEPTHS:
        t0 = time.time()
        full5 = full10 = hits5 = tot = 0
        for f, (q, gold) in zip(fused, qs):
            ranked = a.rerank(q, f[:d])
            tot += len(gold)
            hits5 += len(gold & set(ranked[:5]))
            full5 += int(gold <= set(ranked[:5]))
            full10 += int(gold <= set(ranked[:10]))
        n = len(qs)
        print(
            f"depth {d:3d}  R@5={hits5/tot:.3f}  allsup@5={full5/n:.3f}  "
            f"allsup@10={full10/n:.3f}  {(time.time()-t0)/n*1000:.0f}ms/q",
            flush=True,
        )


if __name__ == "__main__":
    main()
