"""Paired bootstrap over per-question F1.

Label discipline: boot(better_candidate, baseline) computes and prints
`better_candidate - baseline`. An earlier version of this script computed
a - b while printing "b vs a", which reports the opposite sign. Do not
reorder these arguments without changing the label.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path("/Users/nguyenhuuthang/Documents/RepoGitHub/LexiLingo/ai-service/model-development")
sys.path.insert(0, str(ROOT))
# The benchmark's own metric, not a re-implementation: a second definition of
# F1 would drift from the one the report's summaries were computed with.
from benchmark.tracecag_bench.metrics.text import token_f1  # noqa: E402

RESAMPLES = 10_000
random.seed(20261007)


def per_question(report: Path) -> dict[str, dict[str, float]]:
    """mode -> {qid: f1}. The observation's sample_id is already bare -- the
    `tracecag:0:` prefix only appears in the progress log lines."""
    doc = json.loads(report.read_text())
    out: dict[str, dict[str, float]] = {}
    for obs in doc["observations"]:
        if obs.get("error"):
            continue
        qid = obs["sample_id"]
        golds = tuple(str(g) for g in (obs.get("gold_answers") or []))
        out.setdefault(obs["mode"], {})[qid] = token_f1(str(obs.get("answer") or ""), golds)
    return out


def boot(better: dict[str, float], base: dict[str, float], label: str) -> None:
    qids = sorted(set(better) & set(base))
    diffs = [better[q] - base[q] for q in qids]
    point = sum(diffs) / len(diffs)
    draws = sorted(
        sum(random.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(RESAMPLES)
    )
    lo, hi = draws[int(0.025 * RESAMPLES)], draws[int(0.975 * RESAMPLES) - 1]
    # Two-sided p by the fraction of resamples on the other side of zero.
    tail = min(sum(d <= 0 for d in draws), sum(d >= 0 for d in draws)) / RESAMPLES
    p = min(1.0, 2 * tail)
    w = sum(d > 0 for d in diffs)
    l = sum(d < 0 for d in diffs)
    verdict = "SIGNIFICANT" if lo > 0 or hi < 0 else "not significant"
    print(
        f"  {label:44s} = {point:+.4f}  CI[{lo:+.4f},{hi:+.4f}]  p={p:.4f}  "
        f"w/l={w}/{l}  n={len(qids)}  {verdict}"
    )


def main() -> None:
    new = Path(sys.argv[1])
    old = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    cur = per_question(new)
    print(f"=== within-run, {new.name} ===")
    for mode, f1 in sorted(cur.items()):
        print(f"  {mode:18s} mean F1 = {sum(f1.values())/len(f1):.4f}  (n={len(f1)})")

    print("\nAttributable (exactly one declared field differs):")
    for cand, base in [
        ("cag_longcontext", "rag_topk"),
        ("memory_ranker", "rag_topk"),
        ("tracecag", "rag_topk"),
    ]:
        if cand in cur and base in cur:
            boot(cur[cand], cur[base], f"{cand} - {base}")

    if old and old.exists():
        prev = per_question(old)
        print(f"\n=== rerank effect: {new.name} vs {old.name} (same qids, same arms) ===")
        print("One field differs: the shared retriever's cross-encoder stage.")
        for mode in sorted(set(cur) & set(prev)):
            boot(cur[mode], prev[mode], f"{mode}: rerank on - off")


if __name__ == "__main__":
    main()
