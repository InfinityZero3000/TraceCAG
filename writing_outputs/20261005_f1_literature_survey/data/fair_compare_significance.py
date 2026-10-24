"""Paired bootstrap over fair_compare arms.

The unit of resampling is the question, because every arm answers the same
questions; an unpaired test would throw away that pairing and widen the
intervals for nothing.
"""
import json, random, re, statistics, sys
from collections import Counter, defaultdict

REPORT = sys.argv[1] if len(sys.argv) > 1 else "fair100.json"


def norm(s: str) -> str:
    s = re.sub(r"\b(a|an|the)\b", " ", str(s).lower())
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s).split())


def f1(pred: str, gold: str) -> float:
    p, g = norm(pred).split(), norm(gold).split()
    if not p or not g:
        return float(p == g)
    o = sum((Counter(p) & Counter(g)).values())
    if not o:
        return 0.0
    pr, rc = o / len(p), o / len(g)
    return 2 * pr * rc / (pr + rc)


d = json.load(open(REPORT))
per = defaultdict(dict)
for o in d["observations"]:
    golds = o.get("gold_answers") or []
    per[o["sample_id"]][o["mode"]] = max((f1(o.get("answer") or "", g) for g in golds), default=0.0)

arms = list(d["summaries"].keys())
shared = [s for s, m in per.items() if all(a in m for a in arms)]


def boot(better_candidate: str, baseline: str, B: int = 10000) -> None:
    """Reports `better_candidate` MINUS `baseline`, so a positive delta means
    the candidate won. Getting this order backwards in the printout is an easy
    way to report the opposite of the result."""
    diffs = [per[s][better_candidate] - per[s][baseline] for s in shared]
    obs = statistics.mean(diffs)
    rng = random.Random(42)
    means = sorted(statistics.mean([diffs[rng.randrange(len(diffs))] for _ in diffs]) for _ in range(B))
    lo, hi = means[int(0.025 * B)], means[int(0.975 * B)]
    wins = sum(x > 0.001 for x in diffs)
    losses = sum(x < -0.001 for x in diffs)
    verdict = "SIGNIFICANT" if (lo > 0 or hi < 0) else "not significant"
    print(f"  {better_candidate:16s} - {baseline:16s} = {obs:+.4f}  "
          f"CI[{lo:+.4f},{hi:+.4f}]  w/l={wins}/{losses}  {verdict}")


print(f"n={len(shared)} paired questions, {B if (B:=10000) else 0:,} resamples\n")
print("Attributable (one field differs):")
boot("cag_longcontext", "rag_topk")
boot("memory_ranker", "rag_topk")
boot("tracecag", "rag_topk")
print("\nNot attributable (several fields differ) -- context only:")
boot("tracecag", "cag_longcontext")
boot("memory_ranker", "cag_longcontext")
assert len(shared) > 50
