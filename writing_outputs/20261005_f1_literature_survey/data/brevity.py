"""Offline ceiling of the brevity lever: no LLM calls.

Token-F1 punishes every token the prediction carries that the gold does not.
The error taxonomy put 13.6% of failures in over/under-specification, so the
question is how much F1 a perfect trimmer would recover -- measured, not
assumed. The trimmer here is an oracle (it may pick the best sub-span), so the
number is a ceiling, not a forecast.
"""
import json, re, statistics, sys
from collections import Counter

LOG = "hop_log_1791015215_500.jsonl"
ARTICLES = {"a", "an", "the"}


def norm(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return " ".join(s.split())


def f1(pred: str, gold: str) -> float:
    p, g = norm(pred).split(), norm(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    overlap = sum(common.values())
    if not overlap:
        return 0.0
    precision, recall = overlap / len(p), overlap / len(g)
    return 2 * precision * recall / (precision + recall)


def best(pred: str, golds: list[str]) -> float:
    return max((f1(pred, g) for g in golds), default=0.0)


def best_span(pred: str, golds: list[str]) -> tuple[float, str]:
    """Oracle trim: best contiguous word span of the prediction."""
    words = pred.split()
    scored = [(best(" ".join(words[i:j]), golds), " ".join(words[i:j]))
              for i in range(len(words)) for j in range(i + 1, min(i + 13, len(words)) + 1)]
    return max(scored, default=(0.0, pred))


rows = [json.loads(l) for l in open(LOG)]
rows = [r for r in rows if r.get("final")]

base, trimmed, lens = [], [], []
gain_rows = []
for r in rows:
    golds = [r["gold"]] + list(r.get("gold_aliases") or [])
    b = best(r["final"], golds)
    t, span = best_span(r["final"], golds)
    base.append(b)
    trimmed.append(t)
    lens.append((len(r["final"].split()), len(r["gold"].split())))
    if t - b > 0.01:
        gain_rows.append((round(t - b, 3), r["final"][:70], r["gold"][:40], span[:40]))

print(f"n = {len(rows)}")
print(f"F1 as generated      = {statistics.mean(base):.4f}")
print(f"F1 after oracle trim = {statistics.mean(trimmed):.4f}   (ceiling)")
print(f"headroom             = {statistics.mean(trimmed) - statistics.mean(base):+.4f}")
print(f"questions improved   = {len(gain_rows)} ({len(gain_rows)/len(rows):.1%})")

longer = sum(p > g for p, g in lens)
print(f"\npred longer than gold: {longer} ({longer/len(rows):.1%})")
print(f"mean pred words = {statistics.mean(p for p, _ in lens):.2f}, "
      f"mean gold words = {statistics.mean(g for _, g in lens):.2f}")

print("\ntop 12 recoverable:")
for d, pred, gold, span in sorted(gain_rows, reverse=True)[:12]:
    print(f"  +{d:.3f}  pred={pred!r}\n          gold={gold!r}  best_span={span!r}")

assert 0.0 <= statistics.mean(base) <= 1.0 and statistics.mean(trimmed) >= statistics.mean(base)
