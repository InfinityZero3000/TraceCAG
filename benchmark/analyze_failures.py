#!/usr/bin/env python3
"""Bucket a benchmark report's wrong answers by failure mode.

Aggregate EM says a run got worse; it never says which failure got worse. The
reader work is aimed at specific buckets (wrong_span, near_miss), so those have
to be visible per run or a regression in one hides behind a gain in another.

    python analyze_failures.py ../reports/benchmarks/<run>.json [--mode M] [--baseline B]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tracecag_bench.metrics.text import exact_match, normalize_answer, token_f1  # noqa: E402

BUCKETS = (
    "answer_not_in_context",
    "refused_unknown",
    "yesno_wrong",
    "near_miss_span",
    "wrong_span_in_context",
)


def _cold(report: dict, mode: str) -> list[dict]:
    return [
        o
        for o in report["observations"]
        if not o.get("is_warm") and o["mode"] == mode
    ]


def _context(obs: dict) -> str:
    return " ".join(
        f"{t.get('title', '')}. {t.get('text', '')}" for t in (obs.get("retrieval_trace") or [])
    )


def classify(obs: dict) -> tuple[str, float]:
    gold = tuple(g for g in (obs.get("gold_answers") or []) if g)
    answer = obs.get("answer") or ""
    if not gold:
        return "no_gold", 0.0
    f1 = token_f1(answer, gold)
    if exact_match(answer, gold):
        return "correct", f1

    ctx = normalize_answer(_context(obs))
    if not any(normalize_answer(g) in ctx for g in gold):
        return "answer_not_in_context", f1
    if normalize_answer(answer) == "unknown":
        return "refused_unknown", f1
    if normalize_answer(gold[0]) in {"yes", "no"}:
        return "yesno_wrong", f1
    if f1 >= 0.5:
        return "near_miss_span", f1
    return "wrong_span_in_context", f1


def summarize(report: dict, mode: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for obs in _cold(report, mode):
        bucket, _ = classify(obs)
        counts[bucket] = counts.get(bucket, 0) + 1
    return counts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("report")
    ap.add_argument("--mode", default="tracecag")
    ap.add_argument("--baseline", help="second report to diff against")
    ap.add_argument("--list", action="store_true", help="print every failing question")
    args = ap.parse_args()

    report = json.loads(Path(args.report).read_text())
    counts = summarize(report, args.mode)
    total = sum(counts.values())
    if not total:
        print(f"no cold observations for mode={args.mode}")
        return 1

    base = summarize(json.loads(Path(args.baseline).read_text()), args.mode) if args.baseline else None

    print(f"mode={args.mode}  n={total}")
    for bucket in ("correct",) + BUCKETS:
        now = counts.get(bucket, 0)
        line = f"  {bucket:24} {now:3}  ({100 * now / total:5.1f}%)"
        if base is not None:
            delta = now - base.get(bucket, 0)
            # A drop in a failure bucket is an improvement; a drop in `correct` is not.
            good = delta < 0 if bucket != "correct" else delta > 0
            if delta:
                line += f"   {delta:+d} {'✓' if good else '✗'}"
        print(line)

    if args.list:
        print()
        for obs in _cold(report, args.mode):
            bucket, f1 = classify(obs)
            if bucket == "correct":
                continue
            gold = (obs.get("gold_answers") or [""])[0]
            print(f"  {bucket:22} gold={str(gold)[:34]!r:38} ans={str(obs.get('answer'))[:38]!r} f1={f1:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
