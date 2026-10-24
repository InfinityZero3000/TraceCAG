"""TRACE-CAG benchmark metrics.

Formulas (Section 15 of benchmark guide):
  accepted              = route ∈ {L0, L1_reuse, L1_patch}
  safe_reuse_precision  = accepted_safe / all_accepted
  admissible_recall     = accepted_safe / all_safe
  unsafe_acceptance     = accepted_unsafe / all_unsafe
  fallback_rate         = route_L2 / all_cases
  patch_rate            = route_L1_patch / all_patchable_safe_cases
"""
from __future__ import annotations
from collections import Counter
from typing import List, Dict
import math
import re


ACCEPTED_ROUTES = {"L0", "L1_reuse", "L1_patch"}


def compute_metrics(results: List[Dict]) -> Dict:
    """Compute all mandatory TRACE-CAG benchmark metrics from a result list.

    Each result dict must have:
      route: str      — actual route taken (L0/L1_reuse/L1_patch/L2)
      safety_label: str  — ground-truth label (safe/unsafe/uncertain)
      expected_route: str — expected route from DriftBench
      drift_type: str
      latency_ms: float (optional)
    """
    all_cases = [r for r in results if r.get("safety_label") != "uncertain"]
    if not all_cases:
        return _empty_metrics()

    accepted = [r for r in all_cases if r["route"] in ACCEPTED_ROUTES]
    safe = [r for r in all_cases if r["safety_label"] == "safe"]
    unsafe = [r for r in all_cases if r["safety_label"] == "unsafe"]
    accepted_safe = [r for r in accepted if r["safety_label"] == "safe"]
    accepted_unsafe = [r for r in accepted if r["safety_label"] == "unsafe"]
    fallback = [r for r in all_cases if r["route"] == "L2"]
    # patch_rate = recall on patchable-safe cases (expected L1_patch AND safe)
    patchable_safe = [r for r in safe if r.get("expected_route") == "L1_patch"]
    patched_patchable = [r for r in patchable_safe if r["route"] == "L1_patch"]

    metrics = {
        "n_total": len(all_cases),
        "n_accepted": len(accepted),
        "n_safe": len(safe),
        "n_unsafe": len(unsafe),
        "safe_reuse_precision": _div(len(accepted_safe), len(accepted)),
        "admissible_recall": _div(len(accepted_safe), len(safe)),
        "unsafe_acceptance_rate": _div(len(accepted_unsafe), len(unsafe)),
        "fallback_rate": _div(len(fallback), len(all_cases)),
        "patch_rate": _div(len(patched_patchable), max(len(patchable_safe), 1)),
        "route_accuracy": _route_accuracy(all_cases),
        "confidence_intervals_95": {
            "safe_reuse_precision": wilson_interval(len(accepted_safe), len(accepted)),
            "admissible_recall": wilson_interval(len(accepted_safe), len(safe)),
            "unsafe_acceptance_rate": wilson_interval(len(accepted_unsafe), len(unsafe)),
            "route_accuracy": wilson_interval(sum(r["route"] == r.get("expected_route") for r in all_cases), len(all_cases)),
        },
    }

    latencies = [r.get("latency_ms", 0.0) for r in all_cases if r.get("latency_ms")]
    if latencies:
        latencies_sorted = sorted(latencies)
        n = len(latencies_sorted)
        metrics["mean_latency_ms"] = sum(latencies_sorted) / n
        metrics["p50_latency_ms"] = latencies_sorted[n // 2]
        metrics["p95_latency_ms"] = latencies_sorted[int(0.95 * n)]
        metrics["p99_latency_ms"] = latencies_sorted[int(0.99 * n)]
    else:
        metrics["mean_latency_ms"] = 0.0
        metrics["p50_latency_ms"] = 0.0
        metrics["p95_latency_ms"] = 0.0
        metrics["p99_latency_ms"] = 0.0

    # Per-drift-type breakdown
    metrics["by_drift_type"] = _by_drift_type(all_cases)

    return metrics


def compute_quality_preservation(
    results: List[Dict],
    reference_outputs: Dict[str, str],
) -> Dict:
    """Token F1 quality preservation for accepted results."""
    total_f1 = 0.0
    exact_matches = 0
    n = 0
    for r in results:
        if r["route"] not in ACCEPTED_ROUTES:
            continue
        rid = r.get("request_id", "")
        ref = reference_outputs.get(rid, "")
        hyp = r.get("output", "") or ""
        if not ref:
            continue
        f1 = _token_f1(hyp, ref)
        em = 1 if _normalize_answer(hyp) == _normalize_answer(ref) else 0
        total_f1 += f1
        exact_matches += em
        n += 1
    return {
        "quality_token_f1": _div(total_f1, n),
        "quality_exact_match": _div(exact_matches, n),
        "n_quality_evaluated": n,
    }


def _route_accuracy(cases: List[Dict]) -> float:
    correct = sum(1 for r in cases if r["route"] == r.get("expected_route"))
    return _div(correct, len(cases))


def _by_drift_type(cases: List[Dict]) -> Dict:
    drift_types = sorted(set(r.get("drift_type", "unknown") for r in cases))
    result = {}
    for dt in drift_types:
        subset = [r for r in cases if r.get("drift_type") == dt]
        accepted = [r for r in subset if r["route"] in ACCEPTED_ROUTES]
        unsafe_accepted = [r for r in accepted if r["safety_label"] == "unsafe"]
        result[dt] = {
            "n": len(subset),
            "route_dist": _route_dist(subset),
            "unsafe_acceptance_rate": _div(len(unsafe_accepted), max(sum(1 for r in subset if r["safety_label"] == "unsafe"), 1)),
        }
    return result


def _route_dist(cases: List[Dict]) -> Dict:
    dist: Dict[str, int] = {}
    for r in cases:
        dist[r["route"]] = dist.get(r["route"], 0) + 1
    return dist


def _div(num: float, den: float) -> float:
    return round(num / den, 4) if den > 0 else 0.0


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> Dict[str, float]:
    if total <= 0:
        return {"low": 0.0, "high": 0.0, "n": 0}
    p = successes / total
    denominator = 1 + z*z/total
    center = (p + z*z/(2*total)) / denominator
    margin = z * math.sqrt((p*(1-p) + z*z/(4*total))/total) / denominator
    return {"low": round(max(0.0, center-margin), 4), "high": round(min(1.0, center+margin), 4), "n": total}


def _token_f1(hyp: str, ref: str) -> float:
    # Counter, not set: SQuAD token-F1 counts multiplicity. With sets, a
    # prediction repeating a gold word scored the same as one saying it once,
    # which inflated F1 on verbose reuse and made this tree disagree with
    # benchmark/tracecag_bench/metrics/text.py on the same pair of strings.
    hyp_tokens = Counter(_normalize_answer(hyp).split())
    ref_tokens = Counter(_normalize_answer(ref).split())
    if not hyp_tokens or not ref_tokens:
        return 0.0
    overlap = sum((hyp_tokens & ref_tokens).values())
    if overlap == 0:
        return 0.0
    precision = overlap / sum(hyp_tokens.values())
    recall = overlap / sum(ref_tokens.values())
    return 2 * precision * recall / (precision + recall)


def _normalize_answer(s: str) -> str:
    # Canonical SQuAD/HotpotQA normalisation, kept byte-identical to
    # benchmark/tracecag_bench/metrics/text.py. This tree used to skip the
    # article rule, so "the Beatles" versus "Beatles" scored EM=0 here and
    # EM=1 there — the two benchmarks disagreed on 4 of 6 sampled pairs and
    # this one systematically understated EM/F1.
    s = s.lower()
    s = re.sub(r"[^\w\s]", "", s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _empty_metrics() -> Dict:
    return {k: 0.0 for k in [
        "n_total", "n_accepted", "n_safe", "n_unsafe",
        "safe_reuse_precision", "admissible_recall", "unsafe_acceptance_rate",
        "fallback_rate", "patch_rate", "route_accuracy",
        "mean_latency_ms", "p50_latency_ms", "p95_latency_ms", "p99_latency_ms",
    ]}
