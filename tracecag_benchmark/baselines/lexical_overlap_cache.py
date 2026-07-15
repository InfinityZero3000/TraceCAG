"""Lexical-overlap cache baseline (Jaccard token similarity)."""
from typing import Dict

from tracecag.normalize import normalize_text

THRESHOLD = 0.80


def token_overlap(a: str, b: str) -> float:
    left = set(normalize_text(a).split())
    right = set(normalize_text(b).split())
    if not left and not right:
        return 1.0
    return len(left & right) / max(len(left | right), 1)


def run_lexical_overlap_cache(req, cache: Dict, threshold: float = THRESHOLD) -> Dict:
    score, artifact = max(
        ((token_overlap(req.query, key), entry["artifact"]) for key, entry in cache.items()),
        default=(0.0, None),
        key=lambda item: item[0],
    )
    accepted = artifact is not None and score >= threshold
    return {
        "route": "L1_reuse" if accepted else "L2",
        "accepted": accepted,
        "risk": 1.0 - score if accepted else 1.0,
        "latency_ms": 5.0 if accepted else 2500.0,
        "latency_type": "simulated_route_cost",
        "pcc_reasons": [] if accepted else ["similarity_below_threshold"],
        "output": artifact.response_template if accepted else None,
    }
