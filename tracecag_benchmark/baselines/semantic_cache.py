"""Baseline: semantic cache — embedding cosine similarity threshold.

Uses lightweight TF-IDF token overlap as embedding proxy (no GPU required).
For paper: replace with sentence-transformers/all-MiniLM-L6-v2 embeddings.
"""
from typing import Dict
from tracecag.normalize import normalize_text

THRESHOLD = 0.80


def _token_overlap(a: str, b: str) -> float:
    """Jaccard similarity between token sets (TF-IDF proxy)."""
    ta = set(normalize_text(a).split())
    tb = set(normalize_text(b).split())
    if not ta and not tb:
        return 1.0
    return len(ta & tb) / max(len(ta | tb), 1)


def run_semantic_cache(req, cache: Dict, threshold: float = THRESHOLD) -> Dict:
    best_score = 0.0
    best_artifact = None

    for key, entry in cache.items():
        score = _token_overlap(req.query, key)
        if score > best_score:
            best_score = score
            best_artifact = entry["artifact"]

    if best_artifact and best_score >= threshold:
        return {
            "route": "L1_reuse",
            "accepted": True,
            "risk": 1.0 - best_score,
            "latency_ms": 5.0,
            "pcc_reasons": [],
            "output": best_artifact.response_template,
        }
    return {
        "route": "L2",
        "accepted": False,
        "risk": 1.0,
        "latency_ms": 2500.0,
        "pcc_reasons": ["similarity_below_threshold"],
        "output": None,
    }
