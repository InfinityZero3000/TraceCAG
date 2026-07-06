"""Baseline: exact cache only — normalized text key match."""
from typing import Dict
from tracecag.normalize import normalize_text


def run_exact_cache(req, cache: Dict) -> Dict:
    key = normalize_text(req.query)
    hit = cache.get(key)
    if hit:
        return {
            "route": "L0",
            "accepted": True,
            "risk": 0.0,
            "latency_ms": 0.5,
            "pcc_reasons": [],
            "output": hit["artifact"].response_template,
        }
    return {
        "route": "L2",
        "accepted": False,
        "risk": 1.0,
        "latency_ms": 2500.0,
        "pcc_reasons": ["no_exact_match"],
        "output": None,
    }
