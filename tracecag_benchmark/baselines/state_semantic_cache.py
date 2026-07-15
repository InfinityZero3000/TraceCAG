"""Baseline: state-aware semantic cache — semantic similarity + hard state filters.

Filters require same intent, level, profile_epoch, answer_target, policy_version.
This approximates ContextCache-style matching but without graph scoping.
"""
from typing import Dict
from .lexical_overlap_cache import token_overlap as _token_overlap, THRESHOLD


def run_state_semantic_cache(req, cache: Dict, threshold: float = THRESHOLD) -> Dict:
    best_score = 0.0
    best_artifact = None

    for key, entry in cache.items():
        base = entry["base"]

        if req.intent != base.get("intent", ""):
            continue
        if req.level != base.get("level", ""):
            continue
        if req.profile_epoch != base.get("profile_epoch", "profile_v1"):
            continue
        if req.answer_target != base.get("answer_target", ""):
            continue
        if req.policy_version != base.get("policy_version", "policy_v1"):
            continue

        score = _token_overlap(req.query, key)
        if score > best_score:
            best_score = score
            best_artifact = entry["artifact"]

    if best_artifact and best_score >= threshold:
        return {
            "route": "L1_reuse",
            "accepted": True,
            "risk": 1.0 - best_score,
            "latency_ms": 6.0,
            "pcc_reasons": [],
            "output": best_artifact.response_template,
        }
    return {
        "route": "L2",
        "accepted": False,
        "risk": 1.0,
        "latency_ms": 2500.0,
        "pcc_reasons": ["state_filter_or_similarity_failed"],
        "output": None,
    }
