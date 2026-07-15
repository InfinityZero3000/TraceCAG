"""Version-aware lexical cache with fail-closed state filters."""
from typing import Dict
from .lexical_overlap_cache import THRESHOLD, token_overlap

MANDATORY_VERSION_FIELDS = ("profile_epoch", "policy_version", "kg_version")
OPTIONAL_VERSION_FIELDS = ("source_version", "evidence_hash", "relation_path")


def run_version_aware_cache(req, cache: Dict, threshold: float = THRESHOLD) -> Dict:
    candidates = []
    for key, entry in cache.items():
        base = entry["base"]
        declared = set(entry["artifact"].admissibility_certificate.get("required_dimensions", ()))
        fields = (*MANDATORY_VERSION_FIELDS, *(field for field in OPTIONAL_VERSION_FIELDS if field in declared))
        if any(not getattr(req, field, None) or not base.get(field) or
               getattr(req, field) != base.get(field) for field in fields):
            continue
        candidates.append((token_overlap(req.query, key), entry["artifact"]))
    score, artifact = max(candidates, default=(0.0, None), key=lambda item: item[0])
    accepted = artifact is not None and score >= threshold
    return {"route": "L1_reuse" if accepted else "L2", "accepted": accepted,
            "risk": 1.0-score if accepted else 1.0,
            "latency_ms": 6.0 if accepted else 2500.0,
            "latency_type": "simulated_route_cost",
            "pcc_reasons": [] if accepted else ["version_filter_or_similarity_failed"],
            "output": artifact.response_template if accepted else None}
