"""Cheap fingerprinting F_cheap(x) — Tier-0 deterministic extraction."""
from typing import Dict
from .schema import RequestState


def cheap_fingerprint(x: RequestState) -> Dict:
    return {
        "intent": x.intent,
        "level": x.level,
        "concepts": sorted(x.concepts),
        "graph_neighborhood": x.graph_neighborhood,
        "profile_epoch": x.profile_epoch,
        "policy_version": x.policy_version,
        "kg_version": x.kg_version,
        "answer_target": x.answer_target,
        "relation_path": x.relation_path,
        "evidence_hash": x.evidence_hash,
    }


def l1_bucket_key(fp: Dict) -> str:
    """Graph-local bucket key — groups semantically compatible requests."""
    return "::".join([
        fp["intent"],
        fp["level"],
        fp["graph_neighborhood"],
        fp["profile_epoch"],
        fp["policy_version"],
        fp["kg_version"],
    ])
