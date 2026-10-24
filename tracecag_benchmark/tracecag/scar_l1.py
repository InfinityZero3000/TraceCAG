"""Benchmark adapter for the canonical production SCAR score."""

import hashlib

from api.services.trace_cag.l1_state_cache import L1Candidate, L1Request, decide_l1_reuse

from .schema import Artifact, RequestState


def _epoch(value: object) -> int:
    return int.from_bytes(hashlib.sha256(str(value).encode()).digest()[:4], "big")


def _signatures(x: RequestState, artifact: Artifact) -> tuple[L1Request, L1Candidate]:
    fp = artifact.admissibility_certificate or artifact.fingerprint
    relation = {str(x.relation_path)} if x.relation_path else set()
    candidate_relation = {str(fp.get("relation_path"))} if fp.get("relation_path") else set()
    common = dict(level=x.level, session_turn=0, answer_target=x.answer_target)
    request = L1Request(
        query_norm=x.query.strip().lower(), intent=x.intent, profile_epoch=_epoch(x.profile_epoch),
        concepts=set(x.concepts), relation_hints=relation, evidence_hash=str(x.evidence_hash or ""),
        policy_version=x.policy_version, kg_version=x.kg_version,
        source_version=x.source_version, freshness_class=x.freshness_class, **common,
    )
    candidate = L1Candidate(
        cache_key=artifact.artifact_id, query_norm=str(fp.get("query_norm") or x.query).strip().lower(),
        intent=str(fp.get("intent") or ""), level=str(fp.get("level") or x.level),
        profile_epoch=_epoch(fp.get("profile_epoch")), session_turn=0,
        concepts={str(item) for item in fp.get("concepts", [])},
        answer_target=str(fp.get("answer_target") or ""), relation_hints=candidate_relation,
        evidence_hash=str(fp.get("evidence_hash") or ""),
        policy_version=str(fp.get("policy_version") or ""), kg_version=str(fp.get("kg_version") or ""),
        source_version=str(fp.get("source_version") or ""),
        freshness_class=str(fp.get("freshness_class") or ""),
        created_at=artifact.created_at, ttl=3600,
    )
    return request, candidate


def compute_risk(x: RequestState, artifact: Artifact) -> float:
    request, candidate = _signatures(x, artifact)
    return decide_l1_reuse(request, candidate, now=artifact.created_at).risk


def scar_decide(
    x: RequestState,
    artifact: Artifact,
    tau_reuse: float,
    tau_patch: float,
    patch_ok: bool,
) -> str:
    risk = compute_risk(x, artifact)
    if risk <= tau_reuse:
        return "L1_reuse"
    if risk <= tau_patch and patch_ok:
        return "L1_patch"
    return "L2"
