"""Profile Cache Compatibility (PCC) — hard admissibility gate.

PCC(x, m) = S(x, m) ∧ A(x, m)
  S = IntentOK ∧ ProfileOK ∧ ConceptOK ∧ EpochOK
  A = VersionOK ∧ Fresh ∧ TargetOK ∧ EvidenceOK

Returns False on ANY mismatch — no soft scoring at this stage.
"""
from typing import List, Tuple
from .schema import RequestState, Artifact

CERTIFICATE_SCHEMA_VERSION = 2
BASE_REQUIRED_DIMENSIONS = {"intent", "level", "profile_epoch", "policy_version", "kg_version", "answer_target"}


def jaccard(a: List[str], b: List[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(1, len(sa | sb))


def pcc_check(
    x: RequestState,
    artifact: Artifact,
    concept_floor: float = 0.5,
) -> Tuple[bool, List[str]]:
    """Hard admissibility gate. Returns (passed, reasons_for_rejection)."""
    fp = artifact.admissibility_certificate or artifact.fingerprint
    reasons: List[str] = []

    if int(fp.get("schema_version") or 1) != CERTIFICATE_SCHEMA_VERSION:
        return False, ["unsupported_certificate_schema"]

    required = set(x.required_dimensions) | set(fp.get("required_dimensions") or []) | BASE_REQUIRED_DIMENSIONS
    for dimension in sorted(required):
        request_value = getattr(x, dimension, None)
        artifact_value = fp.get(dimension)
        if request_value in (None, "", [], set()) or artifact_value in (None, "", [], set()):
            reasons.append(f"missing_required:{dimension}")
    if reasons:
        return False, reasons

    if x.intent != fp.get("intent"):
        reasons.append("mismatch:intent")
    if x.level != fp.get("level"):
        reasons.append("mismatch:level")
    if x.profile_epoch != fp.get("profile_epoch"):
        reasons.append("mismatch:profile_epoch")
    if x.policy_version != fp.get("policy_version"):
        reasons.append("mismatch:policy_version")
    if x.kg_version != fp.get("kg_version"):
        reasons.append("mismatch:kg_version")
    if x.source_version and fp.get("source_version") and x.source_version != fp.get("source_version"):
        reasons.append("mismatch:source_version")
    if x.freshness_class and fp.get("freshness_class") and x.freshness_class != fp.get("freshness_class"):
        reasons.append("mismatch:freshness_class")
    if x.answer_target != fp.get("answer_target"):
        reasons.append("mismatch:answer_target")

    if (x.relation_path and fp.get("relation_path")
            and x.relation_path != fp.get("relation_path")):
        reasons.append("mismatch:relation_path")

    if (x.evidence_hash and fp.get("evidence_hash")
            and x.evidence_hash != fp.get("evidence_hash")):
        reasons.append("mismatch:evidence_hash")

    overlap = jaccard(x.concepts, fp.get("concepts", []))
    if overlap < concept_floor:
        reasons.append("concept_overlap_too_low")

    return len(reasons) == 0, reasons
