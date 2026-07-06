"""Profile Cache Compatibility (PCC) — hard admissibility gate.

PCC(x, m) = S(x, m) ∧ A(x, m)
  S = IntentOK ∧ ProfileOK ∧ ConceptOK ∧ EpochOK
  A = VersionOK ∧ Fresh ∧ TargetOK ∧ EvidenceOK

Returns False on ANY mismatch — no soft scoring at this stage.
"""
from typing import List, Tuple
from .schema import RequestState, Artifact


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
    fp = artifact.fingerprint
    reasons: List[str] = []

    if x.intent != fp.get("intent"):
        reasons.append("intent_mismatch")
    if x.level != fp.get("level"):
        reasons.append("level_mismatch")
    if x.profile_epoch != fp.get("profile_epoch"):
        reasons.append("profile_epoch_mismatch")
    if x.policy_version != fp.get("policy_version"):
        reasons.append("policy_version_mismatch")
    if x.kg_version != fp.get("kg_version"):
        reasons.append("kg_version_mismatch")
    if x.answer_target != fp.get("answer_target"):
        reasons.append("answer_target_mismatch")

    if (x.relation_path and fp.get("relation_path")
            and x.relation_path != fp.get("relation_path")):
        reasons.append("relation_path_mismatch")

    if (x.evidence_hash and fp.get("evidence_hash")
            and x.evidence_hash != fp.get("evidence_hash")):
        reasons.append("evidence_hash_mismatch")

    overlap = jaccard(x.concepts, fp.get("concepts", []))
    if overlap < concept_floor:
        reasons.append("concept_overlap_too_low")

    return len(reasons) == 0, reasons
