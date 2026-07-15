"""Certified Patch Engine — bounded slot-level patching only.

L1 patch is ONLY allowed to do:
  P0: formatting, spacing, punctuation normalization
  P1: replace declared patchable_slots
  P2: re-render template from certified slots

Semantic rewriting is NOT permitted at L1 — route to L2 instead.
"""
from .schema import RequestState, Artifact


def slot_cover(x: RequestState, artifact: Artifact) -> bool:
    """Check that all request-specific fields are expressible through declared slots."""
    required_slots = ["query", "level", "intent"]
    available = set(artifact.patchable_slots.keys())
    for slot in required_slots:
        if slot not in available:
            return False
    return True


def patch_ok(x: RequestState, artifact: Artifact) -> bool:
    """Full PatchOK predicate: P(x,m) ∧ R(x,m) ∧ C_s(x,m)."""
    fp = artifact.admissibility_certificate or artifact.fingerprint

    if x.answer_target != fp.get("answer_target"):
        return False
    if x.relation_path != fp.get("relation_path"):
        return False
    if x.evidence_hash != fp.get("evidence_hash"):
        return False
    if x.source_version and fp.get("source_version") and x.source_version != fp.get("source_version"):
        return False
    if x.freshness_class and fp.get("freshness_class") and x.freshness_class != fp.get("freshness_class"):
        return False

    return slot_cover(x, artifact)


def render_patch(x: RequestState, artifact: Artifact) -> str:
    """Re-render template by substituting certified slots (P1/P2 only)."""
    template = artifact.response_template
    return template.format(
        query=x.query,
        level=x.level,
        intent=x.intent,
    )
