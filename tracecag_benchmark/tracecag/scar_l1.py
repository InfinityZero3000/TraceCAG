"""SCAR-L1: State-Certified Artifact Reuse for L1 decisions.

Risk formula:
  ρ_θ = 0.30·δ_C + 0.25·δ_R + 0.20·δ_E + 0.15·δ_A + 0.10·reliability

Decision rule:
  ρ ≤ τ_reuse  → L1_reuse
  τ_reuse < ρ ≤ τ_patch ∧ PatchOK → L1_patch
  otherwise    → L2
"""
from typing import List
from .schema import RequestState, Artifact
from .pcc import jaccard


def compute_risk(x: RequestState, artifact: Artifact) -> float:
    fp = artifact.admissibility_certificate or artifact.fingerprint

    concept_drift = 1.0 - jaccard(x.concepts, fp.get("concepts", []))
    relation_drift = 0.0 if x.relation_path == fp.get("relation_path") else 1.0
    evidence_drift = 0.0 if x.evidence_hash == fp.get("evidence_hash") else 1.0

    ambiguity = 0.0
    if not x.concepts or not x.intent:
        ambiguity = 1.0

    total_hits = artifact.safe_hits + artifact.unsafe_hits
    reliability = 0.0
    if total_hits > 0:
        reliability = artifact.unsafe_hits / total_hits

    # Paper weights (Section 9): evidence_drift=0.20 intentionally below tau_reuse=0.20
    # so PCC (not SCAR) is the hard gate for evidence_hash/relation_path safety.
    risk = (
        0.30 * concept_drift
        + 0.25 * relation_drift
        + 0.20 * evidence_drift
        + 0.15 * ambiguity
        + 0.10 * reliability
    )
    return min(1.0, max(0.0, risk))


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
    if tau_reuse < risk <= tau_patch and patch_ok:
        return "L1_patch"
    return "L2"
