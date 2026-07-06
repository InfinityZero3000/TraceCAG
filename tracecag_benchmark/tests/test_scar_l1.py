"""Unit tests for SCAR-L1 risk scoring and routing decisions."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from tracecag.schema import RequestState, Artifact
from tracecag.scar_l1 import compute_risk, scar_decide


def _request(**kw):
    base = dict(
        request_id="req",
        query="Correct: She go to school.",
        intent="correct",
        level="A2",
        concepts=["subject_verb_agreement"],
        graph_neighborhood="grammar_present_simple",
        profile_epoch="profile_v1",
        policy_version="policy_v1",
        kg_version="kg_v1",
        answer_target="correction",
        relation_path="grammar_error_to_correction",
        evidence_hash="ev_001",
    )
    base.update(kw)
    return RequestState(**base)


def _artifact(**fp_overrides):
    fp = dict(
        intent="correct",
        level="A2",
        concepts=["subject_verb_agreement"],
        graph_neighborhood="grammar_present_simple",
        profile_epoch="profile_v1",
        policy_version="policy_v1",
        kg_version="kg_v1",
        answer_target="correction",
        relation_path="grammar_error_to_correction",
        evidence_hash="ev_001",
    )
    fp.update(fp_overrides)
    return Artifact(
        artifact_id="art",
        response_template="She goes to school.",
        patchable_slots={"query": "{query}", "level": "{level}", "intent": "{intent}"},
        fingerprint=fp,
    )


class TestComputeRisk:
    def test_zero_risk_for_identical_state(self):
        risk = compute_risk(_request(), _artifact())
        assert risk == 0.0

    def test_risk_increases_with_concept_drift(self):
        art = _artifact(concepts=["completely_different"])
        risk = compute_risk(_request(), art)
        assert risk > 0.0

    def test_risk_high_with_relation_drift(self):
        art = _artifact(relation_path="different_path")
        risk = compute_risk(_request(), art)
        assert risk >= 0.25

    def test_risk_high_with_evidence_drift(self):
        art = _artifact(evidence_hash="ev_other")
        risk = compute_risk(_request(), art)
        # Paper weight: evidence_drift = 0.20 (PCC is the hard gate, SCAR is soft)
        assert risk >= 0.20

    def test_risk_bounded_0_to_1(self):
        art = _artifact(
            concepts=["a", "b", "c"],
            relation_path="other",
            evidence_hash="other",
        )
        art_with_hits = Artifact(
            artifact_id="art",
            response_template="...",
            fingerprint=art.fingerprint,
            safe_hits=0,
            unsafe_hits=100,
        )
        risk = compute_risk(_request(), art_with_hits)
        assert 0.0 <= risk <= 1.0

    def test_ambiguity_raises_risk(self):
        req = _request(concepts=[], intent="")
        risk = compute_risk(req, _artifact())
        assert risk > 0.0


class TestScarDecide:
    def test_low_risk_gives_reuse(self):
        decision = scar_decide(_request(), _artifact(), tau_reuse=0.20, tau_patch=0.45, patch_ok=True)
        assert decision == "L1_reuse"

    def test_medium_risk_gives_patch_when_ok(self):
        art = _artifact(concepts=["different_concept"])
        decision = scar_decide(_request(), art, tau_reuse=0.05, tau_patch=0.60, patch_ok=True)
        assert decision == "L1_patch"

    def test_high_risk_gives_full(self):
        art = _artifact(concepts=["x", "y", "z"], relation_path="other", evidence_hash="other_ev")
        decision = scar_decide(_request(), art, tau_reuse=0.05, tau_patch=0.10, patch_ok=True)
        assert decision == "L2"

    def test_patch_not_ok_forces_full(self):
        art = _artifact(concepts=["different_concept"])
        decision = scar_decide(_request(), art, tau_reuse=0.05, tau_patch=0.60, patch_ok=False)
        assert decision == "L2"

    def test_exact_match_uses_reuse_route(self):
        decision = scar_decide(_request(), _artifact(), tau_reuse=0.30, tau_patch=0.50, patch_ok=True)
        assert decision == "L1_reuse"
