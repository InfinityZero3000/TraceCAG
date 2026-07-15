"""Unit tests for Profile Cache Compatibility (PCC)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from tracecag.schema import RequestState, Artifact
from tracecag.pcc import pcc_check, jaccard


def _make_request(**overrides):
    base = dict(
        request_id="test_req",
        query="Correct this sentence: She go to school.",
        intent="correct",
        level="A2",
        concepts=["subject_verb_agreement", "present_simple"],
        graph_neighborhood="grammar_present_simple",
        profile_epoch="profile_v1",
        policy_version="policy_v1",
        kg_version="kg_v1",
        answer_target="correction",
        relation_path="grammar_error_to_correction",
        evidence_hash="ev_001",
    )
    base.update(overrides)
    return RequestState(**base)


def _make_artifact(**overrides):
    fp = dict(
        schema_version=2,
        required_dimensions=["intent", "level", "profile_epoch", "policy_version", "kg_version", "answer_target", "relation_path", "evidence_hash"],
        intent="correct",
        level="A2",
        concepts=["subject_verb_agreement", "present_simple"],
        graph_neighborhood="grammar_present_simple",
        profile_epoch="profile_v1",
        policy_version="policy_v1",
        kg_version="kg_v1",
        answer_target="correction",
        relation_path="grammar_error_to_correction",
        evidence_hash="ev_001",
    )
    fp.update(overrides)
    return Artifact(
        artifact_id="art_001",
        response_template="She goes to school.",
        patchable_slots={"query": "{query}", "level": "{level}", "intent": "{intent}"},
        fingerprint=fp,
    )


class TestJaccard:
    def test_identical_sets(self):
        assert jaccard(["a", "b"], ["a", "b"]) == 1.0

    def test_disjoint_sets(self):
        assert jaccard(["a", "b"], ["c", "d"]) == 0.0

    def test_partial_overlap(self):
        score = jaccard(["a", "b", "c"], ["b", "c", "d"])
        assert 0.0 < score < 1.0

    def test_empty_sets(self):
        assert jaccard([], []) == 1.0

    def test_one_empty(self):
        assert jaccard(["a"], []) == 0.0


class TestPccCheck:
    def test_fully_compatible(self):
        req = _make_request()
        art = _make_artifact()
        passed, reasons = pcc_check(req, art)
        assert passed is True
        assert reasons == []

    def test_intent_mismatch(self):
        req = _make_request(intent="explain")
        art = _make_artifact()
        passed, reasons = pcc_check(req, art)
        assert passed is False
        assert "mismatch:intent" in reasons

    def test_level_mismatch(self):
        req = _make_request(level="C1")
        art = _make_artifact()
        passed, reasons = pcc_check(req, art)
        assert passed is False
        assert "mismatch:level" in reasons

    def test_profile_epoch_mismatch(self):
        req = _make_request(profile_epoch="profile_v2")
        art = _make_artifact()
        passed, reasons = pcc_check(req, art)
        assert passed is False
        assert "mismatch:profile_epoch" in reasons

    def test_policy_version_mismatch(self):
        req = _make_request(policy_version="policy_v2")
        art = _make_artifact()
        passed, reasons = pcc_check(req, art)
        assert passed is False
        assert "mismatch:policy_version" in reasons

    def test_kg_version_mismatch(self):
        req = _make_request(kg_version="kg_v2")
        art = _make_artifact()
        passed, reasons = pcc_check(req, art)
        assert passed is False
        assert "mismatch:kg_version" in reasons

    def test_answer_target_mismatch(self):
        req = _make_request(answer_target="explanation")
        art = _make_artifact()
        passed, reasons = pcc_check(req, art)
        assert passed is False
        assert "mismatch:answer_target" in reasons

    def test_relation_path_mismatch(self):
        req = _make_request(relation_path="different_path")
        art = _make_artifact()
        passed, reasons = pcc_check(req, art)
        assert passed is False
        assert "mismatch:relation_path" in reasons

    def test_evidence_hash_mismatch(self):
        req = _make_request(evidence_hash="ev_other")
        art = _make_artifact()
        passed, reasons = pcc_check(req, art)
        assert passed is False
        assert "mismatch:evidence_hash" in reasons

    def test_concept_overlap_below_floor(self):
        req = _make_request(concepts=["completely_different_concept"])
        art = _make_artifact()
        passed, reasons = pcc_check(req, art, concept_floor=0.5)
        assert passed is False
        assert "concept_overlap_too_low" in reasons

    def test_surface_drift_passes_pcc(self):
        req = _make_request(query="correct this sentence: she go to school.")
        art = _make_artifact()
        passed, reasons = pcc_check(req, art)
        assert passed is True

    def test_multiple_mismatches(self):
        req = _make_request(intent="explain", level="C1")
        art = _make_artifact()
        passed, reasons = pcc_check(req, art)
        assert passed is False
        assert len(reasons) >= 2
