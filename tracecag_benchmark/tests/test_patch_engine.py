"""Unit tests for Patch Engine — certified slot patching only."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from tracecag.schema import RequestState, Artifact
from tracecag.patch_engine import slot_cover, patch_ok, render_patch


def _request(**kw):
    base = dict(
        request_id="req",
        query="Correct: She go to school every day.",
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


def _artifact(**kw):
    fp = dict(
        intent="correct",
        level="A2",
        concepts=["subject_verb_agreement"],
        answer_target="correction",
        relation_path="grammar_error_to_correction",
        evidence_hash="ev_001",
    )
    slots = {"query": "{query}", "level": "{level}", "intent": "{intent}"}
    art_kw = dict(
        artifact_id="art",
        response_template="Corrected ({level}, {intent}): She goes to school every day.",
        patchable_slots=slots,
        fingerprint=fp,
    )
    art_kw.update(kw)
    return Artifact(**art_kw)


class TestSlotCover:
    def test_full_slots_covered(self):
        art = _artifact()
        assert slot_cover(_request(), art) is True

    def test_missing_query_slot(self):
        art = Artifact(
            artifact_id="art",
            response_template="...",
            patchable_slots={"level": "{level}", "intent": "{intent}"},
            fingerprint={},
        )
        assert slot_cover(_request(), art) is False

    def test_empty_slots(self):
        art = Artifact(artifact_id="art", response_template="...", patchable_slots={}, fingerprint={})
        assert slot_cover(_request(), art) is False


class TestPatchOk:
    def test_compatible_request_and_artifact(self):
        assert patch_ok(_request(), _artifact()) is True

    def test_answer_target_change_blocks_patch(self):
        req = _request(answer_target="explanation")
        assert patch_ok(req, _artifact()) is False

    def test_relation_path_change_blocks_patch(self):
        req = _request(relation_path="different_relation")
        assert patch_ok(req, _artifact()) is False

    def test_evidence_hash_change_blocks_patch(self):
        req = _request(evidence_hash="ev_other")
        assert patch_ok(req, _artifact()) is False

    def test_missing_slots_blocks_patch(self):
        art = Artifact(
            artifact_id="art",
            response_template="...",
            patchable_slots={"level": "{level}"},
            fingerprint={
                "answer_target": "correction",
                "relation_path": "grammar_error_to_correction",
                "evidence_hash": "ev_001",
            },
        )
        assert patch_ok(_request(), art) is False


class TestRenderPatch:
    def test_renders_correct_slots(self):
        req = _request()
        art = _artifact()
        output = render_patch(req, art)
        assert "A2" in output
        assert "correct" in output

    def test_render_uses_request_query(self):
        req = _request(query="My custom query")
        art = Artifact(
            artifact_id="art",
            response_template="Query was: {query}",
            patchable_slots={"query": "{query}", "level": "{level}", "intent": "{intent}"},
            fingerprint={},
        )
        output = render_patch(req, art)
        assert "My custom query" in output
