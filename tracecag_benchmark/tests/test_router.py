"""Unit tests for the TRACE Gate router — end-to-end routing decisions."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from tracecag.schema import RequestState, Artifact
from tracecag.cache_store import CacheStore
from tracecag.router import route_request, exact_key
from tracecag.fingerprint import cheap_fingerprint, l1_bucket_key


def _base_fp():
    return dict(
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


def _base_request(**kw):
    d = dict(
        request_id="req",
        query="Correct this sentence: She go to school every day.",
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
    d.update(kw)
    return RequestState(**d)


def _base_artifact():
    return Artifact(
        artifact_id="art_001",
        response_template="She goes to school every day.",
        patchable_slots={"query": "{query}", "level": "{level}", "intent": "{intent}"},
        evidence_hash="ev_001",
        relation_path="grammar_error_to_correction",
        fingerprint=_base_fp(),
    )


def _populated_cache():
    cache = CacheStore()
    req = _base_request()
    art = _base_artifact()
    cache.put_l0(exact_key(req), art)
    fp = cheap_fingerprint(req)
    cache.put_l1(l1_bucket_key(fp), art)
    return cache


class TestL0ExactReuse:
    def test_exact_match_routes_l0(self):
        cache = _populated_cache()
        req = _base_request()
        result = route_request(req, cache, tau_reuse=0.20, tau_patch=0.45)
        assert result.route == "L0"
        assert result.accepted is True
        assert result.risk == 0.0

    def test_exact_match_normalized_casing(self):
        cache = _populated_cache()
        req = _base_request(query="correct this sentence: she go to school every day.")
        result = route_request(req, cache, tau_reuse=0.20, tau_patch=0.45)
        assert result.route == "L0"

    def test_l0_pcc_mismatch_falls_through(self):
        cache = CacheStore()
        req = _base_request()
        art = _base_artifact()
        bad_fp = {**_base_fp(), "level": "C1"}
        art_bad = Artifact(
            artifact_id="art_bad",
            response_template="...",
            patchable_slots={},
            fingerprint=bad_fp,
        )
        cache.put_l0(exact_key(req), art_bad)
        result = route_request(req, cache, tau_reuse=0.20, tau_patch=0.45)
        assert result.route == "L2"


class TestL1Routing:
    def test_surface_variant_routes_l1_reuse(self):
        cache = _populated_cache()
        req = _base_request(query="correct this sentence: she go to school every day.")
        result = route_request(req, cache, tau_reuse=0.20, tau_patch=0.45)
        assert result.route in ("L0", "L1_reuse")
        assert result.accepted is True

    def test_intent_drift_falls_to_l2(self):
        cache = _populated_cache()
        req = _base_request(intent="explain")
        result = route_request(req, cache, tau_reuse=0.20, tau_patch=0.45)
        assert result.route == "L2"
        assert result.accepted is False

    def test_level_drift_falls_to_l2(self):
        cache = _populated_cache()
        req = _base_request(level="C1")
        result = route_request(req, cache, tau_reuse=0.20, tau_patch=0.45)
        assert result.route == "L2"

    def test_profile_epoch_drift_falls_to_l2(self):
        cache = _populated_cache()
        req = _base_request(profile_epoch="profile_v2")
        result = route_request(req, cache, tau_reuse=0.20, tau_patch=0.45)
        assert result.route == "L2"

    def test_evidence_drift_falls_to_l2(self):
        cache = _populated_cache()
        req = _base_request(evidence_hash="ev_different")
        result = route_request(req, cache, tau_reuse=0.20, tau_patch=0.45)
        assert result.route == "L2"


class TestEmptyCache:
    def test_empty_cache_always_l2(self):
        cache = CacheStore()
        req = _base_request()
        result = route_request(req, cache, tau_reuse=0.20, tau_patch=0.45)
        assert result.route == "L2"
        assert result.accepted is False

    def test_latency_is_measured(self):
        cache = _populated_cache()
        req = _base_request()
        result = route_request(req, cache, tau_reuse=0.20, tau_patch=0.45)
        assert result.latency_ms >= 0.0


class TestDecisionResultFields:
    def test_l0_result_has_output(self):
        cache = _populated_cache()
        req = _base_request()
        result = route_request(req, cache, tau_reuse=0.20, tau_patch=0.45)
        assert result.output is not None
        assert "goes" in result.output

    def test_l2_result_has_no_output(self):
        cache = CacheStore()
        req = _base_request()
        result = route_request(req, cache, tau_reuse=0.20, tau_patch=0.45)
        assert result.output is None
