from tracecag.pcc import pcc_check
from tracecag.schema import Artifact, RequestState
from tracecag.scar_l1 import scar_decide


def _request(**overrides):
    data = {
        "request_id": "r1",
        "query": "Who founded ExampleCo?",
        "intent": "ask",
        "level": "B1",
        "concepts": ["exampleco", "founder"],
        "graph_neighborhood": "exampleco",
        "profile_epoch": "profile_v1",
        "policy_version": "policy_v1",
        "kg_version": "kg_v1",
        "answer_target": "person",
        "relation_path": "founder",
        "evidence_hash": "ev_v1",
        "source_version": "src_v1",
        "freshness_class": "static",
    }
    data.update(overrides)
    return RequestState(**data)


def _artifact():
    cert = {
        "schema_version": 2,
        "required_dimensions": ["intent", "level", "profile_epoch", "policy_version", "kg_version", "answer_target", "relation_path", "evidence_hash", "source_version", "freshness_class"],
        "intent": "ask",
        "level": "B1",
        "concepts": ["exampleco", "founder"],
        "graph_neighborhood": "exampleco",
        "profile_epoch": "profile_v1",
        "policy_version": "policy_v1",
        "kg_version": "kg_v1",
        "answer_target": "person",
        "relation_path": "founder",
        "evidence_hash": "ev_v1",
        "source_version": "src_v1",
        "freshness_class": "static",
    }
    return Artifact(
        artifact_id="a1",
        response_template="ExampleCo was founded by Ada.",
        patchable_slots={"query": "{query}", "level": "{level}", "intent": "{intent}"},
        fingerprint=cert,
        admissibility_certificate=cert,
    )


def test_certificate_rejects_source_and_freshness_drift():
    art = _artifact()

    passed, reasons = pcc_check(_request(source_version="src_v2"), art)
    assert not passed
    assert "mismatch:source_version" in reasons

    passed, reasons = pcc_check(_request(freshness_class="volatile"), art)
    assert not passed
    assert "mismatch:freshness_class" in reasons


def test_certificate_is_fail_closed_for_v1_and_missing_required_field():
    legacy = _artifact()
    legacy.admissibility_certificate["schema_version"] = 1
    assert pcc_check(_request(), legacy) == (False, ["unsupported_certificate_schema"])

    missing = _artifact()
    missing.admissibility_certificate.pop("evidence_hash")
    passed, reasons = pcc_check(_request(), missing)
    assert not passed
    assert "missing_required:evidence_hash" in reasons

    future = _artifact()
    future.admissibility_certificate["schema_version"] = 3
    assert pcc_check(_request(), future) == (False, ["unsupported_certificate_schema"])


def test_request_required_dimension_cannot_be_stripped_by_artifact():
    artifact = _artifact()
    artifact.admissibility_certificate["required_dimensions"] = []
    artifact.admissibility_certificate.pop("source_version")
    request = _request(required_dimensions=["source_version"])
    passed, reasons = pcc_check(request, artifact)
    assert not passed
    assert "missing_required:source_version" in reasons


def test_scar_alone_is_not_an_admissibility_certificate():
    art = _artifact()
    req = _request(source_version="src_v2")

    route = scar_decide(req, art, tau_reuse=0.20, tau_patch=0.40, patch_ok=True)

    assert route == "L1_reuse"
