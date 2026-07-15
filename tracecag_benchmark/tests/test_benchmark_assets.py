import json
from pathlib import Path
import pytest

from baselines.embedding_cache import preflight_embedding_model
from baselines.version_aware_cache import run_version_aware_cache
from eval.build_driftbench_v2_240 import build
from eval.run_benchmark import _build_artifact_from_base, _build_request_from_variant
from eval.metrics import wilson_interval
from eval.validate_driftbench import validate_clusters


def test_generated_suite_has_30_clusters_240_cases_and_disjoint_splits():
    clusters = build(42)
    assert validate_clusters(clusters, 30, 240) == {"clusters": 30, "cases": 240}
    by_split = {s: {c["cluster_id"] for c in clusters if c["split"] == s}
                for s in ("train", "calibration", "test")}
    assert [len(by_split[s]) for s in ("train", "calibration", "test")] == [6, 12, 12]
    assert by_split["train"].isdisjoint(by_split["calibration"])
    assert by_split["train"].isdisjoint(by_split["test"])
    assert by_split["calibration"].isdisjoint(by_split["test"])
    assert all(c["provenance"]["reviewer_status"] == "pending" for c in clusters)


def test_existing_24_suite_validates():
    path = Path(__file__).parent.parent / "data/driftbench_v2/cert_clusters_test.jsonl"
    clusters = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    assert validate_clusters(clusters, 3, 24)["cases"] == 24


def test_wilson_interval_known_shape():
    ci = wilson_interval(8, 8)
    assert ci["n"] == 8 and 0.67 < ci["low"] < 0.68 and ci["high"] == 1.0


def test_embedding_preflight_never_silently_uses_lexical():
    try:
        model = preflight_embedding_model()
    except RuntimeError as exc:
        assert "embedding" in str(exc).lower()
    else:
        assert model is not None


def test_version_aware_cache_does_not_require_undeclared_optional_dimensions():
    base = {
        "request_id": "base", "query": "Explain loops", "intent": "explain",
        "level": "A2", "concepts": ["loops"], "graph_neighborhood": "loops",
        "profile_epoch": "p1", "policy_version": "policy1", "kg_version": "kg1",
        "answer_target": "definition", "expected_output": "A loop repeats work.",
    }
    request = _build_request_from_variant(base, {
        "request_id": "near", "query": "Explain loops", "drift_type": "exact",
    })
    artifact = _build_artifact_from_base(base)

    result = run_version_aware_cache(
        request, {"explain loops": {"base": base, "artifact": artifact}}
    )

    assert result["accepted"] is True
