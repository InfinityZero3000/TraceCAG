"""Unit tests for benchmark metrics computation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from eval.metrics import compute_metrics, compute_quality_preservation, wilson_interval


def _result(route, safety_label, drift_type="exact", expected_route=None, latency_ms=10.0, output=None, request_id="r"):
    return {
        "request_id": request_id,
        "route": route,
        "safety_label": safety_label,
        "drift_type": drift_type,
        "expected_route": expected_route or route,
        "latency_ms": latency_ms,
        "output": output,
    }


class TestComputeMetrics:
    def test_empty_results(self):
        m = compute_metrics([])
        assert m["n_total"] == 0

    def test_all_safe_reused(self):
        results = [_result("L1_reuse", "safe") for _ in range(5)]
        m = compute_metrics(results)
        assert m["safe_reuse_precision"] == 1.0
        assert m["admissible_recall"] == 1.0
        assert m["unsafe_acceptance_rate"] == 0.0
        assert m["fallback_rate"] == 0.0

    def test_all_fallback(self):
        results = [_result("L2", "safe") for _ in range(4)]
        m = compute_metrics(results)
        assert m["fallback_rate"] == 1.0
        assert m["admissible_recall"] == 0.0

    def test_unsafe_accepted(self):
        results = [
            _result("L1_reuse", "safe"),
            _result("L1_reuse", "unsafe"),
        ]
        m = compute_metrics(results)
        assert m["safe_reuse_precision"] == 0.5
        assert m["unsafe_acceptance_rate"] == 1.0

    def test_uncertain_excluded_from_metrics(self):
        results = [
            _result("L2", "uncertain"),
            _result("L1_reuse", "safe"),
        ]
        m = compute_metrics(results)
        assert m["n_total"] == 1

    def test_patch_rate(self):
        results = [
            _result("L1_patch", "safe", drift_type="paraphrase", expected_route="L1_patch"),
            _result("L2", "safe", drift_type="intent", expected_route="L2"),
        ]
        m = compute_metrics(results)
        assert m["patch_rate"] == 1.0

    def test_latency_metrics(self):
        results = [
            _result("L1_reuse", "safe", latency_ms=10.0),
            _result("L1_reuse", "safe", latency_ms=20.0),
        ]
        m = compute_metrics(results)
        assert m["mean_latency_ms"] == 15.0

    def test_p99_latency_metric(self):
        results = [
            _result("L1_reuse", "safe", latency_ms=10.0),
            _result("L1_reuse", "safe", latency_ms=20.0),
        ]
        assert compute_metrics(results)["p99_latency_ms"] == 20.0

    def test_route_accuracy(self):
        results = [
            _result("L0", "safe", expected_route="L0"),
            _result("L1_reuse", "safe", expected_route="L1_reuse"),
            _result("L2", "safe", expected_route="L1_patch"),
        ]
        m = compute_metrics(results)
        assert round(m["route_accuracy"], 4) == round(2/3, 4)

    def test_by_drift_type(self):
        results = [
            _result("L0", "safe", drift_type="exact"),
            _result("L1_reuse", "safe", drift_type="surface"),
            _result("L2", "unsafe", drift_type="intent"),
        ]
        m = compute_metrics(results)
        assert "exact" in m["by_drift_type"]
        assert "surface" in m["by_drift_type"]
        assert "intent" in m["by_drift_type"]

    def test_confidence_intervals_use_the_correct_denominators(self):
        results = [
            _result("L1_reuse", "safe", request_id="safe-accepted"),
            _result("L2", "safe", request_id="safe-fallback"),
            _result("L1_patch", "unsafe", request_id="unsafe-accepted"),
            _result("L2", "unsafe", request_id="unsafe-rejected"),
        ]
        ci = compute_metrics(results)["confidence_intervals_95"]
        assert ci["safe_reuse_precision"] == wilson_interval(1, 2)
        assert ci["admissible_recall"] == wilson_interval(1, 2)
        assert ci["unsafe_acceptance_rate"] == wilson_interval(1, 2)
        assert ci["route_accuracy"]["n"] == 4

    def test_patch_rate_counts_only_patchable_safe_cases(self):
        results = [
            _result("L1_patch", "safe", expected_route="L1_patch", request_id="p1"),
            _result("L2", "safe", expected_route="L1_patch", request_id="p2"),
            _result("L1_patch", "unsafe", expected_route="L1_patch", request_id="p3"),
            _result("L1_reuse", "safe", expected_route="L1_reuse", request_id="r1"),
        ]
        assert compute_metrics(results)["patch_rate"] == 0.5


class TestQualityPreservation:
    def test_exact_match(self):
        results = [{"route": "L1_reuse", "request_id": "r1", "output": "She goes to school."}]
        refs = {"r1": "She goes to school."}
        q = compute_quality_preservation(results, refs)
        assert q["quality_exact_match"] == 1.0
        assert q["quality_token_f1"] == 1.0

    def test_partial_match(self):
        results = [{"route": "L1_reuse", "request_id": "r1", "output": "She goes."}]
        refs = {"r1": "She goes to school every day."}
        q = compute_quality_preservation(results, refs)
        assert 0.0 < q["quality_token_f1"] < 1.0

    def test_l2_not_evaluated(self):
        results = [{"route": "L2", "request_id": "r1", "output": None}]
        refs = {"r1": "She goes to school."}
        q = compute_quality_preservation(results, refs)
        assert q["n_quality_evaluated"] == 0
