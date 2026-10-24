from __future__ import annotations

from collections import defaultdict

from ..catalog import ModeSpec
from ..config import BenchmarkConfig
from ..kg.preflight import run_kg_preflight
from ..metrics.latency import latency_metrics
from ..metrics.safety import calibrate_thresholds, safety_metrics
from ..runtime.ai_service import AIServiceRuntime
from ..runtime.reset import reset_runtime_state
from ..schemas import DriftCluster, RunObservation
from ..reporting.figure_summary import rate
from ..metrics.safety import _actual_route


def route_coverage_gate(observations: list[RunObservation]) -> dict:
    actual_routes = {_actual_route(item) for item in observations}
    rejection_observed = any(
        item.safety_label == "unsafe" and item.cache_decision == "full"
        for item in observations
    )
    recheck_observed = any(
        any(str(reason).startswith("snapshot_changed_before_serve") for reason in item.cache_gate_meta.get("reasons", []))
        for item in observations
    )
    checks = {
        "safe_cache_reuse": any(
            item.safety_label == "safe" and item.cache_decision == "reuse"
            for item in observations
        ),
        "l1_patch": "L1_patch" in actual_routes,
        "unsafe_rejection": rejection_observed,
        "optimistic_recheck": recheck_observed,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "missing": [name for name, passed in checks.items() if not passed],
    }


async def run_drift_safety_protocol(
    clusters: list[DriftCluster],
    mode: ModeSpec,
    config: BenchmarkConfig,
    *,
    runtime: AIServiceRuntime | None = None,
    split: str = "test",
) -> dict:
    runtime = runtime or AIServiceRuntime()
    observations: list[RunObservation] = []
    resets = []
    for cluster in clusters:
        resets.append({"scope": "cluster", "cluster": cluster.cluster_id, "cleared": reset_runtime_state()})
        session_id = f"drift_{cluster.cluster_id}"
        await runtime.run_drift(
            cluster.base, mode, session_id=session_id,
            generation_policy=config.generation_policy,
        )
        for variant in cluster.variants:
            observations.append(await runtime.run_drift(
                variant, mode, session_id=session_id,
                generation_policy=config.generation_policy,
            ))
    by_drift: dict[str, list[RunObservation]] = defaultdict(list)
    for item in observations:
        by_drift[item.drift_type].append(item)
    result = {
        "protocol": "drift_safety",
        "split": split,
        "mode": mode.name,
        "summary": {
            **safety_metrics(observations),
            "latency": latency_metrics(observations),
            "errors": sum(bool(item.error) for item in observations),
        },
        "by_drift": {name: safety_metrics(items) for name, items in sorted(by_drift.items())},
        "observations": [item.as_dict() for item in observations],
        "resets": resets,
        "kg_preflight": run_kg_preflight(),
        "suite_id": "trace_driftbench",
        "figure_metrics": {
            "methods": [drift_figure_method(mode, observations, by_drift)],
            "thresholds": [],
        },
        "route_coverage_gate": route_coverage_gate(observations),
    }
    if split == "calibration":
        result["calibration"] = {
            "epsilon": 0.01,
            "selected_thresholds": calibrate_thresholds(observations, epsilon=0.01),
        }
    return result


def _rate_from_count(numerator: int, denominator: int) -> dict:
    if not denominator:
        return rate(availability="pending", ci_method=None)
    return rate(numerator=numerator, denominator=denominator, ci_low=None, ci_high=None, ci_method=None)


def drift_figure_method(
    mode: ModeSpec, observations: list[RunObservation],
    by_drift: dict[str, list[RunObservation]],
) -> dict:
    scored = [item for item in observations if item.safety_label in {"safe", "unsafe"}]
    unsafe = [item for item in scored if item.safety_label == "unsafe"]
    patchable = [item for item in scored if item.safety_label == "safe" and item.expected_route == "L1_patch"]
    labels = sorted({item.expected_route for item in scored} | {_actual_route(item) for item in scored})
    counts = [[sum(item.expected_route == expected and _actual_route(item) == actual for item in scored)
               for actual in labels] for expected in labels]
    drift_types = {}
    for name, items in sorted(by_drift.items()):
        unsafe_items = [item for item in items if item.safety_label == "unsafe"]
        accepted = sum(item.cache_decision in {"reuse", "patch"} for item in unsafe_items)
        drift_types[name] = {"unsafe_acceptance": _rate_from_count(accepted, len(unsafe_items))}
    return {
        "method_id": mode.name, "label": mode.label,
        "route_accuracy": _rate_from_count(sum(_actual_route(item) == item.expected_route for item in scored), len(scored)),
        "unsafe_acceptance": _rate_from_count(sum(item.cache_decision in {"reuse", "patch"} for item in unsafe), len(unsafe)),
        "patch_recall": _rate_from_count(sum(item.cache_decision == "patch" for item in patchable), len(patchable)),
        "drift_types": drift_types,
        "route_confusion": {"labels": labels, "counts": counts},
    }
