"""Validated, renderer-facing benchmark summary contracts.

This module is deliberately free of plotting code.  It is the single boundary at
which benchmark metrics and provenance are normalised for research figures.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping


SCHEMA_VERSION = "tracecag.figure-summary.v1"
CONFIG_FIELDS = (
    "model", "provider", "generation_policy", "evidence_mode", "seed",
    "cache_repeats", "modes", "route_threshold", "patch_threshold",
    "learned_ranker", "fail_fast", "fail_on_provider_error", "expected_kg_sha256",
)


class FigureSummaryError(ValueError):
    """The summary cannot safely be consumed by the renderer."""


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def rate(
    estimate: float | None = None, *, numerator: int | None = None,
    denominator: int | None = None, ci_low: float | None = None,
    ci_high: float | None = None, ci_method: str | None = "wilson_95",
    availability: str = "ready",
) -> dict[str, Any]:
    if availability not in {"pending", "ready", "invalid"}:
        raise FigureSummaryError(f"invalid availability: {availability}")
    if availability == "ready":
        if numerator is None or denominator is None or denominator <= 0:
            raise FigureSummaryError("ready rate requires numerator and positive denominator")
        if not (0 <= numerator <= denominator):
            raise FigureSummaryError("rate numerator must be within denominator")
        expected = numerator / denominator
        estimate = expected if estimate is None else estimate
        if not math.isclose(float(estimate), expected, rel_tol=1e-9, abs_tol=1e-12):
            raise FigureSummaryError("rate estimate does not match numerator/denominator")
    return {
        "estimate": estimate, "numerator": numerator, "denominator": denominator,
        "ci_low": ci_low, "ci_high": ci_high, "ci_method": ci_method,
        "availability": availability,
    }


def bounded_mean(
    estimate: float | None = None, *, n: int | None = None,
    ci_low: float | None = None, ci_high: float | None = None,
    ci_method: str | None = None, availability: str = "ready",
) -> dict[str, Any]:
    if ci_method and "wilson" in ci_method.lower():
        raise FigureSummaryError("Wilson intervals are valid only for binomial rates")
    if availability == "ready" and (estimate is None or n is None or n <= 0):
        raise FigureSummaryError("ready bounded mean requires estimate and positive n")
    if availability not in {"pending", "ready", "invalid"}:
        raise FigureSummaryError(f"invalid availability: {availability}")
    return {
        "estimate": estimate, "n": n, "ci_low": ci_low, "ci_high": ci_high,
        "ci_method": ci_method, "availability": availability,
    }


def scalar(value: float | None = None, *, unit: str, availability: str = "ready") -> dict[str, Any]:
    if availability == "ready" and value is None:
        raise FigureSummaryError("ready scalar requires a value")
    return {"value": value, "unit": unit, "availability": availability}


def normalize_config(config: Mapping[str, Any]) -> dict[str, Any]:
    normalized = {field: config.get(field) for field in CONFIG_FIELDS}
    modes = normalized["modes"]
    if modes is not None and not isinstance(modes, list):
        normalized["modes"] = list(modes)
    return normalized


def configuration_hash(config: Mapping[str, Any]) -> str:
    return canonical_sha256(normalize_config(config))


def _strip_filesystem_metadata(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _strip_filesystem_metadata(item)
            for key, item in value.items()
            if key.lower() not in {"path", "file_path", "filepath", "mtime", "modified_at"}
        }
    if isinstance(value, list):
        return [_strip_filesystem_metadata(item) for item in value]
    return value


def _stable_row_id(row: Mapping[str, Any]) -> str:
    for field in ("sample_id", "cluster_id", "id", "question_id", "_id"):
        if row.get(field) is not None:
            return str(row[field])
    return canonical_sha256(row)


def source_dataset_hash(dataset_id: str, revision: str | None, rows: Iterable[Mapping[str, Any]]) -> str:
    normalized = [_strip_filesystem_metadata(dict(row)) for row in rows]
    normalized.sort(key=lambda row: (_stable_row_id(row), canonical_json(row)))
    return canonical_sha256({"dataset_id": dataset_id, "revision": revision, "rows": normalized})


def load_dataset_rows(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    value = json.loads(text)
    if isinstance(value, list):
        return value
    for key in ("rows", "samples", "clusters", "data"):
        if isinstance(value.get(key), list):
            return value[key]
    raise FigureSummaryError(f"dataset has no row collection: {path}")


def build_figure_summary(
    *, result: Mapping[str, Any], config: Mapping[str, Any], dataset_path: Path,
    dataset_id: str, dataset_revision: str | None = None, run_id: str,
    stage_id: str, suite_id: str, partial: bool = False,
    completed_count: int | None = None, target_count: int | None = None,
) -> dict[str, Any]:
    if not run_id or not stage_id or not suite_id:
        raise FigureSummaryError("run_id, stage_id, and suite_id are required")
    observations = result.get("observations") or []
    completed = len(observations) if completed_count is None else completed_count
    target = completed if target_count is None else target_count
    if completed < 0 or target < 0 or completed > target:
        raise FigureSummaryError("completed_count must be between zero and target_count")
    normalized_config = normalize_config(config)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "stage_id": stage_id,
        "suite_id": suite_id,
        "partial": bool(partial),
        "completed_count": completed,
        "target_count": target,
        "dataset": {
            "id": dataset_id,
            "revision": dataset_revision,
            "source_dataset_hash": source_dataset_hash(
                dataset_id, dataset_revision, load_dataset_rows(dataset_path)
            ),
        },
        "config": normalized_config,
        "configuration_hash": configuration_hash(normalized_config),
        "availability": result.get("figure_availability", "ready"),
        "metrics": result.get("figure_metrics") or {},
    }
    validate_figure_summary(summary)
    return summary


def validate_figure_summary(summary: Mapping[str, Any], *, progress: Mapping[str, Any] | None = None) -> None:
    required = {
        "schema_version", "run_id", "stage_id", "suite_id", "partial",
        "completed_count", "target_count", "dataset", "config",
        "configuration_hash", "availability", "metrics",
    }
    missing = required - summary.keys()
    if missing:
        raise FigureSummaryError(f"missing required fields: {sorted(missing)}")
    if summary["schema_version"] != SCHEMA_VERSION:
        raise FigureSummaryError("unsupported figure summary schema")
    if any(not summary[field] for field in ("run_id", "stage_id", "suite_id")):
        raise FigureSummaryError("empty run/stage/suite identity")
    completed, target = summary["completed_count"], summary["target_count"]
    if not isinstance(completed, int) or not isinstance(target, int) or not 0 <= completed <= target:
        raise FigureSummaryError("invalid completed/target counts")
    config = normalize_config(summary["config"])
    if dict(summary["config"]) != config or summary["configuration_hash"] != configuration_hash(config):
        raise FigureSummaryError("configuration hash or normalization mismatch")
    dataset_hash = summary["dataset"].get("source_dataset_hash", "")
    if len(dataset_hash) != 64 or any(c not in "0123456789abcdef" for c in dataset_hash):
        raise FigureSummaryError("source_dataset_hash must be lowercase SHA-256")
    if progress is not None:
        for field in ("run_id", "stage_id", "suite_id", "target_count"):
            if progress.get(field) != summary.get(field):
                raise FigureSummaryError(f"progress mismatch: {field}")
        if len(progress.get("observations") or []) != completed:
            raise FigureSummaryError("progress mismatch: completed_count")


def reject_mixed_suites(summaries: Iterable[Mapping[str, Any]]) -> None:
    suites = {item.get("suite_id") for item in summaries}
    if len(suites) > 1:
        raise FigureSummaryError(f"mixed suites are not allowed: {sorted(suites)}")
