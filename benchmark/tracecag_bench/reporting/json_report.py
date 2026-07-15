from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

from ..config import BenchmarkConfig, MODEL_DEV, REPO_ROOT
from .figure_summary import build_figure_summary


def dataset_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def implementation_sha256() -> str:
    """Hash executable TRACE-CAG and benchmark Python sources for provenance."""
    sources = [
        *list((REPO_ROOT / "api" / "services" / "trace_cag").rglob("*.py")),
        REPO_ROOT / "api" / "services" / "kg_service_v3.py",
        *list((MODEL_DEV / "benchmark" / "tracecag_bench").rglob("*.py")),
        MODEL_DEV / "benchmark" / "benchmark.py",
        MODEL_DEV / "benchmark" / "run_daily_benchmark.py",
    ]
    digest = hashlib.sha256()
    for path in sorted({item.resolve() for item in sources if item.is_file()}):
        digest.update(path.relative_to(REPO_ROOT.resolve()).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def build_report(*, result: dict, config: BenchmarkConfig, dataset_path: Path, dataset_name: str) -> dict:
    timestamp = datetime.now(timezone.utc)
    run_id = str(result.get("run_id") or f"adhoc-{timestamp.strftime('%Y%m%dT%H%M%SZ')}")
    stage_id = str(result.get("stage_id") or "full")
    suite_id = str(result.get("suite_id") or dataset_name)
    modes = [item.get("method_id") for item in (result.get("figure_metrics") or {}).get("methods", [])]
    figure_config = {
        "model": config.model,
        "provider": config.provider,
        "generation_policy": config.generation_policy,
        "evidence_mode": config.evidence_mode,
        "seed": config.seed,
        "cache_repeats": config.cache_repeats,
        "modes": modes,
        "route_threshold": None,
        "patch_threshold": None,
        "learned_ranker": os.getenv("TRACECAG_USE_LEARNED_RANKER", "").lower() == "true",
        "fail_fast": os.getenv("TRACECAG_BENCHMARK_FAIL_FAST", "").lower() == "true",
        "fail_on_provider_error": os.getenv("TRACECAG_BENCHMARK_FAIL_ON_PROVIDER_ERROR", "").lower() == "true",
        "expected_kg_sha256": os.getenv("TRACECAG_EXPECTED_KG_SHA256", ""),
    }
    figure_summary = build_figure_summary(
        result=result, config=figure_config, dataset_path=dataset_path,
        dataset_id=dataset_name, dataset_revision=result.get("dataset_revision"),
        run_id=run_id, stage_id=stage_id, suite_id=suite_id,
        partial=bool(result.get("partial", False)),
        completed_count=result.get("completed_count"),
        target_count=result.get("target_count"),
    )
    public_config = config.public_dict()
    public_config["implementation_sha256"] = implementation_sha256()
    report = {
        "schema_version": 2,
        "run_timestamp": timestamp.isoformat(),
        "dataset": {
            "name": dataset_name,
            "path": str(dataset_path),
            "sha256": dataset_sha256(dataset_path),
        },
        "configuration": public_config,
        "figure_summary": figure_summary,
        **result,
    }
    report["run_validation"] = validate_run(report, config)
    return report


def validate_run(report: dict, config: BenchmarkConfig) -> dict:
    observations = report.get("observations") or []
    violations = []
    if config.require_primary_provider and config.generation_policy != "extractive":
        for item in observations:
            if item.get("cache_hit"):
                continue
            if item.get("observed_provider") != config.provider:
                violations.append(
                    f"{item.get('sample_id')}: expected {config.provider}, observed "
                    f"{item.get('observed_provider') or 'none'}"
                )
    kg = report.get("kg_preflight") or {}
    expected_kg_sha256 = os.getenv("TRACECAG_EXPECTED_KG_SHA256", "").strip()
    observed_kg_source = kg.get("source_sha256") or kg.get("sha256")
    if expected_kg_sha256 and observed_kg_source != expected_kg_sha256:
        violations.append(
            f"KG snapshot hash mismatch: expected {expected_kg_sha256}, observed {observed_kg_source or 'none'}"
        )
    if config.evidence_mode == "kg_only" and not config.allow_degraded_kg and not kg.get("available"):
        violations.append("KG-only run requires an available Kuzu database")
    return {"passed": not violations, "violations": violations}


def write_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
