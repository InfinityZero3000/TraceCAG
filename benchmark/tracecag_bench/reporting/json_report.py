from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

from ..config import BenchmarkConfig, MODEL_DEV, REPO_ROOT
from .figure_summary import build_figure_summary

# A run is evidence only if each arm answered at least 95% of its samples (CLAUDE.md §2).
MAX_ERROR_RATE = 0.05


def dataset_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_json(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode()).hexdigest()


def _prompt_sha256(sources: list[str] | None = None) -> str:
    """The QA prompt file by default; a protocol whose prompts live elsewhere (the tutor's) names its files in `prompt_sources`."""
    paths = [REPO_ROOT / s for s in sources] if sources else [REPO_ROOT / "api" / "services" / "trace_cag" / "benchmark" / "qa_generation.py"]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def implementation_sha256() -> str:
    """Hash executable TRACE-CAG and benchmark Python sources for provenance."""
    sources = [
        *list((REPO_ROOT / "api" / "services" / "trace_cag").rglob("*.py")),
        REPO_ROOT / "api" / "services" / "kg_service_v3.py",
        *list((MODEL_DEV / "benchmark").glob("*.py")),
        *list((MODEL_DEV / "benchmark" / "tracecag_bench").rglob("*.py")),
        MODEL_DEV / "baselines" / "hipporag_real" / "adapter_pooled.py",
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
    observations = result.get("observations") or []
    sample_ids = list(dict.fromkeys(str(o.get("sample_id")) for o in observations if not o.get("is_warm") and o.get("sample_id") is not None))
    mode_names = list(dict.fromkeys(str(o.get("mode")) for o in observations if o.get("mode")))
    from ..catalog import MODES
    reader_policy = {
        name: {
            "reasoning": MODES[name].reasoning,
            "allow_abstain": MODES[name].allow_abstain,
            "reasoning_budget": MODES[name].reasoning_budget,
            "window": MODES[name].top_k,
        }
        for name in mode_names if name in MODES
    }
    provenance = {
        "dataset_sha256": dataset_sha256(dataset_path),
        "sample_ids_sha256": _sha256_json(sample_ids),
        "configuration_sha256": _sha256_json(public_config),
        "implementation_sha256": public_config["implementation_sha256"],
        "prompt_sha256": _prompt_sha256(result.get("prompt_sources")),
        "provider": config.provider, "model": config.model, "seed": config.seed,
        "concurrency": result.get("sample_concurrency") or {},
        "reader_policy": reader_policy,
        "generated_by": "benchmark.tracecag_bench.reporting.json_report.v3",
    }
    report = {
        "schema_version": 3,
        "run_timestamp": timestamp.isoformat(),
        "dataset": {
            "name": dataset_name,
            "path": str(dataset_path),
            "sha256": dataset_sha256(dataset_path),
        },
        "configuration": public_config,
        "provenance": provenance,
        "figure_summary": figure_summary,
        **result,
    }
    report["run_validation"] = validate_run(report, config)
    return report


def validate_run(report: dict, config: BenchmarkConfig) -> dict:
    observations = report.get("observations") or []
    violations = []
    if config.require_primary_provider and config.generation_policy != "extractive":
        # An answer from another provider is a different system: one is enough to invalidate the run. A sample the
        # provider never answered is an error instead, scored 0 and judged by the error-rate rule below; counting it as
        # a violation failed a 500-question run over 2 silent requests (0.4%) and made the campaign repeat it.
        errors: dict[str, list[int]] = {}
        for item in observations:
            if item.get("cache_hit"):
                continue
            unanswered = bool(item.get("error")) and not item.get("observed_provider")
            if not item.get("is_warm"):
                errors.setdefault(str(item.get("mode")), []).append(int(unanswered))
            if not unanswered and item.get("observed_provider") != config.provider:
                violations.append(
                    f"{item.get('sample_id')}: expected {config.provider}, observed "
                    f"{item.get('observed_provider') or 'none'}"
                )
        for mode, flags in errors.items():
            if sum(flags) > MAX_ERROR_RATE * len(flags):
                violations.append(f"{mode}: {sum(flags)}/{len(flags)} samples unanswered (> {MAX_ERROR_RATE:.0%})")
    kg = report.get("kg_preflight") or {}
    expected_kg_sha256 = os.getenv("TRACECAG_EXPECTED_KG_SHA256", "").strip()
    observed_kg_source = kg.get("source_sha256") or kg.get("sha256")
    if expected_kg_sha256 and observed_kg_source != expected_kg_sha256:
        violations.append(
            f"KG snapshot hash mismatch: expected {expected_kg_sha256}, observed {observed_kg_source or 'none'}"
        )
    if os.getenv("TRACECAG_KG_STRICT_SNAPSHOT", "").lower() == "true" and kg.get("status") != "ready":
        violations.append(f"KG snapshot preflight failed: {kg.get('status') or 'unknown'}")
    if config.evidence_mode == "kg_only" and not config.allow_degraded_kg and not kg.get("available"):
        violations.append("KG-only run requires an available Kuzu database")
    if report.get("protocol") == "tutor":
        from .tutor import tutor_violations

        violations += tutor_violations(report)
    if report.get("protocol") == "diag_bridge":
        from .diag_bridge import diag_bridge_violations

        violations += diag_bridge_violations(report)
    return {"passed": not violations, "violations": violations}


def write_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
