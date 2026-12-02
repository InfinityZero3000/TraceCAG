"""Research-readiness registry and zero-quota gold finalization commands.

This module never calls a model.  It records provenance, recomputes metrics
from stored observations, validates headline evidence, and packages the final
status for the campaign UI and Claude-facing documentation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
AI_SERVICE = ROOT.parent
STATE_DIR = ROOT / "reports" / "campaign"
MANIFEST = HERE / "campaign_manifest.json"
DATASET = ROOT / "datasets" / "benchmarks" / "musique_hipporag" / "validation.jsonl"
PROMPT = AI_SERVICE / "api" / "services" / "trace_cag" / "benchmark" / "qa_generation.py"
RUN_INDEX = ROOT / "writing_outputs" / "20261005_f1_literature_survey" / "data" / "RUN_INDEX.md"
SUMMARY_DOC = ROOT / "docs" / "TONG_KET_BENCHMARK.md"
HEADLINE_UNITS = ("final-n500", "fair-cag-n500", "fair-rag-n500", "hippo-reader-n500")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_sha(value: object) -> str:
    return _sha(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode())


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str))
    tmp.replace(path)


def _replace_generated(path: Path, marker: str, body: str) -> None:
    start, end = f"<!-- {marker}:START -->", f"<!-- {marker}:END -->"
    text = path.read_text()
    block = f"{start}\n{body.rstrip()}\n{end}"
    if start in text and end in text:
        text = text[:text.index(start)] + block + text[text.index(end) + len(end):]
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    path.write_text(text)


def preferred_report(path: Path) -> Path:
    """Use the immutable v3 recomputation when one exists, otherwise the original."""
    corrected = path.with_name(path.stem + "-v3.json")
    return corrected if corrected.exists() else path


def freeze_payload() -> dict:
    from benchmark.tracecag_bench.reporting.json_report import implementation_sha256

    def git(*args: str) -> bytes:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True).stdout

    tracked_diff = git("diff", "--binary", "HEAD")
    untracked = git("ls-files", "--others", "--exclude-standard").decode().splitlines()
    source_suffixes = {".py", ".json", ".sh", ".html", ".md", ".tex", ".toml", ".yaml", ".yml"}
    untracked_hashes = {
        name: _sha((ROOT / name).read_bytes()) for name in sorted(untracked)
        if (ROOT / name).is_file() and Path(name).suffix.lower() in source_suffixes
        and not name.startswith(("reports/", "writing_outputs/", ".cache/", "output/"))
    }
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_head": git("rev-parse", "HEAD").decode().strip(),
        "git_dirty": bool(tracked_diff or untracked_hashes),
        "tracked_diff_sha256": _sha(tracked_diff),
        "untracked_files": untracked_hashes,
        "implementation_sha256": implementation_sha256(),
        "manifest_sha256": _sha(MANIFEST.read_bytes()),
        "dataset_sha256": _sha(DATASET.read_bytes()),
        "prompt_sha256": _sha(PROMPT.read_bytes()),
        "python": sys.executable,
        "python_prefix": sys.prefix,
    }


def preflight(out_dir: Path = STATE_DIR) -> dict:
    problems = []
    expected_prefix = (AI_SERVICE / "venv").resolve()
    if Path(sys.prefix).resolve() != expected_prefix:
        problems.append(f"wrong interpreter environment: {sys.prefix}; expected {expected_prefix}")
    for module in ("fastapi", "matplotlib", "seaborn", "httpx"):
        try:
            __import__(module)
        except ImportError:
            problems.append(f"missing Python dependency: {module}")
    if shutil.which("docker") is None:
        problems.append("docker CLI is missing")
    for path in (MANIFEST, DATASET, PROMPT, out_dir / "state.json"):
        if not path.exists():
            problems.append(f"missing required file: {path}")
    if problems:
        raise RuntimeError("preflight failed: " + "; ".join(problems))
    payload = freeze_payload()
    freeze = out_dir / "provenance" / "freeze.json"
    if freeze.exists():
        existing = _read(freeze)
        stable = ("git_head", "git_dirty", "untracked_files", "implementation_sha256",
                  "manifest_sha256", "dataset_sha256", "prompt_sha256", "python_prefix")
        changed = [key for key in stable if existing.get(key) != payload.get(key)]
        if changed:
            raise RuntimeError("provenance freeze already exists and the implementation changed: " + ", ".join(changed))
        payload = existing
    else:
        _write(freeze, payload)
    print(json.dumps(payload, indent=2))
    return payload


def _reader_policy(modes: list[str]) -> dict:
    from benchmark.tracecag_bench.catalog import MODES

    out = {}
    for name in modes:
        base = name.removesuffix("_forced")
        if base in MODES:
            mode = MODES[base]
            out[name] = {"reasoning": mode.reasoning, "allow_abstain": mode.allow_abstain,
                         "reasoning_budget": mode.reasoning_budget, "window": mode.top_k,
                         "force_answer": name.endswith("_forced")}
        else:
            out[name] = {"prompt": "HippoRAG2 StandardRAG", "force_answer": name.endswith("_forced"),
                         "allow_abstain": not name.endswith("_forced")}
    return out


def _recompute_retrieval(report: dict, dataset_path: Path) -> None:
    from benchmark.tracecag_bench.datasets.public_qa import load_public_qa
    from benchmark.tracecag_bench.metrics.retrieval import retrieval_metrics

    observations = report.get("observations") or []
    if report.get("protocol") != "public_qa" or not any(row.get("retrieval_trace") for row in observations):
        return
    samples = load_public_qa(dataset_path, dataset=str((report.get("dataset") or {}).get("name") or "musique_hipporag"), n=None, seed=42)
    sample_map = {sample.sample_id: sample for sample in samples}
    grouped: dict[str, list[dict[str, float]]] = {}
    for row in observations:
        if row.get("is_warm") or not row.get("retrieval_trace") or row.get("sample_id") not in sample_map:
            continue
        sample = sample_map[row["sample_id"]]
        grouped.setdefault(row["mode"], []).append(retrieval_metrics(
            row["retrieval_trace"], sample.supporting_titles,
            gold_answers=tuple(str(x) for x in row.get("gold_answers") or ()),
        ))
    import statistics
    for mode, rows in grouped.items():
        summary = (report.get("summaries") or {}).get(mode)
        if not summary:
            continue
        summary["retrieval"] = {
            key: statistics.mean(r[key] for r in rows if key in r)
            for key in {key for row in rows for key in row}
        }


def backfill_report(source: Path) -> Path | None:
    report = _read(source)
    rows = report.get("observations") or []
    if not rows or source.stem.endswith("-v3"):
        return None
    target = source.with_name(source.stem + "-v3.json")
    dataset = report.get("dataset") or {"name": "musique_hipporag"}
    dataset_path = Path(dataset.get("path") or DATASET)
    if not dataset_path.is_file():
        dataset_path = DATASET
    dataset = {**dataset, "path": str(dataset_path), "sha256": _sha(dataset_path.read_bytes())}
    modes = list(dict.fromkeys(str(row.get("mode")) for row in rows if row.get("mode")))
    config = dict(report.get("configuration") or {})
    config.setdefault("provider", "groq")
    config.setdefault("model", next((row.get("model") or row.get("observed_model") for row in rows if row.get("model") or row.get("observed_model")), "qwen/qwen3.8-27b"))
    config.setdefault("seed", report.get("seed", 42))
    config.setdefault("concurrency", report.get("concurrency") or 1)
    config.setdefault("arms", modes)
    fairness = report.get("fairness")
    if not isinstance(fairness, dict):
        forced = [{"from": mode, "to": mode + "_forced", "varying": {"force_answer": ["False", "True"]},
                   "n_varying": 1, "attributable": True} for mode in modes if mode + "_forced" in modes]
        base_modes = [mode for mode in modes if not mode.endswith("_forced")]
        fairness = {"baseline": modes[0] if modes else None, "comparisons": forced,
                    "all_attributable": len(base_modes) <= 1, "n_modes": len(modes),
                    "overall_varying": {"retrieval_policy": base_modes} if len(base_modes) > 1 else {}}
    sample_ids = list(dict.fromkeys(str(row.get("sample_id")) for row in rows if not row.get("is_warm") and row.get("sample_id") is not None))
    source_implementation = config.get("implementation_sha256")
    from benchmark.tracecag_bench.reporting.json_report import implementation_sha256
    prompt_hash = str((report.get("recipe") or {}).get("template_sha256") or _sha(PROMPT.read_bytes()))
    concurrency = report.get("sample_concurrency") or report.get("concurrency") or config.get("concurrency")
    if isinstance(concurrency, int):
        concurrency = {mode: concurrency for mode in modes}
    failures = {mode: sum(bool(row.get("error")) for row in rows if row.get("mode") == mode and not row.get("is_warm")) for mode in modes}
    totals = {mode: sum(1 for row in rows if row.get("mode") == mode and not row.get("is_warm")) for mode in modes}
    violations = [f"{mode}: {failures[mode]}/{totals[mode]} unanswered (>5%)" for mode in modes if totals[mode] and failures[mode] > 0.05 * totals[mode]]
    corrected = {
        **report, "schema_version": 3, "dataset": dataset, "configuration": config,
        "fairness": fairness, "sample_concurrency": concurrency,
        "run_validation": {"passed": not violations, "violations": violations, "max_error_rate": 0.05},
        "provenance": {
            "dataset_sha256": dataset["sha256"], "sample_ids_sha256": _json_sha(sample_ids),
            "configuration_sha256": _json_sha(config),
            "implementation_sha256": source_implementation or implementation_sha256(),
            "recomputed_by_implementation_sha256": implementation_sha256(),
            "prompt_sha256": prompt_hash, "provider": config["provider"], "model": config["model"], "seed": config["seed"],
            "concurrency": concurrency, "reader_policy": _reader_policy(modes),
            "source_report": {"path": str(source), "sha256": _sha(source.read_bytes())},
            "backfilled_fields": ["prompt_sha256", "configuration", "fairness"] if report.get("schema_version", 0) < 3 else [],
            "generated_by": "benchmark.research_readiness.recompute.v1",
        },
        "metric_revision": "unique_retrieval_documents_v3",
    }
    _recompute_retrieval(corrected, dataset_path)
    _write(target, corrected)
    return target


def recompute(out_dir: Path = STATE_DIR) -> dict:
    written = []
    for source in sorted((out_dir / "reports").glob("*.json")):
        target = backfill_report(source)
        if target:
            written.append(str(target.relative_to(out_dir)))
    result = {"schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(), "reports": written,
              "model_calls": 0, "note": "Original reports were not overwritten."}
    _write(out_dir / "reports" / "gold-offline-recompute.json", {**result, "observations": [{"mode": "offline", "sample_id": "recompute", "error": ""}],
                                                                  "run_validation": {"passed": True, "violations": []}})
    print(json.dumps(result, indent=2))
    return result


def _metric_bounds(value: object, path: str = "") -> list[str]:
    bad = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}" if path else key
            # The published-recipe compatibility field is explicitly a
            # percentage (e.g. 46.6), unlike report retrieval summaries which
            # are probabilities.  Keep it out of the [0,1] schema check.
            if child_path.startswith("retrieval_recall_at_5") or child_path.startswith("published."):
                continue
            if isinstance(child, (int, float)) and any(token in key for token in ("recall_at_", "precision_at_", "hit_at_", "all_support_at_", "ndcg_at_", "map_at_")):
                if not 0.0 <= float(child) <= 1.0:
                    bad.append(f"{child_path}={child}")
            else:
                bad.extend(_metric_bounds(child, child_path))
    elif isinstance(value, list):
        for i, child in enumerate(value):
            bad.extend(_metric_bounds(child, f"{path}[{i}]"))
    return bad


def readiness_payload(camp: Any) -> dict:
    try:
        from benchmark.campaign import DONE, validate_report
    except (ImportError, ModuleNotFoundError):  # tests import campaign.py directly because benchmark.py shadows the package
        from campaign import DONE, validate_report

    rows = []
    for unit in camp.units:
        role = unit.get("evidence_role")
        if not role:
            continue
        rec = camp.state.data["units"][unit["id"]]
        status, reason = rec["status"], rec.get("note") or ""
        report_path = camp.dir / unit["report"] if unit.get("report") else None
        preferred = preferred_report(report_path) if report_path else None
        readiness = "pending"
        if status == "blocked":
            readiness = "blocked"
        elif status == DONE:
            if preferred and preferred.exists():
                ok, reason = validate_report(preferred, provenance_required=bool(unit.get("provenance_required")))
                if ok and not _metric_bounds(_read(preferred)):
                    readiness = "valid"
                else:
                    readiness = "recompute" if unit.get("rerun_policy") == "offline_first" else "rerun"
            elif unit.get("report"):
                readiness, reason = "rerun", "report missing"
            else:
                readiness = "valid"
        elif status == "failed":
            readiness = "rerun"
        rows.append({"unit": unit["id"], "title": unit.get("title", unit["id"]), "evidence_role": role,
                     "readiness": readiness, "reason": reason, "est_tokens": int(unit.get("est_tokens") or 0),
                     "report": str(preferred.relative_to(camp.dir)) if preferred and preferred.exists() else unit.get("report"),
                     "rerun_policy": unit.get("rerun_policy", "if_invalid"), "supersedes": unit.get("supersedes") or [],
                     "invalidated_by": unit.get("invalidated_by") or []})
    counts = {name: sum(row["readiness"] == name for row in rows) for name in ("valid", "recompute", "rerun", "pending", "blocked")}
    gate_done = camp.state.data["units"].get("gold-readiness-gate", {}).get("status") == "done"
    return {"schema_version": 1, "generated_at": datetime.now(timezone.utc).isoformat(), "counts": counts,
            "gold_ready": gate_done and all(row["readiness"] == "valid" for row in rows if row["evidence_role"] == "headline"),
            "rows": rows}


def gate(out_dir: Path = STATE_DIR) -> dict:
    from benchmark.campaign import load_manifest, State, Campaign, Clock, validate_report

    manifest = load_manifest(MANIFEST)
    state = State(out_dir / "state.json", manifest, recover_running=False)
    camp = Campaign(manifest, state, Clock(), state_dir=out_dir)
    failures = []
    freeze_path = out_dir / "provenance" / "freeze.json"
    if not freeze_path.exists():
        failures.append("provenance freeze is missing")
    else:
        frozen, current = _read(freeze_path), freeze_payload()
        stable = ("git_head", "untracked_files", "implementation_sha256",
                  "manifest_sha256", "dataset_sha256", "prompt_sha256", "python_prefix")
        changed = [key for key in stable if frozen.get(key) != current.get(key)]
        if changed:
            failures.append("implementation changed after gold freeze: " + ", ".join(changed))
    reports = {}
    sample_hashes = {}
    for uid in HEADLINE_UNITS:
        unit = camp.by_id[uid]
        replacement = out_dir / "reports" / "gold-final-rerun.json" if uid == "final-n500" else None
        path = replacement if replacement and replacement.exists() else preferred_report(out_dir / unit["report"])
        ok, reason = validate_report(path, provenance_required=True)
        if not ok:
            failures.append(f"{uid}: {reason}")
            continue
        report = _read(path)
        if int(report.get("n") or max((s.get("n_total", 0) for s in (report.get("summaries") or {}).values()), default=0)) < 500:
            failures.append(f"{uid}: fewer than 500 samples")
        failures += [f"{uid}: {x}" for x in _metric_bounds(report)]
        by_mode: dict[str, list[dict]] = {}
        for row in report.get("observations") or []:
            if not row.get("is_warm"):
                by_mode.setdefault(str(row.get("mode")), []).append(row)
        for mode, rows in by_mode.items():
            eligible = [row for row in rows if not row.get("error")]
            measured = 0
            timed = 0
            for row in eligible:
                usage = row.get("llm_usage") or (row.get("retrieval_meta") or {}).get("llm_usage") or {}
                measured += bool(usage and usage.get("total_tokens") is not None)
                timed += bool(usage and usage.get("http_ms") is not None)
            floor = 0.95 * len(eligible)
            if measured < floor:
                failures.append(f"{uid}/{mode}: measured token coverage {measured}/{len(eligible)} <95%")
            if timed < floor:
                failures.append(f"{uid}/{mode}: provider-latency coverage {timed}/{len(eligible)} <95%")
        if uid == "hippo-reader-n500":
            offline = (report.get("three_axis") or {}).get("offline") or {}
            if not any((value or {}).get("total_tokens") for value in offline.values()):
                failures.append("hippo-reader-n500: one-time index token cost is missing")
        sample_hashes[uid] = report["provenance"]["sample_ids_sha256"]
        reports[uid] = {"path": str(path.relative_to(out_dir)), "sha256": _sha(path.read_bytes())}
    if len(set(sample_hashes.values())) > 1:
        failures.append(f"headline sample IDs differ: {sample_hashes}")
    for day, sess in state.data.get("sessions", {}).items():
        ids = set(sess.get("attempt_ids") or [])
        charged = sum(int(a.get("charged_tokens") or 0) for a in state.data.get("attempts", []) if a.get("attempt_id") in ids)
        if charged > int(sess.get("used") or 0):
            failures.append(f"{day}: attempt ledger {charged} exceeds session used {sess.get('used')}")
    result = {"schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(), "passed": not failures,
              "failures": failures, "reports": reports, "sample_ids_sha256": next(iter(sample_hashes.values()), None)}
    _write(out_dir / "reports" / "gold-readiness-gate.json", {**result, "observations": [{"mode": "gate", "sample_id": "gold", "error": "" if not failures else "; ".join(failures)}],
                                                               "run_validation": {"passed": not failures, "violations": failures}})
    print(json.dumps(result, indent=2))
    if failures:
        raise SystemExit(2)
    return result


def package(out_dir: Path = STATE_DIR) -> dict:
    gate_report = _read(out_dir / "reports" / "gold-readiness-gate.json")
    if not gate_report.get("passed"):
        raise RuntimeError("gold readiness gate has not passed")
    bundle = {"schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
              "freeze": _read(out_dir / "provenance" / "freeze.json"), "gate": gate_report,
              "reports": gate_report["reports"], "claims": {
                  "accuracy": "ready", "cost": "ready", "provider_latency": "ready",
                  "wall_latency": "only concurrency=1 runs", "hipporag_index_cost": "reported separately",
              }}
    bundle["bundle_sha256"] = _json_sha(bundle)
    _write(out_dir / "gold" / "bundle.json", bundle)
    _write(out_dir / "reports" / "gold-package.json", {**bundle, "observations": [{"mode": "package", "sample_id": "gold", "error": ""}],
                                                         "run_validation": {"passed": True, "violations": []}})
    lines = [
        "## Gold bundle tự động",
        "",
        f"- Trạng thái: **PASS**; bundle SHA-256 `{bundle['bundle_sha256']}`.",
        f"- Sample IDs SHA-256: `{gate_report.get('sample_ids_sha256')}`.",
        "- Report headline:",
        *[f"  - `{uid}` → `{meta['path']}` (`{meta['sha256']}`)" for uid, meta in gate_report["reports"].items()],
        "- Được phép kết luận F1/EM, token/câu và provider latency; wall latency chỉ từ run concurrency=1. Chi phí Hippo index báo riêng.",
    ]
    section = "\n".join(lines)
    _replace_generated(RUN_INDEX, "TRACE_CAG_GOLD", section)
    _replace_generated(SUMMARY_DOC, "TRACE_CAG_GOLD", section)
    print(json.dumps(bundle, indent=2))
    return bundle


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("preflight", "recompute", "gate", "package"))
    parser.add_argument("--out", type=Path, default=STATE_DIR)
    args = parser.parse_args()
    {"preflight": preflight, "recompute": recompute, "gate": gate, "package": package}[args.action](args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
