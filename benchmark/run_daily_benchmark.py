#!/usr/bin/env python3
"""Run one manually selected benchmark day and preserve auditable artifacts."""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess, sys
import shutil
import stat
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from tracecag_bench.catalog import PROFILES
from tracecag_bench.reporting.json_report import implementation_sha256
from tracecag_bench.kg.preflight import snapshot_sha256

# One name for the public-QA comparison profile, used by both the command it
# builds and the modes it expects back in the report.
PUBLIC_PROFILE = "fair_compare"

MODEL_ROOT = HERE.parent
DEFAULT_MANIFEST = HERE / "daily_benchmark_manifest.json"
DEFAULT_OUTPUT = MODEL_ROOT / "reports" / "benchmarks" / "daily"

def load_manifest(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text())
    nums = [item.get("day") for item in data.get("days", [])]
    if data.get("schema_version") != 2 or nums != list(range(1, len(nums) + 1)):
        raise ValueError("manifest requires schema_version=2 and consecutive days")
    return data

def sha256(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest

def status_path(output: Path, day: int) -> Path:
    return output / f"day-{day:02d}" / "status.json"

def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)

def public_command(entry: dict, defaults: dict, n: int, report: Path) -> list[str]:
    return [sys.executable, str(HERE / "benchmark.py"), "public-qa", "--dataset", entry["dataset"],
            "--profile", PUBLIC_PROFILE,
            "--n", str(n), "--seed", str(defaults["seed"]), "--cache-repeats", str(defaults["cache_repeats"]),
            "--evidence-mode", defaults["evidence_mode"], "--generation-policy", defaults["generation_policy"],
            "--provider", defaults["provider"], "--model", defaults["model"], "--no-allow-fallback",
            "--no-allow-degraded-provider", "--report-json", str(report)]

def drift_command(method: str, dataset: Path, report: Path, defaults: dict, n_clusters: int) -> list[str]:
    return [sys.executable, str(HERE / "benchmark.py"), "drift-safety", "--split", "test",
            "--dataset-path", str(dataset), "--n-clusters", str(n_clusters), "--mode", method,
            "--generation-policy", defaults["generation_policy"], "--provider", defaults["provider"],
            "--model", defaults["model"], "--no-allow-fallback", "--no-allow-degraded-provider",
            "--report-json", str(report)]

def build_plan(entry: dict, manifest: dict, day_dir: Path, report_override: Path | None = None, output_root: Path = DEFAULT_OUTPUT) -> list[dict]:
    workflow, defaults = entry["workflow"], manifest["defaults"]
    if workflow == "public_qa":
        final = report_override or day_dir / "raw" / f"{entry['id']}.json"
        pre = day_dir / "raw" / f"{entry['id']}-preflight.json"
        def public_stage(name: str, n: int, report: Path) -> dict[str, Any]:
            dataset_path = MODEL_ROOT / "datasets" / "benchmarks" / entry["dataset"] / "validation.jsonl"
            kg_snapshot = MODEL_ROOT / defaults["kg_snapshot"]
            observed_kg_sha256 = snapshot_sha256(kg_snapshot)
            if observed_kg_sha256 != defaults["kg_sha256"]:
                raise ValueError(
                    f"KG snapshot hash mismatch for {kg_snapshot}: "
                    f"expected {defaults['kg_sha256']}, observed {observed_kg_sha256}"
                )
            return {
                "name": name,
                "command": public_command(entry, defaults, n, report),
                "outputs": [report],
                "validator": "public",
                "environment": {
                    "TRACECAG_EXPECTED_KG_SHA256": defaults["kg_sha256"],
                    "TRACECAG_KG_SOURCE_SHA256": defaults["kg_sha256"],
                    "KUZU_USER_MASTERY_WRITES_ENABLED": "false",
                    "TRACECAG_KG_STRICT_SNAPSHOT": "true",
                    "TRACECAG_KG_SKIP_SYNC": "true",
                    "TRACECAG_USE_LEARNED_RANKER": "false",
                    "TRACECAG_BENCHMARK_FAIL_FAST": "true",
                    "TRACECAG_BENCHMARK_FAIL_ON_PROVIDER_ERROR": "true",
                },
                "kg_snapshot_source": kg_snapshot,
                "kg_snapshot_sha256": defaults["kg_sha256"],
                "expected_public": {
                    "dataset": entry["dataset"],
                    "dataset_sha256": sha256(dataset_path),
                    "observations": n * (2 * defaults["cache_repeats"] + 1),
                    "provider": defaults["provider"],
                    "model": defaults["model"],
                    "seed": defaults["seed"],
                    "cache_repeats": defaults["cache_repeats"],
                    "generation_policy": defaults["generation_policy"],
                    "evidence_mode": defaults["evidence_mode"],
                    # Derived from the profile, not restated. The literal list that
                    # stood here named the old profile's arms and silently disagreed
                    # with PROFILES the moment the arms were renamed.
                    "modes": sorted(PROFILES[PUBLIC_PROFILE]),
                    "implementation_sha256": implementation_sha256(),
                    "kg_sha256": defaults["kg_sha256"],
                    "kg_source_unchanged": True,
                    "kg_working_copy_isolated": True,
                    "kg_working_copy_pre_sha256": defaults["kg_sha256"],
                    "kg_working_copy_path_distinct": True,
                    "kg_working_copy_writable": True,
                    "suite_id": entry["id"],
                    "stage_id": name,
                },
            }
        return [
            public_stage("preflight", min(5, entry["n"]), pre),
            public_stage("full", entry["n"], final),
        ]
    dataset = MODEL_ROOT / manifest["driftbench_test"]
    results = day_dir / "raw"
    if workflow == "drift_methods":
        rows = [json.loads(line) for line in dataset.read_text().splitlines() if line.strip()]
        n_clusters = entry.get("n_clusters", len(rows))
        expected = sum(len(row.get("variants", [])) for row in rows[:n_clusters])
        kg_snapshot = MODEL_ROOT / defaults["kg_snapshot"]
        if snapshot_sha256(kg_snapshot) != defaults["kg_sha256"]:
            raise ValueError("KG snapshot hash mismatch for drift benchmark")
        stages = []
        for method in entry["methods"]:
            report = results / f"{method}.json"
            stages.append({"name": method, "command": drift_command(method, dataset, report, defaults, n_clusters),
                           "outputs": [report], "validator": "drift", "expected_drift": {
                               "mode": method, "observations": expected, "dataset_sha256": sha256(dataset),
                               "kg_sha256": defaults["kg_sha256"]},
                           "environment": {"TRACECAG_EXPECTED_KG_SHA256": defaults["kg_sha256"],
                                           "TRACECAG_KG_SOURCE_SHA256": defaults["kg_sha256"],
                                           "TRACECAG_BENCHMARK_FAIL_FAST": "true",
                                           "TRACECAG_BENCHMARK_FAIL_ON_PROVIDER_ERROR": "true",
                                           "KUZU_USER_MASTERY_WRITES_ENABLED": "false"},
                           "kg_snapshot_source": kg_snapshot, "kg_snapshot_sha256": defaults["kg_sha256"]})
        return stages
    if workflow == "drift_aggregation":
        reports = [output_root / f"day-{day:02d}" / "raw" / f"{method}.json"
                   for day in (5, 6) for method in manifest["days"][day - 1]["methods"]]
        summary = day_dir / "drift_summary.json"
        table = day_dir / "drift_results.tex"
        return [{"name": "aggregate_tables", "command": [sys.executable, str(HERE / "aggregate_drift.py"),
                "--out-json", str(summary), "--out-tex", str(table), *map(str, reports)],
                "outputs": [summary, table], "validator": "directory"}]
    raise ValueError(f"unknown workflow: {workflow}")

def valid_output(stage: dict) -> bool:
    if stage["validator"] == "exit": return True
    if not all(path.exists() for path in stage["outputs"]): return False
    try:
        if stage["validator"] == "public":
            report = json.loads(stage["outputs"][0].read_text())
            if report.get("run_validation", {}).get("passed") is not True:
                return False
            expected = stage.get("expected_public") or {}
            if not expected:
                return True
            config = report.get("configuration") or {}
            dataset = report.get("dataset") or {}
            actual = {
                "dataset": dataset.get("name"),
                "dataset_sha256": dataset.get("sha256"),
                "observations": len(report.get("observations") or []),
                "provider": config.get("provider"),
                "model": config.get("model"),
                "seed": config.get("seed"),
                "cache_repeats": config.get("cache_repeats"),
                "generation_policy": config.get("generation_policy"),
                "evidence_mode": config.get("evidence_mode"),
                "modes": sorted((report.get("summaries") or {}).keys()),
                "implementation_sha256": config.get("implementation_sha256"),
                "kg_sha256": (report.get("kg_preflight") or {}).get("source_sha256"),
                "kg_source_unchanged": (report.get("kg_runtime_provenance") or {}).get("source_unchanged"),
                "kg_working_copy_isolated": (report.get("kg_runtime_provenance") or {}).get("working_copy_isolated"),
                "kg_working_copy_pre_sha256": (report.get("kg_runtime_provenance") or {}).get("working_copy_pre_sha256"),
                "kg_working_copy_path_distinct": (report.get("kg_runtime_provenance") or {}).get("working_copy_path_distinct"),
                "kg_working_copy_writable": (report.get("kg_runtime_provenance") or {}).get("working_copy_writable"),
                "suite_id": report.get("suite_id"),
                "stage_id": report.get("stage_id"),
            }
            return all(actual.get(key) == value for key, value in expected.items())
        if stage["validator"] == "drift":
            report = json.loads(stage["outputs"][0].read_text())
            expected = stage.get("expected_drift") or {}
            provenance = report.get("kg_runtime_provenance") or {}
            return (report.get("run_validation", {}).get("passed") is True
                    and report.get("mode") == expected.get("mode")
                    and len(report.get("observations") or []) == expected.get("observations")
                    and report.get("dataset", {}).get("sha256") == expected.get("dataset_sha256")
                    and (report.get("kg_preflight") or {}).get("source_sha256") == expected.get("kg_sha256")
                    and provenance.get("working_copy_isolated") is True
                    and (expected.get("mode") != "tracecag_full"
                         or report.get("route_coverage_gate", {}).get("passed") is True))
        if stage["validator"] == "json": json.loads(stage["outputs"][0].read_text()); return True
        if stage["validator"] == "directory": return all(path.is_file() and path.stat().st_size for path in stage["outputs"])
    except (OSError, json.JSONDecodeError): return False
    return False

def collect(stage: dict) -> int:
    import shutil
    stage["target"].mkdir(parents=True, exist_ok=True)
    found = 0
    for source in stage["sources"]:
        for path in source.glob("*.jsonl"):
            shutil.copy2(path, stage["target"] / path.name); found += 1
    return 0 if found else 1

def make_owner_writable(root: Path) -> None:
    """Make only a disposable KG copy writable by its owner."""
    paths = [root]
    if root.is_dir():
        paths.extend(root.rglob("*"))
    for path in paths:
        mode = path.stat().st_mode
        additions = stat.S_IWUSR | (stat.S_IXUSR if path.is_dir() else 0)
        path.chmod(mode | additions)

def run_stage(stage: dict, log_path: Path, *, run_id: str | None = None, suite_id: str | None = None) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if stage.get("action") == "collect": return collect(stage)
    with log_path.open("w") as log:
        log.write("COMMAND " + json.dumps(stage["command"]) + "\n"); log.flush()
        environment = os.environ.copy()
        environment.update(stage.get("environment") or {})
        if run_id:
            environment["TRACECAG_RUN_ID"] = run_id
        environment["TRACECAG_STAGE_ID"] = stage["name"]
        if suite_id:
            environment["TRACECAG_SUITE_ID"] = suite_id
        source = stage.get("kg_snapshot_source")
        if not source:
            return subprocess.run(stage["command"], cwd=HERE, env=environment, stdout=log, stderr=subprocess.STDOUT, text=True, check=False).returncode
        source = Path(source)
        expected = str(stage.get("kg_snapshot_sha256") or "")
        observed = snapshot_sha256(source)
        if observed != expected:
            log.write(f"KG_SOURCE_HASH_MISMATCH expected={expected} observed={observed}\n")
            return 6
        if source.stat().st_mode & 0o222:
            log.write(f"KG_SOURCE_NOT_READ_ONLY path={source}\n")
            return 6
        if source.is_file():
            sidecars = [path for path in source.parent.glob(source.name + ".*") if path.is_file()]
            if sidecars:
                log.write("KG_SOURCE_NOT_CLEAN sidecars=" + json.dumps([str(path) for path in sidecars]) + "\n")
                return 6
        with TemporaryDirectory(prefix=f"tracecag-{stage['name']}-") as temporary:
            working_root = Path(temporary) / source.name
            if source.is_dir():
                shutil.copytree(source, working_root)
            else:
                shutil.copy2(source, working_root)
            make_owner_writable(working_root)
            working_path_distinct = working_root.resolve() != source.resolve()
            working_pre_hash = snapshot_sha256(working_root)
            working_writable = bool(working_root.stat().st_mode & stat.S_IWUSR)
            if not working_path_distinct or working_pre_hash != expected or not working_writable:
                log.write(
                    "KG_WORKING_COPY_INVALID "
                    + json.dumps({
                        "path_distinct": working_path_distinct,
                        "expected": expected,
                        "observed": working_pre_hash,
                        "owner_writable": working_writable,
                    })
                    + "\n"
                )
                return 6
            environment["KUZU_DB_PATH"] = str(working_root)
            environment["TRACECAG_KG_STRICT_SNAPSHOT"] = "true"
            environment["TRACECAG_KG_SKIP_SYNC"] = "true"
            rc = subprocess.run(stage["command"], cwd=HERE, env=environment, stdout=log, stderr=subprocess.STDOUT, text=True, check=False).returncode
            post_hash = snapshot_sha256(working_root)
            source_post_hash = snapshot_sha256(source)
            working_sidecars = sorted(str(path) for path in working_root.parent.glob(working_root.name + ".*") if path.is_file())
            source_unchanged = source_post_hash == expected
            working_copy_isolated = (
                source_unchanged
                and working_path_distinct
                and working_pre_hash == expected
                and working_writable
            )
            provenance = {
                "source_path": str(source),
                "source_sha256": observed,
                "source_post_sha256": source_post_hash,
                "source_unchanged": source_unchanged,
                "working_copy_path": str(working_root),
                "working_copy_path_distinct": working_path_distinct,
                "working_copy_pre_sha256": working_pre_hash,
                "working_copy_post_sha256": post_hash,
                "working_copy_writable": working_writable,
                "working_copy_mutated": post_hash != observed,
                "working_copy_isolated": working_copy_isolated,
                "working_sidecars": working_sidecars,
                "user_mastery_writes_enabled": False,
            }
            if stage.get("validator") in {"public", "drift"} and stage.get("outputs") and stage["outputs"][0].exists():
                report = json.loads(stage["outputs"][0].read_text())
                report["kg_runtime_provenance"] = provenance
                if not working_copy_isolated:
                    validation = report.setdefault("run_validation", {"passed": True, "violations": []})
                    validation["passed"] = False
                    validation.setdefault("violations", []).append("KG snapshot isolation contract failed")
                write_json(stage["outputs"][0], report)
            log.write("KG_RUNTIME_PROVENANCE " + json.dumps(provenance) + "\n")
            log.flush()
            return rc if working_copy_isolated else 7

def publish_progress(log_path: Path, output_path: Path) -> dict[str, Any] | None:
    """Validate terminal markers from a stage log and atomically publish progress."""
    if not log_path.exists():
        return None
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    from tracecag_bench.reporting.progress import ProgressError, parse_progress
    try:
        progress = parse_progress(log_path.read_text(encoding="utf-8").splitlines())
    except ProgressError:
        return None
    write_json(output_path, progress)
    return progress

def main() -> int:
    parser=argparse.ArgumentParser(); parser.add_argument("--day", required=True, type=int); parser.add_argument("--resume", action="store_true"); parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST); parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT); parser.add_argument("--report-json", type=Path); parser.add_argument("--dry-run", action="store_true"); args=parser.parse_args()
    manifest=load_manifest(args.manifest); entries={x["day"]:x for x in manifest["days"]}
    if args.day not in entries: parser.error(f"day must be one of {sorted(entries)}")
    previous=status_path(args.output_dir,args.day-1) if args.day>1 else None
    if previous and (not previous.exists() or json.loads(previous.read_text()).get("status")!="passed"): print(f"Day locked until {previous} is passed",file=sys.stderr); return 4
    day_dir=args.output_dir/f"day-{args.day:02d}"; plan=build_plan(entries[args.day],manifest,day_dir,args.report_json,args.output_dir)
    if args.dry_run:
        # Keep the original public-QA dry-run shape stable for operators/scripts.
        if entries[args.day]["workflow"] == "public_qa":
            payload = {stage["name"]: stage["command"] for stage in plan}
        else:
            payload = [{**stage, "outputs": [str(path) for path in stage["outputs"]],
                        "sources": [str(path) for path in stage.get("sources", [])]} for stage in plan]
        print(json.dumps(payload, default=str, indent=2)); return 0
    sp=status_path(args.output_dir,args.day)
    if sp.exists() and not args.resume: print(f"{sp} exists; use --resume",file=sys.stderr); return 5
    started = datetime.now(timezone.utc)
    run_id = f"day-{args.day:02d}-{started.strftime('%Y%m%dT%H%M%SZ')}"
    status={"schema_version":2,"day":args.day,"id":entries[args.day]["id"],"run_id":run_id,"status":"running","started_at":started.isoformat(),"stages":{},"error":None}; write_json(sp,status)
    gates={}
    for stage in plan:
        if stage.get("optional_gate") and not gates.get(stage["optional_gate"]): status["stages"][stage["name"]]={"status":"skipped","reason":"optional preflight failed"}; continue
        if args.resume and valid_output(stage): status["stages"][stage["name"]]={"status":"passed","resumed":True}; continue
        log_path=day_dir/"logs"/f"{stage['name']}.log"
        rc=run_stage(stage,log_path,run_id=run_id,suite_id=entries[args.day]["id"]); passed=rc==0 and valid_output(stage)
        progress=publish_progress(log_path,day_dir/"progress"/f"{stage['name']}.json")
        if stage.get("gate"): gates[stage["gate"]]=passed
        status["stages"][stage["name"]]={"status":"passed" if passed else ("skipped" if stage.get("optional") else "failed"),"return_code":rc,"progress_observations":len(progress["observations"]) if progress else 0}
        write_json(sp,status)
        if not passed and not stage.get("optional"): status.update(status="failed",error=f"{stage['name']} validation failed",finished_at=datetime.now(timezone.utc).isoformat()); write_json(sp,status); return 2
    artifacts=[]
    for stage in plan:
        for output in stage["outputs"]:
            if output.is_file(): artifacts.append(output)
            elif output.is_dir(): artifacts.extend(path for path in output.rglob("*") if path.is_file())
    checks={str(p):sha256(p) for p in artifacts}; (day_dir/"checksums.sha256").write_text("".join(f"{v}  {k}\n" for k,v in checks.items()))
    summary={"schema_version":2,"day":args.day,"dataset":entries[args.day]["id"],"status":"passed","artifacts":checks,"stages":status["stages"]}; write_json(day_dir/"summary.json",summary)
    status.update(status="passed",finished_at=datetime.now(timezone.utc).isoformat(),artifact_checksums=checks,error=None); write_json(sp,status); print(f"Passed: {day_dir/'summary.json'}"); return 0
if __name__=="__main__": raise SystemExit(main())
