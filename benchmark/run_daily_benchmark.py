#!/usr/bin/env python3
"""Run one manually selected benchmark day and preserve auditable artifacts."""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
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
            "--n", str(n), "--seed", str(defaults["seed"]), "--cache-repeats", str(defaults["cache_repeats"]),
            "--evidence-mode", defaults["evidence_mode"], "--generation-policy", defaults["generation_policy"],
            "--provider", defaults["provider"], "--model", defaults["model"], "--no-allow-fallback",
            "--no-allow-degraded-provider", "--report-json", str(report)]

def drift_command(method: str, dataset: Path, raw: Path, summary: Path, seed: int) -> list[str]:
    return [sys.executable, "-m", "eval.run_benchmark", "--method", method, "--test", str(dataset),
            "--out", str(raw), "--summary-out", str(summary), "--seed", str(seed)]

def build_plan(entry: dict, manifest: dict, day_dir: Path, report_override: Path | None = None, output_root: Path = DEFAULT_OUTPUT) -> list[dict]:
    workflow, defaults = entry["workflow"], manifest["defaults"]
    if workflow == "public_qa":
        final = report_override or day_dir / "raw" / f"{entry['id']}.json"
        pre = day_dir / "raw" / f"{entry['id']}-preflight.json"
        return [{"name": "preflight", "command": public_command(entry, defaults, min(5, entry["n"]), pre), "outputs": [pre], "validator": "public"},
                {"name": "full", "command": public_command(entry, defaults, entry["n"], final), "outputs": [final], "validator": "public"}]
    dataset = MODEL_ROOT / manifest["driftbench_test"]
    results = day_dir / "raw"
    if workflow == "drift_methods":
        stages = []
        for method in entry["methods"]:
            stages.append({"name": method, "command": drift_command(method, dataset, results/f"{method}.jsonl", results/f"{method}.summary.json", defaults["seed"]), "outputs": [results/f"{method}.jsonl", results/f"{method}.summary.json"], "validator": "drift"})
        if entry.get("optional_embedding"):
            stages.append({"name": "embedding_preflight", "command": [sys.executable, "-c", "from baselines.embedding_cache import preflight_embedding_model; preflight_embedding_model()"], "outputs": [], "validator": "exit", "optional": True, "gate": "embedding"})
            stages.append({"name": "embedding_cache", "command": drift_command("embedding_cache", dataset, results/"embedding_cache.jsonl", results/"embedding_cache.summary.json", defaults["seed"]), "outputs": [results/"embedding_cache.jsonl", results/"embedding_cache.summary.json"], "validator": "drift", "optional_gate": "embedding"})
        return stages
    if workflow == "threshold_and_aggregation":
        sweep = day_dir/"raw"/"threshold_sensitivity.json"
        combined = day_dir/"combined_results"
        return [{"name": "threshold_sensitivity", "command": [sys.executable, "-m", "eval.threshold_sensitivity", "--test", str(dataset), "--out", str(sweep)], "outputs": [sweep], "validator": "json"},
                {"name": "collect_results", "action": "collect", "sources": [output_root/"day-05"/"raw", output_root/"day-06"/"raw"], "target": combined, "outputs": [combined], "validator": "directory"},
                {"name": "aggregate_tables", "command": [sys.executable, "-m", "eval.export_tables", "--results", str(combined), "--out", str(day_dir/"paper_tables")], "outputs": [day_dir/"paper_tables"], "validator": "directory"}]
    raise ValueError(f"unknown workflow: {workflow}")

def valid_output(stage: dict) -> bool:
    if stage["validator"] == "exit": return True
    if not all(path.exists() for path in stage["outputs"]): return False
    try:
        if stage["validator"] == "public": return json.loads(stage["outputs"][0].read_text()).get("run_validation", {}).get("passed") is True
        if stage["validator"] == "drift":
            rows = [line for line in stage["outputs"][0].read_text().splitlines() if line.strip()]
            summary = json.loads(stage["outputs"][1].read_text())
            return bool(rows) and "metrics" in summary and "run" in summary
        if stage["validator"] == "json": json.loads(stage["outputs"][0].read_text()); return True
        if stage["validator"] == "directory": return stage["outputs"][0].is_dir() and any(stage["outputs"][0].iterdir())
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

def run_stage(stage: dict, log_path: Path, *, run_id: str | None = None, suite_id: str | None = None) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if stage.get("action") == "collect": return collect(stage)
    with log_path.open("w") as log:
        log.write("COMMAND " + json.dumps(stage["command"]) + "\n"); log.flush()
        environment = os.environ.copy()
        if run_id:
            environment["TRACECAG_RUN_ID"] = run_id
        environment["TRACECAG_STAGE_ID"] = stage["name"]
        if suite_id:
            environment["TRACECAG_SUITE_ID"] = suite_id
        return subprocess.run(stage["command"], cwd=MODEL_ROOT/"tracecag_benchmark", env=environment, stdout=log, stderr=subprocess.STDOUT, text=True, check=False).returncode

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
