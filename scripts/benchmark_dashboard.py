#!/usr/bin/env python3
"""Live local dashboard for TRACE-CAG benchmark artifacts.

Serves a zero-dependency web UI that reads the existing benchmark reports,
tails logs while a run is active, and exports paper-ready SVG/PNG/CSV figures.
"""
from __future__ import annotations

import argparse
import html as html_lib
import json
import math
import random
import re
import shlex
import sys
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import threading
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlparse

from benchmark_figures import canonical_hash, publish_figures


ROOT = Path(__file__).resolve().parents[1]
ACCEPTED_ROUTES = {"L0", "L1_reuse", "L1_patch"}
METHOD_LABELS = {
    "l2_only": "L2 only",
    "exact_cache": "Exact cache",
    "semantic_cache": "Semantic cache",
    "trace_no_pcc": "TRACE-CAG w/o PCC",
    "trace_no_scar": "TRACE-CAG w/o SCAR",
    "full_tracecag": "Full TRACE-CAG",
    "cert_v2_full": "TRACE-CAG certificate",
    "cert_v2_exact": "Exact text cache",
    "cert_v2_semantic": "Lexical overlap cache",
    "cert_v2_state_semantic": "State semantic cache",
    "cert_v2_no_pcc": "TRACE-CAG w/o certificate",
    "cert_v2_no_graph": "TRACE-CAG w/o graph scope",
    "cert_v2_no_scar": "TRACE-CAG w/o SCAR",
    "driftbench_legacy_after_cert": "Legacy DriftBench after certificate",
    "cag_vanilla": "Vanilla CAG",
    "hipporag_proxy": "HippoRAG proxy",
    "graphcag_rapid": "GraphCAG rapid",
}
MODE_ORDER = ("cag_vanilla", "hipporag_proxy", "graphcag_rapid")
RUN_LOCK = threading.Lock()
ACTIVE_RUN: dict | None = None
FIGURE_LOCK = threading.Lock()
FIGURE_CACHE: dict[str, object] = {"signature": None, "manifest": None}
FIGURE_LIVE_STATE: dict[str, object] = {"count": 0, "first_pending_at": None}
RUN_PRESETS = {
    "public_hotpotqa_smoke": {
        "label": "Public QA HotpotQA",
        "description": "Fast live comparison on HotpotQA.",
        "default_n": 8,
        "args": ["public-qa", "--dataset", "hotpotqa", "--n", "{n}", "--seed", "42", "--profile", "public_cag_compare"],
    },
    "public_2wiki_smoke": {
        "label": "Public QA 2Wiki",
        "description": "Fast live comparison on 2WikiMultihopQA.",
        "default_n": 8,
        "args": ["public-qa", "--dataset", "2wikimultihopqa", "--n", "{n}", "--seed", "42", "--profile", "public_cag_compare"],
    },
    "drift_safety_smoke": {
        "label": "Drift safety",
        "description": "PCC/SCAR drift validation slice.",
        "default_n_clusters": 8,
        "args": ["drift-safety", "--split", "test", "--n-clusters", "{n_clusters}", "--mode", "tracecag_rapid"],
    },
    "all_smoke": {
        "label": "All protocols smoke",
        "description": "Small all-protocol run for end-to-end monitoring.",
        "default_n": 6,
        "default_n_clusters": 6,
        "args": ["all", "--n", "{n}", "--n-clusters", "{n_clusters}", "--seed", "42", "--profile", "public_cag_compare"],
    },
}
SAMPLE_RE = re.compile(
    r"sample\[(?P<sample>\d+)\]\s+mode=(?P<mode>\S+).*?"
    r"EM=(?P<em>[0-9.]+).*?F1=(?P<f1>[0-9.]+).*?"
    r"cache=(?P<cache>\S+).*?lat=(?P<lat>\d+)ms(?P<rest>.*)"
)
SAMPLE_FIELD_RE = re.compile(r"\b(?P<key>pt|ct|tok|cached|usage|provider|model)=(?P<value>\S+)")
TIME_PREFIX_RE = re.compile(r"^(?P<time>\d{2}:\d{2}:\d{2})")
RUN_START_RE = re.compile(r"run start\s+dataset=(?P<dataset>\S+)\s+n=(?P<n>\d+)")
MODE_DONE_RE = re.compile(r"mode done\s+(?P<mode>\S+)\s+n=(?P<n>\d+)\s+elapsed=(?P<elapsed>[0-9.]+)s")
PROGRESS_PREFIX = "TRACECAG_PROGRESS "


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def rel(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    except (OSError, json.JSONDecodeError):
        return rows
    return rows


def div(num: float, den: float) -> float:
    return round(num / den, 4) if den else 0.0


def as_int(value: object) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def as_float(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def wilson_ci(successes: int, total: int, z: float = 1.96) -> list[float] | None:
    if total <= 0:
        return None
    phat = successes / total
    denom = 1 + z * z / total
    center = (phat + z * z / (2 * total)) / denom
    margin = z * math.sqrt((phat * (1 - phat) + z * z / (4 * total)) / total) / denom
    return [round(max(0.0, center - margin), 6), round(min(1.0, center + margin), 6)]


def route_dist(rows: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        route = str(row.get("route") or "unknown")
        counts[route] = counts.get(route, 0) + 1
    return counts


def token_summary_from_rows(rows: list[dict]) -> dict:
    prompt_tokens = sum(as_int(row.get("prompt_tokens")) for row in rows)
    completion_tokens = sum(as_int(row.get("completion_tokens")) for row in rows)
    total_tokens = sum(as_int(row.get("total_tokens")) for row in rows)
    cached_tokens = sum(as_int(row.get("cached_tokens")) for row in rows)
    effective_prompt_tokens = sum(
        as_float(row.get("effective_prompt_tokens"))
        or max(0.0, as_int(row.get("prompt_tokens")) - 0.5 * as_int(row.get("cached_tokens")))
        for row in rows
    )
    usage_sources = sorted({str(row.get("usage_source") or "") for row in rows if row.get("usage_source")})
    providers = sorted({
        str(row.get("observed_provider") or row.get("llm_provider") or "")
        for row in rows
        if row.get("observed_provider") or row.get("llm_provider")
    })
    return {
        "prompt_tokens_total": prompt_tokens,
        "completion_tokens_total": completion_tokens,
        "total_tokens_total": total_tokens,
        "cached_tokens_total": cached_tokens,
        "effective_prompt_tokens_total": round(effective_prompt_tokens, 2),
        "prompt_cache_token_rate": div(cached_tokens, prompt_tokens),
        "prompt_discount_savings_rate": div(prompt_tokens - effective_prompt_tokens, prompt_tokens),
        "usage_sources": usage_sources,
        "observed_providers": providers,
        "groq_tokens_total": sum(
            as_int(row.get("total_tokens"))
            for row in rows
            if str(row.get("observed_provider") or row.get("llm_provider") or "").lower() == "groq"
        ),
    }


def compute_drift_metrics(rows: list[dict]) -> dict:
    cases = [r for r in rows if r.get("safety_label") != "uncertain"]
    accepted = [r for r in cases if r.get("route") in ACCEPTED_ROUTES]
    safe = [r for r in cases if r.get("safety_label") == "safe"]
    unsafe = [r for r in cases if r.get("safety_label") == "unsafe"]
    accepted_safe = [r for r in accepted if r.get("safety_label") == "safe"]
    accepted_unsafe = [r for r in accepted if r.get("safety_label") == "unsafe"]
    fallback = [r for r in cases if r.get("route") == "L2"]
    patchable = [r for r in safe if r.get("expected_route") == "L1_patch"]
    patched = [r for r in patchable if r.get("route") == "L1_patch"]
    route_correct = sum(1 for r in cases if r.get("route") == r.get("expected_route"))
    latencies = [float(r["latency_ms"]) for r in cases if r.get("latency_ms") is not None]
    by_drift: dict[str, dict] = {}
    for drift in sorted({str(r.get("drift_type") or "unknown") for r in cases}):
        subset = [r for r in cases if str(r.get("drift_type") or "unknown") == drift]
        subset_accepted = [r for r in subset if r.get("route") in ACCEPTED_ROUTES]
        subset_unsafe = [r for r in subset if r.get("safety_label") == "unsafe"]
        subset_unsafe_accepted = [r for r in subset_accepted if r.get("safety_label") == "unsafe"]
        by_drift[drift] = {
            "n": len(subset),
            "n_unsafe": len(subset_unsafe),
            "n_unsafe_accepted": len(subset_unsafe_accepted),
            "route_dist": route_dist(subset),
            "route_accuracy": div(sum(1 for r in subset if r.get("route") == r.get("expected_route")), len(subset)),
            "unsafe_acceptance_rate": div(len(subset_unsafe_accepted), len(subset_unsafe)),
        }
    return {
        "n_total": len(cases),
        "n_accepted": len(accepted),
        "n_safe": len(safe),
        "n_unsafe": len(unsafe),
        "n_patchable": len(patchable),
        "safe_reuse_precision": div(len(accepted_safe), len(accepted)),
        "admissible_recall": div(len(accepted_safe), len(safe)),
        "unsafe_acceptance_rate": div(len(accepted_unsafe), len(unsafe)),
        "fallback_rate": div(len(fallback), len(cases)),
        "patch_rate": div(len(patched), len(patchable)),
        "route_accuracy": div(route_correct, len(cases)),
        "ci95": {
            "safe_reuse_precision": wilson_ci(len(accepted_safe), len(accepted)),
            "admissible_recall": wilson_ci(len(accepted_safe), len(safe)),
            "unsafe_acceptance_rate": wilson_ci(len(accepted_unsafe), len(unsafe)),
            "fallback_rate": wilson_ci(len(fallback), len(cases)),
            "patch_rate": wilson_ci(len(patched), len(patchable)),
            "route_accuracy": wilson_ci(route_correct, len(cases)),
        },
        "mean_latency_ms": round(mean(latencies), 2),
        "p50_latency_ms": round(percentile(latencies, 0.50), 2),
        "p95_latency_ms": round(percentile(latencies, 0.95), 2),
        "by_drift_type": by_drift,
    }


def summarize_mode_rows(rows: list[dict]) -> dict:
    def avg(key: str) -> float:
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        return mean(vals)

    latencies = [float(r["latency_ms"]) for r in rows if r.get("latency_ms") is not None]
    failures = sorted(rows, key=lambda r: float(r.get("token_f1") or 0.0))[:5]
    return {
        "retrieval_quality": {
            "recall_at_1": avg("recall_at_1"),
            "recall_at_3": avg("recall_at_3"),
            "recall_at_5": avg("recall_at_5"),
            "mrr_at_5": avg("mrr_at_5"),
            "exact_match": avg("exact_match"),
            "token_f1": avg("token_f1"),
            "rouge_l_f1": avg("rouge_l_f1"),
            "bleu1": avg("bleu1"),
        },
        "reuse_controller": {
            "cache_hit_rate": div(sum(1 for r in rows if r.get("cache_hit")), len(rows)),
            "l0_rate": div(sum(1 for r in rows if r.get("cache_layer") == "L0"), len(rows)),
            "l1_rate": div(sum(1 for r in rows if str(r.get("cache_layer")).startswith("L1")), len(rows)),
        },
        "latency": {
            "mean_ms": round(mean(latencies), 2),
            "p50_ms": round(percentile(latencies, 0.50), 2),
            "p95_ms": round(percentile(latencies, 0.95), 2),
        },
        "tokens": token_summary_from_rows(rows),
        "worst_examples": [
            {
                "query": str(r.get("query") or ""),
                "prediction": str(r.get("prediction") or ""),
                "references": r.get("references") or [],
                "token_f1": r.get("token_f1"),
                "latency_ms": r.get("latency_ms"),
            }
            for r in failures
        ],
    }


def sign_test_p(wins: int, losses: int) -> float | None:
    n = wins + losses
    if n == 0:
        return None
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, round(2 * tail, 6))


def bootstrap_ci(deltas: list[float], iterations: int = 1000) -> list[float] | None:
    if not deltas:
        return None
    rng = random.Random(20260708)
    means = []
    for _ in range(iterations):
        sample = [deltas[rng.randrange(len(deltas))] for _ in deltas]
        means.append(mean(sample))
    return [round(percentile(means, 0.025), 6), round(percentile(means, 0.975), 6)]


def paired_stats(mode_results: dict, target: str, baseline: str, metric: str) -> dict | None:
    target_rows = mode_results.get(target) or []
    baseline_rows = mode_results.get(baseline) or []
    if not target_rows or not baseline_rows:
        return None

    def keyed(rows: list[dict]) -> dict[str, dict]:
        sample_ids = [str(row.get("sample_id") or "") for row in rows]
        if all(sample_ids) and len(set(sample_ids)) == len(sample_ids):
            return dict(zip(sample_ids, rows))
        queries = [str(row.get("query") or "") for row in rows]
        if all(queries) and len(set(queries)) == len(queries):
            return dict(zip(queries, rows))
        return {str(index): row for index, row in enumerate(rows)}

    left = keyed(target_rows)
    right = keyed(baseline_rows)
    deltas: list[float] = []
    for key in sorted(left.keys() & right.keys()):
        if left[key].get(metric) is None or right[key].get(metric) is None:
            continue
        deltas.append(float(left[key][metric]) - float(right[key][metric]))
    if not deltas:
        return None
    lower_is_better = metric == "latency_ms"
    wins = sum(1 for d in deltas if (d < 0 if lower_is_better else d > 0))
    losses = sum(1 for d in deltas if (d > 0 if lower_is_better else d < 0))
    ties = len(deltas) - wins - losses
    return {
        "target": target,
        "baseline": baseline,
        "metric": metric,
        "n": len(deltas),
        "mean_delta": round(mean(deltas), 6),
        "median_delta": round(percentile(deltas, 0.50), 6),
        "ci95": bootstrap_ci(deltas),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "sign_test_p": sign_test_p(wins, losses),
        "better": "lower" if lower_is_better else "higher",
    }


def keyed_rows(rows: list[dict]) -> dict[str, dict]:
    for fields in (("request_id",), ("cluster_id", "drift_type"), ("query",)):
        keys = [":".join(str(row.get(field) or "") for field in fields) for row in rows]
        if all(keys) and len(set(keys)) == len(keys):
            return dict(zip(keys, rows))
    return {str(index): row for index, row in enumerate(rows)}


def drift_metric_value(row: dict, metric: str) -> float | None:
    if metric == "route_accuracy":
        return float(row.get("route") == row.get("expected_route"))
    if metric == "unsafe_acceptance_rate":
        if row.get("safety_label") != "unsafe":
            return None
        return float(row.get("route") in ACCEPTED_ROUTES)
    if metric == "admissible_recall":
        if row.get("safety_label") != "safe":
            return None
        return float(row.get("route") in ACCEPTED_ROUTES)
    if metric == "latency_ms":
        return float(row["latency_ms"]) if row.get("latency_ms") is not None else None
    return None


def paired_drift_stats(rows_by_method: dict[str, list[dict]], target: str, baseline: str, metric: str) -> dict | None:
    left = keyed_rows(rows_by_method.get(target) or [])
    right = keyed_rows(rows_by_method.get(baseline) or [])
    deltas: list[float] = []
    for key in sorted(left.keys() & right.keys()):
        target_value = drift_metric_value(left[key], metric)
        baseline_value = drift_metric_value(right[key], metric)
        if target_value is None or baseline_value is None:
            continue
        deltas.append(target_value - baseline_value)
    if not deltas:
        return None
    lower_is_better = metric in {"unsafe_acceptance_rate", "latency_ms"}
    wins = sum(1 for delta in deltas if (delta < 0 if lower_is_better else delta > 0))
    losses = sum(1 for delta in deltas if (delta > 0 if lower_is_better else delta < 0))
    return {
        "target": target,
        "baseline": baseline,
        "metric": metric,
        "n": len(deltas),
        "mean_delta": round(mean(deltas), 6),
        "median_delta": round(percentile(deltas, 0.50), 6),
        "ci95": bootstrap_ci(deltas),
        "wins": wins,
        "ties": len(deltas) - wins - losses,
        "losses": losses,
        "sign_test_p": sign_test_p(wins, losses),
        "better": "lower" if lower_is_better else "higher",
    }


def driftbench_summary(root: Path) -> dict:
    result_dir = root / "tracecag_benchmark" / "results"
    methods = []
    rows_by_method: dict[str, list[dict]] = {}
    drift_types: set[str] = set()
    for path in sorted(result_dir.glob("*.jsonl")):
        rows = read_jsonl(path)
        # The dashboard's main research view is the clean certificate-v2 smoke
        # suite. Legacy 122/123-row compatibility outputs must never be mixed
        # into the same chart or confidence intervals.
        request_ids = [str(row.get("request_id") or "") for row in rows]
        if not path.stem.startswith("cert_v2_") or len(rows) != 24 or not all(request_ids) or len(set(request_ids)) != 24:
            continue
        rows_by_method[path.stem] = rows
        metrics = compute_drift_metrics(rows)
        drift_types.update(metrics["by_drift_type"].keys())
        methods.append(
            {
                "id": path.stem,
                "label": METHOD_LABELS.get(path.stem, path.stem),
                "path": rel(path, root),
                "mtime": path.stat().st_mtime,
                "rows": len(rows),
                "metrics": metrics,
            }
        )
    methods.sort(key=lambda item: item["metrics"].get("route_accuracy", 0), reverse=True)
    target = "cert_v2_full" if "cert_v2_full" in rows_by_method else "full_tracecag"
    comparisons = []
    for baseline in (
        "cert_v2_exact",
        "cert_v2_semantic",
        "cert_v2_state_semantic",
        "cert_v2_no_pcc",
        "exact_cache",
        "semantic_cache",
        "trace_no_pcc",
    ):
        if baseline not in rows_by_method or baseline == target:
            continue
        for metric in ("route_accuracy", "unsafe_acceptance_rate", "admissible_recall", "latency_ms"):
            stat = paired_drift_stats(rows_by_method, target, baseline, metric)
            if stat:
                comparisons.append(stat)
    return {
        "path": rel(result_dir, root),
        "methods": methods,
        "drift_types": sorted(drift_types),
        "comparisons": comparisons,
    }


def publicqa_summary(root: Path) -> dict:
    stage_dir = root / "reports" / "stage2_publicqa"
    runs = []
    for path in sorted(stage_dir.glob("*.json")):
        if path.stem.endswith("-provider") or path.stem.endswith("-application"):
            continue
        report = read_json(path)
        if not report:
            continue
        app = read_json(path.with_name(path.stem + "-application.json"))
        provider = read_json(path.with_name(path.stem + "-provider.json"))
        mode_results = report.get("mode_results") or {}
        mode_ids = sorted(mode_results, key=lambda m: MODE_ORDER.index(m) if m in MODE_ORDER else 99)
        modes = []
        for mode in mode_ids:
            rows = mode_results.get(mode) or []
            computed = summarize_mode_rows(rows)
            app_summary = (app.get("summaries") or {}).get(mode) or {}
            provider_summary = (provider.get("summaries") or {}).get(mode) or {}
            modes.append(
                {
                    "id": mode,
                    "label": METHOD_LABELS.get(mode, mode),
                    "n": len(rows),
                    "quality": app_summary.get("retrieval_quality") or computed["retrieval_quality"],
                    "reuse": app_summary.get("reuse_controller") or computed["reuse_controller"],
                    "latency": app_summary.get("latency") or computed["latency"],
                    "provider": provider_summary,
                    "tokens": provider_summary or computed["tokens"],
                    "worst_examples": computed["worst_examples"],
                }
            )
        comparisons = []
        if "graphcag_rapid" in mode_results:
            for baseline in ("cag_vanilla", "hipporag_proxy"):
                if baseline not in mode_results:
                    continue
                for metric in ("token_f1", "exact_match", "recall_at_5", "latency_ms"):
                    stat = paired_stats(mode_results, "graphcag_rapid", baseline, metric)
                    if stat:
                        comparisons.append(stat)
        runs.append(
            {
                "id": path.stem,
                "path": rel(path, root),
                "dataset": report.get("dataset_preset") or Path(str(report.get("dataset") or path.stem)).stem,
                "n": report.get("n"),
                "profile": report.get("comparison_profile"),
                "provider": report.get("llm_provider"),
                "model": report.get("groq_model"),
                "mtime": path.stat().st_mtime,
                "modes": modes,
                "comparisons": comparisons,
                "state_drift": report.get("state_drift_metrics") or {},
            }
        )
    runs.sort(key=lambda item: item["mtime"], reverse=True)
    return {"path": rel(stage_dir, root), "runs": runs}


def log_lines(path: Path) -> list[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []


def seconds_of_day(value: str) -> int:
    hour, minute, second = [int(part) for part in value.split(":")]
    return hour * 3600 + minute * 60 + second


def parse_log(path: Path, root: Path, limit: int = 220) -> dict:
    all_lines = log_lines(path)
    lines = all_lines[-limit:]
    progress: dict[str, dict] = {}
    samples: list[dict] = []
    run_info: dict[str, str | int] = {}
    events = {"errors": 0, "warnings": 0, "throttle_waits": 0}
    trace_progress: list[dict] = []
    for line in all_lines:
        if PROGRESS_PREFIX in line:
            try:
                marker = json.loads(line.split(PROGRESS_PREFIX, 1)[1])
                if marker.get("record_type") == "terminal_sample":
                    trace_progress.append(marker)
            except json.JSONDecodeError:
                pass
        if " ERROR " in line:
            events["errors"] += 1
        if " WARN" in line or " WARNING " in line:
            events["warnings"] += 1
        if "throttle" in line.lower():
            events["throttle_waits"] += 1
        start = RUN_START_RE.search(line)
        if start:
            run_info = {"dataset": start.group("dataset"), "n": int(start.group("n"))}
        sample = SAMPLE_RE.search(line)
        if sample:
            mode = sample.group("mode")
            fields = {match.group("key"): match.group("value") for match in SAMPLE_FIELD_RE.finditer(sample.group("rest") or "")}
            total_tokens = as_int(fields.get("tok"))
            time_match = TIME_PREFIX_RE.search(line)
            entry = progress.setdefault(
                mode,
                {"mode": mode, "seen": 0, "n": run_info.get("n", 0), "done": False, "mean_f1": 0.0, "mean_latency_ms": 0.0},
            )
            seen = max(int(entry["seen"]), int(sample.group("sample")) + 1)
            entry["seen"] = seen
            entry["n"] = entry["n"] or run_info.get("n", seen)
            entry.setdefault("_f1", []).append(float(sample.group("f1")))
            entry.setdefault("_lat", []).append(float(sample.group("lat")))
            entry.setdefault("_tok", []).append(total_tokens)
            samples.append(
                {
                    "time": time_match.group("time") if time_match else "",
                    "t": seconds_of_day(time_match.group("time")) if time_match else len(samples),
                    "sample": int(sample.group("sample")),
                    "mode": mode,
                    "em": float(sample.group("em")),
                    "f1": float(sample.group("f1")),
                    "cache": sample.group("cache"),
                    "latency_ms": int(sample.group("lat")),
                    "prompt_tokens": as_int(fields.get("pt")),
                    "completion_tokens": as_int(fields.get("ct")),
                    "total_tokens": total_tokens,
                    "cached_tokens": as_int(fields.get("cached")),
                    "usage_source": fields.get("usage") or "",
                    "observed_provider": "" if fields.get("provider") == "n/a" else fields.get("provider", ""),
                    "observed_model": "" if fields.get("model") == "n/a" else fields.get("model", ""),
                }
            )
        done = MODE_DONE_RE.search(line)
        if done:
            mode = done.group("mode")
            entry = progress.setdefault(mode, {"mode": mode, "seen": 0, "n": 0})
            entry["done"] = True
            entry["seen"] = int(done.group("n"))
            entry["n"] = int(done.group("n"))
            entry["elapsed_s"] = float(done.group("elapsed"))
    clean_progress = []
    for entry in progress.values():
        f1_vals = entry.pop("_f1", [])
        lat_vals = entry.pop("_lat", [])
        tok_vals = entry.pop("_tok", [])
        entry["mean_f1"] = round(mean(f1_vals), 4) if f1_vals else entry.get("mean_f1", 0.0)
        entry["mean_latency_ms"] = round(mean(lat_vals), 1) if lat_vals else entry.get("mean_latency_ms", 0.0)
        entry["total_tokens"] = sum(tok_vals) if tok_vals else entry.get("total_tokens", 0)
        clean_progress.append(entry)
    clean_progress.sort(key=lambda item: MODE_ORDER.index(item["mode"]) if item["mode"] in MODE_ORDER else 99)
    stat = path.stat()
    return {
        "name": rel(path, root),
        "mtime": stat.st_mtime,
        "size": stat.st_size,
        "run": run_info,
        "events": events,
        "progress": clean_progress,
        "trace_progress": trace_progress,
        "samples": samples[-1200:],
        "tokens": token_summary_from_rows(samples),
        "tail": lines,
    }


def logs_summary(root: Path) -> dict:
    logs = sorted((root / "reports").glob("**/*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    items = [{"name": rel(p, root), "mtime": p.stat().st_mtime, "size": p.stat().st_size} for p in logs]
    latest = parse_log(logs[0], root) if logs else None
    return {"items": items, "latest": latest}


def paper_assets(root: Path) -> list[dict]:
    paths = []
    paths.extend((root / "tracecag_benchmark" / "paper_tables").glob("*.tex"))
    paths.extend((root / "reports" / "benchmark_dashboard_assets").glob("*"))
    paths.extend((root / "docs").glob("*.png"))
    paths.extend((root / "unified_lora_adapter").glob("*.png"))
    return [
        {"path": rel(path, root), "mtime": path.stat().st_mtime, "size": path.stat().st_size}
        for path in sorted(paths)
        if path.is_file()
    ]


def source_basis() -> list[dict]:
    return [
        {
            "name": "RAG",
            "metric_lesson": "Report answer quality plus retrieval quality; provenance and knowledge updates are core RAG concerns.",
            "url": "https://arxiv.org/abs/2005.11401",
        },
        {
            "name": "CAG",
            "metric_lesson": "Measure latency and retrieval-error reduction, not only answer quality.",
            "url": "https://arxiv.org/abs/2412.15605",
        },
        {
            "name": "GraphRAG / KG-RAG",
            "metric_lesson": "Separate retrieval/organization effects from final generation quality on multi-hop QA.",
            "url": "https://arxiv.org/abs/2404.16130",
        },
        {
            "name": "HippoRAG",
            "metric_lesson": "Include speed and cost claims beside multi-hop QA gains.",
            "url": "https://arxiv.org/abs/2405.14831",
        },
        {
            "name": "CacheRAG",
            "metric_lesson": "Cache reuse needs plan/retrieval safety rates, not just hit rate.",
            "url": "https://arxiv.org/abs/2604.26176",
        },
        {
            "name": "FreshCache",
            "metric_lesson": "Freshness-aware cache work motivates stale/error-rate tracking under evidence drift.",
            "url": "https://arxiv.org/abs/2607.04281",
        },
    ]


def recommendations() -> list[dict]:
    return [
        {
            "title": "Use paired statistics before paper claims",
            "detail": "Gate each GraphCAG-vs-baseline claim with paired bootstrap CI and sign-test p-value.",
        },
        {
            "title": "Slice failures by drift type and cache decision",
            "detail": "Route errors are easier to fix when grouped by drift_type, expected_route, route, and pcc_reasons.",
        },
        {
            "title": "Keep application cache and provider cache separate",
            "detail": "Do not average GraphCAG reuse metrics with serving-layer prompt-cache accounting.",
        },
        {
            "title": "Track run provenance",
            "detail": "Record dataset hash, provider, model, RPM, seed, cache repeats, and degraded-provider flags.",
        },
        {
            "title": "Add regression thresholds",
            "detail": "Fail a run when unsafe acceptance rises, route accuracy drops, or latency p95 blows past budget.",
        },
        {
            "title": "Build a failure review queue",
            "detail": "Promote lowest-F1 or highest-risk samples into a small annotation loop before another full run.",
        },
    ]


def bounded_int(value: object, default: int, low: int, high: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return min(high, max(low, number))


def preset_list() -> list[dict]:
    return [
        {
            "id": preset_id,
            "label": preset["label"],
            "description": preset["description"],
            "default_n": preset.get("default_n", 8),
            "default_n_clusters": preset.get("default_n_clusters", 8),
        }
        for preset_id, preset in RUN_PRESETS.items()
    ]


def public_run(run: dict | None, root: Path) -> dict | None:
    if not run:
        return None
    process = run.get("process")
    returncode = process.poll() if process else run.get("returncode")
    return {
        "id": run["id"],
        "preset": run["preset"],
        "label": run["label"],
        "command": run["command"],
        "log": rel(run["log_path"], root),
        "pid": process.pid if process and returncode is None else run.get("pid"),
        "started_at": run["started_at"],
        "ended_at": run.get("ended_at"),
        "returncode": returncode,
        "running": returncode is None,
    }


def refresh_active_locked(root: Path) -> dict | None:
    global ACTIVE_RUN
    if not ACTIVE_RUN:
        return None
    process = ACTIVE_RUN["process"]
    returncode = process.poll()
    if returncode is not None and ACTIVE_RUN.get("ended_at") is None:
        ACTIVE_RUN["ended_at"] = time.time()
        ACTIVE_RUN["returncode"] = returncode
        ACTIVE_RUN["pid"] = process.pid
        ACTIVE_RUN["handle"].close()
    return public_run(ACTIVE_RUN, root)


def runner_summary(root: Path) -> dict:
    with RUN_LOCK:
        active = refresh_active_locked(root)
    return {
        "active": active,
        "presets": preset_list(),
        "can_start": not active or not active["running"],
    }


def build_run_command(root: Path, payload: dict) -> tuple[str, list[str]]:
    preset_id = str(payload.get("preset") or "public_hotpotqa_smoke")
    if preset_id not in RUN_PRESETS:
        raise ValueError("unknown preset")
    preset = RUN_PRESETS[preset_id]
    n = bounded_int(payload.get("n"), preset.get("default_n", 8), 1, 256)
    n_clusters = bounded_int(payload.get("n_clusters"), preset.get("default_n_clusters", 8), 1, 256)
    args = [part.format(n=n, n_clusters=n_clusters) for part in preset["args"]]
    return preset_id, [sys.executable, str(root / "benchmark" / "benchmark.py"), *args]


def start_benchmark(root: Path, payload: dict) -> dict:
    global ACTIVE_RUN
    with RUN_LOCK:
        active = refresh_active_locked(root)
        if active and active["running"]:
            raise RuntimeError("benchmark already running")
        preset_id, command = build_run_command(root, payload)
        preset = RUN_PRESETS[preset_id]
        run_id = time.strftime("%Y%m%d-%H%M%S")
        log_dir = root / "reports" / "dashboard_runs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{run_id}-{preset_id}.log"
        handle = log_path.open("w", encoding="utf-8")
        handle.write("$ " + shlex.join(command) + "\n\n")
        handle.flush()
        process = subprocess.Popen(command, cwd=root.parent, stdout=handle, stderr=subprocess.STDOUT, text=True)
        ACTIVE_RUN = {
            "id": run_id,
            "preset": preset_id,
            "label": preset["label"],
            "command": shlex.join(command),
            "log_path": log_path,
            "started_at": time.time(),
            "process": process,
            "handle": handle,
        }
        return public_run(ACTIVE_RUN, root) or {}


def stop_benchmark(root: Path) -> dict:
    with RUN_LOCK:
        active = refresh_active_locked(root)
        if not ACTIVE_RUN or not active or not active["running"]:
            raise RuntimeError("no benchmark is running")
        ACTIVE_RUN["process"].terminate()
        return public_run(ACTIVE_RUN, root) or {}


def build_summary(root: Path) -> dict:
    root = root.resolve()
    return {
        "generated_at": time.time(),
        "root": str(root),
        "runner": runner_summary(root),
        "driftbench": driftbench_summary(root),
        "publicqa": publicqa_summary(root),
        "logs": logs_summary(root),
        "paper_assets": paper_assets(root),
        "recommendations": recommendations(),
        "source_basis": source_basis(),
    }


def _rate_metric(value: float, ci: list[float] | None, numerator: int, denominator: int) -> dict:
    return {
        "estimate": value, "numerator": numerator, "denominator": denominator,
        "ci_low": ci[0] if ci else None, "ci_high": ci[1] if ci else None,
        "ci_method": "wilson_95" if ci else None,
        "availability": "ready" if denominator > 0 else "pending",
    }


def _dashboard_figure_summaries(summary: dict) -> list[tuple[str, dict, bool, list[str]]]:
    """Adapt validated dashboard aggregates to renderer contracts without deriving chart geometry."""
    results: list[tuple[str, dict, bool, list[str]]] = []
    drift_methods = []
    for item in summary["driftbench"]["methods"]:
        metric = item["metrics"]
        n = int(metric.get("n_total") or 0)
        unsafe_n = int(metric.get("n_unsafe") or 0)
        route_num = round(float(metric.get("route_accuracy") or 0) * n)
        unsafe_num = round(float(metric.get("unsafe_acceptance_rate") or 0) * unsafe_n)
        patch_den = int(metric.get("n_patchable") or 0)
        patchable = round(float(metric.get("patch_rate") or 0) * patch_den)
        drift_types = {}
        for drift, values in (metric.get("by_drift_type") or {}).items():
            dn = int(values.get("n_unsafe") or 0)
            estimate = float(values.get("unsafe_acceptance_rate") or 0)
            drift_types[drift] = {"unsafe_acceptance": _rate_metric(estimate, None, int(values.get("n_unsafe_accepted") or 0), dn)}
        drift_methods.append({
            "method_id": item["id"], "label": item["label"],
            "route_accuracy": _rate_metric(float(metric.get("route_accuracy") or 0), (metric.get("ci95") or {}).get("route_accuracy"), route_num, n),
            "unsafe_acceptance": _rate_metric(float(metric.get("unsafe_acceptance_rate") or 0), (metric.get("ci95") or {}).get("unsafe_acceptance_rate"), unsafe_num, unsafe_n),
            "patch_recall": _rate_metric(float(metric.get("patch_rate") or 0), (metric.get("ci95") or {}).get("patch_rate"), patchable, patch_den),
            "drift_types": drift_types,
        })
    if drift_methods:
        n = max((m["route_accuracy"]["denominator"] for m in drift_methods), default=0)
        results.append(("drift", {
            "schema_version":"tracecag.figure-summary.v1", "run_id":"dashboard-drift", "stage_id":"final",
            "suite_id":"driftbench_v2_dashboard", "partial":False, "completed_count":n, "target_count":n,
            "dataset":{"id":"driftbench-v2", "revision":"dashboard", "source_dataset_hash":canonical_hash(summary["driftbench"])},
            "config":{}, "configuration_hash":canonical_hash({key:None for key in ("model","provider","generation_policy","evidence_mode","seed","cache_repeats","modes","route_threshold","patch_threshold")}), "availability":"ready", "metrics":{"methods":drift_methods, "paired_deltas":[]},
        }, True, ["drift_route_accuracy", "drift_unsafe_acceptance", "drift_type_heatmap", "patch_recall", "route_confusion_matrix"]))
    runs = summary["publicqa"]["runs"]
    if runs:
        run = runs[0]
        methods = []
        for item in run["modes"]:
            n = int(item.get("n") or run.get("n") or 0)
            quality = item.get("quality") or {}; latency = item.get("latency") or {}; tokens = item.get("tokens") or {}
            bounded = lambda value: {"estimate":float(value or 0), "n":n, "ci_low":None, "ci_high":None, "ci_method":None, "availability":"ready" if n else "pending"}
            scalar = lambda value, unit: {"value":float(value or 0), "unit":unit, "availability":"ready" if n else "pending"}
            em = float(quality.get("exact_match") or 0)
            methods.append({
                "method_id":item["id"], "label":item["label"],
                "quality":{"exact_match":_rate_metric(em, None, round(em*n), n), "f1":bounded(quality.get("token_f1")), "recall_at_5":bounded(quality.get("recall_at_5"))},
                "latency":{"p95_wall_clock_ms":scalar(latency.get("p95_ms"), "ms")},
                "tokens":{"effective_prompt_per_sample":scalar(float(tokens.get("effective_prompt_tokens_total") or 0)/max(n,1), "tokens/sample"), "saved_prompt_per_sample":scalar(max(0, float(tokens.get("prompt_tokens_total") or 0)-float(tokens.get("effective_prompt_tokens_total") or 0))/max(n,1), "tokens/sample"), "completion_per_sample":scalar(float(tokens.get("completion_tokens_total") or 0)/max(n,1), "tokens/sample")},
            })
        results.append(("publicqa", {
            "schema_version":"tracecag.figure-summary.v1", "run_id":run["id"], "stage_id":"final", "suite_id":f"publicqa_{run['dataset']}",
            "partial":False, "completed_count":int(run.get("n") or 0), "target_count":int(run.get("n") or 0),
            "dataset":{"id":run["dataset"], "revision":"dashboard", "source_dataset_hash":canonical_hash(run)},
            "config":{"model":run.get("model"), "provider":run.get("provider")}, "configuration_hash":canonical_hash({"model":run.get("model"),"provider":run.get("provider"),"generation_policy":None,"evidence_mode":None,"seed":None,"cache_repeats":None,"modes":None,"route_threshold":None,"patch_threshold":None}), "availability":"ready", "metrics":{"methods":methods, "paired_deltas":[]},
        }, True, ["publicqa_quality", "publicqa_latency", "publicqa_tokens", "quality_cost_scatter", "paired_delta_forest"]))
    latest = summary["logs"].get("latest")
    observations = []
    if latest:
        markers = latest.get("trace_progress") or []
        if markers:
            observations = [{"stage_id":str(m.get("stage_id") or "run"), "elapsed_seconds":float(m.get("elapsed_seconds") or 0), "completed_count":int(m.get("completed_count") or 0)} for m in markers]
        else:
            samples = latest.get("samples") or []
            start = min((float(s.get("t") or 0) for s in samples), default=0)
            observations = [{"stage_id":str(s.get("mode") or "run"), "elapsed_seconds":max(0, float(s.get("t") or 0)-start), "completed_count":i+1} for i,s in enumerate(samples)]
    marker_target = int(((latest or {}).get("trace_progress") or [{}])[-1].get("target_count") or 0)
    target = marker_target or sum(int(item.get("n") or 0) for item in (latest or {}).get("progress", [])) or len(observations)
    results.append(("live", {"schema_version":"tracecag.progress-summary.v1", "run_id":"dashboard-live", "stage_id":"run", "suite_id":"live_progress", "completed_count":len(observations), "target_count":max(target,len(observations)), "observations":observations, "config":{}}, False, ["run_progress", "tracecag_routing"]))
    return results


def dashboard_figure_manifest(root: Path) -> dict:
    summary = build_summary(root)
    signature = canonical_hash({"drift": summary["driftbench"], "publicqa": summary["publicqa"], "logs": summary["logs"].get("latest")})
    with FIGURE_LOCK:
        if FIGURE_CACHE["signature"] == signature and FIGURE_CACHE["manifest"]:
            return FIGURE_CACHE["manifest"]  # type: ignore[return-value]
        out_root = root / "reports" / "benchmark_dashboard_assets" / "figures"
        figures = []
        versions = []
        for scope, payload, finalized, ids in _dashboard_figure_summaries(summary):
            manifest = publish_figures(payload, out_root / scope, finalized=finalized, figure_ids=ids)
            versions.append(manifest["manifest_version"])
            for entry in manifest["figures"]:
                entry = dict(entry); entry["artifacts"] = {fmt:{**artifact, "filename":f"{scope}/{artifact['filename']}"} for fmt,artifact in entry.get("artifacts",{}).items()}
                figures.append(entry)
        combined = {"schema_version":"tracecag.figure-manifest.v1", "manifest_version":canonical_hash(versions)[:16], "status":"ready", "error":None, "figures":figures}
        FIGURE_CACHE.update(signature=signature, manifest=combined)
        return combined


def maybe_refresh_live_figures(root: Path, summary: dict) -> dict | None:
    """Refresh live PNGs after five observations or 30 seconds, whichever comes first."""
    latest = summary.get("logs", {}).get("latest") or {}
    count = len(latest.get("samples") or [])
    previous = int(FIGURE_LIVE_STATE.get("count") or 0)
    if count <= previous:
        return FIGURE_CACHE.get("manifest") if isinstance(FIGURE_CACHE.get("manifest"), dict) else None
    now = time.monotonic()
    first = FIGURE_LIVE_STATE.get("first_pending_at")
    if first is None:
        FIGURE_LIVE_STATE["first_pending_at"] = now
        first = now
    if count - previous >= 5 or now - float(first) >= 30:
        live = next(item for item in _dashboard_figure_summaries(summary) if item[0] == "live")
        out_root = root / "reports" / "benchmark_dashboard_assets" / "figures"
        live_manifest = publish_figures(live[1], out_root / "live", finalized=False, figure_ids=["run_progress"])
        live_entries = []
        for entry in live_manifest["figures"]:
            entry = dict(entry)
            entry["artifacts"] = {fmt:{**artifact, "filename":f"live/{artifact['filename']}"} for fmt,artifact in entry.get("artifacts",{}).items()}
            live_entries.append(entry)
        current = FIGURE_CACHE.get("manifest") if isinstance(FIGURE_CACHE.get("manifest"), dict) else {"figures":[]}
        retained = [entry for entry in current.get("figures", []) if entry.get("figure_id") != "run_progress"]
        figures = retained + live_entries
        manifest = {"schema_version":"tracecag.figure-manifest.v1", "manifest_version":canonical_hash([entry.get("artifact_version") for entry in figures])[:16], "status":"ready", "error":None, "figures":figures}
        FIGURE_CACHE["manifest"] = manifest
        FIGURE_LIVE_STATE.update(count=count, first_pending_at=None)
        return manifest
    return FIGURE_CACHE.get("manifest") if isinstance(FIGURE_CACHE.get("manifest"), dict) else None


def svg_label(value: object) -> str:
    return html_lib.escape(str(value or ""), quote=True)


PAPER = {
    "ink": "#111111",
    "muted": "#555f6e",
    "grid": "#e6ebf1",
    "rule": "#9aa4b2",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "green": "#009E73",
    "orange": "#E69F00",
    "red": "#D55E00",
    "purple": "#CC79A7",
}


def svg_paper(title: str, width: int, height: int, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img">'
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>'
        "<style>"
        "text{font-family:'Times New Roman','Nimbus Roman',Georgia,serif;}"
        ".title{font-size:20px;font-weight:700;fill:#111111;}"
        ".label{font-size:13px;fill:#111111;}"
        ".tick{font-size:11px;fill:#555f6e;}"
        ".value{font-size:12px;fill:#555f6e;}"
        ".axis{stroke:#9aa4b2;stroke-width:1;}"
        ".grid{stroke:#e6ebf1;stroke-width:1;}"
        "</style>"
        f'<text class="title" x="24" y="32">{svg_label(title)}</text>'
        f"{body}</svg>\n"
    )


def svg_bar_chart(title: str, items: list[dict], *, percent: bool = False, suffix: str = "", max_value: float | None = None) -> str:
    width = 920
    row_h = 38
    left = 260
    top = 64
    bottom = 42
    height = max(190, top + bottom + len(items) * row_h)
    chart_w = width - left - 120
    max_seen = max([float(item.get("value") or 0.0) for item in items] or [0.0])
    scale = max_value or max(max_seen, 0.001)
    rows = [
        f'<line class="axis" x1="{left}" y1="{height - bottom}" x2="{left + chart_w}" y2="{height - bottom}"/>'
    ]
    for tick in (0, 0.25, 0.5, 0.75, 1.0):
        x = left + tick * chart_w
        value = tick * scale
        label = f"{value * 100:.0f}%" if percent else f"{value:,.0f}{suffix}"
        rows.append(
            f'<line class="grid" x1="{x:.2f}" y1="52" x2="{x:.2f}" y2="{height - bottom}"/>'
            f'<text class="tick" x="{x - 12:.2f}" y="{height - 18}">{svg_label(label)}</text>'
        )
    for index, item in enumerate(items):
        value = float(item.get("value") or 0.0)
        y = top + index * row_h
        bar_w = max(1.0, value / scale * chart_w)
        label_text = f"{value * 100:.1f}%" if percent else f"{value:,.0f}{suffix}"
        color = item.get("color") or PAPER["blue"]
        rows.append(
            f'<text class="label" x="24" y="{y + 20}">{svg_label(item.get("label"))}</text>'
            f'<rect x="{left}" y="{y + 5}" width="{bar_w:.2f}" height="19" fill="{svg_label(color)}"/>'
            f'<text class="value" x="{left + bar_w + 9:.2f}" y="{y + 20}">{svg_label(label_text)}</text>'
        )
    return svg_paper(title, width, height, "".join(rows))


def svg_heatmap_chart(title: str, methods: list[dict], drift_types: list[str], metric: str) -> str:
    width = 1100
    cell_w = 72
    cell_h = 28
    left = 260
    top = 70
    height = top + max(1, len(methods)) * cell_h + 40
    rows = []
    for col, drift in enumerate(drift_types):
        x = left + col * cell_w
        rows.append(f'<text class="tick" x="{x + 4}" y="56">{svg_label(drift[:10])}</text>')
    for row, method in enumerate(methods):
        y = top + row * cell_h
        rows.append(f'<text class="label" x="24" y="{y + 18}">{svg_label(method["label"][:34])}</text>')
        by_drift = method["metrics"].get("by_drift_type") or {}
        for col, drift in enumerate(drift_types):
            value = float((by_drift.get(drift) or {}).get(metric) or 0.0)
            red = int(246 * (1 - value) + 213 * value)
            green = int(248 * (1 - value) + 94 * value)
            blue = int(250 * (1 - value) + 0 * value)
            text_color = PAPER["ink"] if value < 0.65 else "#ffffff"
            x = left + col * cell_w
            rows.append(
                f'<rect x="{x}" y="{y}" width="{cell_w - 4}" height="{cell_h - 4}" fill="rgb({red},{green},{blue})" stroke="#ffffff">'
                f'<title>{svg_label(method["label"])} / {svg_label(drift)}: {value * 100:.1f}%</title></rect>'
            )
            rows.append(f'<text x="{x + 18}" y="{y + 17}" fill="{text_color}" font-size="11">{value * 100:.0f}</text>')
    return svg_paper(title, width, height, "".join(rows))


def svg_scatter_chart(title: str, modes: list[dict]) -> str:
    width = 760
    height = 420
    left, right, top, bottom = 78, 42, 62, 62
    chart_w = width - left - right
    chart_h = height - top - bottom
    xs = [float((mode.get("tokens") or {}).get("total_tokens_total") or 0.0) for mode in modes]
    ys = [float((mode.get("quality") or {}).get("token_f1") or 0.0) for mode in modes]
    max_x = max(xs or [1.0], default=1.0) or 1.0
    max_y = max(max(ys or [1.0], default=1.0), 1.0)
    rows = []
    for tick in (0, 0.25, 0.5, 0.75, 1.0):
        gy = top + chart_h - tick * chart_h
        gx = left + tick * chart_w
        x_label = f"{max_x * tick:,.0f}"
        rows.append(
            f'<line class="grid" x1="{left}" y1="{gy:.2f}" x2="{width - right}" y2="{gy:.2f}"/>'
            f'<line class="grid" x1="{gx:.2f}" y1="{top}" x2="{gx:.2f}" y2="{top + chart_h}"/>'
            f'<text class="tick" x="28" y="{gy + 4:.2f}">{tick * max_y * 100:.0f}%</text>'
            f'<text class="tick" x="{gx - 14:.2f}" y="{height - 38}">{svg_label(x_label)}</text>'
        )
    rows.extend([
        f'<line class="axis" x1="{left}" y1="{top + chart_h}" x2="{width - right}" y2="{top + chart_h}"/>',
        f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{top + chart_h}"/>',
        f'<text class="value" x="{width / 2 - 42}" y="{height - 18}">Total tokens</text>',
        f'<text class="value" x="24" y="{top - 12}">F1</text>',
    ])
    colors = {"graphcag_rapid": PAPER["green"], "hipporag_proxy": PAPER["orange"], "cag_vanilla": PAPER["blue"]}
    legend = []
    for index, mode in enumerate(modes):
        x_value = float((mode.get("tokens") or {}).get("total_tokens_total") or 0.0)
        y_value = float((mode.get("quality") or {}).get("token_f1") or 0.0)
        x = left + (x_value / max_x) * chart_w
        y = top + chart_h - (y_value / max_y) * chart_h
        color = colors.get(str(mode.get("id") or ""), [PAPER["purple"], PAPER["red"], PAPER["sky"]][index % 3])
        rows.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="7" fill="{color}" stroke="#ffffff" stroke-width="1.5"><title>{svg_label(mode["label"])}: F1 {y_value * 100:.1f}%, tokens {x_value:,.0f}</title></circle>')
        legend_y = top + 18 + index * 18
        legend.append(f'<rect x="{left + 12}" y="{legend_y - 10}" width="10" height="10" fill="{color}"/><text class="tick" x="{left + 28}" y="{legend_y}">{svg_label(mode["label"])}</text>')
    return svg_paper(title, width, height, "".join(rows + legend))


def svg_forest_plot(title: str, stats: list[dict]) -> str:
    width = 980
    row_h = 40
    left = 420
    right = 190
    top = 72
    bottom = 48
    height = max(190, top + len(stats) * row_h + bottom)
    rows = [
        f'<text class="tick" x="{left}" y="54">Mean delta with 95% CI</text>',
        f'<text class="tick" x="{width - right + 24}" y="54">N / p</text>',
    ]
    values = [float(stat.get("mean_delta") or 0.0) for stat in stats]
    bounds = [value for stat in stats for value in (stat.get("ci95") or [])]
    low = min(values + bounds + [-0.05])
    high = max(values + bounds + [0.05])
    scale = max(abs(low), abs(high), 0.05)
    chart_w = width - left - right
    zero = left + chart_w / 2
    for tick in (-1.0, -0.5, 0.0, 0.5, 1.0):
        if abs(tick) > scale:
            continue
        x = zero + tick / scale * (chart_w / 2)
        rows.append(
            f'<line class="grid" x1="{x:.2f}" y1="62" x2="{x:.2f}" y2="{height - bottom + 10}"/>'
            f'<text class="tick" x="{x - 12:.2f}" y="{height - 18}">{tick:g}</text>'
        )
    rows.append(f'<line class="axis" x1="{zero:.2f}" y1="58" x2="{zero:.2f}" y2="{height - bottom + 12}" stroke-dasharray="4 4"/>')
    for index, stat in enumerate(stats):
        y = top + index * row_h
        mean_delta = float(stat.get("mean_delta") or 0.0)
        ci = stat.get("ci95") or [mean_delta, mean_delta]
        x1 = zero + float(ci[0]) / scale * (chart_w / 2)
        x2 = zero + float(ci[1]) / scale * (chart_w / 2)
        xm = zero + mean_delta / scale * (chart_w / 2)
        p_value = stat.get("sign_test_p")
        significant = p_value is not None and float(p_value) < 0.05
        color = PAPER["blue"] if significant else PAPER["muted"]
        label_text = f'{METHOD_LABELS.get(stat["baseline"], stat["baseline"])} / {stat["metric"]}'
        p_label = "-" if p_value is None else f"{float(p_value):.3g}"
        rows.append(f'<text class="label" x="24" y="{y + 5}">{svg_label(label_text[:55])}</text>')
        rows.append(f'<line x1="{x1:.2f}" y1="{y}" x2="{x2:.2f}" y2="{y}" stroke="{color}" stroke-width="2"/>')
        rows.append(f'<line x1="{x1:.2f}" y1="{y - 5}" x2="{x1:.2f}" y2="{y + 5}" stroke="{color}" stroke-width="1.4"/>')
        rows.append(f'<line x1="{x2:.2f}" y1="{y - 5}" x2="{x2:.2f}" y2="{y + 5}" stroke="{color}" stroke-width="1.4"/>')
        rows.append(f'<rect x="{xm - 4.5:.2f}" y="{y - 4.5}" width="9" height="9" fill="{color}"><title>delta {mean_delta:.3f}; p={svg_label(p_label)}</title></rect>')
        rows.append(f'<text class="value" x="{width - right + 24}" y="{y + 5}">{stat.get("n", "-")} / {svg_label(p_label)}</text>')
    return svg_paper(title, width, height, "".join(rows))


def svg_token_breakdown_chart(title: str, modes: list[dict]) -> str:
    width = 920
    row_h = 40
    left = 220
    top = 56
    height = max(190, top + len(modes) * row_h + 48)
    chart_w = width - left - 150
    parts = []
    for mode in modes:
        tokens = mode.get("tokens") or {}
        prompt = float(tokens.get("prompt_tokens_total") or 0.0)
        effective = float(tokens.get("effective_prompt_tokens_total") or prompt)
        completion = float(tokens.get("completion_tokens_total") or 0.0)
        saved = max(0.0, prompt - effective)
        parts.append((mode, effective, saved, completion))
    max_total = max([sum(row[1:]) for row in parts] or [1.0]) or 1.0
    colors = [(PAPER["green"], "effective prompt"), (PAPER["sky"], "prompt-cache saving"), (PAPER["blue"], "completion")]
    rows = [
        f'<line class="axis" x1="{left}" y1="{height - 40}" x2="{left + chart_w}" y2="{height - 40}"/>'
    ]
    for index, (mode, effective, saved, completion) in enumerate(parts):
        y = top + index * row_h
        x = left
        rows.append(f'<text class="label" x="24" y="{y + 20}">{svg_label(mode["label"])}</text>')
        for value, (color, name) in zip((effective, saved, completion), colors):
            width_part = value / max_total * chart_w
            if width_part > 0:
                rows.append(f'<rect x="{x:.2f}" y="{y + 5}" width="{width_part:.2f}" height="20" fill="{color}"><title>{svg_label(name)}: {value:,.0f}</title></rect>')
            x += width_part
        rows.append(f'<text class="value" x="{left + chart_w + 10}" y="{y + 20}">{sum((effective, saved, completion)):,.0f}</text>')
    legend = "".join(
        f'<rect x="{left + i * 160}" y="{height - 24}" width="12" height="12" fill="{color}"/><text class="tick" x="{left + i * 160 + 18}" y="{height - 14}">{svg_label(name)}</text>'
        for i, (color, name) in enumerate(colors)
    )
    return svg_paper(title, width, height, "".join(rows) + legend)


def dashboard_csv(summary: dict) -> str:
    rows = [["section", "run_or_method", "metric", "value"]]
    for method in summary["driftbench"]["methods"]:
        for key, value in method["metrics"].items():
            if not isinstance(value, dict):
                rows.append(["driftbench", method["id"], key, value])
    for run in summary["publicqa"]["runs"]:
        for mode in run["modes"]:
            for section in ("quality", "latency", "reuse", "tokens"):
                for key, value in (mode.get(section) or {}).items():
                    if not isinstance(value, dict):
                        rows.append([f"publicqa:{run['dataset']}", mode["id"], f"{section}:{key}", "|".join(value) if isinstance(value, list) else value])
        for stat in run.get("comparisons", []):
            name = f"{stat['target']}_vs_{stat['baseline']}:{stat['metric']}"
            rows.append([f"publicqa_stats:{run['dataset']}", name, "mean_delta", stat["mean_delta"]])
            rows.append([f"publicqa_stats:{run['dataset']}", name, "ci95", stat.get("ci95")])
            rows.append([f"publicqa_stats:{run['dataset']}", name, "sign_test_p", stat.get("sign_test_p")])
    for stat in summary["driftbench"].get("comparisons", []):
        name = f"{stat['target']}_vs_{stat['baseline']}:{stat['metric']}"
        rows.append(["driftbench_stats", name, "mean_delta", stat["mean_delta"]])
        rows.append(["driftbench_stats", name, "ci95", stat.get("ci95")])
        rows.append(["driftbench_stats", name, "sign_test_p", stat.get("sign_test_p")])
    return "\n".join(",".join(f'"{str(cell).replace(chr(34), chr(34) + chr(34))}"' for cell in row) for row in rows) + "\n"


def latest_publicqa_markdown(summary: dict) -> str:
    run = (summary["publicqa"]["runs"] or [None])[0]
    if not run:
        return "# TRACE-CAG Public QA Summary\n\nNo public QA run found.\n"
    lines = [
        f"# TRACE-CAG Public QA Summary ({run['dataset']})",
        "",
        "| Method | EM | F1 | R@5 | Hit | P95 ms | Tokens | Usage |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for mode in run["modes"]:
        usage = ", ".join((mode.get("tokens") or {}).get("usage_sources") or []) or "-"
        lines.append(
            f"| {mode['label']} | {mode['quality'].get('exact_match', 0) * 100:.1f} | "
            f"{mode['quality'].get('token_f1', 0) * 100:.1f} | {mode['quality'].get('recall_at_5', 0) * 100:.1f} | "
            f"{mode['reuse'].get('cache_hit_rate', 0) * 100:.1f} | {mode['latency'].get('p95_ms', 0):.0f} | "
            f"{(mode.get('tokens') or {}).get('total_tokens_total', 0):.0f} | {usage} |"
        )
    lines.append("")
    lines.append("Percent metrics are percentage points. Token usage follows provider metadata when available.")
    return "\n".join(lines) + "\n"


def export_dashboard_assets(root: Path) -> list[Path]:
    summary = build_summary(root)
    out_dir = root / "reports" / "benchmark_dashboard_assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    drift_methods = summary["driftbench"]["methods"]
    charts = {
        "drift-route-accuracy.svg": svg_bar_chart(
            "DriftBench route accuracy",
            [{"label": item["label"], "value": item["metrics"]["route_accuracy"], "color": PAPER["green"]} for item in drift_methods],
            percent=True,
            max_value=1.0,
        ),
        "drift-unsafe-acceptance.svg": svg_bar_chart(
            "DriftBench unsafe acceptance",
            [{"label": item["label"], "value": item["metrics"]["unsafe_acceptance_rate"], "color": PAPER["red"] if item["metrics"]["unsafe_acceptance_rate"] else PAPER["green"]} for item in drift_methods],
            percent=True,
            max_value=1.0,
        ),
    }
    if drift_methods and summary["driftbench"].get("drift_types"):
        charts["drift-unsafe-heatmap.svg"] = svg_heatmap_chart(
            "Unsafe acceptance by method and drift type",
            drift_methods,
            summary["driftbench"]["drift_types"],
            "unsafe_acceptance_rate",
        )
    for metric, filename, title in (
        ("route_accuracy", "drift-route-delta-forest.svg", "Route-accuracy paired deltas"),
        ("unsafe_acceptance_rate", "drift-unsafe-delta-forest.svg", "Unsafe-acceptance paired deltas"),
    ):
        stats = [stat for stat in summary["driftbench"].get("comparisons", []) if stat.get("metric") == metric]
        if stats:
            charts[filename] = svg_forest_plot(title, stats)
    latest_run = (summary["publicqa"]["runs"] or [None])[0]
    if latest_run:
        charts["publicqa-f1.svg"] = svg_bar_chart(
            f"Public QA F1: {latest_run['dataset']}",
            [{"label": item["label"], "value": item["quality"]["token_f1"], "color": PAPER["green"] if item["id"] == "graphcag_rapid" else PAPER["blue"]} for item in latest_run["modes"]],
            percent=True,
            max_value=1.0,
        )
        charts["publicqa-p95-latency.svg"] = svg_bar_chart(
            f"Public QA P95 latency: {latest_run['dataset']}",
            [{"label": item["label"], "value": item["latency"]["p95_ms"], "color": PAPER["green"] if item["id"] == "graphcag_rapid" else PAPER["blue"]} for item in latest_run["modes"]],
            suffix=" ms",
        )
        charts["publicqa-quality-cost-scatter.svg"] = svg_scatter_chart(
            f"Quality-cost trade-off: {latest_run['dataset']}",
            latest_run["modes"],
        )
        charts["publicqa-token-breakdown.svg"] = svg_token_breakdown_chart(
            f"Token breakdown: {latest_run['dataset']}",
            latest_run["modes"],
        )
    for run in summary["publicqa"]["runs"]:
        run_slug = re.sub(r"[^a-z0-9]+", "-", str(run["id"]).lower()).strip("-")[:80] or "publicqa"
        for metric, suffix, title in (
            ("token_f1", "f1-delta-forest", "F1 paired deltas"),
            ("latency_ms", "latency-delta-forest", "Latency paired deltas"),
        ):
            stats = [stat for stat in run.get("comparisons", []) if stat.get("metric") == metric]
            if stats:
                charts[f"publicqa-{run_slug}-{suffix}.svg"] = svg_forest_plot(f"{title}: {run['dataset']}", stats)
    for filename, text in charts.items():
        path = out_dir / filename
        path.write_text(text, encoding="utf-8")
        written.append(path)

    data_files = {
        "tracecag-benchmark-summary.csv": dashboard_csv(summary),
        "tracecag-publicqa-latest.md": latest_publicqa_markdown(summary),
        "tracecag-statistical-checks.json": json.dumps(
            {
                "driftbench": summary["driftbench"].get("comparisons", []),
                "publicqa": [{"run": run["id"], "comparisons": run.get("comparisons", [])} for run in summary["publicqa"]["runs"]],
                "source_basis": summary["source_basis"],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
    }
    for filename, text in data_files.items():
        path = out_dir / filename
        path.write_text(text, encoding="utf-8")
        written.append(path)
    return written


def resolve_log(root: Path, name: str) -> Path | None:
    reports_root = (root / "reports").resolve()
    path = (root / name).resolve()
    try:
        path.relative_to(reports_root)
    except ValueError:
        return None
    if path.is_file() and path.suffix == ".log":
        return path
    return None


class DashboardHandler(BaseHTTPRequestHandler):
    root = ROOT

    def log_message(self, fmt: str, *args) -> None:
        try:
            sys.stderr.write("[benchmark-dashboard] " + fmt % args + "\n")
            sys.stderr.flush()
        except (BrokenPipeError, OSError):
            pass

    def send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_text(self, text: str, content_type: str = "text/html; charset=utf-8") -> None:
        body = text.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length") or "0")
        if length > 4096:
            raise ValueError("request body too large")
        if not length:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def is_local_client(self) -> bool:
        return self.client_address[0] in {"127.0.0.1", "::1", "localhost"}

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.send_text(HTML)
            return
        if parsed.path == "/api/summary":
            self.send_json(build_summary(self.root))
            return
        if parsed.path == "/api/figures":
            try:
                self.send_json(dashboard_figure_manifest(self.root))
            except Exception as exc:
                self.send_json({"status":"error", "error":str(exc), "figures":[]}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        if parsed.path.startswith("/figures/"):
            requested = parsed.path.removeprefix("/figures/")
            manifest = dashboard_figure_manifest(self.root)
            allowed = {artifact["filename"]:artifact for figure in manifest.get("figures",[]) for artifact in figure.get("artifacts",{}).values()}
            artifact = allowed.get(requested)
            if not artifact or ".." in requested or requested.startswith("/"):
                self.send_json({"error":"figure not found"}, HTTPStatus.NOT_FOUND)
                return
            path = (self.root / "reports" / "benchmark_dashboard_assets" / "figures" / requested).resolve()
            figures_root = (self.root / "reports" / "benchmark_dashboard_assets" / "figures").resolve()
            try:
                path.relative_to(figures_root)
                body = path.read_bytes()
            except (ValueError, OSError):
                self.send_json({"error":"figure not found"}, HTTPStatus.NOT_FOUND)
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", artifact["media_type"])
            self.send_header("Cache-Control", "public, max-age=31536000, immutable")
            self.send_header("ETag", f'"{artifact["sha256"]}"')
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers(); self.wfile.write(body)
            return
        if parsed.path == "/api/log":
            query = parse_qs(parsed.query)
            name = (query.get("name") or [""])[0]
            try:
                limit = int((query.get("tail") or ["220"])[0])
            except ValueError:
                self.send_json({"error": "tail must be an integer"}, HTTPStatus.BAD_REQUEST)
                return
            path = resolve_log(self.root, name)
            if not path:
                self.send_json({"error": "log not found"}, HTTPStatus.NOT_FOUND)
                return
            self.send_json(parse_log(path, self.root, limit=max(20, min(limit, 1000))))
            return
        if parsed.path == "/api/events":
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                while True:
                    live_summary = build_summary(self.root)
                    maybe_refresh_live_figures(self.root, live_summary)
                    payload = json.dumps(live_summary, ensure_ascii=False)
                    self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                    figure_version = (FIGURE_CACHE.get("manifest") or {}).get("manifest_version") if isinstance(FIGURE_CACHE.get("manifest"), dict) else None
                    if figure_version:
                        self.wfile.write(f"event: figures_changed\ndata: {json.dumps({'manifest_version': figure_version})}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(1)
            except (BrokenPipeError, ConnectionResetError):
                return
            finally:
                self.close_connection = True
            return
        if parsed.path == "/health":
            self.send_json({"ok": True})
            return
        self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path not in {"/api/run/start", "/api/run/stop", "/api/export-assets"}:
            self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        if not self.is_local_client():
            self.send_json({"error": "run controls are local-only"}, HTTPStatus.FORBIDDEN)
            return
        try:
            if parsed.path == "/api/export-assets":
                written = export_dashboard_assets(self.root)
                self.send_json({"written": [rel(path, self.root) for path in written]})
                return
            payload = self.read_json_body()
            if parsed.path == "/api/run/start":
                self.send_json({"run": start_benchmark(self.root, payload)})
            else:
                self.send_json({"run": stop_benchmark(self.root)})
        except ValueError as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except RuntimeError as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.CONFLICT)


HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>TRACE-CAG Benchmark Observatory</title>
  <style>
    :root {
      --color-background-body: #f8faf9;
      --color-background-surface: #ffffff;
      --color-background-muted: #edf3f1;
      --color-background-strong: #0d1514;
      --color-text-primary: #101615;
      --color-text-secondary: #53615e;
      --color-border: #d8e0dd;
      --color-accent: #00766b;
      --color-accent-muted: #d9f0ec;
      --color-success: #168245;
      --color-warning: #b56b00;
      --color-error: #c73131;
      --color-blue: #1769aa;
      --spacing-1: 4px;
      --spacing-2: 8px;
      --spacing-3: 12px;
      --spacing-4: 16px;
      --spacing-5: 20px;
      --spacing-6: 24px;
      --spacing-8: 32px;
      --radius-element: 8px;
      --radius-container: 12px;
      --shadow-low: 0 1px 2px rgba(13, 21, 20, .08), 0 8px 24px rgba(13, 21, 20, .06);
      --font-family-body: "Aptos", "IBM Plex Sans", "Segoe UI", sans-serif;
      --font-family-code: "SF Mono", Menlo, Consolas, monospace;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--color-background-body);
      color: var(--color-text-primary);
      font-family: var(--font-family-body);
      font-size: 14px;
      line-height: 1.45;
    }
    button, select, input {
      font: inherit;
    }
    button {
      border: 1px solid var(--color-border);
      background: var(--color-background-surface);
      color: var(--color-text-primary);
      border-radius: var(--radius-element);
      padding: 7px 10px;
      cursor: pointer;
    }
    button:hover, .nav button.active {
      border-color: var(--color-accent);
      background: var(--color-accent-muted);
    }
    button.primary {
      background: var(--color-accent);
      border-color: var(--color-accent);
      color: #fff;
    }
    button.danger {
      border-color: var(--color-error);
      color: var(--color-error);
    }
    button:disabled {
      cursor: not-allowed;
      opacity: .45;
    }
    .topbar {
      height: 64px;
      display: flex;
      align-items: center;
      gap: var(--spacing-4);
      padding: 0 var(--spacing-6);
      border-bottom: 1px solid var(--color-border);
      background: rgba(255, 255, 255, .92);
      position: sticky;
      top: 0;
      z-index: 10;
      backdrop-filter: blur(12px);
    }
    .brand {
      display: flex;
      align-items: baseline;
      gap: var(--spacing-3);
      min-width: 310px;
    }
    .brand strong {
      font-size: 18px;
      letter-spacing: .02em;
    }
    .brand span, .muted {
      color: var(--color-text-secondary);
    }
    .status {
      margin-left: auto;
      display: flex;
      align-items: center;
      gap: var(--spacing-3);
      color: var(--color-text-secondary);
      font-size: 13px;
    }
    .dot {
      width: 9px;
      height: 9px;
      border-radius: 999px;
      background: var(--color-success);
      display: inline-block;
    }
    .frame {
      display: grid;
      grid-template-columns: 256px minmax(0, 1fr) 360px;
      min-height: calc(100vh - 64px);
    }
    .rail, .inspector {
      border-right: 1px solid var(--color-border);
      background: var(--color-background-surface);
      padding: var(--spacing-5);
      overflow: auto;
    }
    .inspector {
      border-right: 0;
      border-left: 1px solid var(--color-border);
    }
    .content {
      padding: var(--spacing-4);
      overflow: auto;
      container-type: inline-size;
    }
    .nav {
      display: grid;
      gap: var(--spacing-2);
      margin: var(--spacing-5) 0;
    }
    .nav button {
      text-align: left;
    }
    .section {
      display: none;
      width: min(100%, 1440px);
      margin-inline: auto;
    }
    .section.active {
      display: block;
    }
    .page-title {
      display: flex;
      align-items: end;
      justify-content: space-between;
      gap: var(--spacing-4);
      margin-bottom: var(--spacing-5);
    }
    h1, h2, h3, p {
      margin-top: 0;
    }
    h1 {
      font-size: 26px;
      margin-bottom: var(--spacing-1);
    }
    h2 {
      font-size: 17px;
      margin-bottom: var(--spacing-3);
    }
    h3 {
      font-size: 14px;
      margin-bottom: var(--spacing-2);
    }
    .kpis {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: var(--spacing-4);
      margin-bottom: var(--spacing-5);
    }
    .card, .figure {
      background: var(--color-background-surface);
      border: 1px solid var(--color-border);
      border-radius: var(--radius-container);
      box-shadow: var(--shadow-low);
    }
    .card {
      padding: var(--spacing-4);
    }
    .metric {
      color: var(--color-text-secondary);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: .06em;
    }
    .value {
      font-size: 28px;
      font-weight: 700;
      margin-top: var(--spacing-2);
    }
    .grid2, .figure-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: var(--spacing-4);
      margin-bottom: var(--spacing-5);
    }
    .figure-grid { align-items: start; }
    .figure-grid > .figure:only-child { grid-column: 1 / -1; }
    .figure-grid--paired-primary { align-items: stretch; }
    .figure-grid--paired-primary > .figure-card--primary {
      grid-column: auto;
      height: 100%;
    }
    .figure-grid--overview {
      grid-template-columns: repeat(2, minmax(0, 1fr));
      align-items: stretch;
    }
    .figure-grid--overview > .figure {
      grid-column: auto;
      height: 100%;
    }
    .figure {
      overflow: hidden;
      margin: 0 0 var(--spacing-4);
      min-width: 0;
      align-self: start;
    }
    .figure-grid .figure { margin-bottom: 0; }
    .figure-card--primary { grid-column: 1 / -1; }
    .figure-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: var(--spacing-3);
      min-height: 52px;
      padding: var(--spacing-3) var(--spacing-4);
      border-bottom: 1px solid var(--color-border);
    }
    .figure-head h2 { margin: 0; text-wrap: balance; }
    .figure-body {
      padding: var(--spacing-2);
      overflow-x: auto;
    }
    .figure-body img {
      display: block;
      width: 100%;
      height: auto;
      background: var(--color-background-surface);
    }
    figcaption {
      padding: var(--spacing-1) var(--spacing-4) var(--spacing-3);
      font-size: 12px;
      font-variant-numeric: tabular-nums;
      overflow-wrap: anywhere;
    }
    a.button {
      display: inline-flex;
      align-items: center;
      min-height: 30px;
      padding: 4px 9px;
      border: 1px solid var(--color-border);
      border-radius: 999px;
      color: var(--color-accent);
      background: var(--color-background-surface);
      font-size: 12px;
      font-weight: 700;
      line-height: 1;
      text-decoration: none;
      touch-action: manipulation;
    }
    a.button:hover { border-color: var(--color-accent); background: var(--color-accent-muted); }
    a.button:focus-visible, button:focus-visible, select:focus-visible, input:focus-visible {
      outline: 3px solid color-mix(in srgb, var(--color-accent) 35%, transparent);
      outline-offset: 2px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      background: var(--color-background-surface);
      border: 1px solid var(--color-border);
      border-radius: var(--radius-container);
      overflow: hidden;
    }
    th, td {
      padding: 10px 12px;
      border-bottom: 1px solid var(--color-border);
      text-align: left;
      vertical-align: top;
    }
    th {
      background: var(--color-background-muted);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: .04em;
      color: var(--color-text-secondary);
    }
    tr:last-child td {
      border-bottom: 0;
    }
    .mono {
      font-family: var(--font-family-code);
      font-size: 12px;
    }
    .token {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      border-radius: 999px;
      padding: 3px 8px;
      background: var(--color-background-muted);
      color: var(--color-text-secondary);
      font-size: 12px;
    }
    .token.good { color: var(--color-success); background: #e6f3ea; }
    .token.warn { color: var(--color-warning); background: #fff2dd; }
    .token.bad { color: var(--color-error); background: #fde8e8; }
    .toolbar {
      display: flex;
      gap: var(--spacing-2);
      flex-wrap: wrap;
      align-items: center;
    }
    .runner-grid {
      display: grid;
      grid-template-columns: 1.3fr .5fr .5fr auto auto;
      gap: var(--spacing-3);
      align-items: end;
    }
    .field label {
      display: block;
      color: var(--color-text-secondary);
      font-size: 12px;
      margin-bottom: 5px;
    }
    select, input {
      min-height: 34px;
      border: 1px solid var(--color-border);
      border-radius: var(--radius-element);
      background: var(--color-background-surface);
      padding: 6px 8px;
      width: 100%;
    }
    pre {
      white-space: pre-wrap;
      word-break: break-word;
      margin: 0;
      padding: var(--spacing-4);
      border-radius: var(--radius-element);
      background: var(--color-background-strong);
      color: #d7ebe7;
      max-height: 420px;
      overflow: auto;
      font-family: var(--font-family-code);
      font-size: 12px;
    }
    .progress {
      display: grid;
      gap: var(--spacing-3);
    }
    .bar {
      height: 9px;
      overflow: hidden;
      margin-top: 6px;
    }
    .bar span {
      display: block;
      height: 100%;
      background: var(--color-accent);
    }
    .recommendations {
      display: grid;
      gap: var(--spacing-3);
    }
    .small-list {
      display: grid;
      gap: var(--spacing-2);
      margin: 0;
      padding: 0;
      list-style: none;
    }
    .small-list li {
      padding: var(--spacing-3) 0;
      border-bottom: 1px solid var(--color-border);
    }
    .small-list li:last-child {
      border-bottom: 0;
    }
    @container (max-width: 1100px) {
      .figure-grid--overview { grid-template-columns: 1fr; }
    }
    @media (max-width: 1180px) {
      .frame { grid-template-columns: 210px minmax(0, 1fr); }
      .inspector { grid-column: 1 / -1; border-left: 0; border-top: 1px solid var(--color-border); }
      .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .grid2, .figure-grid { grid-template-columns: 1fr; }
      .figure-grid--overview { grid-template-columns: 1fr; }
      .runner-grid { grid-template-columns: 1fr 1fr; }
    }
    @media (max-width: 760px) {
      .topbar { height: auto; align-items: flex-start; flex-direction: column; padding: var(--spacing-4); }
      .brand { min-width: 0; }
      .status { margin-left: 0; }
      .frame { display: block; }
      .rail, .content, .inspector { border: 0; }
      .kpis { grid-template-columns: 1fr; }
      .runner-grid { grid-template-columns: 1fr; }
      .content { padding: var(--spacing-3); }
      .figure-head { align-items: flex-start; flex-direction: column; padding: var(--spacing-3); }
      .figure-body { padding: var(--spacing-1); }
      figcaption { padding: var(--spacing-1) var(--spacing-3) var(--spacing-3); }
      a.button { min-height: 44px; padding-inline: var(--spacing-3); }
    }
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <strong>TRACE-CAG Benchmark Observatory</strong>
      <span>live artifacts, paper figures, statistics</span>
    </div>
    <div class="toolbar">
      <button id="refreshBtn">Refresh</button>
      <button id="csvBtn">Export CSV</button>
    </div>
    <div class="status"><span class="dot"></span><span id="statusText">Loading...</span></div>
  </header>
  <main class="frame">
    <aside class="rail">
      <div class="metric">Workspace</div>
      <div class="mono" id="rootPath">-</div>
      <nav class="nav">
        <button class="active" data-view="overview">Overview</button>
        <button data-view="runner">Runner</button>
        <button data-view="drift">DriftBench</button>
        <button data-view="publicqa">Public QA</button>
        <button data-view="stats">Statistics</button>
        <button data-view="logs">Live Logs</button>
        <button data-view="paper">Paper Assets</button>
      </nav>
      <div class="metric">Recommended additions</div>
      <ul class="small-list" id="railRecs"></ul>
    </aside>
    <section class="content">
      <section id="overview" class="section active"></section>
      <section id="runner" class="section"></section>
      <section id="drift" class="section"></section>
      <section id="publicqa" class="section"></section>
      <section id="stats" class="section"></section>
      <section id="logs" class="section"></section>
      <section id="paper" class="section"></section>
    </section>
    <aside class="inspector">
      <h2>Live run monitor</h2>
      <div id="logProgress" class="progress"></div>
      <h2 style="margin-top:24px">Quick exports</h2>
      <p class="muted">Every SVG chart has SVG and PNG buttons for paper-ready figures. CSV includes DriftBench and Public QA summaries.</p>
      <h2 style="margin-top:24px">Latest log tail</h2>
      <pre id="latestLog">Loading...</pre>
    </aside>
  </main>
  <script>
    let state = null;
    let activeView = "overview";
    let selectedDrift = "full_tracecag";
    let selectedRun = "";
    let selectedLog = "";
    let selectedPreset = "";
    let selectedN = 8;
    let selectedNClusters = 8;
    let eventSource = null;
    let figureManifest = {figures: [], manifest_version: ""};
    let lastRunnerState = "";
    const fmtPct = value => Number.isFinite(value) ? (value * 100).toFixed(1) + "%" : "-";
    const fmtNum = value => Number.isFinite(value) ? Number(value).toLocaleString(undefined, {maximumFractionDigits: 2}) : "-";
    const ciPct = ci => Array.isArray(ci) ? "[" + fmtPct(ci[0]) + ", " + fmtPct(ci[1]) + "]" : "-";
    const esc = value => String(value ?? "").replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
    const slug = value => String(value || "figure").replace(/[^a-z0-9]+/gi, "-").replace(/^-|-$/g, "").slice(0, 64) || "figure";
    const paper = {
      ink:"#111111", muted:"#555f6e", grid:"#e6ebf1", rule:"#9aa4b2",
      blue:"#0072B2", sky:"#56B4E9", green:"#009E73", orange:"#E69F00", red:"#D55E00", purple:"#CC79A7"
    };
    const qs = sel => document.querySelector(sel);

    document.querySelectorAll(".nav button").forEach(button => {
      button.addEventListener("click", () => {
        activeView = button.dataset.view;
        document.querySelectorAll(".nav button").forEach(b => b.classList.toggle("active", b === button));
        document.querySelectorAll(".section").forEach(s => s.classList.toggle("active", s.id === activeView));
        if (state) renderActiveView();
      });
    });
    qs("#refreshBtn").addEventListener("click", refresh);
    qs("#csvBtn").addEventListener("click", exportCsv);

    async function refresh() {
      qs("#statusText").textContent = "Refreshing...";
      const response = await fetch("/api/summary", {cache: "no-store"});
      state = await response.json();
      await refreshFigures();
      render();
      qs("#statusText").textContent = "Updated " + new Date(state.generated_at * 1000).toLocaleTimeString();
    }

    async function refreshFigures() {
      const response = await fetch("/api/figures", {cache: "no-store"});
      if (response.ok) figureManifest = await response.json();
    }

    async function refreshLive() {
      const response = await fetch("/api/summary", {cache: "no-store"});
      state = await response.json();
      renderLive();
    }

    function render() {
      qs("#rootPath").textContent = state.root;
      renderRecommendations();
      renderActiveView();
      renderInspector();
    }

    function renderLive() {
      renderInspector();
      renderRealtimePanel();
      qs("#statusText").textContent = "Live " + new Date(state.generated_at * 1000).toLocaleTimeString();
    }

    function renderRealtimePanel() {
      if (activeView === "runner") {
        const key = runnerStateKey();
        if (key !== lastRunnerState && !holdingRunnerInput()) {
          renderRunner();
          return;
        }
        if (state.runner.active?.log) loadRunLog(state.runner.active.log);
      }
      if (activeView === "logs") loadSelectedLog();
    }

    function runnerStateKey() {
      const active = state.runner.active;
      return [active?.id || "", active?.running || false, active?.returncode ?? "", active?.log || ""].join(":");
    }

    function renderActiveView() {
      if (activeView === "overview") renderOverview();
      if (activeView === "runner" && !holdingRunnerInput()) renderRunner();
      if (activeView === "drift") renderDrift();
      if (activeView === "publicqa") renderPublicQA();
      if (activeView === "stats") renderStats();
      if (activeView === "logs") renderLogs();
      if (activeView === "paper") renderPaper();
    }

    function holdingRunnerInput() {
      const id = document.activeElement?.id;
      return ["presetSelect", "runN", "runClusters"].includes(id) && !state.runner.active?.running;
    }

    function renderRecommendations() {
      qs("#railRecs").innerHTML = state.recommendations.map(item =>
        `<li><strong>${esc(item.title)}</strong><br><span class="muted">${esc(item.detail)}</span></li>`
      ).join("");
    }

    function renderOverview() {
      const driftMethods = state.driftbench.methods;
      const bestRoute = driftMethods[0];
      const publicRuns = state.publicqa.runs;
      const latestRun = publicRuns[0];
      const latestLog = state.logs.latest;
      const graphMode = latestRun?.modes.find(m => m.id === "graphcag_rapid");
      const liveTokens = latestLog?.tokens?.total_tokens_total || 0;
      qs("#overview").innerHTML = `
        <div class="page-title">
          <div><h1>Research benchmark control room</h1><p class="muted">Compares DriftBench routing, public QA quality, live logs, and paper export artifacts.</p></div>
          <span class="token">Root: ${esc(state.root.split("/").slice(-2).join("/"))}</span>
        </div>
        <div class="kpis">
          ${kpi("Best route accuracy", bestRoute ? fmtPct(bestRoute.metrics.route_accuracy) : "-", bestRoute?.label || "No DriftBench files")}
          ${kpi("Unsafe acceptance", bestRoute ? fmtPct(bestRoute.metrics.unsafe_acceptance_rate) : "-", "Lower is better")}
          ${kpi("Latest public QA F1", graphMode ? fmtPct(graphMode.quality.token_f1) : "-", latestRun ? latestRun.dataset + " / GraphCAG" : "No run")}
          ${kpi("Runner", state.runner.active ? (state.runner.active.running ? "Running" : "Done") : "Idle", state.runner.active ? state.runner.active.label : "Ready")}
          ${kpi("Live API tokens", liveTokens ? fmtNum(liveTokens) : "-", latestLog?.tokens?.usage_sources?.join(", ") || "No live token samples")}
        </div>
        <div class="figure-grid figure-grid--overview">
          ${pythonFigure("drift_route_accuracy", "DriftBench route accuracy", false)}
          ${pythonFigure("quality_cost_scatter", "Public QA F1 vs token cost", false)}
        </div>
      `;
    }

    function renderRunner() {
      const runner = state.runner;
      const presets = runner.presets || [];
      if (!selectedPreset && presets[0]) {
        selectedPreset = presets[0].id;
        selectedN = presets[0].default_n;
        selectedNClusters = presets[0].default_n_clusters;
      }
      const active = runner.active;
      lastRunnerState = runnerStateKey();
      const selected = presets.find(p => p.id === selectedPreset) || presets[0] || {};
      const running = Boolean(active?.running);
      const liveTokens = state.logs.latest?.tokens || {};
      qs("#runner").innerHTML = `
        <div class="page-title">
          <div><h1>Live benchmark runner</h1><p class="muted">Start an allowlisted benchmark preset, watch logs in realtime, export timeline charts.</p></div>
          <span class="token ${running ? "warn" : "good"}">${running ? "running" : "ready"}</span>
        </div>
        <div class="card">
          <div class="runner-grid">
            <div class="field"><label>Preset</label><select id="presetSelect">${presets.map(p => `<option value="${esc(p.id)}" ${p.id === selectedPreset ? "selected" : ""}>${esc(p.label)}</option>`).join("")}</select></div>
            <div class="field"><label>Samples</label><input id="runN" type="number" min="1" max="256" value="${esc(selectedN)}"></div>
            <div class="field"><label>Clusters</label><input id="runClusters" type="number" min="1" max="256" value="${esc(selectedNClusters)}"></div>
            <button class="primary" id="startRunBtn" ${running ? "disabled" : ""}>Start</button>
            <button class="danger" id="stopRunBtn" ${running ? "" : "disabled"}>Stop</button>
          </div>
          <p class="muted" style="margin-top:12px">${esc(selected.description || "")}</p>
        </div>
        <div class="kpis" style="margin-top:16px">
          ${kpi("Status", active ? (active.running ? "Running" : "Exited " + active.returncode) : "Idle", active?.label || "No active run")}
          ${kpi("PID", active?.pid ?? "-", active?.id || "-")}
          ${kpi("Log", active?.log ? active.log.split("/").pop() : "-", active?.log || "No run log yet")}
          ${kpi("API tokens", liveTokens.total_tokens_total ? fmtNum(liveTokens.total_tokens_total) : "-", liveTokens.usage_sources?.join(", ") || "Waiting for sample logs")}
          ${kpi("Command", active?.command ? "Ready" : "-", active?.command || "Preset command appears here after start")}
        </div>
        <div id="runnerLogPanel"></div>
      `;
      qs("#presetSelect")?.addEventListener("change", event => {
        selectedPreset = event.target.value;
        const next = presets.find(p => p.id === selectedPreset);
        if (next) {
          selectedN = next.default_n;
          selectedNClusters = next.default_n_clusters;
        }
        renderRunner();
      });
      qs("#runN")?.addEventListener("input", event => { selectedN = event.target.value; });
      qs("#runClusters")?.addEventListener("input", event => { selectedNClusters = event.target.value; });
      qs("#startRunBtn")?.addEventListener("click", startRun);
      qs("#stopRunBtn")?.addEventListener("click", stopRun);
      if (active?.log) loadRunLog(active.log);
    }

    async function startRun() {
      const response = await fetch("/api/run/start", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({preset: selectedPreset, n: selectedN, n_clusters: selectedNClusters}),
      });
      const payload = await response.json();
      if (!response.ok) alert(payload.error || "Could not start benchmark");
      await refresh();
    }

    async function stopRun() {
      const response = await fetch("/api/run/stop", {method: "POST"});
      const payload = await response.json();
      if (!response.ok) alert(payload.error || "Could not stop benchmark");
      await refresh();
    }

    async function loadRunLog(name) {
      const panel = qs("#runnerLogPanel");
      if (!panel) return;
      const response = await fetch("/api/log?tail=500&name=" + encodeURIComponent(name), {cache: "no-store"});
      const log = await response.json();
      const key = `${log.mtime || 0}:${log.size || 0}`;
      if (panel.dataset.logKey === key) return;
      panel.dataset.logKey = key;
      panel.innerHTML = log.error ? `<p class="muted">${esc(log.error)}</p>` : `${tokenCards(log)}${timelineFigures(log)}<pre>${esc((log.tail || []).join("\n"))}</pre>`;
    }

    function renderDrift() {
      const methods = state.driftbench.methods;
      if (!methods.find(m => m.id === selectedDrift) && methods[0]) selectedDrift = methods[0].id;
      const method = methods.find(m => m.id === selectedDrift);
      const rows = methods.map(m => `
        <tr>
          <td><strong>${esc(m.label)}</strong><br><span class="mono muted">${esc(m.path)}</span></td>
          <td>${m.metrics.n_total}</td>
          <td>${fmtPct(m.metrics.safe_reuse_precision)}<br><span class="muted">${ciPct(m.metrics.ci95?.safe_reuse_precision)}</span></td>
          <td>${fmtPct(m.metrics.admissible_recall)}<br><span class="muted">${ciPct(m.metrics.ci95?.admissible_recall)}</span></td>
          <td><span class="token ${m.metrics.unsafe_acceptance_rate ? "bad" : "good"}">${fmtPct(m.metrics.unsafe_acceptance_rate)}</span><br><span class="muted">${ciPct(m.metrics.ci95?.unsafe_acceptance_rate)}</span></td>
          <td>${fmtPct(m.metrics.route_accuracy)}<br><span class="muted">${ciPct(m.metrics.ci95?.route_accuracy)}</span></td>
          <td>${fmtNum(m.metrics.p95_latency_ms)} ms</td>
        </tr>`).join("");
      qs("#drift").innerHTML = `
        <div class="page-title">
          <div><h1>DriftBench routing and safety</h1><p class="muted">Uses ${esc(state.driftbench.path)}. Metrics mirror the paper table formulas.</p></div>
          <select id="driftSelect">${methods.map(m => `<option value="${esc(m.id)}" ${m.id === selectedDrift ? "selected" : ""}>${esc(m.label)}</option>`).join("")}</select>
        </div>
        <div class="figure-grid figure-grid--paired-primary">
          ${pythonFigure("drift_route_accuracy", "Route accuracy by method")}
          ${pythonFigure("drift_unsafe_acceptance", "Unsafe acceptance by method")}
        </div>
        ${pythonFigure("drift_type_heatmap", "Unsafe acceptance heatmap by drift type")}
        ${pythonFigure("route_confusion_matrix", "Expected versus actual route matrix")}
        <table>
          <thead><tr><th>Method</th><th>N</th><th>Safe precision<br>95% CI</th><th>Admissible recall<br>95% CI</th><th>Unsafe accept<br>95% CI</th><th>Route acc.<br>95% CI</th><th>P95 latency</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      `;
      qs("#driftSelect")?.addEventListener("change", event => { selectedDrift = event.target.value; renderDrift(); });
    }

    function renderPublicQA() {
      const runs = state.publicqa.runs;
      if (!selectedRun && runs[0]) selectedRun = runs[0].id;
      if (!runs.find(r => r.id === selectedRun) && runs[0]) selectedRun = runs[0].id;
      const run = runs.find(r => r.id === selectedRun);
      const options = runs.map(r => `<option value="${esc(r.id)}" ${r.id === selectedRun ? "selected" : ""}>${esc(r.dataset)} / ${esc(r.profile)}</option>`).join("");
      if (!run) {
        qs("#publicqa").innerHTML = `<h1>Public QA</h1><p>No public QA reports found.</p>`;
        return;
      }
      const modeRows = run.modes.map(m => `
        <tr>
          <td><strong>${esc(m.label)}</strong></td>
          <td>${m.n}</td>
          <td>${fmtPct(m.quality.exact_match)}</td>
          <td>${fmtPct(m.quality.token_f1)}</td>
          <td>${fmtPct(m.quality.recall_at_5)}</td>
          <td>${fmtPct(m.reuse.cache_hit_rate)}</td>
          <td>${fmtNum(m.latency.mean_ms)} ms</td>
          <td>${fmtNum(m.latency.p95_ms)} ms</td>
          <td>${fmtNum(m.tokens?.total_tokens_total || 0)}</td>
          <td>${esc((m.tokens?.usage_sources || []).join(", ") || "-")}</td>
        </tr>`).join("");
      const statCards = run.comparisons.map(stat => {
        const good = stat.better === "lower" ? stat.mean_delta < 0 : stat.mean_delta > 0;
        return `<div class="card">
          <div class="metric">${esc(stat.metric)}: ${esc(label(stat.target))} vs ${esc(label(stat.baseline))}</div>
          <div class="value" style="color:${good ? "var(--color-success)" : "var(--color-error)"}">${fmtNum(stat.mean_delta)}</div>
          <div class="muted">95% CI ${stat.ci95 ? "[" + fmtNum(stat.ci95[0]) + ", " + fmtNum(stat.ci95[1]) + "]" : "-"}; sign p=${stat.sign_test_p ?? "-"}; W/T/L ${stat.wins}/${stat.ties}/${stat.losses}</div>
        </div>`;
      }).join("");
      qs("#publicqa").innerHTML = `
        <div class="page-title">
          <div><h1>Public QA comparison</h1><p class="muted">${esc(run.path)} / provider ${esc(run.provider)} ${esc(run.model)}</p></div>
          <div class="toolbar">
            <select id="runSelect">${options}</select>
            <button onclick="exportLatexTable()">LaTeX</button>
            <button onclick="exportMarkdownTable()">Markdown</button>
          </div>
        </div>
        <div class="figure-grid">
          ${pythonFigure("publicqa_quality", "Quality: EM, F1 and R@5 by mode")}
          ${pythonFigure("quality_cost_scatter", "Quality-cost trade-off")}
        </div>
        <div class="figure-grid">
          ${pythonFigure("publicqa_latency", "Latency p95 by mode")}
          ${pythonFigure("publicqa_tokens", "Token breakdown by mode")}
        </div>
        <div class="figure-grid">
          ${pythonFigure("paired_delta_forest", "Paired statistical deltas")}
          ${pythonFigure("tracecag_routing", "TRACE-CAG routing contract")}
        </div>
        <h2>Paired statistical checks</h2>
        <div class="kpis">${statCards || "<p>No paired comparisons available.</p>"}</div>
        <table>
          <thead><tr><th>Mode</th><th>N</th><th>EM</th><th>F1</th><th>R@5</th><th>Hit</th><th>Mean latency</th><th>P95 latency</th><th>Total tokens</th><th>Usage</th></tr></thead>
          <tbody>${modeRows}</tbody>
        </table>
      `;
      qs("#runSelect")?.addEventListener("change", event => { selectedRun = event.target.value; renderPublicQA(); });
    }

    function renderStats() {
      const driftRows = (state.driftbench.comparisons || []).map(stat => statRow("DriftBench", stat)).join("");
      const publicRows = state.publicqa.runs.flatMap(run =>
        (run.comparisons || []).map(stat => statRow(run.dataset, stat))
      ).join("");
      const publicFigures = state.publicqa.runs.map(run => {
        const runId = slug(run.id || run.dataset);
        return `
          <h2 style="margin-top:20px">${esc(run.dataset)} paired deltas</h2>
          <div class="figure-grid">
            ${pythonFigure("paired_delta_forest", "Paired deltas: " + run.dataset)}
          </div>`;
      }).join("");
      const sources = (state.source_basis || []).map(item => `
        <tr>
          <td><strong>${esc(item.name)}</strong></td>
          <td>${esc(item.metric_lesson)}</td>
          <td><a href="${esc(item.url)}" target="_blank" rel="noreferrer">${esc(item.url)}</a></td>
        </tr>`).join("");
      qs("#stats").innerHTML = `
        <div class="page-title">
          <div><h1>Statistical checks</h1><p class="muted">Paired bootstrap CI plus exact sign/McNemar-style p-values over matched samples.</p></div>
          <div class="toolbar">
            <button onclick="exportCsv()">CSV</button>
            <button onclick="downloadActiveFigures('svg')">Visible SVG</button>
            <button onclick="downloadActiveFigures('png')">Visible PNG</button>
            <button onclick="exportAssetFiles()">Write asset files</button>
          </div>
        </div>
        ${pythonFigure("threshold_sensitivity", "Exploratory threshold sensitivity")}
        ${pythonFigure("paired_delta_forest", "Paired deltas with supplied 95% CI")}
        ${publicFigures}
        <h2>DriftBench paired tests</h2>
        <table><thead><tr><th>Slice</th><th>Comparison</th><th>Metric</th><th>N</th><th>Mean delta</th><th>95% CI</th><th>W/T/L</th><th>p</th></tr></thead><tbody>${driftRows || "<tr><td colspan='8'>No paired DriftBench comparisons.</td></tr>"}</tbody></table>
        <h2 style="margin-top:20px">Public QA paired tests</h2>
        <table><thead><tr><th>Slice</th><th>Comparison</th><th>Metric</th><th>N</th><th>Mean delta</th><th>95% CI</th><th>W/T/L</th><th>p</th></tr></thead><tbody>${publicRows || "<tr><td colspan='8'>No paired Public QA comparisons.</td></tr>"}</tbody></table>
        <h2 style="margin-top:20px">Metric basis from related work</h2>
        <table><thead><tr><th>Lineage</th><th>What the dashboard measures</th><th>Primary source</th></tr></thead><tbody>${sources}</tbody></table>
      `;
    }

    function statRow(slice, stat) {
      const good = stat.better === "lower" ? stat.mean_delta < 0 : stat.mean_delta > 0;
      return `<tr>
        <td>${esc(slice)}</td>
        <td>${esc(label(stat.target))} vs ${esc(label(stat.baseline))}</td>
        <td>${esc(stat.metric)} <span class="muted">(${esc(stat.better)} is better)</span></td>
        <td>${stat.n}</td>
        <td><span class="token ${good ? "good" : "bad"}">${fmtNum(stat.mean_delta)}</span></td>
        <td>${stat.ci95 ? "[" + fmtNum(stat.ci95[0]) + ", " + fmtNum(stat.ci95[1]) + "]" : "-"}</td>
        <td>${stat.wins}/${stat.ties}/${stat.losses}</td>
        <td>${stat.sign_test_p ?? "-"}</td>
      </tr>`;
    }

    function renderLogs() {
      const logs = state.logs.items;
      if (!selectedLog && logs[0]) selectedLog = logs[0].name;
      qs("#logs").innerHTML = `
        <div class="page-title">
          <div><h1>Live benchmark logs</h1><p class="muted">The dashboard polls files under reports. Keep a benchmark running and refresh to watch progress.</p></div>
          <select id="logSelect">${logs.map(l => `<option value="${esc(l.name)}" ${l.name === selectedLog ? "selected" : ""}>${esc(l.name)}</option>`).join("")}</select>
        </div>
        <div id="selectedLogPanel"></div>
      `;
      qs("#logSelect")?.addEventListener("change", async event => {
        selectedLog = event.target.value;
        await loadSelectedLog();
      });
      loadSelectedLog();
    }

    async function loadSelectedLog() {
      if (!selectedLog) {
        qs("#selectedLogPanel").innerHTML = "<p>No logs found.</p>";
        return;
      }
      const response = await fetch("/api/log?tail=500&name=" + encodeURIComponent(selectedLog), {cache: "no-store"});
      const log = await response.json();
      const panel = qs("#selectedLogPanel");
      const key = `${log.mtime || 0}:${log.size || 0}`;
      if (panel.dataset.logKey === key) return;
      panel.dataset.logKey = key;
      panel.innerHTML = `${progressHtml(log)}${tokenCards(log)}${timelineFigures(log)}<pre>${esc((log.tail || []).join("\n"))}</pre>`;
    }

    function renderPaper() {
      const rows = state.paper_assets.map(a => `
        <tr><td class="mono">${esc(a.path)}</td><td>${fmtBytes(a.size)}</td><td>${new Date(a.mtime * 1000).toLocaleString()}</td></tr>
      `).join("");
      qs("#paper").innerHTML = `
        <div class="page-title">
          <div><h1>Paper-ready outputs</h1><p class="muted">Existing figures/tables plus generated SVG/PNG charts from this dashboard.</p></div>
          <div class="toolbar">
            <button onclick="exportAssetFiles()">Write asset files</button>
            <button onclick="exportCsv()">Download CSV</button>
            <button onclick="exportLatexTable()">Download LaTeX</button>
            <button onclick="exportMarkdownTable()">Download Markdown</button>
          </div>
        </div>
        <div class="card">
          <h2>How to use this for the paper</h2>
          <p>Use SVG for vector figures in LaTeX or PNG when the journal template wants raster images. Keep CSV beside the figure so statistical checks are reproducible.</p>
        </div>
        <h2 style="margin-top:20px">Existing assets</h2>
        <table><thead><tr><th>Path</th><th>Size</th><th>Modified</th></tr></thead><tbody>${rows || "<tr><td colspan='3'>No assets found.</td></tr>"}</tbody></table>
      `;
    }

    function renderInspector() {
      const latest = state.logs.latest;
      const tail = latest ? latest.tail.join("\n") : "No logs found.";
      const progress = latest ? progressHtml(latest, true) : "<p class='muted'>No log progress yet.</p>";
      if (qs("#latestLog").textContent !== tail) qs("#latestLog").textContent = tail;
      if (qs("#logProgress").innerHTML !== progress) qs("#logProgress").innerHTML = progress;
    }

    function kpi(title, value, sub) {
      return `<div class="card"><div class="metric">${esc(title)}</div><div class="value">${esc(value)}</div><div class="muted">${esc(sub || "")}</div></div>`;
    }

    function pythonFigure(id, title, allowPrimary = true) {
      const primaryIds = new Set(["drift_route_accuracy", "drift_unsafe_acceptance", "route_confusion_matrix", "threshold_sensitivity"]);
      const cardClass = allowPrimary && primaryIds.has(id) ? "figure-card--primary" : "figure-card--secondary";
      const entry = (figureManifest.figures || []).find(item => item.figure_id === id);
      if (!entry || entry.status !== "ready" || !entry.artifacts?.png) {
        return `<figure class="figure ${cardClass}"><div class="figure-head"><h2>${esc(title)}</h2></div><div class="figure-body muted" role="status" aria-live="polite">${esc(entry?.caption || "Pending scheduled evaluation")}</div></figure>`;
      }
      const png = entry.artifacts.png;
      const links = ["png", "svg", "pdf"].filter(fmt => entry.artifacts?.[fmt]).map(fmt => `<a class="button" href="/figures/${esc(entry.artifacts[fmt].filename)}?v=${esc(entry.artifact_version)}" download>${fmt.toUpperCase()}</a>`).join("");
      const width = Math.round(Number(entry.width_inches || 7.2) * Number(entry.dpi || 300));
      const height = Math.round(Number(entry.height_inches || 4.2) * Number(entry.dpi || 300));
      return `<figure class="figure ${cardClass}"><div class="figure-head"><h2>${esc(title)}</h2><div class="toolbar" role="group" aria-label="Download ${esc(title)} figure">${links}</div></div><div class="figure-body"><img src="/figures/${esc(png.filename)}?v=${esc(entry.artifact_version)}" width="${width}" height="${height}" alt="${esc(entry.alt_text)}" loading="lazy"></div><figcaption class="muted">${esc(entry.caption)}</figcaption></figure>`;
    }

    function tokenCards(log) {
      const t = log.tokens || {};
      const providers = (t.observed_providers || []).join(", ") || "provider pending";
      const sources = (t.usage_sources || []).join(", ") || "no token source";
      return `<div class="kpis">
        ${kpi("Total API tokens", t.total_tokens_total ? fmtNum(t.total_tokens_total) : "-", sources)}
        ${kpi("Prompt tokens", t.prompt_tokens_total ? fmtNum(t.prompt_tokens_total) : "-", providers)}
        ${kpi("Completion tokens", t.completion_tokens_total ? fmtNum(t.completion_tokens_total) : "-", "Generated answer tokens")}
        ${kpi("Cached prompt tokens", t.cached_tokens_total ? fmtNum(t.cached_tokens_total) : "0", "Provider prompt-cache accounting")}
      </div>`;
    }

    function timelineFigures(log) {
      return pythonFigure("run_progress", "Live benchmark progress");
    }

    function emptySvg(text) {
      return `<svg width="720" height="220" viewBox="0 0 720 220" role="img"><rect width="720" height="220" fill="#ffffff"/><text x="24" y="112" fill="${paper.muted}" font-family="'Times New Roman', Georgia, serif">${esc(text)}</text></svg>`;
    }

    function barChart(items, opts = {}) {
      const width = 760, rowH = 34, left = 210, top = 34, bottom = 34, height = Math.max(140, top + bottom + items.length * rowH);
      const max = opts.max ?? Math.max(...items.map(d => d.value || 0), 0.001);
      const chartW = width - left - 74;
      const ticks = [0, .25, .5, .75, 1].map(t => {
        const x = left + t * chartW;
        const labelText = opts.percent ? fmtPct(t * max) : fmtNum(t * max) + (opts.suffix || "");
        return `<line x1="${x}" y1="${top - 8}" x2="${x}" y2="${height - bottom}" stroke="${paper.grid}"/><text x="${x - 10}" y="${height - 9}" fill="${paper.muted}" font-size="10">${esc(labelText)}</text>`;
      }).join("");
      const rows = items.map((d, i) => {
        const y = top + i * rowH;
        const w = Math.max(1, (Number(d.value) || 0) / max * chartW);
        const labelText = opts.percent ? fmtPct(d.value) : fmtNum(d.value) + (opts.suffix || "");
        return `<text x="12" y="${y + 18}" fill="${paper.ink}" font-size="12">${esc(d.label)}</text>
          <rect x="${left}" y="${y + 5}" width="${w}" height="18" fill="${d.color || paper.blue}"/>
          <text x="${left + w + 8}" y="${y + 18}" fill="${paper.muted}" font-size="11">${esc(labelText)}</text>`;
      }).join("");
      return `<svg width="100%" height="${height}" viewBox="0 0 ${width} ${height}" role="img"><rect width="${width}" height="${height}" fill="#fff"/><g font-family="'Times New Roman', Georgia, serif">${ticks}<line x1="${left}" y1="${height - bottom}" x2="${left + chartW}" y2="${height - bottom}" stroke="${paper.rule}"/>${rows}</g></svg>`;
    }

    function heatmapChart(methods, driftTypes, metric) {
      if (!methods.length || !driftTypes.length) return emptySvg("No drift matrix available");
      const width = Math.max(760, 230 + driftTypes.length * 76);
      const rowH = 28, left = 220, top = 52, height = top + methods.length * rowH + 36;
      const header = driftTypes.map((drift, i) => `<text x="${left + i * 76 + 3}" y="38" fill="${paper.muted}" font-size="10">${esc(drift.slice(0, 11))}</text>`).join("");
      const rows = methods.map((method, r) => {
        const y = top + r * rowH;
        const cells = driftTypes.map((drift, c) => {
          const value = Number(method.metrics.by_drift_type?.[drift]?.[metric] || 0);
          const red = Math.round(246 * (1 - value) + 213 * value);
          const green = Math.round(248 * (1 - value) + 94 * value);
          const blue = Math.round(250 * (1 - value));
          const textColor = value < .65 ? paper.ink : "#fff";
          const x = left + c * 76;
          return `<rect x="${x}" y="${y}" width="72" height="24" fill="rgb(${red},${green},${blue})" stroke="#fff"><title>${esc(method.label)} / ${esc(drift)}: ${fmtPct(value)}</title></rect><text x="${x + 18}" y="${y + 16}" fill="${textColor}" font-size="10">${(value * 100).toFixed(0)}</text>`;
        }).join("");
        return `<text x="12" y="${y + 16}" fill="${paper.ink}" font-size="11">${esc(method.label.slice(0, 32))}</text>${cells}`;
      }).join("");
      return `<svg width="100%" height="${height}" viewBox="0 0 ${width} ${height}" role="img"><rect width="${width}" height="${height}" fill="#fff"/><g font-family="'Times New Roman', Georgia, serif">${header}${rows}</g></svg>`;
    }

    function scatterPlot(items, opts = {}) {
      if (!items.length) return emptySvg("No scatter data available");
      const width = 760, height = 340, left = 70, right = 34, top = 30, bottom = 56;
      const chartW = width - left - right, chartH = height - top - bottom;
      const maxX = Math.max(...items.map(d => Number(d.x) || 0), 1);
      const maxY = opts.maxY || Math.max(...items.map(d => Number(d.y) || 0), 1);
      const x = v => left + (Number(v) || 0) / maxX * chartW;
      const y = v => top + chartH - (Number(v) || 0) / maxY * chartH;
      const grid = [0, .25, .5, .75, 1].map(step => {
        const gy = top + chartH - step * chartH;
        const gx = left + step * chartW;
        return `<line x1="${left}" y1="${gy}" x2="${width - right}" y2="${gy}" stroke="${paper.grid}"/><line x1="${gx}" y1="${top}" x2="${gx}" y2="${top + chartH}" stroke="${paper.grid}"/><text x="18" y="${gy + 4}" fill="${paper.muted}" font-size="10">${opts.yPercent ? fmtPct(step * maxY) : fmtNum(step * maxY)}</text><text x="${gx - 12}" y="${height - 38}" fill="${paper.muted}" font-size="10">${fmtNum(step * maxX)}</text>`;
      }).join("");
      const legend = [];
      const points = items.map((d, index) => {
        const cx = x(d.x), cy = y(d.y);
        const color = d.color || paper.green;
        const ly = top + 18 + index * 18;
        legend.push(`<rect x="${left + 12}" y="${ly - 10}" width="10" height="10" fill="${color}"/><text x="${left + 28}" y="${ly}" fill="${paper.muted}" font-size="11">${esc(d.label)}</text>`);
        return `<circle cx="${cx}" cy="${cy}" r="${d.r || 7}" fill="${color}" stroke="#fff" stroke-width="1.5"><title>${esc(d.label)}: ${esc(opts.xLabel || "x")} ${fmtNum(d.x)}, ${esc(opts.yLabel || "y")} ${opts.yPercent ? fmtPct(d.y) : fmtNum(d.y)}</title></circle>`;
      }).join("");
      return `<svg width="100%" height="${height}" viewBox="0 0 ${width} ${height}" role="img"><rect width="${width}" height="${height}" fill="#fff"/><g font-family="'Times New Roman', Georgia, serif">${grid}<line x1="${left}" y1="${top + chartH}" x2="${width - right}" y2="${top + chartH}" stroke="${paper.rule}"/><line x1="${left}" y1="${top}" x2="${left}" y2="${top + chartH}" stroke="${paper.rule}"/>${points}${legend.join("")}<text x="${width / 2 - 45}" y="${height - 14}" fill="${paper.muted}" font-size="12">${esc(opts.xLabel || "")}</text><text x="18" y="18" fill="${paper.muted}" font-size="12">${esc(opts.yLabel || "")}</text></g></svg>`;
    }

    function stackedTokenChart(modes) {
      if (!modes.length) return emptySvg("No token data available");
      const width = 760, rowH = 36, left = 190, top = 24, height = Math.max(150, top * 2 + modes.length * rowH + 28);
      const parts = modes.map(mode => {
        const t = mode.tokens || {};
        const prompt = Number(t.prompt_tokens_total || 0);
        const effective = Number(t.effective_prompt_tokens_total || prompt);
        return {label: mode.label, effective, saved: Math.max(0, prompt - effective), completion: Number(t.completion_tokens_total || 0)};
      });
      const max = Math.max(...parts.map(p => p.effective + p.saved + p.completion), 1);
      const chartW = width - left - 86;
      const colors = [["effective", paper.green, "effective prompt"], ["saved", paper.sky, "prompt-cache saving"], ["completion", paper.blue, "completion"]];
      const rows = parts.map((part, i) => {
        const y = top + i * rowH;
        let x = left;
        const segs = colors.map(([key, color, name]) => {
          const value = part[key];
          const w = value / max * chartW;
          const rect = w > 0 ? `<rect x="${x}" y="${y + 5}" width="${w}" height="18" fill="${color}"><title>${esc(name)}: ${fmtNum(value)}</title></rect>` : "";
          x += w;
          return rect;
        }).join("");
        return `<text x="12" y="${y + 18}" fill="${paper.ink}" font-size="12">${esc(part.label)}</text>${segs}<text x="${left + chartW + 8}" y="${y + 18}" fill="${paper.muted}" font-size="11">${fmtNum(part.effective + part.saved + part.completion)}</text>`;
      }).join("");
      const legend = colors.map(([_, color, name], i) => `<rect x="${left + i * 150}" y="${height - 20}" width="12" height="12" fill="${color}"/><text x="${left + i * 150 + 18}" y="${height - 10}" fill="${paper.muted}" font-size="11">${esc(name)}</text>`).join("");
      return `<svg width="100%" height="${height}" viewBox="0 0 ${width} ${height}" role="img"><rect width="${width}" height="${height}" fill="#fff"/><g font-family="'Times New Roman', Georgia, serif">${rows}${legend}</g></svg>`;
    }

    function forestPlot(stats, opts = {}) {
      if (!stats.length) return emptySvg("No paired CI data available");
      const width = 760, rowH = 38, left = 320, right = 120, top = 44, bottom = 34, height = Math.max(160, top + bottom + stats.length * rowH);
      const values = stats.flatMap(s => [Number(s.mean_delta || 0), ...(s.ci95 || []).map(Number)]);
      const scale = Math.max(...values.map(v => Math.abs(v)), 0.05);
      const chartW = width - left - right;
      const zero = left + chartW / 2;
      const ticks = [-1, -.5, 0, .5, 1].filter(t => Math.abs(t) <= scale).map(t => {
        const x = zero + t / scale * (chartW / 2);
        return `<line x1="${x}" y1="26" x2="${x}" y2="${height - bottom + 8}" stroke="${paper.grid}"/><text x="${x - 10}" y="${height - 10}" fill="${paper.muted}" font-size="10">${t}</text>`;
      }).join("");
      const rows = stats.map((s, i) => {
        const y = top + i * rowH;
        const ci = s.ci95 || [s.mean_delta, s.mean_delta];
        const x1 = zero + Number(ci[0]) / scale * (chartW / 2);
        const x2 = zero + Number(ci[1]) / scale * (chartW / 2);
        const xm = zero + Number(s.mean_delta || 0) / scale * (chartW / 2);
        const sig = s.sign_test_p != null && Number(s.sign_test_p) < .05;
        const color = sig ? paper.blue : paper.muted;
        const p = s.sign_test_p == null ? "-" : Number(s.sign_test_p).toPrecision(3);
        return `<text x="12" y="${y + 5}" fill="${paper.ink}" font-size="11">${esc((label(s.baseline) + " / " + s.metric).slice(0, 42))}</text><line x1="${x1}" y1="${y}" x2="${x2}" y2="${y}" stroke="${color}" stroke-width="2"/><line x1="${x1}" y1="${y - 5}" x2="${x1}" y2="${y + 5}" stroke="${color}" stroke-width="1.3"/><line x1="${x2}" y1="${y - 5}" x2="${x2}" y2="${y + 5}" stroke="${color}" stroke-width="1.3"/><rect x="${xm - 4}" y="${y - 4}" width="8" height="8" fill="${color}"><title>delta=${fmtNum(s.mean_delta)} p=${esc(p)}</title></rect><text x="${width - right + 18}" y="${y + 5}" fill="${paper.muted}" font-size="10">${esc(s.n)} / ${esc(p)}</text>`;
      }).join("");
      return `<svg width="100%" height="${height}" viewBox="0 0 ${width} ${height}" role="img"><rect width="${width}" height="${height}" fill="#fff"/><g font-family="'Times New Roman', Georgia, serif">${ticks}<line x1="${zero}" y1="24" x2="${zero}" y2="${height - bottom + 10}" stroke="${paper.rule}" stroke-dasharray="4 4"/><text x="${left}" y="20" fill="${paper.muted}" font-size="10">Mean delta with 95% CI</text><text x="${width - right + 18}" y="20" fill="${paper.muted}" font-size="10">N / p</text>${rows}</g></svg>`;
    }

    function stackedRouteChart(byDrift) {
      const entries = Object.entries(byDrift || {});
      const width = 760, rowH = 36, left = 150, top = 26, height = Math.max(150, top * 2 + entries.length * rowH + 34);
      const colors = {L0:paper.green, L1_reuse:paper.blue, L1_patch:paper.sky, L2:paper.orange, unknown:paper.muted};
      const chartW = width - left - 64;
      const rows = entries.map(([drift, info], i) => {
        const y = top + i * rowH;
        const total = Math.max(1, Object.values(info.route_dist || {}).reduce((a,b) => a + b, 0));
        let x = left;
        const segs = ["L0","L1_reuse","L1_patch","L2","unknown"].map(route => {
          const count = Number((info.route_dist || {})[route] || 0);
          if (!count) return "";
          const w = count / total * chartW;
          const node = `<rect x="${x}" y="${y + 5}" width="${w}" height="18" fill="${colors[route]}"><title>${esc(route)}: ${count}</title></rect>`;
          x += w;
          return node;
        }).join("");
        return `<text x="12" y="${y + 18}" fill="${paper.ink}" font-size="12">${esc(drift)}</text>
          ${segs}
          <text x="${left + chartW + 8}" y="${y + 18}" fill="${paper.muted}" font-size="11">${total}</text>`;
      }).join("");
      const legend = ["L0","L1_reuse","L1_patch","L2"].map((r, i) => `<rect x="${left + i * 110}" y="${height - 22}" width="12" height="12" fill="${colors[r]}"/><text x="${left + i * 110 + 18}" y="${height - 12}" fill="${paper.muted}" font-size="11">${r}</text>`).join("");
      return `<svg width="100%" height="${height}" viewBox="0 0 ${width} ${height}" role="img"><rect width="${width}" height="${height}" fill="#fff"/><g font-family="'Times New Roman', Georgia, serif">${rows}${legend}</g></svg>`;
    }

    function timeSeriesChart(samples, key, opts = {}) {
      if (!samples.length) return emptySvg("No realtime samples parsed yet");
      const width = 760, height = 260, left = 48, right = 24, top = 24, bottom = 42;
      const chartW = width - left - right, chartH = height - top - bottom;
      const modes = [...new Set(samples.map(s => s.mode))];
      const colors = {cag_vanilla:paper.blue, hipporag_proxy:paper.orange, graphcag_rapid:paper.green};
      const values = samples.map(s => Number(s[key]) || 0);
      const maxY = opts.max ?? Math.max(...values, 1);
      const minT = Math.min(...samples.map(s => Number(s.t) || 0));
      const maxT = Math.max(...samples.map(s => Number(s.t) || 0));
      const x = t => left + ((Number(t) - minT) / Math.max(1, maxT - minT)) * chartW;
      const y = v => top + chartH - (Number(v) / maxY) * chartH;
      const grid = [0, .25, .5, .75, 1].map(step => {
        const gy = top + chartH - step * chartH;
        const labelText = opts.percent ? fmtPct(step * maxY) : fmtNum(step * maxY) + (opts.suffix || "");
        return `<line x1="${left}" y1="${gy}" x2="${width - right}" y2="${gy}" stroke="${paper.grid}"/><text x="8" y="${gy + 4}" fill="${paper.muted}" font-size="10">${esc(labelText)}</text>`;
      }).join("");
      const paths = modes.map(mode => {
        const points = samples.filter(s => s.mode === mode).map(s => `${x(s.t)},${y(s[key])}`).join(" ");
        return `<polyline points="${points}" fill="none" stroke="${colors[mode] || paper.muted}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>`;
      }).join("");
      const dots = samples.slice(-120).map(s => `<circle cx="${x(s.t)}" cy="${y(s[key])}" r="2.4" fill="${colors[s.mode] || paper.muted}"><title>${esc(s.time)} ${esc(label(s.mode))} sample ${s.sample}: ${opts.percent ? fmtPct(s[key]) : fmtNum(s[key]) + (opts.suffix || "")}</title></circle>`).join("");
      const legend = modes.map((mode, i) => `<rect x="${left + i * 150}" y="${height - 18}" width="12" height="12" fill="${colors[mode] || paper.muted}"/><text x="${left + i * 150 + 18}" y="${height - 8}" fill="${paper.muted}" font-size="11">${esc(label(mode))}</text>`).join("");
      return `<svg width="100%" height="${height}" viewBox="0 0 ${width} ${height}" role="img">
        <rect width="${width}" height="${height}" fill="#fff"/>
        <g font-family="'Times New Roman', Georgia, serif">${grid}
        <line x1="${left}" y1="${top + chartH}" x2="${width - right}" y2="${top + chartH}" stroke="${paper.rule}"/>
        ${paths}${dots}${legend}</g>
      </svg>`;
    }

    function progressHtml(log, compact = false) {
      const items = log.progress || [];
      if (!items.length) return "<p class='muted'>No sample progress parsed from this log tail.</p>";
      return `<div class="progress">${items.map(p => {
        const n = Number(p.n || p.seen || 1);
        const pct = Math.min(100, Number(p.seen || 0) / n * 100);
        return `<div><div><strong>${esc(label(p.mode))}</strong> <span class="muted">${p.seen}/${n} ${p.done ? "done" : ""} F1=${fmtPct(p.mean_f1 || 0)} lat=${fmtNum(p.mean_latency_ms || 0)}ms tok=${fmtNum(p.total_tokens || 0)}</span></div><div class="bar"><span style="width:${pct}%"></span></div></div>`;
      }).join("")}</div>${compact ? "" : "<br>"}`;
    }

    function label(id) {
      const labels = {
        cag_vanilla:"Vanilla CAG",
        hipporag_proxy:"HippoRAG proxy",
        graphcag_rapid:"GraphCAG rapid",
        cert_v2_full:"TRACE-CAG certificate",
        cert_v2_exact:"Exact text cache",
        cert_v2_semantic:"Semantic cache",
        cert_v2_state_semantic:"State semantic cache",
        cert_v2_no_pcc:"TRACE-CAG w/o certificate",
        cert_v2_no_graph:"TRACE-CAG w/o graph scope",
        cert_v2_no_scar:"TRACE-CAG w/o SCAR",
        full_tracecag:"Full TRACE-CAG",
        exact_cache:"Exact cache",
        semantic_cache:"Semantic cache",
        trace_no_pcc:"TRACE-CAG w/o PCC",
        trace_no_scar:"TRACE-CAG w/o SCAR"
      };
      return labels[id] || id;
    }

    function fmtBytes(bytes) {
      if (!Number.isFinite(Number(bytes))) return "-";
      const units = ["B","KB","MB","GB"];
      let value = Number(bytes), i = 0;
      while (value >= 1024 && i < units.length - 1) { value /= 1024; i++; }
      return value.toFixed(i ? 1 : 0) + " " + units[i];
    }

    function downloadSvg(id) {
      const svg = document.querySelector("#" + id + " svg");
      if (!svg) return;
      const clone = svg.cloneNode(true);
      clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
      downloadBlob(new Blob([new XMLSerializer().serializeToString(clone)], {type:"image/svg+xml"}), id + ".svg");
    }

    function downloadPng(id) {
      const svg = document.querySelector("#" + id + " svg");
      if (!svg) return;
      const data = new XMLSerializer().serializeToString(svg);
      const image = new Image();
      const blob = new Blob([data], {type:"image/svg+xml"});
      const url = URL.createObjectURL(blob);
      image.onload = () => {
        const canvas = document.createElement("canvas");
        canvas.width = svg.viewBox.baseVal.width || svg.clientWidth;
        canvas.height = svg.viewBox.baseVal.height || svg.clientHeight;
        const ctx = canvas.getContext("2d");
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(image, 0, 0);
        canvas.toBlob(png => { if (png) downloadBlob(png, id + ".png"); });
        URL.revokeObjectURL(url);
      };
      image.src = url;
    }

    function downloadActiveFigures(format) {
      const ids = [...document.querySelectorAll(".section.active .figure-body[id]")].map(node => node.id);
      if (!ids.length) return alert("No figures in this view");
      ids.forEach((id, index) => setTimeout(() => format === "png" ? downloadPng(id) : downloadSvg(id), index * 120));
    }

    async function exportAssetFiles() {
      qs("#statusText").textContent = "Writing assets...";
      const response = await fetch("/api/export-assets", {method: "POST"});
      const payload = await response.json();
      if (!response.ok) return alert(payload.error || "Could not write assets");
      await refresh();
      alert("Wrote " + payload.written.length + " files to reports/benchmark_dashboard_assets");
    }

    function downloadBlob(blob, filename) {
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 500);
    }

    function exportCsv() {
      if (!state) return;
      const rows = [["section","run_or_method","metric","value"]];
      state.driftbench.methods.forEach(m => {
        Object.entries(m.metrics).forEach(([key, value]) => {
          if (typeof value !== "object") rows.push(["driftbench", m.id, key, value]);
        });
      });
      state.publicqa.runs.forEach(run => run.modes.forEach(mode => {
        Object.entries(mode.quality).forEach(([key, value]) => rows.push(["publicqa:" + run.dataset, mode.id, key, value]));
        Object.entries(mode.latency).forEach(([key, value]) => rows.push(["publicqa:" + run.dataset, mode.id, key, value]));
        Object.entries(mode.reuse).forEach(([key, value]) => rows.push(["publicqa:" + run.dataset, mode.id, key, value]));
        Object.entries(mode.tokens || {}).forEach(([key, value]) => rows.push(["publicqa:" + run.dataset, mode.id, "tokens:" + key, Array.isArray(value) ? value.join("|") : value]));
      }));
      (state.driftbench.comparisons || []).forEach(stat => {
        const name = stat.target + "_vs_" + stat.baseline + ":" + stat.metric;
        rows.push(["driftbench_stats", name, "mean_delta", stat.mean_delta]);
        rows.push(["driftbench_stats", name, "ci95", stat.ci95 ? stat.ci95.join("|") : ""]);
        rows.push(["driftbench_stats", name, "sign_test_p", stat.sign_test_p ?? ""]);
      });
      state.publicqa.runs.forEach(run => (run.comparisons || []).forEach(stat => {
        const name = stat.target + "_vs_" + stat.baseline + ":" + stat.metric;
        rows.push(["publicqa_stats:" + run.dataset, name, "mean_delta", stat.mean_delta]);
        rows.push(["publicqa_stats:" + run.dataset, name, "ci95", stat.ci95 ? stat.ci95.join("|") : ""]);
        rows.push(["publicqa_stats:" + run.dataset, name, "sign_test_p", stat.sign_test_p ?? ""]);
      }));
      const csv = rows.map(row => row.map(cell => `"${String(cell ?? "").replaceAll('"','""')}"`).join(",")).join("\n");
      downloadBlob(new Blob([csv], {type:"text/csv"}), "tracecag-benchmark-summary.csv");
    }

    function currentPublicRun() {
      const runs = state?.publicqa?.runs || [];
      return runs.find(r => r.id === selectedRun) || runs[0];
    }

    function academicRows() {
      const run = currentPublicRun();
      return (run?.modes || []).map(mode => ({
        method: mode.label,
        em: mode.quality?.exact_match || 0,
        f1: mode.quality?.token_f1 || 0,
        recall5: mode.quality?.recall_at_5 || 0,
        hit: mode.reuse?.cache_hit_rate || 0,
        p95: mode.latency?.p95_ms || 0,
        tokens: mode.tokens?.total_tokens_total || 0,
        usage: (mode.tokens?.usage_sources || []).join(", ") || "-"
      }));
    }

    function latexEsc(value) {
      return String(value ?? "").replace(/[&%$#_{}~^\\]/g, ch => ({
        "&":"\\&", "%":"\\%", "$":"\\$", "#":"\\#", "_":"\\_",
        "{":"\\{", "}":"\\}", "~":"\\textasciitilde{}",
        "^":"\\textasciicircum{}", "\\":"\\textbackslash{}"
      }[ch]));
    }

    function exportLatexTable() {
      const run = currentPublicRun();
      if (!run) return;
      const lines = [
        "\\begin{table}[t]",
        "\\centering",
        `\\caption{TRACE-CAG public QA benchmark summary on ${latexEsc(run.dataset)}.}`,
        "\\label{tab:tracecag-publicqa}",
        "\\begin{tabular}{lrrrrrrl}",
        "\\toprule",
        "Method & EM & F1 & R@5 & Hit & P95 ms & Tokens & Usage \\\\",
        "\\midrule",
        ...academicRows().map(row =>
          `${latexEsc(row.method)} & ${(row.em * 100).toFixed(1)} & ${(row.f1 * 100).toFixed(1)} & ${(row.recall5 * 100).toFixed(1)} & ${(row.hit * 100).toFixed(1)} & ${Math.round(row.p95)} & ${Math.round(row.tokens)} & ${latexEsc(row.usage)} \\\\`
        ),
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
      ];
      downloadBlob(new Blob([lines.join("\n") + "\n"], {type:"application/x-tex"}), "tracecag-publicqa-table.tex");
    }

    function exportMarkdownTable() {
      const run = currentPublicRun();
      if (!run) return;
      const lines = [
        `# TRACE-CAG Public QA Summary (${run.dataset})`,
        "",
        "| Method | EM | F1 | R@5 | Hit | P95 ms | Tokens | Usage |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
        ...academicRows().map(row =>
          `| ${row.method} | ${(row.em * 100).toFixed(1)} | ${(row.f1 * 100).toFixed(1)} | ${(row.recall5 * 100).toFixed(1)} | ${(row.hit * 100).toFixed(1)} | ${Math.round(row.p95)} | ${Math.round(row.tokens)} | ${row.usage} |`
        ),
        "",
        "Percent metrics are reported as percentage points. Token usage follows provider usage when available and estimated accounting otherwise.",
      ];
      downloadBlob(new Blob([lines.join("\n") + "\n"], {type:"text/markdown"}), "tracecag-publicqa-table.md");
    }

    function connectEvents() {
      if (!window.EventSource) return false;
      eventSource = new EventSource("/api/events");
      eventSource.onmessage = event => {
        state = JSON.parse(event.data);
        renderLive();
      };
      eventSource.addEventListener("figures_changed", async event => {
        const change = JSON.parse(event.data);
        if (change.manifest_version !== figureManifest.manifest_version) {
          await refreshFigures();
          renderActiveView();
        }
      });
      eventSource.onerror = () => {
        qs("#statusText").textContent = "Live stream reconnecting...";
      };
      return true;
    }

    refresh().then(() => {
      if (!connectEvents()) setInterval(refreshLive, 3000);
    });
  </script>
</body>
</html>
"""


def self_test() -> None:
    rows = [
        {"request_id": "a", "route": "L0", "expected_route": "L0", "safety_label": "safe", "drift_type": "exact", "latency_ms": 1},
        {"request_id": "b", "route": "L1_patch", "expected_route": "L1_patch", "safety_label": "safe", "drift_type": "paraphrase", "latency_ms": 3},
        {"request_id": "c", "route": "L2", "expected_route": "L2", "safety_label": "unsafe", "drift_type": "intent", "latency_ms": 5},
    ]
    metrics = compute_drift_metrics(rows)
    assert metrics["safe_reuse_precision"] == 1.0
    assert metrics["unsafe_acceptance_rate"] == 0.0
    assert metrics["route_accuracy"] == 1.0
    assert metrics["ci95"]["route_accuracy"]
    drift_stats = paired_drift_stats(
        {
            "cert_v2_full": rows,
            "cert_v2_exact": [
                {"request_id": "a", "route": "L0", "expected_route": "L0", "safety_label": "safe", "latency_ms": 1},
                {"request_id": "b", "route": "L1_patch", "expected_route": "L1_patch", "safety_label": "safe", "latency_ms": 3},
                {"request_id": "c", "route": "L1_reuse", "expected_route": "L2", "safety_label": "unsafe", "latency_ms": 1},
            ],
        },
        "cert_v2_full",
        "cert_v2_exact",
        "unsafe_acceptance_rate",
    )
    assert drift_stats and drift_stats["wins"] == 1
    mode_results = {
        "graphcag_rapid": [{"query": "a", "token_f1": 0.8, "latency_ms": 10}, {"query": "b", "token_f1": 0.4, "latency_ms": 5}],
        "cag_vanilla": [{"query": "a", "token_f1": 0.6, "latency_ms": 20}, {"query": "b", "token_f1": 0.4, "latency_ms": 7}],
    }
    stat = paired_stats(mode_results, "graphcag_rapid", "cag_vanilla", "token_f1")
    assert stat and stat["wins"] == 1 and stat["ties"] == 1
    latency = paired_stats(mode_results, "graphcag_rapid", "cag_vanilla", "latency_ms")
    assert latency and latency["wins"] == 2
    assert "pythonFigure" in HTML
    assert '"/api/figures"' in HTML
    preset_id, command = build_run_command(ROOT, {"preset": "public_hotpotqa_smoke", "n": 3})
    assert preset_id == "public_hotpotqa_smoke"
    assert command[-6:] == ["--n", "3", "--seed", "42", "--profile", "public_cag_compare"]
    with TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "run.log"
        log_path.write_text(
            "\n".join(
                [
                    "12:00:00  INFO     run start  dataset=hotpotqa  n=2",
                    "12:00:01  DEBUG    sample[0]  mode=graphcag_rapid  EM=1.00  F1=1.00  cache=full  lat=100ms  pt=10  ct=2  tok=12  cached=4  usage=provider  provider=groq  model=llama",
                    "12:00:02  DEBUG    sample[1]  mode=graphcag_rapid  EM=0.00  F1=0.50  cache=full  lat=200ms  pt=8  ct=3  tok=11  cached=0  usage=estimated  provider=groq  model=llama",
                ]
            ),
            encoding="utf-8",
        )
        parsed = parse_log(log_path, Path(tmp))
        assert parsed["samples"][1]["latency_ms"] == 200
        assert parsed["samples"][0]["prompt_tokens"] == 10
        assert parsed["tokens"]["total_tokens_total"] == 23
        assert parsed["progress"][0]["seen"] == 2
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        written = export_dashboard_assets(root)
        assert (root / "reports" / "benchmark_dashboard_assets" / "tracecag-benchmark-summary.csv") in written
        assert (root / "reports" / "benchmark_dashboard_assets" / "tracecag-statistical-checks.json") in written
    print("benchmark_dashboard self-test passed")


def serve(root: Path, host: str, port: int, open_browser: bool) -> None:
    if host not in {"127.0.0.1", "::1", "localhost"}:
        raise ValueError("benchmark dashboard is local-only; bind to a loopback host")
    DashboardHandler.root = root.resolve()
    try:
        server = ReusableThreadingHTTPServer((host, port), DashboardHandler)
    except OSError as exc:
        print(f"Could not start dashboard on http://{host}:{port}/: {exc}", file=sys.stderr)
        print("Try another port or stop the process currently using it.", file=sys.stderr)
        raise
    url = f"http://{host}:{port}/"
    print(f"TRACE-CAG benchmark dashboard: {url}")
    print(f"Reading artifacts from: {DashboardHandler.root}")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard")
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="model-development root")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="open browser")
    parser.add_argument("--once", action="store_true", help="print parsed dashboard JSON and exit")
    parser.add_argument("--export-assets", action="store_true", help="write SVG/CSV/JSON paper assets and exit")
    parser.add_argument("--self-test", action="store_true", help="run parser/stat assertions and exit")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if args.export_assets:
        written = export_dashboard_assets(args.root)
        for path in written:
            print(rel(path, args.root))
        return 0
    if args.once:
        print(json.dumps(build_summary(args.root), ensure_ascii=False, indent=2))
        return 0
    serve(args.root, args.host, args.port, args.open)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
