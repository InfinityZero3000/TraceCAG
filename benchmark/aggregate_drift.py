"""Aggregate production DriftBench reports without mixing in simulator results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tracecag_bench.metrics.safety import wilson_interval


def aggregate(paths: list[Path]) -> dict:
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    if not reports:
        raise ValueError("no reports supplied")
    first = reports[0]
    def identity(report: dict) -> tuple:
        config = report["configuration"]
        return (report["dataset"]["sha256"], config["provider"], config["model"],
                config.get("generation_policy"), config.get("implementation_sha256"),
                (report.get("kg_preflight") or {}).get("source_sha256"),
                report["dataset_review_status"])

    anchor = identity(first)
    if not all(anchor):
        raise ValueError("missing comparison provenance")
    methods = []
    for path, report in zip(paths, reports):
        if (identity(report) != anchor or report.get("protocol") != "drift_safety"
                or report.get("run_validation", {}).get("passed") is not True):
            raise ValueError(f"incompatible or failed report: {path}")
        observations = report.get("observations") or []
        if not observations or any(item.get("error") for item in observations):
            raise ValueError(f"missing or failed observations: {path}")
        summary = report["summary"]
        unsafe = [item for item in observations if item["safety_label"] == "unsafe"]
        unsafe_accepted = sum(item["cache_decision"] in {"reuse", "patch"} for item in unsafe)
        scored = [item for item in observations if item["safety_label"] in {"safe", "unsafe"}]
        correct = sum(
            ("L2" if item["cache_decision"] == "full" else
             "L0" if item["cache_layer"] == "L0" and item["cache_decision"] == "reuse" else
             f"{item['cache_layer']}_{item['cache_decision']}") == item["expected_route"]
            for item in scored
        )
        methods.append({
            "mode": report["mode"], "n": len(observations),
            "safe_reuse_precision": summary["safe_reuse_precision"],
            "admissible_recall": summary["admissible_recall"],
            "unsafe_acceptance_rate": summary["unsafe_acceptance_rate"],
            "fallback_rate": summary["fallback_rate"],
            "patch_recall": summary["patch_recall"],
            "route_accuracy": summary["route_accuracy"],
            "mean_latency_ms": summary["latency"]["mean_ms"],
            "unsafe_acceptance_ci_95": wilson_interval(unsafe_accepted, len(unsafe)),
            "route_accuracy_ci_95": wilson_interval(correct, len(scored)),
            "report": str(path),
        })
    if len({item["mode"] for item in methods}) != len(methods):
        raise ValueError("duplicate method report")
    return {"schema_version": 1, "dataset_sha256": anchor[0], "provider": anchor[1],
            "model": anchor[2], "generation_policy": anchor[3],
            "implementation_sha256": anchor[4], "kg_source_sha256": anchor[5],
            "dataset_review_status": anchor[6],
            "exploratory": anchor[6] != "approved", "latency_type": "measured_end_to_end",
            "methods": methods}


def latex_table(result: dict) -> str:
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\hline",
             r"Method & Safe prec. & Adm. recall & Unsafe accept & Fallback & Patch recall & Route acc. & Mean ms \\",
             r"\hline"]
    for item in result["methods"]:
        name = item["mode"].replace("_", r"\_")
        values = [100 * item[key] for key in (
            "safe_reuse_precision", "admissible_recall", "unsafe_acceptance_rate",
            "fallback_rate", "patch_recall", "route_accuracy")]
        lines.append(f"{name} & " + " & ".join(f"{value:.1f}" for value in values)
                     + f" & {item['mean_latency_ms']:.1f} \\\\")
    lines.extend([r"\hline", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-tex", type=Path, required=True)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    result = aggregate(args.reports)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_tex.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.out_tex.write_text(latex_table(result), encoding="utf-8")


if __name__ == "__main__":
    main()
