"""Re-render the figures of a saved report in the current style, optionally copying the statistical ones to a stable name.

    python -m benchmark.export_figures reports/benchmarks/ircot-rounds-20261018.json --copy-to docs/figures/stats

A report written by the CLI already carries its figure summary; the published-baseline script's report does not, so it is built
here from its arm summaries. Paired deltas are recomputed with the current `reporting/paired.py`, so an old report gets the
`NOT attributable` and `UNRELIABLE` labels it was written before.
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_DEV = HERE.parent
for candidate in (str(MODEL_DEV), str(MODEL_DEV.parent)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

COPY = ("paired_delta_forest", "publicqa_quality")


def load(path: Path) -> dict:
    return json.loads((gzip.open if path.suffix == ".gz" else open)(path, "rt").read())


def baseline_summary(report: dict, stem: str) -> dict:
    """figure_summary for a published-baseline report: one quality entry per arm, from its EM and token F1."""
    from benchmark.tracecag_bench.catalog import MODES
    from benchmark.tracecag_bench.reporting.figure_summary import bounded_mean, build_figure_summary
    from benchmark.tracecag_bench.reporting.paired import paired_deltas

    names = {"contriever": "Contriever (recipe)", "contriever_forced": "Contriever + forced answer", "ours": "Our retriever (recipe)",
             "ours_forced": "Our retriever + forced answer", "none": "Closed-book (recipe)", "none_forced": "Closed-book + forced answer"}
    methods = []
    for arm, s in report["summaries"].items():
        n = s["n_total"]
        methods.append({"method_id": arm, "label": names.get(arm) or (MODES[arm].label if arm in MODES else arm),
                        "quality": {"exact_match": bounded_mean(s["exact_match"], n=n), "f1": bounded_mean(s["token_f1"], n=n)}})
    dataset = report["dataset"]["name"]
    return build_figure_summary(
        result={"figure_metrics": {"methods": methods, "paired_deltas": report["paired_deltas"]}, "observations": report["observations"]},
        config={"model": report.get("model"), "provider": "groq", "evidence_mode": "corpus", "seed": report.get("seed"), "modes": list(report["summaries"])},
        dataset_path=MODEL_DEV / "datasets" / "benchmarks" / dataset / "validation.jsonl", dataset_id=dataset, run_id=stem,
        stage_id="final", suite_id=f"publicqa_{dataset}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("report", type=Path)
    ap.add_argument("--out", type=Path, help="default: <report folder>/figures/<report name>")
    ap.add_argument("--copy-to", type=Path, help="also copy the forest and quality PNGs here as <report name>__<figure>.png")
    args = ap.parse_args()

    from benchmark.tracecag_bench.cli import _export_figures
    from benchmark.tracecag_bench.reporting.paired import paired_deltas

    report = load(args.report)
    stem = args.report.name.split(".")[0]
    summary = report.get("figure_summary") or baseline_summary(report, stem)
    if report.get("fairness") and report.get("observations"):      # CLI reports: refresh the deltas with today's labels
        summary["metrics"]["paired_deltas"] = paired_deltas(report["observations"], report["fairness"])
    out = args.out or Path(args.report).parent / "figures" / stem
    passed = report.get("run_validation", {}).get("passed", True)
    if not passed:
        report["run_validation"] = {"passed": False}
    _export_figures({"figure_summary": summary, "run_validation": {"passed": bool(passed)}}, args.report, argparse.Namespace(no_figures=False, figures_dir=out))
    if args.copy_to:
        args.copy_to.mkdir(parents=True, exist_ok=True)
        manifest = json.loads((out / "manifest.json").read_text())
        for fig in manifest["figures"]:
            if fig["figure_id"] in COPY and fig["status"] == "ready":
                target = args.copy_to / f"{stem}__{fig['figure_id']}.png"
                shutil.copyfile(out / fig["artifacts"]["png"]["filename"], target)
                print("copied ->", target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
