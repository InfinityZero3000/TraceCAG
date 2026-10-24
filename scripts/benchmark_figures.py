#!/usr/bin/env python3
"""Deterministic, publication-oriented TRACE-CAG benchmark figures.

The renderer deliberately consumes already-aggregated figure summaries.  It
never derives benchmark metrics or confidence intervals.  JavaScript clients
only display the immutable artifacts described by the published manifest.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import textwrap
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

# This must be set before any pyplot import, including imports made by seaborn.
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/tracecag-matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/tracecag-cache")

SCHEMA_VERSION = "tracecag.figure-manifest.v1"
RENDERER_VERSION = "tracecag-mpl-1"
STYLE_VERSION = "research-serif-pastel-2"
# Soft, bright but readable on white; blue and pink lead, as in the HippoRAG 2 figures this style follows.
PALETTE = ["#5B9CF5", "#F08CAE", "#6CCB9B", "#F5B76A", "#A98BE8", "#6CC6D9", "#9AA5B1"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
DPI = 300
BACKEND = "Agg"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
# Must equal CONFIG_FIELDS in benchmark/tracecag_bench/reporting/figure_summary.py: the
# two hash the same dict, and a mismatch makes every figure export fail validation
# (test_figure_export.py::test_renderer_and_producer_hash_the_same_keys).
CONFIG_KEYS = (
    "model", "provider", "generation_policy", "evidence_mode", "seed",
    "cache_repeats", "modes", "route_threshold", "patch_threshold",
    "learned_ranker", "fail_fast", "fail_on_provider_error", "expected_kg_sha256",
)
MEDIA_TYPES = {"png": "image/png", "svg": "image/svg+xml", "pdf": "application/pdf"}


@dataclass(frozen=True)
class FigureSpec:
    figure_id: str
    input_path: str
    suite_scope: str
    size_inches: tuple[float, float]
    eligibility: str
    axis_policy: str
    alt_text: str


def _spec(fid: str, path: str, scope: str, size: tuple[float, float],
          eligibility: str, axis: str, alt: str) -> FigureSpec:
    return FigureSpec(fid, path, scope, size, eligibility, axis, alt)


FIGURE_REGISTRY: dict[str, FigureSpec] = {
    "drift_route_accuracy": _spec("drift_route_accuracy", "metrics.methods[].route_accuracy", "driftbench", (9.6, 5.8), "partial_or_final", "rate_0_1", "Route accuracy by method with supplied 95% confidence intervals."),
    "drift_unsafe_acceptance": _spec("drift_unsafe_acceptance", "metrics.methods[].unsafe_acceptance", "driftbench", (7.2, 4.2), "partial_or_final", "rate_0_1", "Unsafe cache acceptance rate by method with supplied 95% confidence intervals."),
    "drift_type_heatmap": _spec("drift_type_heatmap", "metrics.methods[].drift_types.<drift_type>.unsafe_acceptance", "driftbench", (8.0, 4.8), "all_cells_partial_or_final", "rate_0_1", "Unsafe acceptance heatmap by method and drift type."),
    "route_confusion_matrix": _spec("route_confusion_matrix", "metrics.methods[].route_confusion.{labels,counts}", "driftbench", (7.2, 4.8), "final", "count_and_row_normalized", "Expected versus actual routing confusion matrices."),
    "patch_recall": _spec("patch_recall", "metrics.methods[].patch_recall", "driftbench", (7.2, 3.8), "final", "rate_0_1", "Bounded patch recall by method with supplied 95% confidence intervals."),
    "threshold_sensitivity": _spec("threshold_sensitivity", "metrics.thresholds[].{threshold,route_accuracy,unsafe_acceptance}", "sensitivity", (7.2, 4.8), "final", "threshold_rate_panels", "Exploratory route threshold sensitivity for accuracy and unsafe acceptance."),
    "publicqa_quality": _spec("publicqa_quality", "metrics.methods[].quality.{exact_match,f1,recall_at_5}", "publicqa", (7.2, 4.2), "partial_or_final", "rate_0_1", "Public QA exact match, F1, and recall at five by method."),
    "publicqa_latency": _spec("publicqa_latency", "metrics.methods[].latency.p95_wall_clock_ms", "publicqa", (7.2, 4.2), "final", "zero_to_105max", "Public QA P95 wall-clock latency by method."),
    "publicqa_tokens": _spec("publicqa_tokens", "metrics.methods[].tokens.{effective_prompt,saved_prompt,completion}_per_sample", "publicqa", (7.2, 4.2), "final", "zero_to_105max", "Effective, saved, and completion tokens per sample by method."),
    "quality_cost_scatter": _spec("quality_cost_scatter", "metrics.methods[].{quality.f1,tokens.effective_prompt_per_sample}", "publicqa", (7.2, 4.8), "final", "zero_origin", "Public QA quality versus effective prompt-token cost."),
    "paired_delta_forest": _spec("paired_delta_forest", "metrics.paired_deltas[]", "publicqa", (7.2, 4.8), "final", "symmetric_zero", "Paired benchmark deltas with supplied 95% confidence intervals."),
    "run_progress": _spec("run_progress", "observations[].{stage_id,elapsed_seconds,completed_count}", "any", (7.2, 3.8), "live_or_final", "zero_to_105max", "Completed benchmark samples over elapsed wall time."),
    "tracecag_routing": _spec("tracecag_routing", "reporting/tracecag_routing.json", "static", (7.2, 4.8), "static", "diagram", "TRACE-CAG fail-closed certificate and bounded-patch routing flow."),
}


def canonical_json(value: Any) -> bytes:
    """UTF-8 canonical JSON; list order remains semantically significant."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def normalize_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize the complete v1 figure config, preserving array order."""
    return {key: config.get(key) for key in CONFIG_KEYS}


def configuration_hash(config: Mapping[str, Any]) -> str:
    return canonical_hash(normalize_config(config))


def _validate_digest(value: Any, name: str) -> str:
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _methods(summary: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    value = summary.get("metrics", {}).get("methods", [])
    return list(value) if isinstance(value, list) else []


def _figure_input(figure_id: str, summary: Mapping[str, Any]) -> Any:
    if figure_id == "tracecag_routing":
        return json.loads(routing_spec_path().read_text(encoding="utf-8"))
    if figure_id == "run_progress":
        return summary.get("observations", [])
    if figure_id == "threshold_sensitivity":
        return summary.get("metrics", {}).get("thresholds")
    if figure_id == "paired_delta_forest":
        return summary.get("metrics", {}).get("paired_deltas")
    # Keeping complete method objects is intentional: labels and n are visible
    # figure inputs and must invalidate a content-addressed artifact.
    return _methods(summary)


def artifact_version(figure_id: str, summary: Mapping[str, Any], formats: Sequence[str] = ("png",)) -> str:
    spec = FIGURE_REGISTRY[figure_id]
    supplied_source = summary.get("dataset", {}).get("source_dataset_hash")
    source_hash = (
        _validate_digest(supplied_source, "source_dataset_hash")
        if supplied_source is not None
        else canonical_hash(_figure_input(figure_id, summary))
    )
    config_hash = configuration_hash(summary.get("config", {}))
    material = {
        "figure_id": figure_id, "input": _figure_input(figure_id, summary),
        "source_dataset_hash": source_hash, "configuration_hash": config_hash,
        "renderer_version": RENDERER_VERSION, "style_version": STYLE_VERSION,
        "dimensions_inches": list(spec.size_inches), "dpi": DPI,
        "backend": BACKEND, "formats": list(formats),
    }
    return canonical_hash(material)[:16]


def routing_spec_path() -> Path:
    return Path(__file__).resolve().parents[1] / "benchmark" / "tracecag_bench" / "reporting" / "tracecag_routing.json"


def _plotting():
    try:
        import matplotlib as mpl
        mpl.use("Agg", force=True)
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mtick
        import seaborn as sns
    except ImportError as exc:
        raise RuntimeError("Python figure rendering requires matplotlib>=3.8 and seaborn>=0.13") from exc
    sns.set_theme(style="ticks", palette=PALETTE)   # first: it resets rcParams, ours below must win
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 12, "axes.labelsize": 14, "axes.titlesize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
        # A thin black box on all four sides and no grid, like the reference figures.
        "axes.spines.top": True, "axes.spines.right": True, "axes.edgecolor": "black", "axes.linewidth": 0.8,
        "axes.grid": False, "axes.axisbelow": True,
        "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 4, "ytick.major.size": 4,
        "axes.prop_cycle": mpl.cycler(color=PALETTE),
        "legend.frameon": True, "legend.fancybox": True, "legend.edgecolor": "#c9c9c9", "legend.framealpha": 1.0,
        "figure.dpi": DPI, "savefig.dpi": DPI,
        "svg.hashsalt": "tracecag-figure-v1",
    })
    return mpl, plt, mtick, sns


def _edge(color: str) -> tuple[float, float, float]:
    """A darker outline of the same hue, so pastel fills keep a crisp edge."""
    from matplotlib.colors import to_rgb
    r, g, b = to_rgb(color)
    return (r * .72, g * .72, b * .72)


def _wrap(label: object, width: int = 20) -> str:
    return "\n".join(textwrap.wrap(str(label), width=width, break_long_words=False)) or str(label)


def _soft_cmap(color: str):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("soft", ["#FFFFFF", color])


def _legend_below(ax: Any, ncol: int = 2, handles: Sequence[Any] | None = None, labels: Sequence[str] | None = None) -> None:
    """Legend under the plot in columns, as in the reference; it never covers data."""
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.figure.legend(handles, labels, loc="outside lower center", ncol=ncol)


def _ready(obj: Any) -> bool:
    return isinstance(obj, Mapping) and obj.get("availability") == "ready"


def _value(obj: Mapping[str, Any], key: str = "estimate") -> float:
    value = obj.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
        raise ValueError(f"ready metric lacks finite {key}")
    return float(value)


def _pending(ax: Any) -> None:
    ax.set_axis_off()
    ax.text(.5, .5, "Pending scheduled evaluation", ha="center", va="center", transform=ax.transAxes, fontsize=12, color="#555555")


def _caption(summary: Mapping[str, Any], ci_methods: Iterable[str] = ()) -> str:
    # Questions per arm, not observations: three arms of 500 questions used to be captioned "n=1500".
    per_arm = sorted({q["n"] for m in _methods(summary) for q in (m.get("quality") or {}).values()
                      if isinstance(q, Mapping) and isinstance(q.get("n"), int) and q.get("availability") == "ready"})
    n = f"{'/'.join(map(str, per_arm))} per arm" if per_arm else summary.get("completed_count", 0)
    methods = ", ".join(sorted(set(m for m in ci_methods if m))) or "CI unavailable"
    failed = "; run validation FAILED, not evidence" if summary.get("run_validated") is False else ""
    return f"n={n}; {methods}. Suite: {summary.get('suite_id', 'static')}{failed}"


def _rate_bars(ax: Any, summary: Mapping[str, Any], metric: str, title: str, xlabel: str) -> list[str]:
    rows = [(m, m.get(metric)) for m in _methods(summary)]
    rows = [(m, r) for m, r in rows if _ready(r)]
    if not rows:
        _pending(ax); return []
    vals = [_value(r) for _, r in rows]
    labels = [_wrap(m.get("label", m.get("method_id", "method")), 26) for m, _ in rows]
    low = [max(0.0, v - float(r.get("ci_low", v) if r.get("ci_low") is not None else v)) for v, (_, r) in zip(vals, rows)]
    high = [max(0.0, float(r.get("ci_high", v) if r.get("ci_high") is not None else v) - v) for v, (_, r) in zip(vals, rows)]
    ax.barh(labels, vals, xerr=[low, high], capsize=4, color=PALETTE[0], edgecolor=_edge(PALETTE[0]), linewidth=.8, ecolor="#444444")
    ax.set(xlim=(0, 1), xlabel=xlabel, title=title)
    ax.xaxis.set_major_formatter(_plotting()[2].PercentFormatter(1.0))
    return [str(r.get("ci_method")) for _, r in rows if r.get("ci_method")]


def _vertical_rate_bars(ax: Any, summary: Mapping[str, Any], metric: str, title: str) -> list[str]:
    rows = [(m, m.get(metric)) for m in _methods(summary)]
    rows = sorted(((m, r) for m, r in rows if _ready(r)), key=lambda item: _value(item[1]), reverse=True)
    if not rows:
        _pending(ax); return []
    values = [_value(rate) for _, rate in rows]
    labels = [str(method.get("label", method.get("method_id", "method"))) for method, _ in rows]
    low = [max(0.0, value - float(rate.get("ci_low", value) if rate.get("ci_low") is not None else value)) for value, (_, rate) in zip(values, rows)]
    high = [max(0.0, float(rate.get("ci_high", value) if rate.get("ci_high") is not None else value) - value) for value, (_, rate) in zip(values, rows)]
    bars = ax.bar(range(len(rows)), values, yerr=[low, high], capsize=5, width=.68, color=PALETTE[0], edgecolor=_edge(PALETTE[0]), linewidth=.8, ecolor="#444444")
    ax.set(ylim=(0, 1), ylabel="Route accuracy", title=title, xticks=range(len(rows)), xticklabels=labels)
    ax.yaxis.set_major_formatter(_plotting()[2].PercentFormatter(1.0))
    ax.tick_params(axis="x", labelrotation=24, labelsize=10)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, min(.985, value + .025), f"{value:.1%}", ha="center", va="bottom", fontsize=9)
    return [str(rate.get("ci_method")) for _, rate in rows if rate.get("ci_method")]


def _heatmap(fig: Any, ax: Any, summary: Mapping[str, Any], sns: Any) -> list[str]:
    methods = _methods(summary)
    drift_types = sorted({d for m in methods for d in (m.get("drift_types") or {})})
    matrix, ci = [], []
    for method in methods:
        row = []
        for drift in drift_types:
            rate = (method.get("drift_types") or {}).get(drift, {}).get("unsafe_acceptance")
            if not _ready(rate):
                _pending(ax); return []
            row.append(_value(rate)); ci.append(str(rate.get("ci_method") or ""))
        matrix.append(row)
    if not matrix or not drift_types:
        _pending(ax); return []
    sns.heatmap(matrix, vmin=0, vmax=1, annot=True, fmt=".1%", cmap=_soft_cmap(PALETTE[1]), linewidths=.6, linecolor="white", ax=ax,
                xticklabels=drift_types, yticklabels=[m.get("label", m.get("method_id")) for m in methods], cbar_kws={"label": "Unsafe acceptance"})
    ax.set(xlabel="Drift type", ylabel="Method", title="Unsafe acceptance by drift type")
    return ci


def _confusion(fig: Any, summary: Mapping[str, Any], sns: Any) -> list[Any]:
    methods = [m for m in _methods(summary) if isinstance(m.get("route_confusion"), Mapping)]
    if not methods:
        ax = fig.subplots(); _pending(ax); return [ax]
    data = methods[0]["route_confusion"]; labels = data.get("labels", []); counts = data.get("counts", [])
    if not labels or len(counts) != len(labels) or any(len(r) != len(labels) for r in counts):
        raise ValueError("route confusion must be a square labelled matrix")
    norm = [[v / sum(row) if sum(row) else 0.0 for v in row] for row in counts]
    axes = fig.subplots(1, 2)
    sns.heatmap(counts, vmin=0, vmax=max((max(r) for r in counts), default=0), annot=True, fmt="d", cmap=_soft_cmap(PALETTE[0]), linewidths=.6, linecolor="white", ax=axes[0], xticklabels=labels, yticklabels=labels, cbar_kws={"label": "Count"})
    sns.heatmap(norm, vmin=0, vmax=1, annot=True, fmt=".1%", cmap=_soft_cmap(PALETTE[0]), linewidths=.6, linecolor="white", ax=axes[1], xticklabels=labels, yticklabels=labels, cbar_kws={"label": "Row-normalized rate"})
    axes[0].set(title="Counts", xlabel="Actual route", ylabel="Expected route")
    axes[1].set(title="Row-normalized", xlabel="Actual route", ylabel="Expected route")
    return list(axes)


def _threshold(fig: Any, summary: Mapping[str, Any], mtick: Any) -> list[str]:
    series = summary.get("metrics", {}).get("thresholds", []) or []
    axes = fig.subplots(1, 2); ready = []
    for name, title, ax in (("route_accuracy", "Route accuracy", axes[0]), ("unsafe_acceptance", "Unsafe acceptance", axes[1])):
        points = [(float(p["threshold"]), p.get(name)) for p in series if _ready(p.get(name))]
        if not points: _pending(ax); continue
        ax.plot([p[0] for p in points], [_value(p[1]) for p in points], marker="o", markersize=7, color=PALETTE[0], markeredgecolor=_edge(PALETTE[0]), linewidth=1.8)
        ax.set(xlim=(min(p[0] for p in points), max(p[0] for p in points)), ylim=(0, 1), xlabel="Threshold", ylabel="Rate", title=title)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0)); ready += [str(p[1].get("ci_method") or "") for p in points]
    return ready


def _quality(ax: Any, summary: Mapping[str, Any], mtick: Any) -> list[str]:
    methods = _methods(summary); names = ("exact_match", "f1", "recall_at_5"); width = .26; ci = []
    if not methods or not any(_ready((m.get("quality") or {}).get(k)) for m in methods for k in names): _pending(ax); return []
    x = list(range(len(methods)))
    for offset, key, label, color in ((-width, names[0], "EM", PALETTE[0]), (0, names[1], "F1", PALETTE[1]), (width, names[2], "R@5", PALETTE[2])):
        vals = [_value((m.get("quality") or {})[key]) if _ready((m.get("quality") or {}).get(key)) else math.nan for m in methods]
        if all(math.isnan(v) for v in vals):   # a metric no arm reports gets no bars and no legend entry
            continue
        # 95% CI whiskers wherever the metric carries one (F1: paired bootstrap); a bar without one is a point estimate
        cis = [(m.get("quality") or {}).get(key) or {} for m in methods]
        lo = [v - c["ci_low"] if isinstance(c.get("ci_low"), (int, float)) and not math.isnan(v) else 0 for v, c in zip(vals, cis)]
        hi = [c["ci_high"] - v if isinstance(c.get("ci_high"), (int, float)) and not math.isnan(v) else 0 for v, c in zip(vals, cis)]
        bars = ax.bar([i + offset for i in x], vals, width, label=label, color=color, edgecolor=_edge(color), linewidth=.8,
                      yerr=[lo, hi] if any(lo) or any(hi) else None, capsize=4, ecolor="#333333", error_kw={"linewidth": 1})
        for bar, value, h in zip(bars, vals, hi):
            if not math.isnan(value):
                ax.text(bar.get_x() + bar.get_width() / 2, value + h + .012, f"{100 * value:.1f}", ha="center", va="bottom", fontsize=9)
        ci += [str((m.get("quality") or {}).get(key, {}).get("ci_method") or "") for m in methods]
    many = len(methods) > 4   # eight groups cannot carry wrapped horizontal labels
    ax.set(xticks=x, xticklabels=[_wrap(m.get("label", m.get("method_id")), 26 if many else 18) for m in methods], ylim=(0, 1), ylabel="Score", title="Public QA quality")
    if many:
        ax.tick_params(axis="x", labelrotation=28, labelsize=10)
        for tick in ax.get_xticklabels(): tick.set_horizontalalignment("right")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0)); _legend_below(ax, 3)
    return ci


def _horizontal_scalars(ax: Any, summary: Mapping[str, Any], path: Sequence[str], title: str, xlabel: str) -> None:
    rows = []
    for m in _methods(summary):
        obj: Any = m
        for key in path: obj = obj.get(key, {}) if isinstance(obj, Mapping) else {}
        if _ready(obj): rows.append((_wrap(m.get("label", m.get("method_id")), 26), _value(obj, "value")))
    if not rows: _pending(ax); return
    values = [r[1] for r in rows]; maximum = max(values, default=0)
    ax.barh([r[0] for r in rows], values, color=PALETTE[0], edgecolor=_edge(PALETTE[0]), linewidth=.8)
    ax.set(xlim=(0, 1.05 * maximum if maximum > 0 else 1), xlabel=xlabel, title=title)


def _tokens(ax: Any, summary: Mapping[str, Any]) -> None:
    rows = []
    for m in _methods(summary):
        objs = [(m.get("tokens") or {}).get(k) for k in ("effective_prompt_per_sample", "saved_prompt_per_sample", "completion_per_sample")]
        if all(_ready(x) for x in objs): rows.append((_wrap(m.get("label", m.get("method_id")), 26), [_value(x, "value") for x in objs]))
    if not rows: _pending(ax); return
    left = [0.0] * len(rows)
    for idx, label in enumerate(("Effective prompt", "Saved prompt", "Completion")):
        values = [r[1][idx] for r in rows]
        ax.barh([r[0] for r in rows], values, left=left, label=label, color=PALETTE[idx], edgecolor=_edge(PALETTE[idx]), linewidth=.8)
        left = [a + b for a, b in zip(left, values)]
    maximum = max(left, default=0); ax.set(xlim=(0, 1.05 * maximum if maximum else 1), xlabel="Tokens per sample", title="Token use per sample"); _legend_below(ax, 3)


def _scatter(ax: Any, summary: Mapping[str, Any], mtick: Any) -> None:
    rows = []
    for m in _methods(summary):
        f1 = (m.get("quality") or {}).get("f1"); tokens = (m.get("tokens") or {}).get("effective_prompt_per_sample")
        if _ready(f1) and _ready(tokens): rows.append((m.get("label", m.get("method_id")), _value(tokens, "value"), _value(f1)))
    if not rows: _pending(ax); return
    for i, (label, x, y) in enumerate(rows):
        color = PALETTE[i % len(PALETTE)]
        ax.scatter(x, y, s=90, marker=MARKERS[i % len(MARKERS)], color=color, edgecolor=_edge(color), linewidth=.9, label=label)
    xmax = max(r[1] for r in rows); ax.set(xlim=(0, 1.05*xmax if xmax else 1), ylim=(0, 1), xlabel="Effective prompt tokens / sample", ylabel="F1", title="Quality–cost trade-off")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1)); _legend_below(ax, 2)


def _forest(ax: Any, summary: Mapping[str, Any]) -> list[str]:
    from matplotlib.lines import Line2D
    rows = [r for r in (summary.get("metrics", {}).get("paired_deltas", []) or []) if _ready(r)]
    if not rows: _pending(ax); return []
    vals = [_value(r, "mean_delta") for r in rows]; lo = [float(r["ci_low"]) for r in rows]; hi = [float(r["ci_high"]) for r in rows]
    n = len(rows); y = list(range(n))[::-1]          # the first comparison on top
    fig = ax.figure
    fig.set_size_inches(fig.get_size_inches()[0], min(9.0, max(fig.get_size_inches()[1], 1.7 + 0.95 * n)))   # keep the approved 4.8 for few rows; grow ~1 inch per row beyond
    ax.axvline(0, color="black", linewidth=.8, linestyle=(0, (4, 3)))
    for yi, v, l, h in zip(y, vals, lo, hi):
        color = PALETTE[0] if l > 0 else PALETTE[1] if h < 0 else PALETTE[6]
        ax.errorbar(v, yi, xerr=[[v - l], [h - v]], fmt="o", color=color, ecolor=color, capsize=5, markersize=9,
                    markeredgecolor=_edge(color), elinewidth=2.0, capthick=1.6)
    limit = 1.1 * max([abs(v) for v in lo + hi], default=0)
    ax.set(xlim=(-limit, limit) if limit else (-1, 1), ylim=(-0.6, n - 0.4), yticks=y,
           yticklabels=[r.get("label", r.get("comparison_id", "comparison")) for r in rows], xlabel="Paired mean delta", title="Paired deltas")
    ax.tick_params(axis="y", labelsize=11)
    handles = [Line2D([], [], marker="o", linestyle="", markersize=9, color=c, markeredgecolor=_edge(c)) for c in (PALETTE[0], PALETTE[1], PALETTE[6])]
    _legend_below(ax, 3, handles, ["95% CI above 0", "95% CI below 0", "95% CI includes 0"])
    return [str(r.get("ci_method") or "") for r in rows]


def _progress(ax: Any, summary: Mapping[str, Any]) -> None:
    observations = summary.get("observations", []) or []
    stages = sorted({str(o.get("stage_id", summary.get("stage_id", "stage"))) for o in observations})
    if not observations: _pending(ax); return
    for i, stage in enumerate(stages):
        points = [o for o in observations if str(o.get("stage_id", summary.get("stage_id", "stage"))) == stage]
        color = PALETTE[i % len(PALETTE)]
        ax.plot([float(o["elapsed_seconds"]) for o in points], [int(o["completed_count"]) for o in points], marker=MARKERS[i % len(MARKERS)],
                markersize=6, color=color, markeredgecolor=_edge(color), linewidth=1.8, label=stage)
    xmax = max(float(o["elapsed_seconds"]) for o in observations); ymax = max(int(o["completed_count"]) for o in observations)
    ax.set(xlim=(0,1.05*xmax if xmax else 1), ylim=(0,1.05*ymax if ymax else 1), xlabel="Elapsed wall time (s)", ylabel="Completed samples", title="Benchmark progress"); _legend_below(ax, 2)


def _routing(ax: Any) -> None:
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    spec = json.loads(routing_spec_path().read_text(encoding="utf-8")); nodes = {n["id"]: n for n in spec["nodes"]}
    colors = {"input":"#d9eaf7", "gate":"#fff2cc", "success":"#d9ead3", "patch":"#d0e0e3", "fallback":"#f4cccc"}
    ax.set(xlim=(0,1), ylim=(0,1)); ax.axis("off")
    for e in spec["edges"]:
        a,b=nodes[e["source"]],nodes[e["target"]]; ax.add_patch(FancyArrowPatch((a["x"]+.075,a["y"]),(b["x"]-.075,b["y"]),arrowstyle="-|>",mutation_scale=12,color="#555",linewidth=1)); ax.text((a["x"]+b["x"])/2,(a["y"]+b["y"])/2+.025,e["label"],ha="center",fontsize=7)
    for n in nodes.values():
        ax.add_patch(FancyBboxPatch((n["x"]-.075,n["y"]-.055),.15,.11,boxstyle="round,pad=0.012",facecolor=colors[n["kind"]],edgecolor="#333")); ax.text(n["x"],n["y"],n["label"],ha="center",va="center",fontsize=8)
    ax.set_title("TRACE-CAG typed-state routing")


def build_figure(figure_id: str, summary: Mapping[str, Any]):
    """Build one Matplotlib figure. Returned figure is owned by the caller."""
    if figure_id not in FIGURE_REGISTRY: raise KeyError(figure_id)
    _, plt, mtick, sns = _plotting(); spec = FIGURE_REGISTRY[figure_id]
    fig = plt.figure(figsize=spec.size_inches, layout="constrained"); ci: list[str] = []
    if figure_id == "route_confusion_matrix": axes = _confusion(fig, summary, sns)
    elif figure_id == "threshold_sensitivity": ci = _threshold(fig, summary, mtick); axes = fig.axes
    else:
        ax = fig.subplots(); axes = [ax]
        if figure_id == "drift_route_accuracy": ci = _vertical_rate_bars(ax, summary, "route_accuracy", "DriftBench route accuracy")
        elif figure_id == "drift_unsafe_acceptance": ci = _rate_bars(ax, summary, "unsafe_acceptance", "Unsafe acceptance", "Unsafe acceptance rate")
        elif figure_id == "drift_type_heatmap": ci = _heatmap(fig, ax, summary, sns)
        elif figure_id == "patch_recall": ci = _rate_bars(ax, summary, "patch_recall", "Bounded patch recall", "Recall")
        elif figure_id == "publicqa_quality": ci = _quality(ax, summary, mtick)
        elif figure_id == "publicqa_latency": _horizontal_scalars(ax, summary, ("latency","p95_wall_clock_ms"), "P95 wall-clock latency", "Latency (ms)")
        elif figure_id == "publicqa_tokens": _tokens(ax, summary)
        elif figure_id == "quality_cost_scatter": _scatter(ax, summary, mtick)
        elif figure_id == "paired_delta_forest": ci = _forest(ax, summary)
        elif figure_id == "run_progress": _progress(ax, summary)
        elif figure_id == "tracecag_routing": _routing(ax)
    if figure_id not in {"route_confusion_matrix", "threshold_sensitivity"}:
        for a in fig.axes:
            a.set_title("")
    # Provenance (n, CI method, suite) as a small grey header: a bottom caption collided with the legend that now sits below the plot.
    fig.suptitle(_caption(summary, ci), fontsize=9, color="#555555")
    setattr(fig, "tracecag_ci_methods", tuple(sorted(set(x for x in ci if x))))
    return fig


def _eligible(figure_id: str, summary: Mapping[str, Any], finalized: bool) -> bool:
    spec = FIGURE_REGISTRY[figure_id]
    if spec.eligibility in {"static", "live_or_final"}: return True
    # A progress summary has no validated research metrics.  It can update the
    # progress line and static routing diagram only.
    if summary.get("schema_version") == "tracecag.progress-summary.v1": return False
    if summary.get("availability") != "ready": return False
    suite_id = str(summary.get("suite_id", "")).lower()
    if spec.suite_scope == "driftbench" and "driftbench" not in suite_id: return False
    if spec.suite_scope == "sensitivity" and "sensitivity" not in suite_id: return False
    if spec.suite_scope == "publicqa" and ("driftbench" in suite_id or "sensitivity" in suite_id): return False
    if spec.eligibility == "final" and not finalized: return False
    if figure_id == "route_confusion_matrix":
        return any(isinstance(m.get("route_confusion"), Mapping) for m in _methods(summary))
    if figure_id == "threshold_sensitivity":
        return bool(summary.get("metrics", {}).get("thresholds"))
    if figure_id == "paired_delta_forest":
        return bool(summary.get("metrics", {}).get("paired_deltas"))
    if spec.eligibility == "all_cells_partial_or_final":
        methods = _methods(summary); types = {d for m in methods for d in (m.get("drift_types") or {})}
        return bool(methods and types) and all(_ready((m.get("drift_types") or {}).get(d, {}).get("unsafe_acceptance")) for m in methods for d in types)
    return True


def _metric_label(figure_id: str) -> str:
    return FIGURE_REGISTRY[figure_id].input_path


def _save_exact(fig: Any, destination: Path, fmt: str) -> dict[str, Any]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    os.close(fd); temporary = Path(temporary_name)
    try:
        metadata: dict[str, Any] = {"Creator": "TRACE-CAG deterministic renderer"}
        if fmt == "svg": metadata["Date"] = "1970-01-01T00:00:00Z"
        elif fmt == "pdf":
            epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
            metadata.update({"CreationDate": epoch, "ModDate": epoch})
        fig.savefig(temporary, format=fmt, dpi=DPI, metadata=metadata)
        with temporary.open("rb") as handle: os.fsync(handle.fileno())
        os.replace(temporary, destination)
        data = destination.read_bytes()
        return {"format": fmt, "filename": destination.name, "sha256": hashlib.sha256(data).hexdigest(), "media_type": MEDIA_TYPES[fmt], "byte_size": len(data)}
    finally:
        temporary.unlink(missing_ok=True)


def _manifest_stable(entries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    stable = []
    for entry in entries:
        item = {k: v for k, v in entry.items() if k not in {"created_at", "render_status", "status"}}
        stable.append(item)
    return sorted(stable, key=lambda x: x["figure_id"])


def load_manifest(out_dir: str | Path) -> dict[str, Any] | None:
    path = Path(out_dir) / "manifest.json"
    if not path.exists(): return None
    return json.loads(path.read_text(encoding="utf-8"))


def manifest_for_root(root: str | Path) -> dict[str, Any] | None:
    return load_manifest(root)


def _artifact_filenames(manifest: Mapping[str, Any] | None) -> set[str]:
    if not manifest: return set()
    return {
        str(artifact["filename"])
        for figure in manifest.get("figures", [])
        for artifact in figure.get("artifacts", {}).values()
        if isinstance(artifact, Mapping) and isinstance(artifact.get("filename"), str)
    }


def _cleanup_superseded(out: Path, keep: set[str]) -> None:
    """Remove only renderer-owned, unreferenced versioned artifacts."""
    prefixes = tuple(f"{fid}." for fid in FIGURE_REGISTRY)
    for candidate in out.iterdir():
        if candidate.is_file() and candidate.name not in keep and candidate.name.startswith(prefixes) and candidate.suffix.lstrip(".") in MEDIA_TYPES:
            candidate.unlink(missing_ok=True)


def publish_figures(summary: Mapping[str, Any], out_dir: str | Path, *, finalized: bool = False,
                    figure_ids: Sequence[str] | None = None) -> dict[str, Any]:
    """Render eligible artifacts and atomically publish the manifest last.

    Any render or manifest failure leaves the previously published manifest
    untouched. Versioned artifacts written before such a failure are harmless:
    they are not allowlisted until a later successful manifest publication.
    """
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    previous_manifest = load_manifest(out)
    ids = list(figure_ids or FIGURE_REGISTRY)
    unknown = set(ids) - FIGURE_REGISTRY.keys()
    if unknown: raise ValueError(f"unknown figure IDs: {sorted(unknown)}")
    if summary.get("schema_version") not in {"tracecag.figure-summary.v1", "tracecag.progress-summary.v1"}:
        raise ValueError("unsupported figure summary schema")
    if summary.get("schema_version") == "tracecag.figure-summary.v1":
        required = {"run_id","stage_id","suite_id","partial","completed_count","target_count","dataset","config","configuration_hash","availability","metrics"}
        missing = required - summary.keys()
        if missing: raise ValueError(f"missing figure-summary fields: {sorted(missing)}")
        if summary.get("configuration_hash") != configuration_hash(summary.get("config", {})):
            raise ValueError("configuration hash mismatch")
        completed, target = summary.get("completed_count"), summary.get("target_count")
        if not isinstance(completed, int) or not isinstance(target, int) or not 0 <= completed <= target:
            raise ValueError("invalid completed/target counts")
    source = summary.get("dataset", {}).get("source_dataset_hash")
    if source is not None: _validate_digest(source, "source_dataset_hash")
    config_digest = configuration_hash(summary.get("config", {}))
    entries: list[dict[str, Any]] = []
    _, plt, _, _ = _plotting()
    formats = ("png", "svg", "pdf") if finalized else ("png",)
    created = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    try:
        for fid in ids:
            if not _eligible(fid, summary, finalized):
                entries.append({
                    "figure_id":fid, "status":"pending", "artifact_version":None,
                    "artifacts":{}, "alt_text":FIGURE_REGISTRY[fid].alt_text,
                    "caption":"Pending scheduled evaluation", "created_at":created,
                    "run_id":summary.get("run_id", "static"), "stage_id":summary.get("stage_id", "static"),
                    "suite_id":summary.get("suite_id", "static"),
                    "completed_count":summary.get("completed_count", len(summary.get("observations", []))),
                    "target_count":summary.get("target_count", len(summary.get("observations", []))),
                    "renderer_version":RENDERER_VERSION, "source_dataset_hash":source,
                    "configuration_hash":config_digest, "metric":_metric_label(fid),
                    "confidence_interval_method":[], "width_inches":FIGURE_REGISTRY[fid].size_inches[0],
                    "height_inches":FIGURE_REGISTRY[fid].size_inches[1], "dpi":DPI,
                })
                continue
            version = artifact_version(fid, summary, formats)
            fig = build_figure(fid, summary)
            size = tuple(float(x) for x in fig.get_size_inches())
            try:
                artifacts = {fmt: _save_exact(fig, out / f"{fid}.{version}.{fmt}", fmt) for fmt in formats}
                ci_methods = list(getattr(fig, "tracecag_ci_methods", ()))
            finally: plt.close(fig)
            entries.append({
                "figure_id": fid, "status":"ready", "artifact_version":version,
                "alt_text": FIGURE_REGISTRY[fid].alt_text,
                "caption": _caption(summary, ci_methods), "created_at":created,
                "run_id":summary.get("run_id", "static"), "stage_id":summary.get("stage_id", "static"),
                "suite_id":summary.get("suite_id", "static"),
                "completed_count":summary.get("completed_count", len(summary.get("observations", []))),
                "target_count":summary.get("target_count", len(summary.get("observations", []))),
                "renderer_version":RENDERER_VERSION,
                "source_dataset_hash":source or canonical_hash(_figure_input(fid, summary)),
                "configuration_hash":config_digest, "metric":_metric_label(fid),
                "confidence_interval_method":ci_methods, "artifacts":artifacts,
                "width_inches":size[0], "height_inches":size[1], "dpi":DPI,
            })
        manifest = {"schema_version":SCHEMA_VERSION, "created_at":created, "figures":entries}
        manifest["manifest_version"] = canonical_hash(_manifest_stable(entries))[:16]
        payload = canonical_json(manifest)
        fd, temporary_name = tempfile.mkstemp(prefix=".manifest.", dir=out); os.close(fd); temporary = Path(temporary_name)
        try:
            with temporary.open("wb") as handle: handle.write(payload); handle.flush(); os.fsync(handle.fileno())
            os.replace(temporary, out / "manifest.json")
        finally: temporary.unlink(missing_ok=True)
        _cleanup_superseded(out, _artifact_filenames(previous_manifest) | _artifact_filenames(manifest))
        return manifest
    except Exception:
        # The old manifest is never removed or overwritten before all artifacts
        # and the replacement payload have been written successfully.
        raise


def render_dashboard_summary(summary: Mapping[str, Any], out_dir: str | Path, finalized: bool = False) -> dict[str, Any]:
    return publish_figures(summary, out_dir, finalized=finalized)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path); parser.add_argument("out_dir", type=Path); parser.add_argument("--finalized", action="store_true")
    args = parser.parse_args()
    result = publish_figures(json.loads(args.summary.read_text(encoding="utf-8")), args.out_dir, finalized=args.finalized)
    print(json.dumps(result, indent=2))
