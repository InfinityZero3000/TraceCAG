"""Statistical figures for the campaign, written where the paper and the docs expect them (docs/figures/stats).

Every `public-qa` and `published_baseline` run already draws its own figures. What a single run cannot draw is the
comparison the thesis rests on: our system against HippoRAG and CAG, which live in different reports, on the same
questions. So after each unit that belongs to a *result set* (benchmark/campaign_web.py: RESULT_SETS), the reports of
that set are merged and drawn again:

  paired_delta_forest   paired F1 differences with 95% bootstrap CI (the "kiem dinh thong ke" figure)
  publicqa_quality      F1 and EM per arm
  three_axis_tradeoff   F1 against tokens per question, both with 95% CI: accuracy against cost in one picture
  cost_per_question     tokens per question, every provider call counted, with 95% CI
  latency_provider      time inside the provider's HTTP calls, p50 and p95 (valid whatever the concurrency)
  paired_cost_forest    paired difference in tokens and in provider time, with 95% CI
  cache_effect          cold against warm pass: tokens, latency, and how often the cached answer equals the fresh one
  drift_unsafe_acceptance, drift_route_accuracy    per controller variant, Wilson 95% CI
  quota_by_day, quota_cumulative, quota_estimate_accuracy    what the campaign spent of each day's quota (measured, by group),
                       the plan for the days ahead, and how close the estimates were: from the campaign state, so they
                       exist whether or not any arm's per-question cost was measured

An arm whose cost was not measured (no per-call ledger) is drawn without a cost and says so; a number is never invented
to fill a bar. Files go to <out>/<set>/ and, for the report-grade ones, to docs/figures/stats/<set>__<figure>.png.
"""
from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STATS_DIR = ROOT / "docs" / "figures" / "stats"
SCRIPTS = ROOT / "scripts"

# The standard names, as in the paper and the campaign UI (SYSTEMS in campaign_ui.html): keep the three in step.
LABELS = {
    "contriever": "Standard RAG · Contriever (HippoRAG 2 recipe)", "contriever_forced": "Standard RAG · Contriever (forced answer)",
    "ours": "Standard RAG · our retriever (HippoRAG 2 recipe)", "ours_forced": "Standard RAG · our retriever (forced answer)",
    "none": "Closed-book (no retrieval)", "none_forced": "Closed-book (forced answer)",
    "hipporag": "HippoRAG 2", "hipporag_forced": "HippoRAG 2 (forced answer)",
    "rag_topk": "Standard RAG (top-5, same pipeline)", "cag_longcontext": "CAG (long-context, 50 passages)",
    "rag_topk_think_guess": "Standard RAG top-5, same reader policy", "cag_longcontext_think_guess": "Long-context RAG (50 passages), same reader policy",
    "cag_ctx30": "CAG (long-context, 30 passages)", "cag_ctx10": "CAG (long-context, 10 passages)",
    "rag_topk_ircot": "+ IRCoT", "rag_topk_ircot_think": "+ reasoning", "rag_topk_ircot_think_guess": "+ no abstention",
    "rag_topk_ircot_think_guess_cx": "TRACE-CAG, reconstruction path (cache off)", "rag_topk_ircot_think_guess_cx_cached": "TRACE-CAG + answer cache (L0/L1)",
    "l2_only": "Always rebuild (L2 only)", "exact_cache": "Exact-match cache", "l0_l1_no_certificate": "L0/L1 reuse, no certificate",
    "l0_l1_certificate": "L0/L1 reuse with certificate", "tracecag_cached": "TRACE-CAG controller (cached)",
    "diag_v1_shipped": "Diagnosis v1 · shipped map", "diag_v1_map": "Diagnosis v1 · pinned label map",
    "diag_closed_map": "Diagnosis closed labels · pinned map", "diag_v1_linker": "Diagnosis v1 · TF-IDF linker (exploratory)",
    "tutor_kg_off": "Tutor · KG off", "tutor_kg_on": "Tutor · KG on", "tutor_kg_dense": "Tutor · KG, no best-first expansion",
    "tutor_overlay": "Tutor · KG + learner overlay", "tutor_traversal": "Tutor · KG + mastery traversal", "tutor_traversal_b": "Tutor · mastery traversal, learner B",
    "tutor_pers_weak": "Tutor · weak on the error's concept", "tutor_pers_strong": "Tutor · strong on the error's concept",
    "tutor_pers_placebo": "Tutor · hint points elsewhere (placebo)", "tutor_pers_weak_repeat": "Tutor · weak, asked again",
}
STATS_COPY = ("reuse_vs_fresh", "quota_by_day", "quota_cumulative", "quota_estimate_accuracy", "paired_delta_forest", "publicqa_quality", "three_axis_tradeoff", "cost_per_question", "latency_provider", "paired_cost_forest",
              "cache_effect", "drift_unsafe_acceptance", "drift_route_accuracy", "kg_bridge_rc_recall", "kg_bridge_clean_rc", "kg_tutor_arms", "kg_tutor_paired")


def label(mode: str) -> str:
    return LABELS.get(mode, mode)


def _group_labels(ax, bf, modes) -> None:
    """Long standard names under grouped bars: wrapped, and slanted once more than three groups share an axis."""
    many = len(modes) > 3
    ax.set_xticklabels([bf._wrap(label(m), 18 if many else 16) for m in modes], fontsize=9 if many else 10,
                       rotation=28 if many else 0, ha="right" if many else "center")


def _plot():
    for p in (str(SCRIPTS), str(ROOT), str(ROOT.parent)):
        if p not in sys.path:
            sys.path.append(p)
    import benchmark_figures as bf

    _, plt, _, _ = bf._plotting()
    return bf, plt


def _imp(dotted: str):
    """`tracecag_bench.<dotted>`, under whichever package name this process can import (`benchmark.` is shadowed in the tests)."""
    import importlib

    try:
        return importlib.import_module(f"benchmark.tracecag_bench.{dotted}")
    except ImportError:
        return importlib.import_module(f"tracecag_bench.{dotted}")


def _ta():
    return _imp("reporting.three_axis"), _imp("reporting.paired")


def _save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    png = out / f"{name}.png"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    return png


def _pairs_to_fairness(pairs: Sequence[Sequence[str]], present: set[str]) -> dict:
    comps = [{"from": p[0], "to": p[1], "varying": {p[2]: ["", ""]} if len(p) > 2 else {}, "attributable": len(p) > 2} for p in pairs if p[0] in present and p[1] in present]
    return {"baseline": None, "comparisons": comps}


# ── public-QA result sets ─────────────────────────────────────────────────────

def public_figures(name: str, reports: Sequence[Mapping[str, Any]], pairs: Sequence[Sequence[str]], out: Path, common: bool = False) -> list[Path]:
    """Draw the merged statistical figures of one result set; returns the PNGs written."""
    ta, paired = _ta()
    rows, conc, fairness = ta.merge_reports(list(reports), common=common)
    present = {r["mode"] for r in rows}
    if pairs:
        fairness = _pairs_to_fairness(pairs, present)
    offline: dict = {}
    for rep in reports:
        offline.update((rep.get("three_axis") or {}).get("offline") or {})
    table = ta.three_axis_table(rows, fairness, conc, offline=offline)
    if not table["arms"]:
        return []
    bf, plt = _plot()
    written: list[Path] = []
    written += _registry_figures(name, rows, table, fairness, paired, bf, out)
    written += _tradeoff(name, table, bf, plt, out)
    written += _cost_bars(name, table, bf, plt, out)
    written += _latency_bars(name, table, bf, plt, out)
    written += _paired_cost(name, table, bf, plt, out)
    written += _cache_effect(name, rows, ta, bf, plt, out)
    return written


def _registry_figures(name, rows, table, fairness, paired, bf, out) -> list[Path]:
    """The forest and the quality bars from the existing, approved figure code, fed with the merged data."""
    fs = _imp("reporting.figure_summary")
    bounded_mean, build_figure_summary = fs.bounded_mean, fs.build_figure_summary
    methods = []
    for mode, a in table["arms"].items():
        n = a["n"]
        if not n:
            continue
        f1 = a["f1"]
        methods.append({"method_id": mode, "label": label(mode), "quality": {
            "exact_match": bounded_mean(a["em"], n=n),
            "f1": bounded_mean(f1["mean"], n=n, ci_low=f1["ci_low"], ci_high=f1["ci_high"], ci_method="bootstrap_percentile_10000")}})
    deltas = paired.paired_deltas(rows, fairness)
    for d in deltas:     # the forest labels a bundle row by raw mode names; use the readable ones
        to, _, frm = d["comparison_id"].partition("__minus__")
        d["label"] = d["label"].replace(f"{to} − {frm}", f"{label(to)} − {label(frm)}")
    summary = build_figure_summary(
        result={"figure_metrics": {"methods": methods, "paired_deltas": deltas}, "observations": rows},
        config={"model": None, "provider": "groq", "evidence_mode": "corpus", "seed": 42, "modes": sorted(table["arms"])},
        dataset_path=ROOT / "datasets" / "benchmarks" / "musique_hipporag" / "validation.jsonl", dataset_id="musique_hipporag",
        run_id=name, stage_id="final", suite_id=f"campaign_{name}")
    manifest = bf.publish_figures(summary, out, finalized=True, figure_ids=["paired_delta_forest", "publicqa_quality"])
    return [out / f["artifacts"]["png"]["filename"] for f in manifest["figures"] if f["status"] == "ready"]


def _measured(table) -> list[tuple[str, dict]]:
    return [(m, a) for m, a in table["arms"].items() if a.get("tokens_per_question") and a["cost_source"] == "measured" and a["valid"]]


def _footer(fig, table, extra: str = "") -> None:
    ns = sorted({a["n"] for a in table["arms"].values()})
    off = "; ".join(f"{k} index: {u['total_tokens'] / 1e6:.1f}M tokens one-time" for k, u in (table.get("offline") or {}).items())
    unmeasured = [label(m) for m, a in table["arms"].items() if a["cost_source"] != "measured"]
    note = (f" Cost not measured for: {', '.join(unmeasured)}." if unmeasured else "")
    fig.suptitle(f"n={'/'.join(map(str, ns))} per arm; 95% bootstrap CI (10,000 resamples, seed 42).{note}{(' ' + off) if off else ''}{extra}", fontsize=8, color="#555555")


def _tradeoff(name, table, bf, plt, out) -> list[Path]:
    arms = _measured(table)
    if len(arms) < 2:
        return []
    fig, ax = plt.subplots(figsize=(7.4, 5.0), layout="constrained")
    for i, (mode, a) in enumerate(arms):
        color = bf.PALETTE[i % len(bf.PALETTE)]
        t, f = a["tokens_per_question"], a["f1"]
        ax.errorbar(t["mean"], f["mean"], xerr=[[t["mean"] - t["ci_low"]], [t["ci_high"] - t["mean"]]], yerr=[[f["mean"] - f["ci_low"]], [f["ci_high"] - f["mean"]]],
                    fmt=bf.MARKERS[i % len(bf.MARKERS)], color=color, ecolor=color, capsize=3, markersize=9, markeredgecolor=bf._edge(color), elinewidth=1.4, label=label(mode))
    ax.set(xlabel="Tokens per question (all provider calls)", ylabel="F1", ylim=(0, 1), xlim=(0, None))
    bf._legend_below(ax, 2)
    _footer(fig, table)
    path = _save(fig, out, "three_axis_tradeoff")
    plt.close(fig)
    return [path]


def _cost_bars(name, table, bf, plt, out) -> list[Path]:
    arms = _measured(table)
    if not arms:
        return []
    fig, ax = plt.subplots(figsize=(7.4, max(3.2, 0.55 * len(arms) + 1.6)), layout="constrained")
    y = list(range(len(arms)))[::-1]
    means = [a["tokens_per_question"]["mean"] for _, a in arms]
    errs = [[a["tokens_per_question"]["mean"] - a["tokens_per_question"]["ci_low"] for _, a in arms], [a["tokens_per_question"]["ci_high"] - a["tokens_per_question"]["mean"] for _, a in arms]]
    ax.barh(y, means, xerr=errs, color=bf.PALETTE[0], edgecolor=bf._edge(bf.PALETTE[0]), linewidth=.8, capsize=3)
    ax.set(yticks=y, yticklabels=[bf._wrap(label(m), 28) for m, _ in arms], xlabel="Tokens per question", xlim=(0, None))
    for yi, v in zip(y, means):
        ax.text(v, yi, f"  {v:,.0f}", va="center", fontsize=9)
    _footer(fig, table)
    path = _save(fig, out, "cost_per_question")
    plt.close(fig)
    return [path]


def _latency_bars(name, table, bf, plt, out) -> list[Path]:
    arms = [(m, a) for m, a in table["arms"].items() if a.get("provider_ms") and a["valid"]]
    if not arms:
        return []
    fig, ax = plt.subplots(figsize=(7.4, max(3.2, 0.6 * len(arms) + 1.6)), layout="constrained")
    y = list(range(len(arms)))[::-1]
    h = 0.36
    ax.barh([v + h / 2 for v in y], [a["provider_ms"]["p50"] / 1000 for _, a in arms], h, label="p50", color=bf.PALETTE[0], edgecolor=bf._edge(bf.PALETTE[0]), linewidth=.8)
    ax.barh([v - h / 2 for v in y], [a["provider_ms"]["p95"] / 1000 for _, a in arms], h, label="p95", color=bf.PALETTE[1], edgecolor=bf._edge(bf.PALETTE[1]), linewidth=.8)
    ax.set(yticks=y, yticklabels=[bf._wrap(label(m), 28) for m, _ in arms], xlabel="Seconds inside the provider's calls (waiting for rate limits excluded)", xlim=(0, None))
    bf._legend_below(ax, 2)
    seq = [label(m) for m, a in arms if (a.get("wall_ms") or {}).get("is_latency")]
    fig.suptitle(f"Provider time per question; sequential wall-clock available for: {', '.join(seq) if seq else 'none'}", fontsize=8, color="#555555")
    path = _save(fig, out, "latency_provider")
    plt.close(fig)
    return [path]


def _paired_cost(name, table, bf, plt, out) -> list[Path]:
    rows = [p for p in table["paired"] if p.get("tokens")]
    if not rows:
        return []
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, max(3.6, 0.8 * len(rows) + 1.8)), layout="constrained", sharey=True)
    y = list(range(len(rows)))[::-1]
    for ax, key, xlab, scale in ((a1, "tokens", "Δ tokens per question (to − from)", 1.0), (a2, "http_ms", "Δ provider time, seconds (to − from)", 1000.0)):
        ax.axvline(0, color="black", linewidth=.8, linestyle=(0, (4, 3)))
        for yi, r in zip(y, rows):
            d = r.get(key)
            if not d:
                continue
            v, lo, hi = d["mean_delta"] / scale, d["ci_low"] / scale, d["ci_high"] / scale
            c = bf.PALETTE[1] if lo > 0 else bf.PALETTE[0] if hi < 0 else bf.PALETTE[6]   # red-ish: costs more, blue: costs less
            ax.errorbar(v, yi, xerr=[[v - lo], [hi - v]], fmt="o", color=c, ecolor=c, capsize=5, markersize=9, markeredgecolor=bf._edge(c), elinewidth=2.0)
        ax.set(xlabel=xlab)
    a1.set_yticks(y)
    a1.set_yticklabels([bf._wrap(f"{label(r['to'])} − {label(r['from'])}", 34) for r in rows], fontsize=10)
    _footer(fig, table, " Negative = the first system is cheaper / faster.")
    path = _save(fig, out, "paired_cost_forest")
    plt.close(fig)
    return [path]


def _cache_effect(name, rows, ta, bf, plt, out) -> list[Path]:
    """Cold against warm pass, for every arm that has both: does the cache save, and does it change the answer?"""
    by: dict[str, dict[str, dict[str, Mapping[str, Any]]]] = {}
    for key, r in _imp("reporting.paired").keyed(rows):     # paraphrase clusters share sample ids: key by occurrence
        if r.get("error"):
            continue
        by.setdefault(r["mode"], {"cold": {}, "warm": {}})["warm" if r.get("is_warm") else "cold"][key] = r
    arms = {m: v for m, v in by.items() if v["warm"] and v["cold"]}
    if not arms:
        return []
    wilson_interval = _imp("metrics.safety").wilson_interval
    normalize_answer = _imp("metrics.text").normalize_answer

    stats = {}
    for m, v in arms.items():
        ids = sorted(set(v["cold"]) & set(v["warm"]))
        if not ids:
            continue
        tok = lambda rs: sum(ta.question_cost(r)["tokens"] or 0 for r in rs) / len(rs)           # noqa: E731
        wall = lambda rs: sorted(float(r["latency_ms"]) for r in rs if r.get("latency_ms"))      # noqa: E731
        cw, ww = wall([v["cold"][i] for i in ids]), wall([v["warm"][i] for i in ids])
        hits = sum(bool(v["warm"][i].get("cache_hit")) for i in ids)
        same = sum(normalize_answer(str(v["warm"][i].get("answer") or "")) == normalize_answer(str(v["cold"][i].get("answer") or "")) for i in ids)
        stats[m] = {"n": len(ids), "tok_cold": tok([v["cold"][i] for i in ids]), "tok_warm": tok([v["warm"][i] for i in ids]),
                    "ms_cold": cw[len(cw) // 2] if cw else None, "ms_warm": ww[len(ww) // 2] if ww else None,
                    "hit": (hits, len(ids), wilson_interval(hits, len(ids))), "same": (same, len(ids), wilson_interval(same, len(ids)))}
    if not stats:
        return []
    modes = list(stats)
    fig, axes = plt.subplots(1, 3, figsize=(max(11.0, 1.5 * len(modes) * 3), 4.4 if len(modes) > 3 else 3.8), layout="constrained")
    x = list(range(len(modes)))
    w = 0.36
    for ax, (ck, wk, ylab) in zip(axes[:2], (("tok_cold", "tok_warm", "Tokens per question"), ("ms_cold", "ms_warm", "Median wall-clock ms (sequential)"))):
        ax.bar([i - w / 2 for i in x], [stats[m][ck] or 0 for m in modes], w, label="cold pass", color=bf.PALETTE[0], edgecolor=bf._edge(bf.PALETTE[0]), linewidth=.8)
        ax.bar([i + w / 2 for i in x], [stats[m][wk] or 0 for m in modes], w, label="warm pass", color=bf.PALETTE[2], edgecolor=bf._edge(bf.PALETTE[2]), linewidth=.8)
        ax.set(xticks=x, ylabel=ylab)
        _group_labels(ax, bf, modes)
    ax = axes[2]
    for j, (key, nm, color) in enumerate((("hit", "served from cache", bf.PALETTE[3]), ("same", "same answer as fresh", bf.PALETTE[4]))):
        vals = [stats[m][key][0] / stats[m][key][1] for m in modes]
        lo = [v - stats[m][key][2][0] for v, m in zip(vals, modes)]
        hi = [stats[m][key][2][1] - v for v, m in zip(vals, modes)]
        ax.bar([i + (j - 0.5) * w for i in x], vals, w, yerr=[lo, hi], capsize=3, label=nm, color=color, edgecolor=bf._edge(color), linewidth=.8)
    ax.set(xticks=x, ylim=(0, 1.05), ylabel="Share of questions (Wilson 95% CI)")
    _group_labels(ax, bf, modes)
    h, l = [], []
    for a in axes:
        hh, ll = a.get_legend_handles_labels()
        h += [i for i, k in zip(hh, ll) if k not in l]
        l += [k for k in ll if k not in l]
    fig.legend(h, l, loc="outside lower center", ncol=4)
    fig.suptitle("Answer cache: cold pass against warm pass on the same questions", fontsize=9, color="#555555")
    path = _save(fig, out, "cache_effect")
    plt.close(fig)
    return [path] + _reuse_vs_fresh(rows, ta, bf, plt, out)


def _reuse_vs_fresh(rows, ta, bf, plt, out) -> list[Path]:
    """First pass of every cache arm against the arm that never reuses (`l2_only`): what reuse saves, and whether it changes answers.

    Paraphrase clusters reuse inside the first pass (L1 serves the 2nd-4th wording of a cluster), so "cold" is not cold there, and
    the warm pass is an exact repeat that every arm with L0 serves identically. The informative comparison is first pass against
    the fresh answers: the F1/EM of all arms can be identical precisely because reuse is correct.
    """
    keyed = _imp("reporting.paired").keyed
    wilson_interval = _imp("metrics.safety").wilson_interval
    normalize_answer = _imp("metrics.text").normalize_answer
    first: dict[str, dict[str, Mapping[str, Any]]] = {}
    for key, r in keyed(rows):
        if not r.get("error") and not r.get("is_warm"):
            first.setdefault(r["mode"], {})[key] = r
    fresh = first.get("l2_only")
    if not fresh or len(first) < 2:
        return []
    stats = {}
    for m, v in first.items():
        ids = sorted(set(v) & set(fresh))
        if not ids:
            continue
        served = sum(v[i].get("cache_decision") in ("reuse", "patch") for i in ids)
        same = sum(normalize_answer(str(v[i].get("answer") or "")) == normalize_answer(str(fresh[i].get("answer") or "")) for i in ids)
        stats[m] = {"n": len(ids), "tok": sum(ta.question_cost(v[i])["tokens"] or 0 for i in ids) / len(ids),
                    "served": (served, len(ids), wilson_interval(served, len(ids))), "same": (same, len(ids), wilson_interval(same, len(ids)))}
    modes = list(stats)
    fig, axes = plt.subplots(1, 2, figsize=(max(9.0, 2.2 * len(modes) * 2), 4.4), layout="constrained")
    x, w = list(range(len(modes))), 0.36
    axes[0].bar(x, [stats[m]["tok"] for m in modes], 0.6, color=[bf.PALETTE[0] if m == "l2_only" else bf.PALETTE[2] for m in modes], edgecolor="#444444", linewidth=.8)
    axes[0].set(xticks=x, ylabel="Tokens per question, first pass")
    _group_labels(axes[0], bf, modes)
    for j, (key, nm, color) in enumerate((("served", "served by reuse (L0/L1/patch)", bf.PALETTE[3]), ("same", "same answer as always-rebuild", bf.PALETTE[4]))):
        vals = [stats[m][key][0] / stats[m][key][1] for m in modes]
        lo = [v - stats[m][key][2][0] for v, m in zip(vals, modes)]
        hi = [stats[m][key][2][1] - v for v, m in zip(vals, modes)]
        axes[1].bar([i + (j - 0.5) * w for i in x], vals, w, yerr=[lo, hi], capsize=3, label=nm, color=color, edgecolor=bf._edge(color), linewidth=.8)
    axes[1].set(xticks=x, ylim=(0, 1.05), ylabel="Share of questions (Wilson 95% CI)")
    _group_labels(axes[1], bf, modes)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    fig.suptitle(f"Reuse against always-rebuild (L2 only), first pass, n={sorted({s['n'] for s in stats.values()})[0]} questions per arm", fontsize=9, color="#555555")
    path = _save(fig, out, "reuse_vs_fresh")
    plt.close(fig)
    return [path]


# ── drift-safety sets ─────────────────────────────────────────────────────────

def drift_figures(name: str, reports: Sequence[Mapping[str, Any]], out: Path) -> list[Path]:
    """Unsafe acceptance and route accuracy per controller variant, with Wilson 95% intervals from the raw probes."""
    wilson_interval = _imp("metrics.safety").wilson_interval
    bars = []
    for rep in reports:
        obs = rep.get("observations") or []
        unsafe = [o for o in obs if o.get("safety_label") == "unsafe"]
        scored = [o for o in obs if o.get("safety_label") in ("safe", "unsafe")]
        if not scored:
            continue
        accepted = sum(o.get("cache_decision") in ("reuse", "patch") for o in unsafe)

        def route(o: Mapping[str, Any]) -> str:
            if o.get("cache_decision") == "full":
                return "L2"
            return "L0" if o.get("cache_layer") == "L0" and o.get("cache_decision") == "reuse" else f"{o.get('cache_layer')}_{o.get('cache_decision')}"
        correct = sum(route(o) == o.get("expected_route") for o in scored)
        bars.append({"mode": rep.get("mode", "?"), "unsafe": (accepted, len(unsafe), wilson_interval(accepted, len(unsafe))) if unsafe else None,
                     "route": (correct, len(scored), wilson_interval(correct, len(scored)))})
    if not bars:
        return []
    bf, plt = _plot()
    written = []
    for fid, key, title in (("drift_unsafe_acceptance", "unsafe", "Unsafe acceptance (lower is better)"), ("drift_route_accuracy", "route", "Route accuracy (higher is better)")):
        rows = [b for b in bars if b[key]]
        if not rows:
            continue
        fig, ax = plt.subplots(figsize=(7.4, max(3.2, 0.6 * len(rows) + 1.6)), layout="constrained")
        y = list(range(len(rows)))[::-1]
        vals = [b[key][0] / b[key][1] for b in rows]
        lo = [v - b[key][2][0] for v, b in zip(vals, rows)]
        hi = [b[key][2][1] - v for v, b in zip(vals, rows)]
        color = bf.PALETTE[1] if key == "unsafe" else bf.PALETTE[0]
        ax.barh(y, vals, xerr=[lo, hi], capsize=3, color=color, edgecolor=bf._edge(color), linewidth=.8)
        for yi, v, b in zip(y, vals, rows):
            ax.text(min(v + 0.02, 0.9), yi + 0.28, f"{b[key][0]}/{b[key][1]}", fontsize=8, va="bottom")
        ax.set(yticks=y, yticklabels=[bf._wrap(label(b["mode"]), 26) for b in rows], xlim=(0, 1.05), xlabel=title)
        fig.suptitle("Drift probes, test split; Wilson 95% CI; probes are curated and labels are exploratory", fontsize=8, color="#555555")
        written.append(_save(fig, out, fid))
        plt.close(fig)
    return written


def kg_figures(name: str, reports: Sequence[Mapping[str, Any]], out: Path) -> list[Path]:
    """rc_recall (mean, bootstrap CI) and clean_rc_rate (Wilson) per diagnosis arm of the newest report; the pre-registered line is drawn, not used."""
    rep = reports[-1] if reports else None
    summaries = (rep or {}).get("summaries") or {}
    if not summaries:
        return []
    bf, plt = _plot()
    gate = (rep.get("bridge_gate") or {}).get("thresholds") or {}
    written = []
    spec = (("kg_bridge_rc_recall", "rc_recall", "mean", "rc_recall (mean, bootstrap 95% CI)", gate.get("rc_recall_ci_low_min"), 0),
            ("kg_bridge_clean_rc", "clean_rc_rate", "rate", "clean_rc_rate (Wilson 95%; lower is better)", gate.get("clean_rc_wilson_high_max"), 1))
    for fid, key, field, xlabel, line, color_i in spec:
        rows = [(m, s[key]) for m, s in summaries.items() if s.get(key)]
        if not rows:
            continue
        fig, ax = plt.subplots(figsize=(7.4, max(3.2, 0.6 * len(rows) + 1.6)), layout="constrained")
        y = list(range(len(rows)))[::-1]
        vals = [d[field] for _, d in rows]
        color = bf.PALETTE[color_i]
        ax.barh(y, vals, xerr=[[max(0.0, v - d["ci_low"]) for v, (_, d) in zip(vals, rows)], [max(0.0, d["ci_high"] - v) for v, (_, d) in zip(vals, rows)]],
                capsize=3, color=color, edgecolor=bf._edge(color), linewidth=.8)
        if line is not None:
            ax.axvline(line, color="#555555", linewidth=.8, linestyle="--")
        ax.set(yticks=y, yticklabels=[bf._wrap(label(m), 26) for m, _ in rows], xlim=(0, 1.05), xlabel=xlabel)
        n = next(iter(summaries.values()))["n_by_pool"]
        fig.suptitle(f"W&I+LOCNESS dev, {n['error']} error and {n['clean']} clean sentences per arm; exploratory; dashed line = threshold fixed before the run", fontsize=8, color="#555555")
        written.append(_save(fig, out, fid))
        plt.close(fig)
    return written


def tutor_figures(name: str, reports: Sequence[Mapping[str, Any]], out: Path) -> list[Path]:
    """Per-arm correction_hit / concept_mention with bootstrap CIs, and the paired differences along the catalog's comparisons (5.7.3, merged across the per-arm reports)."""
    three_axis = _imp("reporting.three_axis")
    paired_mod, tutor_mod = _imp("reporting.paired"), _imp("reporting.tutor")
    rows, conc, fairness = three_axis.merge_reports(list(reports))
    if not rows:
        return []
    scorers = tutor_mod.tutor_scorers()
    arms = {m: three_axis.arm_summary([r for r in rows if r["mode"] == m], concurrency=conc.get(m), scorers=scorers) for m in dict.fromkeys(r["mode"] for r in rows)}
    paired = paired_mod.paired_metric_deltas(rows, fairness, scorers)
    bf, plt = _plot()
    written = []
    names = list(scorers)
    fig, axes = plt.subplots(1, len(names), figsize=(7.4, max(3.2, 0.55 * len(arms) + 1.6)), sharey=True, layout="constrained")
    for ax, metric, ci in zip(axes, names, (0, 1)):
        vals = [(m, a["scores"][metric]) for m, a in arms.items() if a.get("scores", {}).get(metric) and a["scores"][metric]["mean"] == a["scores"][metric]["mean"]]
        y = list(range(len(vals)))[::-1]
        color = bf.PALETTE[ci]
        ax.barh(y, [d["mean"] for _, d in vals], xerr=[[max(0.0, d["mean"] - d["ci_low"]) for _, d in vals], [max(0.0, d["ci_high"] - d["mean"]) for _, d in vals]],
                capsize=3, color=color, edgecolor=bf._edge(color), linewidth=.8)
        ax.set(yticks=y, yticklabels=[bf._wrap(label(m), 22) for m, _ in vals], xlim=(0, 1.0), xlabel=f"{metric} (mean, bootstrap 95% CI)")
    fig.suptitle("KG tutor, W&I+LOCNESS dev error sentences; exploratory", fontsize=8, color="#555555")
    written.append(_save(fig, out, "kg_tutor_arms"))
    plt.close(fig)
    if paired:
        fig, ax = plt.subplots(figsize=(7.4, max(3.2, 0.5 * len(paired) + 1.6)), layout="constrained")
        y = list(range(len(paired)))[::-1]
        for yi, r in zip(y, paired):
            c = bf.PALETTE[0] if r["metric"] == names[0] else bf.PALETTE[1]
            ax.errorbar(r["mean_delta"], yi, xerr=[[r["mean_delta"] - r["ci_low"]], [r["ci_high"] - r["mean_delta"]]], fmt="o", color=c, capsize=3)
        ax.axvline(0, color="#555555", linewidth=.8)
        ax.set(yticks=y, yticklabels=[bf._wrap(f"{label(r['to'])} - {label(r['from'])} [{r['metric']}, n={r['n']}]", 40) for r in paired], xlabel="paired difference (to - from), bootstrap 95% CI")
        fig.suptitle("A difference counts only if its CI excludes 0 at n >= 500 (5.7.3); negative results are reported as measured", fontsize=8, color="#555555")
        written.append(_save(fig, out, "kg_tutor_paired"))
        plt.close(fig)
    return written


# ── publishing ────────────────────────────────────────────────────────────────

def publish(name: str, pngs: Sequence[Path], stats_dir: Path = STATS_DIR) -> list[Path]:
    """Copy the report-grade figures to a stable name next to the other statistical figures of the docs."""
    stats_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for p in pngs:
        fid = p.name.split(".")[0]          # the registry writes `<figure>.<content hash>.png`; ours write `<figure>.png`
        if fid in STATS_COPY:
            target = stats_dir / f"{name}__{fid}.png"
            shutil.copyfile(p, target)
            copied.append(target)
    return copied


def build_set(camp_dir: Path, name: str, spec: Mapping[str, Any], stats_dir: Path = STATS_DIR) -> list[Path]:
    """All figures of one result set from the reports that exist so far (a partial set is drawn as far as it goes)."""
    paths = []
    for report in spec["reports"]:
        base = camp_dir / "reports" / f"{report}.json"
        corrected = camp_dir / "reports" / f"{report}-v3.json"
        path = corrected if corrected.exists() else base
        if path.exists():
            paths.append(path)
    reports = [json.loads(path.read_text()) for path in paths]
    if not reports:
        return []
    out = camp_dir / "figures" / name
    if spec.get("kind") == "drift":
        pngs = drift_figures(name, reports, out)
    elif spec.get("kind") == "kg":
        pngs = kg_figures(name, reports, out)
    elif spec.get("kind") == "tutor":
        pngs = tutor_figures(name, reports, out)
    else:
        pngs = public_figures(name, reports, spec.get("pairs") or [], out, common=bool(spec.get("common")))
    return publish(name, pngs, stats_dir)


# ── quota ─────────────────────────────────────────────────────────────────────

GROUP_NAMES = {"hipporag": "HippoRAG (index, retrieval, reader)", "calibration": "Calibration / baselines", "system": "Our system", "cag": "CAG",
               "cache": "Cache and drift", "kg": "Knowledge graph (exploratory)", "other": "Other", "unattributed": "Not attributed to a step"}


def quota_figures(history: Sequence[Mapping[str, Any]], units: Sequence[Mapping[str, Any]], out: Path, cfg: Mapping[str, Any]) -> list[Path]:
    """Quota used per day (measured, split by group; the days ahead are the plan, drawn lighter), the running total, and the estimate error."""
    if not history:
        return []
    bf, plt = _plot()
    groups = [g for g in GROUP_NAMES if any(g in (h["by_group"] or {}) for h in history)]
    color = {g: bf.PALETTE[i % len(bf.PALETTE)] for i, g in enumerate(GROUP_NAMES)}
    written: list[Path] = []

    # 1. per day, stacked by group
    fig, ax = plt.subplots(figsize=(max(7.4, 0.75 * len(history) + 3), 4.8), layout="constrained")
    x = list(range(len(history)))
    bottoms = [0.0] * len(history)
    labelled: set[str] = set()
    for g in groups:
        vals = [float((h["by_group"] or {}).get(g, 0.0)) / 1e6 for h in history]
        for i, h in enumerate(history):
            if vals[i] <= 0:
                continue
            ax.bar(x[i], vals[i], bottom=bottoms[i], color=color[g], edgecolor=bf._edge(color[g]), linewidth=.7,
                   alpha=0.45 if h["planned"] else 1.0, hatch="//" if h["planned"] else None, label=GROUP_NAMES[g] if g not in labelled else None)
            labelled.add(g)
        bottoms = [b + v for b, v in zip(bottoms, vals)]
    budget = max(h["budget"] for h in history) / 1e6
    ceiling = (history[0].get("orgs") or max((h.get("orgs") or 0) for h in history) or 19) * float(cfg["org_daily_tokens"]) / 1e6
    ax.axhline(budget, color="black", linestyle=(0, (4, 3)), linewidth=1.0)
    ax.text(len(history) - 0.5, budget, f" budget {budget:.2f}M ({int(cfg['usable_fraction'] * 100)}% of the daily limit)", va="bottom", ha="right", fontsize=9)
    ax.axhline(ceiling, color="#b3261e", linestyle=":", linewidth=1.0)
    ax.text(len(history) - 0.5, ceiling, f" daily limit of all organizations {ceiling:.2f}M", va="bottom", ha="right", fontsize=9, color="#b3261e")
    ax.set(xticks=x, xticklabels=[h["date"][5:] + ("\n(plan)" if h["planned"] else "") for h in history], ylabel="Tokens (millions)", ylim=(0, ceiling * 1.12))
    ax.tick_params(axis="x", labelsize=10)
    handles, labels = ax.get_legend_handles_labels()
    seen = dict(zip(labels, handles))
    fig.legend(list(seen.values()), list(seen.keys()), loc="outside lower center", ncol=3, fontsize=10)
    fig.suptitle("Quota used per day: measured for finished days, estimated (hatched) for the days ahead", fontsize=9, color="#555555")
    written.append(_save(fig, out, "quota_by_day"))
    plt.close(fig)

    # 2. running total against what the campaign needs
    fig, ax = plt.subplots(figsize=(7.4, 4.2), layout="constrained")
    run = 0.0
    actual, plan = [], []
    for i, h in enumerate(history):
        run += h["used"] / 1e6
        (plan if h["planned"] else actual).append((i, run))
    if actual:
        ax.plot(*zip(*actual), marker="o", color=bf.PALETTE[0], label="spent (measured)")
    if plan:
        start = [actual[-1]] if actual else []
        ax.plot(*zip(*(start + plan)), marker="o", linestyle="--", color=bf.PALETTE[1], label="plan (estimated)")
    total_required = run
    ax.axhline(total_required, color="black", linewidth=.8, linestyle=(0, (4, 3)))
    ax.text(0, total_required, f" total {total_required:.1f}M", va="bottom", fontsize=9)
    ax.set(xticks=list(range(len(history))), xticklabels=[h["date"][5:] for h in history], ylabel="Cumulative tokens (millions)", ylim=(0, None))
    ax.tick_params(axis="x", labelsize=10)
    bf._legend_below(ax, 2)
    written.append(_save(fig, out, "quota_cumulative"))
    plt.close(fig)

    # 3. how close the estimates were: measured / estimated per finished unit
    rows = [(u["id"], u["tokens"] / u["est"]) for u in units if u.get("status") == "done" and u.get("tokens") and u.get("est")]
    if rows:
        margin = 1.0
        fig, ax = plt.subplots(figsize=(7.4, max(3.2, 0.32 * len(rows) + 1.6)), layout="constrained")
        y = list(range(len(rows)))[::-1]
        cols = [bf.PALETTE[1] if r > 1.10 else bf.PALETTE[0] for _, r in rows]     # above the 10% margin: the day's reserve was used
        ax.barh(y, [r for _, r in rows], color=cols, edgecolor=[bf._edge(c) for c in cols], linewidth=.7)
        ax.axvline(margin, color="black", linewidth=.8)
        ax.axvline(float(cfg["unit_margin"]), color="#b3261e", linestyle=":", linewidth=1.0)
        ax.text(float(cfg["unit_margin"]), len(rows) - 0.4, " unit margin", color="#b3261e", fontsize=8, va="bottom")
        ax.set(yticks=y, yticklabels=[uid for uid, _ in rows], xlabel="Measured tokens / estimated tokens", xlim=(0, max(1.4, max(r for _, r in rows) * 1.05)))
        ax.tick_params(axis="y", labelsize=8)
        written.append(_save(fig, out, "quota_estimate_accuracy"))
        plt.close(fig)
    return written
