"""Summaries for the KG question suites; protocol and decision rules: docs/TRACE_CAG.md 5.7.12.

The paired KG on/off deltas reuse `paired_metric_deltas` (Holm inside the comparison). The level contrast pairs the two rows
of one question (`<id>@A2`, `<id>@C1`) inside one arm, which `paired_deltas` cannot, so it is computed here with the same
bootstrap and Holm.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

from .paired import CI_METHOD, _bootstrap, _holm_correct

HALLUC_PRIMARY = ("qa_fabrication", "qa_wrong_label", "qa_in_kg_correct")   # Holm m = 3
LEVEL_PRIMARY = ("cefr_mean", "cefr_b2plus")                                   # Holm m = 2, KG-on arm
DESCRIPTIVE = ("qa_text_only_correct", "qa_abstained", "qa_correct", "response_tokens", "cefr_matched", "cefr_coverage")


def _scores(obs: Mapping[str, Any]) -> Mapping[str, Any]:
    return (obs.get("retrieval_meta") or {}).get("tutor_scores") or {}


def _meta(obs: Mapping[str, Any]) -> Mapping[str, Any]:
    return (obs.get("retrieval_meta") or {}).get("kgqa") or {}


def kgqa_scorers(suite: str) -> dict[str, Any]:
    names = HALLUC_PRIMARY if suite == "kgqa_halluc" else LEVEL_PRIMARY
    return {n: (lambda o, k=n: _scores(o).get(k)) for n in names}


def _usable(observations: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [o for o in observations if not o.get("error") and not o.get("is_warm")]


def summarize(observations: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per arm: for every metric, how many replies a rule could decide and the mean over those; and the same per question type."""
    out: dict[str, Any] = {}
    modes = sorted({o["mode"] for o in observations})
    for mode in modes:
        rows = [o for o in _usable(observations) if o["mode"] == mode]
        names = (*HALLUC_PRIMARY, *LEVEL_PRIMARY, *DESCRIPTIVE)
        overall = {}
        for name in names:
            vals = [v for o in rows if (v := _scores(o).get(name)) is not None]
            overall[name] = {"decided": len(vals), "mean": sum(vals) / len(vals) if vals else None}
        types: dict[str, dict[str, Any]] = defaultdict(lambda: defaultdict(list))
        for o in rows:
            t = _meta(o).get("type")
            for name in names:
                if (v := _scores(o).get(name)) is not None and t:
                    types[t][name].append(v)
        out[mode] = {"n": len(rows), "overall": overall,
                     "by_type": {t: {k: {"decided": len(v), "mean": sum(v) / len(v)} for k, v in d.items() if v} for t, d in sorted(types.items())}}
    return out


def _by_question(observations: Sequence[Mapping[str, Any]], mode: str, metric: str) -> dict[str, dict[str, float]]:
    q: dict[str, dict[str, float]] = defaultdict(dict)
    for o in _usable(observations):
        if o["mode"] != mode or (v := _scores(o).get(metric)) is None or "@" not in str(o["sample_id"]):
            continue
        qid, level = str(o["sample_id"]).rsplit("@", 1)
        q[qid][level] = v
    return q


def level_contrast(observations: Sequence[Mapping[str, Any]], modes: Sequence[str], levels: tuple[str, str] = ("A2", "C1")) -> dict[str, Any]:
    """`levels[1] - levels[0]` of each metric, paired by question, in each arm; plus (on - off) of that difference, descriptive."""
    lo_l, hi_l = levels
    per: dict[str, dict[str, dict[str, float]]] = {}   # mode -> metric -> qid -> diff
    rows: list[dict[str, Any]] = []
    for mode in modes:
        per[mode] = {}
        group: list[dict[str, Any]] = []
        for metric in LEVEL_PRIMARY:
            pairs = {q: d[hi_l] - d[lo_l] for q, d in _by_question(observations, mode, metric).items() if lo_l in d and hi_l in d}
            per[mode][metric] = pairs
            if len(pairs) < 2:
                continue
            mean, ci_lo, ci_hi, p = _bootstrap(list(pairs.values()))
            diffs = list(pairs.values())
            group.append({"mode": mode, "metric": metric, "contrast": f"{hi_l} - {lo_l}", "mean_delta": mean, "ci_low": ci_lo, "ci_high": ci_hi,
                          "ci_method": CI_METHOD, "p_value": p, "wins": sum(d > 0 for d in diffs), "losses": sum(d < 0 for d in diffs), "n": len(pairs)})
        _holm_correct(group)
        rows += group
    did: list[dict[str, Any]] = []
    if "tutor_kg_on" in per and "tutor_kg_off" in per:
        for metric in LEVEL_PRIMARY:
            on, off = per["tutor_kg_on"].get(metric, {}), per["tutor_kg_off"].get(metric, {})
            ids = sorted(set(on) & set(off))
            if len(ids) >= 2:
                mean, ci_lo, ci_hi, p = _bootstrap([on[i] - off[i] for i in ids])
                did.append({"metric": metric, "contrast": f"({hi_l} - {lo_l}) on - off", "mean_delta": mean, "ci_low": ci_lo, "ci_high": ci_hi,
                            "p_value": p, "n": len(ids), "evidence": "descriptive, not in the Holm family"})
    return {"contrast": rows, "difference_in_differences": did}


def level_verdicts(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """5.7.12 rule: adapts when Holm p < 0.05 and the CI is above 0 for the higher level, in the KG-on arm; reversed -> inverted."""
    out = []
    for r in rows:
        if r["p_value_holm"] < 0.05 and r["ci_low"] > 0:
            state = "adapts upward"
        elif r["p_value_holm"] < 0.05 and r["ci_high"] < 0:
            state = "inverted"
        else:
            state = f"no adaptation detected at n={r['n']}, CI [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]"
        out.append({"mode": r["mode"], "metric": r["metric"], "verdict": state, "n_pairs": r["n"]})
    return out


def kgqa_block(suite: str, observations: Sequence[Mapping[str, Any]], modes: Sequence[str]) -> dict[str, Any]:
    block: dict[str, Any] = {"suite": suite, "summaries": summarize(observations)}
    if suite == "kgqa_level":
        lc = level_contrast(observations, list(modes))
        block["level_contrast"] = lc
        block["level_verdicts"] = level_verdicts(lc["contrast"])
    return block


def render(report: Mapping[str, Any]) -> str:
    block = report.get("kgqa") or {}
    lines = [f"KG question suite: {block.get('suite')}"]
    for mode, s in (block.get("summaries") or {}).items():
        o = s["overall"]
        cells = ", ".join(f"{k}={v['mean']:.3f} (n={v['decided']})" for k, v in o.items() if v["decided"] and k in (*HALLUC_PRIMARY, *LEVEL_PRIMARY, "qa_text_only_correct"))
        lines.append(f"  {mode}: n={s['n']}  {cells}")
    for r in (block.get("level_contrast") or {}).get("contrast", []):
        lines.append(f"  level {r['contrast']}  {r['mode']}  {r['metric']}: {r['mean_delta']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]  p_holm={r['p_value_holm']:.4f}  n={r['n']}")
    return "\n".join(lines)
