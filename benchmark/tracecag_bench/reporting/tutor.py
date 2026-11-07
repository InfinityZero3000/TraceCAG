"""Summaries, decision rule and run validation for the tutor arms; protocol: docs/TRACE_CAG.md 5.7.3 and 5.7.6."""
from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from typing import Any, Mapping, Sequence

from ..datasets.wi_locness import FROZEN_SHA256
from ..metrics.safety import wilson_interval
from .paired import MAX_ERROR_RATE, comparison_pairs, keyed

PRIMARY = ("correction_hit", "concept_mention")
NO_ANSWER_LABELS = ("safe_tutor_fallback", "llm_unavailable", "qwen_clarify", "rule_fallback")
MIN_PAIRS = 500   # fewer valid pairs than this and a result is "exploratory"


def _scores(obs: Mapping[str, Any]) -> Mapping[str, Any]:
    return (obs.get("retrieval_meta") or {}).get("tutor_scores") or {}


def tutor_scorers() -> dict[str, Any]:
    return {name: (lambda o, n=name: _scores(o).get(n)) for name in PRIMARY}


def _rate(values: Sequence[bool]) -> dict[str, Any] | None:
    if not values:
        return None
    lo, hi = wilson_interval(sum(values), len(values))
    return {"rate": sum(values) / len(values), "n": len(values), "ci_low": lo, "ci_high": hi, "ci_method": "wilson_95"}


def _mean(values: Sequence[float]) -> dict[str, Any] | None:
    return {"mean": statistics.mean(values), "n": len(values)} if values else None


def summarize_arm(observations: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    cold = [o for o in observations if not o.get("is_warm")]
    ok = [o for o in cold if not o.get("error")]
    meta = lambda o: o.get("retrieval_meta") or {}  # noqa: E731
    calls = [meta(o).get("tutor_call") or {} for o in ok]
    values = lambda name: [v for o in ok if (v := _scores(o).get(name)) is not None]  # noqa: E731
    out: dict[str, Any] = {
        "n": len(cold), "errors": len(cold) - len(ok), "error_rate": (len(cold) - len(ok)) / len(cold) if cold else 0.0,
        "correction_hit": _mean(values("correction_hit")), "correction_any": _mean(values("correction_any")),
        "concept_mention": _mean(values("concept_mention")),
        "clean_marker_rate": _rate([bool(_scores(o)["marker_any"]) for o in ok if _scores(o).get("correction_hit") is None and "marker_any" in _scores(o)]),
        "response_tokens": _mean(values("response_tokens")),
        "finish_reason_length_rate": _rate([c.get("finish_reason") == "length" for c in calls if c]),
        "routed_turn_rate": _rate([bool((meta(o).get("topic_routing") or {}).get("routed")) for o in ok]),
        "vector_budget_exhausted_rate": _rate([bool((meta(o).get("budget") or {}).get("exhausted")) for o in ok]),
        "hint_rate": _rate([bool(c.get("has_struggle_hint")) for c in calls if c]),
    }
    traversal = [o["graph_update"] for o in ok if "personalised" in (o.get("graph_update") or {})]
    if traversal:
        out["personalised_rate"] = _rate([bool(g["personalised"]) for g in traversal])
        out["traversal_reasons"] = dict(Counter(str(g.get("reason")) for g in traversal))
    roles: dict[str, int] = defaultdict(int)
    for o in ok:
        for role, v in ((meta(o).get("llm_usage") or {}).get("by_role") or {}).items():
            roles[role] += int(v["total_tokens"])
    out["tokens_by_role"] = dict(roles)
    # The shared diagnosis is the same in every arm (the first arm asks, the others replay it), so it is reported apart.
    out["shared_diagnosis_tokens"] = roles.get("diagnose", 0) + roles.get("replayed_diagnose", 0)
    for key, label in (("by_level", lambda o: meta(o).get("level")), ("by_error_type", None)):
        groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for o in ok:
            for g in ([label(o)] if label else meta(o).get("error_types") or ()):
                groups[str(g)].append(o)
        out[key] = {g: {"n": len(rs), "correction_hit": (_mean([v for o in rs if (v := _scores(o).get("correction_hit")) is not None]) or {}).get("mean"),
                        "concept_mention": (_mean([v for o in rs if (v := _scores(o).get("concept_mention")) is not None]) or {}).get("mean")}
                    for g, rs in sorted(groups.items())}
    return out


def prompt_diff_rates(observations: Sequence[Mapping[str, Any]], fairness: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Share of sentences whose tutor system prompt differs between the two arms of each comparison: did the flag reach the prompt."""
    sha: dict[str, dict[str, str]] = defaultdict(dict)
    for key, o in keyed(observations):
        call = (o.get("retrieval_meta") or {}).get("tutor_call")
        if not o.get("error") and call and not o.get("is_warm"):
            sha[o["mode"]][key] = call["system_sha256"]
    rows = []
    for frm, to, _varying, _attributable in comparison_pairs(fairness, list(sha)):
        ids = sorted(set(sha.get(frm, {})) & set(sha.get(to, {})))
        if ids:
            differing = sum(sha[frm][i] != sha[to][i] for i in ids)
            rows.append({"from": frm, "to": to, "n": len(ids), "differing": differing, "prompt_diff_rate": _rate([sha[frm][i] != sha[to][i] for i in ids])})
    return rows


def verdicts(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """5.7.3 decision rule per primary metric of each comparison: improved / worsened / no effect detected, trade-off if they disagree."""
    by_cmp: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cmp[r["comparison_id"]].append(r)
    out = []
    for cmp_id, group in by_cmp.items():
        per_metric = {}
        for r in group:
            if r["p_value_holm"] < 0.05 and r["ci_low"] > 0:
                state = "improved"
            elif r["p_value_holm"] < 0.05 and r["ci_high"] < 0:
                state = "worsened"
            else:
                state = f"no effect detected at n={r['n']}, CI [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]"
            per_metric[r["metric"]] = state
        states = set(per_metric.values())
        verdict = "trade-off" if {"improved", "worsened"} <= states else ("; ".join(f"{m}: {s}" for m, s in per_metric.items()))
        n = min(r["n"] for r in group)
        out.append({"comparison_id": cmp_id, "per_metric": per_metric, "verdict": verdict, "n_pairs": n,
                    "evidence": "report" if n >= MIN_PAIRS else f"exploratory (< {MIN_PAIRS} valid pairs)"})
    return out


REQUIRED_PIN_KEYS = ("TRACECAG_TUTOR_TEMPERATURE", "GEMINI_API_KEY", "TRACECAG_RETRIEVE_BUDGET_VECTOR_MS", "TRACECAG_USE_LEARNED_RANKER",
                     "TRACECAG_ENABLE_JIT_MINIGRAPH", "V3_ENABLE_GRAPH_ANALYTICS", "GROQ_MODEL", "TRACECAG_KG_STRICT_SNAPSHOT", "KUZU_DB_PATH")
REQUIRED_PROVENANCE = ("dataset_sha256", "sample_ids_sha256", "configuration_sha256", "implementation_sha256", "prompt_sha256", "provider", "model", "generated_by")


def tutor_violations(report: Mapping[str, Any]) -> list[str]:
    """What makes a tutor run not evidence (13). The generic provider and error-rate checks run in `validate_run` as well."""
    from ..runtime.tutor import PINS, READER

    tutor = report.get("tutor") or {}
    bad: list[str] = []
    pins = tutor.get("pins") or {}
    for key in REQUIRED_PIN_KEYS:
        if key not in pins:
            bad.append(f"missing pin {key}")
        elif key in PINS and str(pins[key]) != PINS[key]:
            bad.append(f"pin {key}={pins[key]!r}, expected {PINS[key]!r}")
    if pins.get("GROQ_MODEL") and pins["GROQ_MODEL"] != READER:
        bad.append(f"GROQ_MODEL pinned to {pins['GROQ_MODEL']}, the reader is {READER}")
    failed = [k for k, ok in (tutor.get("assertions") or {}).items() if not ok]
    if failed or not tutor.get("assertions"):
        bad.append(f"startup assertions failed or missing: {failed}")
    frozen = tutor.get("frozen_sha256") or {}
    for name, want in FROZEN_SHA256.items():
        if frozen.get(name) != want:
            bad.append(f"frozen file {name}: sha256 {frozen.get(name)} != {want}")
    snap = tutor.get("kg_snapshot") or {}
    if not snap.get("expected_sha256") or not (snap.get("source_sha256") == snap.get("copy_sha256_before") == snap.get("expected_sha256")):
        bad.append(f"KG snapshot sha256 mismatch: {snap.get('source_sha256')} / {snap.get('copy_sha256_before')} / {snap.get('expected_sha256')}")
    dev = tutor.get("dev_split")
    if dev is not None and (not dev.get("sha256") or dev.get("sha256") != dev.get("pinned_sha256")):
        bad.append(f"dev split {dev.get('dataset')}: sha256 {dev.get('sha256')} != pinned {dev.get('pinned_sha256')}")
    if tutor.get("dry_run"):
        bad.append("dry run: the provider was a fake, this is never evidence")
    provenance = report.get("provenance") or {}
    missing = [k for k in REQUIRED_PROVENANCE if not provenance.get(k)]
    if report.get("schema_version") != 3 or missing:
        bad.append(f"schema v3 provenance incomplete: {missing}")
    cold = [o for o in report.get("observations") or [] if not o.get("is_warm")]
    per_mode: dict[str, list[int]] = defaultdict(list)
    for o in cold:
        per_mode[str(o["mode"])].append(int(bool(o.get("error"))))
        models = o.get("models_used") or []
        answer = models[-1] if models else ""
        # Labels of "nothing answered" (the canned fallbacks, and ask_clarify when the diagnosis is unsure) are error rows by the rate
        # rule below; any other model name is another provider answering, which invalidates the run on its own.
        if answer and answer not in (f"groq/{READER}", *NO_ANSWER_LABELS) and not o.get("cache_hit"):
            bad.append(f"{o['sample_id']}/{o['mode']}: non-Groq answer {answer}")
    for mode, flags in per_mode.items():
        if sum(flags) > MAX_ERROR_RATE * len(flags):
            bad.append(f"{mode}: {sum(flags)}/{len(flags)} error rows (> {MAX_ERROR_RATE:.0%})")
    for mode, arm in ((report.get("three_axis") or {}).get("arms") or {}).items():
        if arm.get("cost_source") != "measured":
            bad.append(f"{mode}: cost is {arm.get('cost_source')}, not measured")
    return bad


def _f(x: Any, spec: str = ".3f") -> str:
    return "n/a" if x is None else format(x, spec)


def render(report: Mapping[str, Any]) -> str:
    lines = ["| arm | n | err | correction_hit | concept_mention | correction_any | tokens/q | routed | exhausted | hint |", "|---|---|---|---|---|---|---|---|---|---|"]
    axes = (report.get("three_axis") or {}).get("arms") or {}
    for mode, s in (report.get("summaries") or {}).items():
        tq = (axes.get(mode) or {}).get("tokens_per_question")
        mean = lambda k: _f((s.get(k) or {}).get("mean"))  # noqa: E731
        rate = lambda k: _f((s.get(k) or {}).get("rate"))  # noqa: E731
        lines.append(f"| {mode} | {s['n']} | {s['errors']} | {mean('correction_hit')} | {mean('concept_mention')} | {mean('correction_any')} "
                     f"| {_f(tq['mean'] if tq else None, '.0f')} | {rate('routed_turn_rate')} | {rate('vector_budget_exhausted_rate')} | {rate('hint_rate')} |")
    paired = report.get("paired_metrics") or []
    if paired:
        lines += ["", "| comparison (to - from) | metric | n | delta [95% CI] | p (Holm, m=2) |", "|---|---|---|---|---|"]
        lines += [f"| {r['to']} - {r['from']}{'' if r['attributable'] else ' [NOT attributable]'} | {r['metric']} | {r['n']} "
                  f"| {r['mean_delta']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | {r['p_value_holm']:.4f} |"
                  for r in paired]
    for v in report.get("verdicts") or []:
        lines.append(f"- {v['comparison_id']}: {v['verdict']} ({v['evidence']})")
    for r in report.get("prompt_diff") or []:
        lines.append(f"- prompt differs {r['to']} vs {r['from']}: {r['differing']}/{r['n']}")
    return "\n".join(lines)


def print_summary(report: Mapping[str, Any]) -> None:
    print(f"Protocol: tutor  Dataset: {report['dataset']['name']}")
    print(render(report))
    validation = report.get("run_validation") or {}
    for v in validation.get("violations", [])[:10]:
        print(f"  violation: {v}")
    print(f"Validation: {'PASS' if validation.get('passed') else 'FAIL'}")
