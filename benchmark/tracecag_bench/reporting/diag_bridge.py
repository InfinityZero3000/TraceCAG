"""Summaries, the `kg-bridge-gate` and run validation of the diagnosis bridge; protocol: docs/TRACE_CAG.md 5.7.8."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

from ..datasets.wi_locness import FROZEN_SHA256
from ..metrics.diag_bridge import LABEL_MAP_SHA256
from .paired import MAX_ERROR_RATE, _bootstrap
from .three_axis import _f, _mean_ci
from .tutor import NO_ANSWER_LABELS, REQUIRED_PIN_KEYS, REQUIRED_PROVENANCE, _rate

PROTOCOL_REF = "docs/TRACE_CAG.md 5.7.8"
MIN_PAIRS = 500
# The five conditions of `kg-bridge-gate`, fixed before any dev number exists.
RC_RECALL_CI_LOW_MIN = 0.20          # (a)
RC_PRECISION_CI_LOW_MIN = 0.50       # (b)
CLEAN_RC_WILSON_HIGH_MAX = 0.20      # (c)
CORRECTION_DELTA_CI_LOW_MIN = -0.03  # (d) closed only
ERROR_ROW_SHARE_MAX = 0.05           # (e)
NO_ANSWER = (*NO_ANSWER_LABELS, "qwen_grammar")   # diagnose_node labels of "the model did not answer": error rows by the rate rule


# ── the gate: pure functions of numbers ──────────────────────────────────────────────────────────────────────────

def arm_conditions(*, rc_recall_ci_low: float | None, rc_precision_ci_low: float | None, clean_rc_wilson_high: float | None,
                   error_rows: int, rows: int, correction_delta_ci_low: float | None = None, closed: bool = False) -> dict[str, bool | None]:
    """(a)-(e) for one arm; a missing number fails its condition, (d) is None unless the arm is `closed`."""
    return {
        "a_rc_recall": rc_recall_ci_low is not None and rc_recall_ci_low >= RC_RECALL_CI_LOW_MIN,
        "b_rc_precision": rc_precision_ci_low is not None and rc_precision_ci_low >= RC_PRECISION_CI_LOW_MIN,
        "c_clean_rc": clean_rc_wilson_high is not None and clean_rc_wilson_high <= CLEAN_RC_WILSON_HIGH_MAX,
        "d_correction_guard": (correction_delta_ci_low is not None and correction_delta_ci_low >= CORRECTION_DELTA_CI_LOW_MIN) if closed else None,
        "e_error_rows": rows > 0 and error_rows <= ERROR_ROW_SHARE_MAX * rows + 1e-9,
    }


def passes(conditions: Mapping[str, bool | None], *, closed: bool) -> bool:
    need = ["a_rc_recall", "b_rc_precision", "c_clean_rc", "e_error_rows"] + (["d_correction_guard"] if closed else [])
    return all(conditions.get(k) is True for k in need)


def select_bridge(*, closed_passes: bool, map_passes: bool, p1_ci_low: float | None) -> str | None:
    """`closed` if it passes and (P1's CI is wholly above 0 or the 0-token `map` fails (a)-(c),(e)); else `map` if it passes; else None."""
    if closed_passes and ((p1_ci_low is not None and p1_ci_low > 0) or not map_passes):
        return "closed"
    if map_passes:
        return "map"
    return None


# ── per-arm summary ──────────────────────────────────────────────────────────────────────────────────────────────

def _meta(o: Mapping[str, Any]) -> Mapping[str, Any]:
    return o.get("retrieval_meta") or {}


def _diag(o: Mapping[str, Any]) -> Mapping[str, Any]:
    return _meta(o).get("diag") or {}


def _scores(o: Mapping[str, Any]) -> Mapping[str, Any]:
    return _diag(o).get("scores") or {}


def _ci(values: Sequence[float]) -> dict[str, Any] | None:
    if not values:
        return None
    out = _mean_ci(list(values))
    return {"mean": out["mean"], "ci_low": out["ci_low"], "ci_high": out["ci_high"], "n": len(values), "ci_method": "bootstrap_percentile_10000"}


def summarize_arm(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    cold = [o for o in rows if not o.get("is_warm")]
    ok = [o for o in cold if not o.get("error")]
    pool = lambda name, group: [o for o in group if _meta(o).get("pool") == name]  # noqa: E731
    err_ok, clean_ok = pool("error", ok), pool("clean", ok)
    values = lambda key: [v for o in err_ok if (v := _scores(o).get(key)) is not None]  # noqa: E731
    closed = any(_diag(o).get("closed") for o in ok)
    n_err = sum(int(_diag(o).get("n_errors") or 0) for o in ok)
    n_bad = sum(int(_diag(o).get("n_invalid_labels") or 0) for o in ok)
    by_type: dict[str, list[float]] = defaultdict(list)
    by_level: dict[str, list[float]] = defaultdict(list)
    for o in err_ok:
        for t, hit in (_scores(o).get("label_hits") or {}).items():
            by_type[t].append(float(hit))
        by_level[str(_diag(o).get("level"))].append(float(_scores(o)["rc_recall"]))
    return {
        "n": len(cold), "errors": len(cold) - len(ok), "error_rate": (len(cold) - len(ok)) / len(cold) if cold else 0.0,
        "errors_by_pool": {p: sum(bool(o.get("error")) for o in pool(p, cold)) for p in ("error", "clean")},
        "n_by_pool": {p: len(pool(p, cold)) for p in ("error", "clean")},
        "rc_recall": _ci(values("rc_recall")), "rc_precision": _ci(values("rc_precision")),
        "rc_nonempty_rate": _rate([bool(_scores(o).get("rc_nonempty")) for o in err_ok]),
        "clean_rc_rate": _rate([bool(_scores(o).get("rc_nonempty")) for o in clean_ok]),
        "diag_correction_hit": _ci(values("diag_correction_hit")),
        "error_found_rate": {"error": _rate([bool(_scores(o).get("error_found")) for o in err_ok]),
                             "clean": _rate([bool(_scores(o).get("error_found")) for o in clean_ok])},
        "label_valid_rate": _rate([True] * (n_err - n_bad) + [False] * n_bad) if closed else None,
        "would_clarify_rate": _rate([bool(_diag(o).get("would_clarify")) for o in ok]),
        "by_error_type": {t: {"n": len(v), "rc_recall": sum(v) / len(v)} for t, v in sorted(by_type.items())},
        "by_level": {lv: {"n": len(v), "rc_recall": sum(v) / len(v)} for lv, v in sorted(by_level.items())},
        "from_prior_run_rows": sum(bool((_meta(o).get("diagnosis") or {}).get("prior_run")) for o in cold),
    }


def paired_delta(rows_by_arm: Mapping[str, Sequence[Mapping[str, Any]]], to: str, frm: str, key: str) -> dict[str, Any] | None:
    """`to - from` of a per-sentence score over the error sentences both arms answered; paired bootstrap, 10,000, seed 42."""
    def per_id(arm: str) -> dict[str, float]:
        return {o["sample_id"]: v for o in rows_by_arm.get(arm, ()) if not o.get("is_warm") and not o.get("error")
                and _meta(o).get("pool") == "error" and (v := _scores(o).get(key)) is not None}

    a, b = per_id(to), per_id(frm)
    ids = sorted(set(a) & set(b))
    if not ids:
        return None
    mean, lo, hi, p = _bootstrap([a[i] - b[i] for i in ids])
    return {"comparison_id": f"{to}__minus__{frm}", "metric": key, "n": len(ids), "mean_delta": mean, "ci_low": lo, "ci_high": hi,
            "p_value": p, "ci_method": "paired_bootstrap_percentile_10000"}


def valid_error_pairs(rows_by_arm: Mapping[str, Sequence[Mapping[str, Any]]], a: str, b: str) -> int:
    ok = lambda arm: {o["sample_id"] for o in rows_by_arm.get(arm, ()) if not o.get("is_warm") and not o.get("error") and _meta(o).get("pool") == "error"}  # noqa: E731
    return len(ok(a) & ok(b))


# ── the gate over a run ──────────────────────────────────────────────────────────────────────────────────────────

GATED_ARMS = ("diag_v1_map", "diag_closed_map")


def evaluate_gate(rows_by_arm: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    missing = [a for a in GATED_ARMS if a not in rows_by_arm]
    if missing:
        return {"evaluated": False, "reason": f"arms not in this run: {missing}", "protocol_ref": PROTOCOL_REF, "selected": None}
    p1 = paired_delta(rows_by_arm, "diag_closed_map", "diag_v1_map", "rc_recall")
    guard = paired_delta(rows_by_arm, "diag_closed_map", "diag_v1_map", "diag_correction_hit")
    arms: dict[str, Any] = {}
    for name in (*GATED_ARMS, *(a for a in rows_by_arm if a == "diag_v1_linker")):
        s = summarize_arm(rows_by_arm[name])
        closed = name == "diag_closed_map"
        cond = arm_conditions(
            rc_recall_ci_low=low_ci(s["rc_recall"]), rc_precision_ci_low=low_ci(s["rc_precision"]),
            clean_rc_wilson_high=(s["clean_rc_rate"] or {}).get("ci_high"), error_rows=s["errors"], rows=s["n"],
            correction_delta_ci_low=low_ci(guard) if closed else None, closed=closed)
        arms[name] = {"conditions": cond, "passes": passes(cond, closed=closed) and name != "diag_v1_linker",
                      "eligible": name != "diag_v1_linker",
                      "note": "exploratory arm: never passes the gate (5.7.8)" if name == "diag_v1_linker" else ""}
    # (a)-(c),(e) of the 0-token arm, the part of the selection rule that does not involve (d)
    map_abce = passes({**arms["diag_v1_map"]["conditions"]}, closed=False)
    selected = select_bridge(closed_passes=arms["diag_closed_map"]["passes"], map_passes=map_abce, p1_ci_low=low_ci(p1))
    pairs = valid_error_pairs(rows_by_arm, "diag_closed_map", "diag_v1_map")
    return {
        "evaluated": True, "protocol_ref": PROTOCOL_REF, "arms": arms, "p1": p1, "correction_guard": guard,
        "selected": selected, "valid_pairs": pairs,
        "verdict": {"closed": "closed", "map": "map", None: "the bridge does not work"}[selected],
        "evidence": "report" if pairs >= MIN_PAIRS else f"exploratory (< {MIN_PAIRS} valid pairs)",
        "thresholds": {"rc_recall_ci_low_min": RC_RECALL_CI_LOW_MIN, "rc_precision_ci_low_min": RC_PRECISION_CI_LOW_MIN,
                       "clean_rc_wilson_high_max": CLEAN_RC_WILSON_HIGH_MAX, "correction_delta_ci_low_min": CORRECTION_DELTA_CI_LOW_MIN,
                       "error_row_share_max": ERROR_ROW_SHARE_MAX},
    }


def low_ci(d: Mapping[str, Any] | None) -> float | None:
    return None if d is None else d["ci_low"]


# ── validation ───────────────────────────────────────────────────────────────────────────────────────────────────

def diag_bridge_violations(report: Mapping[str, Any]) -> list[str]:
    """What makes a diag-bridge run not evidence. The generic provider and error-rate checks run in `validate_run` as well."""
    from ..runtime.tutor import PINS, READER

    db = report.get("diag_bridge") or {}
    bad: list[str] = []
    pins = db.get("pins") or {}
    for key in REQUIRED_PIN_KEYS:
        if key not in pins:
            bad.append(f"missing pin {key}")
        elif key in PINS and str(pins[key]) != PINS[key]:
            bad.append(f"pin {key}={pins[key]!r}, expected {PINS[key]!r}")
    failed = [k for k, ok in (db.get("assertions") or {}).items() if not ok]
    if failed or not db.get("assertions"):
        bad.append(f"startup assertions failed or missing: {failed}")
    frozen = db.get("frozen_sha256") or {}
    for name, want in {**FROZEN_SHA256, "diagnosis_label_map.json": LABEL_MAP_SHA256}.items():
        if frozen.get(name) != want:
            bad.append(f"frozen file {name}: sha256 {frozen.get(name)} != {want}")
    splits = db.get("splits") or {}
    for pool in ("error", "clean"):
        got, want = (splits.get(pool) or {}).get("sha256"), (splits.get(pool) or {}).get("pinned_sha256")
        if not got or got != want:
            bad.append(f"dev split {pool}: sha256 {got} != pinned {want}")
    snap = db.get("kg_snapshot") or {}
    if not snap.get("expected_sha256") or not (snap.get("source_sha256") == snap.get("copy_sha256_before") == snap.get("expected_sha256")):
        bad.append(f"KG snapshot sha256 mismatch: {snap.get('source_sha256')} / {snap.get('copy_sha256_before')} / {snap.get('expected_sha256')}")
    if db.get("dry_run"):
        bad.append("dry run: the provider was a fake, this is never evidence")
    provenance = report.get("provenance") or {}
    missing = [k for k in REQUIRED_PROVENANCE if not provenance.get(k)]
    if report.get("schema_version") != 3 or missing:
        bad.append(f"schema v3 provenance incomplete: {missing}")
    cold = [o for o in report.get("observations") or [] if not o.get("is_warm")]
    per_mode: dict[str, list[int]] = defaultdict(list)
    mode = db.get("store_mode")
    for o in cold:
        per_mode[str(o["mode"])].append(int(bool(o.get("error"))))
        models = o.get("models_used") or []
        answer = models[-1] if models else ""
        if answer and answer not in (f"groq/{READER}", *NO_ANSWER):
            bad.append(f"{o['sample_id']}/{o['mode']}: non-Groq answer {answer}")
        diag = _meta(o).get("diagnosis") or {}
        if mode == "fresh" and diag.get("prior_run"):
            bad.append(f"{o['sample_id']}/{o['mode']}: store hit from an earlier run in a fresh run")
        if mode == "replay_only" and diag.get("source") == "fresh":
            bad.append(f"{o['sample_id']}/{o['mode']}: provider call in a replay-only run")
    for arm, flags in per_mode.items():
        if sum(flags) > MAX_ERROR_RATE * len(flags):
            bad.append(f"{arm}: {sum(flags)}/{len(flags)} error rows (> {MAX_ERROR_RATE:.0%})")
    for arm, summary in ((report.get("three_axis") or {}).get("arms") or {}).items():
        if summary.get("cost_source") != "measured":
            bad.append(f"{arm}: cost is {summary.get('cost_source')}, not measured")
    return bad


# ── console ──────────────────────────────────────────────────────────────────────────────────────────────────────

def render(report: Mapping[str, Any]) -> str:
    def ci(d: Mapping[str, Any] | None) -> str:
        return "n/a" if not d else f"{_f(d['mean'])} [{_f(d['ci_low'])}, {_f(d['ci_high'])}]"

    def rate(d: Mapping[str, Any] | None) -> str:
        return "n/a" if not d else f"{_f(d['rate'])} [{_f(d['ci_low'])}, {_f(d['ci_high'])}]"

    axes = (report.get("three_axis") or {}).get("arms") or {}
    lines = ["| arm | n (err/clean) | err rows | rc_recall | rc_precision | clean_rc_rate | diag_correction_hit | label_valid | tokens/q | cost |", "|---" * 9 + "|---|"]
    for arm, s in (report.get("summaries") or {}).items():
        tq = (axes.get(arm) or {}).get("tokens_per_question")
        lines.append(f"| {arm} | {s['n_by_pool']['error']}/{s['n_by_pool']['clean']} | {s['errors']} | {ci(s['rc_recall'])} | {ci(s['rc_precision'])} "
                     f"| {rate(s['clean_rc_rate'])} | {ci(s['diag_correction_hit'])} | {rate(s['label_valid_rate'])} "
                     f"| {_f(tq['mean'] if tq else None, '.0f')} | {(axes.get(arm) or {}).get('cost_source', 'n/a')} |")
    gate = report.get("bridge_gate") or {}
    if gate.get("evaluated"):
        p1 = gate["p1"]
        lines.append(f"- P1 rc_recall(closed) - rc_recall(v1_map): " + ("n/a" if not p1 else f"{p1['mean_delta']:+.3f} [{p1['ci_low']:+.3f}, {p1['ci_high']:+.3f}] n={p1['n']}"))
        for arm, g in gate["arms"].items():
            lines.append(f"- gate {arm}: {'PASS' if g['passes'] else 'no'}  {g['conditions']}{'  ' + g['note'] if g['note'] else ''}")
        lines.append(f"- kg-bridge-gate: {gate['verdict']} ({gate['evidence']})")
    else:
        lines.append(f"- kg-bridge-gate not evaluated: {gate.get('reason')}")
    return "\n".join(lines)


def print_summary(report: Mapping[str, Any]) -> None:
    print(f"Protocol: diag_bridge  Dataset: {report['dataset']['name']}")
    print(render(report))
    validation = report.get("run_validation") or {}
    for v in validation.get("violations", [])[:10]:
        print(f"  violation: {v}")
    print(f"Validation: {'PASS' if validation.get('passed') else 'FAIL'}")
