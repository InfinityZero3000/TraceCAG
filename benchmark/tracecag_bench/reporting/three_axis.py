"""Cost, speed and accuracy of every arm in one table, from a run's own observations.

The goal of TRACE-CAG is three numbers together (CLAUDE.md section 0), so a report that shows F1
alone is incomplete. This module reads what a run already stores and says, per arm and per paired
comparison, what each axis is -- and which axes it can NOT state, rather than printing a zero.

Cost   tokens per question over every provider call the question made (`llm_usage`, written by the
       usage ledger in qa_generation.py). Rows without a ledger fall back to the recorded last-call
       total and are labelled so: that figure leaves out the IRCoT call and any re-asked call.
Speed  `http_ms`: time inside the provider's HTTP calls, which excludes our own throttle waits.
       `wall_ms`: the observation's latency, which includes them; it is a latency only when the arm
       ran one question at a time, and is flagged otherwise.
Accuracy  F1 and EM with the benchmark's own scorer.
"""
from __future__ import annotations

import gzip
import json
import random
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..metrics.text import exact_match, token_f1
from .paired import CI_METHOD, MAX_ERROR_RATE, RESAMPLES, SEED, _bootstrap, comparison_pairs, keyed, p_text

MEASURED, RECORDED, ESTIMATED, MISSING = "measured", "recorded_last_call", "estimated", "missing"


def _usage(obs: Mapping[str, Any]) -> Mapping[str, Any] | None:
    return obs.get("llm_usage") or (obs.get("retrieval_meta") or {}).get("llm_usage")


def question_cost(obs: Mapping[str, Any]) -> dict[str, Any]:
    """tokens / calls / provider time for one observation and how trustworthy they are."""
    usage = _usage(obs)
    if usage:
        return {"tokens": float(usage["total_tokens"]), "calls": int(usage["calls"]), "http_ms": float(usage["http_ms"]), "source": MEASURED}
    if obs.get("cache_hit"):  # served from cache: no provider call was made, so zero is a measurement
        return {"tokens": 0.0, "calls": 0, "http_ms": 0.0, "source": MEASURED}
    if obs.get("total_tokens"):
        # `usage_source == "estimated"` is a character count, not a provider figure (extractive runs, or no usage field).
        source = ESTIMATED if obs.get("usage_source") == "estimated" else RECORDED
        return {"tokens": float(obs["total_tokens"]), "calls": None, "http_ms": None, "source": source}
    return {"tokens": None, "calls": None, "http_ms": None, "source": MISSING}


def _percentile(values: Sequence[float], q: float) -> float:
    xs = sorted(values)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


def _mean_ci(values: Sequence[float]) -> dict[str, float]:
    """Mean with a percentile-bootstrap 95% interval (same resamples and seed as the paired tests)."""
    n = len(values)
    if n == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    rng = random.Random(SEED)
    draws = sorted(sum(rng.choices(values, k=n)) / n for _ in range(RESAMPLES))
    return {"mean": sum(values) / n, "ci_low": draws[int(0.025 * RESAMPLES)], "ci_high": draws[int(0.975 * RESAMPLES) - 1]}


def _source(costs: Sequence[Mapping[str, Any]]) -> str:
    kinds = {c["source"] for c in costs}
    return next((k for k in (MEASURED, RECORDED, ESTIMATED, MISSING) if kinds == {k}), "mixed")


def arm_summary(rows: Sequence[Mapping[str, Any]], *, concurrency: int | None, scorers: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """One arm: accuracy, cost, speed and cache behaviour over its cold, answered rows.

    `scorers` (name -> row score or None) replaces F1/EM for arms that have no gold answer string: the tutor's two metrics.
    """
    cold = [r for r in rows if not r.get("is_warm")]
    ok = [r for r in cold if not r.get("error")]
    golds = lambda r: tuple(str(g) for g in (r.get("gold_answers") or ()))  # noqa: E731
    out: dict[str, Any] = {"n": len(cold), "errors": len(cold) - len(ok), "error_rate": (len(cold) - len(ok)) / len(cold) if cold else 0.0}
    out["valid"] = out["error_rate"] <= MAX_ERROR_RATE
    f1 = [] if scorers else [token_f1(str(r.get("answer") or ""), golds(r)) for r in ok]
    em = [] if scorers else [exact_match(str(r.get("answer") or ""), golds(r)) for r in ok]
    # Unanswered rows count as zero here, as in the run summaries: dropping them would reward failing.
    if scorers:
        out["scores"] = {name: _mean_ci([v for v in (fn(r) for r in ok) if v is not None]) for name, fn in scorers.items()}
    else:
        out["f1"] = _mean_ci(f1 + [0.0] * out["errors"])
        out["em"] = sum(em) / len(cold) if cold else 0.0
    costs = [question_cost(r) for r in ok]
    have = [c for c in costs if c["tokens"] is not None]
    out["cost_source"] = _source(costs) if costs else MISSING
    if have:
        out["tokens_per_question"] = _mean_ci([c["tokens"] for c in have])
    calls = [c["calls"] for c in have if c["calls"] is not None]
    out["calls_per_question"] = sum(calls) / len(calls) if calls else None
    http = [c["http_ms"] for c in have if c["http_ms"] is not None and c["source"] == MEASURED and c["tokens"]]
    if http:
        out["provider_ms"] = {"mean": sum(http) / len(http), "p50": _percentile(http, 0.5), "p95": _percentile(http, 0.95)}
    wall = [float(r["latency_ms"]) for r in ok if r.get("latency_ms")]
    if wall:
        out["wall_ms"] = {"p50": _percentile(wall, 0.5), "p95": _percentile(wall, 0.95), "is_latency": concurrency == 1}
    out["concurrency"] = concurrency
    warm = [r for r in rows if r.get("is_warm") and not r.get("error")]
    if warm:
        out["warm_hit_rate"] = sum(bool(r.get("cache_hit")) for r in warm) / len(warm)
    return out


def _per_question(rows: Sequence[Mapping[str, Any]], scorers: Mapping[str, Any] | None = None) -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for key, r in keyed(rows):
        if r.get("error") or r.get("is_warm"):
            continue
        golds = tuple(str(g) for g in (r.get("gold_answers") or ()))
        cost = question_cost(r)
        accuracy = {name: fn(r) for name, fn in scorers.items()} if scorers else {"f1": token_f1(str(r.get("answer") or ""), golds)}
        out.setdefault(r["mode"], {}).setdefault(key, {
            **accuracy, "tokens": cost["tokens"] if cost["source"] == MEASURED else None,
            "http_ms": cost["http_ms"] if cost["source"] == MEASURED and cost["tokens"] else None,
        })
    return out


def paired_axes(rows: Sequence[Mapping[str, Any]], fairness: Mapping[str, Any], scorers: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """`to - from` on every axis for each declared comparison; a negative cost delta means `to` is cheaper."""
    per_q = _per_question(rows, scorers)
    result = []
    for frm, to, varying, attributable in comparison_pairs(fairness, list(per_q)):
        ids = sorted(set(per_q.get(frm, {})) & set(per_q.get(to, {})))
        if len(ids) < 2:
            continue
        row: dict[str, Any] = {
            "comparison_id": f"{to}__minus__{frm}", "from": frm, "to": to, "n": len(ids),
            "attributable": attributable, "varying": {k: list(v) for k, v in varying.items()}, "ci_method": CI_METHOD,
        }
        for axis in (*(scorers or ("f1",)), "tokens", "http_ms"):
            both = [i for i in ids if per_q[frm][i][axis] is not None and per_q[to][i][axis] is not None]
            if len(both) < 2:
                row[axis] = None  # not measured for one of the arms: say so, do not print a zero
                continue
            mean, lo, hi, p = _bootstrap([per_q[to][i][axis] - per_q[frm][i][axis] for i in both])
            row[axis] = {"mean_delta": mean, "ci_low": lo, "ci_high": hi, "p_value": p, "n": len(both)}
            if axis == "tokens":
                base = sum(per_q[frm][i]["tokens"] for i in both) / len(both)
                row[axis]["ratio"] = (sum(per_q[to][i]["tokens"] for i in both) / len(both)) / base if base else None
        result.append(row)
    return result


def three_axis_table(
    observations: Sequence[Mapping[str, Any]], fairness: Mapping[str, Any], concurrency: Mapping[str, int] | int | None = None,
    offline: Mapping[str, Mapping[str, Any]] | None = None, scorers: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    by_mode: dict[str, list[Mapping[str, Any]]] = {}
    for r in observations:
        by_mode.setdefault(r["mode"], []).append(r)
    conc = lambda m: concurrency.get(m) if isinstance(concurrency, Mapping) else concurrency  # noqa: E731
    arms = {m: arm_summary(rs, concurrency=conc(m), scorers=scorers) for m, rs in by_mode.items()}
    notes = []
    if any(a["cost_source"] != MEASURED for a in arms.values()):
        notes.append("cost: arms not marked `measured` have no per-call ledger; their token figure is the last call only, an estimate, or missing, and cannot be compared with measured arms")
    if any(a.get("wall_ms") and not a["wall_ms"]["is_latency"] for a in arms.values()):
        notes.append("speed: wall_ms of an arm that ran several questions at once includes our throttle waits and is not a latency; use provider_ms or rerun with concurrency 1")
    if any(not a["valid"] for a in arms.values()):
        notes.append(f"validity: an arm with more than {MAX_ERROR_RATE:.0%} unanswered questions is not evidence")
    # One-time cost of building an index (HippoRAG's OpenIE): the per-question table cannot show it, and leaving it out
    # would make an arm that pays at indexing time look free.
    return {"arms": arms, "paired": paired_axes(observations, fairness, scorers), "notes": notes, "offline": dict(offline or {})}


def _f(x: Any, spec: str = ".3f", dash: str = "n/a") -> str:
    return dash if x is None or x != x else format(x, spec)


def render_markdown(table: Mapping[str, Any]) -> str:
    """The same table for the console, docs and the paper."""
    names = list(next((a["scores"] for a in table["arms"].values() if "scores" in a), {}))   # tutor arms: their own metrics instead of F1/EM
    acc = [f"{n} [95% CI]" for n in names] if names else ["F1 [95% CI]", "EM"]
    lines = [f"| arm | n | {' | '.join(acc)} | tokens/q | calls/q | cost | provider ms p50/p95 | wall ms p50 (latency?) |", "|---" * (len(acc) + 7) + "|"]
    for mode, a in table["arms"].items():
        tk = a.get("tokens_per_question")
        pm, wm = a.get("provider_ms"), a.get("wall_ms")
        ci = lambda d: f"{_f(d['mean'])} [{_f(d['ci_low'])}, {_f(d['ci_high'])}]"  # noqa: E731
        cells = [ci(a["scores"][n]) for n in names] if names else [ci(a["f1"]), _f(a["em"])]
        lines.append(
            f"| {mode}{'' if a['valid'] else ' (INVALID)'} | {a['n']} | {' | '.join(cells)} "
            f"| {_f(tk['mean'] if tk else None, '.0f')} | {_f(a['calls_per_question'], '.2f')} | {a['cost_source']} "
            f"| {(_f(pm['p50'], '.0f') + ' / ' + _f(pm['p95'], '.0f')) if pm else 'n/a'} "
            f"| {(_f(wm['p50'], '.0f') + (' yes' if wm['is_latency'] else ' no')) if wm else 'n/a'} |"
        )
    if table["paired"]:
        axes = names or ["f1"]
        lines += ["", f"| comparison (to − from) | n | {' | '.join('Δ' + n.upper() if n == 'f1' else 'Δ' + n for n in axes)} [95% CI] | Δtokens/q [95% CI] (ratio) | Δprovider ms [95% CI] |", "|---" * (len(axes) + 4) + "|"]
        for r in table["paired"]:
            def cell(axis: str, spec: str) -> str:
                d = r[axis]
                return "n/a" if d is None else f"{d['mean_delta']:+{spec}} [{d['ci_low']:+{spec}}, {d['ci_high']:+{spec}}]"
            ratio = f" ({r['tokens']['ratio']:.2f}×)" if r["tokens"] and r["tokens"].get("ratio") else ""
            tag = "" if r["attributable"] else " [NOT attributable]"
            acc_cells = " | ".join(f"{cell(n, '.3f')} {p_text(r[n]['p_value']) if r[n] else ''}" for n in axes)
            lines.append(f"| {r['to']} − {r['from']}{tag} | {r['n']} | {acc_cells} | {cell('tokens', '.0f')}{ratio} | {cell('http_ms', '.0f')} |")
    for arm, u in (table.get("offline") or {}).items():
        lines.append(f"\nOne-time cost of building the {arm} index: {u['total_tokens']:,} tokens over {u['calls']:,} LLM calls ({u.get('failed', 0)} failed).")
    lines += [""] + [f"- {n}" for n in table["notes"]]
    return "\n".join(lines)


def load_report(path: Path) -> dict[str, Any]:
    return json.loads((gzip.open if str(path).endswith(".gz") else open)(path, "rt").read())


def _with_declared_comparisons(fairness: Mapping[str, Any], modes: Sequence[str]) -> Mapping[str, Any]:
    """Add the comparisons whose two arms sit in different merged reports.

    A report only knows the parents it ran, so an arm run apart from its `compare_to` (`tutor_kg_dense` is its own unit and
    compares with `tutor_kg_on`) leaves its parent in `parents_not_in_run` and no comparison. Once both ends are in the merge
    the catalog's declaration is the truth; without this the pair fell back to "baseline, NOT attributable".
    """
    from ..catalog import MODES, fairness_report

    have = {c["to"] for c in fairness.get("comparisons", [])}
    extra = []
    for m in modes:
        spec = MODES.get(m)
        if spec and spec.compare_to and m not in have and spec.compare_to in modes and spec.compare_to in MODES:
            extra += fairness_report([MODES[spec.compare_to], spec])["comparisons"]
    if not extra:
        return fairness
    comparisons = [*fairness.get("comparisons", []), *extra]
    still_missing = [m for m in fairness.get("parents_not_in_run", []) if m not in {c["to"] for c in extra}]
    return {**fairness, "comparisons": comparisons, "parents_not_in_run": still_missing,
            "all_attributable": all(c["attributable"] for c in comparisons) and not still_missing}


def merge_reports(reports: Sequence[Mapping[str, Any]], common: bool = False) -> tuple[list[Mapping[str, Any]], dict[str, int | None], Mapping[str, Any]]:
    """Rows, per-arm concurrency and fairness of several reports (for example a public-qa run plus a baseline run).

    The same (arm, question) in two reports is counted once, the first report winning, so a baseline report that
    carries a copy of an arm from another run does not double its rows. With `common=True` every arm is cut to the
    questions all arms answered (samples are nested, 200 inside 500): arms of different n are otherwise tabled and
    plotted side by side as if they were scored on the same questions.
    """
    rows: list[Mapping[str, Any]] = []
    owner: list[tuple[str, Any]] = []
    seen: set[tuple[Any, Any, Any]] = set()
    conc: dict[str, int | None] = {}
    fairness: Mapping[str, Any] = {}
    for rep in reports:
        for qkey, r in keyed(rep["observations"]):
            key = (r["mode"], qkey, bool(r.get("is_warm")))
            if key not in seen:
                seen.add(key)
                rows.append(r)
                owner.append((r["mode"], qkey))
                value = rep.get("sample_concurrency")
                conc.setdefault(r["mode"], value.get(r["mode"]) if isinstance(value, Mapping) else rep.get("concurrency"))
        fairness = fairness or rep.get("fairness") or {}
    if common and rows:
        per_mode: dict[str, set] = {}
        for mode, qkey in owner:
            per_mode.setdefault(mode, set()).add(qkey)
        shared = set.intersection(*per_mode.values())
        rows = [r for r, (_, qkey) in zip(rows, owner) if qkey in shared]
    if not fairness.get("baseline") and not fairness.get("comparisons"):
        fairness = {"baseline": next(iter(dict.fromkeys(r["mode"] for r in rows)), None), "comparisons": []}
    fairness = _with_declared_comparisons(fairness, list(dict.fromkeys(r["mode"] for r in rows)))
    return rows, conc, fairness


def main(argv: Sequence[str] | None = None) -> int:
    """`python -m benchmark.tracecag_bench.reporting.three_axis <report.json[.gz]> [more reports]` prints the table for saved reports."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print(main.__doc__)
        return 2
    rows, conc, fairness = merge_reports([load_report(Path(a)) for a in args])
    scorers = None
    if any(((r.get("retrieval_meta") or {}).get("tutor_scores")) for r in rows):   # tutor reports: no gold answer string to score F1 against
        from .tutor import tutor_scorers

        scorers = tutor_scorers()
    print(render_markdown(three_axis_table(rows, fairness, conc, scorers=scorers)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
