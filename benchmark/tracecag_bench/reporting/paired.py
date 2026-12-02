"""Paired-bootstrap F1 deltas for the forest plot, computed from the run's own observations."""
from __future__ import annotations

import random
from typing import Any, Callable, Mapping, Sequence

from ..metrics.text import token_f1

RESAMPLES = 10_000
SEED = 42
CI_METHOD = f"paired_bootstrap_percentile_{RESAMPLES}"


def keyed(observations: Sequence[Mapping[str, Any]]):
    """(question key, observation): the sample id, made unique by occurrence within (mode, pass).

    query_clusters gives every paraphrase of a cluster the same sample id, so keying by sample id alone kept 8 of 32
    questions in every pairing and merge. Arms and passes run their samples in one order, so the k-th occurrence of an
    id is the same question in every arm and pass; ids that are already unique keep their plain form.
    """
    seen: dict[tuple, int] = {}
    for obs in observations:
        slot = (obs.get("mode"), bool(obs.get("is_warm")), obs.get("sample_id"))
        k = seen.get(slot, 0)
        seen[slot] = k + 1
        yield (obs.get("sample_id") if k == 0 else f"{obs.get('sample_id')}#{k}"), obs


def _f1(obs: Mapping[str, Any]) -> float:
    return token_f1(str(obs.get("answer") or ""), tuple(str(g) for g in (obs.get("gold_answers") or ())))


def _per_question(observations: Sequence[Mapping[str, Any]], score: Callable[[Mapping[str, Any]], float | None] = _f1) -> dict[str, dict[str, float]]:
    """mode -> {question key: score}; errored and warm-cache rows are not quality evidence, and a row the score declines (None) is no pair."""
    out: dict[str, dict[str, float]] = {}
    for key, obs in keyed(observations):
        if obs.get("error") or obs.get("is_warm"):
            continue
        value = score(obs)
        if value is not None:
            out.setdefault(obs["mode"], {}).setdefault(key, value)
    return out


def _bootstrap(diffs: list[float]) -> tuple[float, float, float, float]:
    rng = random.Random(SEED)
    n = len(diffs)
    draws = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(RESAMPLES))
    tail = min(sum(d <= 0 for d in draws), sum(d >= 0 for d in draws)) / RESAMPLES
    return (
        sum(diffs) / n,
        draws[int(0.025 * RESAMPLES)],
        draws[int(0.975 * RESAMPLES) - 1],
        min(1.0, 2 * tail),
    )


MAX_ERROR_RATE = 0.05


def _error_rates(observations: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """mode -> share of cold rows the provider failed to answer."""
    total: dict[str, int] = {}
    failed: dict[str, int] = {}
    for obs in observations:
        if obs.get("is_warm"):
            continue
        total[obs["mode"]] = total.get(obs["mode"], 0) + 1
        failed[obs["mode"]] = failed.get(obs["mode"], 0) + bool(obs.get("error"))
    return {mode: failed[mode] / total[mode] for mode in total}


def p_text(p: float) -> str:
    return f"p<{1 / RESAMPLES:g}" if p < 1 / RESAMPLES else f"p={p:.4f}"


def comparison_pairs(fairness: Mapping[str, Any], modes: Sequence[str]) -> list[tuple[str, str, Mapping[str, Any], bool]]:
    """(from, to, varying fields, attributable) for each declared comparison.

    An arm no declared comparison ends at is compared with the baseline and marked
    not attributable (its fields may differ in several ways), so the end-to-end gain
    of the full system over plain RAG is always reported, labelled for what it is.
    """
    pairs = [(c["from"], c["to"], c["varying"], c["attributable"]) for c in fairness.get("comparisons", [])]
    baseline, covered = fairness.get("baseline"), {to for _, to, _, _ in pairs}
    if baseline:
        pairs += [(baseline, m, {}, False) for m in modes if m != baseline and m not in covered]
    return pairs


def paired_deltas(observations: Sequence[Mapping[str, Any]], fairness: Mapping[str, Any],
                  score: Callable[[Mapping[str, Any]], float | None] = _f1, holm: bool = True) -> list[dict[str, Any]]:
    """`to - from` for each declared comparison; positive means `to` won. `score` defaults to token-F1 against the gold answers."""
    scores = _per_question(observations, score)
    errors = _error_rates(observations)
    pairs = comparison_pairs(fairness, list(scores))
    rows = []
    for frm, to, varying, attributable in pairs:
        ids = sorted(set(scores.get(frm, {})) & set(scores.get(to, {})))
        if len(ids) < 2:
            continue
        diffs = [scores[to][i] - scores[frm][i] for i in ids]
        mean, lo, hi, p = _bootstrap(diffs)
        wins, losses = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
        # A delta computed over the questions that happened to be answered says nothing about the
        # arm: the failures are not random (they cluster where the provider throttled).
        broken = max(errors.get(frm, 0.0), errors.get(to, 0.0)) > MAX_ERROR_RATE
        warn = f"  UNRELIABLE: {errors.get(frm, 0):.0%}/{errors.get(to, 0):.0%} unanswered" if broken else ""
        # One changed field names itself; otherwise the label must say which two arms these are.
        what = ", ".join(f"{k}: {a} → {b}" for k, (a, b) in varying.items()) if attributable else f"{to} − {frm}\n[NOT attributable]"
        rows.append({
            "comparison_id": f"{to}__minus__{frm}",
            "label": f"{what}\n{p_text(p)} · w/l {wins}/{losses} · n={len(ids)}{warn}",
            "availability": "ready", "mean_delta": mean, "ci_low": lo, "ci_high": hi,
            "ci_method": CI_METHOD, "p_value": p, "wins": wins, "losses": losses,
            "n": len(ids), "attributable": attributable, "error_rate_exceeded": broken,
        })
    if holm:
        _holm_correct(rows)
    return rows


def paired_metric_deltas(observations: Sequence[Mapping[str, Any]], fairness: Mapping[str, Any],
                         scorers: Mapping[str, Callable[[Mapping[str, Any]], float | None]]) -> list[dict[str, Any]]:
    """`paired_deltas` for several metrics; Holm runs inside each comparison across its metrics (5.7.3: m = 2), never across comparisons."""
    rows = [{**r, "metric": name, **dict(zip(("to", "from"), r["comparison_id"].split("__minus__")))}
            for name, fn in scorers.items() for r in paired_deltas(observations, fairness, fn, holm=False)]
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault(r["comparison_id"], []).append(r)
    for group in groups.values():
        _holm_correct(group)
    return rows


def _holm_correct(rows: list[dict[str, Any]], alpha: float = 0.05) -> None:
    """Attach Holm-adjusted p-values across the comparison family in this report."""
    ordered = sorted(enumerate(rows), key=lambda pair: pair[1]["p_value"])
    running = 0.0
    m = len(ordered)
    for rank, (original, row) in enumerate(ordered):
        adjusted = min(1.0, (m - rank) * float(row["p_value"]))
        running = max(running, adjusted)  # Holm adjusted values are monotone
        rows[original]["p_value_holm"] = running
        rows[original]["significant_holm_0_05"] = running < alpha
        rows[original]["multiple_testing"] = f"holm_family_{m}"


if __name__ == "__main__":
    # Arm b beats a on 40 of 50 questions, ties on the rest: must be significant and signed `to - from`.
    obs = [
        {"mode": m, "sample_id": f"q{i}", "answer": ans, "gold_answers": ["paris"]}
        for i in range(50)
        for m, ans in (("a", "rome"), ("b", "paris" if i < 40 else "rome"))
    ]
    fair = {"comparisons": [{"from": "a", "to": "b", "varying": {"ircot_corpus": ["False", "True"]}, "attributable": True}]}
    (row,) = paired_deltas(obs, fair)
    assert abs(row["mean_delta"] - 0.8) < 1e-9 and row["ci_low"] > 0 and row["p_value"] < 1 / RESAMPLES, row
    assert (row["wins"], row["losses"], row["n"]) == (40, 0, 50)
    # Swapping the arms must flip the sign, and identical arms must not look significant.
    (flip,) = paired_deltas(obs, {"comparisons": [{"from": "b", "to": "a", "varying": {}, "attributable": True}]})
    assert flip["mean_delta"] < 0 and flip["ci_high"] < 0
    same = [{**o, "answer": "rome"} for o in obs]
    (tie,) = paired_deltas(same, fair)
    assert tie["mean_delta"] == 0 and tie["p_value"] == 1.0
    # An arm with no declared parent still gets compared with the baseline, flagged not attributable.
    three = obs + [{**o, "mode": "c", "answer": "paris"} for o in obs if o["mode"] == "a"]
    rows3 = paired_deltas(three, {**fair, "baseline": "a"})
    assert [r["comparison_id"] for r in rows3] == ["b__minus__a", "c__minus__a"] and not rows3[1]["attributable"]
    assert "NOT attributable" in rows3[1]["label"]
    # Errored and warm rows are dropped, not scored as zero.
    assert paired_deltas([{**o, "error": "x"} for o in obs], fair) == []
    # An arm the provider mostly failed to answer is flagged in the label, not plotted as if sound.
    flaky = [{**o, "error": "no response"} if o["mode"] == "b" and int(o["sample_id"][1:]) % 3 else o for o in obs]
    (bad,) = paired_deltas(flaky, fair)
    assert bad["error_rate_exceeded"] and "unanswered" in bad["label"] and not row["error_rate_exceeded"]
    print("paired.py ok")
