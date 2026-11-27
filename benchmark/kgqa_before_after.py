"""Before/after of the KG context fixes on the 5.7.12 questions; protocol: docs/TRACE_CAG.md 5.7.14. 0 tokens.

Usage:  python -m benchmark.kgqa_before_after BEFORE.json AFTER.json [--out FILE]

Both reports come from the same suite (`kgqa_halluc` or `kgqa_level`), the same questions, snapshot and stored diagnoses; they differ
in KG_CONTEXT_V2. Everything is paired by question id. The reading rule is the registered one (5.7.11): a difference is "up" or "down"
only when its Holm-adjusted p < 0.05 and its 95% bootstrap interval is wholly on one side of 0.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from benchmark.tracecag_bench.reporting.kgqa import HALLUC_PRIMARY, LEVEL_PRIMARY
from benchmark.tracecag_bench.reporting.paired import CI_METHOD, _bootstrap, _holm_correct


def _by_mode(report: Mapping[str, Any]) -> dict[str, dict[str, Mapping[str, Any]]]:
    out: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for o in report["observations"]:
        if not o.get("error") and not o.get("is_warm"):
            out[o["mode"]][str(o["sample_id"])] = o
    return out


def _score(o: Mapping[str, Any], metric: str) -> float | None:
    v = ((o.get("retrieval_meta") or {}).get("tutor_scores") or {}).get(metric)
    return None if v is None else float(v)


def _delta(a: Mapping[str, Mapping[str, Any]], b: Mapping[str, Mapping[str, Any]], metric: str) -> dict[str, Any] | None:
    """`b - a` of one metric over the questions both runs answered and the metric can score in both."""
    pairs = [(x, y) for i in sorted(set(a) & set(b)) if (x := _score(a[i], metric)) is not None and (y := _score(b[i], metric)) is not None]
    if len(pairs) < 2:
        return None
    diffs = [y - x for x, y in pairs]
    mean, lo, hi, p = _bootstrap(diffs)
    return {"metric": metric, "n": len(diffs), "mean_before": sum(x for x, _ in pairs) / len(pairs), "mean_after": sum(y for _, y in pairs) / len(pairs),
            "mean_delta": mean, "ci_low": lo, "ci_high": hi, "ci_method": CI_METHOD, "p_value": p,
            "wins": sum(d > 0 for d in diffs), "losses": sum(d < 0 for d in diffs)}


def _did(before: Mapping[str, Mapping[str, Any]], after: Mapping[str, Mapping[str, Any]], metric: str) -> dict[str, Any] | None:
    """(on - off) after minus (on - off) before, per question: how much the KG's own effect moved."""
    diffs = []
    for i in sorted(set(before["tutor_kg_on"]) & set(before["tutor_kg_off"]) & set(after["tutor_kg_on"]) & set(after["tutor_kg_off"])):
        v = [_score(m[i], metric) for m in (before["tutor_kg_on"], before["tutor_kg_off"], after["tutor_kg_on"], after["tutor_kg_off"])]
        if None not in v:
            diffs.append((v[2] - v[3]) - (v[0] - v[1]))
    if len(diffs) < 2:
        return None
    mean, lo, hi, p = _bootstrap(diffs)
    return {"metric": metric, "n": len(diffs), "mean_delta": mean, "ci_low": lo, "ci_high": hi, "p_value": p, "evidence": "descriptive, not in the Holm family"}


def _read(row: Mapping[str, Any]) -> str:
    if row["p_value_holm"] < 0.05 and row["ci_low"] > 0:
        return "up"
    if row["p_value_holm"] < 0.05 and row["ci_high"] < 0:
        return "down"
    return f"no effect detected at n={row['n']}, CI [{row['ci_low']:+.3f}, {row['ci_high']:+.3f}]"


def compare(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    b, a = _by_mode(before), _by_mode(after)
    suite = (after.get("kgqa") or {}).get("suite")
    if suite != (before.get("kgqa") or {}).get("suite"):
        raise ValueError(f"different suites: {(before.get('kgqa') or {}).get('suite')} vs {suite}")
    metrics = HALLUC_PRIMARY if suite == "kgqa_halluc" else LEVEL_PRIMARY
    rows = []
    for metric in metrics:
        r = _delta(b["tutor_kg_on"], a["tutor_kg_on"], metric)
        if r:
            rows.append({**r, "mode": "tutor_kg_on"})
    _holm_correct(rows)
    for r in rows:
        r["reading"] = _read(r)
    control = {}
    for metric in metrics:
        r = _delta(b["tutor_kg_off"], a["tutor_kg_off"], metric)
        if r:
            control[metric] = {k: r[k] for k in ("n", "mean_before", "mean_after", "mean_delta", "ci_low", "ci_high")}
    ids = sorted(set(b["tutor_kg_off"]) & set(a["tutor_kg_off"]))
    identical = {mode: (sum(b[mode][i]["answer"] == a[mode][i]["answer"] for i in sorted(set(b[mode]) & set(a[mode]))), len(set(b[mode]) & set(a[mode])))
                 for mode in ("tutor_kg_off", "tutor_kg_on")}
    return {"suite": suite, "before_snapshot": before["tutor"]["kg_snapshot"]["name"], "after_snapshot": after["tutor"]["kg_snapshot"]["name"],
            "before_flag": before["tutor"]["pins"].get("KG_CONTEXT_V2", "unset (before the flag)"), "after_flag": after["tutor"]["pins"].get("KG_CONTEXT_V2"),
            "kg_on_after_minus_before": rows, "kg_off_control": control,
            "identical_answers": {m: {"identical": x, "of": n} for m, (x, n) in identical.items()},
            "difference_in_differences": [d for d in (_did(b, a, m) for m in metrics) if d], "questions_paired": len(ids)}


def render(result: Mapping[str, Any]) -> str:
    lines = [f"{result['suite']}: KG_CONTEXT_V2 {result['before_flag']} -> {result['after_flag']}  (snapshot {result['before_snapshot']} / {result['after_snapshot']})"]
    for r in result["kg_on_after_minus_before"]:
        lines.append(f"  KG on, after - before  {r['metric']:18} {r['mean_before']:.3f} -> {r['mean_after']:.3f}  {r['mean_delta']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]  "
                     f"p_holm={r['p_value_holm']:.4f}  w/l {r['wins']}/{r['losses']}  n={r['n']}  => {r['reading']}")
    for m, x in result["identical_answers"].items():
        lines.append(f"  identical answers {m}: {x['identical']}/{x['of']}")
    for d in result["difference_in_differences"]:
        lines.append(f"  KG effect moved (on-off, after - before) {d['metric']:18} {d['mean_delta']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]  n={d['n']}  (descriptive)")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("before", type=Path)
    ap.add_argument("after", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    result = compare(json.loads(args.before.read_text(encoding="utf-8")), json.loads(args.after.read_text(encoding="utf-8")))
    print(render(result))
    if args.out:
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
