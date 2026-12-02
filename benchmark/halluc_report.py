"""Docs/TRACE_CAG.md 5.7.11: hallucination of the tutor, graph off vs on. Offline, 0 tokens.

H1 = marker_any on clean sentences, H2 = quote_fabrication (clean sentences + the 500 error sentences already answered).
Holm m = 2 over {H1, H2 pooled}; verdict rule fixed in 5.7.11 before any number was computed.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmark"))
sys.path.insert(0, str(ROOT.parent))

from tracecag_bench.metrics.safety import wilson_interval  # noqa: E402
from tracecag_bench.reporting.paired import _bootstrap, keyed  # noqa: E402

OFF, ON = "tutor_kg_off", "tutor_kg_on"


def _sentences(dataset: str) -> dict[str, dict]:
    from tracecag_bench.catalog import get_dataset
    from tracecag_bench.datasets.wi_locness import load_wi_locness

    return {r["id"]: r for r in load_wi_locness(get_dataset(dataset).path, None)}


def per_sentence(path: Path, metric: str, rows: dict[str, dict] | None = None) -> dict[str, dict[str, float]]:
    """mode -> {sentence key: metric}; error rows and rows the metric declines (None) are not pairs.

    A report written before `quote_fabrication` existed lacks it in `tutor_scores`; with `rows` it is recomputed from the stored
    answer and the sentence (same function the tutor run uses), the definition is unchanged."""
    from tracecag_bench.metrics.tutor import quote_fabrication

    rep = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, float]] = {}
    for key, o in keyed(rep["observations"]):
        if o.get("error") or o.get("is_warm"):
            continue
        scores = (o.get("retrieval_meta") or {}).get("tutor_scores") or {}
        if metric == "quote_fabrication" and metric not in scores and rows is not None and o.get("sample_id") in rows:
            v = quote_fabrication(o.get("answer") or "", rows[o["sample_id"]])
        else:
            v = scores.get(metric)
        if v is not None:
            out.setdefault(o["mode"], {})[key] = float(v)
    return out


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def paired(off: dict[str, float], on: dict[str, float]) -> dict[str, Any]:
    ids = sorted(set(off) & set(on))
    if len(ids) < 2:
        return {"n": len(ids)}
    diffs = [on[i] - off[i] for i in ids]
    mean, lo, hi, p = _bootstrap(diffs)
    b = sum(1 for i in ids if on[i] and not off[i])      # only the graph arm
    c = sum(1 for i in ids if off[i] and not on[i])      # only the plain arm
    k_off, k_on = sum(off[i] for i in ids), sum(on[i] for i in ids)
    return {"n": len(ids), "off": [int(k_off), len(ids), wilson_interval(int(k_off), len(ids))],
            "on": [int(k_on), len(ids), wilson_interval(int(k_on), len(ids))],
            "delta": mean, "ci": [lo, hi], "p_bootstrap": p, "only_on": b, "only_off": c, "p_mcnemar": mcnemar_exact(b, c)}


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


def verdict(row: dict[str, Any], p_holm: float) -> str:
    if row.get("n", 0) < 2:
        return "no data"
    lo, hi = row["ci"]
    if p_holm < 0.05 and hi < 0:
        return "graph lowers it"
    if p_holm < 0.05 and lo > 0:
        return "graph raises it"
    return f"not detected at n={row['n']}, CI [{lo:+.3f}, {hi:+.3f}]"


def build(clean: Path, errors: tuple[Path, Path] | None) -> dict[str, Any]:
    c1 = per_sentence(clean, "marker_any")
    c2 = per_sentence(clean, "quote_fabrication")
    h1 = paired(c1.get(OFF, {}), c1.get(ON, {}))
    h2_clean = paired(c2.get(OFF, {}), c2.get(ON, {}))
    off2, on2 = dict(c2.get(OFF, {})), dict(c2.get(ON, {}))
    if errors:
        rows = _sentences("wi_locness_dev_errors")
        e_off = per_sentence(errors[0], "quote_fabrication", rows).get(OFF, {})
        e_on = per_sentence(errors[1], "quote_fabrication", rows).get(ON, {})
        off2.update({f"err:{k}": v for k, v in e_off.items()})
        on2.update({f"err:{k}": v for k, v in e_on.items()})
    h2 = paired(off2, on2)
    ps = [h1.get("p_mcnemar", 1.0), h2.get("p_mcnemar", 1.0)]
    ph = holm(ps)
    return {"protocol": "docs/TRACE_CAG.md 5.7.11", "evidence": "thăm dò, ngoài luận điểm chính",
            "H1_false_alarm_clean": {**h1, "p_holm": ph[0], "verdict": verdict(h1, ph[0])},
            "H2_quote_fabrication_clean": h2_clean,
            "H2_quote_fabrication_pooled": {**h2, "p_holm": ph[1], "verdict": verdict(h2, ph[1])},
            "holm_family": ["H1_false_alarm_clean", "H2_quote_fabrication_pooled"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", type=Path, default=ROOT / "reports/campaign/reports/kg-halluc-clean-n500.json")
    ap.add_argument("--errors-off", type=Path, default=ROOT / "reports/campaign/reports/kg-tutor-off-n500.json")
    ap.add_argument("--errors-on", type=Path, default=ROOT / "reports/campaign/reports/kg-tutor-on-n500.json")
    ap.add_argument("--no-errors", action="store_true")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    res = build(a.clean, None if a.no_errors else (a.errors_off, a.errors_on))
    text = json.dumps(res, ensure_ascii=False, indent=1, default=list)
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
