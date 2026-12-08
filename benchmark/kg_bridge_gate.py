"""Reads `kg-bridge-gate` (docs/TRACE_CAG.md 5.7.8) off the diagnosis-only report; 0 tokens.

    python -m benchmark.kg_bridge_gate --report reports/campaign/reports/kg-diag-bridge-dev.json

The gate itself is computed by `reporting/diag_bridge.py:evaluate_gate` when the report is written; this only decides whether the
report may be trusted to open the tutor units: the run validated, the gate was evaluated, and it is a full run (>= 500 valid pairs,
not a probe). It prints one `KG_BRIDGE_GATE {...}` line for the campaign and exits 0 for pass AND for a failed gate (a failed gate is
a result, not a crash); an unreadable report exits 2.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping


def verdict_of(report: Mapping[str, Any]) -> dict[str, Any]:
    gate = report.get("bridge_gate") or {}
    validation = report.get("run_validation") or {}
    if validation.get("passed") is not True:
        return {"passed": False, "selected": None, "reason": "the diagnosis run did not validate: " + "; ".join((validation.get("violations") or ["no run_validation"])[:2])}
    if not gate.get("evaluated"):
        return {"passed": False, "selected": None, "reason": f"gate not evaluated: {gate.get('reason')}"}
    if gate.get("probe") or not str(gate.get("evidence")) == "report":
        return {"passed": False, "selected": gate.get("selected"), "reason": f"not a full run ({gate.get('evidence')}): a probe or fewer than 500 valid pairs never opens the tutor units"}
    selected = gate.get("selected")
    if selected is None:
        return {"passed": False, "selected": None, "reason": "kg-bridge-gate: the bridge does not work (5.7.8: no threshold is loosened)"}
    return {"passed": True, "selected": selected, "reason": f"kg-bridge-gate selected `{selected}`"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--report", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        report = json.loads(args.report.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"kg_bridge_gate: cannot read {args.report}: {exc}", file=sys.stderr)
        return 2
    verdict = verdict_of(report)
    print("KG_BRIDGE_GATE " + json.dumps(verdict, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
