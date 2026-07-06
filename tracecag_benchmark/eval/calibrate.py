"""Calibrate TRACE-CAG thresholds on calibration set.

Objective (Eq. calibration):
  τ* = argmax_{τ ∈ T} AdmissibleRecall(τ)
  s.t. UnsafeAcceptance(τ) ≤ ε

Usage:
  python -m eval.calibrate --method full_tracecag --epsilon 0.01
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

import yaml
import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from eval.metrics import compute_metrics
from eval.run_benchmark import run_on_clusters


def calibrate(
    results_fn: Callable,
    cal_clusters: List[dict],
    epsilon: float = 0.01,
) -> Dict:
    best: Optional[Dict] = None

    for tau_reuse in np.arange(0.05, 0.51, 0.05):
        for tau_patch in np.arange(float(tau_reuse), 0.91, 0.05):
            results = results_fn(
                cal_clusters,
                tau_reuse=float(tau_reuse),
                tau_patch=float(tau_patch),
            )
            m = compute_metrics(results)
            unsafe_accept = m["unsafe_acceptance_rate"]
            adm_recall = m["admissible_recall"]

            if unsafe_accept <= epsilon:
                if best is None or adm_recall > best["admissible_recall"]:
                    best = {
                        "tau_reuse": float(tau_reuse),
                        "tau_patch": float(tau_patch),
                        "unsafe_acceptance_rate": unsafe_accept,
                        "admissible_recall": adm_recall,
                        "fallback_rate": m["fallback_rate"],
                        "epsilon": epsilon,
                    }

    if best is None:
        print(
            f"[WARNING] No threshold satisfies epsilon={epsilon}. Returning safe mode.",
            file=sys.stderr,
        )
        return {
            "tau_reuse": 0.0,
            "tau_patch": 0.0,
            "safe_mode": True,
            "reason": "no_threshold_satisfies_epsilon",
            "epsilon": epsilon,
        }

    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default="full_tracecag")
    parser.add_argument("--cal", default=str(ROOT / "data/driftbench/clusters_cal.jsonl"))
    parser.add_argument("--epsilon", type=float, default=0.01)
    parser.add_argument("--out", default=str(ROOT / "configs/thresholds.yaml"))
    args = parser.parse_args()

    cal_path = Path(args.cal)
    if not cal_path.exists():
        print(f"[ERROR] {cal_path} not found. Run eval.build_driftbench first.", file=sys.stderr)
        sys.exit(1)

    cal_clusters = []
    with open(cal_path) as f:
        for line in f:
            line = line.strip()
            if line:
                cal_clusters.append(json.loads(line))

    print(f"Calibrating {args.method} on {len(cal_clusters)} clusters (epsilon={args.epsilon})")

    def results_fn(clusters, tau_reuse, tau_patch):
        return run_on_clusters(clusters, method=args.method, tau_reuse=tau_reuse, tau_patch=tau_patch)

    best = calibrate(results_fn, cal_clusters, epsilon=args.epsilon)
    print(f"Best thresholds: {best}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        yaml.dump({args.method: best}, f, default_flow_style=False)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
