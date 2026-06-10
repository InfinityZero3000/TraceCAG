#!/usr/bin/env python3
"""Compatibility wrapper for the pre-refactor public QA benchmark CLI."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

from tracecag_bench.cli import run_args


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deprecated wrapper; use benchmark.py public-qa")
    parser.add_argument("--dataset-preset", default="hotpotqa")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--comparison-profile", default="public_cag_compare")
    parser.add_argument("--modes", nargs="+")
    parser.add_argument("--generation-policy", default="auto")
    parser.add_argument("--cache-repeats", type=int, default=2)
    parser.add_argument("--fresh-run", action="store_true")
    parser.add_argument("--report-json", type=Path)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    return argparse.Namespace(
        command="public-qa",
        dataset=args.dataset_preset,
        n=args.n,
        seed=args.seed,
        profile=args.comparison_profile,
        modes=args.modes,
        cache_repeats=args.cache_repeats,
        generation_policy=args.generation_policy,
        evidence_mode="candidate_pool",
        provider="groq",
        model="qwen/qwen3-32b",
        allow_fallback=False,
        allow_degraded_provider=False,
        allow_degraded_kg=False,
        report_json=args.report_json,
    )


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run_args(_parse_args())))
