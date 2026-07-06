"""
tune_tracecag_musique.py
========================
Parameter sweep for TRACE-CAG on MuSiQue following HippoRAG's tuning methodology.

Strategy
--------
HippoRAG tunes three parameter families on MuSiQue to maximise multi-hop F1:
  1. KG retrieval depth  (GRAPHCAG_KG_TOPK)
  2. Cache reuse gate    (GRAPHCAG_PCC_TAU_REUSE, GRAPHCAG_PCC_TAU_PATCH)
  3. Evidence budget     (GRAPHCAG_EVIDENCE_BUDGET_BASE, GRAPHCAG_EVIDENCE_BUDGET_MAX)
  4. Ranker blend        (GRAPHCAG_RANKER_BLEND)
  5. Extractive min-support (GRAPHCAG_BENCHMARK_EXTRACTIVE_CACHE_MIN_SUPPORT)

Each combination is run via the existing benchmark_public_qa.py CLI on a small
MuSiQue subset (default 30 samples for speed), using only the `tracecag_rapid`
mode to isolate TRACE-CAG behaviour.

Usage
-----
    cd /path/to/ai-service
    python model-development/scripts/tune_tracecag_musique.py [options]

    --n N                  Samples per config (default: 30)
    --seed SEED            Random seed for sample selection (default: 42)
    --out DIR              Output directory for sweep results
    --top-k INTS           Comma-separated KG top-k values (default: 5,8,12)
    --tau-reuse FLOATS     Comma-separated τ₀ values (default: 0.20,0.25,0.35)
    --tau-patch FLOATS     Comma-separated τ₁ values (default: 0.45,0.55,0.65)
    --evidence-base INTS   Comma-separated evidence budget base (default: 4,5,7)
    --ranker-blend FLOATS  Comma-separated ranker blend values (default: 0.35,0.42,0.55)
    --min-support FLOATS   Comma-separated extractive cache min-support (default: 0.70,0.76,0.85)
    --quick                Fast mode: only vary top-k and tau-reuse (fewer combos)
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# ── paths ──────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]          # ai-service/
MODEL_DEV = REPO_ROOT / "model-development"
BENCHMARK_SCRIPT = MODEL_DEV / "benchmark" / "benchmark_public_qa.py"
PYTHON = REPO_ROOT / "venv" / "bin" / "python"

# ── default search grid ────────────────────────────────────────────────────
DEFAULT_TOP_K = [5, 8, 12]
DEFAULT_TAU_REUSE = [0.20, 0.25, 0.35]
DEFAULT_TAU_PATCH = [0.45, 0.55, 0.65]
DEFAULT_EVIDENCE_BASE = [4, 5, 7]
DEFAULT_RANKER_BLEND = [0.35, 0.42, 0.55]
DEFAULT_MIN_SUPPORT = [0.70, 0.76, 0.85]

# Quick mode: only two most-impactful knobs
QUICK_TOP_K = [5, 8, 12]
QUICK_TAU_REUSE = [0.20, 0.25, 0.35]
QUICK_TAU_PATCH = [0.55]
QUICK_EVIDENCE_BASE = [5]
QUICK_RANKER_BLEND = [0.42]
QUICK_MIN_SUPPORT = [0.76]


def _parse_csv_floats(s: str) -> list[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def _parse_csv_ints(s: str) -> list[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _build_env(
    top_k: int,
    tau_reuse: float,
    tau_patch: float,
    evidence_base: int,
    ranker_blend: float,
    min_support: float,
) -> dict[str, str]:
    """Build environment overrides for this config."""
    env = os.environ.copy()
    env["GRAPHCAG_KG_TOPK"] = str(top_k)
    env["GRAPHCAG_PCC_TAU_REUSE"] = str(tau_reuse)
    env["GRAPHCAG_PCC_TAU_PATCH"] = str(tau_patch)
    env["GRAPHCAG_EVIDENCE_BUDGET_BASE"] = str(evidence_base)
    env["GRAPHCAG_EVIDENCE_BUDGET_MAX"] = str(max(evidence_base + 2, evidence_base + evidence_base // 2))
    env["GRAPHCAG_RANKER_BLEND"] = str(ranker_blend)
    env["GRAPHCAG_BENCHMARK_EXTRACTIVE_CACHE_MIN_SUPPORT"] = str(min_support)
    return env


def _run_one(
    config_id: int,
    total: int,
    cfg: dict,
    n: int,
    seed: int,
    report_path: Path,
) -> dict | None:
    """Run benchmark for a single parameter config. Returns parsed result dict."""
    env = _build_env(**{k: cfg[k] for k in [
        "top_k", "tau_reuse", "tau_patch", "evidence_base", "ranker_blend", "min_support"
    ]})

    cmd = [
        str(PYTHON),
        str(BENCHMARK_SCRIPT),
        "--dataset-preset", "musique",
        "--n", str(n),
        "--seed", str(seed),
        "--modes", "tracecag_rapid",
        "--report-json", str(report_path),
    ]

    print(
        f"\n[{config_id:>3}/{total}] top_k={cfg['top_k']}  τ₀={cfg['tau_reuse']:.2f}"
        f"  τ₁={cfg['tau_patch']:.2f}  ev_base={cfg['evidence_base']}"
        f"  blend={cfg['ranker_blend']:.2f}  min_sup={cfg['min_support']:.2f}",
        flush=True,
    )

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    elapsed = time.perf_counter() - t0

    if proc.returncode != 0:
        print(f"  ✗ FAILED (rc={proc.returncode}) — skipping", flush=True)
        # Print last 5 lines of stderr for diagnosis
        stderr_tail = "\n".join(proc.stderr.strip().splitlines()[-5:])
        if stderr_tail:
            print(f"  stderr: {stderr_tail}", flush=True)
        return None

    # Parse report JSON
    if not report_path.exists():
        print("  ✗ report JSON not written — skipping", flush=True)
        return None

    try:
        report = json.loads(report_path.read_text())
    except Exception as exc:
        print(f"  ✗ could not parse report: {exc}", flush=True)
        return None

    # Extract tracecag_rapid F1 from comparison section
    f1 = _extract_f1(report)
    em = _extract_em(report)
    print(f"  F1={f1:.4f}  EM={em:.4f}  elapsed={elapsed:.0f}s", flush=True)

    return {
        "config_id": config_id,
        "params": cfg,
        "f1": f1,
        "em": em,
        "elapsed_s": round(elapsed, 1),
        "report": report,
    }


def _extract_f1(report: dict) -> float:
    """Extract tracecag_rapid token_f1 from benchmark report summaries."""
    # Primary: summaries["tracecag_rapid"]["token_f1"]
    summaries = report.get("summaries", {})
    for key in ("tracecag_rapid", "graph"):
        if key in summaries:
            s = summaries[key]
            if isinstance(s, dict):
                return float(s.get("token_f1") or s.get("f1") or s.get("mean_f1") or 0.0)

    # Fallback: search any mode in summaries
    for key, s in summaries.items():
        if isinstance(s, dict) and ("token_f1" in s or "f1" in s):
            return float(s.get("token_f1") or s.get("f1") or 0.0)

    # Last resort: top-level
    return float(report.get("token_f1") or report.get("f1") or 0.0)


def _extract_em(report: dict) -> float:
    """Extract tracecag_rapid exact_match from benchmark report summaries."""
    summaries = report.get("summaries", {})
    for key in ("tracecag_rapid", "graph"):
        if key in summaries:
            s = summaries[key]
            if isinstance(s, dict):
                return float(s.get("exact_match") or s.get("em") or s.get("mean_em") or 0.0)
    for key, s in summaries.items():
        if isinstance(s, dict) and ("exact_match" in s or "em" in s):
            return float(s.get("exact_match") or s.get("em") or 0.0)
    return float(report.get("exact_match") or report.get("em") or 0.0)


def _print_leaderboard(results: list[dict], top_n: int = 10) -> None:
    sorted_r = sorted(results, key=lambda x: x["f1"], reverse=True)
    print(f"\n{'─'*80}")
    print(f"  TOP {min(top_n, len(sorted_r))} CONFIGS BY F1 (MuSiQue tracecag_rapid)")
    print(f"{'─'*80}")
    print(f"  {'#':>3}  {'F1':>6}  {'EM':>6}  top_k  τ₀     τ₁     ev_base  blend  min_sup")
    print(f"  {'─'*3}  {'─'*6}  {'─'*6}  {'─'*5}  {'─'*5}  {'─'*5}  {'─'*7}  {'─'*5}  {'─'*7}")
    for rank, r in enumerate(sorted_r[:top_n], 1):
        p = r["params"]
        print(
            f"  {rank:>3}  {r['f1']:>6.4f}  {r['em']:>6.4f}"
            f"  {p['top_k']:>5}  {p['tau_reuse']:>5.2f}  {p['tau_patch']:>5.2f}"
            f"  {p['evidence_base']:>7}  {p['ranker_blend']:>5.2f}  {p['min_support']:>7.2f}"
        )
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description="TRACE-CAG parameter sweep on MuSiQue")
    ap.add_argument("--n", type=int, default=30, help="Samples per config (default: 30)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    ap.add_argument("--out", type=Path,
                    default=MODEL_DEV / "reports" / "tune_musique",
                    help="Output directory for sweep results")
    ap.add_argument("--top-k", type=str, default=None,
                    help=f"Comma-sep KG top-k values (default: {DEFAULT_TOP_K})")
    ap.add_argument("--tau-reuse", type=str, default=None,
                    help=f"Comma-sep τ₀ values (default: {DEFAULT_TAU_REUSE})")
    ap.add_argument("--tau-patch", type=str, default=None,
                    help=f"Comma-sep τ₁ values (default: {DEFAULT_TAU_PATCH})")
    ap.add_argument("--evidence-base", type=str, default=None,
                    help=f"Comma-sep evidence budget base (default: {DEFAULT_EVIDENCE_BASE})")
    ap.add_argument("--ranker-blend", type=str, default=None,
                    help=f"Comma-sep ranker blend (default: {DEFAULT_RANKER_BLEND})")
    ap.add_argument("--min-support", type=str, default=None,
                    help=f"Comma-sep extractive min-support (default: {DEFAULT_MIN_SUPPORT})")
    ap.add_argument("--quick", action="store_true",
                    help="Quick mode: only top-k + tau-reuse axes (fewer combos)")
    args = ap.parse_args()

    if args.quick:
        top_k_grid = _parse_csv_ints(args.top_k) if args.top_k else QUICK_TOP_K
        tau_reuse_grid = _parse_csv_floats(args.tau_reuse) if args.tau_reuse else QUICK_TAU_REUSE
        tau_patch_grid = _parse_csv_floats(args.tau_patch) if args.tau_patch else QUICK_TAU_PATCH
        evidence_base_grid = _parse_csv_ints(args.evidence_base) if args.evidence_base else QUICK_EVIDENCE_BASE
        ranker_blend_grid = _parse_csv_floats(args.ranker_blend) if args.ranker_blend else QUICK_RANKER_BLEND
        min_support_grid = _parse_csv_floats(args.min_support) if args.min_support else QUICK_MIN_SUPPORT
    else:
        top_k_grid = _parse_csv_ints(args.top_k) if args.top_k else DEFAULT_TOP_K
        tau_reuse_grid = _parse_csv_floats(args.tau_reuse) if args.tau_reuse else DEFAULT_TAU_REUSE
        tau_patch_grid = _parse_csv_floats(args.tau_patch) if args.tau_patch else DEFAULT_TAU_PATCH
        evidence_base_grid = _parse_csv_ints(args.evidence_base) if args.evidence_base else DEFAULT_EVIDENCE_BASE
        ranker_blend_grid = _parse_csv_floats(args.ranker_blend) if args.ranker_blend else DEFAULT_RANKER_BLEND
        min_support_grid = _parse_csv_floats(args.min_support) if args.min_support else DEFAULT_MIN_SUPPORT

    grid = list(itertools.product(
        top_k_grid, tau_reuse_grid, tau_patch_grid,
        evidence_base_grid, ranker_blend_grid, min_support_grid,
    ))
    total = len(grid)

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    sweep_file = out_dir / f"sweep_{run_ts}.jsonl"
    best_file = out_dir / "best_params.json"

    print(f"\nTRACE-CAG MuSiQue Parameter Sweep")
    print(f"  configs   : {total}")
    print(f"  samples   : {args.n} / config  (seed={args.seed})")
    print(f"  mode      : {'quick' if args.quick else 'full'}")
    print(f"  output    : {out_dir}")
    print(f"  sweep log : {sweep_file}")

    if not BENCHMARK_SCRIPT.exists():
        sys.exit(f"Benchmark script not found: {BENCHMARK_SCRIPT}")
    if not PYTHON.exists():
        sys.exit(f"Python not found: {PYTHON}")

    results: list[dict] = []

    for idx, (top_k, tau_reuse, tau_patch, ev_base, blend, min_sup) in enumerate(grid, 1):
        cfg = {
            "top_k": top_k,
            "tau_reuse": tau_reuse,
            "tau_patch": tau_patch,
            "evidence_base": ev_base,
            "ranker_blend": blend,
            "min_support": min_sup,
        }
        report_path = out_dir / f"report_{idx:04d}.json"
        result = _run_one(idx, total, cfg, args.n, args.seed, report_path)
        if result is None:
            continue

        # Strip bulky report from JSONL (keep params + metrics only)
        row = {k: v for k, v in result.items() if k != "report"}
        with sweep_file.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        results.append(result)

    if not results:
        print("\nNo successful runs — nothing to report.")
        return

    _print_leaderboard(results)

    best = max(results, key=lambda x: x["f1"])
    best_summary = {
        "sweep_timestamp": run_ts,
        "n_configs_evaluated": len(results),
        "n_configs_total": total,
        "samples_per_config": args.n,
        "seed": args.seed,
        "best_f1": best["f1"],
        "best_em": best["em"],
        "best_params": best["params"],
        "env_vars": {
            "GRAPHCAG_KG_TOPK": str(best["params"]["top_k"]),
            "GRAPHCAG_PCC_TAU_REUSE": str(best["params"]["tau_reuse"]),
            "GRAPHCAG_PCC_TAU_PATCH": str(best["params"]["tau_patch"]),
            "GRAPHCAG_EVIDENCE_BUDGET_BASE": str(best["params"]["evidence_base"]),
            "GRAPHCAG_EVIDENCE_BUDGET_MAX": str(
                max(best["params"]["evidence_base"] + 2,
                    best["params"]["evidence_base"] + best["params"]["evidence_base"] // 2)
            ),
            "GRAPHCAG_RANKER_BLEND": str(best["params"]["ranker_blend"]),
            "GRAPHCAG_BENCHMARK_EXTRACTIVE_CACHE_MIN_SUPPORT": str(best["params"]["min_support"]),
        },
    }
    best_file.write_text(json.dumps(best_summary, indent=2))
    print(f"Best config saved → {best_file}")
    print(f"  F1={best['f1']:.4f}  EM={best['em']:.4f}")
    print(f"  env: {best_summary['env_vars']}")


if __name__ == "__main__":
    main()
