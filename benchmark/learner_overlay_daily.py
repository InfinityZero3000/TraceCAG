#!/usr/bin/env python3
"""Daily learner-overlay benchmark: does LEARNER_STATE_MODE=read beat off, and where does it move the evidence?

One run = the registered r5-v1 ablation (ai-service/scripts/eval_learner_overlay_ablation.py, real Groq tokens,
blind A/B judge, pass = CI95 lower bound of win-rate(read) - win-rate(off) > -0.05) plus the parts that cost nothing:
where the overlay moves weak/mastered concept evidence, how often the struggling hint fires, and how many
prerequisite_of edges exist among the diagnosed concepts. Each run appends one line to a history file so the days
can be compared (same cohort, same seed: a change between days is code, model or provider drift).

Quota rules (model-development/CLAUDE.md §4): keys shared with production are removed, the token ceiling is
a hard stop, a daily-quota 429 stops cleanly and `--resume` continues on a later day. Never run it inside `timeout`.

  python benchmark/learner_overlay_daily.py --smoke     # 4 learners with the reorder control, proves keys and judge
  python benchmark/learner_overlay_daily.py             # dry run: retrieval + estimate, 0 tokens
  python benchmark/learner_overlay_daily.py --run       # r5-v2: 200 independent weak turns + reorder control
  python benchmark/learner_overlay_daily.py --run --protocol r5-v1   # the original 40 x 3 cohort (120 turns)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_ROOT = HERE.parent
AI_SERVICE = MODEL_ROOT.parent
DEFAULT_AI_ROOT = AI_SERVICE.parent.parent / "LexiLingo-wt" / "overlay-daily-bench" / "ai-service"
OUT_ROOT = MODEL_ROOT / "reports" / "benchmarks" / "daily" / "learner-overlay"
MODEL = "qwen/qwen3.8-27b"
KINDS = ("weak", "mastered", "unseen")  # turn t of a learner targets weak, mastered, unseen in rotation
ABSENT = 6  # rank given to a candidate that did not make the evidence budget (budget is 5)
MAX_ATTEMPTS = 4  # one invocation plus up to three resumes after a transient provider/network failure
TRANSIENT = re.compile(r"RemoteProtocolError|ServerDisconnected|ReadError|WriteError|ConnectError|ConnectTimeout|"
                       r"ReadTimeout|PoolTimeout|StreamReset")


def env_list(path: Path, *names: str) -> list[str]:
    found: list[str] = []
    if not path.exists():
        return found
    for line in path.read_text().splitlines():
        name, _, value = line.partition("=")
        if name.strip() in names:
            found += [k.strip() for k in value.strip().strip("\"'").split(",") if k.strip()]
    return list(dict.fromkeys(found))


def benchmark_keys(include_prod: bool = False) -> tuple[list[str], int]:
    """(keys to use, how many of them production also uses). Production's keys are left out unless asked for."""
    mine = env_list(AI_SERVICE / ".env", "GROQ_API_KEYS", "GROQ_API_KEY")
    prod = set(env_list(AI_SERVICE / ".env.production.secrets", "GROQ_API_KEYS"))
    return (mine if include_prod else [k for k in mine if k not in prod]), len(set(mine) & prod)


def probe(keys: list[str]) -> list[str]:
    """One 1-token call per key (about 20 tokens each); a key is alive on HTTP 200."""
    import httpx

    alive = []
    for key in keys:
        try:
            r = httpx.post("https://api.groq.com/openai/v1/chat/completions", timeout=30,
                           headers={"Authorization": f"Bearer {key}"},
                           json={"model": MODEL, "max_tokens": 1, "reasoning_effort": "none",
                                 "messages": [{"role": "user", "content": "ok"}]})
            if r.status_code == 200:
                alive.append(key)
        except httpx.HTTPError:
            pass
    return alive


def ci(diffs: list[float]) -> list[float] | None:
    if not diffs:
        return None
    sys.path.insert(0, str(AI_ROOT / "scripts"))
    sys.path.insert(0, str(AI_ROOT))
    from eval_concept_cards import paired_bootstrap_ci

    mean, lo, hi = paired_bootstrap_ci(diffs, rounds=10_000, seed=42)
    return [round(mean, 4), round(lo, 4), round(hi, 4)]


def rank(concept: str, order: list[str]) -> int:
    return order.index(concept) + 1 if concept in order else ABSENT


def analyse(rows: list[dict]) -> dict:
    """Objective, token-free effects of the overlay on the evidence, plus the judge split by turn kind."""
    per_kind: dict[str, dict] = {}
    weak_delta, mastered_delta = [], []
    included = {"off": 0, "read": 0}
    for row in rows:
        s, arms = row["sample"], row["arms"]
        kind = KINDS[int(row["id"].rsplit("-", 1)[-1]) % 3]
        cand = s["candidate_ids"]
        weak, mastered = cand[:2], cand[2:4]
        off, read = arms["off"]["evidence_order"], arms["read"]["evidence_order"]
        mean = lambda ids, order: sum(rank(c, order) for c in ids) / len(ids)
        weak_delta.append(mean(weak, read) - mean(weak, off))  # negative = weak concepts moved up
        mastered_delta.append(mean(mastered, read) - mean(mastered, off))  # positive = mastered moved down
        for arm, order in (("off", off), ("read", read)):
            included[arm] += sum(c in order for c in weak)
        bucket = per_kind.setdefault(kind, {"turns": 0, "hint_read": 0, "hint_off": 0, "judged": [], "set_differs": 0})
        bucket["turns"] += 1
        bucket["hint_read"] += bool(arms["read"]["struggling_hint_present"])
        bucket["hint_off"] += bool(arms["off"]["struggling_hint_present"])
        bucket["set_differs"] += set(off) != set(read)
        if row.get("status") == "done":
            bucket["judged"].append(1.0 if row["outcome"] == "on" else -1.0 if row["outcome"] == "off" else 0.0)
    kinds = {}
    for kind, b in per_kind.items():
        j = b["judged"]
        kinds[kind] = {"turns": b["turns"], "judged": len(j), "wins_read": j.count(1.0), "wins_off": j.count(-1.0),
                       "ties": j.count(0.0), "win_rate_read_minus_off_ci95": ci(j),
                       "struggling_hint_read": b["hint_read"], "struggling_hint_off": b["hint_off"],
                       "evidence_set_differs": b["set_differs"]}
    n = len(rows) * 2 or 1
    return {"weak_rank_delta_ci95": ci(weak_delta), "mastered_rank_delta_ci95": ci(mastered_delta),
            "weak_in_budget": {"off": included["off"] / n, "read": included["read"] / n}, "by_turn_kind": kinds}


def prerequisite_coverage() -> dict:
    """prerequisite_of edges in the checked-in KG files whose two ends are both diagnosable concepts."""
    sys.path.insert(0, str(AI_ROOT))
    from api.services.trace_cag.concept_cards import card_concepts

    closed, edges = set(card_concepts()), set()
    for file in sorted((AI_ROOT / "data" / "kg").glob("*.json")):
        data = json.loads(file.read_text())
        for e in data.get("edges", []) if isinstance(data, dict) else []:
            if e.get("relation") == "prerequisite_of":
                edges.add((e["from"], e["to"]))
    inside = sorted(e for e in edges if e[0] in closed and e[1] in closed)
    touching = {c for e in inside for c in e}
    return {"diagnosed_concepts": len(closed), "prerequisite_edges_in_files": len(edges),
            "edges_between_diagnosed_concepts": len(inside), "diagnosed_concepts_with_an_edge": len(touching),
            "note": "Admin-approved edges live in Postgres (kg_prerequisite_edges) and are not counted here."}


def spent_tokens(out_dir: Path) -> int:
    usage = out_dir / "results.usage.json"
    return sum(x["tokens"] for x in json.loads(usage.read_text())) if usage.exists() else 0


def transient_failure(log_text: str) -> bool:
    """A dropped connection, not a content or protocol error: the saved answers make a resume safe."""
    return bool(TRANSIENT.search(log_text))


def run_ablation(out_dir: Path, args, keys: list[str]) -> int:
    """One ablation invocation; a transient network failure resumes it (answers are saved after every call).

    A Python crash also exits 1, which is the registered "fail" code, so success needs the fresh report file.
    """
    results, log_path = out_dir / "results.jsonl", out_dir / "ablation.log"
    report_path = out_dir / "results.report.json"
    v2 = args.protocol == "r5-v2"
    env = {**os.environ, "GROQ_API_KEYS": ",".join(keys) or "dry-run", "GROQ_MODEL": MODEL,
           "GROQ_SLOT_TELEMETRY": "0", "PYTHONPATH": str(AI_ROOT)}
    env.pop("GROQ_API_KEY", None)
    code = 1
    for attempt in range(1, MAX_ATTEMPTS + 1):
        budget = args.max_tokens_total if attempt == 1 else args.ceiling - spent_tokens(out_dir)
        if attempt > 1 and budget < 50_000:
            print("token ceiling reached before the retry; stopping", flush=True)
            return code
        cmd = [sys.executable, "scripts/eval_learner_overlay_ablation.py", "--output", str(results),
               "--learners", str(4 if args.smoke and v2 else 1 if args.smoke else args.learners),
               "--protocol", args.protocol, "--max-tokens-total", str(budget)]
        if v2:
            cmd.append("--null-control")
        if args.run or args.smoke:
            cmd.append("--run")
        if results.exists():
            cmd.append("--resume")
        before = log_path.stat().st_size if log_path.exists() else 0
        with log_path.open("a") as log:
            code = subprocess.run(cmd, cwd=AI_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        if code in (0, 1, 2) and report_path.exists():
            return code
        text = log_path.read_bytes()[before:].decode(errors="replace")
        if attempt == MAX_ATTEMPTS or not transient_failure(text):
            return code
        wait = 30 * 2 ** (attempt - 1)
        print(f"transient network failure (exit {code}); resuming in {wait}s, attempt {attempt + 1}/{MAX_ATTEMPTS}",
              flush=True)
        time.sleep(wait)
    return code


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="store_true", help="spend tokens (default is a dry run)")
    p.add_argument("--smoke", action="store_true", help="1 learner x 3 turns, real tokens, separate output dir")
    p.add_argument("--protocol", choices=("r5-v1", "r5-v2"), default="r5-v2")
    p.add_argument("--learners", type=int, default=None, help="default 200 (r5-v2) or 40 (r5-v1)")
    p.add_argument("--max-tokens-total", type=int, default=None, help="default 1.3M (r5-v2) or 800k (r5-v1)")
    p.add_argument("--include-prod-keys", action="store_true",
                   help="also use the keys production shares (owner-approved 2026-12-11); default leaves them for live chat")
    p.add_argument("--ai-root", type=Path, default=DEFAULT_AI_ROOT)
    p.add_argument("--date", default=datetime.now(timezone.utc).strftime("%Y%m%d"))
    args = p.parse_args()
    global AI_ROOT
    AI_ROOT = args.ai_root.resolve()
    if not (AI_ROOT / "scripts" / "eval_learner_overlay_ablation.py").exists():
        sys.exit(f"ablation script not found under {AI_ROOT}; pass --ai-root of a checkout of origin/dev")

    v2 = args.protocol == "r5-v2"
    args.learners = args.learners or (200 if v2 else 40)
    args.max_tokens_total = args.max_tokens_total or (1_300_000 if v2 else 800_000)
    spending = args.run or args.smoke
    out_dir = OUT_ROOT / (args.date + ("" if v2 else "-v1") + ("-smoke" if args.smoke else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    keys, shared = benchmark_keys(args.include_prod_keys)
    alive = probe(keys) if spending else keys
    note = f"{shared} shared with production INCLUDED" if args.include_prod_keys else f"{shared} shared with production excluded"
    print(f"keys: {len(keys)} ({note}), alive={len(alive)}", flush=True)
    if spending and len(alive) < 4:
        sys.exit("fewer than 4 live benchmark keys: not starting (quota would run out mid-run)")

    args.ceiling = args.max_tokens_total
    prior = spent_tokens(out_dir)
    remaining = args.max_tokens_total - prior  # the ceiling is for the day's run, resumes included
    if spending and remaining < 50_000:
        sys.exit(f"token ceiling {args.max_tokens_total} already used ({prior}); raise --max-tokens-total to continue")
    args.max_tokens_total = remaining if spending else args.max_tokens_total
    started = time.time()
    report_path = out_dir / "results.report.json"
    # A report left by an earlier invocation must never stand in for this one (a rejected resume would reuse it).
    report_path.unlink(missing_ok=True)
    (out_dir / "summary.json").unlink(missing_ok=True)
    code = run_ablation(out_dir, args, alive)
    if code not in (0, 1, 2) or not report_path.exists():
        sys.exit(f"ablation failed (exit {code}, no fresh report); see {out_dir / 'ablation.log'}")
    report = json.loads(report_path.read_text())
    rows = [json.loads(line) for line in (out_dir / "results.jsonl").read_text().splitlines() if line.strip()]
    summary = {"date": args.date, "mode": "smoke" if args.smoke else "run" if args.run else "dry-run",
               "data_source": "synthetic", "model": MODEL, "result": report["result"],
               "registered_rule": "pass = CI95 lower bound of win-rate(read) - win-rate(off) > -0.05, n >= 30, all judged",
               "protocol": args.protocol,
               "judge": {k: report[k] for k in ("n", "n_turns", "wins_read", "wins_off", "ties", "ci95",
                                                 "win_rate_read_minus_off", "stopped")},
               "verdict": {k: report[k] for k in ("non_inferior", "superior", "worse", "judge_unreliable",
                                                   "judge_reliability", "ci95_by_concept", "format_confound",
                                                   "reorder_control") if k in report},
               "exposure": {k: report[k] for k in ("contexts_differ", "evidence_set_differs", "evidence_order_only",
                                                    "prompts_differ")},
               "tokens": {"used": report["tokens_used_this_invocation"], "cumulative": report["tokens_cumulative"], "estimated_full_run": report["estimated_tokens"],
                          "ceiling": report["max_tokens_total"]},
               "objective": analyse(rows), "prerequisites": prerequisite_coverage(),
               "provenance": {"code_hash": report["code_hash"], "samples_hash": report["samples_hash"],
                              "catalog_hash": report["catalog_hash"], "seed": report["seed"],
                              "keys_alive": len(alive), "keys_shared_with_prod_excluded": 0 if args.include_prod_keys else shared,
                              "keys_shared_with_prod_included": shared if args.include_prod_keys else 0,
                              "seconds": round(time.time() - started)},
               "caveat": report["caveat"]}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    if spending and not args.smoke:
        history = OUT_ROOT / "history.jsonl"
        kept = [line for line in (history.read_text().splitlines() if history.exists() else [])
                if (json.loads(line)["date"], json.loads(line).get("protocol", "r5-v1")) != (args.date, args.protocol)]
        with history.open("w") as f:
            f.write("".join(line + "\n" for line in kept))  # one authoritative line per (date, protocol)
            f.write(json.dumps({k: summary[k] for k in ("date", "protocol", "result", "judge", "verdict", "exposure",
                                                        "tokens")} |
                               {"code_hash": report["code_hash"], "weak_rank_delta_ci95":
                                summary["objective"]["weak_rank_delta_ci95"]}, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    ok, bad = {"pass", "superior"}, {"fail", "worse"}
    return 0 if report["result"] in ok else 1 if report["result"] in bad else 2


AI_ROOT = DEFAULT_AI_ROOT

if __name__ == "__main__":
    raise SystemExit(main())
