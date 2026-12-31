#!/usr/bin/env python3
"""Fix-block screen for the struggling hint: same 200 weak turns as r5-v2, only the read arm is regenerated.

The r5-v2 run (2026-12-10) found the read arm dropped the ```fix block in 22/200 turns (off 84.5% vs read 79%). This
regenerates only the read arm with the checkout under --ai-root (a worktree holding the new hint wording) and counts
fenced blocks by regex: no judge, one call per turn. Off and old-read replies are read back from the r5-v2 results.

  python benchmark/learner_overlay_fix_rate.py --ai-root <worktree>/ai-service --limit 3   # smoke
  python benchmark/learner_overlay_fix_rate.py --ai-root <worktree>/ai-service             # all 200, resumable
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import learner_overlay_daily as daily  # noqa: E402

FIX = re.compile(r"```fix\b")
SRC = daily.OUT_ROOT / "20261210" / "results.jsonl"
OUT = daily.OUT_ROOT / "20261210-fixrate"


def has_fix(text: str | None) -> bool:
    return bool(FIX.search(text or ""))


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    rate = lambda key: sum(has_fix(r[key]) for r in rows) / n if n else None
    off_fix = [r for r in rows if has_fix(r["off"])]
    return {"turns": n, "fix_rate_off": rate("off"), "fix_rate_read_old": rate("read_old"),
            "fix_rate_read_new": rate("read_new"),
            "turns_where_off_has_fix": len(off_fix),
            "dropped_vs_off_old": sum(not has_fix(r["read_old"]) for r in off_fix),
            "dropped_vs_off_new": sum(not has_fix(r["read_new"]) for r in off_fix),
            "gained_vs_off_old": sum(has_fix(r["read_old"]) and not has_fix(r["off"]) for r in rows),
            "gained_vs_off_new": sum(has_fix(r["read_new"]) and not has_fix(r["off"]) for r in rows)}


async def run(args) -> int:
    ai_root = args.ai_root.resolve()
    sys.path.insert(0, str(ai_root))
    sys.path.insert(0, str(ai_root / "scripts"))
    import _ev_v2_screen as ev
    from _card_common import BudgetExhausted, GroqClient, TokenBudget, resolve_concepts

    stored = [json.loads(line) for line in SRC.read_text().splitlines() if line.strip()]
    stored = [r for r in stored if r.get("status") == "done"]
    closed, catalog = resolve_concepts("closed"), ev.load_catalog()
    concepts = [c for c in closed if c in catalog]
    samples = ev.make_samples(concepts, 200, 1, ev.SEED)
    meta = json.loads(SRC.with_suffix(".meta.json").read_text())
    if ev.digest(samples) != meta["samples_hash"]:
        sys.exit("cohort differs from the r5-v2 run; not comparable")
    by_id = {s["id"]: s for s in samples}

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "screen.jsonl"
    if args.judge:
        return await judge_run(args, ev, by_id, path, GroqClient, TokenBudget, BudgetExhausted)
    done = {}
    if path.exists():
        done = {json.loads(l)["id"]: json.loads(l) for l in path.read_text().splitlines() if l.strip()}
    chat = ev.make_chat(GroqClient(TokenBudget(args.max_tokens_total)), ev.SEED)
    stopped = None
    todo = stored[: args.limit] if args.limit else stored
    for row in todo:
        if row["id"] in done:
            continue
        arms = await ev.retrieve_arms(by_id[row["id"]], catalog)
        if arms["off"]["messages"] != row["arms"]["off"]["messages"]:
            sys.exit(f"{row['id']}: the off prompt differs from the stored one; not comparable")
        changed = arms["read"]["messages"] != row["arms"]["read"]["messages"]
        try:
            reply = await chat(arms["read"]["messages"], "answer")
        except BudgetExhausted as exc:
            stopped = str(exc)
            break
        done[row["id"]] = {"id": row["id"], "off": row["arms"]["off"]["reply"],
                           "read_old": row["arms"]["read"]["reply"], "read_new": reply, "prompt_changed": changed}
        with path.open("a") as f:
            f.write(json.dumps(done[row["id"]], ensure_ascii=False) + "\n")
    rows = [done[r["id"]] for r in todo if r["id"] in done]
    summary = summarise(rows) | {"prompt_changed_turns": sum(r["prompt_changed"] for r in rows),
                                 "stopped": stopped, "complete": len(rows) == len(todo)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if summary["complete"] else 2


async def judge_run(args, ev, by_id, path, GroqClient, TokenBudget, BudgetExhausted) -> int:
    """Blind A/B judge of off against the new-hint read arm: the r5-v2 judge, prompt, order swap and seed."""
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    chat = ev.make_chat(GroqClient(TokenBudget(args.max_tokens_total)), ev.SEED)
    stopped = None
    for row in rows:
        if "outcome" in row:
            continue
        try:
            verdict = await ev.judge_pair(by_id[row["id"]], row["off"], row["read_new"], chat, ev.SEED,
                                          prompt_builder=ev.judge_prompt)
        except BudgetExhausted as exc:
            stopped = str(exc)
            break
        row.update(verdict)
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    judged = [r for r in rows if "outcome" in r]
    diffs = [ev.score(r["outcome"], "on") for r in judged]
    mean, lo, hi = ev.paired_bootstrap_ci(diffs, rounds=10_000, seed=ev.SEED) if judged else (0.0, 0.0, 0.0)
    fixed = lambda key: sum(has_fix(r[key]) for r in judged)
    split = {}
    for r in judged:
        pair = f"off_fix={has_fix(r['off'])},read_fix={has_fix(r['read_new'])}"
        split.setdefault(pair, {"on": 0, "off": 0, "tie": 0})[r["outcome"]] += 1
    summary = {"protocol": "r5-v2 judge on the new hint", "pairs": len(judged), "of": len(rows),
               "wins_read": diffs.count(1.0), "wins_off": diffs.count(-1.0), "ties": diffs.count(0.0),
               "win_rate_read_minus_off": mean, "ci95": [lo, hi], "registered_threshold": ev.THRESHOLD,
               "meets_threshold": bool(judged) and len(judged) == len(rows) and lo > ev.THRESHOLD,
               "judge_reliability": ev.judge_stats(judged), "outcomes_by_fix_pair": split,
               "fix_rate": {"off": fixed("off") / len(judged) if judged else None,
                            "read_new": fixed("read_new") / len(judged) if judged else None},
               "previous_read_old_vs_off": {"win_rate": -0.085, "ci95": [-0.175, 0.005], "n": 200},
               "stopped": stopped, "complete": len(judged) == len(rows)}
    (OUT / "judge_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if summary["complete"] else 2


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ai-root", type=Path, required=True, help="worktree whose generate.py carries the new hint")
    p.add_argument("--judge", action="store_true", help="judge off against the new-hint read arm (spends tokens)")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--max-tokens-total", type=int, default=300_000)
    p.add_argument("--include-prod-keys", action="store_true")
    args = p.parse_args()
    keys, shared = daily.benchmark_keys(args.include_prod_keys)
    alive = daily.probe(keys)
    print(f"keys: {len(keys)} (shared with production: {shared}, included={args.include_prod_keys}), "
          f"alive={len(alive)}", flush=True)
    if len(alive) < 4:
        sys.exit("fewer than 4 live keys")
    os.environ.update({"GROQ_API_KEYS": ",".join(alive), "GROQ_MODEL": daily.MODEL, "GROQ_SLOT_TELEMETRY": "0",
                       "PYTHONPATH": str(args.ai_root.resolve())})
    os.environ.pop("GROQ_API_KEY", None)
    os.chdir(args.ai_root.resolve())
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
