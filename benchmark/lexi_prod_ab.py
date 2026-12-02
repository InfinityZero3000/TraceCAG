"""Lexi A/B on production, finished over several days by the campaign's recurring slot.

Scripted turns from the [ABTEST] accounts through the real gateway (plan: ~/.claude/plans/cozy-tumbling-glade.md,
results so far: docs/BAO_CAO_PHIEN_2026-11-24.md section 9). Each daily run:

  gate  -> PRs #849 (memory ignores quoted examples) and #850 (cache_bypass on every gate exit) merged and deployed,
           and no blank account carries a remembered fact. Otherwise exit 2 and try again tomorrow.
  turns -> the next blocks of the fixed plan, at most PER_ACCOUNT_DAILY turns per account (free tier allows 30)
           and DAILY_TOKEN_CAP provider tokens, PAUSE_S apart (quota_guard charges 1,200/turn against 12,000/min).
           A block is the unit that must run back to back on one account: the session recap (last message of the
           previous session) is part of the cache key, so interleaving would change what a repeat can hit.
  summary -> summary.json + grading.md, rewritten every run.

Stops the day on any 429, fallback reply, or model other than qwen3.8-27b / a cache layer.
Spends prod Groq keys, not benchmark ones: it never touches the campaign's quota.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

API = "https://api.lexilingo.me/api/v1"
ACCOUNTS = Path.home() / ".config/lexilingo-abtest/accounts.json"
REQUIRED_PRS = (849, 850)
DEPLOY_GRACE = timedelta(minutes=60)   # CI images + the 2-minute auto-deploy timer after a merge
PER_ACCOUNT_DAILY = 25
DAILY_TOKEN_CAP = 300_000
PAUSE_S = 8.0
FALLBACK = ("temporarily unable", "temporarily unavailable")

RICH = ("rich-a2", "rich-b2", "rich-c1")
BLANK = ("blank-a2", "blank-b2", "blank-c1")
# Invented facts, one per memory key (preferred_name, occupation, goal, interests); keywords grade the recall.
SEEDS = {
    "rich-a2": ("Hi Lexi! My name is Minh. I work as a nurse. My goal is to pass IELTS with band 6 in March. I love football.",
                {"name": ["minh"], "job": ["nurse"], "goal": ["ielts"], "interest": ["football"]}),
    "rich-b2": ("Hello! I'm Lan and I'm an accountant. My goal is to get a job at an international company next year. I really enjoy cooking.",
                {"name": ["lan"], "job": ["accountant"], "goal": ["job", "company"], "interest": ["cook"]}),
    "rich-c1": ("Hi, my name is Quang. I'm a software engineer. My goal is to give a conference talk in English in June. I'm into photography.",
                {"name": ["quang"], "job": ["software", "engineer"], "goal": ["talk", "conference"], "interest": ["photograph"]}),
}
ABOUT_ME = [("name", "What's my name?"), ("job", "What do I do for work?"), ("goal", "What's my goal for learning English?"),
            ("interest", "What am I interested in?"), ("goal", "What did I tell you about my exam or plans?"),
            ("level", "What level am I studying at?")]
LEVEL_PROBES = ["Can you explain how to describe my daily routine?", "Tell me about the weather today and teach me some words.",
                "How do I talk about my plans for the weekend?", "What should I say when I meet someone new?"]
ERRORS = ["Yesterday I go to the market and buy many vegetable.", "She don't like coffee but she like tea.",
          "I am agree with you about this problem.", "He has went to school since two years."]
# New to these accounts: the earlier probes' questions may still sit in L0 under the same user scope.
REPEAT_QS = ["What is the difference between 'bring' and 'take'?", "When do we use 'since' and when 'for'?",
             "What is the difference between 'lie' and 'lay'?", "Why do we say 'look forward to seeing you'?",
             "What is the difference between 'house' and 'home'?", "When should I use 'some' and when 'any'?",
             "What is the difference between 'among' and 'between'?", "Why is it 'I have been waiting' and not 'I am waiting' for an hour?"]
REPEAT_STEPS = ("fresh", "repeat-new-recap", "repeat-same-recap", "reworded-same-recap", "repeat-after-reword")
EXPECT_HIT = "repeat-same-recap"
# H5 needs >= L1_TARGET shadow comparisons; only a reworded repeat on a cache-eligible (blank) account yields one, and the
# S2 blocks give 12. Extra s3 blocks (the four steps up to the reworded one) top it up, and stop once the target is met.
L1_TARGET = 60
SHADOW_BLOCKS = 20
SHADOW_PAIRS = [
    ("see", "watch"), ("hear", "listen"), ("say", "tell"), ("speak", "talk"), ("make", "do"), ("borrow", "lend"),
    ("rob", "steal"), ("win", "beat"), ("bored", "boring"), ("affect", "effect"), ("advice", "advise"), ("raise", "rise"),
    ("wear", "carry"), ("job", "work"), ("travel", "trip"), ("economic", "economical"), ("historic", "historical"),
    ("sensible", "sensitive"), ("lose", "loose"), ("later", "latter"), ("beside", "besides"), ("almost", "nearly"),
    ("also", "too"), ("fun", "funny"), ("hope", "wish"), ("remember", "remind"), ("learn", "teach"),
    ("at the end", "in the end"), ("maybe", "may be"), ("sometimes", "sometime"), ("every day", "everyday"),
    ("each", "every"), ("much", "many"), ("few", "a few"), ("little", "a little"), ("other", "another"), ("so", "such"),
    ("too", "enough"), ("both", "either"), ("neither", "none"), ("who", "whom"), ("whose", "who's"), ("its", "it's"),
    ("their", "there"), ("then", "than"), ("quite", "quiet"), ("used to", "be used to"), ("as", "like"),
    ("during", "while"), ("by", "until"), ("in time", "on time"), ("in", "at"), ("big", "large"), ("expect", "wait"),
    ("look", "seem"), ("ill", "sick"), ("receive", "get"), ("fit", "suit"), ("pay", "spend"), ("lend", "loan"),
]
SHADOW_QS = [f"What is the difference between '{a}' and '{b}'?" for a, b in SHADOW_PAIRS]


def reworded(q: str) -> str:
    return f"Please, {q[0].lower()}{q[1:]}"


def repeat_block(q: str) -> list[tuple[str, str]]:
    return [(s, reworded(q) if s == "reworded-same-recap" else q) for s in REPEAT_STEPS]


def plan() -> dict[str, list[tuple[str, int, list[tuple[str, str]]]]]:
    """Per account, the blocks in the order they must run: (phase, index, [(step, message)])."""
    out: dict[str, list] = {}
    for acct in RICH:
        out[acct] = ([("seed", 0, [("seed", SEEDS[acct][0])])]
                     + [("s4", i, [(key, q)]) for i, (key, q) in enumerate(ABOUT_ME)]
                     + [("s2", i, repeat_block(q)) for i, q in enumerate(REPEAT_QS[:4])])
    for acct in BLANK:
        out[acct] = ([("s4", i, [(key, q)]) for i, (key, q) in enumerate(ABOUT_ME)]
                     + [("s5", i, [("probe", q)]) for i, q in enumerate(LEVEL_PROBES)]
                     + [("s6", i, [(f"try{n}", q) for n in (1, 2, 3)]) for i, q in enumerate(ERRORS)]
                     + [("s2", i, repeat_block(q)) for i, q in enumerate(REPEAT_QS[4:])])
    for n, acct in enumerate(BLANK):   # ponytail: disjoint slices, so no two accounts ask the same fresh question
        out[acct] += [("s3", i, repeat_block(q)[:4]) for i, q in enumerate(SHADOW_QS[n * SHADOW_BLOCKS:(n + 1) * SHADOW_BLOCKS])]
    return out


def level_of(acct: str) -> str:
    return acct.rsplit("-", 1)[-1].upper()


def turn(client: httpx.Client, token: str, user_id: str, message: str, level: str) -> dict:
    started, first_chunk, done, event = time.perf_counter(), None, {}, ""
    with client.stream("POST", f"{API}/lexi/stream", headers={"Authorization": f"Bearer {token}", "Accept": "text/event-stream"},
                       json={"user_id": user_id, "message": message, "input_type": "text", "enable_tts": False,
                             "learner_level": level, "native_language": "vi"}) as resp:
        if resp.status_code != 200:
            return {"status": resp.status_code, "error": resp.read().decode()[:300]}
        for line in resp.iter_lines():
            if line.startswith("event: "):
                event = line[7:].strip()
            elif line.startswith("data: "):
                if event == "chunk" and first_chunk is None:
                    first_chunk = time.perf_counter()
                elif event == "done":
                    done = json.loads(line[6:])
                elif event == "error":
                    return {"status": 200, "error": line[6:300]}
    meta, reply = done.get("metadata") or {}, done.get("lexi_response", "")
    return {"status": 200, "client_first_chunk_ms": round((first_chunk - started) * 1000) if first_chunk else None,
            "client_total_ms": round((time.perf_counter() - started) * 1000), "server_latency_ms": meta.get("latency_ms"),
            "model_used": meta.get("model_used"), "cache_hit": meta.get("cache_hit"), "reply": reply,
            "fallback": meta.get("model_used") == "trace-cag_safe_response" or any(f in reply for f in FALLBACK),
            **{k: meta.get(k) for k in ("ttft_ms", "usage", "cache_layer", "cache_bypass", "l1_shadow_f1") if k in meta}}


def bad_model(row: dict) -> bool:
    model = str(row.get("model_used") or "")
    return not ("qwen3.8-27b" in model or model.startswith("cached_"))


def tokens(row: dict) -> int:
    u = row.get("usage") or {}
    return int(u.get("prompt") or u.get("prompt_tokens") or 0) + int(u.get("completion") or u.get("completion_tokens") or 0)


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def complete_attempts(rows: list[dict]) -> dict[tuple, list[dict]]:
    """(account, phase, index) -> rows of its last attempt in which every step returned 200 without error."""
    groups: dict[tuple, dict[int, list[dict]]] = {}
    for r in rows:
        groups.setdefault((r["account"], r["phase"], r["index"]), {}).setdefault(r["attempt"], []).append(r)
    blocks = {(a, p, i): steps for a, bl in plan().items() for p, i, steps in bl}
    out = {}
    for key, attempts in groups.items():
        want = [s for s, _ in blocks.get(key, [])]
        for n in sorted(attempts, reverse=True):
            got = attempts[n]
            if [r["step"] for r in got] == want and all(r.get("status") == 200 and not r.get("error") and not r.get("fallback") for r in got):
                out[key] = got
                break
    return out


def login(client: httpx.Client, acct: dict) -> str:
    r = client.post(f"{API}/auth/login", json={"email": acct["email"], "password": acct["password"]})
    r.raise_for_status()
    return r.json()["access_token"]


def blank_memory(client: httpx.Client, token: str) -> dict:
    return client.get(f"{API}/lexi/memory", headers={"Authorization": f"Bearer {token}"}).json().get("facts") or {}


def gate(client: httpx.Client, accounts: dict, tokens_by_acct: dict) -> str | None:
    now = datetime.now(timezone.utc)
    for pr in REQUIRED_PRS:
        out = subprocess.run(["gh", "pr", "view", str(pr), "--repo", "InfinityZero3000/LexiLingo", "--json", "state,mergedAt"],
                             capture_output=True, text=True)
        if out.returncode != 0:
            return f"gh pr view {pr} failed: {out.stderr.strip()[:200]}"
        info = json.loads(out.stdout)
        if info["state"] != "MERGED":
            return f"PR #{pr} is {info['state']}, not merged"
        if now - datetime.fromisoformat(info["mergedAt"].replace("Z", "+00:00")) < DEPLOY_GRACE:
            return f"PR #{pr} merged under {DEPLOY_GRACE} ago; waiting for the deploy"
    for acct in BLANK:
        facts = blank_memory(client, tokens_by_acct[acct])
        if facts:
            return f"{acct} remembers {sorted(facts)}: a blank account must have no memory (DELETE /lexi/memory first)"
    return None


def wilson(k: int, n: int) -> list[float] | None:
    if not n:
        return None
    p, z = k / n, 1.96
    centre, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)]


def median(xs: list) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 1) if xs else None


def required_without_s3() -> list[tuple]:
    return [(a, p, i) for a, bl in plan().items() for p, i, _ in bl if p != "s3"]


def compared(rows: list[dict]) -> int:
    return sum(1 for rs in complete_attempts(rows).values() for r in rs if r.get("l1_shadow_f1") is not None)


def summarise(rows: list[dict], out: Path) -> dict:
    done = complete_attempts(rows)
    total_blocks = sum(len(b) for b in plan().values())
    flat = [r for rs in done.values() for r in rs]
    hits = [r for r in flat if r.get("cache_hit")]
    misses = [r for r in flat if not r.get("cache_hit")]

    def hit_rate(rs: list[dict]) -> dict:
        k = sum(1 for r in rs if r.get("cache_layer") == "L0")
        return {"hits": k, "n": len(rs), "ci95": wilson(k, len(rs)), "bypass": sorted({str(r.get("cache_bypass") or "") for r in rs})}

    expected = lambda accts: [r for (a, p, _), rs in done.items() if p == "s2" and a in accts for r in rs if r["step"] == EXPECT_HIT]
    recall = {}
    for acct in RICH:
        graded = [(r["step"], any(w in r["reply"].lower() for w in SEEDS[acct][1][r["step"]]))
                  for (a, p, _), rs in done.items() if a == acct and p == "s4" for r in rs if r["step"] in SEEDS[acct][1]]
        recall[acct] = {"correct": sum(ok for _, ok in graded), "n": len(graded)}
    k, n = sum(v["correct"] for v in recall.values()), sum(v["n"] for v in recall.values())
    s6 = [r for (a, p, _), rs in done.items() if p == "s6" for r in rs]
    l1 = [r["l1_shadow_f1"] for r in flat if r.get("l1_shadow_f1") is not None]
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "blocks_done": len(done), "blocks_total": total_blocks,
        "complete": len(done) == total_blocks or (all(k in done for k in required_without_s3()) and len(l1) >= L1_TARGET),
        "turns": len(flat), "provider_tokens": sum(tokens(r) for r in flat),
        "H1_l0_hit": {"n": len(hits), "server_ttft_ms_p50": median([r.get("ttft_ms") for r in hits]),
                      "client_first_chunk_ms_p50": median([r.get("client_first_chunk_ms") for r in hits]),
                      "tokens_max": max((tokens(r) for r in hits), default=None)},
        "miss": {"n": len(misses), "server_ttft_ms_p50": median([r.get("ttft_ms") for r in misses]),
                 "client_first_chunk_ms_p50": median([r.get("client_first_chunk_ms") for r in misses]),
                 "tokens_p50": median([tokens(r) for r in misses])},
        "H2_rich_recall_keyword": {"by_account": recall, "rate": round(k / n, 3) if n else None, "ci95": wilson(k, n),
                                   "note": "keyword grading; blank-account replies are in grading.md for a human check"},
        "H4_expected_hit_rich": hit_rate(expected(RICH)), "S2_expected_hit_blank": hit_rate(expected(BLANK)),
        "S6_error_turns_served_from_cache": {"hits": sum(1 for r in s6 if r.get("cache_hit")), "n": len(s6)},
        "H5_l1_shadow": {"compared": len(l1), "target": L1_TARGET, "target_met": len(l1) >= L1_TARGET, "f1_p50": median(l1), "below_0_3": sum(1 for f in l1 if f < 0.3),
                         "ci95_below_0_3": wilson(sum(1 for f in l1 if f < 0.3), len(l1)),
                         "note": "only measured while TRACECAG_L1_MODE=shadow on prod"},
        "H3_level": "replies of s5 per level are in grading.md; CEFR word profile is offline (KG labels, 0 tokens)",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    lines = ["# Lexi prod A/B: replies to grade by hand\n"]
    for phase, title in (("s4", "S4 about me (blank accounts must not invent facts)"), ("s5", "S5 level probes"), ("s6", "S6 learner errors")):
        lines.append(f"\n## {title}\n")
        for (a, p, i), rs in sorted(done.items()):
            if p == phase and (phase != "s4" or a in BLANK):
                for r in rs:
                    lines.append(f"- **{a}** `{r['step']}` {r['message']}\n  > {r['reply'][:600].replace(chr(10), ' ')}")
    (out / "grading.md").write_text("\n".join(lines) + "\n")
    return summary


def run(out: Path, dry_run: bool) -> int:
    out.mkdir(parents=True, exist_ok=True)
    path = out / "turns.jsonl"
    rows = load_rows(path)
    done = complete_attempts(rows)
    todo = {a: [b for b in bl if (a, b[0], b[1]) not in done] for a, bl in plan().items()}
    l1_seen = compared(rows)
    if l1_seen >= L1_TARGET:
        todo = {a: [b for b in bl if b[0] != "s3"] for a, bl in todo.items()}
    if not any(todo.values()):
        print(json.dumps(summarise(rows, out), indent=1, ensure_ascii=False))
        print("complete: every block has a full attempt")
        return 0
    if dry_run:
        for a, bl in todo.items():
            print(a, f"{len(bl)} blocks / {sum(len(s) for _, _, s in bl)} turns left:", [f"{p}{i}" for p, i, _ in bl])
        return 0
    accounts = json.loads(ACCOUNTS.read_text())
    client = httpx.Client(timeout=120, headers={"User-Agent": "lexilingo-abtest/1.0"})
    tok = {a: login(client, accounts[a]) for a in plan()}
    blocked = gate(client, accounts, tok)
    if blocked:
        print("blocked:", blocked)
        summarise(rows, out)
        return 2
    today = datetime.now(timezone.utc).date().isoformat()
    used = {a: sum(1 for r in rows if r["account"] == a and r["ts"].startswith(today)) for a in plan()}
    spent = sum(tokens(r) for r in rows if r["ts"].startswith(today))
    attempt = {k: max((r["attempt"] for r in rows if (r["account"], r["phase"], r["index"]) == k), default=0) for k in
               {(a, p, i) for a, bl in todo.items() for p, i, _ in bl}}
    stop = None
    with path.open("a") as fh:
        while not stop:
            if l1_seen >= L1_TARGET:
                todo = {a: [b for b in bl if b[0] != "s3"] for a, bl in todo.items()}
            ready = [a for a, bl in todo.items() if bl and used[a] + len(bl[0][2]) <= PER_ACCOUNT_DAILY]
            if not ready:
                break
            for acct in ready:   # one block per account, round robin
                if acct in BLANK and (facts := blank_memory(client, tok[acct])):   # the extractor can learn from a question; a remembering account no longer measures the cache
                    stop = f"{acct} now remembers {sorted(facts)}: delete it with DELETE /lexi/memory, then rerun"
                    break
                phase, index, steps = todo[acct].pop(0)
                n = attempt[(acct, phase, index)] = attempt[(acct, phase, index)] + 1
                for step, message in steps:
                    if spent >= DAILY_TOKEN_CAP:
                        stop = f"daily token cap {DAILY_TOKEN_CAP} reached"
                        break
                    row = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "account": acct, "phase": phase,
                           "index": index, "attempt": n, "step": step, "message": message,
                           **turn(client, tok[acct], accounts[acct]["user_id"], message, level_of(acct))}
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                    used[acct] += 1
                    spent += tokens(row)
                    l1_seen += row.get("l1_shadow_f1") is not None
                    print(row["ts"], acct, phase, index, step, row.get("status"), row.get("cache_layer"), tokens(row),
                          row.get("cache_bypass"), (row.get("error") or "")[:80], flush=True)
                    if row.get("status") != 200 or row.get("error") or row.get("fallback") or bad_model(row):
                        stop = f"failed turn on {acct}: status {row.get('status')} model {row.get('model_used')}"
                        break
                    time.sleep(PAUSE_S)
                if stop:
                    break
    rows = load_rows(path)
    s = summarise(rows, out)
    print(f"day done: {s['blocks_done']}/{s['blocks_total']} blocks, {spent} provider tokens today" + (f"; stopped: {stop}" if stop else ""))
    return 1 if stop and "cap" not in stop else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true", help="print what is left; no network")
    ap.add_argument("--summary", action="store_true", help="rewrite summary.json and grading.md only")
    args = ap.parse_args()
    if args.summary:
        print(json.dumps(summarise(load_rows(args.out / "turns.jsonl"), args.out), indent=1, ensure_ascii=False))
        return
    sys.exit(run(args.out, args.dry_run))


if __name__ == "__main__":
    main()
