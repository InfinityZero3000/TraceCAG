import json

from benchmark import lexi_prod_ab as ab


def _fake_day(monkeypatch, tmp_path, reply=lambda msg: {"status": 200, "model_used": "groq/qwen/qwen3.8-27b", "reply": "ok",
                                                        "usage": {"prompt": 1000, "completion": 200}}):
    accounts = {a: {"email": a, "password": "x", "user_id": a} for a in ab.plan()}
    acc = tmp_path / "accounts.json"
    acc.write_text(json.dumps(accounts))
    monkeypatch.setattr(ab, "ACCOUNTS", acc)
    monkeypatch.setattr(ab, "login", lambda client, a: "t")
    monkeypatch.setattr(ab, "gate", lambda *a: None)
    monkeypatch.setattr(ab, "blank_memory", lambda c, t: {})
    monkeypatch.setattr(ab.time, "sleep", lambda s: None)
    calls = []
    monkeypatch.setattr(ab, "turn", lambda c, t, uid, msg, lvl: calls.append((uid, msg)) or reply(msg))
    return calls


def test_a_day_keeps_blocks_whole_and_accounts_under_the_cap(monkeypatch, tmp_path):
    calls = _fake_day(monkeypatch, tmp_path)
    monkeypatch.setattr(ab, "DAILY_TOKEN_CAP", 10**9)
    assert ab.run(tmp_path, dry_run=False) == 0
    rows = ab.load_rows(tmp_path / "turns.jsonl")
    per_acct = {a: sum(r["account"] == a for r in rows) for a in ab.plan()}
    assert all(0 < n <= ab.PER_ACCOUNT_DAILY for n in per_acct.values())
    # a block that starts also finishes: every block present is complete
    started = {(r["account"], r["phase"], r["index"]) for r in rows}
    assert started == set(ab.complete_attempts(rows))
    # rerun the same UTC day: nothing more fits, no new turns
    before = len(calls)
    assert ab.run(tmp_path, dry_run=False) == 0
    assert len(calls) == before


def test_a_failed_turn_stops_and_the_block_is_retried_whole(monkeypatch, tmp_path):
    seen = []

    def flaky(msg):
        seen.append(msg)
        if len(seen) == 2:
            return {"status": 429, "error": "AI request quota exceeded"}
        return {"status": 200, "model_used": "cached_L0", "cache_hit": True, "cache_layer": "L0", "reply": "ok", "usage": {}}

    _fake_day(monkeypatch, tmp_path, flaky)
    assert ab.run(tmp_path, dry_run=False) == 1
    rows = ab.load_rows(tmp_path / "turns.jsonl")
    assert len(rows) == 2 and len(ab.complete_attempts(rows)) == 1
    # next day the broken block starts again as attempt 2
    for r in rows:
        r["ts"] = "2000-01-01" + r["ts"][10:]
    (tmp_path / "turns.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    ab.run(tmp_path, dry_run=False)
    retried = [r for r in ab.load_rows(tmp_path / "turns.jsonl") if r["attempt"] == 2]
    assert retried and retried[0]["account"] == rows[1]["account"]


def test_summary_counts_only_the_expected_repeat_and_grades_recall(tmp_path):
    q = ab.REPEAT_QS[4]
    rows = [{"ts": "x", "account": "blank-a2", "phase": "s2", "index": 0, "attempt": 1, "step": s, "message": m, "status": 200,
             "reply": "r", "cache_hit": s != "fresh", "cache_layer": "L0" if s != "fresh" else None, "usage": {}}
            for s, m in ab.repeat_block(q)]
    rows.append({"ts": "x", "account": "rich-a2", "phase": "s4", "index": 0, "attempt": 1, "step": "name", "message": "?",
                 "status": 200, "reply": "Your name is Minh!", "usage": {}})
    s = ab.summarise(rows, tmp_path)
    assert s["S2_expected_hit_blank"]["hits"] == 1 and s["S2_expected_hit_blank"]["n"] == 1
    assert s["H2_rich_recall_keyword"]["by_account"]["rich-a2"] == {"correct": 1, "n": 1}
    assert (tmp_path / "grading.md").exists()


def _shadow_reply(msg):
    r = {"status": 200, "model_used": "groq/qwen/qwen3.8-27b", "reply": "ok", "usage": {"prompt": 1, "completion": 1}}
    return {**r, "l1_shadow_f1": 0.8} if msg.startswith("Please, ") else r


def test_s3_top_up_runs_until_the_l1_target_then_stops(monkeypatch, tmp_path):
    _fake_day(monkeypatch, tmp_path, _shadow_reply)
    monkeypatch.setattr(ab, "DAILY_TOKEN_CAP", 10**9)
    monkeypatch.setattr(ab, "PER_ACCOUNT_DAILY", 10**6)
    monkeypatch.setattr(ab, "L1_TARGET", 10**6)
    assert ab.run(tmp_path, dry_run=False) == 0
    rows = ab.load_rows(tmp_path / "turns.jsonl")
    assert {r["phase"] for r in rows} >= {"s3"} and all(len(rs) == 4 for (a, p, i), rs in ab.complete_attempts(rows).items() if p == "s3")
    s = ab.summarise(rows, tmp_path)
    assert s["H5_l1_shadow"]["compared"] == 24 + 60 and not s["H5_l1_shadow"]["target_met"]


def test_s3_is_skipped_once_the_target_is_met(monkeypatch, tmp_path):
    _fake_day(monkeypatch, tmp_path, _shadow_reply)
    monkeypatch.setattr(ab, "DAILY_TOKEN_CAP", 10**9)
    monkeypatch.setattr(ab, "PER_ACCOUNT_DAILY", 10**6)
    monkeypatch.setattr(ab, "L1_TARGET", 5)
    assert ab.run(tmp_path, dry_run=False) == 0
    rows = ab.load_rows(tmp_path / "turns.jsonl")
    assert not [r for r in rows if r["phase"] == "s3"]
    assert ab.summarise(rows, tmp_path)["complete"] is True


def test_a_blank_account_that_starts_remembering_stops_the_run(monkeypatch, tmp_path):
    calls = _fake_day(monkeypatch, tmp_path)
    monkeypatch.setattr(ab, "blank_memory", lambda c, t: {"goal": "learning English"})
    assert ab.run(tmp_path, dry_run=False) == 1
    assert all(not a.startswith("blank") for a, _ in calls)
