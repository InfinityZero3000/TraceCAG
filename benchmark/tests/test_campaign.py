"""The campaign must never start a step it cannot finish inside the day's quota, and must carry on by itself.

A step that dies half way through a day's last tokens wastes everything it spent, and an unattended 10-day run
cannot ask anyone what to do. These tests pin the rules: budget = live organizations x 200k x reserve, a step only
starts if it still fits, a failed step waits for the next session, a failed HippoRAG gate blocks what depends on it,
and a restart resumes from the state file. The daemon is driven by a virtual clock, so no quota is spent.
"""
import asyncio
import copy
import importlib.util
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[1]
for p in (BENCH, BENCH.parent, BENCH.parent.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, BENCH / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


camp = _load("campaign", "campaign.py")
web = _load("campaign_web", "campaign_web.py")

CFG = {"org_daily_tokens": 200_000, "usable_fraction": 0.85, "unit_margin": 1.10, "session_start_utc": "00:05", "latest_unit_start_utc": "19:00",
       "max_days": 10, "proxy_port": 8765, "gate_min_queries": 500, "gate_min_gain": 3.0, "gate_min_recall": 48.0}


def unit(uid, est, needs=(), **kw):
    return {"id": uid, "title": uid, "group": "g", "est_tokens": est, "needs": list(needs), "cmd": ["true"], **kw}


def manifest(units):
    return {"schema_version": 1, "config": dict(CFG), "units": units}


# ---- pure rules --------------------------------------------------------------------------------

def test_budget_counts_distinct_live_organizations_not_keys():
    probe = [{"fp": "a", "org": "org_1", "alive": True}, {"fp": "b", "org": "org_1", "alive": True},   # two keys, one 200k
             {"fp": "c", "org": "org_2", "alive": True}, {"fp": "d", "org": "org_3", "alive": False}]  # a dead one adds nothing
    assert camp.alive_orgs(probe) == 2
    assert camp.capacity(19, CFG) == 3_230_000  # 19 x 200k x 0.85: a 15% reserve against everything the estimates miss


def test_a_step_starts_only_if_its_estimate_with_margin_fits():
    units = [unit("big", 3_000_000), unit("small", 100_000)]
    status = {"big": camp.PENDING, "small": camp.PENDING}
    # 3.0M x 1.1 = 3.3M > 3.23M: the big one does not fit, so the small one is picked instead of leaving the day idle
    assert camp.pick_next(units, status, 3_230_000, CFG, {})["id"] == "small"
    assert camp.pick_next([unit("big", 3_000_000)], {"big": camp.PENDING}, 3_230_000, CFG, {}) is None
    assert camp.pick_next(units, status, 100_000, CFG, {}) is None                # 100k x 1.1 > 100k: no margin, no start


def test_dependencies_optional_steps_and_retry_dates_are_respected():
    units = [unit("a", 100), unit("b", 100, needs=["a"]), unit("opt", 100, optional=True)]
    status = {"a": camp.PENDING, "b": camp.PENDING, "opt": camp.PENDING}
    assert camp.pick_next(units, status, 10_000, CFG, {})["id"] == "a"             # b waits for a; optional goes last
    status["a"] = camp.DONE
    assert camp.pick_next(units, status, 10_000, CFG, {})["id"] == "b"
    status["b"] = camp.DONE
    assert camp.pick_next(units, status, 10_000, CFG, {})["id"] == "opt"
    assert camp.pick_next(units, status, 10_000, CFG, {}, include_optional=False) is None
    assert camp.pick_next(units, status, 10_000, CFG, {}, not_before={"opt": "2026-10-22"}, today="2026-10-21") is None
    assert camp.pick_next(units, status, 10_000, CFG, {}, not_before={"opt": "2026-10-22"}, today="2026-10-22")["id"] == "opt"


def test_a_manifest_date_holds_a_unit_back_in_the_picker_and_in_the_plan():
    from datetime import date

    units = [unit("a", 100, optional=True, not_before_date="2026-11-09"), unit("b", 100)]
    status = {"a": camp.PENDING, "b": camp.PENDING}
    assert camp.pick_next(units, status, 10_000, CFG, {}, today="2026-11-08")["id"] == "b"
    status["b"] = camp.DONE
    assert camp.pick_next(units, status, 10_000, CFG, {}, today="2026-11-08") is None
    assert camp.pick_next(units, status, 10_000, CFG, {}, today="2026-11-09")["id"] == "a"
    assert camp.pick_next(units, status, 10_000, CFG, {}, today="2026-11-20")["id"] == "a"
    assert camp.pick_next(units, status, 10_000, CFG, {})["id"] == "a"                      # no date to compare with: as before
    assert camp.pick_next(units, status, 10_000, CFG, {}, not_before={"a": "2026-11-12"}, today="2026-11-10") is None   # the state's retry date still holds
    plan = camp.plan_days(units, {"a": camp.PENDING, "b": camp.PENDING}, CFG, 19, 5, start=date(2026, 11, 7))
    assert {x["id"]: d["date"] for d in plan for x in d["units"]} == {"b": "2026-11-07", "a": "2026-11-09"}
    assert camp.plan_days([unit("c", 100)], {"c": camp.PENDING}, CFG, 19, 3, start=date(2026, 11, 7))[0]["units"] == [{"id": "c", "est": 100.0}]


def test_a_malformed_manifest_date_is_refused_when_the_manifest_loads(tmp_path):
    for bad in ("09/11/2026", "2026-13-01", "soon"):
        path = tmp_path / "m.json"
        path.write_text(json.dumps(manifest([unit("a", 100, not_before_date=bad)])))
        with pytest.raises(ValueError):
            camp.load_manifest(path)
    path.write_text(json.dumps(manifest([unit("a", 100, not_before_date="2026-11-09")])))
    assert camp.load_manifest(path)["units"][0]["not_before_date"] == "2026-11-09"


def test_a_measured_unit_corrects_the_estimates_of_the_rest_of_its_group():
    u = unit("idx", 1, items=900, calib_key="per_passage")
    assert camp.estimate(u, {}) == 1
    assert camp.estimate(u, {"per_passage": 2000.0}) == 1_800_000


def test_no_day_of_the_plan_exceeds_its_budget_and_overflow_is_reported():
    units = [unit(f"u{i}", 1_000_000) for i in range(8)]  # 8 steps of 1.0M
    status = {u["id"]: camp.PENDING for u in units}
    sched = camp.plan_days(units, status, CFG, 19, 3, start=datetime(2026, 10, 21).date())
    assert all(d["planned"] <= d["budget"] for d in sched)                         # 2 x 1.0M per day (3 x 1.1 > 3.23)
    # the margin applies to the step being started, not to what is already spent: 2.0M spent + 1.1M <= 3.23M, so three fit
    assert [len(d["units"]) for d in sched] == [3, 3, 2] and not camp.overflow(units, status, sched)
    short = camp.plan_days(units, status, CFG, 19, 2, start=datetime(2026, 10, 21).date())
    assert camp.overflow(units, status, short) == ["u6", "u7"]                     # what the horizon cannot hold is named


def test_the_shipped_manifest_loads_and_its_required_work_fits_in_its_max_days():
    m = camp.load_manifest(BENCH / "campaign_manifest.json")
    status = {u["id"]: camp.PENDING for u in m["units"]}
    sched = camp.plan_days(m["units"], status, m["config"], 19, 12, include_optional=False)
    assert len(sched) <= m["config"]["max_days"], f"required work needs {len(sched)} days"
    assert not camp.overflow([u for u in m["units"] if not u.get("optional")], status, sched)
    assert all(d["planned"] <= d["budget"] for d in sched)


def test_every_command_in_the_shipped_manifest_parses_with_the_program_it_calls():
    from tracecag_bench import cli

    parser = cli.build_parser()
    m = camp.load_manifest(BENCH / "campaign_manifest.json")
    checked = 0
    for u in m["units"]:
        cmd = u["cmd"]
        if "benchmark.tracecag_bench.cli" in cmd:
            args = parser.parse_args([a.format(out="/tmp/x", root="/tmp", py="python", ai="/tmp") for a in cmd[cmd.index("benchmark.tracecag_bench.cli") + 1:]])
            assert args.command in ("public-qa", "drift-safety", "diag-bridge", "tutor")
            checked += 1
        if "benchmark.published_baseline" in cmd:
            flags = {a for a in cmd if a.startswith("--")}
            # the flags the program really declares, not a hand-kept list that drifts from it
            known = set(re.findall(r'add_argument\("(--[a-z-]+)"', (BENCH / "published_baseline.py").read_text()))
            assert flags <= known, f"{u['id']}: {flags - known}"
            checked += 1
    assert checked >= 15


# ---- the quota probe ---------------------------------------------------------------------------

class Resp:
    def __init__(self, status, text=""):
        self.status_code, self.text = status, text


def test_probe_reads_the_organization_from_a_refused_request_and_never_returns_a_key():
    secret = "gsk_SECRETSECRETSECRET"
    calls = []

    def post(url, headers, json, timeout):
        calls.append(json["max_tokens"])
        if "word word" in json["messages"][0]["content"]:
            return Resp(413, "Request too large for model in organization `org_abc123` service tier on_demand on input tokens per minute")
        return Resp(200)

    out = camp.probe_keys([secret], post, "m")
    assert out == [{"fp": camp.fingerprint(secret), "org": "org_abc123", "alive": True, "reason": ""}]
    assert secret not in json.dumps(out)


def test_a_daily_429_is_dead_for_the_session_but_a_per_minute_429_is_not():
    answers = iter([Resp(413, "organization `org_1`"), Resp(429, "Rate limit reached on tokens per day (TPD): Limit 200000, Used 199900"),
                    Resp(413, "organization `org_2`"), Resp(429, "Rate limit reached on requests per minute (RPM)")])
    out = camp.probe_keys(["k1", "k2"], lambda *a, **k: next(answers), "m")
    assert [(r["alive"], r["reason"]) for r in out] == [(False, "daily limit reached"), (True, "busy this minute")]
    assert camp.alive_orgs(out) == 1


# ---- reports and the gate ----------------------------------------------------------------------

def test_tokens_come_from_the_ledger_when_there_is_one(tmp_path):
    rep = {"observations": [{"mode": "a", "sample_id": "1", "retrieval_meta": {"llm_usage": {"total_tokens": 1800}}, "total_tokens": 994},
                            {"mode": "a", "sample_id": "2", "total_tokens": 600}]}
    (tmp_path / "r.json").write_text(json.dumps(rep))
    assert camp.tokens_in_report(tmp_path / "r.json") == 2400                      # 1800 measured + 600 recorded, not 994
    assert camp.tokens_in_report(tmp_path / "missing.json") is None


def test_a_report_with_too_many_unanswered_questions_is_not_a_finished_unit(tmp_path):
    rows = [{"mode": "a", "sample_id": str(i), "error": "no response" if i < 3 else "", "is_warm": False} for i in range(20)]
    (tmp_path / "r.json").write_text(json.dumps({"observations": rows}))
    ok, why = camp.validate_report(tmp_path / "r.json")
    assert not ok and "3/20" in why
    (tmp_path / "ok.json").write_text(json.dumps({"observations": rows[3:], "run_validation": {"passed": True}}))
    assert camp.validate_report(tmp_path / "ok.json")[0]
    (tmp_path / "fail.json").write_text(json.dumps({"observations": rows[3:], "run_validation": {"passed": False}}))
    assert not camp.validate_report(tmp_path / "fail.json")[0]


def test_report_without_run_validation_never_defaults_to_pass(tmp_path):
    path = tmp_path / "missing-validation.json"
    path.write_text(json.dumps({"observations": [{"mode": "a", "sample_id": "1", "error": "", "is_warm": False}]}))
    ok, reason = camp.validate_report(path)
    assert not ok and "run_validation" in reason


def test_strict_research_report_requires_schema_and_provenance(tmp_path):
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps({"observations": [{"mode": "a", "sample_id": "1", "error": ""}],
                                "run_validation": {"passed": True}}))
    assert camp.validate_report(path)[0]
    ok, reason = camp.validate_report(path, provenance_required=True)
    assert not ok and "research provenance" in reason


def test_the_hipporag_gate_needs_enough_questions_a_real_gain_and_a_sane_level():
    # The exact lines published_baseline prints: HippoRAG has 500 retrieved questions, Contriever all 1,000.
    def line(a, n, b, b_all=40.0):
        return (f"retrieval hipporag   passage recall@5: {a:.1f} on all {n} questions, {a:.1f} on this sample\n"
                f"retrieval contriever passage recall@5: {b_all:.1f} on all 1000 questions, {b:.1f} on this sample  (published Contriever 46.6)")
    assert camp.parse_gate(line(52.1, 500, 46.6), CFG)["passed"]
    assert not camp.parse_gate(line(47.0, 500, 46.6), CFG)["passed"]                # no gain over dense: the graph did nothing
    assert not camp.parse_gate(line(52.0, 120, 46.6), CFG)["passed"]                # too few questions to trust
    assert not camp.parse_gate("nothing", CFG)["passed"]
    # Compared on the same 500 questions: a low 1,000-question Contriever figure must not manufacture a gain.
    assert not camp.parse_gate(line(50.0, 500, 49.0, b_all=40.0), CFG)["passed"]


def test_budget_after_a_late_day_assumes_gradual_refill():
    full = camp.capacity(19, CFG)
    assert camp.carried_budget(19, CFG, 3_000_000, 19, 21.0)[0] == full      # ended early: everything back by 00:05
    late, available = camp.carried_budget(19, CFG, 3_230_000, 19, 6.0)      # spent the day, ended at 18:05
    assert late < full / 2 and available < 0.5
    assert camp.carried_budget(19, CFG, 0, 19, 0.0)[0] == full              # nothing spent yesterday


# ---- the daemon, on a virtual clock ------------------------------------------------------------

def make(tmp_path, units, **kw):
    m = manifest(units)
    state = camp.State(tmp_path / "state.json", m)
    clock = camp.Clock(speed=200_000, start=datetime(2026, 10, 21, 0, 10, tzinfo=timezone.utc))
    c = camp.Campaign(m, state, clock, simulate=True, state_dir=tmp_path, **kw)
    return c, state


async def drive(c, seconds_real=2.0):
    task = asyncio.create_task(c.run_forever())
    await asyncio.sleep(seconds_real)
    c.stop = True
    try:
        await asyncio.wait_for(task, 1)      # the loop ends by itself once `stop` is set...
    except (asyncio.TimeoutError, asyncio.CancelledError):
        task.cancel()                        # ...or is cancelled if it is in the middle of a step


def test_a_session_never_spends_past_its_budget_and_the_next_day_picks_up_the_rest(tmp_path):
    units = [unit(f"u{i}", 1_400_000) for i in range(5)]
    c, state = make(tmp_path, units)
    asyncio.run(drive(c))
    sessions = state.data["sessions"]
    assert len(sessions) >= 3 and all(s["used"] <= s["budget"] for s in sessions.values())
    assert all(v == camp.DONE for v in state.statuses().values())
    assert max(len(s["units"]) for s in sessions.values()) == 2                     # a third would need 2.6M used + 1.54M > 3.23M


def test_a_failed_step_is_retried_in_the_next_session_not_the_same_day(tmp_path):
    units = [unit("flaky", 500_000, retries=2), unit("other", 500_000)]
    c, state = make(tmp_path, units)
    attempts = {"n": 0}
    real = c._simulate

    async def flaky(u, est):
        if u["id"] == "flaky":
            attempts["n"] += 1
            if attempts["n"] == 1:
                return 1, 400_000, "exit 1"
        return await real(u, est)

    c._simulate = flaky
    asyncio.run(drive(c))
    assert state.data["units"]["flaky"]["status"] == camp.DONE and state.data["units"]["flaky"]["attempts"] == 2
    days = [d for d, s in sorted(state.data["sessions"].items()) if "flaky" in s["units"]]
    assert len(days) == 2 and days[0] != days[1]                                    # the retry waited for another day's quota
    ledgers = [a for a in state.data["attempts"] if a["unit_id"] == "flaky"]
    assert len(ledgers) == 2 and sum(a["charged_tokens"] for a in ledgers) == 865_000
    assert len({a["attempt_id"] for a in ledgers}) == 2


def test_v1_state_migrates_with_backup_and_does_not_double_count_duplicate_retry(tmp_path):
    path = tmp_path / "state.json"
    path.write_text(json.dumps({"version": 1, "paused": False,
        "units": {"a": {"status": camp.DONE, "attempts": 2, "session": "2026-10-21", "tokens": 90, "finished": "2026-10-21T01:00:00+00:00"}},
        "sessions": {"2026-10-21": {"date": "2026-10-21", "started": "2026-10-21T00:05:00+00:00", "status": "stopped", "used": 140,
                                            "budget": 1000, "units": ["a", "a"]}},
        "calibration": {}, "gate": None, "orgs": {}, "events": [], "not_before": {}}))
    st = camp.State(path, manifest([unit("a", 100)]), recover_running=False)
    assert st.data["version"] == 2 and (tmp_path / "state.v1.backup.json").exists()
    assert [a["charged_tokens"] for a in st.data["attempts"]] == [0, 90]
    c = camp.Campaign(manifest([unit("a", 100)]), st, camp.Clock(), simulate=True, state_dir=tmp_path)
    hist = c.quota_history()
    assert hist[0]["by_group"]["g"] == 90 and hist[0]["by_group"]["unattributed"] == 50


def test_a_step_that_keeps_failing_is_marked_failed_and_does_not_stop_the_others(tmp_path):
    units = [unit("bad", 100_000, retries=1), unit("good", 100_000)]
    c, state = make(tmp_path, units)

    async def always(u, est):
        return (1, 50_000, "exit 1") if u["id"] == "bad" else (0, 90_000, "ok")

    c._simulate = always
    asyncio.run(drive(c))
    assert state.data["units"]["bad"]["status"] == camp.FAILED and state.data["units"]["good"]["status"] == camp.DONE


def test_conditional_rerun_is_skipped_when_recomputed_report_is_strictly_valid(tmp_path):
    u = unit("repair", 1_000_000, run_if_report_invalid={"report": "reports/base.json", "provenance_required": True})
    c, state = make(tmp_path, [u])
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "base-v3.json").write_text(json.dumps({
        "schema_version": 3, "dataset": {"name": "d", "sha256": "d"},
        "configuration": {"provider": "groq", "model": "m", "seed": 42}, "fairness": {},
        "sample_concurrency": {"a": 1},
        "provenance": {"sample_ids_sha256": "s", "prompt_sha256": "p", "configuration_sha256": "c",
                       "implementation_sha256": "i", "reader_policy": {"a": {}}, "dataset_sha256": "d"},
        "observations": [{"mode": "a", "sample_id": "1", "error": ""}],
        "run_validation": {"passed": True, "violations": []},
    }))
    asyncio.run(c._tick())
    assert state.data["units"]["repair"]["status"] == camp.SKIPPED
    assert state.data["sessions"][c._today()]["used"] == 0


def test_a_new_attempt_clears_stale_terminal_fields_but_keeps_attempt_history(tmp_path):
    c, state = make(tmp_path, [unit("a", 100_000)])
    state.update(lambda d: d["units"]["a"].update(finished="old", exit=9, tokens=123, note="old"))

    async def inspect(u, est):
        rec = state.data["units"]["a"]
        assert rec["status"] == camp.RUNNING and not ({"finished", "exit", "tokens"} & rec.keys())
        assert state.data["attempts"][-1]["status"] == camp.RUNNING
        return 0, 90_000, "ok"

    c._simulate = inspect
    sess = c.open_session()
    asyncio.run(c.run_unit(c.by_id["a"], sess))
    assert state.data["attempts"][-1]["status"] == camp.DONE


def test_a_failed_gate_blocks_what_depends_on_it(tmp_path, monkeypatch):
    units = [unit("gate", 0, gate=True), unit("reader", 100_000, needs=["gate"], requires_gate=True), unit("independent", 100_000)]
    c, state = make(tmp_path, units)

    async def fail_gate(u, log):
        state.update(lambda d: d.__setitem__("gate", {"passed": False, "reason": "no gain"}))
        state.update(lambda d: d["units"]["reader"].update(status=camp.BLOCKED, note="HippoRAG fidelity gate failed"))

    c._after_gate = fail_gate
    asyncio.run(drive(c))
    assert state.data["units"]["reader"]["status"] == camp.BLOCKED and state.data["units"]["independent"]["status"] == camp.DONE


def test_pause_stops_new_steps_and_a_restart_resumes_from_the_state_file(tmp_path):
    units = [unit(f"u{i}", 1_000_000) for i in range(4)]
    c, state = make(tmp_path, units)
    c.control("pause")
    asyncio.run(drive(c, 0.3))
    assert all(v == camp.PENDING for v in state.statuses().values())                # paused: nothing ran
    c.control("resume")
    asyncio.run(drive(c, 0.4))
    finished = [k for k, v in state.statuses().items() if v == camp.DONE]
    # a process killed mid-step leaves it RUNNING on disk; the next start must run it again, not skip it
    state.data["units"]["u3"]["status"] = camp.RUNNING
    state.save()
    observer = camp.State(tmp_path / "state.json", manifest(units), recover_running=False)
    assert observer.data["units"]["u3"]["status"] == camp.RUNNING                  # status/plan must be read-only
    reopened = camp.State(tmp_path / "state.json", manifest(units))
    assert reopened.data["units"]["u3"]["status"] == camp.PENDING
    assert all(reopened.data["units"][k]["status"] == camp.DONE for k in finished if k != "u3")


def test_retry_reopens_same_days_session_only_when_failure_spent_no_tokens(tmp_path):
    c, state = make(tmp_path, [unit("failed", 100_000)])
    today = c._today()

    def failed_without_spend(d):
        d["units"]["failed"].update(status=camp.PENDING, attempts=1, session=today)
        d["not_before"]["failed"] = "2026-10-22"
        d["sessions"][today] = {"date": today, "status": "stopped", "used": 0, "ended": "now", "why": "failed", "snapshot": "old"}

    state.update(failed_without_spend)
    assert c.control("retry", "failed") == "ok"
    assert state.data["units"]["failed"]["attempts"] == 0
    assert "failed" not in state.data["not_before"]
    assert state.data["sessions"][today]["status"] == "running"
    assert not ({"ended", "why", "snapshot"} & state.data["sessions"][today].keys())

    state.update(lambda d: d["sessions"][today].update(status="stopped", used=1))
    c.control("retry", "failed")
    assert state.data["sessions"][today]["status"] == "stopped"                 # paid failures still wait for reset


def test_the_first_session_subtracts_what_manual_runs_already_spent_today(tmp_path):
    c, state = make(tmp_path, [unit("a", 100_000)], already_used_today=500_000)
    sess = c.open_session()
    assert sess["budget"] == 3_230_000 and sess["used"] == 500_000            # remaining = 2.73M, subtracted once
    assert camp.pick_next(c.units, state.statuses(), sess["budget"] - sess["used"], CFG, {}) is not None


# ---- the API -----------------------------------------------------------------------------------

def test_the_api_serves_state_log_results_and_controls(tmp_path):
    from fastapi.testclient import TestClient

    units = [unit("a", 100_000), unit("b", 100_000, needs=["a"])]
    c, state = make(tmp_path, units)
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "a.log").write_text("progress 10%\rprogress 100%\ndone\n")
    client = TestClient(web.create_app(c))
    snap = client.get("/api/state").json()
    assert [u["id"] for u in snap["units"]] == ["a", "b"] and snap["schedule"] and snap["config"]["usable_fraction"] == 0.85
    assert client.get("/api/log/a").text == "progress 100%\ndone"                  # the animation collapses to its last frame
    assert client.get("/api/log/nope").status_code == 404
    assert client.get("/api/results/main").json()["empty"] is True
    assert client.get("/api/results/nonsense").status_code == 404
    assert client.post("/api/control", json={"action": "pause"}).json() == {"ok": True} and client.get("/api/state").json()["paused"]
    assert client.post("/api/control", json={"action": "explode"}).status_code == 400
    assert client.get("/").text.startswith("<!doctype html>")


def test_the_schedule_shows_what_ran_today_and_plans_the_rest_from_tomorrow_once_today_is_closed(tmp_path):
    units = [unit(f"u{i}", 1_400_000) for i in range(5)]
    c, state = make(tmp_path, units)
    asyncio.run(drive(c, 0.15))                                  # long enough for the first session only, with a very fast clock
    snap = c.snapshot()
    today = snap["schedule"][0]
    assert today["date"] == snap["session"]["date"] and today["planned"] == snap["session"]["used"]
    ran = [x["id"] for x in today["units"]]
    assert ran == snap["session"]["units"] or snap["session"]["status"] == "running"
    if snap["session"]["status"] != "running":
        assert snap["schedule"][1]["date"] > today["date"] and snap["schedule"][1]["budget"] == 3_230_000


# ---- statistical figures -----------------------------------------------------------------------

figs = _load("campaign_figures", "campaign_figures.py")
DATA = BENCH.parent / "datasets" / "benchmarks" / "musique_hipporag" / "validation.jsonl"


def obs(mode, sid, answer, *, tokens=None, calls=1, http=1000, warm=False, hit=False, wall=None):
    r = {"mode": mode, "sample_id": sid, "answer": answer, "gold_answers": ["paris"], "error": "", "is_warm": warm, "cache_hit": hit}
    if tokens is not None:
        r["retrieval_meta"] = {"llm_usage": {"calls": calls, "total_tokens": tokens, "http_ms": http, "prompt_tokens": tokens - 10, "completion_tokens": 10, "wall_ms": http}}
    if wall:
        r["latency_ms"] = wall
    return r


def write_report(tmp, name, rows, **extra):
    (tmp / "reports").mkdir(parents=True, exist_ok=True)
    (tmp / "reports" / f"{name}.json").write_text(json.dumps({"observations": rows, "run_validation": {"passed": True}, **extra}))


SPEC = {"title": "t", "reports": ["final", "hippo"], "pairs": [("hipporag", "rag_topk_ircot_think_guess_cx"), ("rag_topk", "rag_topk_ircot_think_guess_cx")]}


@pytest.mark.skipif(not DATA.exists(), reason="dataset not present")
def test_the_merged_figures_are_drawn_and_copied_to_stable_names(tmp_path):
    cx = "rag_topk_ircot_think_guess_cx"
    ours = [obs("rag_topk", f"q{i}", "rome", tokens=626, wall=8000 + i) for i in range(40)] + [obs(cx, f"q{i}", "paris" if i < 28 else "rome", tokens=1800, calls=2, http=2500, wall=20000 + i) for i in range(40)]
    hippo = [obs("hipporag", f"q{i}", "paris" if i < 15 else "rome", tokens=3800, calls=2, http=3000) for i in range(40)]
    write_report(tmp_path, "final", ours, fairness={"baseline": "rag_topk", "comparisons": []}, sample_concurrency={"rag_topk": 1, cx: 1})
    write_report(tmp_path, "hippo", hippo, concurrency=7, three_axis={"offline": {"hipporag": {"total_tokens": 17_700_000, "calls": 23_310}}})
    stats = tmp_path / "stats"
    files = figs.build_set(tmp_path, "main", SPEC, stats)
    names = {f.name for f in files}
    assert {"main__paired_delta_forest.png", "main__publicqa_quality.png", "main__three_axis_tradeoff.png", "main__cost_per_question.png",
            "main__latency_provider.png", "main__paired_cost_forest.png"} <= names
    assert all(f.stat().st_size > 5_000 for f in files)                      # real images, not empty files
    assert list((tmp_path / "figures" / "main").glob("paired_delta_forest.*.pdf")) and (tmp_path / "figures" / "main" / "three_axis_tradeoff.pdf").exists()


@pytest.mark.skipif(not DATA.exists(), reason="dataset not present")
def test_an_arm_without_a_measured_cost_is_left_out_of_the_cost_figures_not_given_a_made_up_bar(tmp_path):
    rows = [obs("a", f"q{i}", "paris") for i in range(20)] + [obs("b", f"q{i}", "paris", tokens=900) for i in range(20)]
    ta, _ = figs._ta()
    rep = {"observations": rows}
    r, conc, fair = ta.merge_reports([rep])
    table = ta.three_axis_table(r, {"baseline": "a", "comparisons": []}, conc)
    assert [m for m, _ in figs._measured(table)] == ["b"]
    # one measured arm is not a trade-off: a scatter with a single point says nothing, so none is drawn
    write_report(tmp_path, "only", rows)
    files = figs.build_set(tmp_path, "x", {"title": "t", "reports": ["only"], "pairs": []}, tmp_path / "stats")
    names = {f.name for f in files}
    assert "x__three_axis_tradeoff.png" not in names and "x__publicqa_quality.png" in names


@pytest.mark.skipif(not DATA.exists(), reason="dataset not present")
def test_the_cache_figure_compares_cold_and_warm_and_checks_the_answer_did_not_change(tmp_path):
    rows = []
    for i in range(30):
        rows.append(obs("c", f"q{i}", "paris", tokens=1800, calls=2, wall=20000))
        rows.append(obs("c", f"q{i}", "paris" if i < 29 else "rome", warm=True, hit=i < 12, tokens=None if i < 12 else 1800, calls=1, wall=5 if i < 12 else 20000))
    write_report(tmp_path, "cache", rows)
    files = figs.build_set(tmp_path, "cache", {"title": "t", "reports": ["cache"], "pairs": []}, tmp_path / "stats")
    assert "cache__cache_effect.png" in {f.name for f in files}


def test_drift_figures_use_wilson_intervals_over_the_raw_probes(tmp_path):
    def probes(unsafe_accepted):
        rows = [{"safety_label": "unsafe", "cache_decision": "reuse" if i < unsafe_accepted else "full", "cache_layer": "L1", "expected_route": "L2"} for i in range(20)]
        return rows + [{"safety_label": "safe", "cache_decision": "reuse", "cache_layer": "L0", "expected_route": "L0"} for _ in range(20)]
    write_report(tmp_path, "d1", probes(0), mode="l0_l1_certificate")
    write_report(tmp_path, "d2", probes(7), mode="l0_l1_no_certificate")
    files = figs.build_set(tmp_path, "drift", {"kind": "drift", "title": "t", "reports": ["d1", "d2"]}, tmp_path / "stats")
    assert {f.name for f in files} == {"drift__drift_unsafe_acceptance.png", "drift__drift_route_accuracy.png"}


def test_publishing_copies_only_the_report_grade_figures(tmp_path):
    (tmp_path / "f").mkdir()
    for n in ("paired_delta_forest", "run_progress"):
        (tmp_path / "f" / f"{n}.png").write_bytes(b"png")
    out = figs.publish("main", [tmp_path / "f" / "paired_delta_forest.png", tmp_path / "f" / "run_progress.png"], tmp_path / "stats")
    assert [p.name for p in out] == ["main__paired_delta_forest.png"]


def test_the_api_lists_and_serves_the_figures_and_refuses_anything_else(tmp_path):
    from fastapi.testclient import TestClient

    c, state = make(tmp_path, [unit("a", 100)])
    c.stats_dir = tmp_path / "stats"
    c.stats_dir.mkdir()
    (c.stats_dir / "main__paired_delta_forest.png").write_bytes(b"\x89PNG fake")
    (tmp_path / "secret.png").write_bytes(b"no")
    client = TestClient(web.create_app(c))
    assert [f["figure"] for f in client.get("/api/figures/main").json()] == ["paired_delta_forest"]
    assert client.get("/api/figures/ladder").json() == [] and client.get("/api/figures/nope").status_code == 404
    assert client.get("/figures/main__paired_delta_forest.png").content.startswith(b"\x89PNG")
    assert client.get("/figures/..%2Fsecret.png").status_code == 404 and client.get("/figures/main.txt").status_code == 404


def test_every_unit_command_that_draws_figures_writes_them_inside_the_campaign_folder():
    m = camp.load_manifest(BENCH / "campaign_manifest.json")
    assert not [u["id"] for u in m["units"] if "--no-figures" in u["cmd"]]
    drawn = [u for u in m["units"] if "--figures-dir" in u["cmd"]]
    assert len(drawn) >= 10 and all(u["cmd"][u["cmd"].index("--figures-dir") + 1].startswith("{out}/figures/runs/") for u in drawn)


# ---- quota charts ------------------------------------------------------------------------------

def test_quota_history_is_measured_per_day_by_group_and_the_days_ahead_are_marked_as_plan(tmp_path):
    units = [unit("a1", 1_400_000, group="hipporag"), unit("a2", 1_400_000, group="hipporag"), unit("b", 1_000_000, group="system"), unit("c", 1_400_000, group="cag")]
    c, state = make(tmp_path, units, already_used_today=300_000)
    asyncio.run(drive(c, 0.05))
    hist = c.quota_history(c.snapshot()["schedule"])
    actual = [h for h in hist if not h["planned"]]
    assert actual and all(abs(sum(h["by_group"].values()) - h["used"]) < 1 for h in actual)     # every token of a day is accounted for
    assert "unattributed" in actual[0]["by_group"] and abs(actual[0]["by_group"]["unattributed"] - 300_000) < 1   # manual runs are shown, not hidden
    assert all(h["planned"] for h in hist if h["date"] > actual[-1]["date"])


def test_live_checkpoint_usage_is_provisional_and_does_not_mutate_finalized_session(tmp_path):
    c, state = make(tmp_path, [unit("a", 100_000, measure="report")])
    sess = c.open_session()
    aid = f"{sess['date']}:a:1"
    state.update(lambda d: (d["units"]["a"].update(status=camp.RUNNING, attempt_id=aid),
                            d["attempts"].append({"attempt_id": aid, "unit_id": "a", "session": sess["date"], "status": camp.RUNNING})))
    c.current = "a"
    c.checkpoint_path("a").parent.mkdir(parents=True)
    c.checkpoint_path("a").write_text(json.dumps({"llm_usage": {"total_tokens": 321}}) + "\n")
    snap = c.snapshot()
    assert snap["provisional_tokens"] == 321 and snap["provisional_used"] == sess["used"] + 321
    assert state.data["sessions"][sess["date"]]["used"] == sess["used"]


def test_quota_figures_are_drawn_from_the_state_alone_and_published_under_stable_names(tmp_path):
    hist = [{"date": "2026-10-21", "budget": 3_230_000, "used": 3_000_000, "orgs": 19, "status": "stopped", "planned": False,
             "by_group": {"hipporag": 2_000_000, "system": 700_000, "unattributed": 300_000}},
            {"date": "2026-10-22", "budget": 3_230_000, "used": 2_900_000, "orgs": None, "status": "planned", "planned": True, "by_group": {"hipporag": 2_900_000}}]
    units = [{"id": "a", "est": 1_000_000, "tokens": 930_000, "status": "done"}, {"id": "b", "est": 700_000, "tokens": 840_000, "status": "done"}, {"id": "c", "est": 5, "tokens": None, "status": "pending"}]
    cfg = {"org_daily_tokens": 200_000, "usable_fraction": 0.85, "unit_margin": 1.10}
    files = figs.quota_figures(hist, units, tmp_path / "q", cfg)
    assert {f.name for f in files} == {"quota_by_day.png", "quota_cumulative.png", "quota_estimate_accuracy.png"} and all(f.stat().st_size > 4_000 for f in files)
    assert {p.name for p in figs.publish("quota", files, tmp_path / "stats")} == {"quota__quota_by_day.png", "quota__quota_cumulative.png", "quota__quota_estimate_accuracy.png"}
    assert figs.quota_figures([], units, tmp_path / "none", cfg) == []
    # no finished unit yet: the estimate-accuracy chart has nothing to compare and is not drawn
    assert {f.name for f in figs.quota_figures(hist, [], tmp_path / "early", cfg)} == {"quota_by_day.png", "quota_cumulative.png"}


def test_the_simulation_keeps_its_quota_figures_in_its_own_folder_and_the_api_serves_them(tmp_path):
    from fastapi.testclient import TestClient

    c, state = make(tmp_path, [unit("a", 800_000, group="system"), unit("b", 800_000, group="cag")])
    asyncio.run(drive(c, 0.3))
    n = asyncio.run(c.publish_quota_figures(force=True))
    assert n >= 2 and (tmp_path / "figures" / "quota" / "quota_by_day.png").exists()
    client = TestClient(web.create_app(c))
    listed = client.get("/api/figures/quota").json()
    assert any(f["figure"] == "quota_by_day" for f in listed)
    assert client.get("/figures/quota__quota_by_day.png").content[:4] == b"\x89PNG"
    assert client.get("/api/state").json()["history"]


def test_no_session_opens_while_the_network_is_down_after_a_wake(tmp_path):
    down = lambda: [{"fp": f"k{i}", "org": None, "alive": False, "reason": "ConnectError"} for i in range(19)]
    c, state = make(tmp_path, [unit("a", 100_000)], probe=down)
    assert c.open_session() is None and not state.data["sessions"]      # a zero budget would have lost the day
    c._probe = lambda: [{"fp": "k0", "org": "org_a", "alive": True, "reason": ""}]
    assert c.open_session()["budget"] == camp.capacity(1, CFG)


def test_todays_plan_counts_the_running_unit_once_and_the_schedule_ends(tmp_path):
    units = [unit("a", 1_200_000), unit("b", 1_500_000), unit("c", 1_500_000), unit("d", 900_000)]
    c, state = make(tmp_path, units)
    sess = c.open_session()
    state.update(lambda d: d["units"]["a"].update(status=camp.RUNNING))
    c.current = "a"
    snap = c.snapshot()
    today = snap["schedule"][0]
    assert today["date"] == sess["date"] and today["planned"] <= sess["budget"]
    assert sum(x["est"] for x in today["units"]) <= sess["budget"]       # was 4.2M of 3.23M: the running unit counted twice
    assert [x["id"] for x in today["units"]].count("a") == 1
    assert all(day["units"] for day in snap["schedule"])            # no empty days to the horizon


# ---- preservation ---------------------------------------------------------------------------------

def _real(tmp_path, units):
    """A non-simulated campaign in a temp folder (nothing is executed: the tests call the preservation methods directly)."""
    m = manifest(units)
    # every output folder in tmp: a non-simulated campaign otherwise draws its quota figures into the real docs/figures/stats
    c = camp.Campaign(m, camp.State(tmp_path / "state.json", m), camp.Clock(), simulate=False, state_dir=tmp_path, stats_dir=tmp_path / "stats")
    c.mirror_dir = tmp_path / "mirror"
    return c


def _write_report(path, answer="x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"observations": [{"mode": "m", "answer": answer}], "run_validation": {"passed": True}}))


def test_a_finished_report_is_archived_and_restored_byte_for_byte(tmp_path):
    c = _real(tmp_path, [unit("a", 10, report="reports/a.json")])
    _write_report(tmp_path / "reports/a.json")
    original = (tmp_path / "reports/a.json").read_bytes()
    c.state.update(lambda d: d["units"]["a"].update(status=camp.DONE, finished="2026-10-21T07:02:12+00:00"))
    entry = c.archive_report("a")
    assert entry["t"] == "2026-10-21T070212Z" and (tmp_path / "mirror/a.json.gz").exists()
    (tmp_path / "reports/a.json").write_text("{broken")
    assert c.restore_report("a") == entry and (tmp_path / "reports/a.json").read_bytes() == original


def test_a_failed_rerun_keeps_the_previous_good_result(tmp_path):
    c = _real(tmp_path, [unit("a", 10, report="reports/a.json", validate="report")])
    _write_report(tmp_path / "reports/a.json", answer="good")
    c.state.update(lambda d: d["units"]["a"].update(status=camp.DONE, finished="2026-10-21T07:00:00+00:00"))
    c.archive_report("a")
    c.control("retry", "a")

    async def failing(u, log, t0):
        _write_report(tmp_path / "reports/a.json", answer="half-finished")
        return 1, 500, "exit 1"
    c._execute = failing
    sess = {"date": "2026-10-22", "used": 0, "budget": 1, "status": "running", "units": []}
    c.state.update(lambda d: d["sessions"].__setitem__("2026-10-22", dict(sess)))
    asyncio.run(c.run_unit(c.by_id["a"], sess))
    rec = c.state.data["units"]["a"]
    assert rec["status"] == camp.DONE and "kept the result" in rec["note"]
    assert json.loads((tmp_path / "reports/a.json").read_text())["observations"][0]["answer"] == "good"


def test_start_up_restores_a_missing_report_and_archives_unarchived_ones(tmp_path):
    c = _real(tmp_path, [unit("a", 10, report="reports/a.json"), unit("b", 10, report="reports/b.json")])
    for x in ("a", "b"):
        _write_report(tmp_path / f"reports/{x}.json", answer=x)
        c.state.update(lambda d, x=x: d["units"][x].update(status=camp.DONE, finished="2026-10-21T07:00:00+00:00"))
    c.archive_report("a")
    (tmp_path / "reports/a.json").unlink()                          # lost, e.g. reports/ was cleaned
    c.verify_reports()
    assert json.loads((tmp_path / "reports/a.json").read_text())["observations"][0]["answer"] == "a"
    assert c.state.data["units"]["b"].get("archive")                 # finished before archiving existed: archived now


def test_daily_snapshot_unpacks_back_in_place(tmp_path, monkeypatch):
    root = tmp_path / "root"
    (root / "reports/hipporag/index").mkdir(parents=True)
    (root / "reports/hipporag/index/openie_results_x.json").write_text('{"docs": []}')
    monkeypatch.setattr(camp, "ROOT", root)
    c = _real(tmp_path, [unit("a", 10)])
    dst = c.daily_snapshot("2026-10-22")
    import tarfile
    with tarfile.open(dst) as tar:
        assert "reports/hipporag/index/openie_results_x.json" in tar.getnames()


def test_a_damaged_state_file_falls_back_to_the_previous_copy(tmp_path):
    m = manifest([unit("a", 10)])
    st = camp.State(tmp_path / "state.json", m)
    st.update(lambda d: d.__setitem__("paused", True))
    st.update(lambda d: d.__setitem__("paused", False))               # the previous copy now says paused=True
    (tmp_path / "state.json").write_text("{trunc")
    assert camp.State(tmp_path / "state.json", m).data["paused"] is True


def test_a_unit_marked_last_waits_until_everything_else_has_run():
    units = [unit("z", 100, last=True), unit("a", 100), unit("opt", 100, optional=True)]
    status = {u["id"]: camp.PENDING for u in units}
    assert camp.pick_next(units, status, 10_000, CFG, {})["id"] == "a"
    status["a"] = camp.DONE
    assert camp.pick_next(units, status, 10_000, CFG, {})["id"] == "opt"
    assert camp.pick_next(units, status, 10_000, CFG, {}, include_optional=False)["id"] == "z"   # optional left out of the plan
    status["opt"] = camp.DONE
    assert camp.pick_next(units, status, 10_000, CFG, {})["id"] == "z"


def test_a_unit_cut_off_by_the_daily_quota_waits_for_tomorrow_without_spending_a_retry(tmp_path):
    units = [unit("long", 500_000, retries=1)]
    day_spent = {"now": False, "cuts": 0}

    def probe():
        dead, day_spent["now"] = day_spent["now"], False
        return [{"fp": f"k{i}", "org": f"org{i}", "alive": not dead, "reason": "daily limit reached" if dead else ""} for i in range(19)]

    c, state = make(tmp_path, units, probe=probe)
    real = c._simulate

    async def cut_twice(u, est):
        if day_spent["cuts"] < 2:                  # two days in a row the organizations run out under it
            day_spent["cuts"] += 1
            day_spent["now"] = True
            return 1, 300_000, "exit 1"
        return await real(u, est)

    c._simulate = cut_twice
    asyncio.run(drive(c))
    rec = state.data["units"]["long"]
    assert rec["status"] == camp.DONE and rec["attempts"] == 1                     # retries=1 would have failed it at the second cut
    days = [d for d, s in sorted(state.data["sessions"].items()) if "long" in s["units"]]
    assert len(days) == 3 and len(set(days)) == 3
    assert any("paused" in e["text"] for e in state.data["events"])


def test_report_tokens_count_a_forced_base_call_once_and_skip_retrieval_spent_elsewhere(tmp_path):
    base = {"calls": 1, "total_tokens": 2000, "by_role": {"reader": {"total_tokens": 2000}}}
    forced = {"calls": 2, "total_tokens": 2100, "by_role": {"reader": {"total_tokens": 2000}, "force": {"total_tokens": 100}}}
    hippo = {"calls": 2, "total_tokens": 5000, "by_role": {"hipporag_other": {"total_tokens": 3000}, "reader": {"total_tokens": 2000}}}
    rows = [{"mode": "ours", "llm_usage": base}, {"mode": "ours_forced", "llm_usage": forced}, {"mode": "hipporag", "llm_usage": hippo},
            {"mode": "ours", "reused": True, "llm_usage": base}, {"mode": "rag_topk", "retrieval_meta": {"llm_usage": {"total_tokens": 700}}}]
    (tmp_path / "r.json").write_text(json.dumps({"observations": rows}))
    assert camp.tokens_in_report(tmp_path / "r.json") == 2000 + 100 + 2000 + 700


# ---- recurring zero-token jobs ---------------------------------------------------------------------

def _job(tmp_path, body="pass", **kw):
    """A fake command: appends one `x` to the `count` file, then runs `body`; braces are avoided (the command is str.format-ed)."""
    return {"id": "kg", "title": "kg", "cmd": ["{py}", "-c", f"import sys;open(sys.argv[1],'a').write('x');{body}", str(tmp_path / "count")], **kw}


def _rec(tmp_path, jobs, units=(), simulate=False):
    m = {"schema_version": 1, "config": {**CFG, "recurring": jobs}, "units": list(units)}
    c = camp.Campaign(m, camp.State(tmp_path / "state.json", m), camp.Clock(start=datetime(2026, 11, 1, 1, 0, tzinfo=timezone.utc)),
                      simulate=simulate, state_dir=tmp_path, stats_dir=tmp_path / "stats", probe=lambda: [{"fp": "k", "org": "o", "alive": True, "reason": ""}])
    c.mirror_dir = tmp_path / "mirror"

    async def nosleep(_):
        pass
    c.clock.sleep = nosleep
    return c


def _at(c, iso):
    c.clock._virt0, c.clock._real0 = datetime.fromisoformat(iso).replace(tzinfo=timezone.utc), time.monotonic()


async def _fire(c):
    await c._tick()
    await asyncio.gather(*c._recurring_tasks.values(), return_exceptions=True)


def _count(tmp_path):
    f = tmp_path / "count"
    return len(f.read_text()) if f.exists() else 0


def test_a_recurring_job_fires_once_per_utc_date_and_not_before_its_start(tmp_path):
    c = _rec(tmp_path, [_job(tmp_path, start_utc="06:00")])
    async def go():
        await _fire(c)
        assert _count(tmp_path) == 0 and "kg" not in c.state.data["recurring"]          # 01:00 is before 06:00
        _at(c, "2026-11-01T06:30:00")
        await _fire(c)
        await _fire(c)
        assert _count(tmp_path) == 1                                                   # not again the same date
        _at(c, "2026-11-02T06:30:00")
        await _fire(c)
        assert _count(tmp_path) == 2
    asyncio.run(go())
    rec = c.state.data["recurring"]["kg"]
    assert (rec["last_date"], rec["last_status"], rec["rc"], rec["pid"]) == ("2026-11-02", camp.DONE, 0, None)


def test_a_recurring_job_defaults_to_the_session_start(tmp_path):
    c = _rec(tmp_path, [_job(tmp_path)])
    _at(c, "2026-11-01T00:01:00")                                                       # session_start_utc is 00:05
    asyncio.run(_fire(c))
    assert _count(tmp_path) == 0


def test_recurring_fires_while_paused_and_after_the_final_package_without_touching_the_budget(tmp_path):
    pkg = unit("pkg", 100_000, stop_campaign=True)
    c = _rec(tmp_path, [_job(tmp_path)], units=[pkg], simulate=True)
    c.clock = camp.Clock(speed=200_000, start=datetime(2026, 10, 21, 0, 10, tzinfo=timezone.utc))
    asyncio.run(drive(c, 1.0))
    assert c.state.statuses() == {"pkg": camp.DONE} and c.state.data["paused"] is True   # stop_campaign pauses, it does not end the loop
    before = copy.deepcopy({k: c.state.data[k] for k in ("units", "attempts", "sessions", "calibration", "not_before", "gate", "orgs")})
    c.simulate, c.stop = False, False
    c.clock = camp.Clock(start=datetime(2026, 12, 1, 1, 0, tzinfo=timezone.utc))
    async def nosleep(_):
        pass
    c.clock.sleep = nosleep
    asyncio.run(_fire(c))
    assert _count(tmp_path) == 1 and c.state.data["recurring"]["kg"]["last_status"] == camp.DONE
    after = {k: c.state.data[k] for k in before}
    assert after == before


def test_recurring_fires_with_nothing_pending_and_when_paused(tmp_path):
    c = _rec(tmp_path, [_job(tmp_path)], units=[unit("a", 10)])
    c.state.update(lambda d: (d["units"]["a"].update(status=camp.DONE), d.__setitem__("paused", True)))
    asyncio.run(_fire(c))
    assert _count(tmp_path) == 1
    c.state.update(lambda d: (d["units"]["a"].update(status=camp.PENDING), d.__setitem__("paused", True)))
    _at(c, "2026-11-02T01:00:00")
    asyncio.run(_fire(c))
    assert _count(tmp_path) == 2 and c.state.data["units"]["a"]["status"] == camp.PENDING


def test_the_child_gets_no_provider_keys(tmp_path, monkeypatch):
    for k in ("GROQ_API_KEY", "GROQ_API_KEYS", "GROQ_KEYS", "GEMINI_API_KEY"):
        monkeypatch.setenv(k, "secret")
    out = tmp_path / "env.json"
    body = f"import os,json;json.dump([os.environ.get(k) for k in ('GROQ_API_KEY','GROQ_API_KEYS','GROQ_KEYS','GEMINI_API_KEY','KG_X')],open({str(out)!r},'w'))"
    c = _rec(tmp_path, [_job(tmp_path, body, env={"GROQ_API_KEY": "sneaky", "KG_X": "1"})])
    asyncio.run(_fire(c))
    assert json.loads(out.read_text()) == ["", "", "", "", "1"]


def test_a_failing_recurring_job_warns_once_retries_next_date_and_blocks_no_unit(tmp_path):
    c = _rec(tmp_path, [_job(tmp_path, "sys.exit(3)")], units=[unit("a", 10, report="reports/a.json")])

    async def ok(u, log, t0):
        return 0, 10, "ok"
    c._execute = ok
    async def go():
        await _fire(c)
        await _fire(c)
        assert _count(tmp_path) == 1
        _at(c, "2026-11-02T01:00:00")
        await _fire(c)
        assert _count(tmp_path) == 2
    asyncio.run(go())
    assert c.state.data["recurring"]["kg"]["last_status"] == camp.FAILED and c.state.data["recurring"]["kg"]["rc"] == 3
    assert [e["level"] for e in c.state.data["events"] if e["text"].startswith("recurring kg") and "FAILED" in e["text"]] == ["warn", "warn"]
    assert c.state.data["units"]["a"]["status"] == camp.DONE                              # picked and run on the same ticks


def test_a_recurring_job_waits_for_its_host_to_resolve_instead_of_failing_the_date(tmp_path, monkeypatch):
    up = {"v": False}
    monkeypatch.setattr(camp, "network_up", lambda host: up["v"])
    c = _rec(tmp_path, [_job(tmp_path, network_host="api.example.test")])
    async def go():
        await _fire(c)
        await _fire(c)
        assert _count(tmp_path) == 0 and "kg" not in c.state.data["recurring"]           # nothing stamped: the date is not lost
        up["v"] = True
        await _fire(c)
        assert _count(tmp_path) == 1
    asyncio.run(go())
    assert len([e for e in c.state.data["events"] if "waiting for the network" in e["text"]]) == 1
    assert c.state.data["recurring"]["kg"]["last_status"] == camp.DONE


def test_a_failed_recurring_job_with_retry_after_min_reruns_the_same_date_at_most_three_times(tmp_path):
    c = _rec(tmp_path, [_job(tmp_path, "sys.exit(3)", retry_after_min=30)])
    async def go():
        await _fire(c)
        _at(c, "2026-11-01T01:10:00")
        await _fire(c)
        assert _count(tmp_path) == 1                                                   # 10 min later: too early
        for t in ("01:31", "02:02", "02:40", "05:00"):
            _at(c, f"2026-11-01T{t}:00")
            await _fire(c)
        assert _count(tmp_path) == 3                                                   # capped at three runs a date
        _at(c, "2026-11-02T01:00:00")
        await _fire(c)
        assert _count(tmp_path) == 4 and c.state.data["recurring"]["kg"]["tries"] == 1
    asyncio.run(go())
    texts = [e["text"] for e in c.state.data["events"] if "FAILED" in e["text"]]
    assert "retry in 30 min (run 1/3 today)" in texts[0] and texts[2].endswith("next try on the next UTC date")


def test_a_recurring_job_that_succeeds_is_not_retried_even_with_retry_after_min(tmp_path):
    c = _rec(tmp_path, [_job(tmp_path, retry_after_min=30)])
    async def go():
        await _fire(c)
        _at(c, "2026-11-01T05:00:00")
        await _fire(c)
    asyncio.run(go())
    assert _count(tmp_path) == 1


def test_a_previous_run_still_alive_blocks_a_second_start_and_a_timeout_kills_it(tmp_path):
    c = _rec(tmp_path, [_job(tmp_path, "import time;time.sleep(60)", timeout_h=0.0006)])
    async def go():
        await c._tick()
        await asyncio.sleep(0.5)
        pid = c.state.data["recurring"]["kg"]["pid"]
        assert pid and _count(tmp_path) == 1
        _at(c, "2026-11-02T01:00:00")
        await c._tick()
        assert _count(tmp_path) == 1                                                   # new date, old run still alive: no second start
        await asyncio.gather(*c._recurring_tasks.values())                             # timeout 2.16 s kills the process group
        return pid
    pid = asyncio.run(go())
    rec = c.state.data["recurring"]["kg"]
    assert (rec["last_status"], rec["rc"], rec["pid"]) == (camp.FAILED, -9, None)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_simulation_marks_a_recurring_job_done_without_running_it(tmp_path):
    c = _rec(tmp_path, [_job(tmp_path)], simulate=True)
    asyncio.run(_fire(c))
    assert _count(tmp_path) == 0 and c.state.data["recurring"]["kg"]["last_status"] == camp.DONE and not c._recurring_tasks


def test_a_state_without_recurring_loads_and_a_dead_run_is_not_retried_the_same_date(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    m = {"schema_version": 1, "config": {**CFG, "recurring": [_job(tmp_path)]}, "units": []}
    camp.State(path, m).save()
    legacy = json.loads(path.read_text())
    legacy.pop("recurring")
    path.write_text(json.dumps(legacy))
    assert camp.State(path, m).data["recurring"] == {}
    legacy["recurring"] = {"kg": {"last_date": "2026-11-01", "last_status": camp.RUNNING, "pid": 999_999, "started_at": "x", "finished_at": None, "rc": None}}
    path.write_text(json.dumps(legacy))
    monkeypatch.setattr(camp, "_is_our_unit", lambda pid: False)
    st = camp.State(path, m)
    assert st.data["recurring"]["kg"]["last_status"] == camp.FAILED and st.data["recurring"]["kg"]["pid"] is None
    c = camp.Campaign(m, st, camp.Clock(start=datetime(2026, 11, 1, 3, 0, tzinfo=timezone.utc)), simulate=False, state_dir=tmp_path)
    async def nosleep(_):
        pass
    c.clock.sleep = nosleep
    asyncio.run(_fire(c))
    assert _count(tmp_path) == 0
    _at(c, "2026-11-02T03:00:00")
    asyncio.run(_fire(c))
    assert _count(tmp_path) == 1
    assert "recurring" in c.snapshot()


def test_load_manifest_validates_recurring_and_the_shipped_manifest_is_unaffected(tmp_path):
    base = {"schema_version": 1, "config": dict(CFG), "units": [unit("a", 10)]}
    def load(recurring):
        f = tmp_path / "m.json"
        f.write_text(json.dumps({**base, "config": {**CFG, "recurring": recurring}}))
        return camp.load_manifest(f)
    ok = {"id": "kg", "cmd": ["{py}", "-m", "x"]}
    assert load([ok])["config"]["recurring"] == [ok]
    for bad in ([ok, ok], [{**ok, "id": "a"}], [{**ok, "cmd": []}], [{**ok, "cmd": "x"}], [{**ok, "cmd": ["{nope}"]}], [{**ok, "start_utc": "25:00"}], [{**ok, "retry_after_min": 0}], [{**ok, "retry_after_min": "30"}], [{**ok, "network_host": ""}]):
        with pytest.raises((ValueError, KeyError)):
            load(bad)
    real = camp.load_manifest(BENCH / "campaign_manifest.json")
    status = {u["id"]: camp.PENDING for u in real["units"]}
    with_rec = {**real["config"], "recurring": [ok]}
    for remaining in (10_000, 1_000_000, 3_230_000):
        a = camp.pick_next(real["units"], status, remaining, real["config"], {})
        assert a == camp.pick_next(real["units"], status, remaining, with_rec, {})
    assert camp.plan_days(real["units"], status, real["config"], 19, 12) == camp.plan_days(real["units"], status, with_rec, 19, 12)


# ---- the KG units (docs/TRACE_CAG.md 5.7.8) ------------------------------------------------------

def test_kg_units_are_exploratory_optional_and_never_reach_the_gold_gate_or_package():
    m = camp.load_manifest(BENCH / "campaign_manifest.json")
    kg = [u for u in m["units"] if u["id"].startswith("kg-diag-bridge")]
    assert [u["id"] for u in kg] == ["kg-diag-bridge-probe30", "kg-diag-bridge-dev"]
    assert all(u["group"] == "kg" and u["optional"] and u["evidence_role"] == "exploratory" and not u.get("last") for u in kg)
    headline = {u["id"] for u in m["units"] if u.get("evidence_role") == "headline"}
    assert headline and not headline & {u["id"] for u in kg}
    gold_needs = {n for u in m["units"] if u["id"].startswith("gold-") for n in u.get("needs", [])}
    assert not gold_needs & {u["id"] for u in kg}
    assert kg[1]["needs"] == ["kg-diag-bridge-probe30"] and kg[0]["est_tokens"] < kg[1]["est_tokens"]
    rec = {r["id"]: r for r in m["config"]["recurring"]}
    assert list(rec) == ["kg-offline", "lexi-prod-ab"] and rec["kg-offline"]["cmd"][2] == "benchmark.kg_offline"
    assert "network_host" not in rec["kg-offline"] and rec["lexi-prod-ab"]["network_host"] and rec["lexi-prod-ab"]["retry_after_min"] > 0


def test_the_aligned_state_probe_is_exploratory_dated_and_outside_gold():
    from datetime import date

    m = camp.load_manifest(BENCH / "campaign_manifest.json")
    u = next(x for x in m["units"] if x["id"] == "kg-pers-probe30")
    assert u["group"] == "kg" and u["optional"] and u["evidence_role"] == "exploratory" and u["provenance_required"] and not u.get("last") and not u.get("critical")
    assert u["est_tokens"] == 250_000 and u["needs"] == ["kg-bridge-gate"] and u["requires_gate"] == "kg_bridge" and u["not_before_date"] == "2026-11-09"
    assert (u["retries"], u["timeout_h"], u["report"]) == (1, 4, "reports/kg-pers-probe30.json")
    cmd = u["cmd"]
    assert cmd[cmd.index("--dataset") + 1] == "wi_locness_dev_errors" and cmd[cmd.index("--stratum") + 1] == "s1" and cmd[cmd.index("--n") + 1] == "30"
    assert cmd[cmd.index("--modes") + 1:cmd.index("--diag-store")] == ["tutor_pers_weak", "tutor_pers_strong", "tutor_pers_placebo", "tutor_pers_weak_repeat"]
    assert cmd[cmd.index("--diag-store") + 1] == next(x for x in m["units"] if x["id"] == "kg-tutor-off-n500")["cmd"][-3]   # the store the other KG units share
    assert "--top-up" not in cmd
    assert "kg-pers-probe30" not in {n for x in m["units"] if x["id"].startswith("gold-") for n in x.get("needs", [])}
    assert "kg-pers-probe30" not in re.search(r"HEADLINE_UNITS = \(([^)]*)\)", (BENCH / "research_readiness.py").read_text()).group(1)
    status = {x["id"]: camp.PENDING for x in m["units"]}
    for x in m["units"]:
        if x["id"] != "kg-pers-probe30":
            status[x["id"]] = camp.DONE
    plan = camp.plan_days(m["units"], status, m["config"], 19, 5, start=date(2026, 11, 7))
    assert [(d["date"], [x["id"] for x in d["units"]]) for d in plan if d["units"]] == [("2026-11-09", ["kg-pers-probe30"])]


def test_the_aligned_state_follow_up_runs_all_221_pinned_s1_sentences_on_three_arms_outside_gold():
    m = camp.load_manifest(BENCH / "campaign_manifest.json")
    probe = next(x for x in m["units"] if x["id"] == "kg-pers-probe30")
    u = next(x for x in m["units"] if x["id"] == "kg-pers-n221")
    assert u["group"] == "kg" and u["optional"] and u["evidence_role"] == "exploratory" and u["needs"] == ["kg-pers-probe30"] and u["requires_gate"] == "kg_bridge"
    assert u["env"] == {"TRACECAG_S1_SHA256": "48fee97700f3d65d7c4aa1ff8be2f9c8275d44c6156ea783ac50fd2f5d34a543"}
    cmd = u["cmd"]
    assert cmd[cmd.index("--n") + 1] == "221" and cmd[cmd.index("--stratum") + 1] == "s1" and "--top-up" not in cmd
    assert cmd[cmd.index("--modes") + 1:cmd.index("--diag-store")] == ["tutor_pers_weak", "tutor_pers_strong", "tutor_pers_placebo"]
    assert cmd[cmd.index("--diag-store") + 1] == probe["cmd"][probe["cmd"].index("--diag-store") + 1]
    assert "kg-pers-n221" not in {n for x in m["units"] if x["id"].startswith("gold-") for n in x.get("needs", [])}
    assert "kg-pers-n221" not in re.search(r"HEADLINE_UNITS = \(([^)]*)\)", (BENCH / "research_readiness.py").read_text()).group(1)


def test_the_aligned_state_result_set_exists_and_does_not_mix_into_the_tutor_tab():
    pers, tutor = web.RESULT_SETS["pers"], web.RESULT_SETS["tutor"]
    assert pers["kind"] == "tutor" and pers["reports"] == ["kg-pers-probe30", "kg-pers-n221"] and not {"kg-pers-probe30", "kg-pers-n221"} & set(tutor["reports"])
    assert "tutor_pers_weak" in (BENCH / "campaign_ui.html").read_text() and '["pers"' in (BENCH / "campaign_ui.html").read_text()
    figures = _load("campaign_figures", "campaign_figures.py")
    assert {"tutor_pers_weak", "tutor_pers_strong", "tutor_pers_placebo", "tutor_pers_weak_repeat"} <= set(figures.LABELS)


def test_the_kg_result_set_is_figures_only_and_keeps_out_of_the_main_tab():
    cw = web
    kg = cw.RESULT_SETS["kg"]
    assert kg["kind"] == "kg" and kg["reports"] == ["kg-diag-bridge-probe30", "kg-diag-bridge-dev"]
    assert not {"kg-diag-bridge-probe30", "kg-diag-bridge-dev"} & {r for name, s in cw.RESULT_SETS.items() if name != "kg" for r in s["reports"]}


def test_the_kg_gate_blocks_only_the_units_that_require_it_and_says_why(tmp_path):
    units = [unit("g", 0, gate="kg_bridge"), unit("t1", 100_000, needs=["g"], requires_gate="kg_bridge"), unit("t2", 100_000, needs=["t1"], requires_gate="kg_bridge"),
             unit("hippo", 100_000, requires_gate=True), unit("free", 100_000)]
    c, state = make(tmp_path, units)
    c.simulate = False   # the simulation passes every gate; here the log decides
    log = tmp_path / "g.log"
    log.write_text('$ cmd\nKG_BRIDGE_GATE {"passed": false, "selected": null, "reason": "kg-bridge-gate: the bridge does not work"}\n')
    asyncio.run(c._after_gate(c.by_id["g"], log))
    st = {k: v["status"] for k, v in state.data["units"].items()}
    assert (st["t1"], st["t2"], st["hippo"], st["free"]) == (camp.BLOCKED, camp.BLOCKED, camp.PENDING, camp.PENDING)   # the HippoRAG gate is untouched
    assert "the bridge does not work" in state.data["units"]["t1"]["note"] and state.data["gate"] is None
    assert state.data["kg_gate"]["passed"] is False and any("KG bridge gate FAILED" in e["text"] for e in state.data["events"])


def test_a_passed_kg_gate_blocks_nothing_and_an_unreadable_log_fails_it(tmp_path):
    units = [unit("g", 0, gate="kg_bridge"), unit("t1", 100_000, needs=["g"], requires_gate="kg_bridge")]
    c, state = make(tmp_path, units)
    c.simulate = False
    log = tmp_path / "g.log"
    log.write_text('KG_BRIDGE_GATE {"passed": true, "selected": "map", "reason": "kg-bridge-gate selected `map`"}\n')
    asyncio.run(c._after_gate(c.by_id["g"], log))
    assert state.data["units"]["t1"]["status"] == camp.PENDING and state.data["kg_gate"] == {"passed": True, "selected": "map", "reason": "kg-bridge-gate selected `map`"}
    assert camp.parse_kg_gate("nothing")["passed"] is False and camp.parse_kg_gate('KG_BRIDGE_GATE {"selected": "map"}')["passed"] is False
    assert camp.parse_kg_gate('KG_BRIDGE_GATE {"passed": "yes"}')["passed"] is False   # only a literal true opens it


def test_kg_bridge_gate_script_opens_only_for_a_valid_full_run_with_a_selected_branch():
    import kg_bridge_gate as g

    ok = {"run_validation": {"passed": True}, "bridge_gate": {"evaluated": True, "selected": "closed", "evidence": "report", "probe": False}}
    assert g.verdict_of(ok) == {"passed": True, "selected": "closed", "reason": "kg-bridge-gate selected `closed`"}
    assert not g.verdict_of({**ok, "run_validation": {"passed": False, "violations": ["x"]}})["passed"]
    assert not g.verdict_of({**ok, "bridge_gate": {**ok["bridge_gate"], "selected": None}})["passed"]            # the bridge does not work
    assert not g.verdict_of({**ok, "bridge_gate": {**ok["bridge_gate"], "evidence": "exploratory (< 500 valid pairs)"}})["passed"]
    assert not g.verdict_of({**ok, "bridge_gate": {**ok["bridge_gate"], "probe": True}})["passed"]
    assert not g.verdict_of({"run_validation": {"passed": True}, "bridge_gate": {"evaluated": False, "reason": "arms missing"}})["passed"]
    assert g.main(["--report", "/nonexistent/report.json"]) == 2


def test_the_tutor_units_form_a_gated_chain_behind_the_diagnosis_unit_and_use_the_shared_store():
    m = camp.load_manifest(BENCH / "campaign_manifest.json")
    by = {u["id"]: u for u in m["units"]}
    chain = ["kg-bridge-gate", "kg-tutor-off-n500", "kg-tutor-dense-n500", "kg-tutor-on-n500", "kg-tutor-overlay-n500", "kg-tutor-traversal-n500", "kg-tutor-traversal-b-n100"]
    assert by["kg-bridge-gate"]["needs"] == ["kg-diag-bridge-dev"] and by["kg-bridge-gate"]["gate"] == "kg_bridge" and by["kg-bridge-gate"]["est_tokens"] == 0
    for prev, nxt in zip(chain, chain[1:]):
        assert by[nxt]["needs"] == [prev] and by[nxt]["requires_gate"] == "kg_bridge"
    assert by["kg-tutor-clean-n100"]["needs"] == ["kg-tutor-on-n500"] and by["kg-tutor-clean-n100"]["requires_gate"] == "kg_bridge"
    tutors = [u for u in m["units"] if u["id"].startswith("kg-tutor-")]
    assert len(tutors) == 7 and all(u["optional"] and u["group"] == "kg" and u["evidence_role"] == "exploratory" for u in tutors)
    assert all(u["cmd"][u["cmd"].index("--diag-store") + 1] == by["kg-diag-bridge-dev"]["cmd"][by["kg-diag-bridge-dev"]["cmd"].index("--diag-store") + 1] for u in tutors)
    assert sum(u["est_tokens"] for u in tutors) == 4_920_000          # the original plan, 2.15M + 0.85M + 1.87M, as doubled estimates
    assert not any("--dry-run" in u["cmd"] for u in tutors)
    assert not {u["id"] for u in tutors} & {u["id"] for u in m["units"] if u.get("evidence_role") == "headline"}


def test_tutor_figures_merge_the_per_arm_reports_and_compare_along_the_catalog():
    cf = _load("campaign_figures", "campaign_figures.py")
    import tempfile

    def report(mode, shift):
        rows = [{"sample_id": f"A.dev.{i}", "mode": mode, "error": "", "gold_answers": [], "latency_ms": 1.0, "retrieval_meta": {
            "tutor_scores": {"correction_hit": min(1.0, (i % 4) / 4 + shift), "concept_mention": float((i + (shift > 0)) % 2)},
            "llm_usage": {"calls": 2, "total_tokens": 800, "http_ms": 100, "prompt_tokens": 600, "completion_tokens": 200, "cached_tokens": 0, "wall_ms": 100, "by_role": {}}}} for i in range(40)]
        return {"observations": rows}

    with tempfile.TemporaryDirectory() as d:
        pngs = cf.tutor_figures("tutor", [report("tutor_kg_off", 0.0), report("tutor_kg_on", 0.2)], Path(d))
        assert sorted(p.name for p in pngs) == ["kg_tutor_arms.png", "kg_tutor_paired.png"]
