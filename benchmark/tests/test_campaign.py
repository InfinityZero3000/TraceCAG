"""The campaign must never start a step it cannot finish inside the day's quota, and must carry on by itself.

A step that dies half way through a day's last tokens wastes everything it spent, and an unattended 10-day run
cannot ask anyone what to do. These tests pin the rules: budget = live organizations x 200k x reserve, a step only
starts if it still fits, a failed step waits for the next session, a failed HippoRAG gate blocks what depends on it,
and a restart resumes from the state file. The daemon is driven by a virtual clock, so no quota is spent.
"""
import asyncio
import importlib.util
import json
import re
import sys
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
            assert args.command in ("public-qa", "drift-safety")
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


def test_a_step_that_keeps_failing_is_marked_failed_and_does_not_stop_the_others(tmp_path):
    units = [unit("bad", 100_000, retries=1), unit("good", 100_000)]
    c, state = make(tmp_path, units)

    async def always(u, est):
        return (1, 50_000, "exit 1") if u["id"] == "bad" else (0, 90_000, "ok")

    c._simulate = always
    asyncio.run(drive(c))
    assert state.data["units"]["bad"]["status"] == camp.FAILED and state.data["units"]["good"]["status"] == camp.DONE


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
    reopened = camp.State(tmp_path / "state.json", manifest(units))
    assert reopened.data["units"]["u3"]["status"] == camp.PENDING
    assert all(reopened.data["units"][k]["status"] == camp.DONE for k in finished if k != "u3")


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
