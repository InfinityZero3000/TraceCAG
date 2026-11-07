"""The cost / speed / accuracy table must say what it cannot say, and agree with the run's own summary.

CLAUDE.md section 0 makes the three axes the thesis. The failure these tests guard against is a table
that prints a number where nothing was measured: an arm with no per-call ledger shown as "0 tokens",
a wall time taken under concurrency presented as a latency, or an F1 that differs from the run summary
because unanswered questions were dropped instead of scored zero.
"""
import gzip
import json
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[1]
for path in (BENCH, BENCH.parent.parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from tracecag_bench.reporting import three_axis as ta  # noqa: E402
from tracecag_bench.reporting.paired import comparison_pairs  # noqa: E402
from tracecag_bench.reporting import paired  # noqa: E402

ARCHIVE = BENCH.parent / "writing_outputs" / "20261005_f1_literature_survey" / "data" / "published_baseline_all.json.gz"


def usage(total, calls=1, http=1000):
    return {"calls": calls, "prompt_tokens": total - 10, "completion_tokens": 10, "total_tokens": total, "http_ms": http, "wall_ms": http + 5, "source": "provider", "by_role": {}}


def row(mode, sid, answer, *, total=None, ledger=None, cache_hit=False, error="", warm=False, latency=None):
    r = {"mode": mode, "sample_id": sid, "answer": answer, "gold_answers": ["paris"], "error": error, "is_warm": warm, "cache_hit": cache_hit}
    if total is not None:
        r["total_tokens"] = total
    if ledger is not None:
        r["retrieval_meta"] = {"llm_usage": ledger}
    if latency is not None:
        r["latency_ms"] = latency
    return r


def test_cost_source_is_named_not_guessed():
    assert ta.question_cost(row("a", "q", "x", ledger=usage(900)))["source"] == ta.MEASURED
    assert ta.question_cost(row("a", "q", "x", total=626)) == {"tokens": 626.0, "calls": None, "http_ms": None, "source": ta.RECORDED}
    assert ta.question_cost({**row("a", "q", "x", total=75), "usage_source": "estimated"})["source"] == ta.ESTIMATED
    assert ta.question_cost(row("a", "q", "x"))["source"] == ta.MISSING
    # A cache hit made no provider call: zero tokens is a measurement, and must not be called missing.
    assert ta.question_cost(row("a", "q", "x", cache_hit=True)) == {"tokens": 0.0, "calls": 0, "http_ms": 0.0, "source": ta.MEASURED}


def test_the_ledger_total_wins_over_the_recorded_last_call():
    # The bridge call is in the ledger and not in total_tokens: 994 recorded vs 1,800 real in the first measurement.
    r = row("a", "q", "x", total=994, ledger=usage(1794, calls=2))
    assert ta.question_cost(r)["tokens"] == 1794.0 and ta.question_cost(r)["calls"] == 2


def test_unanswered_questions_count_as_zero_like_the_run_summary():
    rows = [row("a", f"q{i}", "paris", ledger=usage(600)) for i in range(9)] + [row("a", "q9", "", error="no response")]
    arm = ta.arm_summary(rows, concurrency=1)
    assert arm["n"] == 10 and arm["errors"] == 1
    assert arm["f1"]["mean"] == pytest.approx(0.9)  # not 1.0: dropping the failure would reward failing
    assert arm["valid"] is False  # 10% unanswered is above the 5% bar


def test_wall_time_is_a_latency_only_when_one_question_ran_at_a_time():
    rows = [row("a", f"q{i}", "paris", ledger=usage(600), latency=8000 + i) for i in range(5)]
    assert ta.arm_summary(rows, concurrency=1)["wall_ms"]["is_latency"] is True
    assert ta.arm_summary(rows, concurrency=7)["wall_ms"]["is_latency"] is False
    assert ta.arm_summary(rows, concurrency=None)["wall_ms"]["is_latency"] is False
    assert ta.arm_summary(rows, concurrency=7)["provider_ms"]["p50"] == 1000  # provider time does not depend on concurrency


def test_an_arm_without_a_ledger_has_no_cost_or_provider_time():
    arm = ta.arm_summary([row("b", f"q{i}", "paris") for i in range(5)], concurrency=1)
    assert arm["cost_source"] == ta.MISSING and "tokens_per_question" not in arm and "provider_ms" not in arm


def test_paired_cost_delta_is_signed_and_needs_both_arms_measured():
    rows = []
    for i in range(30):
        rows += [row("rag", f"q{i}", "rome", ledger=usage(600)), row("sys", f"q{i}", "paris" if i < 20 else "rome", ledger=usage(1800, calls=2))]
        rows.append(row("blind", f"q{i}", "paris"))  # a third arm with no ledger
    table = ta.three_axis_table(rows, {"baseline": "rag", "comparisons": []}, 1)
    pairs = {p["to"]: p for p in table["paired"]}
    assert pairs["sys"]["tokens"]["mean_delta"] == pytest.approx(1200.0) and pairs["sys"]["tokens"]["ratio"] == pytest.approx(3.0)
    assert pairs["sys"]["f1"]["mean_delta"] > 0 and pairs["sys"]["f1"]["ci_low"] > 0
    assert pairs["blind"]["tokens"] is None and pairs["blind"]["http_ms"] is None  # unmeasured, not zero
    assert any("cost:" in n for n in table["notes"])


def test_paired_axes_use_the_same_pairs_as_the_f1_forest():
    fair = {"baseline": "a", "comparisons": [{"from": "a", "to": "b", "varying": {"x": ["0", "1"]}, "attributable": True}]}
    assert comparison_pairs(fair, ["a", "b", "c"]) == [("a", "b", {"x": ["0", "1"]}, True), ("a", "c", {}, False)]


def test_markdown_renders_missing_values_as_na():
    rows = [row("rag", f"q{i}", "paris", total=626, latency=8000) for i in range(6)]
    text = ta.render_markdown(ta.three_axis_table(rows, {"baseline": "rag", "comparisons": []}, 7))
    assert "recorded_last_call" in text and "n/a" in text and "no" in text.split("\n")[2]


@pytest.mark.skipif(not ARCHIVE.exists(), reason="archived baseline report not present")
def test_agrees_with_the_archived_run_summary_for_every_arm():
    report = json.loads(gzip.open(ARCHIVE, "rt").read())
    table = ta.three_axis_table(report["observations"], {"baseline": "contriever", "comparisons": []}, None)
    for arm, summary in report["summaries"].items():
        assert table["arms"][arm]["f1"]["mean"] == pytest.approx(summary["token_f1"], abs=1e-9), arm
    # The two ModeSpec arms were run before the ledger existed: their cost is the last call only, and says so.
    assert table["arms"]["rag_topk"]["cost_source"] == ta.RECORDED
    assert table["arms"]["rag_topk"]["tokens_per_question"]["mean"] == pytest.approx(626.2, abs=0.5)
    assert table["arms"]["contriever"]["cost_source"] == ta.MISSING


def test_merging_reports_counts_a_shared_arm_once_and_keeps_each_arms_concurrency():
    run = {"observations": [row("rag", f"q{i}", "paris", ledger=usage(600)) for i in range(4)], "sample_concurrency": {"rag": 1}, "fairness": {"baseline": "rag", "comparisons": []}}
    baseline = {"observations": [row("rag", f"q{i}", "rome", ledger=usage(9999)) for i in range(4)] + [row("contriever", f"q{i}", "paris", ledger=usage(2500)) for i in range(4)], "concurrency": 7}
    rows, conc, fairness = ta.merge_reports([run, baseline])
    assert len(rows) == 8 and conc == {"rag": 1, "contriever": 7} and fairness["baseline"] == "rag"
    table = ta.three_axis_table(rows, fairness, conc)
    assert table["arms"]["rag"]["tokens_per_question"]["mean"] == 600  # the first report's rows, not the copy
    assert table["arms"]["rag"]["f1"]["mean"] == 1.0


def test_one_time_index_cost_is_shown_next_to_the_per_question_table():
    rows = [row("hipporag", f"q{i}", "paris", ledger=usage(1200)) for i in range(4)]
    table = ta.three_axis_table(rows, {"baseline": "hipporag", "comparisons": []}, 1, offline={"hipporag": {"total_tokens": 16_000_000, "calls": 23_310, "failed": 12}})
    text = ta.render_markdown(table)
    assert "One-time cost of building the hipporag index: 16,000,000 tokens over 23,310 LLM calls (12 failed)" in text
    assert ta.three_axis_table(rows, {"baseline": "hipporag", "comparisons": []}, 1)["offline"] == {}


def test_paraphrases_sharing_a_sample_id_are_all_kept_in_pairing_and_merging():
    # query_clusters: four paraphrases of one cluster carry the same sample id
    rows = [{"mode": m, "sample_id": "c1", "answer": ans, "gold_answers": ["paris"]}
            for m, ans in (("a", "paris"), ("a", "rome"), ("a", "paris"), ("a", "rome"),
                           ("b", "paris"), ("b", "paris"), ("b", "paris"), ("b", "paris"))]
    deltas = paired.paired_deltas(rows, {"baseline": "a", "comparisons": [{"from": "a", "to": "b", "varying": {"x": [0, 1]}, "attributable": True}]})
    assert deltas[0]["p_value_holm"] == deltas[0]["p_value"] and deltas[0]["multiple_testing"] == "holm_family_1"
    assert deltas[0]["n"] == 4 and abs(deltas[0]["mean_delta"] - 0.5) < 1e-9
    merged, _, _ = ta.merge_reports([{"observations": rows}, {"observations": rows}])
    assert len(merged) == 8                      # each paraphrase once, the duplicate report dropped


def test_common_cuts_arms_of_different_n_to_the_questions_all_of_them_answered():
    def rep(mode, n):
        return {"observations": [{"mode": mode, "sample_id": f"q{i}", "answer": "paris", "gold_answers": ["paris"]} for i in range(n)]}
    rows, _, _ = ta.merge_reports([rep("small", 3), rep("big", 5)], common=True)
    assert sorted((r["mode"], r["sample_id"]) for r in rows) == sorted((m, f"q{i}") for m in ("small", "big") for i in range(3))
    assert len(ta.merge_reports([rep("small", 3), rep("big", 5)])[0]) == 8           # default: untouched
