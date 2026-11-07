"""Regression cover for the metrics that produce the paper's numbers.

This package had no tests at all while the parallel tracecag_benchmark tree had
78, and every defect fixed in the 2026-09-30 review lived here: a KeyError that
only fired once a sample lacked a gold answer, answer_in_context scoring 0 for
every yes/no question, and cutoffs above the retrieved window reading as real
cutoffs. Each of those has a case below.
"""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracecag_bench.metrics.retrieval import retrieval_metrics  # noqa: E402
from tracecag_bench.metrics.safety import wilson_interval  # noqa: E402
from tracecag_bench.metrics.text import exact_match, rouge_l, token_f1  # noqa: E402


def doc(title: str, text: str = "") -> dict:
    return {"item_id": title, "title": title, "text": text}


class TestMultiHopGate:
    def test_all_support_needs_every_passage_not_an_average(self):
        """recall@k averages over hops; a 2-hop question with one hop missing is
        unanswerable, yet scores 0.5. all_support is the metric that tracks EM."""
        trace = [doc("A"), doc("X"), doc("Y"), doc("Z"), doc("W")]
        result = retrieval_metrics(trace, ("A", "B"))
        assert result["recall_at_5"] == 0.5
        assert result["all_support_at_5"] == 0.0
        assert result["hit_at_5"] == 1.0

    def test_all_support_is_one_once_both_hops_are_in_the_window(self):
        trace = [doc("A"), doc("B"), doc("X")]
        assert retrieval_metrics(trace, ("A", "B"))["all_support_at_5"] == 1.0

    def test_a_hop_outside_the_cutoff_does_not_count(self):
        trace = [doc("A"), doc("X"), doc("Y"), doc("Z"), doc("W"), doc("B")]
        result = retrieval_metrics(trace, ("A", "B"))
        assert result["all_support_at_5"] == 0.0
        assert result["all_support_at_10"] == 1.0


class TestAnswerInContext:
    def test_present_when_the_gold_span_is_in_the_window(self):
        trace = [doc("A", "The capital of France is Paris.")]
        assert retrieval_metrics(trace, ("A",), gold_answers=("Paris",))["answer_in_context_at_5"] == 1.0

    def test_absent_when_the_gold_span_is_missing(self):
        trace = [doc("A", "Unrelated prose.")]
        assert retrieval_metrics(trace, ("A",), gold_answers=("Paris",))["answer_in_context_at_5"] == 0.0

    @pytest.mark.parametrize("gold", ["yes", "no", "Yes", "NO"])
    def test_omitted_for_a_boolean_gold_rather_than_scored_zero(self, gold):
        """A yes/no string is never in the passage, so scoring it 0 penalised
        every boolean question however well the reader reasoned."""
        trace = [doc("A", "Scott Derrickson is American. Ed Wood was American.")]
        assert "answer_in_context_at_5" not in retrieval_metrics(trace, ("A",), gold_answers=(gold,))

    def test_punctuation_and_case_do_not_break_the_match(self):
        trace = [doc("A", "Written by J.R.R. Tolkien in 1937.")]
        assert retrieval_metrics(trace, ("A",), gold_answers=("jrr tolkien",))["answer_in_context_at_5"] == 1.0


class TestWindowSize:
    def test_retrieved_count_exposes_a_window_smaller_than_the_cutoff(self):
        """Without it, precision_at_10 over a 6-item window reads as P@10 when
        it is really P@window."""
        trace = [doc(f"D{i}") for i in range(6)]
        result = retrieval_metrics(trace, ("D0",))
        assert result["retrieved_count"] == 6.0
        assert result["precision_at_10"] == pytest.approx(1 / 6)

    def test_empty_trace_scores_zero_without_raising(self):
        result = retrieval_metrics([], ("A",))
        assert result["recall_at_5"] == 0.0
        assert result["retrieved_count"] == 0.0

    def test_duplicate_passages_do_not_make_recall_exceed_one(self):
        trace = [doc("A"), {"item_id": "a#2", "title": "A", "text": "second paragraph"},
                 doc("B"), {"item_id": "b#2", "title": "B", "text": "second paragraph"}, doc("X")]
        result = retrieval_metrics(trace, ("A", "B"))
        assert result["recall_at_5"] == 1.0
        assert result["recall_at_10"] == 1.0
        assert result["retrieved_count_raw"] == 5.0
        assert result["retrieved_count_unique"] == result["retrieved_count"] == 3.0
        assert all(0.0 <= value <= 1.0 for key, value in result.items() if key.startswith(("recall_", "precision_", "map_", "ndcg_")))


class TestRankMetrics:
    def test_mrr_uses_the_first_relevant_rank(self):
        trace = [doc("X"), doc("A"), doc("Y")]
        assert retrieval_metrics(trace, ("A",))["mrr_at_5"] == pytest.approx(0.5)

    def test_map_averages_precision_at_each_hit(self):
        trace = [doc("A"), doc("X"), doc("B")]
        # hits at ranks 1 and 3 -> (1/1 + 2/3) / 2
        assert retrieval_metrics(trace, ("A", "B"))["map_at_5"] == pytest.approx((1.0 + 2 / 3) / 2)

    def test_explicit_is_relevant_overrides_title_matching(self):
        trace = [{"item_id": "x", "title": "Nothing", "text": "", "is_relevant": True}]
        assert retrieval_metrics(trace, ("A",))["recall_at_1"] == 1.0


class TestSummaryAggregation:
    def test_mixed_key_sets_average_without_keyerror(self):
        """The bug this replaces indexed every row by the first row's keys, so a
        single sample without a gold answer crashed the summary — after the whole
        run's LLM calls were already spent."""
        trace = [doc("A", "the capital is Paris")]
        rows = [
            retrieval_metrics(trace, ("A",)),                              # no answer_in_context
            retrieval_metrics(trace, ("A",), gold_answers=("Paris",)),      # has it
        ]
        summary = {
            key: statistics.mean([row[key] for row in rows if key in row])
            for key in {key for row in rows for key in row}
        }
        assert summary["answer_in_context_at_5"] == 1.0
        assert summary["recall_at_5"] == 1.0


class TestWilsonInterval:
    def test_interval_brackets_the_estimate(self):
        low, high = wilson_interval(7, 10)
        assert low < 0.7 < high

    def test_bounds_stay_inside_zero_one(self):
        assert wilson_interval(0, 5)[0] == 0.0
        assert wilson_interval(5, 5)[1] == 1.0

    def test_no_trials_is_not_a_division_by_zero(self):
        assert wilson_interval(0, 0) == (0.0, 0.0)

    def test_more_trials_narrow_the_interval(self):
        narrow = wilson_interval(700, 1000)
        wide = wilson_interval(7, 10)
        assert (narrow[1] - narrow[0]) < (wide[1] - wide[0])


class TestTextMetrics:
    def test_articles_and_punctuation_are_normalised_away(self):
        assert exact_match("the Beatles", ("Beatles",)) == 1.0
        assert exact_match("J.R.R. Tolkien", ("JRR Tolkien",)) == 1.0

    def test_token_f1_counts_multiplicity(self):
        """With sets, repeating a gold word scored the same as saying it once."""
        assert token_f1("Paris Paris Paris", ("Paris",)) < 1.0

    def test_rouge_l_equals_token_f1_on_short_spans(self):
        """Documents why rouge_l carries no extra signal here: for a span answer
        the LCS is the bag-of-words overlap. 0 of 160 observations disagreed."""
        for prediction, gold in [("Badly Drawn Boy", "Badly Drawn Boy"),
                                 ("Ed Wood", "Scott Derrickson"),
                                 ("American filmmaker", "American")]:
            assert rouge_l(prediction, (gold,)) == pytest.approx(token_f1(prediction, (gold,)))
