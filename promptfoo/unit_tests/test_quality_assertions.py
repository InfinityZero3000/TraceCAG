from __future__ import annotations

import math

import pytest

from promptfoo.assertions.quality import require_nonempty, score_em, score_f1


def _context(*answers: str) -> dict:
    import json

    return {"vars": {"answers_json": json.dumps(list(answers))}}


def test_scores_against_all_accepted_answers_with_repository_normalization() -> None:
    context = _context("London", "The City of Light")

    em_result = score_em("city of light!", context)
    f1_result = score_f1("city of light!", context)

    assert em_result == {
        "pass": True,
        "score": 1.0,
        "reason": "EM: 1.0000",
    }
    assert f1_result == {
        "pass": True,
        "score": 1.0,
        "reason": "F1: 1.0000",
    }


def test_f1_reports_partial_overlap_without_failing_the_assertion() -> None:
    result = score_f1("red blue", _context("red green blue"))

    assert result["pass"] is True
    assert result["score"] == pytest.approx(0.8)
    assert result["reason"] == "F1: 0.8000"


def test_exact_match_is_informational_when_the_answer_does_not_match() -> None:
    result = score_em("Paris", _context("London"))

    assert result == {
        "pass": True,
        "score": 0.0,
        "reason": "EM: 0.0000",
    }


@pytest.mark.parametrize(
    "answers_json",
    [
        "not-json",
        '"Paris"',
        "{}",
        "[]",
        '["Paris", 7]',
        '["Paris", "   "]',
    ],
)
@pytest.mark.parametrize("scorer", [score_em, score_f1])
def test_malformed_answers_are_reported_as_informational_zero_scores(
    scorer, answers_json: str
) -> None:
    result = scorer("Paris", {"vars": {"answers_json": answers_json}})

    assert result["pass"] is True
    assert result["score"] == 0.0
    assert math.isfinite(result["score"])
    assert "invalid answers_json" in result["reason"]


@pytest.mark.parametrize("context", [{}, {"vars": {}}, {"vars": None}])
def test_missing_answers_are_reported_as_informational_zero_scores(context: dict) -> None:
    result = score_f1("Paris", context)

    assert result["pass"] is True
    assert result["score"] == 0.0
    assert "invalid answers_json" in result["reason"]


@pytest.mark.parametrize("output", ["", "   \n\t", None])
def test_nonempty_gate_rejects_empty_output(output) -> None:
    result = require_nonempty(output, {})

    assert result["pass"] is False
    assert result["score"] == 0.0
    assert result["reason"] == "NonEmpty: response is empty"


def test_nonempty_gate_accepts_text_output() -> None:
    result = require_nonempty("  Paris  ", {})

    assert result == {
        "pass": True,
        "score": 1.0,
        "reason": "NonEmpty: response contains text",
    }
