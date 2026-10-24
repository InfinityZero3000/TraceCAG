from __future__ import annotations

import json
from typing import Any, Callable

from benchmark.tracecag_bench.metrics.text import exact_match, token_f1


def _accepted_answers(context: dict[str, Any]) -> tuple[str, ...]:
    try:
        encoded = context["vars"]["answers_json"]
    except (KeyError, TypeError):
        raise ValueError("missing context.vars.answers_json") from None

    if not isinstance(encoded, str):
        raise ValueError("answers_json must be a JSON string")

    try:
        answers = json.loads(encoded)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("answers_json is not valid JSON") from exc

    if (
        not isinstance(answers, list)
        or not answers
        or any(not isinstance(answer, str) or not answer.strip() for answer in answers)
    ):
        raise ValueError("answers_json must contain a non-empty array of non-empty strings")

    return tuple(answers)


def _score(
    output: Any,
    context: dict[str, Any],
    *,
    metric: str,
    scorer: Callable[[str, tuple[str, ...]], float],
) -> dict[str, Any]:
    try:
        answers = _accepted_answers(context)
    except ValueError as exc:
        return {
            "pass": True,
            "score": 0.0,
            "reason": f"{metric}: invalid answers_json ({exc})",
        }

    prediction = output if isinstance(output, str) else ""
    score = float(scorer(prediction, answers))
    return {
        "pass": True,
        "score": score,
        "reason": f"{metric}: {score:.4f}",
    }


def score_f1(output: Any, context: dict[str, Any]) -> dict[str, Any]:
    return _score(output, context, metric="F1", scorer=token_f1)


def score_em(output: Any, context: dict[str, Any]) -> dict[str, Any]:
    return _score(output, context, metric="EM", scorer=exact_match)


def require_nonempty(output: Any, context: dict[str, Any]) -> dict[str, Any]:
    del context
    is_nonempty = isinstance(output, str) and bool(output.strip())
    return {
        "pass": is_nonempty,
        "score": float(is_nonempty),
        "reason": (
            "NonEmpty: response contains text"
            if is_nonempty
            else "NonEmpty: response is empty"
        ),
    }
