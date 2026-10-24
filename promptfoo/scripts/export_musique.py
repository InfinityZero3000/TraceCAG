"""Materialize the deterministic Promptfoo MuSiQue smoke-test cases."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from benchmark.tracecag_bench.catalog import get_dataset
from benchmark.tracecag_bench.datasets.public_qa import load_public_qa


SAMPLE_COUNT = 20
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "tests" / "musique_hipporag_smoke.yaml"

ASSERTIONS = [
    {
        "type": "python",
        "value": "file://assertions/quality.py:score_f1",
        "metric": "F1",
    },
    {
        "type": "python",
        "value": "file://assertions/quality.py:score_em",
        "metric": "EM",
    },
    {
        "type": "python",
        "value": "file://assertions/quality.py:require_nonempty",
        "metric": "NonEmpty",
    },
]


def build_tests(samples: Sequence[Any]) -> list[dict[str, Any]]:
    """Convert exactly 20 validated public-QA samples to Promptfoo cases."""
    if len(samples) != SAMPLE_COUNT:
        raise ValueError(f"expected exactly 20 samples, got {len(samples)}")

    tests: list[dict[str, Any]] = []
    for index, sample in enumerate(samples):
        sample_id = str(sample.sample_id)
        question = str(sample.question).strip()
        if not question:
            raise ValueError(f"sample {sample_id or index} has an empty question")

        raw_answers = tuple(sample.answers)
        if not raw_answers or any(not str(answer).strip() for answer in raw_answers):
            raise ValueError(f"sample {sample_id or index} has an empty answer")
        answers = [str(answer).strip() for answer in raw_answers]

        tests.append(
            {
                "description": f"MuSiQue {sample_id}",
                "vars": {
                    "sample_id": sample_id,
                    "question": question,
                    "answers_json": json.dumps(answers, ensure_ascii=False),
                },
                "assert": [dict(assertion) for assertion in ASSERTIONS],
            }
        )
    return tests


def export(destination: Path = DEFAULT_OUTPUT) -> list[dict[str, Any]]:
    """Load the canonical sample and write it as a deterministic YAML document."""
    spec = get_dataset("musique_hipporag")
    samples = load_public_qa(
        spec.path,
        dataset="musique_hipporag",
        n=20,
        seed=42,
    )
    tests = build_tests(samples)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        yaml.safe_dump(tests, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return tests


def main() -> int:
    tests = export()
    print(f"Wrote {len(tests)} tests to {DEFAULT_OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
