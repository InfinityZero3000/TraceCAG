from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

from promptfoo.scripts import export_musique


@dataclass(frozen=True)
class FakeSample:
    sample_id: str
    question: str
    answers: tuple[str, ...]


def _samples(count: int = 20) -> list[FakeSample]:
    return [
        FakeSample(
            sample_id=f"sample-{index:02d}",
            question=f"Question {index}?",
            answers=(f"Answer {index}", f"Alias {index}"),
        )
        for index in range(count)
    ]


def test_build_tests_emits_exactly_twenty_stable_promptfoo_cases() -> None:
    samples = _samples()

    first = export_musique.build_tests(samples)
    second = export_musique.build_tests(samples)

    assert first == second
    assert len(first) == 20
    assert [case["vars"]["sample_id"] for case in first] == [
        sample.sample_id for sample in samples
    ]
    for index, case in enumerate(first):
        assert case["description"] == f"MuSiQue sample-{index:02d}"
        assert case["vars"] == {
            "sample_id": f"sample-{index:02d}",
            "question": f"Question {index}?",
            "answers_json": json.dumps(
                [f"Answer {index}", f"Alias {index}"], ensure_ascii=False
            ),
        }
        assert case["assert"] == [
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
        assert "run_nonce" not in case["vars"]


def test_export_uses_exact_dataset_loader_contract(monkeypatch, tmp_path: Path) -> None:
    samples = _samples()
    dataset_path = tmp_path / "validation.jsonl"
    calls: list[tuple] = []

    class Spec:
        path = dataset_path

    def fake_get_dataset(name: str):
        calls.append(("get_dataset", name))
        return Spec()

    def fake_load_public_qa(path, *, dataset, n, seed):
        calls.append(("load_public_qa", path, dataset, n, seed))
        return samples

    monkeypatch.setattr(export_musique, "get_dataset", fake_get_dataset)
    monkeypatch.setattr(export_musique, "load_public_qa", fake_load_public_qa)
    destination = tmp_path / "tests.yaml"

    exported = export_musique.export(destination)

    assert calls == [
        ("get_dataset", "musique_hipporag"),
        ("load_public_qa", dataset_path, "musique_hipporag", 20, 42),
    ]
    assert exported == export_musique.build_tests(samples)
    assert yaml.safe_load(destination.read_text(encoding="utf-8")) == exported


def test_script_runs_from_repository_root() -> None:
    repository_root = Path(__file__).resolve().parents[2]

    result = subprocess.run(
        [sys.executable, "promptfoo/scripts/export_musique.py"],
        cwd=repository_root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "Wrote 20 tests" in result.stdout


@pytest.mark.parametrize("count", [0, 19])
def test_build_tests_rejects_fewer_than_twenty_samples(count: int) -> None:
    with pytest.raises(ValueError, match="exactly 20"):
        export_musique.build_tests(_samples(count))


@pytest.mark.parametrize(
    ("replacement", "message"),
    [
        (FakeSample("sample-00", "   ", ("answer",)), "empty question"),
        (FakeSample("sample-00", "question", ()), "empty answer"),
        (FakeSample("sample-00", "question", ("   ",)), "empty answer"),
    ],
)
def test_build_tests_rejects_empty_questions_or_answers(
    replacement: FakeSample, message: str
) -> None:
    samples = _samples()
    samples[0] = replacement

    with pytest.raises(ValueError, match=message):
        export_musique.build_tests(samples)
