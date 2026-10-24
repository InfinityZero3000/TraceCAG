"""A run's report must be renderable as figures, including the paired-delta forest.

The producer (`figure_summary.py`) grew four config keys on 2026-07-15 while the
renderer (`scripts/benchmark_figures.py`) kept checking nine, so every real report
failed `configuration hash mismatch` and no figure was written for months. The
renderer's own tests built their summaries with the renderer's own hash, so they
stayed green.
"""
import sys
from pathlib import Path

AI_SERVICE = Path(__file__).resolve().parents[3]
for path in (AI_SERVICE, AI_SERVICE / "model-development" / "benchmark", AI_SERVICE / "model-development" / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import benchmark_figures as renderer  # noqa: E402
from tracecag_bench.reporting import figure_summary as producer  # noqa: E402
from tracecag_bench.reporting.paired import paired_deltas  # noqa: E402


def test_renderer_and_producer_hash_the_same_keys():
    assert renderer.CONFIG_KEYS == producer.CONFIG_FIELDS


def test_a_produced_summary_renders_the_forest(tmp_path):
    dataset = tmp_path / "d.jsonl"
    dataset.write_text('{"id": "q0"}\n')
    obs = [
        {"mode": m, "sample_id": f"q{i}", "answer": a, "gold_answers": ["paris"]}
        for i in range(30)
        for m, a in (("a", "rome"), ("b", "paris" if i < 20 else "rome"))
    ]
    fair = {"comparisons": [{"from": "a", "to": "b", "varying": {"ircot_corpus": ["False", "True"]}, "attributable": True}]}
    summary = producer.build_figure_summary(
        result={"figure_metrics": {"methods": [], "paired_deltas": paired_deltas(obs, fair)}, "observations": obs},
        config={"model": "m", "provider": "groq", "modes": ["a", "b"]},
        dataset_path=dataset, dataset_id="publicqa_test", run_id="r", stage_id="final", suite_id="publicqa_test",
    )
    manifest = renderer.publish_figures(summary, tmp_path / "figs", finalized=True)
    forest = next(f for f in manifest["figures"] if f["figure_id"] == "paired_delta_forest")
    assert forest["status"] == "ready"
    assert (tmp_path / "figs" / forest["artifacts"]["png"]["filename"]).stat().st_size > 5_000
