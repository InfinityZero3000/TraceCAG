"""The published baseline must be the published recipe, or its F1 calibrates nothing.

Prompt, answer extraction and the scorer are pinned to HippoRAG's own code
(OSU-NLP-Group/HippoRAG@1438aba, MIT; notes in sources/research_20261014_hipporag2_standard_rag_recipe.json).
"""
import hashlib
import sys
from pathlib import Path

import importlib.util

AI_SERVICE = Path(__file__).resolve().parents[3]
BENCH = AI_SERVICE / "model-development" / "benchmark"
for path in (AI_SERVICE, BENCH):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

# By file path: in this tree `benchmark` resolves to benchmark/benchmark.py, not the package.
_spec = importlib.util.spec_from_file_location("published_baseline", BENCH / "published_baseline.py")
pb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pb)
from tracecag_bench.metrics.text import token_f1  # noqa: E402


def test_the_vendored_prompt_is_untouched():
    assert hashlib.sha256(pb.TEMPLATE_FILE.read_bytes()).hexdigest() == pb.TEMPLATE_SHA256


def test_messages_follow_upstream_standard_rag():
    msgs = pb.build_messages("Who?", ["T1\ntext one", "T2\ntext two"])
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[-1]["content"] == "Wikipedia Title: T1\ntext one\n\nWikipedia Title: T2\ntext two\n\nQuestion: Who?\nThought: "
    # Upstream renders every item through string.Template, so the demo's "$$94 million" is "$94 million".
    assert "Budget $94 million" in msgs[1]["content"] and "$$" not in msgs[1]["content"]
    assert msgs[2]["content"].endswith("Answer: 1862.")


def test_closed_book_prompt_has_no_passages():
    assert pb.build_messages("Who?", [])[-1]["content"] == "Question: Who?\nThought: "


def test_answer_extraction_matches_upstream():
    assert pb.extract_answer("So it is X.\nAnswer: 1862.") == ("1862.", True)
    assert pb.extract_answer("no marker here") == ("no marker here", False)
    # upstream split()[1] stops at a second marker
    assert pb.extract_answer("a Answer: first Answer: second") == ("first", True)


def test_benchmark_f1_agrees_with_hipporags_scorer_on_ascii():
    cases = [("The Beatles", "Beatles"), ("J.R.R. Tolkien", "JRR Tolkien"), ("an apple a day", "apple"),
             ("U.S.A.", "USA"), ("1862.", "1862"), ("Warner Music Group", "warner music")]
    for pred, gold in cases:
        assert abs(token_f1(pred, (gold,)) - pb.hipporag_f1(pred, [gold])) < 1e-12, (pred, gold)


def test_recall_at_k_is_the_share_of_gold_passages_found():
    assert pb.recall_at_k(["a", "b", "c"], {"a", "z"}) == 0.5
    assert pb.recall_at_k(["a"], set()) == 0.0


def test_an_answer_is_reused_only_for_a_byte_identical_prompt():
    prev = {"error": "", "retrieved_ids": ["a", "b", "c"]}
    assert pb.reusable(prev, ["a", "b", "c"])
    assert not pb.reusable(prev, ["a", "c", "b"])          # same passages, different order: different prompt
    assert not pb.reusable({**prev, "error": "no response"}, ["a", "b", "c"])
    assert not pb.reusable(None, ["a", "b", "c"])


def test_embedding_spot_check_catches_a_corrupted_row():
    import numpy as np

    from tracecag_bench.corpus import embeddings_agree

    good = np.eye(3)
    assert embeddings_agree(good, good)
    broken = good.copy()
    broken[1] = [0.6, 0.8, 0.0]                              # cosine 0.0 to the true row 1
    assert not embeddings_agree(broken, good)


def _u(total, calls=1):
    return {"calls": calls, "prompt_tokens": total - 10, "completion_tokens": 10, "total_tokens": total, "cached_tokens": 0,
            "http_ms": 900, "wall_ms": 950, "by_role": {"reader": {"calls": calls, "total_tokens": total}}, "source": "provider"}


def test_forced_variant_costs_the_base_call_plus_the_extra_turn():
    merged = pb.merge_usage(_u(2500), {**_u(300), "by_role": {"force": {"calls": 1, "total_tokens": 300}}})
    assert merged["calls"] == 2 and merged["total_tokens"] == 2800 and merged["http_ms"] == 1800
    assert merged["by_role"] == {"reader": {"calls": 1, "total_tokens": 2500}, "force": {"calls": 1, "total_tokens": 300}}


def test_an_unmeasured_call_makes_the_merged_cost_unmeasured_not_partial():
    # A row copied from an older report (`--reuse-from`) has no ledger. Summing only the forced turn would report ~300
    # tokens for a question that cost ~2,800.
    assert pb.merge_usage(None, _u(300)) is None
    assert pb.merge_usage(_u(2500), None) is None


def test_hipporag_retrieval_usage_merges_with_the_readers_into_one_per_question_cost():
    proxy = {"calls": 3, "failed": 0, "prompt_tokens": 1500, "completion_tokens": 120, "total_tokens": 1620, "http_ms": 2400,
             "by_kind": {"other": {"calls": 3, "prompt_tokens": 1500, "completion_tokens": 120, "total_tokens": 1620, "http_ms": 2400, "failed": 0}}}
    retrieval = pb.proxy_usage_to_ledger(proxy)
    assert retrieval["total_tokens"] == 1620 and "hipporag_other" in retrieval["by_role"] and retrieval["calls"] == 3
    merged = pb.merge_usage(retrieval, _u(2500))
    assert merged["calls"] == 4 and merged["total_tokens"] == 4120  # retrieval's LLM calls + the reader call: both are this question's cost
    # A retrieval that made no LLM call (it fell back to dense retrieval) is not a measured cost of zero for the merge.
    assert pb.proxy_usage_to_ledger({"calls": 0}) is None and pb.proxy_usage_to_ledger(None) is None


def test_cag_context_sweep_changes_only_the_context_and_keeps_existing_profiles_valid():
    from tracecag_bench.catalog import MODES, PROFILES, fairness_report

    sweep = fairness_report([MODES[m] for m in PROFILES["cag_context_sweep"]])
    assert sweep["all_attributable"] and {tuple(c["varying"]) for c in sweep["comparisons"]} == {("shortlist",)}
    assert not sweep["parents_not_in_run"]
    # cag_longcontext is still the root of the original profiles: adding the sweep must not have re-parented it.
    assert not MODES["cag_longcontext"].compare_to
    assert fairness_report([MODES[m] for m in PROFILES["fair_compare"]])["all_attributable"]


def test_the_final_configuration_has_a_cache_twin_that_differs_only_in_cache_policy():
    from tracecag_bench.catalog import MODES, PROFILES, fairness_report

    report = fairness_report([MODES[m] for m in PROFILES["final_system_cache"]])
    assert report["all_attributable"] and {tuple(c["varying"]) for c in report["comparisons"]} == {("cache_policy",)}


def test_a_checkpointed_answer_comes_back_only_for_the_request_that_produced_it(tmp_path):
    """A run cut off by the day's quota asks only what is missing next time; a failure is never saved as an answer."""
    path = tmp_path / "unit.jsonl"
    msgs = pb.build_messages("Who?", ["Doc A"])
    key = pb.checkpoint_key(msgs, 1000, "qwen/qwen3.8-27b")
    assert key != pb.checkpoint_key(pb.build_messages("Who?", ["Doc B"]), 1000, "qwen/qwen3.8-27b")   # other passages
    assert key != pb.checkpoint_key(msgs, 320, "qwen/qwen3.8-27b")                                    # other token cap
    assert key != pb.checkpoint_key(msgs, 1000, "other/model")                                        # other reader

    row = {"mode": "ours", "sample_id": "q1", "answer": "Paris", "error": ""}
    assert pb.save_checkpoint(path, key, row)["checkpoint_key"] == key
    pb.save_checkpoint(path, key, {**row, "sample_id": "q2", "error": "no response"})
    with path.open("a") as fh:
        fh.write('{"mode": "ours", "sample_id": "q3"')             # killed mid-write
    assert pb.save_checkpoint(None, key, row) == row                  # no checkpoint configured: a no-op

    restored = pb.load_checkpoint(path)
    assert set(restored) == {("ours", "q1", key)} and restored[("ours", "q1", key)]["answer"] == "Paris"
    pb.save_checkpoint(path, key, {**row, "sample_id": "q4"})         # the torn line did not swallow the next one
    assert ("ours", "q4", key) in pb.load_checkpoint(path)
    assert pb.load_checkpoint(tmp_path / "missing.jsonl") == {} and pb.load_checkpoint(None) == {}
