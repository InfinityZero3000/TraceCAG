"""Abstention is strictly dominated on this benchmark, so it must be ablatable.

Measured on 200 MuSiQue questions (think200b.json, now inside the `runs.tar.gz` next to it): zero questions have
"unknown" as a gold answer, 76 of 200 answers were "unknown" and scored 0, and
the 124 that were not scored F1 0.581. Under token-F1 a guess that shares one
token with the gold beats abstaining, so the prompt must be able to withhold
the escape hatch -- and the arm that does must differ in exactly that field.
"""
import json
import sys
from pathlib import Path

AI_SERVICE = Path(__file__).resolve().parents[3]
if str(AI_SERVICE) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE))
BENCH = AI_SERVICE / "model-development" / "benchmark"
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

from tracecag_bench.catalog import MODES, get_dataset  # noqa: E402
from tracecag_bench.datasets.public_qa import load_public_qa  # noqa: E402


def test_the_guess_arm_differs_in_exactly_one_field():
    child, parent = MODES["rag_topk_ircot_think_guess"], MODES["rag_topk_ircot_think"]
    a, b = parent.comparable_fields(), child.comparable_fields()
    varying = {k for k in a if str(a[k]) != str(b.get(k))}
    assert varying == {"allow_abstain"}, f"expected only `allow_abstain`, got {varying}"


def test_abstention_is_never_the_gold_answer():
    """The premise, checked on the datasets themselves: if one ever answers "unknown", this arm is wrong."""
    import pytest

    golds = []
    for name in ("musique", "musique_mixed", "musique_hipporag"):
        path = get_dataset(name).path
        if path.exists():
            golds += [a.strip().lower() for q in load_public_qa(path, dataset=name, n=None, seed=42) for a in q.answers]
    if not golds:
        pytest.skip("no MuSiQue dataset present")
    assert "unknown" not in golds, "a gold answer IS 'unknown' -- abstaining can be correct"


def test_abstaining_scores_zero_while_a_partial_guess_does_not():
    from tracecag_bench.metrics.text import token_f1

    gold = ("U.S. Marshal Rooster Cogburn",)
    assert token_f1("unknown", gold) == 0.0
    assert token_f1("Rooster Cogburn", gold) > 0.5, "partial overlap must beat abstaining"


def test_the_fair_baselines_read_like_the_system_and_differ_from_it_only_in_method():
    """`rag_topk` and `cag_longcontext` answered "unknown" to 58% and 70% of 500 questions, so a gap to the system was
    mostly policy. The fair arms share its reader policy; what is left between them and the system is the method."""
    def varying(a, b):
        fa, fb = MODES[a].comparable_fields(), MODES[b].comparable_fields()
        return {k for k in fa if str(fa[k]) != str(fb.get(k))}

    for arm in ("rag_topk_think_guess", "cag_longcontext_think_guess"):
        assert varying(arm, MODES[arm].compare_to) and len(varying(arm, MODES[arm].compare_to)) == 1
    assert varying("rag_topk_think_guess", "cag_longcontext_think_guess") == {"read_all"}
    assert varying("rag_topk_think_guess", "rag_topk_ircot_think_guess_cx") == {"enable_ircot", "ircot_corpus"}
    for arm in ("rag_topk_think_guess", "cag_longcontext_think_guess"):
        system = MODES["rag_topk_ircot_think_guess_cx"]
        assert (MODES[arm].reasoning, MODES[arm].allow_abstain, MODES[arm].reasoning_budget) == \
            (system.reasoning, system.allow_abstain, system.reasoning_budget)
