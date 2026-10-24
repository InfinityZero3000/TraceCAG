"""The IRCoT gate must obey the arm's declared `enable_ircot`.

It did not. In the n=200 rerank run the gate fired on 186/200 samples for every
top-5 arm and 0/200 for `cag_longcontext`, while all four arms declared
`enable_ircot=False` -- so those arms differed in a second field that the
fairness report could not see, and `cag_longcontext - rag_topk` was not
attributable to `read_all`.
"""
import sys
from pathlib import Path

AI_SERVICE = Path(__file__).resolve().parents[3]
if str(AI_SERVICE) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE))
BENCH = AI_SERVICE / "model-development" / "benchmark"
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

from api.services.trace_cag.benchmark.qa_generation import _ircot_should_run  # noqa: E402
from tracecag_bench.catalog import MODES, PROFILES  # noqa: E402


def _state(**metadata):
    """A state the gate would otherwise say yes to: two uncovered candidates."""
    return {
        "benchmark_task": "multihop_qa",
        "user_input": "Which company made the engine of the aircraft flown by X?",
        "benchmark_metadata": {
            "context_docs": [
                {"title": "Alpha", "text": "Alpha is a town."},
                {"title": "Beta", "text": "Beta is a river."},
                {"title": "Gamma", "text": "Gamma is a plant."},
                {"title": "Delta", "text": "Delta is an engine."},
            ],
            **metadata,
        },
    }


CONTEXT = "[Alpha]\nAlpha is a town."


def test_declared_off_blocks_the_reason_call():
    ran, meta = _ircot_should_run(_state(_enable_ircot=False)["user_input"], CONTEXT, _state(_enable_ircot=False))
    assert ran is False
    assert meta["reason"] == "arm_declared_off"


def test_declared_on_reaches_the_normal_gate():
    state = _state(_enable_ircot=True)
    _, meta = _ircot_should_run(state["user_input"], CONTEXT, state)
    assert meta["reason"] != "arm_declared_off"


def test_absent_flag_leaves_production_behaviour_alone():
    state = _state()
    _, meta = _ircot_should_run(state["user_input"], CONTEXT, state)
    assert meta["reason"] != "arm_declared_off"


def test_fair_compare_declares_ircot_off_on_every_arm():
    # If one arm ever turns it on, the profile is no longer a single-field
    # comparison and this test is the place that should fail first.
    assert {MODES[name].enable_ircot for name in PROFILES["fair_compare"]} == {False}
