"""An arm's declared `reasoning` must reach the provider payload.

`_throttled_post_json` used to inject `reasoning_effort: "none"` for every Groq
request unconditionally, so a caller could not turn thinking on even on purpose.
The benchmark reader answers multi-hop questions, and the window sweep ruled
retrieval out as the binding constraint -- coverage rose 0.235 to 0.440 while F1
fell 0.294 to 0.252 -- so the reader's own reasoning is what is left to test.
"""
import sys
from pathlib import Path

AI_SERVICE = Path(__file__).resolve().parents[3]
if str(AI_SERVICE) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE))
BENCH = AI_SERVICE / "model-development" / "benchmark"
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

from api.services.trace_cag.llm_client import _qwen_reasoning_overrides  # noqa: E402
from tracecag_bench.catalog import MODES  # noqa: E402

QWEN = "qwen/qwen3.8-27b"


def _inject(payload: dict) -> dict:
    """The branch `_throttled_post_json` applies before posting."""
    if "reasoning_effort" not in payload:
        return {**payload, **_qwen_reasoning_overrides(str(payload.get("model") or ""))}
    return payload


def test_an_explicit_effort_survives_the_injection():
    out = _inject({"model": QWEN, "reasoning_effort": "default"})
    assert out["reasoning_effort"] == "default", "the blanket injection overwrote the caller"


def test_absent_effort_still_defaults_to_none():
    """Production chat relies on this; qwen writes <think> into content without it."""
    assert _inject({"model": QWEN})["reasoning_effort"] == "none"


def test_non_qwen_models_are_untouched():
    assert "reasoning_effort" not in _inject({"model": "openai/gpt-oss-20b"})


def test_the_reasoning_arm_differs_from_its_parent_in_one_field():
    child, parent = MODES["rag_topk_ircot_think"], MODES["rag_topk_ircot"]
    a, b = parent.comparable_fields(), child.comparable_fields()
    varying = {k for k in a if str(a[k]) != str(b.get(k))}
    assert varying == {"reasoning"}, f"expected only `reasoning` to vary, got {varying}"
