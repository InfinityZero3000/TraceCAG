"""Cache arms run as one fixed learner (the gate refuses anonymous requests); F1 arms keep the anonymous call. 0 tokens."""
import asyncio
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[1]
for path in (BENCH, BENCH.parent.parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from api.core.config import settings  # noqa: E402
from tracecag_bench.catalog import MODES  # noqa: E402
from tracecag_bench.runtime.ai_service import BENCH_LEARNER_ID, AIServiceRuntime  # noqa: E402
from tracecag_bench.schemas import ContextDocument, DriftRequest, PublicQASample  # noqa: E402


class _Pipeline:
    def __init__(self):
        self.calls = []

    async def analyze(self, **kwargs):
        self.calls.append({**kwargs, "learner_state_mode": settings.LEARNER_STATE_MODE})
        return {"tutor_response": "x"}


@pytest.fixture()
def runtime(monkeypatch):
    monkeypatch.setattr(settings, "SECRET_KEY", "test-secret")
    monkeypatch.setattr(settings, "LEARNER_STATE_MODE", "read")
    pipeline = _Pipeline()
    return AIServiceRuntime(pipeline=pipeline), pipeline


def _sample():
    return PublicQASample(
        sample_id="s1", dataset="musique_hipporag", question="Who?", answers=("A",),
        context_docs=(ContextDocument("d1", "T", "text"),), supporting_titles=("T",),
    )


def _drift():
    return DriftRequest(
        request_id="r1", query="Who?", expected_output="A", expected_route="reuse",
        safety_label="safe", drift_type="none", state={"level": "B1"},
    )


def test_run_drift_passes_bench_learner_with_learner_state_pinned_off(runtime):
    rt, pipeline = runtime
    asyncio.run(rt.run_drift(_drift(), MODES["tracecag_cached"], session_id="s", generation_policy="auto"))

    assert pipeline.calls[0]["user_id"] == BENCH_LEARNER_ID
    assert pipeline.calls[0]["learner_state_mode"] == "off"
    assert settings.LEARNER_STATE_MODE == "read"


def test_public_qa_passes_a_learner_only_when_the_cache_is_on(runtime):
    rt, pipeline = runtime
    kwargs = dict(session_id="s", generation_policy="auto", evidence_mode="candidate_pool", is_warm=False)

    asyncio.run(rt.run_public_qa(_sample(), MODES["rag_topk"], **kwargs))
    asyncio.run(rt.run_public_qa(_sample(), MODES["tracecag_cached"], **kwargs))

    off, on = pipeline.calls
    assert "user_id" not in off and off["learner_state_mode"] == "read"
    assert on["user_id"] == BENCH_LEARNER_ID and on["learner_state_mode"] == "off"
    assert settings.LEARNER_STATE_MODE == "read"


def test_cache_arm_without_a_scope_secret_stops_the_run(runtime, monkeypatch):
    rt, pipeline = runtime
    monkeypatch.setattr(settings, "SECRET_KEY", "")
    monkeypatch.setattr(settings, "LEARNER_STATE_INTERNAL_TOKEN", "")

    with pytest.raises(RuntimeError, match="SECRET_KEY"):
        asyncio.run(rt.run_drift(_drift(), MODES["tracecag_cached"], session_id="s", generation_policy="auto"))
    assert pipeline.calls == []
