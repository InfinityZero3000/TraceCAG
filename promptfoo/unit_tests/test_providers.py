from __future__ import annotations

import io
import json
import re
import threading
import urllib.error
from collections.abc import Callable
from types import SimpleNamespace
from uuid import UUID

import pytest

from promptfoo.providers import trace_cag


def _context(evaluation_id: str = "eval-1", sample_id: str = "sample-1") -> dict:
    return {"evaluationId": evaluation_id, "vars": {"sample_id": sample_id}}


class _HTTPResponse:
    def __init__(self, payload: bytes, status: int = 200) -> None:
        self.payload = payload
        self.status = status

    def read(self) -> bytes:
        return self.payload

    def getcode(self) -> int:
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        return None


class _RecordingOpener:
    def __init__(self, response_factory: Callable[[], _HTTPResponse]) -> None:
        self.response_factory = response_factory
        self.calls: list[tuple[object, float]] = []

    def __call__(self, request, timeout: float):
        self.calls.append((request, timeout))
        return self.response_factory()


def test_build_identity_is_bounded_safe_scoped_and_collision_resistant() -> None:
    baseline = trace_cag.build_identity("evaluation", "trace/cag", "sample")

    assert re.fullmatch(r"[A-Za-z0-9_-]+", baseline)
    assert len(baseline) <= 128
    assert baseline != trace_cag.build_identity("other-evaluation", "trace/cag", "sample")
    assert baseline != trace_cag.build_identity("evaluation", "other-provider", "sample")
    assert baseline != trace_cag.build_identity("evaluation", "trace/cag", "other-sample")
    assert trace_cag.build_identity("evaluation", "a/b", "sample") != trace_cag.build_identity(
        "evaluation", "a?b", "sample"
    )
    shared_prefix = "x" * 200
    assert trace_cag.build_identity("evaluation", "provider", shared_prefix + "a") != (
        trace_cag.build_identity("evaluation", "provider", shared_prefix + "b")
    )


def test_build_integration_body_is_canonical_and_accepts_no_gold_answer() -> None:
    body = trace_cag.build_integration_body("Who wrote it?", "identity")

    assert body == {
        "subject": "identity".ljust(32, "_"),
        "session_id": "identity",
        "input_type": "tutor_message",
        "learner_snapshot": {
            "learning_goal": "Answer a public multi-hop question accurately.",
            "cefr_level": "B1",
            "concepts": [],
            "recent_errors": [],
        },
        "exercise_context": {
            "type": "free_response",
            "prompt": "Who wrote it?",
            "expected_answer": None,
            "concept_codes": [],
        },
        "text": "Who wrote it?",
    }
    with pytest.raises(TypeError):
        trace_cag.build_integration_body(
            "Who wrote it?", "identity", expected_answer="the gold answer"
        )


def test_call_http_normalizes_success_and_sends_exact_contract(monkeypatch) -> None:
    monkeypatch.setenv("TRACE_CAG_PROMPTFOO_TOKEN", "test-token")
    monkeypatch.setenv("TRACE_CAG_PROMPTFOO_BASE_URL", "http://trace.test/root/")
    opener = _RecordingOpener(
        lambda: _HTTPResponse(
            json.dumps(
                {
                    "message": "  normalized answer  ",
                    "request_id": "server-request",
                    "model": {"provider": "fake", "model": "fake-model"},
                    "degraded": False,
                }
            ).encode()
        )
    )

    result = trace_cag.call_http(
        "Who wrote it?",
        {"config": {"timeout": 12_500}},
        _context(),
        opener=opener,
    )

    assert result["output"] == "normalized answer"
    assert result["metadata"]["transport"] == "http"
    assert len(opener.calls) == 1
    request, timeout = opener.calls[0]
    assert request.full_url == (
        "http://trace.test/root/api/v1/integrations/trace-cag/v1/analyze"
    )
    assert request.get_method() == "POST"
    assert request.get_header("Content-type") == "application/json"
    assert request.get_header("Accept") == "application/json"
    assert request.get_header("X-lexilingo-service-token") == "test-token"
    UUID(request.get_header("X-request-id"))
    assert timeout == 12.5

    body = json.loads(request.data)
    expected_identity = trace_cag.build_identity("eval-1", "trace-cag-http", "sample-1")
    assert body == trace_cag.build_integration_body("Who wrote it?", expected_identity)
    assert body["exercise_context"]["expected_answer"] is None


def test_call_http_uses_fallback_evaluation_id_and_fresh_request_ids(monkeypatch) -> None:
    monkeypatch.setenv("TRACE_CAG_PROMPTFOO_TOKEN", "test-token")
    opener = _RecordingOpener(lambda: _HTTPResponse(b'{"message": "answer"}'))
    context = {"vars": {"__evalId": "fallback-eval", "sample_id": "sample-1"}}

    first = trace_cag.call_http("question", {}, context, opener=opener)
    second = trace_cag.call_http("question", {}, context, opener=opener)

    assert first["output"] == second["output"] == "answer"
    request_ids = [call[0].get_header("X-request-id") for call in opener.calls]
    assert request_ids[0] != request_ids[1]
    assert all(UUID(value) for value in request_ids)


def test_call_http_missing_token_and_evaluation_id_fail_before_network(monkeypatch) -> None:
    monkeypatch.delenv("TRACE_CAG_PROMPTFOO_TOKEN", raising=False)
    opener = _RecordingOpener(lambda: _HTTPResponse(b'{"message": "unused"}'))

    missing_token = trace_cag.call_http("question", {}, _context(), opener=opener)
    assert "TRACE_CAG_PROMPTFOO_TOKEN" in missing_token["error"]
    assert opener.calls == []

    monkeypatch.setenv("TRACE_CAG_PROMPTFOO_TOKEN", "test-token")
    missing_eval = trace_cag.call_http(
        "question", {}, {"vars": {"sample_id": "sample-1"}}, opener=opener
    )
    assert "evaluationId" in missing_eval["error"]
    assert opener.calls == []


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (b"not-json", "valid JSON"),
        (b"[]", "JSON object"),
        (b'{"message": "   "}', "non-empty string 'message'"),
    ],
)
def test_call_http_rejects_malformed_or_empty_responses(
    monkeypatch, payload: bytes, expected: str
) -> None:
    monkeypatch.setenv("TRACE_CAG_PROMPTFOO_TOKEN", "test-token")
    opener = _RecordingOpener(lambda: _HTTPResponse(payload))

    result = trace_cag.call_http("question", {}, _context(), opener=opener)

    assert expected in result["error"]


def test_call_http_bounds_non_2xx_body_and_reports_connection_failure(monkeypatch) -> None:
    monkeypatch.setenv("TRACE_CAG_PROMPTFOO_TOKEN", "do-not-leak-this-token")

    def non_2xx(_request, timeout: float):
        assert timeout == 120.0
        raise urllib.error.HTTPError(
            "http://trace.test",
            503,
            "unavailable",
            {},
            io.BytesIO(("do-not-leak-this-token" + "x" * 2_000).encode()),
        )

    response = trace_cag.call_http("question", {}, _context(), opener=non_2xx)
    assert "HTTP 503" in response["error"]
    assert "do-not-leak-this-token" not in response["error"]
    assert len(response["error"].split("body: ", 1)[1]) <= 1_000

    def disconnected(_request, timeout: float):
        raise urllib.error.URLError("connection refused")

    response = trace_cag.call_http("question", {}, _context(), opener=disconnected)
    assert "Could not connect" in response["error"]
    assert "/api/v1/integrations/trace-cag/v1/analyze" in response["error"]


class _FakeRequest:
    def __init__(self, **kwargs) -> None:
        self.__dict__.update(kwargs)


class _FakeService:
    def __init__(self) -> None:
        self.calls: list[_FakeRequest] = []
        self.thread_ids: list[int] = []

    async def analyze(self, request: _FakeRequest):
        self.calls.append(request)
        self.thread_ids.append(threading.get_ident())
        return SimpleNamespace(
            tutor_response="  direct answer  ",
            error=None,
            metadata={
                "path": "slow",
                "token_usage": {
                    "prompt_tokens": 11,
                    "completion_tokens": 7,
                    "total_tokens": 18,
                },
            },
        )


def test_call_python_mirrors_route_and_reuses_one_loop_thread_and_service() -> None:
    created: list[tuple[_FakeService, int]] = []

    def service_factory() -> _FakeService:
        service = _FakeService()
        created.append((service, threading.get_ident()))
        return service

    runtime = trace_cag._DirectRuntime()
    try:
        first = trace_cag.call_python(
            "first question",
            {},
            _context("eval-a", "sample"),
            runtime=runtime,
            service_factory=service_factory,
            request_factory=_FakeRequest,
        )
        second = trace_cag.call_python(
            "second question",
            {},
            _context("eval-b", "sample"),
            runtime=runtime,
            service_factory=service_factory,
            request_factory=_FakeRequest,
        )

        assert first["output"] == second["output"] == "direct answer"
        assert first["metadata"]["transport"] == "python"
        assert first["tokenUsage"] == {"prompt": 11, "completion": 7, "total": 18}
        assert len(created) == 1
        service, factory_thread_id = created[0]
        assert len(service.calls) == 2
        assert runtime.thread is not None and runtime.thread.daemon and runtime.thread.is_alive()
        assert factory_thread_id == runtime.thread.ident
        assert service.thread_ids == [runtime.thread.ident, runtime.thread.ident]

        requests = service.calls
        bodies = [
            trace_cag.build_integration_body(
                question,
                trace_cag.build_identity(evaluation, "trace-cag-python", "sample"),
            )
            for question, evaluation in (
                ("first question", "eval-a"),
                ("second question", "eval-b"),
            )
        ]
        for request, body in zip(requests, bodies, strict=True):
            assert request.user_input == body["text"]
            assert request.session_id == f"ext:{body['session_id']}"
            assert request.user_id == f"ext:{body['subject']}"
            assert request.session_id.count("ext:") == 1
            assert request.user_id.count("ext:") == 1
            assert request.input_type == "text"
            assert request.learner_profile == body["learner_snapshot"]
            assert request.learner_profile["cefr_level"] == "B1"
            assert request.kg_seed_concepts == body["exercise_context"]["concept_codes"]
            assert not hasattr(request, "benchmark_task")
            assert not hasattr(request, "benchmark_context")
        assert requests[0].session_id != requests[1].session_id
        assert requests[0].user_id != requests[1].user_id
    finally:
        runtime._shutdown_for_tests()


def test_call_python_surfaces_service_errors() -> None:
    class ErrorService:
        async def analyze(self, _request):
            return SimpleNamespace(
                tutor_response="fallback must not be used",
                error="pipeline unavailable",
                metadata={},
            )

    runtime = trace_cag._DirectRuntime()
    try:
        result = trace_cag.call_python(
            "question",
            {},
            _context(),
            runtime=runtime,
            service_factory=ErrorService,
            request_factory=_FakeRequest,
        )
        assert "pipeline unavailable" in result["error"]
        assert "output" not in result
    finally:
        runtime._shutdown_for_tests()
