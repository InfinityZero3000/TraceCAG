from __future__ import annotations

import io
import json
from urllib.error import HTTPError

import pytest

from promptfoo.scripts.preflight import PreflightError, check_http_integration


class RaisingOpener:
    def __init__(self, status: int, detail: str) -> None:
        self.status = status
        self.detail = detail
        self.request = None
        self.timeout = None

    def open(self, request, timeout):
        self.request = request
        self.timeout = timeout
        payload = json.dumps({"detail": self.detail}).encode()
        raise HTTPError(request.full_url, self.status, self.detail, {}, io.BytesIO(payload))


def test_preflight_requires_token_before_network() -> None:
    opener = RaisingOpener(422, "X-Request-ID must be a UUID")

    with pytest.raises(PreflightError, match="TRACE_CAG_PROMPTFOO_TOKEN"):
        check_http_integration(env={}, opener=opener)

    assert opener.request is None


def test_authenticated_422_is_quota_free_success() -> None:
    opener = RaisingOpener(422, "X-Request-ID must be a UUID")

    result = check_http_integration(
        env={
            "TRACE_CAG_PROMPTFOO_TOKEN": "top-secret",
            "TRACE_CAG_PROMPTFOO_BASE_URL": "http://127.0.0.1:8001/",
        },
        opener=opener,
    )

    assert result == "TRACE-CAG HTTP integration authenticated (quota-free probe)."
    assert opener.request.full_url == (
        "http://127.0.0.1:8001/api/v1/integrations/trace-cag/v1/analyze"
    )
    assert opener.request.get_header("X-lexilingo-service-token") == "top-secret"
    assert opener.request.get_header("X-request-id") == "promptfoo-preflight-invalid-uuid"
    assert opener.timeout == 10.0
    body = json.loads(opener.request.data)
    assert len(body["subject"]) >= 32
    assert body["exercise_context"]["expected_answer"] is None


@pytest.mark.parametrize("status", [403, 500, 503])
def test_non_422_response_fails_without_leaking_token(status: int) -> None:
    opener = RaisingOpener(status, "integration unavailable")

    with pytest.raises(PreflightError) as exc_info:
        check_http_integration(
            env={"TRACE_CAG_PROMPTFOO_TOKEN": "top-secret"},
            opener=opener,
        )

    assert str(status) in str(exc_info.value)
    assert "top-secret" not in str(exc_info.value)


def test_unrelated_422_is_not_accepted() -> None:
    opener = RaisingOpener(422, "request body invalid")

    with pytest.raises(PreflightError, match="unexpected 422"):
        check_http_integration(
            env={"TRACE_CAG_PROMPTFOO_TOKEN": "top-secret"},
            opener=opener,
        )
