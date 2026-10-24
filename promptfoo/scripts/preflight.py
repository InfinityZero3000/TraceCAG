#!/usr/bin/env python3
"""Quota-free authentication check for the Promptfoo HTTP provider."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Mapping
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

INTEGRATION_PATH = "/api/v1/integrations/trace-cag/v1/analyze"
INVALID_REQUEST_ID = "promptfoo-preflight-invalid-uuid"


class PreflightError(RuntimeError):
    """Raised when a real Promptfoo run would be unsafe to start."""


def check_http_integration(
    *,
    env: Mapping[str, str] | None = None,
    opener=None,
    timeout: float = 10.0,
) -> str:
    """Authenticate without reaching TRACE-CAG analysis.

    Authentication dependencies run before the route checks ``X-Request-ID``.
    A valid token therefore reaches the intentionally invalid UUID and returns
    422 before ``service.analyze`` can consume model quota.
    """

    environment = os.environ if env is None else env
    token = str(environment.get("TRACE_CAG_PROMPTFOO_TOKEN") or "").strip()
    if not token:
        raise PreflightError("TRACE_CAG_PROMPTFOO_TOKEN is required")

    base_url = str(
        environment.get("TRACE_CAG_PROMPTFOO_BASE_URL")
        or "http://127.0.0.1:8001"
    ).rstrip("/")

    from promptfoo.providers.trace_cag import build_identity, build_integration_body

    identity = build_identity("preflight", "http", "probe")
    body = build_integration_body("Promptfoo quota-free preflight probe", identity)
    request = Request(
        f"{base_url}{INTEGRATION_PATH}",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-LexiLingo-Service-Token": token,
            "X-Request-ID": INVALID_REQUEST_ID,
        },
        method="POST",
    )
    client = opener or build_opener()

    try:
        response = client.open(request, timeout=timeout)
    except HTTPError as exc:
        payload = _read_error_payload(exc)
        detail = str(payload.get("detail") or exc.reason or "")
        if exc.code == 422 and "X-Request-ID must be a UUID" in detail:
            return "TRACE-CAG HTTP integration authenticated (quota-free probe)."
        if exc.code == 422:
            raise PreflightError(f"TRACE-CAG preflight returned unexpected 422: {detail}") from exc
        raise PreflightError(
            f"TRACE-CAG preflight failed with HTTP {exc.code}: {detail[:500]}"
        ) from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise PreflightError(
            f"Cannot reach TRACE-CAG integration at {base_url}: {exc}"
        ) from exc
    else:
        status = getattr(response, "status", getattr(response, "code", "unknown"))
        raise PreflightError(
            f"TRACE-CAG preflight expected authenticated HTTP 422, got {status}"
        )


def _read_error_payload(exc: HTTPError) -> dict:
    try:
        raw = exc.read(4096).decode("utf-8", errors="replace")
        value = json.loads(raw)
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def main() -> int:
    try:
        message = check_http_integration()
    except PreflightError as exc:
        print(f"Preflight failed: {exc}", file=sys.stderr)
        return 1
    print(message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
