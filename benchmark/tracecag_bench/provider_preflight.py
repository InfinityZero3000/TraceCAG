from __future__ import annotations

import os

import httpx


class ProviderPreflightError(RuntimeError):
    """Raised before benchmark sampling when the required provider is unusable."""


def _provider_keys(provider: str) -> list[str]:
    if provider != "groq":
        return []
    raw = (
        os.getenv("GROQ_API_KEYS")
        or os.getenv("GROQ_KEYS")
        or os.getenv("GROQ_API_KEY")
        or ""
    )
    return [item.strip() for item in raw.split(",") if item.strip()]


async def require_primary_provider(provider: str, model: str) -> dict[str, object]:
    """Validate provider connectivity/auth/model without spending inference tokens."""
    if provider != "groq":
        raise ProviderPreflightError(f"No strict preflight is implemented for provider {provider!r}")
    keys = _provider_keys(provider)
    if not keys:
        raise ProviderPreflightError("Groq preflight failed: no API credentials configured")

    last_status: int | None = None
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            for key in keys:
                response = await client.get(
                    "https://api.groq.com/openai/v1/models",
                    headers={"Authorization": f"Bearer {key}"},
                )
                last_status = response.status_code
                if response.status_code == 401:
                    continue
                if response.status_code != 200:
                    raise ProviderPreflightError(
                        f"Groq preflight failed with HTTP {response.status_code}"
                    )
                ids = {
                    str(item.get("id"))
                    for item in (response.json().get("data") or [])
                    if isinstance(item, dict) and item.get("id")
                }
                if model not in ids:
                    raise ProviderPreflightError(
                        f"Groq preflight failed: configured model {model!r} is unavailable"
                    )
                return {"provider": provider, "model": model, "status": "ready"}
    except ProviderPreflightError:
        raise
    except Exception as exc:
        raise ProviderPreflightError(
            f"Groq preflight connection failed: {type(exc).__name__}: {exc}"
        ) from exc
    raise ProviderPreflightError(
        f"Groq preflight failed: all configured credentials rejected (last HTTP {last_status})"
    )
