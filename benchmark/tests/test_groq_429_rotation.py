"""A 429 must rotate to the next key, not abandon the key loop.

It used to fall through to `break`: 200 returned, 401 and 503 continued, and
everything else -- including 429, the most common failure -- left the loop after
a single key. Measured cost: 26 of 200 samples on the `tracecag` arm returned
"Primary benchmark provider returned no response" while six keys sat unused,
and the resulting zeros moved that arm's F1.
"""
import sys
from pathlib import Path

import pytest

AI_SERVICE = Path(__file__).resolve().parents[3]
if str(AI_SERVICE) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE))

import api.core.groq_key_pool as pool  # noqa: E402
import api.services.trace_cag.llm_client as llm  # noqa: E402
from api.services.trace_cag.benchmark import qa_generation  # noqa: E402


class FakeResponse:
    def __init__(self, status_code: int, text: str = ""):
        self.status_code = status_code
        self.text = text
        self.headers: dict = {}

    def json(self):
        return {"choices": [{"message": {"content": "Mickey Mouse"}}], "usage": {"total_tokens": 10}}


@pytest.fixture
def seven_keys(monkeypatch):
    keys = [f"key-{i}" for i in range(7)]
    handed_out: list[str] = []

    async def fake_get(estimated_tokens: int = 600):
        key = keys[len(handed_out) % len(keys)]
        handed_out.append(key)
        return key

    async def noop_usage(*args, **kwargs):
        return None

    monkeypatch.setattr(pool, "get_available_groq_key", fake_get)
    monkeypatch.setattr(pool, "record_groq_key_usage", noop_usage)
    monkeypatch.setattr(pool, "get_configured_key_count", lambda: len(keys))
    monkeypatch.setattr(qa_generation, "resolve_groq_model", lambda: "qwen/qwen3.8-27b")
    return handed_out


@pytest.mark.asyncio
async def test_429_rotates_to_the_next_key(monkeypatch, seven_keys):
    calls: list[dict] = []

    async def fake_post(**kwargs):
        calls.append(kwargs)
        # The first two keys are rate limited; the third answers.
        return FakeResponse(429 if len(calls) <= 2 else 200, "rate limit")

    monkeypatch.setattr(llm, "_throttled_post_json", fake_post)
    answer, model = await qa_generation._groq_chat_with_retry([{"role": "user", "content": "q"}], 96)

    assert answer == "Mickey Mouse", "a 429 on the first keys must not end the loop"
    assert model.endswith("qwen/qwen3.8-27b")
    assert len(calls) == 3, f"expected one attempt per key until one answered, got {len(calls)}"
    assert len({c["headers"]["Authorization"] for c in calls}) == 3, "the same key was retried"


@pytest.mark.asyncio
async def test_each_attempt_uses_one_key_only(monkeypatch, seven_keys):
    """max_retries=1 keeps the sleep out of the dead key's own attempt."""
    seen: list[int] = []

    async def fake_post(**kwargs):
        seen.append(kwargs.get("max_retries"))
        return FakeResponse(200)

    monkeypatch.setattr(llm, "_throttled_post_json", fake_post)
    await qa_generation._groq_chat_with_retry([{"role": "user", "content": "q"}], 96)
    assert seen == [1], f"expected max_retries=1 so rotation handles the backoff, got {seen}"
