"""Every provider call of a question must reach the report, not only the last one.

`total_tokens` on an observation held the usage of the final response. A question that first asked
IRCoT for a bridge entity, or whose thinking call came back empty and was re-asked, made more calls
than that, so the cost axis understated them (626 -> 994 recorded tokens/question, with the bridge
call in neither). The ledger is what makes cost a measurement; these tests pin that it records every
call, stays inert outside a request, and never leaks between concurrent questions.
"""
import asyncio
import datetime as dt
import sys
from pathlib import Path
from unittest import mock

import pytest

AI_SERVICE = Path(__file__).resolve().parents[3]
if str(AI_SERVICE) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE))

import api.core.groq_key_pool as pool  # noqa: E402
import api.services.trace_cag.llm_client as llm  # noqa: E402
from api.services.trace_cag.benchmark import qa_generation as qa  # noqa: E402


class FakeResponse:
    def __init__(self, content: str, usage: dict, elapsed_ms: int = 250):
        self.status_code = 200
        self.text = ""
        self.headers: dict = {}
        self.elapsed = dt.timedelta(milliseconds=elapsed_ms)
        self._body = {"choices": [{"message": {"content": content}}], "usage": usage}

    def json(self):
        return self._body


def _patch_provider(responses):
    """Hand out `responses` in order, through autospecced stand-ins so a wrong call signature fails."""
    queue = list(responses)

    async def fake_post(**kwargs):
        return queue.pop(0)

    async def fake_key(estimated_tokens: int = 600):
        return "key-0"

    async def fake_record(key, tokens):
        return None

    return (
        mock.patch.object(llm, "_throttled_post_json", autospec=True, side_effect=fake_post),
        mock.patch.object(pool, "get_available_groq_key", autospec=True, side_effect=fake_key),
        mock.patch.object(pool, "record_groq_key_usage", autospec=True, side_effect=fake_record),
        mock.patch.object(pool, "get_configured_key_count", autospec=True, return_value=1),
        mock.patch.object(qa, "resolve_groq_model", autospec=True, return_value="qwen/qwen3.8-27b"),
    )


def _run_chat(responses, role="ircot_reason", effort="none"):
    patches = _patch_provider(responses)
    for p in patches:
        p.start()
    try:
        async def go():
            with qa.usage_ledger() as entries:
                text, _ = await qa._groq_chat_with_retry(
                    [{"role": "user", "content": "q"}], 32, reasoning_effort=effort, ledger_role=role,
                )
            return text, entries
        return asyncio.run(go())
    finally:
        for p in patches:
            p.stop()


def test_a_call_is_recorded_with_provider_usage_and_http_time():
    text, entries = _run_chat([FakeResponse("Buckingham", {"prompt_tokens": 600, "completion_tokens": 7, "total_tokens": 607}, elapsed_ms=1500)])
    assert text == "Buckingham"
    (e,) = entries
    assert (e["role"], e["prompt_tokens"], e["completion_tokens"], e["total_tokens"], e["http_ms"]) == ("ircot_reason", 600, 7, 607, 1500)


def test_an_empty_thinking_reply_costs_two_calls_and_both_are_counted():
    # The first call spent its budget thinking and returned nothing; the re-ask is the one that answered.
    empty = FakeResponse("", {"prompt_tokens": 700, "completion_tokens": 320, "total_tokens": 1020})
    answer = FakeResponse("Buckingham", {"prompt_tokens": 700, "completion_tokens": 5, "total_tokens": 705})
    text, entries = _run_chat([empty, answer], effort="low")
    assert text == "Buckingham"
    assert [e["role"] for e in entries] == ["ircot_reason", "ircot_reason_nothink"]
    summary = qa.summarize_usage_ledger(entries)
    assert summary["calls"] == 2 and summary["total_tokens"] == 1020 + 705 and summary["by_role"]["ircot_reason"]["completion_tokens"] == 320


def test_total_falls_back_to_prompt_plus_completion():
    _, entries = _run_chat([FakeResponse("x", {"prompt_tokens": 10, "completion_tokens": 3})])
    assert entries[0]["total_tokens"] == 13


def test_nothing_is_recorded_outside_a_ledger():
    qa._ledger_add("reader", {"usage": {"prompt_tokens": 1}}, wall_started=0.0)  # no ledger set: must not raise
    assert qa._USAGE_LEDGER.get() is None
    assert qa.summarize_usage_ledger([]) is None and qa.summarize_usage_ledger(None) is None


def test_a_response_without_timing_does_not_break_accounting():
    class Bare:  # no `.elapsed`, as a stand-in for a response object that does not carry one
        pass

    with qa.usage_ledger() as entries:
        qa._ledger_add("reader", {"usage": {"prompt_tokens": 5, "completion_tokens": 1}}, wall_started=0.0, response=Bare())
    assert entries[0]["http_ms"] == 0 and entries[0]["total_tokens"] == 6


def test_concurrent_questions_do_not_share_a_ledger():
    async def one(tag: str, n: int):
        with qa.usage_ledger() as entries:
            for _ in range(n):
                await asyncio.sleep(0)
                qa._ledger_add(tag, {"usage": {"prompt_tokens": 1, "completion_tokens": 1}}, wall_started=0.0)
        return entries

    async def go():
        return await asyncio.gather(one("a", 3), one("b", 5))

    a, b = asyncio.run(go())
    assert {e["role"] for e in a} == {"a"} and len(a) == 3
    assert {e["role"] for e in b} == {"b"} and len(b) == 5


def test_the_public_entry_point_attaches_the_ledger_to_retrieval_meta():
    async def fake_impl(state, start_time):
        qa._ledger_add("reader", {"usage": {"prompt_tokens": 600, "completion_tokens": 3, "total_tokens": 603}}, wall_started=0.0)
        qa._ledger_add("ircot_reason", {"usage": {"prompt_tokens": 500, "completion_tokens": 6, "total_tokens": 506}}, wall_started=0.0)
        return {"tutor_response": "x", "retrieval_meta": {"mode": "arm"}}

    with mock.patch.object(qa, "_generate_benchmark_qa_response_impl", autospec=True, side_effect=fake_impl):
        out = asyncio.run(qa._generate_benchmark_qa_response({}, 0.0))
    usage = out["retrieval_meta"]["llm_usage"]
    assert out["retrieval_meta"]["mode"] == "arm"  # existing metadata is kept
    assert usage["calls"] == 2 and usage["total_tokens"] == 603 + 506
    assert qa._USAGE_LEDGER.get() is None  # the ledger does not outlive the request


def test_a_request_that_made_no_provider_call_reports_no_usage():
    async def fake_impl(state, start_time):
        return {"tutor_response": "x", "retrieval_meta": {}}

    with mock.patch.object(qa, "_generate_benchmark_qa_response_impl", autospec=True, side_effect=fake_impl):
        out = asyncio.run(qa._generate_benchmark_qa_response({}, 0.0))
    assert "llm_usage" not in out["retrieval_meta"]
