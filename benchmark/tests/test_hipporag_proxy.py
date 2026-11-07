"""The Groq proxy must change only what it says it changes, and record every call.

The official HippoRAG package sends 2,048 / 4,096 `max_tokens` for OpenIE; Groq refuses a reservation that large
(1,024 was refused outright), so the proxy clamps it. A clamp that silently truncated a reply, or a ledger that
missed a failed call, would corrupt the cost axis and the index. These tests pin the contract.
"""
import sys
from pathlib import Path
from unittest import mock

import pytest

AI_SERVICE = Path(__file__).resolve().parents[3]
BENCH = Path(__file__).resolve().parents[1]
for path in (AI_SERVICE, BENCH.parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from fastapi.testclient import TestClient  # noqa: E402

import api.core.groq_key_pool as pool  # noqa: E402
import api.services.trace_cag.llm_client as llm  # noqa: E402
import importlib.util  # noqa: E402

# By file path: in this tree the name `benchmark` resolves to benchmark/benchmark.py, not to the package.
_spec = importlib.util.spec_from_file_location("hipporag_groq_proxy", BENCH / "hipporag_groq_proxy.py")
proxy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(proxy)

NER = {"role": "system", "content": "Your task is to extract named entities from the given paragraph.\nRespond with a JSON list."}
TRIPLES = {"role": "system", "content": "Your task is to construct an RDF (Resource Description Framework) graph from the given passages"}
ASK = {"role": "system", "content": "You are a helpful assistant."}


def ok(content='{"named_entities": [], "triples": []}', usage=None, http_ms=250):   # a reply the package can parse, for either OpenIE call
    return 200, {"choices": [{"message": {"content": content}}], "usage": usage or {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}, "_http_ms": http_ms}


def make_client(forward, tmp_path=None, caps=None):
    ledger = proxy.Ledger(tmp_path / "ledger.jsonl" if tmp_path else None)
    return TestClient(proxy.create_app(forward=forward, ledger=ledger, caps=caps)), ledger


def test_calls_are_classified_by_their_system_prompt():
    assert proxy.classify([NER]) == "ner" and proxy.classify([TRIPLES]) == "triples" and proxy.classify([ASK]) == "other"
    assert proxy.classify([]) == "other"


def test_package_defaults_are_clamped_to_what_groq_accepts_and_the_change_is_recorded():
    seen = {}

    async def forward(payload):
        seen.update(payload)
        return ok()

    client, ledger = make_client(forward)
    r = client.post("/v1/chat/completions", json={"model": "qwen/qwen3.8-27b", "messages": [NER, {"role": "user", "content": "x"}], "max_completion_tokens": 2048})
    assert r.status_code == 200
    assert seen["max_tokens"] == 256 and "max_completion_tokens" not in seen and seen["reasoning_effort"] == "none"
    (entry,) = ledger.total
    assert entry["changed"]["max_tokens"] == [2048, 256] and entry["kind"] == "ner"


def test_a_smaller_request_is_left_alone():
    seen = {}

    async def forward(payload):
        seen.update(payload)
        return ok()

    client, ledger = make_client(forward)
    client.post("/v1/chat/completions", json={"model": "qwen/qwen3.8-27b", "reasoning_effort": "none", "messages": [TRIPLES], "max_tokens": 100})
    assert seen["max_tokens"] == 100 and ledger.total[0]["changed"] == {}


def test_usage_is_recorded_and_the_reply_is_returned_unchanged_apart_from_think_blocks():
    async def forward(payload):
        return ok("<think>x</think>{\"named_entities\": [\"A\"]}", {"prompt_tokens": 300, "completion_tokens": 40})

    client, ledger = make_client(forward)
    body = client.post("/v1/chat/completions", json={"model": "m", "messages": [NER]}).json()
    assert body["choices"][0]["message"]["content"] == '{"named_entities": ["A"]}'
    assert body["usage"]["prompt_tokens"] == 300 and "_http_ms" not in body
    e = ledger.total[0]
    assert (e["prompt_tokens"], e["completion_tokens"], e["total_tokens"], e["http_ms"]) == (300, 40, 340, 250)


def test_a_failed_call_is_still_in_the_ledger_and_the_status_is_passed_on():
    async def forward(payload):
        return 429, {"error": {"message": "rate limited"}}

    client, ledger = make_client(forward)
    r = client.post("/v1/chat/completions", json={"model": "m", "messages": [TRIPLES]})
    assert r.status_code == 429
    assert ledger.total[0]["status"] == 429 and ledger.summary()["failed"] == 1


def test_pop_attributes_usage_to_the_calls_since_the_last_pop():
    async def forward(payload):
        return ok()

    client, _ = make_client(forward)
    for _ in range(3):
        client.post("/v1/chat/completions", json={"model": "m", "messages": [NER]})
    first = client.post("/ledger/pop").json()
    client.post("/v1/chat/completions", json={"model": "m", "messages": [ASK]})
    second = client.post("/ledger/pop").json()
    assert first["calls"] == 3 and first["total_tokens"] == 360
    assert second["calls"] == 1 and second["by_kind"]["other"]["calls"] == 1
    assert client.get("/ledger/summary").json()["calls"] == 4  # the running total is not reset by pop


def test_the_ledger_survives_a_restart(tmp_path):
    async def forward(payload):
        return ok()

    client, _ = make_client(forward, tmp_path)
    client.post("/v1/chat/completions", json={"model": "m", "messages": [NER]})
    reopened = proxy.Ledger(tmp_path / "ledger.jsonl")
    assert len(reopened.total) == 1 and reopened.summary()["total_tokens"] == 120


class FakeResponse:
    def __init__(self, status, body, elapsed_ms=300):
        import datetime as dt
        self.status_code, self._body, self.elapsed, self.text = status, body, dt.timedelta(milliseconds=elapsed_ms), ""

    def json(self):
        return self._body


def test_the_real_forwarder_rotates_past_a_429_and_reports_provider_time():
    queue = [FakeResponse(429, {"error": {"message": "rpm"}}), FakeResponse(200, {"choices": [{"message": {"content": "x"}}], "usage": {"total_tokens": 9}})]
    keys = iter(["k1", "k2", "k3"])

    async def fake_post(**kwargs):
        return queue.pop(0)

    async def fake_key(estimated_tokens: int = 600):
        return next(keys)

    async def fake_record(key, tokens):
        return None

    with mock.patch.object(llm, "_throttled_post_json", autospec=True, side_effect=fake_post), \
         mock.patch.object(pool, "get_available_groq_key", autospec=True, side_effect=fake_key), \
         mock.patch.object(pool, "record_groq_key_usage", autospec=True, side_effect=fake_record), \
         mock.patch.object(pool, "get_configured_key_count", autospec=True, return_value=3):
        import asyncio
        status, body = asyncio.run(proxy.groq_forward({"model": "m", "messages": [ASK], "max_tokens": 5}))
    assert status == 200 and body["_http_ms"] == 300 and queue == []


def test_a_truncated_openie_reply_is_asked_again_once_with_a_larger_cap_and_both_calls_are_billed():
    calls = []

    async def forward(payload):
        calls.append(payload["max_tokens"])
        status, body = ok("{\"triples\": [[\"A\", \"r\", \"B\"]]}" if len(calls) > 1 else "{\"triples\": [[\"A\", \"r")
        body["choices"][0]["finish_reason"] = "stop" if len(calls) > 1 else "length"
        return status, body

    client, ledger = make_client(forward)
    body = client.post("/v1/chat/completions", json={"model": "m", "messages": [TRIPLES], "max_tokens": 4096}).json()
    assert calls == [640, proxy.RETRY_CAP]
    assert body["choices"][0]["message"]["content"].endswith("]]}")          # the caller sees the complete reply
    assert [e["retry_of_truncation"] for e in ledger.total] == [False, True]  # the wasted first call is still in the cost
    assert ledger.summary()["truncated"] == 1


def test_a_truncated_reply_is_not_retried_forever_or_for_other_calls():
    calls = []

    async def forward(payload):
        calls.append(payload["max_tokens"])
        status, body = ok("cut")
        body["choices"][0]["finish_reason"] = "length"
        return status, body

    client, _ = make_client(forward)
    client.post("/v1/chat/completions", json={"model": "m", "messages": [NER]})
    assert len(calls) == 2                                                    # one retry, then it is returned as is
    calls.clear()
    client.post("/v1/chat/completions", json={"model": "m", "messages": [ASK]})
    assert len(calls) == 1                                                    # only the OpenIE calls are retried


BROKEN = '{"triples": [["Fernando Tat\\u00és", "hit", "grand slams"]]}'     # `\u00és`: a unicode escape with a digit missing
GOOD = '{"triples": [["Fernando Tat\\u00eds", "hit", "grand slams"]]}'


def _ask(client, kind_prompt):
    return client.post("/v1/chat/completions", json={"model": "qwen/qwen3.8-27b", "temperature": 0, "messages": [kind_prompt, {"role": "user", "content": "x"}]})


def test_a_malformed_openie_reply_is_asked_again_hotter_and_every_call_is_billed():
    replies, seen = [BROKEN, GOOD], []

    async def forward(payload):
        seen.append(payload.get("temperature"))
        return ok(replies.pop(0))

    client, ledger = make_client(forward)
    r = _ask(client, TRIPLES)
    assert r.json()["choices"][0]["message"]["content"] == GOOD
    assert seen == [0, proxy.RETRY_TEMPERATURE]                      # same request, only hotter, so a deterministic bad reply can change
    assert [e["valid"] for e in ledger.total] == [False, True] and ledger.summary()["invalid"] == 1 and ledger.summary()["total_tokens"] == 240


def test_when_every_retry_stays_malformed_only_the_broken_escape_is_dropped_and_it_is_flagged():
    async def forward(payload):
        return ok(BROKEN)

    client, ledger = make_client(forward)
    content = _ask(client, TRIPLES).json()["choices"][0]["message"]["content"]
    assert content == '{"triples": [["Fernando Tatés", "hit", "grand slams"]]}'      # `\u00` dropped, the rest of the word kept
    assert len(ledger.total) == 1 + proxy.RETRY_INVALID and ledger.total[-1]["rescued"] == "repaired" and ledger.summary()["repaired"] == 1


def test_a_reply_nothing_can_save_becomes_a_valid_empty_list_so_one_passage_cannot_stop_the_index():
    async def hopeless(payload):
        return ok("sorry, no JSON here")

    client, ledger = make_client(hopeless)
    content = _ask(client, NER).json()["choices"][0]["message"]["content"]
    assert content == '{"named_entities": []}' and proxy.openie_reply_ok(content, "ner")
    assert len(ledger.total) == 1 + proxy.RETRY_INVALID and ledger.total[-1]["rescued"] == "emptied" and ledger.summary()["emptied"] == 1

    async def fine(payload):
        return ok('{"named_entities": []}')

    client, ledger = make_client(fine)
    _ask(client, NER)
    assert len(ledger.total) == 1 and ledger.total[0]["valid"] and ledger.total[0]["rescued"] is None
    client, ledger = make_client(fine)
    _ask(client, ASK)                                                 # only OpenIE calls are judged by their JSON
    assert len(ledger.total) == 1


# the shape of the reply that stopped hippo-index-08 on 2026-10-28: the cut falls after a comma INSIDE a name
CUT_TRIPLES = ('{"named_entities": ["A", "B, C"], "triples": [["A", "met", "B, C"], ["B, C", "ruled", "France"], '
               '["Florimond Claude, Comte de Mercy')


def test_a_triple_list_cut_by_the_cap_keeps_every_complete_triple_and_drops_only_the_unfinished_one():
    import json
    out = proxy.salvage_truncated(CUT_TRIPLES, "triples")
    assert json.loads(out)["triples"] == [["A", "met", "B, C"], ["B, C", "ruled", "France"]]
    assert proxy.salvage_truncated('{"named_entities": ["A"], "triples": [["A", "met', "triples") is None      # nothing complete to keep


def test_an_entity_list_cut_mid_name_is_closed_after_the_last_whole_entity():
    import json
    assert json.loads(proxy.salvage_truncated('{"named_entities": ["A", "B, C", "Flori', "ner"))["named_entities"] == ["A", "B, C"]


def test_a_reply_cut_at_the_larger_cap_is_salvaged_in_the_handler_and_the_package_sees_valid_json():
    async def forward(payload):
        status, body = ok(CUT_TRIPLES)
        body["choices"][0]["finish_reason"] = "length"
        return status, body

    client, ledger = make_client(forward)
    content = _ask(client, TRIPLES).json()["choices"][0]["message"]["content"]
    assert proxy.openie_reply_ok(content, "triples") and "Florimond" not in content
    assert len(ledger.total) == 2 and ledger.total[0]["rescued"] is None and ledger.total[-1]["rescued"] == "salvaged"    # first the larger cap, then the salvage
    assert ledger.summary()["salvaged"] == 1
