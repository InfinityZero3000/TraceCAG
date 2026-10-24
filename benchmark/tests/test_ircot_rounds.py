"""More IRCoT rounds are a declared field, and one round must remain exactly the measured behavior.

67% of the full system's wrong answers (81% at 4 hops) never had the answer string in the reader's context, so the next
lever is evidence coverage. The loop is tested with `_ircot_augment` replaced: what matters here is when it stops, what
it hands the next round, and that rounds == 1 is untouched.
"""
import asyncio
import sys
from pathlib import Path

AI_SERVICE = Path(__file__).resolve().parents[3]
for path in (AI_SERVICE, AI_SERVICE / "model-development" / "benchmark"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from api.services.trace_cag.benchmark import qa_generation as qa  # noqa: E402
from tracecag_bench.catalog import MODES  # noqa: E402


def _only_field_that_differs(parent: str, child: str) -> set[str]:
    a, b = MODES[parent].comparable_fields(), MODES[child].comparable_fields()
    return {k for k in a if str(a[k]) != str(b.get(k))}


def test_each_rounds_arm_differs_from_its_parent_in_exactly_one_field():
    cx = "rag_topk_ircot_think_guess_cx"
    assert _only_field_that_differs(cx, cx + "_r2") == {"ircot_rounds"}
    assert _only_field_that_differs(cx + "_r2", cx + "_r3") == {"ircot_rounds"}


def _run(rounds, reasons, monkeypatch):
    calls = []

    async def fake(question, ctx, state, *, cap_bonus=0, looked_up=()):
        calls.append({"ctx": ctx, "cap_bonus": cap_bonus, "looked_up": looked_up})
        n = len(calls)
        return ctx + f"|b{n}", f"e{n}", {"reason": reasons[n - 1], "bridge_entity": f"e{n}", "added_titles": [f"t{n}"],
                                         "context_chars_after": 10 * n}

    monkeypatch.setattr(qa, "_ircot_augment", fake)
    metadata = {"_ircot_rounds": rounds} if rounds is not None else {}
    return calls, asyncio.run(qa._ircot_rounds("q", "base", {"benchmark_metadata": metadata}))


def test_without_the_field_it_is_exactly_one_unchanged_round(monkeypatch):
    calls, (context, hint, meta) = _run(None, ["augmented"], monkeypatch)
    assert len(calls) == 1 and calls[0] == {"ctx": "base", "cap_bonus": 0, "looked_up": ()}
    assert (context, hint, meta["rounds_run"]) == ("base|b1", "e1", 1)


def test_later_rounds_are_told_what_was_looked_up_and_get_more_room(monkeypatch):
    calls, (context, hint, meta) = _run(3, ["augmented"] * 3, monkeypatch)
    assert [c["cap_bonus"] for c in calls] == [0, 1500, 3000]
    assert [c["looked_up"] for c in calls] == [(), ("e1",), ("e1", "e2")]
    assert (context, hint) == ("base|b1|b2|b3", "e3")
    assert meta["rounds_run"] == 3 and meta["added_titles"] == ["t1", "t2", "t3"] and meta["bridge_entities"] == ["e1", "e2", "e3"]


def test_a_round_that_adds_nothing_ends_the_loop_and_keeps_the_last_good_context(monkeypatch):
    calls, (context, hint, meta) = _run(3, ["augmented", "no_bridge_passages", "augmented"], monkeypatch)
    assert len(calls) == 2 and context == "base|b1" and hint == "e1"
    assert meta["rounds_run"] == 1 and meta["rounds_stopped_by"] == "no_bridge_passages" and meta["added_titles"] == ["t1"]


def test_a_failed_first_round_never_starts_another(monkeypatch):
    calls, (context, _, meta) = _run(3, ["contract_rejected"], monkeypatch)
    assert len(calls) == 1 and context == "base|b1" and meta["rounds_run"] == 1


def test_the_k1_arms_differ_from_their_parents_in_exactly_one_field():
    cx = "rag_topk_ircot_think_guess_cx"
    assert _only_field_that_differs(cx + "_r2", cx + "_r2_k1") == {"ircot_bridge_k"}
    assert _only_field_that_differs(cx + "_r2_k1", cx + "_r3_k1") == {"ircot_rounds"}


def test_an_arm_can_declare_how_many_passages_each_hop_adds(monkeypatch):
    docs = [{"title": "Lockheed Vega", "text": "The Lockheed Vega was an airplane."},
            {"title": "Lockheed Vega 5", "text": "The Vega 5 was a variant of the Lockheed Vega."},
            {"title": "Lockheed Orion", "text": "The Lockheed Orion was a successor."}]

    async def reason(*args, **kwargs):
        return "Lockheed Vega", "groq/test"

    monkeypatch.setattr(qa, "_groq_chat_with_retry", reason)
    monkeypatch.setattr(qa, "_BENCHMARK_CORPUS_SEARCH", lambda query, k: docs[:k])

    def added(k):
        meta = {"_ircot_corpus": True}
        if k is not None:
            meta["_ircot_bridge_k"] = k
        _, _, out = asyncio.run(qa._ircot_augment("Who built the Vega?", "[Wing] A wing of the Lockheed Vega.", {"benchmark_metadata": meta}))
        return out["added_titles"]

    assert len(added(None)) == 2          # default unchanged
    assert len(added(1)) == 1
