"""Tutor arms, docs/TRACE_CAG.md 5.7.3 / 5.7.4 / 5.7.6.

The provider is a fake at the `_throttled_post_json` boundary (autospec of the real function, Groq-shaped replies with `usage`),
so the usage ledger, the diagnosis node, the generator and the compiled graph are the real ones. The KG service and the vector
stage are stubbed the way tests/trace_cag/test_kg_mastery_traversal.py stubs them. Rows come from the real W&I+LOCNESS builder
applied to a verbatim M2 excerpt (licence clause 6: under 100 words).
"""
import asyncio
import copy
import hashlib
import inspect
import json
import runpy
import socket
import sys
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

BENCH = Path(__file__).resolve().parents[1]
for path in (BENCH, BENCH.parent.parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from tracecag_bench.catalog import MODES, PROFILES, fairness_report, get_modes  # noqa: E402
from tracecag_bench.config import BenchmarkConfig  # noqa: E402
from tracecag_bench.datasets import wi_locness as wl  # noqa: E402
from tracecag_bench.metrics import tutor as tm  # noqa: E402
from tracecag_bench.protocols import tutor as tutor_protocol  # noqa: E402
from tracecag_bench.protocols.public_qa import Checkpoint, _sample_concurrency  # noqa: E402
from tracecag_bench.reporting import paired, three_axis as ta  # noqa: E402
from tracecag_bench.reporting import tutor as tr  # noqa: E402
from tracecag_bench.reporting.json_report import build_report  # noqa: E402
from tracecag_bench.runtime import tutor as rt  # noqa: E402
from tracecag_bench.runtime.ai_service import AIServiceRuntime  # noqa: E402
from tracecag_bench.runtime import fake_learner_state as fls  # noqa: E402

OFF, ON, DENSE = MODES["tutor_kg_off"], MODES["tutor_kg_on"], MODES["tutor_kg_dense"]
OVERLAY, TRAVERSAL, TRAVERSAL_B = MODES["tutor_overlay"], MODES["tutor_traversal"], MODES["tutor_traversal_b"]

EXCERPT = """S Despite of it is an industrial city , there are many shops and department stores .
A 0 1|||R:PREP|||Although|||REQUIRED|||-NONE-|||0
A 1 2|||U:PREP||||||REQUIRED|||-NONE-|||0

S It has a high density population because its small territory .
A 4 4|||M:PUNCT|||-|||REQUIRED|||-NONE-|||0
A 7 7|||M:PREP|||of|||REQUIRED|||-NONE-|||0

S I was watching most of the matches .
A 1 3|||R:VERB:TENSE|||watched|||REQUIRED|||-NONE-|||0

S Perhaps you think it 's only a sport .
A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0
"""


NOW = datetime(2026, 11, 6, tzinfo=timezone.utc)


def run(coro):
    return asyncio.run(coro)


@pytest.fixture(scope="module")
def pipeline():
    from api.services.trace_cag.graph import TraceCAGPipeline

    return TraceCAGPipeline()


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    path = tmp_path_factory.mktemp("m2") / "A.train.gold.bea19.m2"
    path.write_text(EXCERPT, encoding="utf-8")
    cmap = wl.load_concept_map()
    sentences = wl.parse_m2(path, cmap)
    rows = [wl.sentence_row(s, cmap) for s in sentences]
    return SimpleNamespace(errors=[r for r in rows if r["edits"]], clean=[r for r in rows if not r["edits"]])


def _fake_kg():
    from api.models.v3_schemas import KGExpandedNode, KGHits, KGPath
    from api.services.kg_service_v3 import KnowledgeGraphServiceV3

    titles = {"concept:grammar.prepositions_time": "Prepositions of time", "concept:grammar.prepositions_place": "Prepositions of place",
              "concept:error.preposition_confusion": "Preposition confusion", "concept:grammar.articles_a_an": "Articles a and an"}
    kg = mock.create_autospec(KnowledgeGraphServiceV3, instance=True)
    kg.semantic_seed_concepts.return_value = ["concept:grammar.articles_a_an"]
    kg.get_seed_concepts_fast.return_value = []
    kg.get_kg_content_version.return_value = "v1"
    kg.query_concepts.return_value = [{"id": "kg:concept.1", "title": "Queried concept", "keywords": "kg", "score": 0.5}]

    async def expand(seed_nodes, learner_level, max_hops, max_nodes, mastery=None):
        order = sorted(titles, key=lambda c: (mastery or {}).get(c, 0.5)) if mastery else list(titles)
        return KGHits(seed_nodes=list(seed_nodes), expanded_nodes=[
            KGExpandedNode(id=c, type="related_to", properties={"relation": "related_to", "title": titles[c], "keywords": ""}) for c in order[:max_nodes]],
            paths=[KGPath(nodes=[seed_nodes[0], c], edges=["related_to"]) for c in order[:max_nodes]])

    kg.expand_best_first.side_effect = expand
    return kg


@pytest.fixture()
def h(monkeypatch, tmp_path, pipeline, dataset):
    import api.services.trace_cag.retrieve as retrieve_mod
    from api.models.v3_schemas import RetrievalBundleV3, VectorHit
    from api.services.retrieval_service_v3 import RetrievalServiceV3

    kg = _fake_kg()
    monkeypatch.setattr("api.services.kg_service_v3.get_kg_service", lambda: kg)
    stage2 = mock.create_autospec(RetrievalServiceV3, instance=True)
    stage2.retrieve.return_value = RetrievalBundleV3(query="q", vector_hits=[VectorHit(id="vec:1", score=0.8, snippet="vector evidence")])
    monkeypatch.setattr(retrieve_mod, "_get_retrieval_v3", mock.create_autospec(retrieve_mod._get_retrieval_v3, return_value=stage2))
    monkeypatch.setattr(retrieve_mod, "_kg_cache_get", lambda key: None)
    monkeypatch.setattr(retrieve_mod, "_kg_cache_set", lambda key, data: None)
    monkeypatch.setattr(tutor_protocol, "RETRY_PAUSE_S", 0)
    monkeypatch.delenv("TRACECAG_CHECKPOINT", raising=False)
    monkeypatch.delenv("TRACECAG_BENCHMARK_CONCURRENCY", raising=False)
    fake = rt.FakeGroq({r["text"]: [("industrial", "industrious")] for r in dataset.errors})
    from api.core import groq_key_pool

    real_key_fn = groq_key_pool.get_available_groq_key
    with ExitStack() as stack:
        stack.enter_context(rt.pinned_environment())
        stack.enter_context(rt.fake_provider(fake))
        snapshot = stack.enter_context(rt.kg_snapshot_copy(tmp_path / "kg"))
        yield SimpleNamespace(
            fake=fake, kg=kg, real_key_fn=real_key_fn, snapshot=snapshot, rows=dataset.errors, clean=dataset.clean, tmp=tmp_path,
            store=rt.DiagnosisStore(tmp_path / "diagnoses.jsonl", rt.READER), markers=tm.load_markers(),
            runtime=AIServiceRuntime(pipeline=pipeline), config=BenchmarkConfig(model=rt.READER, evidence_mode="tutor"),
        )


async def _turn(h, mode, row, store=None):
    with rt.tutor_arm(mode), rt.tutor_patches(store or h.store):
        return await h.runtime.run_tutor(row, mode, session_id=f"s-{mode.name}", generation_policy="auto", reader=rt.READER, markers=h.markers)


def turn(h, mode, row, store=None):
    return run(_turn(h, mode, row, store))


def protocol(h, modes, rows=None, **kw):
    return run(tutor_protocol.run_tutor_protocol(rows or h.rows, modes, h.config, runtime=h.runtime, store=h.store, kg_snapshot=h.snapshot, **kw))


def finish(h, result, dataset_rows=None):
    path = h.tmp / "dataset.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in (dataset_rows or h.rows)), encoding="utf-8")
    return build_report(result=result, config=h.config, dataset_path=path, dataset_name="wi_locness_errors")


# ── 1. catalog ───────────────────────────────────────────────────────────────

def test_every_tutor_comparison_differs_in_exactly_one_field_through_the_fairness_report():
    report = fairness_report(get_modes("kg_tutor"))
    assert report["all_attributable"] and report["baseline"] == "tutor_kg_off"
    assert {(c["from"], c["to"]): list(c["varying"]) for c in report["comparisons"]} == {
        ("tutor_kg_off", "tutor_kg_on"): ["kg_enabled"],
        ("tutor_kg_on", "tutor_kg_dense"): ["kg_expansion"],
        ("tutor_kg_on", "tutor_overlay"): ["learner_state_mode"],
        ("tutor_overlay", "tutor_traversal"): ["kg_mastery_traversal"],
        ("tutor_traversal", "tutor_traversal_b"): ["learner"],
    }
    assert [m.name for m in get_modes("kg_tutor_learner")] == ["tutor_overlay", "tutor_traversal", "tutor_traversal_b"]


def test_a_flag_that_is_not_a_declared_comparison_is_caught():
    broken = [ON, ON.__class__(**{**ON.__dict__, "name": "x", "compare_to": "tutor_kg_on", "kg_expansion": False, "learner_state_mode": "read"})]
    report = fairness_report(broken)
    assert not report["all_attributable"] and report["comparisons"][0]["n_varying"] == 2


def test_old_modes_keep_their_comparable_fields_and_their_checkpoint_keys():
    qa = [m for m in MODES.values() if m.task == "qa"]
    assert len(qa) > 20
    for m in qa:
        assert not {"task", "kg_enabled", "kg_expansion", "learner_state_mode", "kg_mastery_traversal", "learner"} & set(m.comparable_fields())
    config = BenchmarkConfig(model="qwen/qwen3.8-27b", evidence_mode="corpus", generation_policy="auto")
    # Recorded from the code before the tutor fields existed: a checkpoint written then must still be found.
    assert {n: Checkpoint.key(MODES[n], config) for n in ("rag_topk", "rag_topk_ircot_think_guess_cx", "tracecag", "l2_only")} == {
        "rag_topk": "e528289d6abcacae", "rag_topk_ircot_think_guess_cx": "253d1eb7e4de44db",
        "tracecag": "147e70790e22a9fb", "l2_only": "ecb675e2ca798d68"}


def test_tutor_checkpoint_keys_separate_arms_and_every_pin():
    config = BenchmarkConfig(model=rt.READER, evidence_mode="tutor")
    ctx = {"pins": {"a": "1"}, "dry_run": False}
    keys = {m.name: tutor_protocol.checkpoint_key(m, config, ctx) for m in get_modes("kg_tutor")}
    assert len(set(keys.values())) == 6
    assert tutor_protocol.checkpoint_key(ON, config, {**ctx, "pins": {"a": "2"}}) != keys["tutor_kg_on"]
    assert tutor_protocol.checkpoint_key(ON, config, {**ctx, "dry_run": True}) != keys["tutor_kg_on"]
    assert tutor_protocol.checkpoint_key(ON, BenchmarkConfig(model="other", evidence_mode="tutor"), ctx) != keys["tutor_kg_on"]


# ── 2. runtime branch ────────────────────────────────────────────────────────

def test_qa_and_tutor_entry_points_refuse_each_others_arms(h):
    with pytest.raises(ValueError, match="run_tutor"):
        run(h.runtime.run_public_qa(SimpleNamespace(), ON, session_id="s", generation_policy="auto", evidence_mode="corpus", is_warm=False))
    with pytest.raises(ValueError, match="run_public_qa"):
        run(h.runtime.run_tutor(h.rows[0], MODES["rag_topk"], session_id="s", generation_policy="auto", reader=rt.READER, markers=h.markers))


def test_the_tutor_turn_is_the_product_path_with_the_arms_user_and_level(h):
    obs = turn(h, OVERLAY, h.rows[0])
    assert obs.error == ""
    tutor_call = next(c for c in h.fake.calls if c["kind"] == "tutor")
    assert tutor_call["payload"]["model"] == rt.READER and tutor_call["payload"]["temperature"] == 0.0
    assert next(c for c in h.fake.calls if c["kind"] == "diagnose")["payload"]["temperature"] == 0.0
    assert "A2" in tutor_call["system"]   # the level of the row, not the pipeline default
    assert obs.retrieval_meta["learner_state"]["mode"] == "read" and obs.retrieval_meta["learner_state"]["concept_count"] > 0


def test_tutor_arms_never_run_concurrently(monkeypatch):
    monkeypatch.setenv("TRACECAG_BENCHMARK_CONCURRENCY", "7")
    assert _sample_concurrency(ON, 1) == 1 and _sample_concurrency(MODES["rag_topk"], 1) == 7
    with pytest.raises(rt.TutorStartupError, match="cannot run concurrently"):
        rt.tutor_concurrency()
    monkeypatch.setenv("TRACECAG_BENCHMARK_CONCURRENCY", "1")
    assert rt.tutor_concurrency() == 1
    monkeypatch.delenv("TRACECAG_BENCHMARK_CONCURRENCY")
    assert rt.tutor_concurrency() == 1


def test_flags_and_the_learner_client_are_restored_after_an_arm(monkeypatch):
    from api.clients import learner_state_client
    from api.core.config import settings

    before = {n: getattr(settings, n) for n in (*rt.ARM_FLAGS, "LEARNER_STATE_INTERNAL_TOKEN")}
    client_before = learner_state_client._CLIENT
    with rt.tutor_arm(TRAVERSAL):
        assert (settings.KG_ENABLED, settings.KG_EXPANSION_ENABLED, settings.KG_MASTERY_TRAVERSAL, settings.LEARNER_STATE_MODE) == (True, True, True, "read")
        assert len(settings.LEARNER_STATE_INTERNAL_TOKEN) >= 32
        assert learner_state_client.get_learner_state_client().learner == "opp_a"
    assert {n: getattr(settings, n) for n in before} == before and learner_state_client._CLIENT is client_before
    with pytest.raises(RuntimeError, match="boom"):
        with rt.tutor_arm(OFF):
            assert settings.KG_ENABLED is False
            raise RuntimeError("boom")
    assert {n: getattr(settings, n) for n in before} == before and learner_state_client._CLIENT is client_before


def test_the_throwaway_token_satisfies_the_settings_validator():
    from api.core.config import Settings

    Settings(LEARNER_STATE_MODE="read", LEARNER_STATE_INTERNAL_TOKEN=rt.THROWAWAY_LEARNER_TOKEN)
    with pytest.raises(ValueError, match="32 characters"):
        Settings(LEARNER_STATE_MODE="read", LEARNER_STATE_INTERNAL_TOKEN="short")


# ── 3 / 4. pins and startup assertions ───────────────────────────────────────

def test_pins_are_set_and_put_back(monkeypatch):
    import os

    monkeypatch.setenv("GROQ_MODEL", "groq/compound-mini")   # what ai-service/.env carries
    monkeypatch.setenv("GEMINI_API_KEY", "real-looking")
    with rt.pinned_environment() as pins:
        assert os.environ["GROQ_MODEL"] == rt.READER == pins["GROQ_MODEL"] and os.environ["GEMINI_API_KEY"] == ""
        assert os.environ["TRACECAG_TUTOR_TEMPERATURE"] == "0" and os.environ["TRACECAG_RETRIEVE_BUDGET_VECTOR_MS"] == "5000"
        assert os.environ["TRACECAG_USE_LEARNED_RANKER"] == "off" and os.environ["TRACECAG_ENABLE_JIT_MINIGRAPH"] == "false"
        assert os.environ["V3_ENABLE_GRAPH_ANALYTICS"] == "true" and os.environ["TRACECAG_KG_STRICT_SNAPSHOT"] == "true"
        from api.services.trace_cag.benchmark.ranking import _ranker_enabled

        assert _ranker_enabled() is False   # "off" really turns the learned ranker off
    assert os.environ["GROQ_MODEL"] == "groq/compound-mini" and os.environ["GEMINI_API_KEY"] == "real-looking"


@pytest.mark.parametrize("breakage, name", [("ollama", "ollama_disabled"), ("qwen", "qwen_not_in_gateway"),
                                            ("gemini", "gemini_key_empty"), ("llama", "local_llama_kv_off")])
def test_startup_aborts_before_any_provider_call_when_something_else_could_answer(monkeypatch, h, breakage, name):
    from api.core.config import settings
    from api.services.model_gateway import get_model_gateway

    assert rt.startup_assertions() == {"ollama_disabled": True, "qwen_not_in_gateway": True, "gemini_key_empty": True, "local_llama_kv_off": True}
    if breakage == "ollama":
        monkeypatch.setattr(settings, "OLLAMA_ENABLED", True)
    elif breakage == "qwen":
        monkeypatch.setitem(get_model_gateway()._models, "qwen", object())
    elif breakage == "gemini":
        monkeypatch.setenv("GEMINI_API_KEY", "k")
    else:
        monkeypatch.setenv("TRACECAG_ENABLE_LOCAL_LLAMA_KV", "true")
    with pytest.raises(rt.TutorStartupError, match=name):
        protocol(h, [ON])
    assert h.fake.calls == []


def test_the_snapshot_is_verified_then_copied_and_a_wrong_hash_refuses(tmp_path):
    manifest = json.loads(rt.SNAPSHOT_MANIFEST.read_text())
    want = manifest["snapshots"][rt.SNAPSHOT_NAME]["sha256"]
    with rt.kg_snapshot_copy(tmp_path / "ok") as info:
        assert info["expected_sha256"] == info["source_sha256"] == info["copy_sha256_before"] == want
        assert Path(info["copy_path"]).parent == tmp_path / "ok"   # the COPY is what the KG service is pointed at
    fake_dir = tmp_path / "src"
    fake_dir.mkdir()
    (fake_dir / rt.SNAPSHOT_NAME).write_bytes(b"not the pinned graph")
    with pytest.raises(rt.TutorStartupError, match="pinned"):
        with rt.kg_snapshot_copy(tmp_path / "bad", source_dir=fake_dir):
            pass


# ── 5. cost: measured or an error ────────────────────────────────────────────

def test_a_tutor_row_is_measured_from_the_ledger_for_every_arm(h):
    row = h.rows[0]
    for mode in get_modes("kg_tutor"):
        obs = turn(h, mode, row)
        assert obs.error == "", (mode.name, obs.error)
        usage = obs.retrieval_meta["llm_usage"]
        assert usage["source"] == "provider" and obs.usage_source == "provider"
        assert (obs.prompt_tokens, obs.completion_tokens, obs.total_tokens) == (usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"])
        assert ta.question_cost(obs.as_dict())["source"] == ta.MEASURED
        assert usage["by_role"]["tutor"]["calls"] == 1
    assert [c["kind"] for c in h.fake.calls].count("diagnose") == 1   # asked once, in the first arm


def test_a_row_with_no_ledger_entries_is_an_error_not_an_estimate(h, monkeypatch):
    import api.services.trace_cag.benchmark.qa_generation as qa
    import api.services.trace_cag.generate as generate

    monkeypatch.setattr(generate, "_ledger_add", lambda *a, **k: None)
    monkeypatch.setattr(qa, "_ledger_add", lambda *a, **k: None)
    obs = turn(h, ON, h.rows[0])
    assert "no usage ledger entries" in obs.error
    assert obs.usage_source == "missing" and obs.total_tokens == 0 and obs.retrieval_meta["llm_usage"] is None
    assert ta.question_cost(obs.as_dict())["source"] != ta.MEASURED


def test_unexpected_provider_calls_and_a_missing_tutor_call_are_error_rows():
    from api.services.trace_cag.generate import SAFE_TUTOR_FALLBACK

    good = {"by_role": {"tutor": {"calls": 1}, "diagnose": {"calls": 1}}}
    fresh = {"source": "fresh", "ok": True, "fell_back": False}
    kw = dict(models=[f"groq/{rt.READER}"], reader=rt.READER)
    ok = {"tutor_response": "Nice."}
    assert rt.row_problems(result=ok, summary=good, diag=fresh, **kw) == []
    assert any("tutor calls=2" in p for p in rt.row_problems(result=ok, summary={"by_role": {"tutor": {"calls": 2}, "diagnose": {"calls": 1}}}, diag=fresh, **kw))
    assert any("tutor calls=0" in p for p in rt.row_problems(result=ok, summary={"by_role": {"diagnose": {"calls": 1}}}, diag=fresh, **kw))
    assert any("diagnose calls=2" in p for p in rt.row_problems(result=ok, summary={"by_role": {"tutor": {"calls": 1}, "diagnose": {"calls": 2}}}, diag=fresh, **kw))
    replayed = {"source": "replayed", "ok": True, "fell_back": False}
    assert rt.row_problems(result=ok, summary={"by_role": {"tutor": {"calls": 1}, "replayed_diagnose": {"calls": 1}}}, diag=replayed, **kw) == []
    assert any("diagnose calls=1" in p for p in rt.row_problems(result=ok, summary=good, diag=replayed, **kw))   # a second real diagnosis
    assert any("unexpected provider calls" in p for p in rt.row_problems(result=ok, summary={"by_role": {**good["by_role"], "reader": {"calls": 1}}}, diag=fresh, **kw))
    assert any("fallback" in p for p in rt.row_problems(result={"tutor_response": SAFE_TUTOR_FALLBACK}, summary=good, diag=fresh, **kw))
    assert any("not groq" in p for p in rt.row_problems(result=ok, summary=good, diag=fresh, models=["ollama/x"], reader=rt.READER))


# ── 6. rule fallback ─────────────────────────────────────────────────────────

def test_a_200_with_unparseable_json_is_a_rule_fallback_models_used_cannot_see(h):
    h.fake.diagnosis_text = "{oops}"
    obs = turn(h, ON, h.rows[0])
    assert f"groq/{rt.READER}" in obs.models_used   # the label says Groq answered the diagnosis
    assert "diagnosis fell back to rules" in obs.error and obs.retrieval_meta["diagnosis"]["fell_back"] is True
    assert h.store.entries == {}
    assert [k[0] for k in h.store.failed] == [h.rows[0]["id"]]
    # Every other arm sees the same fallback, not a second try that might succeed in one arm only.
    again = turn(h, OFF, h.rows[0])
    assert "diagnosis fell back to rules" in again.error and again.retrieval_meta["diagnosis"]["source"] == "replayed"
    assert [c["kind"] for c in h.fake.calls].count("diagnose") == 1


def test_no_key_for_the_diagnosis_is_a_rule_fallback_labelled_qwen(h):
    from api.core import groq_key_pool

    keys = iter([None] + ["dry-run-key"] * 20)
    with mock.patch.object(groq_key_pool, "get_available_groq_key", mock.create_autospec(h.real_key_fn, side_effect=lambda **k: next(keys))):
        obs = turn(h, ON, h.rows[0])
    assert "qwen_grammar" in obs.models_used and "diagnosis fell back to rules" in obs.error


def test_the_fallback_row_is_retried_once_then_excluded_from_both_arms_of_a_pair(h):
    h.fake.diagnosis_text = "{oops}"
    result = protocol(h, [OFF, ON])
    assert all(o["error"] for o in result["observations"])
    assert [c["kind"] for c in h.fake.calls if c["kind"] == "diagnose"].count("diagnose") == 2 * len(h.rows)   # asked, then asked once more
    assert result["paired_metrics"] == []
    report = finish(h, result)
    assert not report["run_validation"]["passed"] and any("error rows" in v for v in report["run_validation"]["violations"])


# ── 7. replay ────────────────────────────────────────────────────────────────

def test_the_diagnosis_is_asked_once_and_replayed_identically_to_every_arm(h):
    import api.services.trace_cag.generate as generate

    seen = []
    real = generate._errors_directive
    spy = mock.create_autospec(real, side_effect=lambda *a, **k: (seen.append(copy.deepcopy(a[0])), real(*a, **k))[1])
    with mock.patch.object(generate, "_errors_directive", spy):
        obs = [turn(h, m, h.rows[0]) for m in (OFF, ON, DENSE, OVERLAY)]
    assert [o.retrieval_meta["diagnosis"]["source"] for o in obs] == ["fresh", "replayed", "replayed", "replayed"]
    assert [c["kind"] for c in h.fake.calls].count("diagnose") == 1
    assert len(seen) == 4 and all(s == seen[0] and s for s in seen)   # same errors reach every arm, kg_on and kg_off included
    first = obs[0].retrieval_meta["llm_usage"]["by_role"]
    for later in obs[1:]:
        roles = later.retrieval_meta["llm_usage"]["by_role"]
        assert "diagnose" not in roles and roles["replayed_diagnose"]["total_tokens"] == first["diagnose"]["total_tokens"] > 0
        assert roles["replayed_diagnose"]["http_ms"] == first["diagnose"]["http_ms"]
    lines = (h.tmp / "diagnoses.jsonl").read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["sentence_id"] == h.rows[0]["id"]


def test_a_resumed_run_reuses_the_stored_diagnosis_and_a_changed_text_is_refused(h):
    turn(h, ON, h.rows[0])
    reopened = rt.DiagnosisStore(h.tmp / "diagnoses.jsonl", rt.READER)
    obs = turn(h, OFF, h.rows[0], store=reopened)
    assert obs.retrieval_meta["diagnosis"]["source"] == "replayed" and [c["kind"] for c in h.fake.calls].count("diagnose") == 1
    assert rt.DiagnosisStore(h.tmp / "diagnoses.jsonl", "another/reader").entries == {}
    with pytest.raises(RuntimeError, match="another text"):
        reopened.lookup(h.rows[0]["id"], "a different sentence", next(iter(reopened.entries))[1])


# ── 8. L2 stub and the graph flag reaching the prompt ───────────────────────

def test_the_l2_source_is_a_stub_that_is_asked_and_answers_nothing(h):
    import api.services.trace_cag.retrieve as retrieve_mod

    seen = []
    with rt.tutor_arm(ON), rt.tutor_patches(h.store):
        doc = retrieve_mod.get_doc_intel_service()
        seen.append(doc)
        assert run(doc.query_l2("yesterday", 3)) == []
        with pytest.raises(TypeError):
            doc.query_l2()   # autospec: the stub refuses a call the real service would refuse
    assert not hasattr(retrieve_mod.get_doc_intel_service, "return_value")   # patched back


def test_the_prompt_really_changes_between_kg_on_and_kg_off(h):
    row = h.rows[0]
    on, off = turn(h, ON, row), turn(h, OFF, row)
    assert on.error == off.error == ""
    assert on.retrieval_meta["tutor_call"]["system_sha256"] != off.retrieval_meta["tutor_call"]["system_sha256"]
    prompts = [c["system"] for c in h.fake.calls if c["kind"] == "tutor"]
    assert "Prepositions of time" in prompts[0] and "Prepositions of time" not in prompts[1]
    assert "vector evidence" in prompts[0] and "vector evidence" not in prompts[1]
    assert on.kg_expanded_nodes and off.kg_expanded_nodes == []
    # the replies differ because the prompts do, which is all the fake can say
    assert on.answer != off.answer


def test_dense_drops_only_the_best_first_walk(h):
    dense = turn(h, DENSE, h.rows[0])
    assert dense.kg_expanded_nodes == [] and dense.kg_seed_concepts
    assert h.kg.query_concepts.called   # the vector tier and the concept query are still there


def test_traversal_hands_the_learners_mastery_to_the_walk_and_overlay_does_not(h):
    row = h.rows[0]
    overlay, traversal = turn(h, OVERLAY, row), turn(h, TRAVERSAL, row)
    masteries = [c.kwargs.get("mastery") for c in h.kg.expand_best_first.call_args_list]
    assert masteries[0] is None and masteries[-1] and set(masteries[-1].values()) <= {fls.WEAK, fls.STRONG}
    assert "personalised" not in overlay.graph_update
    assert traversal.graph_update["personalised"] is True and traversal.graph_update["n_states"] > 0 and traversal.graph_update["reason"] == "ok"


# ── 9. the simulated learner ─────────────────────────────────────────────────

def test_opp_a_and_opp_b_are_exact_inverses_and_independent_of_the_sentence():
    ids = [f"concept:vocab.word.w{i}" for i in range(400)] + ["concept:grammar.articles_a_an", "concept:error.tense_confusion"]
    a, b = fls.fake_states("opp_a", ids, now=NOW), fls.fake_states("opp_b", ids, now=NOW)
    assert set(a) == set(b) == set(ids)
    assert all(a[c]["mastery_probability"] + b[c]["mastery_probability"] == pytest.approx(1.0) for c in ids)
    assert {a[c]["mastery_probability"] for c in ids} == {fls.WEAK, fls.STRONG}
    assert a == fls.fake_states("opp_a", ids, gold=["concept:error.tense_confusion"], now=NOW)   # gold changes nothing for a non-oracle learner
    assert all(a[c]["error_count"] == (3 if a[c]["mastery_probability"] == fls.WEAK else 0) for c in ids)
    assert fls.fake_states("oracle", ids, gold=ids[:1])[ids[0]]["mastery_probability"] == fls.WEAK


def test_density_selects_by_hash_and_leaves_the_rest_without_a_record():
    ids = [f"concept:x{i}" for i in range(2000)]
    full, tenth = fls.fake_states("opp_a", ids, density=1.0, now=NOW), fls.fake_states("opp_a", ids, density=0.1, now=NOW)
    assert len(full) == 2000 and set(tenth) <= set(full) and 0.07 < len(tenth) / 2000 < 0.13
    assert all(tenth[c] == full[c] for c in tenth)


def test_the_fake_client_has_the_real_signature_and_is_what_the_pipeline_gets(h):
    from api.clients.learner_state_client import LearnerStateClient, get_learner_state_client

    assert list(inspect.signature(fls.FakeLearnerStateClient.batch_get).parameters) == list(inspect.signature(LearnerStateClient.batch_get).parameters)
    real_like = mock.create_autospec(LearnerStateClient, instance=True)
    assert real_like.batch_get is not None
    with rt.tutor_arm(TRAVERSAL_B) as client:
        assert get_learner_state_client() is client and client.learner == "opp_b"
        result = run(client.batch_get("synth:opp_b", ["concept:a", "concept:a", "concept:b"], deadline=0))
        assert result.degraded is False and result.state_epoch == 1 and set(result.states) == {"concept:a", "concept:b"}


# ── 10. metrics ──────────────────────────────────────────────────────────────

ARTICLE_ROW = {"text": "I shot a moose when I was there", "edits": [
    {"type": "R:DET", "status": "mapped", "usable": True, "windows": [["shot", "the"], ["the", "moose"]]},
    {"type": "R:VERB:TENSE", "status": "mapped", "usable": True, "windows": [["i", "got"]]},
    {"type": "M:ADV", "status": "excluded"}]}


def test_correction_hit_keeps_articles_that_the_squad_normaliser_deletes():
    from tracecag_bench.metrics.text import normalize_answer

    assert "the" not in normalize_answer("Say the moose")   # why metrics/text.py is not used
    assert tm.tutor_tokens("Say ‘the’ Moose, I’d say.") == ["say", "the", "moose", "i'd", "say"]
    assert tm.correction_hit("You should say the moose here.", ARTICLE_ROW) == 0.5
    assert tm.correction_hit("You should say the moose and I got it.", ARTICLE_ROW) == 1.0
    assert tm.correction_hit("You should say moose.", ARTICLE_ROW) == 0.0
    assert tm.correction_any("You should say the moose.", ARTICLE_ROW) == 1.0 and tm.correction_any("Nice.", ARTICLE_ROW) == 0.0
    assert tm.correction_hit("anything", {"edits": [{"status": "excluded"}]}) is None   # no usable edit, no score


def test_windows_must_be_contiguous_tokens_of_the_reply():
    assert tm.correction_hit("the big moose", ARTICLE_ROW) == 0.0
    assert tm.correction_hit("shot the", ARTICLE_ROW) == 0.5


def test_concept_mention_uses_the_frozen_markers_and_ignores_words_the_learner_wrote(h):
    row = {**ARTICLE_ROW, "edits": [{"type": "R:DET", "status": "mapped", "usable": True, "windows": [["the", "x"]]}]}
    assert tm.concept_mention("Remember the Definite   Article here.", row, h.markers) == 1.0
    assert tm.concept_mention("Nice sentence.", row, h.markers) == 0.0
    assert tm.concept_mention("Remember the definite article.", {**row, "text": "I wrote the definite article."}, h.markers) == 0.0
    assert tm.concept_mention("Mind your conjunctions.", row, h.markers) == 0.0   # a marker of another type does not count
    assert tm.concept_mention("x", {"edits": [{"status": "excluded"}]}, h.markers) is None
    assert tm.any_marker("Mind your conjunctions.", row, h.markers) == 1.0


def test_the_marker_file_is_loaded_only_if_it_is_the_frozen_one(tmp_path):
    tampered = tmp_path / "concept_mention_markers.json"
    tampered.write_text(wl.DATA_DIR.joinpath("concept_mention_markers.json").read_text().replace("conjunction", "conjunctions!", 1))
    with pytest.raises(RuntimeError, match="changed after the freeze"):
        tm.load_markers(tampered)
    assert tm.load_markers()["schema_version"] == 1


# ── 11. paired statistics ────────────────────────────────────────────────────

def _scored(mode, sid, hit, mention, error=""):
    return {"mode": mode, "sample_id": sid, "error": error, "is_warm": False, "answer": "x", "gold_answers": [],
            "retrieval_meta": {"tutor_scores": {"correction_hit": hit, "concept_mention": mention}}}


def test_holm_runs_inside_a_comparison_across_its_two_primaries():
    rows = [{"p_value": 0.04}, {"p_value": 0.01}]
    paired._holm_correct(rows)
    assert [r["p_value_holm"] for r in rows] == [pytest.approx(0.04), pytest.approx(0.02)]   # hand: 2*0.01, then max(0.02, 1*0.04)
    off_hit, on_hit = [0, 0, 0, 0, 1, 1], [1, 1, 1, 0, 1, 1]
    obs = [_scored("tutor_kg_off", f"s{i}", off_hit[i], 0) for i in range(6)] + [_scored("tutor_kg_on", f"s{i}", on_hit[i], 0) for i in range(6)]
    obs += [_scored("tutor_kg_dense", f"s{i}", on_hit[i], 0) for i in range(6)]
    fair = fairness_report([OFF, ON, DENSE])
    result = paired.paired_metric_deltas(obs, fair, tr.tutor_scorers())
    assert len(result) == 4 and {r["multiple_testing"] for r in result} == {"holm_family_2"}   # not holm_family_4: no pooling across comparisons
    hit = next(r for r in result if r["metric"] == "correction_hit" and r["comparison_id"] == "tutor_kg_on__minus__tutor_kg_off")
    mention = next(r for r in result if r["metric"] == "concept_mention" and r["comparison_id"] == "tutor_kg_on__minus__tutor_kg_off")
    # diffs = [1,1,1,0,0,0]: mean 0.5, 3 wins; a resample is all zeros with probability 1/2**6, so p is about 2/64
    assert (hit["n"], hit["wins"], hit["losses"]) == (6, 3, 0) and hit["mean_delta"] == pytest.approx(0.5)
    assert hit["p_value"] == pytest.approx(2 / 64, abs=0.01) and hit["p_value"] < 0.05
    assert mention["mean_delta"] == 0 and mention["p_value"] == 1.0 and mention["p_value_holm"] == 1.0
    assert hit["p_value_holm"] == pytest.approx(min(1.0, 2 * hit["p_value"])) and hit["p_value_holm"] > 0.05 and not hit["significant_holm_0_05"]
    assert (hit["from"], hit["to"]) == ("tutor_kg_off", "tutor_kg_on")


def test_pairing_is_on_sentence_id_and_an_error_row_leaves_both_arms_of_that_pair():
    obs = [_scored("tutor_kg_off", f"s{i}", 0, 0) for i in range(5)] + [_scored("tutor_kg_on", f"s{i}", 1, 0, error="x" if i == 2 else "") for i in range(5)]
    (row, _) = paired.paired_metric_deltas(obs, fairness_report([OFF, ON]), tr.tutor_scorers())[:2]
    assert row["n"] == 4 and row["mean_delta"] == 1.0
    reversed_ = list(reversed(obs))   # file order does not matter, the sentence id does
    assert paired.paired_metric_deltas(reversed_, fairness_report([OFF, ON]), tr.tutor_scorers())[0]["mean_delta"] == 1.0


def test_the_f1_path_of_paired_deltas_is_unchanged():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        runpy.run_module("tracecag_bench.reporting.paired", run_name="__main__")   # the module's own self-check, F1 and Holm over the report


def test_verdicts_follow_the_decision_rule():
    def row(metric, lo, hi, ph, n=500):
        return {"comparison_id": "c", "metric": metric, "ci_low": lo, "ci_high": hi, "p_value_holm": ph, "n": n}

    assert tr.verdicts([row("a", 0.01, 0.1, 0.01), row("b", -0.1, 0.1, 0.5)])[0]["verdict"].startswith("a: improved; b: no effect detected at n=500")
    assert tr.verdicts([row("a", 0.01, 0.1, 0.01), row("b", -0.2, -0.01, 0.01)])[0]["verdict"] == "trade-off"
    assert tr.verdicts([row("a", 0.01, 0.1, 0.2), row("b", 0.0, 0.1, 0.01)])[0]["per_metric"]["a"].startswith("no effect")   # p not significant after Holm
    assert tr.verdicts([row("a", 0.01, 0.1, 0.01, n=120), row("b", 0.01, 0.1, 0.01, n=120)])[0]["evidence"].startswith("exploratory")
    # 5.7.14: KG cut the wrong-label rate and raised in-KG correctness; both are improvements, not a trade-off
    v = tr.verdicts([row("qa_wrong_label", -0.54, -0.37, 0.001), row("qa_in_kg_correct", 0.23, 0.40, 0.001)])[0]
    assert v["per_metric"]["qa_wrong_label"] == "improved" and v["verdict"] != "trade-off"
    assert tr.verdicts([row("qa_fabrication", 0.02, 0.1, 0.01)])[0]["per_metric"]["qa_fabrication"] == "worsened"


def test_merge_reports_keeps_a_cross_report_pair_attributable():
    def report(modes):
        rows = [_scored(m.name, f"s{i}", i % 2, 0) for m in modes for i in range(4)]
        return {"observations": rows, "fairness": fairness_report(modes), "sample_concurrency": {m.name: 1 for m in modes}}

    first, second, third = report([OFF, ON]), report([DENSE]), report([OVERLAY, TRAVERSAL])
    assert second["fairness"].get("parents_not_in_run") is None   # one arm alone: the report cannot name its parent
    alone = paired.comparison_pairs(first["fairness"], ["tutor_kg_off", "tutor_kg_on", "tutor_kg_dense"])
    assert alone[-1] == ("tutor_kg_off", "tutor_kg_dense", {}, False)   # what a naive merge reports: baseline, NOT attributable
    rows, conc, fair = ta.merge_reports([first, second, third])
    by_to = {c["to"]: c for c in fair["comparisons"]}
    assert by_to["tutor_kg_dense"]["from"] == "tutor_kg_on" and by_to["tutor_kg_dense"]["attributable"] and list(by_to["tutor_kg_dense"]["varying"]) == ["kg_expansion"]
    assert by_to["tutor_overlay"]["from"] == "tutor_kg_on" and by_to["tutor_traversal"]["from"] == "tutor_overlay"
    assert all(c["attributable"] for c in fair["comparisons"]) and fair["all_attributable"]
    merged = ta.three_axis_table(rows, fair, conc, scorers=tr.tutor_scorers())
    assert {p["to"] for p in merged["paired"]} == {"tutor_kg_on", "tutor_kg_dense", "tutor_overlay", "tutor_traversal"}
    assert all(p["attributable"] for p in merged["paired"])
    assert [r["metric"] for r in paired.paired_metric_deltas(rows, fair, tr.tutor_scorers())].count("correction_hit") == 4


# ── 12 / 13. a whole run: observability, validation, A/A ────────────────────

@pytest.fixture()
def good(h):
    with rt.no_network():
        result = protocol(h, get_modes("kg_tutor"), aa_repeat=True)
    return h, result, finish(h, result)


def test_a_clean_run_validates_and_reports_what_the_spec_asks_for(good):
    h, result, report = good
    assert report["run_validation"] == {"passed": True, "violations": []}, report["run_validation"]
    assert report["schema_version"] == 3 and report["protocol"] == "tutor"
    t = report["tutor"]
    assert t["assertions"] == {"ollama_disabled": True, "qwen_not_in_gateway": True, "gemini_key_empty": True, "local_llama_kv_off": True}
    assert t["pins"]["TRACECAG_TUTOR_TEMPERATURE"] == "0" and t["pins"]["GROQ_MODEL"] == rt.READER and t["pins"]["KUZU_DB_PATH"].endswith(rt.SNAPSHOT_NAME)
    assert t["frozen_sha256"] == wl.FROZEN_SHA256 and t["kg_snapshot"]["copy_sha256_before"] == t["kg_snapshot"]["expected_sha256"]
    assert t["deviations"]["temperature"] == {"product": 0.7, "benchmark": 0}
    arms = report["three_axis"]["arms"]
    assert set(arms) == {m.name for m in get_modes("kg_tutor")} and {a["cost_source"] for a in arms.values()} == {"measured"}
    assert report["provenance"]["prompt_sha256"] and all(report["provenance"][k] for k in tr.REQUIRED_PROVENANCE)
    # replay: one diagnosis per sentence for six arms
    assert [c["kind"] for c in h.fake.calls].count("diagnose") == len(h.rows)
    # observability: the traversal fields reach the report rows, and the three rates are there
    trav = [o for o in report["observations"] if o["mode"] == "tutor_traversal"]
    assert all(o["graph_update"]["personalised"] is True and o["graph_update"]["reason"] == "ok" for o in trav)
    s = report["summaries"]["tutor_traversal"]
    assert s["personalised_rate"]["rate"] == 1.0 and s["traversal_reasons"] == {"ok": len(h.rows)}
    assert s["routed_turn_rate"]["n"] == len(h.rows) and s["vector_budget_exhausted_rate"]["rate"] == 0.0 and s["hint_rate"]["n"] == len(h.rows)
    assert report["summaries"]["tutor_kg_off"]["routed_turn_rate"]["rate"] == 0.0 and "personalised_rate" not in report["summaries"]["tutor_kg_off"]
    assert s["shared_diagnosis_tokens"] > 0 and "diagnose" not in s["tokens_by_role"]
    # the flag reaches the prompt: every sentence differs between off and on
    diff = next(r for r in report["prompt_diff"] if (r["from"], r["to"]) == ("tutor_kg_off", "tutor_kg_on"))
    assert diff["differing"] == diff["n"] == len(h.rows)
    # temperature A/A: the same arm, the same sentences, again
    assert t["aa_repeat"]["mode"] == "tutor_kg_on" and t["aa_repeat"]["identical_response_rate"] == 1.0 and t["aa_repeat"]["identical_prompt_rate"] == 1.0
    json.dumps(report, default=str)   # serialises, graph_update included
    table = ta.render_markdown(report["three_axis"])   # the generic viewer prints the tutor metrics, not an F1 against no gold answer
    assert "correction_hit [95% CI]" in table and "ΔF1" not in table and "tutor_kg_on − tutor_kg_off" in table
    assert "Validation: PASS" in capsys_text(report)


def capsys_text(report):
    import io
    from contextlib import redirect_stdout

    buf = io.StringIO()
    with redirect_stdout(buf):
        tr.print_summary(report)
    return buf.getvalue()


def test_no_network_and_no_real_key_were_touched(good, monkeypatch):
    h, _, report = good
    assert {c["authorization"] for c in h.fake.calls} == {"Bearer dry-run-key"} and {c["provider"] for c in h.fake.calls} == {"groq"}
    monkeypatch.setenv("GROQ_API_KEY", "gsk_REAL_SENTINEL")
    assert "gsk_REAL_SENTINEL" not in json.dumps(report, default=str)
    with rt.no_network():
        with pytest.raises(RuntimeError, match="network is off"):
            socket.create_connection(("127.0.0.1", 9), timeout=0.1)
    assert socket.socket.connect is not None   # patched back


MUTATIONS = {
    "error rate": lambda r: r["observations"][0].update(error="x"),
    "non-Groq answer": lambda r: r["observations"][0].update(models_used=["retrieval_fusion", "ollama/lexilingo-qwen3-1.7b"]),
    "frozen sha": lambda r: r["tutor"]["frozen_sha256"].update({"errant_concept_map.json": "0" * 64}),
    "snapshot sha": lambda r: r["tutor"]["kg_snapshot"].update(copy_sha256_before="1" * 64),
    "missing pin": lambda r: r["tutor"]["pins"].pop("TRACECAG_TUTOR_TEMPERATURE"),
    "wrong pin": lambda r: r["tutor"]["pins"].update(TRACECAG_RETRIEVE_BUDGET_VECTOR_MS="80"),
    "reader pin": lambda r: r["tutor"]["pins"].update(GROQ_MODEL="groq/compound-mini"),
    "assertions": lambda r: r["tutor"]["assertions"].update(ollama_disabled=False),
    "cost": lambda r: r["three_axis"]["arms"]["tutor_kg_on"].update(cost_source="estimated"),
    "provenance": lambda r: r["provenance"].pop("implementation_sha256"),
    "schema": lambda r: r.update(schema_version=2),
    "dry run": lambda r: r["tutor"].update(dry_run=True),
}


@pytest.mark.parametrize("name", MUTATIONS)
def test_validation_fails_on_each_thing_it_is_meant_to_catch(good, name):
    _, _, report = good
    assert tr.tutor_violations(report) == []
    broken = copy.deepcopy(report)
    MUTATIONS[name](broken)
    found = tr.tutor_violations(broken)
    assert found, name
    keyword = {"error rate": "error rows", "non-Groq answer": "non-Groq answer", "frozen sha": "frozen file", "snapshot sha": "snapshot sha256",
               "missing pin": "missing pin", "wrong pin": "pin TRACECAG_RETRIEVE_BUDGET_VECTOR_MS", "reader pin": "reader is", "assertions": "assertions",
               "cost": "not measured", "provenance": "provenance", "schema": "provenance", "dry run": "dry run"}[name]
    assert any(keyword in v for v in found), found


def test_a_run_answered_by_ollama_fails_end_to_end(h):
    class OllamaAnswers(rt.FakeGroq):
        async def __call__(self, *, provider, **kw):
            if provider == "ollama":
                return rt.FakeResponse(status_code=200, text="", json=lambda: {"message": {"content": "local answer"}})
            if "grammar analyzer" in kw["payload"]["messages"][0]["content"]:
                return await super().__call__(provider=provider, **kw)
            return rt.FakeResponse(status_code=500, text="down", json=lambda: {})

    h.fake.__class__ = OllamaAnswers   # same recorder, different behaviour; a nested fake_provider would try to spec a mock
    result = protocol(h, [ON])
    assert all("not groq/" in o["error"] for o in result["observations"])
    assert result["observations"][0]["models_used"][-1] == "ollama/lexilingo-qwen3-1.7b"
    report = finish(h, result)
    assert not report["run_validation"]["passed"]
    assert any("non-Groq answer ollama" in v for v in report["run_validation"]["violations"])


def test_a_resumed_run_does_not_pay_twice(h, monkeypatch):
    path = h.tmp / "ckpt.jsonl"
    monkeypatch.setenv("TRACECAG_CHECKPOINT", str(path))
    first = protocol(h, [ON])
    calls_before = len(h.fake.calls)
    again = protocol(h, [ON])
    assert len(h.fake.calls) == calls_before   # every row came back from the checkpoint, diagnosis included
    assert [o["answer"] for o in again["observations"]] == [o["answer"] for o in first["observations"]]
    # a dry run neither reads nor writes it
    protocol(h, [ON], dry_run=True)
    assert len(h.fake.calls) > calls_before and len(path.read_text().splitlines()) == len(h.rows)


def test_the_clean_sentences_are_scored_for_false_alarms_only(h):
    result = protocol(h, [OFF, ON], rows=h.clean)
    assert all(o["error"] == "" for o in result["observations"])
    s = result["summaries"]["tutor_kg_on"]
    assert s["clean_marker_rate"]["n"] == len(h.clean) and s["correction_hit"] is None and result["paired_metrics"] == []
    assert tm.score_row("Fine.", h.clean[0], h.markers)["correction_hit"] is None


def test_campaign_token_accounting_skips_replayed_diagnosis(tmp_path):
    sys.path.insert(0, str(BENCH))
    import campaign as camp

    usage = lambda replayed: {"calls": 2, "total_tokens": 300, "by_role": {"tutor": {"total_tokens": 200}, ("replayed_diagnose" if replayed else "diagnose"): {"total_tokens": 100}}}  # noqa: E731
    (tmp_path / "r.json").write_text(json.dumps({"observations": [{"mode": "tutor_kg_off", "llm_usage": usage(False)}, {"mode": "tutor_kg_on", "llm_usage": usage(True)}]}))
    assert camp.tokens_in_report(tmp_path / "r.json") == 300 + 200


# ── later additions: a diagnosis with no JSON, top-up, oracle, clean rule ───

def test_a_diagnosis_with_no_json_object_is_a_fallback_even_though_rules_were_never_called(h):
    h.fake.diagnosis_text = "The sentence looks fine to me."   # the node reads this as "no errors" and returns normally
    obs = turn(h, ON, h.rows[0])
    assert "diagnosis fell back to rules" in obs.error and f"groq/{rt.READER}" in obs.models_used


def test_short_of_the_target_the_next_sentences_go_through_every_arm_up_to_the_cap(h):
    a, b, c = h.rows
    rows = [a, b, c, {**a, "id": "X.1"}, {**c, "id": "X.2"}, {**b, "id": "X.3"}]
    bad = b["text"]

    class FailsOne(rt.FakeGroq):
        async def __call__(self, *, provider, **kw):
            diagnosing = "grammar analyzer" in kw["payload"]["messages"][0]["content"]
            self.diagnosis_text = "{oops}" if diagnosing and f'"{bad}"' in kw["payload"]["messages"][-1]["content"] else None
            return await super().__call__(provider=provider, **kw)

    h.fake.__class__ = FailsOne
    result = protocol(h, [OFF, ON], rows=rows, n=2, top_up=True, valid_target=4, max_rows=5)
    top = result["tutor"]["top_up"]
    assert top["batches"] == [{"from_row": 2, "rows": 3, "valid_pairs_before": 1}] and result["tutor"]["n_sentences"] == 5 and top["valid_pairs"] == 4
    assert sorted({o["sample_id"] for o in result["observations"]}) == sorted(r["id"] for r in rows[:5])
    assert len(result["observations"]) == 5 * 2   # X.3 is past the cap and never asked
    without = protocol(h, [OFF, ON], rows=rows, n=2)
    assert without["tutor"]["top_up"]["batches"] == [] and without["tutor"]["n_sentences"] == 2


def test_the_oracle_learner_cannot_be_an_arm(h):
    oracle = ON.__class__(**{**ON.__dict__, "name": "tutor_oracle", "learner": "oracle", "learner_state_mode": "read"})
    with pytest.raises(rt.TutorStartupError, match="oracle"):
        with rt.tutor_arm(oracle):
            pass


def test_the_clean_sentences_refuse_the_other_arms(h):
    with pytest.raises(RuntimeError, match="on tutor_kg_off and tutor_kg_on only"):
        protocol(h, [OFF, DENSE], rows=h.clean, dataset="wi_locness_clean")


def test_an_unsure_diagnosis_routes_to_ask_clarify_which_is_an_error_row_not_another_provider(h):
    h.fake.diagnosis_text = json.dumps({"errors": [], "intent": "correct", "fluency_score": 0.3, "grammar_score": 0.3, "confidence": 0.3, "facts": {}})
    obs = turn(h, ON, h.rows[0])
    assert "tutor calls=0" in obs.error and obs.models_used[-1] in tr.NO_ANSWER_LABELS and not [c for c in h.fake.calls if c["kind"] == "tutor"]
    report = {"observations": [obs.as_dict()], "tutor": {}}
    assert not any("non-Groq answer" in v for v in tr.tutor_violations(report))
    assert any("error rows" in v for v in tr.tutor_violations(report))


# ── 5.7.10 aligned state ─────────────────────────────────────────────────────

PERS = get_modes("kg_tutor_personalization")
WEAK_G, STRONG_G, PLACEBO_G, WEAK_REPEAT = PERS


def _readable(concept):
    return concept.split(":")[-1].replace(".", " ").replace("_", " ").strip()


def test_aligned_state_arms_differ_from_weak_in_exactly_one_field():
    report = fairness_report(PERS)
    assert report["all_attributable"] and report["baseline"] == "tutor_pers_weak"
    assert {(c["from"], c["to"]): list(c["varying"]) for c in report["comparisons"]} == {
        ("tutor_pers_weak", "tutor_pers_strong"): ["state_policy"],
        ("tutor_pers_weak", "tutor_pers_placebo"): ["state_policy"],
        ("tutor_pers_weak", "tutor_pers_weak_repeat"): ["repeat"],
    }
    assert {m.diag_bridge for m in PERS} == {"closed"} and {m.learner_state_mode for m in PERS} == {"read"}
    assert not any(m.kg_mastery_traversal for m in PERS) and all(m.kg_enabled and m.kg_expansion for m in PERS)


def test_the_new_fields_default_to_the_old_behaviour_and_stay_out_of_older_arms_fields():
    new = {"state_policy", "diag_bridge", "repeat"}
    for m in MODES.values():
        if m not in PERS:
            assert (m.state_policy, m.diag_bridge, m.repeat) == ("", "off", 0) and not new & set(m.comparable_fields()), m.name
    assert all(new <= set(m.comparable_fields()) for m in PERS)
    config = BenchmarkConfig(model=rt.READER, evidence_mode="tutor")
    keys = {m.name: tutor_protocol.checkpoint_key(m, config, {"pins": {}}) for m in PERS}
    assert len(set(keys.values())) == 4   # the repeat is a different arm to the checkpoint, so it is asked again


def test_an_arm_pins_the_diagnosis_bridge_and_uses_the_aligned_client_then_puts_both_back():
    from api.clients import learner_state_client
    from api.core.config import settings

    before, client_before = settings.KG_DIAGNOSIS_BRIDGE, learner_state_client._CLIENT
    with rt.tutor_arm(ON):
        assert settings.KG_DIAGNOSIS_BRIDGE == "off" and isinstance(learner_state_client._CLIENT, fls.FakeLearnerStateClient)
    with rt.tutor_arm(WEAK_G):
        assert settings.KG_DIAGNOSIS_BRIDGE == "closed" and isinstance(learner_state_client._CLIENT, fls.AlignedLearnerStateClient)
        assert settings.LEARNER_STATE_MODE == "read"
    assert settings.KG_DIAGNOSIS_BRIDGE == before and learner_state_client._CLIENT is client_before
    for broken in (WEAK_G.__class__(**{**WEAK_G.__dict__, "state_policy": "nope"}), WEAK_G.__class__(**{**WEAK_G.__dict__, "diag_bridge": "x"}),
                   WEAK_G.__class__(**{**WEAK_G.__dict__, "learner_state_mode": "off"})):
        with pytest.raises(rt.TutorStartupError):
            with rt.tutor_arm(broken):
                pass


@pytest.mark.parametrize("policy, weak_ids", [("weak_g", {"concept:a"}), ("strong_g", set()), ("placebo_g", {"concept:b"})])
def test_the_aligned_client_has_one_weak_concept_and_every_record_three_errors(policy, weak_ids):
    client = fls.AlignedLearnerStateClient(policy)
    token = fls.PERS_ROW.set({"g": "concept:a", "d": "concept:b", "policy": policy})
    try:
        result = run(client.batch_get("u", ["concept:a", "concept:b", "concept:c"], deadline=0.0))
    finally:
        fls.PERS_ROW.reset(token)
    assert {c: s["mastery_probability"] for c, s in result.states.items()} == {c: 0.2 if c in weak_ids else 0.8 for c in ("concept:a", "concept:b", "concept:c")}
    assert {s["error_count"] for s in result.states.values()} == {3} and not result.degraded
    with pytest.raises(ValueError):
        fls.AlignedLearnerStateClient("nope")


def test_without_a_row_nothing_is_weak_so_the_hint_cannot_fire_by_accident():
    result = run(fls.AlignedLearnerStateClient("weak_g").batch_get("u", ["concept:a"], deadline=0.0))
    assert result.states["concept:a"]["mastery_probability"] == 0.8


def test_the_excl_hint_metric_drops_the_markers_the_hint_itself_says_and_leaves_the_old_ones_alone():
    markers = tm.load_markers()
    row = {"text": "I go yesterday .", "edits": [{"type": "R:VERB:TENSE", "status": "mapped", "usable": True, "windows": [["went"]]}]}
    said_by_hint = "Use the past simple here."
    assert tm.concept_mention(said_by_hint, row, markers) == 1.0
    assert tm.concept_mention_excl_hint(said_by_hint, row, markers, "grammar past simple") == 0.0
    assert tm.concept_mention_excl_hint(said_by_hint + " Mind the tenses.", row, markers, "grammar past simple") == 1.0   # another marker survives
    assert tm.concept_mention_excl_hint(said_by_hint, row, markers, "") == 1.0 == tm.concept_mention_excl_hint(said_by_hint, row, markers)
    assert tm.concept_mention_excl_hint("Well done.", {"text": "ok", "edits": []}, markers, "x") is None
    scores = tm.score_row(said_by_hint, row, markers, "grammar past simple")
    assert scores["concept_mention"] == 1.0 and scores["concept_mention_excl_hint"] == 0.0
    assert {"correction_hit", "correction_any", "concept_mention", "marker_any", "response_tokens"} <= set(scores)
    assert tm.score_row(said_by_hint, row, markers)["concept_mention_excl_hint"] == scores["concept_mention"]


def test_donor_mention_counts_only_markers_of_the_donor_that_the_sentence_does_not_share():
    markers = tm.load_markers()
    row = {"text": "I go yesterday .", "edits": [{"type": "R:VERB:TENSE", "status": "mapped"}]}
    assert tm.donor_mention("Check the preposition.", row, markers, ["R:PREP"]) == 1.0
    assert tm.donor_mention("Use the past simple.", row, markers, ["R:PREP"]) == 0.0
    assert tm.donor_mention("Check the preposition.", row, markers, []) is None


def test_the_fake_provider_gives_each_sentence_its_own_closed_label():
    fake = rt.FakeGroq({"s one": [("a", "b")], "s two": [("c", "d")]}, closed_type_of={"s one": "preposition"})
    user = 'Sentence: "s one"\nTYPES: x'
    body = run(fake(provider="groq", url="u", payload={"messages": [{"content": "grammar analyzer"}, {"content": user}]})).json()
    assert json.loads(body["choices"][0]["message"]["content"])["errors"][0]["type"] == "preposition"
    other = run(fake(provider="groq", url="u", payload={"messages": [{"content": "grammar analyzer"}, {"content": user.replace("s one", "s two")}]})).json()
    assert json.loads(other["choices"][0]["message"]["content"])["errors"][0]["type"] == "grammar"


@pytest.fixture()
def s1(h):
    from tracecag_bench import cli

    h.fake.gold_spans = cli._fake_diagnoses(h.rows)   # a span that is really in each sentence, or the node drops the error
    h.fake.closed_type_of = cli._perfect_labels(h.rows)
    run(cli._seed_dry_store(h.rows, h.store))
    return h


def test_s1_is_decided_from_the_stored_closed_diagnoses_and_never_asks_the_provider(s1):
    calls = len(s1.fake.calls)
    rows, info = tutor_protocol.select_s1(s1.rows, s1.store, 30)
    assert len(s1.fake.calls) == calls and info["selected"] == len(rows) == len(s1.rows) and info["skipped_not_in_store"] == 0
    assert [r["id"] for r in rows] == [r["id"] for r in s1.rows]   # registered order
    for r in rows:
        assert r["pers"]["g"] in r["gold_concepts"] and r["pers"]["d"] != r["pers"]["g"] and r["pers"]["donor_id"] != r["id"]
    unseen = {**s1.rows[0], "id": "X.new", "text": "A sentence nobody diagnosed ."}
    rows2, info2 = tutor_protocol.select_s1([unseen, *s1.rows], s1.store, 3)
    assert [r["id"] for r in rows2] == [r["id"] for r in s1.rows] and info2["skipped_not_in_store"] == 1
    with pytest.raises(rt.DiagnosisIntegrityError):   # replay-only: asking would be an integrity error, not a provider call
        s1.store.lookup("X.new", "t", "0" * 64)


def test_s1_needs_two_sentences_and_a_donor_with_another_concept(s1):
    with pytest.raises(RuntimeError, match="at least 2"):
        tutor_protocol.select_s1(s1.rows[:1], s1.store, 30)
    same = [s1.rows[0], {**s1.rows[1]}]
    with pytest.raises(RuntimeError, match="no placebo donor"):
        tutor_protocol.select_s1(same, s1.store, 30)


def test_aligned_arms_need_the_s1_stratum_and_refuse_top_up(h):
    with pytest.raises(RuntimeError, match="needs the S1 stratum"):
        protocol(h, [WEAK_G])
    with pytest.raises(RuntimeError, match="do not combine"):
        protocol(h, [ON], stratum="s1", top_up=True)
    with pytest.raises(ValueError, match="stratum"):
        protocol(h, [ON], stratum="s2")


def test_an_aligned_arm_on_a_row_without_s1_or_with_a_fresh_diagnosis_is_an_error_row(h):
    obs = turn(h, WEAK_G, h.rows[0])
    assert "aligned-state arm needs an S1 row" in obs.error


def test_aligned_arms_end_to_end_the_hint_follows_the_state_and_the_placebo_points_elsewhere(s1, monkeypatch):
    result = protocol(s1, list(PERS), stratum="s1", n=3)
    info = result["tutor"]["stratum"]
    assert info["stratum"] == "s1" and info["selected"] == 3 and result["tutor"]["n_sentences"] == 3
    by = {m: {o["sample_id"]: o for o in result["observations"] if o["mode"] == m} for m in (a.name for a in PERS)}
    assert all(not o["error"] for rows in by.values() for o in rows.values()), [o["error"] for rows in by.values() for o in rows.values()]
    for sid, pers in info["pers"].items():
        call = lambda arm: by[arm][sid]["retrieval_meta"]["tutor_call"]   # noqa: E731
        assert call("tutor_pers_weak")["has_struggle_hint"] and call("tutor_pers_weak")["hint_phrase"] == _readable(pers["g"])
        assert not call("tutor_pers_strong")["has_struggle_hint"] and call("tutor_pers_strong")["hint_phrase"] == ""
        assert call("tutor_pers_placebo")["has_struggle_hint"] and call("tutor_pers_placebo")["hint_phrase"] == _readable(pers["d"])
        assert by["tutor_pers_weak_repeat"][sid]["answer"] == by["tutor_pers_weak"][sid]["answer"]
        assert by["tutor_pers_placebo"][sid]["retrieval_meta"]["pers"]["d"] == pers["d"]
    tutor_calls = [c for c in s1.fake.calls if c["kind"] == "tutor"]
    weak_prompts, strong_prompts, placebo_prompts = tutor_calls[0:3], tutor_calls[3:6], tutor_calls[6:9]
    for row, w, s, p in zip(info["ids"], weak_prompts, strong_prompts, placebo_prompts):
        correction = s1.fake.gold_spans[next(r["text"] for r in s1.rows if r["id"] == row)][0][1]
        assert "struggling" in w["system"] and "struggling" not in s["system"] and w["system"] != p["system"]
        assert all(correction in c["system"] for c in (w, s, p))   # the errors found are the sentence's own in every arm
    checks = result["pers_checks"]
    assert checks["hint_rate"]["tutor_pers_weak"]["rate"] == 1.0 == checks["hint_rate"]["tutor_pers_placebo"]["rate"]
    assert checks["hint_rate"]["tutor_pers_strong"]["rate"] == 0.0 and checks["harness_valid"] is True
    assert checks["identical_response_rate"] == 1.0 and checks["checks"]["2_identical_response_rate"] is True
    # the fake reader says nothing about the hint, so no pair is discordant: condition 3 stops the line, as registered
    assert checks["discordant"]["discordant"] == 0 and checks["checks"]["3_discordant_pairs"] is False and checks["stop"] == "3_discordant_pairs"
    assert {d["metric"] for d in checks["deltas"]} == {"concept_mention", "concept_mention_excl_hint", "correction_hit"} and len(checks["deltas"]) == 9
    assert {d["evidence"] for d in checks["deltas"]} == {"thăm dò (n<500)"}
    assert not any("condition 1" in v for v in tr.tutor_violations({**finish(s1, result, [r for r in s1.rows])}))


def test_a_reader_that_follows_the_hint_passes_the_third_condition_and_excl_hint_removes_the_echo(s1, monkeypatch):
    original = rt.FakeGroq.__call__

    async def follows_the_hint(self, **kw):
        resp = await original(self, **kw)
        if "struggling with" in str(kw["payload"]["messages"][0]["content"]):
            body = resp.json()
            body["choices"][0]["message"]["content"] += " Mind the preposition and the verb tense."
            return rt.FakeResponse(status_code=200, elapsed=resp.elapsed, text="", json=lambda: body)
        return resp

    monkeypatch.setattr(rt.FakeGroq, "__call__", follows_the_hint)
    result = protocol(s1, list(PERS), stratum="s1", n=3)
    checks = result["pers_checks"]
    d = checks["discordant"]
    assert d["n"] == 3 and d["discordant"] == 3 and d["weak_mentions_strong_does_not"] == 3 and d["p_d"] == 1.0
    assert checks["checks"] == {"1_hint_rates": True, "2_identical_response_rate": True, "3_discordant_pairs": True} and checks["all_pass"] and checks["stop"] is None
    delta = {(r["comparison"], r["metric"]): r for r in checks["deltas"]}
    assert delta[("tutor_pers_strong - tutor_pers_weak", "concept_mention")]["mean_delta"] == -1.0
    # "preposition" is in the hint of the two preposition sentences ("error preposition confusion") and is dropped there
    excl = delta[("tutor_pers_strong - tutor_pers_weak", "concept_mention_excl_hint")]["mean_delta"]
    assert -1.0 < excl < 0.0
    assert checks["donor_mention"]["n"] == 3


def test_a_hint_rate_that_breaks_condition_one_makes_the_report_invalid_and_missing_arms_are_not_a_pass():
    def obs(mode, hint, sid="a"):
        return {"mode": mode, "sample_id": sid, "answer": "x", "error": "", "retrieval_meta": {"tutor_call": {"has_struggle_hint": hint}, "tutor_scores": {"concept_mention": 0.0}}}

    fair = {"baseline": "tutor_pers_weak", "comparisons": []}
    broken = tr.pers_checks([obs("tutor_pers_weak", True), obs("tutor_pers_strong", True), obs("tutor_pers_placebo", True)], fair)
    assert broken["checks"]["1_hint_rates"] is False and broken["harness_valid"] is False and broken["stop"] == "1_hint_rates"
    assert any("condition 1" in v for v in tr.tutor_violations({"pers_checks": broken, "tutor": {}}))
    alone = tr.pers_checks([obs("tutor_pers_weak", True)], fair)
    assert alone["checks"] == {"1_hint_rates": None, "2_identical_response_rate": None, "3_discordant_pairs": None} and alone["all_pass"] is False
    low = tr.pers_checks([obs("tutor_pers_weak", True, f"s{i}") for i in range(20)] + [{**obs("tutor_pers_weak", False, "z")}], fair)
    assert low["hint_rate"]["tutor_pers_weak"]["rate"] < 1.0


def test_holm_and_exact_mcnemar_match_hand_values():
    assert tr.holm([0.01, 0.04]) == [0.02, 0.04] and tr.holm([0.04, 0.01]) == [0.04, 0.02] and tr.holm([0.03, 0.02]) == [0.04, 0.04]
    assert tr.mcnemar_exact_p(0, 0) == 1.0 and tr.mcnemar_exact_p(2, 0) == 0.5 and abs(tr.mcnemar_exact_p(8, 1) - 0.0390625) < 1e-12
    assert tr.pers_evidence(30) == tr.PERS_EVIDENCE and tr.pers_evidence(221).startswith("xác nhận") and tr.pers_evidence(500).startswith("báo cáo")


def test_the_primary_family_is_weak_minus_strong_holm_adjusted_with_non_inferiority_and_an_unseen_slice():
    def obs(mode, sid, mention, hit):
        return {"mode": mode, "sample_id": sid, "answer": "x", "error": "",
                "retrieval_meta": {"tutor_call": {"has_struggle_hint": mode != "tutor_pers_strong"}, "tutor_scores": {"concept_mention": mention, "correction_hit": hit}}}

    fair = {"baseline": "tutor_pers_weak", "comparisons": [{"from": "tutor_pers_weak", "to": "tutor_pers_strong", "varying": {"state_policy": ["weak_g", "strong_g"]}, "n_varying": 1, "attributable": True}]}
    ids = [f"s{i}" for i in range(60)]
    rows = [obs("tutor_pers_weak", s, 1.0 if i % 2 else 0.0, 1.0) for i, s in enumerate(ids)] + [obs("tutor_pers_strong", s, 0.0, 1.0) for s in ids]
    pc = tr.pers_checks(rows, fair, seen_ids=ids[:10])
    prim = {r["metric"]: r for r in pc["primary"]}
    assert set(prim) == {"concept_mention", "correction_hit"} and prim["concept_mention"]["contrast"] == "tutor_pers_weak - tutor_pers_strong"
    assert prim["concept_mention"]["mean_delta"] == 0.5 and prim["concept_mention"]["ci_low"] > 0 and prim["concept_mention"]["verdict"] == "improved"
    assert prim["concept_mention"]["p_value_holm"] >= prim["concept_mention"]["p_value"] and prim["concept_mention"]["wins"] == 30
    assert prim["correction_hit"]["mean_delta"] == 0.0 and prim["correction_hit"]["non_inferior"] is True and prim["correction_hit"]["ni_margin"] == -0.03
    assert "non_inferior" not in prim["concept_mention"]
    unseen = pc["primary_unseen"]
    assert unseen["excluded"] == sorted(ids[:10]) and all(r["n"] == 50 for r in unseen["rows"])
    assert pc["discordant"]["mcnemar_exact_p"] == tr.mcnemar_exact_p(30, 0)
    assert tr.pers_checks(rows, fair)["primary_unseen"] is None
    assert tr.pers_checks([r for r in rows if r["mode"] == "tutor_pers_weak"], fair)["primary"] == []   # one arm: no family, never a pass


def test_a_short_or_unregistered_s1_stratum_refuses_to_run(s1, monkeypatch):
    with pytest.raises(RuntimeError, match="requested"):
        protocol(s1, [WEAK_G], stratum="s1", n=len(s1.rows) + 1)
    monkeypatch.setenv("TRACECAG_S1_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="not the registered"):
        protocol(s1, [WEAK_G], stratum="s1", n=3)


def test_the_tutor_command_takes_the_stratum_and_refuses_what_it_cannot_do(tmp_path, capsys):
    from tracecag_bench import cli

    parse = lambda *a: cli.build_parser().parse_args(["tutor", *a])   # noqa: E731
    assert parse("--stratum", "s1").stratum == "s1" and parse().stratum is None
    assert run(cli.run_args(parse("--stratum", "s1", "--top-up", "--dry-run"))) == 3
    assert run(cli.run_args(parse("--stratum", "s1", "--dataset", "wi_locness_dev_errors"))) == 3          # a real run names its store
    assert run(cli.run_args(parse("--stratum", "s1", "--dataset", "wi_locness_clean", "--dry-run"))) == 3
    assert run(cli.run_args(parse("--stratum", "s1", "--dataset", "wi_locness_dev_errors", "--dry-run"))) == 3   # never reads the dev split
    assert "never reads the dev split" in capsys.readouterr().out


def test_quote_fabrication_flags_only_quotes_the_learner_did_not_write():
    from tracecag_bench.metrics.tutor import quote_fabrication

    row = {"text": "He wants to win a lot of money, that I become rich."}
    assert quote_fabrication("Great sentence!", row) is None                                   # nothing attributed
    assert quote_fabrication('I noticed you said "win a lot of money," nice.', row) == 0.0      # punctuation and case ignored
    assert quote_fabrication('You used "THAT I become" here.', row) == 0.0
    assert quote_fabrication('You wrote "moneys", but it is uncountable.', row) == 1.0          # never written
    assert quote_fabrication('You used the "wants ... rich" pattern.', row) == 0.0              # ellipsis: each part present
    assert quote_fabrication('You used the "wants ... poor" pattern.', row) == 1.0
    assert quote_fabrication('Try "make a lot of money" instead.', row) is None                 # a suggestion, not attributed
    assert quote_fabrication('you said "win" and you said "lose"', row) == 1.0                  # any one fabricated quote counts


def test_tutor_offset_skips_sentences_and_refuses_stratum_or_top_up():
    from tracecag_bench import cli

    parse = lambda *a: cli.build_parser().parse_args(["tutor", *a])   # noqa: E731
    assert parse("--offset", "100").offset == 100 and parse().offset == 0
    assert run(cli.run_args(parse("--offset", "5", "--stratum", "s1", "--dataset", "wi_locness_dev_errors", "--diag-store", "x"))) == 3
    assert run(cli.run_args(parse("--offset", "5", "--top-up"))) == 3
