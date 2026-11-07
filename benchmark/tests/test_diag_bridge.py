"""Diagnosis-bridge unit, docs/TRACE_CAG.md 5.7.8: store key, replay, arms, metrics, gate, validation.

Blindness: every sentence here is invented; nothing reads the dev split. The provider is a fake at the `_throttled_post_json`
boundary (autospec of the real function, Groq-shaped replies with `usage`), under a socket guard.
"""
import asyncio
import copy
import hashlib
import json
import socket
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import pytest

BENCH = Path(__file__).resolve().parents[1]
for path in (BENCH, BENCH.parent.parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from tracecag_bench import cli  # noqa: E402
from tracecag_bench.catalog import MODES, fairness_report, get_modes  # noqa: E402
from tracecag_bench.config import BenchmarkConfig  # noqa: E402
from tracecag_bench.datasets import wi_locness as wl  # noqa: E402
from tracecag_bench.metrics import diag_bridge as dm  # noqa: E402
from tracecag_bench.protocols import diag_bridge as dbp  # noqa: E402
from tracecag_bench.reporting import diag_bridge as dr  # noqa: E402
from tracecag_bench.reporting.json_report import build_report  # noqa: E402
from tracecag_bench.runtime import tutor as rt  # noqa: E402

EXCERPT = """S She go to school every day .
A 1 2|||R:VERB:SVA|||goes|||REQUIRED|||-NONE-|||0

S I have a apple in my bag now .
A 2 3|||R:DET|||an|||REQUIRED|||-NONE-|||0

S They arrived to the station very late yesterday .
A 2 3|||R:PREP|||at|||REQUIRED|||-NONE-|||0

S He has been tired after the long trip home .
A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0

S We went for a walk in the park today .
A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0
"""
LABEL_MAP = dm.load_label_map()
TARGETS = dm.link_targets(LABEL_MAP)
DOCS = {t: f"{t.split('.')[-1].replace('_', ' ')} concept keywords" for t in TARGETS}
DOCS["concept:grammar.articles_a_an"] = "article article article indefinite"
ARMS = ["diag_v1_shipped", "diag_v1_map", "diag_closed_map", "diag_v1_linker"]
SHIPPED, MAP, CLOSED, LINKER = (MODES[a] for a in ARMS)


def run(coro):
    return asyncio.run(coro)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    path = tmp_path_factory.mktemp("m2") / "A.dev.gold.bea19.m2"
    path.write_text(EXCERPT, encoding="utf-8")
    cmap = wl.load_concept_map()
    rows = [wl.sentence_row(s, cmap) for s in wl.parse_m2(path, cmap, "dev")]
    return SimpleNamespace(errors=[r for r in rows if r["edits"]], clean=[r for r in rows if not r["edits"]])


@pytest.fixture()
def h(monkeypatch, tmp_path, dataset):
    monkeypatch.delenv("TRACECAG_CHECKPOINT", raising=False)
    monkeypatch.delenv("TRACECAG_BENCHMARK_CONCURRENCY", raising=False)
    spans = {dataset.errors[0]["text"]: [("go", "goes")], dataset.errors[1]["text"]: [("a apple", "an apple")], dataset.errors[2]["text"]: [("to", "at")]}
    spans[dataset.clean[1]["text"]] = [("walk", "walks")]   # a false alarm on a clean sentence
    fake = rt.FakeGroq(spans, open_type="article", closed_type="article_a_an")
    err_file = tmp_path / "error.jsonl"
    err_file.write_text("".join(json.dumps(r) + "\n" for r in dataset.errors), encoding="utf-8")
    with ExitStack() as stack:
        stack.enter_context(rt.pinned_environment())
        stack.enter_context(rt.no_network())
        stack.enter_context(rt.fake_provider(fake))
        snapshot = stack.enter_context(rt.kg_snapshot_copy(tmp_path / "kg"))
        sha = lambda r: {"path": "x", "sha256": "ab" * 32, "pinned_sha256": "ab" * 32}  # noqa: E731
        yield SimpleNamespace(
            fake=fake, snapshot=snapshot, errors=dataset.errors, clean=dataset.clean, tmp=tmp_path, err_file=err_file,
            store_path=tmp_path / "diagnoses.jsonl", splits={"error": sha(0), "clean": sha(1)},
            config=BenchmarkConfig(model=rt.READER, evidence_mode="diag_bridge"))


def store_for(h, **kw):
    return rt.DiagnosisStore(h.store_path, rt.READER, **kw)


def go(h, store=None, modes=None, **kw):
    kw = {"store_mode": "resume", "kg_snapshot": h.snapshot, "link_docs": DOCS, "splits": h.splits, "retry_pause": 0, **kw}
    return run(dbp.run_diag_bridge_protocol(h.errors, h.clean, modes or get_modes("diag_bridge"), h.config, store=store or store_for(h), **kw))


def finish(h, result):
    return build_report(result=result, config=h.config, dataset_path=h.err_file, dataset_name="wi_locness_dev_errors")


def diag_calls(h, closed=None):
    calls = [c for c in h.fake.calls if c["kind"] == "diagnose"]
    return calls if closed is None else [c for c in calls if ("\nTYPES: " in c["user"]) == closed]


def by_arm(result):
    out = {a: [] for a in ARMS}
    for o in result["observations"]:
        out[o["mode"]].append(o)
    return out


# ── 1. the store key and its migration ───────────────────────────────────────

def test_the_store_key_is_sentence_reader_and_prompt_sha(h):
    store = store_for(h)
    text, level = h.errors[0]["text"], "A2"
    v1, closed = (rt.diagnosis_prompt_sha256(text, level, c) for c in (False, True))
    assert v1 != closed and v1 == hashlib.sha256(__import__("api.services.trace_cag.nodes_v2", fromlist=["x"]).build_diagnosis_prompt(text, level).encode()).hexdigest()
    store.add("A.dev.0", text, {"r": 1}, [], True, prompt_sha256=v1, raw=["{}"])
    assert store.lookup("A.dev.0", text, v1)["result"] == {"r": 1}
    assert store.lookup("A.dev.0", text, closed) is None   # a diagnosis of one prompt is never replayed for the other
    assert store.lookup("A.dev.1", text, v1) is None
    store.add("A.dev.0", text, {"r": 2}, [], True, prompt_sha256=closed, raw=["{}"])
    reopened = store_for(h)
    assert set(reopened.entries) == {("A.dev.0", v1), ("A.dev.0", closed)} and reopened.prior == set(reopened.entries)
    assert rt.DiagnosisStore(h.store_path, "another/reader").entries == {}
    with pytest.raises(RuntimeError, match="another text"):
        reopened.lookup("A.dev.0", "a different sentence", v1)


def test_a_legacy_line_without_a_prompt_sha_is_never_reused(h):
    text = h.errors[0]["text"]
    legacy = {"sentence_id": h.errors[0]["id"], "reader": rt.READER, "text_sha256": hashlib.sha256(text.encode()).hexdigest(), "ok": True,
              "result": {"diagnosis_errors": [], "models_used": [f"groq/{rt.READER}"]}, "usage": []}
    h.store_path.write_text(json.dumps(legacy) + "\n", encoding="utf-8")
    store = store_for(h)
    assert store.entries == {} and store.legacy_skipped == 1
    sha = rt.diagnosis_prompt_sha256(text, "A2", False)
    assert store.lookup(h.errors[0]["id"], text, sha) is None
    result = go(h, store=store, modes=[SHIPPED], n_clean=0)
    assert len(diag_calls(h)) == len(h.errors)   # asked again, not served by the legacy line
    assert result["diag_bridge"]["diagnosis_store"]["legacy_lines_skipped"] == 1


def test_the_raw_content_and_usage_are_stored(h):
    go(h, modes=[SHIPPED, MAP])
    entries = [json.loads(line) for line in h.store_path.read_text().splitlines()]
    assert len(entries) == len(h.errors) + len(h.clean) and all(e["prompt_sha256"] and e["reader"] == rt.READER for e in entries)
    assert all(e["raw"] and json.loads(e["raw"][0])["intent"] == "correct" and e["usage"][0]["total_tokens"] > 0 for e in entries)


# ── 2. replay and root causes ────────────────────────────────────────────────

def test_one_v1_diagnosis_serves_shipped_map_and_linker_and_root_causes_are_recomputed(h):
    result = go(h)
    arms = by_arm(result)
    assert len(diag_calls(h, closed=False)) == len(h.errors) + len(h.clean) == len(diag_calls(h, closed=True))
    s2 = {a: next(o for o in rows if o["sample_id"] == h.errors[1]["id"]) for a, rows in arms.items()}
    rc = lambda a: s2[a]["retrieval_meta"]["diag"]["rc"]  # noqa: E731
    assert rc("diag_v1_shipped") == ["concept:grammar.articles"]          # the shipped map: an id the graph does not have
    assert rc("diag_v1_map") == rc("diag_closed_map") == ["concept:grammar.articles_a_an"]
    assert rc("diag_v1_linker") == ["concept:grammar.articles_a_an"]
    assert s2["diag_v1_shipped"]["retrieval_meta"]["diagnosis"]["source"] == "fresh"
    assert [s2[a]["retrieval_meta"]["diagnosis"]["source"] for a in ("diag_v1_map", "diag_v1_linker")] == ["replayed", "replayed"]
    assert s2["diag_v1_map"]["retrieval_meta"]["diagnosis"]["prompt_sha256"] == s2["diag_v1_shipped"]["retrieval_meta"]["diagnosis"]["prompt_sha256"]
    assert s2["diag_closed_map"]["retrieval_meta"]["diagnosis"]["prompt_sha256"] != s2["diag_v1_map"]["retrieval_meta"]["diagnosis"]["prompt_sha256"]


def test_replay_recomputes_root_causes_from_the_stored_errors_not_the_stored_roots(h):
    from api.core.config import settings

    text = h.errors[1]["text"]
    sha = rt.diagnosis_prompt_sha256(text, "A2", False)
    store = store_for(h)
    stored = {"diagnosis_errors": [{"span": "a", "type": "Article", "correction": "an", "explanation": ""}], "diagnosis_root_causes": ["stale:id"],
              "models_used": [f"groq/{rt.READER}"]}
    store.add(h.errors[1]["id"], text, stored, [], True, prompt_sha256=sha, raw=["{}"])
    replay = rt.make_replay(store, None)
    seen = {}
    for bridge in ("off", "map"):
        settings.KG_DIAGNOSIS_BRIDGE = bridge
        token = rt._ROW_DIAG.set({})
        try:
            seen[bridge] = run(replay({"user_input": text, "learner_profile": {"level": "A2"}, "benchmark_metadata": {"sentence_id": h.errors[1]["id"]}}))
        finally:
            rt._ROW_DIAG.reset(token)
            settings.KG_DIAGNOSIS_BRIDGE = "off"
    assert seen["off"]["diagnosis_root_causes"] == ["concept:grammar.articles"]
    assert seen["map"]["diagnosis_root_causes"] == ["concept:grammar.articles_a_an"]


def test_replay_only_never_calls_the_provider_and_a_missing_entry_is_an_integrity_error(h):
    go(h)   # fills the store: every arm's prompt, every sentence
    calls = len(h.fake.calls)
    again = go(h, store=store_for(h, replay_only=True), store_mode="replay_only")
    assert len(h.fake.calls) == calls and all(o["retrieval_meta"]["diagnosis"]["source"] == "replayed" for o in again["observations"])
    assert finish(h, again)["run_validation"]["violations"] == []
    partial = [json.loads(line) for line in h.store_path.read_text().splitlines()][:-1]
    h.store_path.write_text("".join(json.dumps(e) + "\n" for e in partial), encoding="utf-8")
    with pytest.raises(rt.DiagnosisIntegrityError, match="no diagnosis of"):
        go(h, store=store_for(h, replay_only=True), store_mode="replay_only")
    assert len(h.fake.calls) == calls   # still no provider call
    with pytest.raises(rt.DiagnosisIntegrityError, match="does not exist"):
        rt.DiagnosisStore(h.tmp / "missing.jsonl", rt.READER, replay_only=True)
    with pytest.raises(rt.DiagnosisIntegrityError, match="provider call"):
        store_for(h, replay_only=True).add("x", "t", {}, [], True, prompt_sha256="s")
    with pytest.raises(rt.TutorStartupError, match="does not match"):
        go(h, store=store_for(h, replay_only=True), store_mode="resume")


def test_a_probe_leaves_its_diagnoses_and_the_main_run_resumes_from_them(h):
    probe = go(h, probe=2, modes=[SHIPPED, MAP])
    assert probe["diag_bridge"]["n_error_sentences"] == 2 and probe["diag_bridge"]["n_clean_sentences"] == 0 and probe["bridge_gate"]["probe"]
    assert len(diag_calls(h)) == 2 and len(h.store_path.read_text().splitlines()) == 2
    first_tokens = sum(o["total_tokens"] for o in probe["observations"] if o["mode"] == "diag_v1_shipped")
    full = go(h, modes=[SHIPPED, MAP])
    assert len(diag_calls(h)) == len(h.errors) + len(h.clean)   # only the two new error sentences' complement was asked
    old = [o for o in full["observations"] if o["mode"] == "diag_v1_shipped" and o["retrieval_meta"]["diagnosis"]["prior_run"]]
    assert len(old) == 2 and sum(o["total_tokens"] for o in old) == first_tokens > 0   # cost stays with the arm that owns the diagnosis
    assert full["summaries"]["diag_v1_shipped"]["from_prior_run_rows"] == 2
    assert not any("store hit" in v for v in finish(h, full)["run_validation"]["violations"])


def test_a_fresh_run_that_hits_the_store_is_flagged(h):
    go(h)
    again = go(h, store=store_for(h), store_mode="fresh")
    violations = finish(h, again)["run_validation"]["violations"]
    assert any("store hit from an earlier run in a fresh run" in v for v in violations)


# ── 3. arms ──────────────────────────────────────────────────────────────────

def test_each_arm_differs_from_its_parent_in_exactly_one_field():
    report = fairness_report(get_modes("diag_bridge"))
    assert report["all_attributable"] and len(report["comparisons"]) == 3
    varying = {(c["from"], c["to"]): set(c["varying"]) for c in report["comparisons"]}
    assert varying == {("diag_v1_shipped", "diag_v1_map"): {"root_cause_mapper"},
                       ("diag_v1_map", "diag_closed_map"): {"diagnosis_prompt"},
                       ("diag_v1_map", "diag_v1_linker"): {"root_cause_mapper"}}
    assert [m.name for m in get_modes("diag_bridge")] == ARMS


def test_diag_fields_stay_out_of_other_arms_comparable_fields():
    assert not {"diagnosis_prompt", "root_cause_mapper"} & set(MODES["tutor_kg_on"].comparable_fields())
    assert not {"diagnosis_prompt", "root_cause_mapper"} & set(MODES["rag_topk"].comparable_fields())


def test_cost_is_measured_for_every_arm_and_only_the_asking_arm_pays(h):
    result = go(h)
    arms = result["three_axis"]["arms"]
    assert {a: arms[a]["cost_source"] for a in ARMS} == dict.fromkeys(ARMS, "measured")
    tokens = {a: sum(o["total_tokens"] for o in rows) for a, rows in by_arm(result).items()}
    assert tokens["diag_v1_shipped"] > 0 and tokens["diag_closed_map"] > tokens["diag_v1_shipped"] > 0   # the closed prompt is longer
    assert tokens["diag_v1_map"] == tokens["diag_v1_linker"] == 0
    shared = by_arm(result)["diag_v1_map"][0]["retrieval_meta"]["llm_usage"]["shared_diagnosis"]
    assert shared["total_tokens"] > 0 and shared["by_role"].keys() == {"diagnose"}
    assert "provider_ms" in arms["diag_v1_shipped"] and "provider_ms" not in arms["diag_v1_map"]   # from the ledger only


def test_the_provider_is_called_with_the_pins_and_only_diagnosis_runs(h):
    go(h)
    assert {c["kind"] for c in h.fake.calls} == {"diagnose"}
    for c in h.fake.calls:
        assert c["provider"] == "groq" and c["payload"]["model"] == rt.READER and c["payload"]["temperature"] == 0.0 and c["payload"]["max_tokens"] == 400


def test_the_socket_guard_is_on(h):
    with pytest.raises(RuntimeError, match="network is off"):
        socket.socket().connect(("127.0.0.1", 9))


# ── 4. rows: fallback, label validity, clean sentences ───────────────────────

def test_a_rule_fallback_is_an_error_row_in_every_arm_and_is_asked_again_once(h):
    h.fake.diagnosis_text = "{oops}"
    result = go(h, modes=[SHIPPED, MAP], n_clean=0)
    assert all(o["error"] and "fell back to rules" in o["error"] for o in result["observations"])
    assert len(diag_calls(h)) == 2 * len(h.errors)   # asked, then asked once more, in the first arm; the second replays the fallback
    assert not result["bridge_gate"]["evaluated"]


def test_a_fallback_in_the_closed_prompt_is_found_by_the_spy_not_by_the_invalid_label_key(h):
    h.fake.diagnosis_text = "{oops}"
    closed = go(h, modes=[CLOSED], n_clean=0)
    assert all("fell back to rules" in o["error"] for o in closed["observations"])
    assert all("diagnosis_label_invalid" not in json.dumps(o["retrieval_meta"]) for o in closed["observations"])


def test_a_200_without_a_json_object_is_a_fallback_too(h):
    h.fake.diagnosis_text = "no json here"
    result = go(h, modes=[SHIPPED], n_clean=0)
    assert all("fell back to rules" in o["error"] for o in result["observations"])


def test_an_invalid_closed_label_is_not_an_error_row_but_lowers_label_valid_rate(h):
    h.fake.closed_type = "grammar"   # not one of the 24
    result = go(h, modes=[CLOSED], n_clean=0)
    assert not any(o["error"] for o in result["observations"])
    rate = result["summaries"]["diag_closed_map"]["label_valid_rate"]
    assert rate["rate"] == 0.0 and rate["n"] == len(h.errors)
    assert result["summaries"]["diag_closed_map"]["rc_recall"]["mean"] == 0.0
    good = go(h, store=rt.DiagnosisStore(None, rt.READER), modes=[SHIPPED, MAP], n_clean=0)
    assert good["summaries"]["diag_v1_map"]["label_valid_rate"] is None   # only the closed prompt has labels to validate


def test_would_clarify_is_recorded_and_never_excludes_a_row(h):
    h.fake.diagnosis_text = json.dumps({"errors": [], "intent": "correct", "fluency_score": 0.5, "grammar_score": 0.5, "confidence": 0.3, "facts": {}})
    result = go(h, modes=[SHIPPED], n_clean=0)
    assert not any(o["error"] for o in result["observations"])
    assert result["summaries"]["diag_v1_shipped"]["would_clarify_rate"]["rate"] == 1.0


def test_clean_sentence_metrics(h):
    result = go(h, modes=[SHIPPED, MAP])
    s = result["summaries"]["diag_v1_map"]
    assert s["n_by_pool"] == {"error": len(h.errors), "clean": len(h.clean)}
    assert s["clean_rc_rate"]["n"] == 2 and s["clean_rc_rate"]["rate"] == 0.5   # one of the two clean sentences got a root cause
    assert (s["clean_rc_rate"]["ci_low"], s["clean_rc_rate"]["ci_high"]) == pytest.approx(__import__("tracecag_bench.metrics.safety", fromlist=["x"]).wilson_interval(1, 2))
    assert s["error_found_rate"]["clean"]["rate"] == 0.5 and s["error_found_rate"]["error"]["rate"] == 1.0
    clean_rows = [o for o in result["observations"] if o["retrieval_meta"]["pool"] == "clean" and o["mode"] == "diag_v1_map"]
    assert all(set(o["retrieval_meta"]["diag"]["scores"]) == {"rc_nonempty", "error_found"} for o in clean_rows)   # no gold on a clean sentence


def test_error_sentence_scores_use_the_frozen_map_as_gold_and_dedupe(h):
    result = go(h, modes=[SHIPPED, MAP], n_clean=0)
    rows = {o["sample_id"]: o for o in result["observations"] if o["mode"] == "diag_v1_map"}
    scores = {i: o["retrieval_meta"]["diag"]["scores"] for i, o in rows.items()}
    assert scores[h.errors[1]["id"]]["rc_recall"] == 1.0 and scores[h.errors[1]["id"]]["rc_precision"] == 1.0   # R:DET accepts articles_a_an
    assert scores[h.errors[0]["id"]]["rc_recall"] == 0.0 and scores[h.errors[0]["id"]]["rc_precision"] == 0.0
    assert scores[h.errors[1]["id"]]["label_hits"] == {"R:DET": True}
    assert dm.dedupe(["a", "b", "a"]) == ["a", "b"]


# ── 5. metrics ───────────────────────────────────────────────────────────────

def test_label_recall_matches_kg_offline():
    import importlib.util

    spec = importlib.util.spec_from_file_location("kg_offline_for_diag", BENCH / "kg_offline.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["kg_offline_for_diag"] = mod
    spec.loader.exec_module(mod)
    labels = [{"type": "A", "accept": ["x", "y"]}, {"type": "B", "accept": ["z"]}, {"type": "C", "accept": ["w"]}]
    for rc in ([], ["x"], ["x", "z"], ["q", "w", "z", "y"]):
        assert dm.label_recall(rc, labels) == mod.label_recall(rc, labels, None)


def test_rc_precision_and_nonempty():
    assert dm.rc_precision(["a", "b"], ["a"]) == 0.5 and dm.rc_precision([], ["a"]) is None and dm.rc_precision(["a"], []) == 0.0


def test_the_corrected_sentence_replaces_the_first_occurrence_of_each_span_ignoring_case(h):
    errors = [{"span": "A apple", "correction": "an apple"}, {"span": "now", "correction": "today"}, {"span": "", "correction": "x"}]
    assert dm.corrected_sentence("I have a apple in my bag now . a apple", errors) == "I have an apple in my bag today . a apple"
    row = h.errors[1]
    assert dm.score_error_row(row, [{"span": "a apple", "correction": "an apple"}], [])["diag_correction_hit"] == 1.0
    assert dm.score_error_row(row, [], [])["diag_correction_hit"] == 0.0   # no diagnosis found: the sentence stays as written
    assert dm.score_error_row(row, [{"span": "not in it", "correction": "an apple"}], [])["diag_correction_hit"] == 0.0


def test_the_linker_is_limited_to_its_documents_and_loses_short_tokens():
    linker = dm.TfidfLinker({"c:articles": "articles indefinite", "c:prep": "preposition confusion at in on", "c:tense": "tense past present"})
    assert linker.link("preposition wrong") == "c:prep" and linker.link("tense") == "c:tense"
    assert linker.link("a an") is None and linker.link("unrelated words entirely") is None   # TF-IDF drops tokens shorter than 3
    assert linker.root_causes([{"type": "tense", "explanation": "past"}, {"type": "tense", "explanation": ""}]) == ["c:tense"]


def test_the_pinned_label_map_is_checked_against_the_product_copy(monkeypatch):
    dm.verify_product_copy(LABEL_MAP)
    broken = copy.deepcopy(LABEL_MAP)
    broken["labels"]["spelling"]["concept"] = "concept:grammar.word_order"
    with pytest.raises(RuntimeError, match="DIAGNOSIS_LABELS"):
        dm.verify_product_copy(broken)
    assert len(TARGETS) == 20


def test_the_label_map_sha_is_pinned(tmp_path):
    other = tmp_path / "m.json"
    other.write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed after the pin"):
        dm.load_label_map(other)


# ── 6. the gate ──────────────────────────────────────────────────────────────

GOOD = dict(rc_recall_ci_low=0.20, rc_precision_ci_low=0.50, clean_rc_wilson_high=0.20, error_rows=25, rows=500)


@pytest.mark.parametrize("key,ok,bad,field", [
    ("a_rc_recall", 0.20, 0.1999, "rc_recall_ci_low"),
    ("b_rc_precision", 0.50, 0.4999, "rc_precision_ci_low"),
    ("c_clean_rc", 0.20, 0.2001, "clean_rc_wilson_high"),
])
def test_each_condition_at_its_boundary(key, ok, bad, field):
    assert dr.arm_conditions(**{**GOOD, field: ok})[key] is True
    assert dr.arm_conditions(**{**GOOD, field: bad})[key] is False
    assert dr.arm_conditions(**{**GOOD, field: None})[key] is False   # a number that does not exist fails


def test_condition_d_is_for_closed_only_and_its_boundary_is_inclusive():
    assert dr.arm_conditions(**GOOD, correction_delta_ci_low=-0.03, closed=True)["d_correction_guard"] is True
    assert dr.arm_conditions(**GOOD, correction_delta_ci_low=-0.0301, closed=True)["d_correction_guard"] is False
    assert dr.arm_conditions(**GOOD, correction_delta_ci_low=None, closed=True)["d_correction_guard"] is False
    assert dr.arm_conditions(**GOOD, correction_delta_ci_low=-0.5, closed=False)["d_correction_guard"] is None
    ok = dr.arm_conditions(**GOOD, correction_delta_ci_low=-0.5, closed=False)
    assert dr.passes(ok, closed=False) and not dr.passes(dr.arm_conditions(**GOOD, correction_delta_ci_low=-0.5, closed=True), closed=True)


def test_condition_e_allows_five_percent_and_not_one_row_more():
    assert dr.arm_conditions(**{**GOOD, "error_rows": 25, "rows": 500})["e_error_rows"] is True
    assert dr.arm_conditions(**{**GOOD, "error_rows": 26, "rows": 500})["e_error_rows"] is False
    assert dr.arm_conditions(**{**GOOD, "error_rows": 0, "rows": 0})["e_error_rows"] is False


def test_an_arm_passes_only_when_all_its_conditions_hold():
    base = dr.arm_conditions(**GOOD, correction_delta_ci_low=0.0, closed=True)
    assert dr.passes(base, closed=True)
    for key in base:
        broken = {**base, key: False}
        assert not dr.passes(broken, closed=True), key


def test_selection_rule_branches():
    # closed qualifies and P1's CI is wholly above 0
    assert dr.select_bridge(closed_passes=True, map_passes=True, p1_ci_low=0.001) == "closed"
    # closed qualifies, P1 not above 0 (also exactly 0), map qualifies: the 0-token arm wins
    assert dr.select_bridge(closed_passes=True, map_passes=True, p1_ci_low=0.0) == "map"
    assert dr.select_bridge(closed_passes=True, map_passes=True, p1_ci_low=-0.1) == "map"
    assert dr.select_bridge(closed_passes=True, map_passes=True, p1_ci_low=None) == "map"
    # closed qualifies, map fails (a)-(c),(e): closed whatever P1 says
    assert dr.select_bridge(closed_passes=True, map_passes=False, p1_ci_low=-0.2) == "closed"
    # closed fails: map if it qualifies, else the bridge does not work
    assert dr.select_bridge(closed_passes=False, map_passes=True, p1_ci_low=0.5) == "map"
    assert dr.select_bridge(closed_passes=False, map_passes=False, p1_ci_low=0.5) is None


def _row(arm, sid, pool="error", *, recall=None, precision=None, nonempty=False, dch=None, error="", closed=False, level="A", n_errors=1, invalid=0):
    scores = {"rc_nonempty": nonempty, "error_found": True}
    if pool == "error":
        scores.update(rc_recall=recall, rc_precision=precision, diag_correction_hit=dch, label_hits={"R:DET": bool(recall)})
    return {"mode": arm, "sample_id": sid, "error": error, "retrieval_meta": {"pool": pool, "diag": {
        "closed": closed, "level": level, "n_errors": n_errors, "n_invalid_labels": invalid, "scores": scores}}}


def _arm_rows(arm, n_err, n_clean, *, recall, precision, clean_hits=0, dch=1.0, closed=False, errors=0):
    rows = [_row(arm, f"e{i}", recall=recall(i), precision=precision, nonempty=True, dch=dch(i) if callable(dch) else dch, closed=closed) for i in range(n_err)]
    rows += [_row(arm, f"c{i}", "clean", nonempty=i < clean_hits, closed=closed) for i in range(n_clean)]
    for r in rows[:errors]:
        r["error"] = "fell back to rules"
    return rows


def test_the_gate_end_to_end_picks_closed_when_p1_is_above_zero_and_everything_passes():
    rows = {
        "diag_v1_map": _arm_rows("diag_v1_map", 100, 100, recall=lambda i: 0.6, precision=0.9),
        "diag_closed_map": _arm_rows("diag_closed_map", 100, 100, recall=lambda i: 0.7 if i % 2 else 0.9, precision=0.9, closed=True),
        "diag_v1_linker": _arm_rows("diag_v1_linker", 100, 100, recall=lambda i: 1.0, precision=1.0),
    }
    gate = dr.evaluate_gate(rows)
    assert gate["evaluated"] and gate["selected"] == "closed" and gate["verdict"] == "closed"
    assert gate["p1"]["mean_delta"] == pytest.approx(0.2) and gate["p1"]["ci_low"] > 0 and gate["p1"]["n"] == 100 and gate["p1"]["comparison_id"] == "diag_closed_map__minus__diag_v1_map"
    assert gate["evidence"].startswith("exploratory")   # 100 valid pairs < 500
    # the linker is perfect here and still never qualifies
    assert gate["arms"]["diag_v1_linker"]["passes"] is False and gate["arms"]["diag_v1_linker"]["eligible"] is False


def test_the_gate_end_to_end_picks_map_when_closed_adds_nothing_and_says_the_bridge_does_not_work_otherwise():
    same = lambda arm, closed=False: _arm_rows(arm, 100, 100, recall=lambda i: 0.6, precision=0.9, closed=closed)   # noqa: E731
    gate = dr.evaluate_gate({"diag_v1_map": same("diag_v1_map"), "diag_closed_map": same("diag_closed_map", True)})
    assert gate["selected"] == "map" and gate["p1"]["mean_delta"] == 0.0
    weak = lambda arm, closed=False: _arm_rows(arm, 100, 100, recall=lambda i: 0.0, precision=0.9, closed=closed)   # noqa: E731
    none = dr.evaluate_gate({"diag_v1_map": weak("diag_v1_map"), "diag_closed_map": weak("diag_closed_map", True)})
    assert none["selected"] is None and none["verdict"] == "the bridge does not work" and not none["arms"]["diag_v1_map"]["conditions"]["a_rc_recall"]
    noisy = {"diag_v1_map": _arm_rows("diag_v1_map", 100, 100, recall=lambda i: 0.6, precision=0.9, clean_hits=60),
             "diag_closed_map": same("diag_closed_map", True)}
    assert dr.evaluate_gate(noisy)["arms"]["diag_v1_map"]["conditions"]["c_clean_rc"] is False   # false alarms on clean sentences fail (c)


def test_the_guard_blocks_closed_when_the_new_prompt_finds_the_wrong_place():
    v1 = _arm_rows("diag_v1_map", 100, 100, recall=lambda i: 0.1, precision=0.9, dch=1.0)
    closed = _arm_rows("diag_closed_map", 100, 100, recall=lambda i: 0.9, precision=0.9, dch=0.0, closed=True)
    gate = dr.evaluate_gate({"diag_v1_map": v1, "diag_closed_map": closed})
    assert gate["arms"]["diag_closed_map"]["conditions"]["d_correction_guard"] is False and gate["selected"] is None   # map fails (a) too


def test_the_gate_is_not_evaluated_without_its_arms():
    assert dr.evaluate_gate({"diag_v1_map": []})["evaluated"] is False


def test_p1_ignores_sentences_either_arm_failed_on():
    rows = {"diag_v1_map": _arm_rows("diag_v1_map", 4, 0, recall=lambda i: 0.0, precision=1.0),
            "diag_closed_map": _arm_rows("diag_closed_map", 4, 0, recall=lambda i: 1.0, precision=1.0, closed=True)}
    rows["diag_closed_map"][0]["error"] = "x"
    p1 = dr.paired_delta(rows, "diag_closed_map", "diag_v1_map", "rc_recall")
    assert p1["n"] == 3 and p1["mean_delta"] == 1.0 and p1["ci_method"].startswith("paired_bootstrap") and dr.valid_error_pairs(rows, "diag_closed_map", "diag_v1_map") == 3


# ── 7. top-up ────────────────────────────────────────────────────────────────

def test_short_of_valid_pairs_the_next_error_sentences_are_run_through_every_arm(h, monkeypatch):
    monkeypatch.setattr(dbp, "TOP_UP_TARGET", 3)
    monkeypatch.setattr(dbp, "TOP_UP_MAX", 3)
    bad = h.errors[0]["text"]
    real_call = h.fake.__class__.__call__

    async def flaky(self, **kw):   # the first error sentence never parses
        resp = await real_call(self, **kw)
        if bad in str(kw["payload"]["messages"][-1]["content"]):
            body = {"choices": [{"message": {"content": "{oops}"}, "finish_reason": "stop"}], "usage": resp.json()["usage"]}
            return type(resp)(status_code=200, elapsed=resp.elapsed, text="", json=lambda: body)
        return resp

    monkeypatch.setattr(h.fake.__class__, "__call__", flaky)
    result = go(h, n_errors=2, n_clean=0)
    top = result["diag_bridge"]["top_up"]
    assert top["batches"] == [{"from_row": 2, "rows": 1, "valid_pairs_before": 1}] and top["valid_pairs"] == 2
    assert result["diag_bridge"]["n_error_sentences"] == 3
    assert {o["sample_id"] for o in result["observations"]} == {r["id"] for r in h.errors}


# ── 8. validation ────────────────────────────────────────────────────────────

@pytest.fixture()
def base(h):
    report = finish(h, go(h))
    assert report["run_validation"]["violations"] == [], report["run_validation"]["violations"]
    return report


def violations(report):
    return dr.diag_bridge_violations(report)


def test_a_clean_run_passes_validation(base):
    assert base["run_validation"]["passed"] and base["protocol"] == "diag_bridge"


def test_error_rate_above_five_percent_fails(base):
    r = copy.deepcopy(base)
    for o in r["observations"]:
        if o["mode"] == "diag_v1_map":
            o["error"] = "x"
    assert any("diag_v1_map" in v and "error rows" in v for v in violations(r))


def test_non_groq_answers_fail_but_labelled_non_answers_do_not(base):
    r = copy.deepcopy(base)
    r["observations"][0]["models_used"] = ["ollama/x"]
    assert any("non-Groq answer ollama/x" in v for v in violations(r))
    r = copy.deepcopy(base)
    r["observations"][0]["models_used"] = ["rule_fallback"]
    assert not any("non-Groq" in v for v in violations(r))


@pytest.mark.parametrize("where,key,expect", [
    ("frozen_sha256", "errant_concept_map.json", "frozen file errant_concept_map.json"),
    ("frozen_sha256", "diagnosis_label_map.json", "frozen file diagnosis_label_map.json"),
])
def test_frozen_file_sha_mismatches_fail(base, where, key, expect):
    r = copy.deepcopy(base)
    r["diag_bridge"][where][key] = "0" * 64
    assert any(expect in v for v in violations(r))


def test_split_and_snapshot_sha_mismatches_fail(base):
    r = copy.deepcopy(base)
    r["diag_bridge"]["splits"]["error"]["sha256"] = "0" * 64
    assert any("dev split error" in v for v in violations(r))
    r = copy.deepcopy(base)
    del r["diag_bridge"]["splits"]["clean"]
    assert any("dev split clean" in v for v in violations(r))
    r = copy.deepcopy(base)
    r["diag_bridge"]["kg_snapshot"]["copy_sha256_before"] = "0" * 64
    assert any("snapshot sha256 mismatch" in v for v in violations(r))


def test_missing_or_wrong_pins_fail(base):
    r = copy.deepcopy(base)
    del r["diag_bridge"]["pins"]["TRACECAG_TUTOR_TEMPERATURE"]
    assert any("missing pin TRACECAG_TUTOR_TEMPERATURE" in v for v in violations(r))
    r = copy.deepcopy(base)
    r["diag_bridge"]["pins"]["GROQ_MODEL"] = "other/model"
    assert any("pin GROQ_MODEL" in v for v in violations(r))
    r = copy.deepcopy(base)
    r["diag_bridge"]["assertions"]["ollama_disabled"] = False
    assert any("startup assertions" in v for v in violations(r))


def test_cost_that_is_not_measured_fails(base):
    r = copy.deepcopy(base)
    r["three_axis"]["arms"]["diag_v1_map"]["cost_source"] = "estimated"
    assert any("cost is estimated, not measured" in v for v in violations(r))


def test_a_provider_call_in_a_replay_only_run_fails(base):
    r = copy.deepcopy(base)
    r["diag_bridge"]["store_mode"] = "replay_only"
    assert any("provider call in a replay-only run" in v for v in violations(r))


def test_a_dry_run_is_never_evidence(h):
    report = finish(h, go(h, dry_run=True))
    assert any(v.startswith("dry run") for v in report["run_validation"]["violations"])


# ── 9. CLI ───────────────────────────────────────────────────────────────────

def _args(*argv):
    return cli.build_parser().parse_args(["diag-bridge", *argv])


def test_the_cli_refuses_to_run_a_fake_provider_on_the_dev_split(capsys):
    assert run(cli.run_args(_args("--dry-run"))) == 3
    assert "never reads the dev split" in capsys.readouterr().out


def test_the_cli_refuses_other_sentence_files_without_a_dry_run(tmp_path, capsys):
    f = tmp_path / "x.jsonl"
    f.write_text("", encoding="utf-8")
    assert run(cli.run_args(_args("--error-file", str(f), "--clean-file", str(f)))) == 3
    assert run(cli.run_args(_args("--dry-run", "--error-file", str(f)))) == 3
    assert run(cli.run_args(_args("--fresh", "--replay-only", "--dry-run", "--error-file", str(f), "--clean-file", str(f)))) == 3


def test_the_cli_dry_run_on_constructed_sentences_exits_before_the_provider_preflight(dataset, tmp_path, monkeypatch, capsys):
    err_file, clean_file = tmp_path / "error.jsonl", tmp_path / "clean.jsonl"
    err_file.write_text("".join(json.dumps(r) + "\n" for r in dataset.errors), encoding="utf-8")
    clean_file.write_text("".join(json.dumps(r) + "\n" for r in dataset.clean), encoding="utf-8")

    async def boom(*a, **k):
        raise AssertionError("provider preflight must not run in a dry run")

    monkeypatch.setattr(cli, "require_primary_provider", boom)
    out = tmp_path / "report.json"
    code = run(cli.run_args(_args("--dry-run", "--error-file", str(err_file), "--clean-file", str(clean_file), "--report-json", str(out), "--no-figures")))
    assert code == 0, capsys.readouterr().out
    report = json.loads(out.read_text())
    assert report["protocol"] == "diag_bridge" and report["diag_bridge"]["dry_run"] and set(report["summaries"]) == set(ARMS)
    assert not list(tmp_path.glob("diagnoses-*"))   # a dry run stores nothing for a real one


def test_the_probe_argument_means_first_n_error_sentences():
    a = _args("--probe", "30")
    assert a.probe == 30 and a.profile == "diag_bridge" and a.model == rt.READER and not a.dry_run


# ── 10. the tutor command on the dev split (the per-arm kg-tutor units) ─────

def _targs(*argv):
    return cli.build_parser().parse_args(["tutor", *argv])


def test_the_tutor_command_accepts_the_dev_sets_but_never_dry_runs_on_them(capsys):
    assert _targs("--dataset", "wi_locness_dev_errors", "--modes", "tutor_kg_off").dataset == "wi_locness_dev_errors"
    assert run(cli.run_args(_targs("--dataset", "wi_locness_dev_errors", "--dry-run", "--modes", "tutor_kg_off"))) == 3
    assert "never reads the dev split" in capsys.readouterr().out
    assert run(cli.run_args(_targs("--dataset", "wi_locness_dev_clean", "--modes", "tutor_kg_dense"))) == 3      # clean: off and on only
    assert run(cli.run_args(_targs("--dataset", "wi_locness_dev_clean", "--top-up", "--modes", "tutor_kg_on"))) == 3


def test_tutor_validation_flags_a_dev_split_that_is_not_the_pinned_file():
    from tracecag_bench.reporting import tutor as tr

    good = {"tutor": {"dev_split": {"dataset": "wi_locness_dev_errors", "sha256": "a" * 64, "pinned_sha256": "a" * 64}}}
    bad = {"tutor": {"dev_split": {"dataset": "wi_locness_dev_errors", "sha256": "b" * 64, "pinned_sha256": "a" * 64}}}
    assert not any("dev split" in v for v in tr.tutor_violations(good))
    assert any("dev split wi_locness_dev_errors" in v for v in tr.tutor_violations(bad))
    assert not any("dev split" in v for v in tr.tutor_violations({"tutor": {}}))     # a train-split run has none
