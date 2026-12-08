"""kg_offline (docs/TRACE_CAG.md 5.7, 5.7.8): isolation, arms, null-not-zero, gate arithmetic, determinism, dev arms and the bridge.

The fixture is a small Kuzu DB built with the real schema and the real merge loader, and splits produced by the real
W&I+LOCNESS builder from M2 text, so rows have the shape the daily job reads.
"""
import copy
import importlib.util
import inspect
import json
import shutil
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[1]
MODEL_DEV = BENCH.parent
for p in (BENCH, MODEL_DEV, MODEL_DEV.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ko = _load("kg_offline_under_test", BENCH / "kg_offline.py")
wl, fls = ko.wl, ko.fls

CONCEPTS = [
    ("concept:grammar.third_person_s", "Third person singular s", "he she it go goes verb agreement every day", "A2"),
    ("concept:grammar.subject_verb_agreement", "Subject verb agreement", "subject verb agreement he go goes they", "A2"),
    ("concept:error.preposition_confusion", "Preposition confusion", "preposition at in on of to married arrived", "B1"),
    ("concept:grammar.prepositions_time", "Prepositions of time", "preposition time at in on monday morning", "A2"),
    ("concept:grammar.prepositions_place", "Prepositions of place", "preposition place at in on home school", "A2"),
    ("concept:error.tense_confusion", "Tense confusion", "tense past present yesterday went go", "B1"),
    ("concept:error.aspect_vs_tense", "Aspect versus tense", "aspect tense perfect continuous", "B2"),
    ("concept:grammar.past_simple", "Past simple", "past simple yesterday went saw did", "A2"),
    ("concept:grammar.articles_a_an", "Articles a an", "article a an apple hour", "A1"),
    ("concept:grammar.article_the_specific", "Article the", "article the specific school", "A1"),
    ("concept:error.article_the_generic", "Article the generic", "article the generic", "B1"),
    ("concept:grammar.plural_nouns", "Plural nouns", "plural nouns friends children", "A1"),
    ("concept:grammar.comparatives", "Comparatives", "comparative better more worse", "A2"),
    ("concept:vocab.word.school", "school", "school", "A1"),
    ("concept:vocab.word.friend", "friend", "friend friends", "A1"),
    ("concept:vocab.word.monday", "monday", "monday", "A1"),
    ("concept:vocab.word.home", "home", "home", "A1"),
]
SEED_FILE = {"concepts": [{"id": i, "title": t, "keywords": k, "level": lv} for i, t, k, lv in CONCEPTS[:13]],
             "edges": [{"from": "concept:grammar.third_person_s", "to": "concept:grammar.subject_verb_agreement", "relation": "builds_on"},
                       {"from": "concept:grammar.subject_verb_agreement", "to": "concept:grammar.third_person_s", "relation": "builds_on"},
                       {"from": "concept:error.preposition_confusion", "to": "concept:grammar.prepositions_time", "relation": "has_prerequisite"},
                       {"from": "concept:error.preposition_confusion", "to": "concept:grammar.prepositions_place", "relation": "has_prerequisite"},
                       {"from": "concept:error.tense_confusion", "to": "concept:grammar.past_simple", "relation": "has_prerequisite"},
                       {"from": "concept:grammar.past_simple", "to": "concept:error.aspect_vs_tense", "relation": "builds_on"},
                       {"from": "concept:grammar.articles_a_an", "to": "concept:grammar.article_the_specific", "relation": "contrasts_with"},
                       {"from": "concept:grammar.article_the_specific", "to": "concept:error.article_the_generic", "relation": "builds_on"}]}
VOCAB_FILE = {"concepts": [{"id": i, "title": t, "keywords": k} for i, t, k, _ in CONCEPTS[13:]],
              "edges": [{"from": "concept:vocab.word.school", "to": "concept:grammar.article_the_specific", "relation": "related_to"},
                        {"from": "concept:vocab.word.home", "to": "concept:grammar.prepositions_place", "relation": "related_to"},
                        {"from": "concept:vocab.word.monday", "to": "concept:grammar.prepositions_time", "relation": "related_to"},
                        {"from": "concept:vocab.word.friend", "to": "concept:grammar.plural_nouns", "relation": "related_to"},
                        {"from": "concept:vocab.word.school", "to": "concept:ghost.not_defined", "relation": "related_to"}]}
STALE_EXTRA = {"concepts": [], "edges": [{"from": "concept:vocab.word.school", "to": "concept:vocab.word.friend", "relation": "related_to"},
                                         {"from": "concept:vocab.word.home", "to": "concept:vocab.word.school", "relation": "related_to"}]}


def _db(path: Path, payloads: list[dict]) -> None:
    import kuzu
    from api.services.kg_data_loader import merge_knowledge_payload

    db = kuzu.Database(str(path))
    conn = kuzu.Connection(db)
    for stmt in ("CREATE NODE TABLE Concept(id STRING, title STRING, keywords STRING, level STRING DEFAULT 'B1', PRIMARY KEY(id))",
                 "CREATE NODE TABLE User(id STRING, PRIMARY KEY(id))", "CREATE REL TABLE Edge(FROM Concept TO Concept, relation STRING)",
                 "CREATE REL TABLE Mastery(FROM User TO Concept, score DOUBLE)"):
        conn.execute(stmt)
    for payload in payloads:
        merge_knowledge_payload(conn, payload)
    conn.execute("CHECKPOINT")
    del conn, db


M2 = {
    "A": ("S He go to school every day .\nA 1 2|||R:VERB:SVA|||goes|||REQUIRED|||-NONE-|||0\n\n"
          "S They arrived to home at night .\nA 1 3|||R:PREP|||at|||REQUIRED|||-NONE-|||0\n\n"
          "S She like a apple very much .\nA 1 2|||R:VERB:SVA|||likes|||REQUIRED|||-NONE-|||0\nA 2 3|||R:DET|||an|||REQUIRED|||-NONE-|||0\n\n"
          "S I am happy with my friends here .\nA -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0\n\n"
          "S Yesterday we go to school together .\nA 2 3|||R:VERB:TENSE|||went|||REQUIRED|||-NONE-|||0\n\n"
          "S My friend is more better than me .\nA 3 5|||R:ADJ:FORM|||better|||REQUIRED|||-NONE-|||0\n\n"
          "S The weather is nice in the morning today .\nA -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0\n"),
    "B": ("S He go to work on Monday every week .\nA 1 2|||R:VERB:SVA|||goes|||REQUIRED|||-NONE-|||0\n\n"
          "S We were married with a doctor last year .\nA 3 4|||R:PREP|||to|||REQUIRED|||-NONE-|||0\n\n"
          "S She said that the friends was late for class .\nA 5 6|||R:VERB:SVA|||were|||REQUIRED|||-NONE-|||0\n\n"
          "S Last night I see a film about school life .\nA 3 4|||R:VERB:TENSE|||saw|||REQUIRED|||-NONE-|||0\n\n"
          "S It was quiet and the street looked empty then .\nA -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0\n\n"
          "S I went to the home of my friend yesterday .\nA 3 4|||U:DET|||-NONE-|||REQUIRED|||-NONE-|||0\n\n"
          "S Nobody can say what happens in the future .\nA -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0\n"),
    "C": ("S She do not like to go there on Monday .\nA 1 2|||R:VERB:SVA|||does|||REQUIRED|||-NONE-|||0\n\n"
          "S The results depend of many different factors .\nA 2 3|||R:PREP|||on|||REQUIRED|||-NONE-|||0\n\n"
          "S Had I known it I would help my friend before .\nA 5 6|||R:VERB:TENSE|||have helped|||REQUIRED|||-NONE-|||0\n\n"
          "S Despite the rain the match continued without delay .\nA -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0\n\n"
          "S In my opinion a hour is too short for this .\nA 4 5|||R:DET|||an|||REQUIRED|||-NONE-|||0\n\n"
          "S Everyone agreed that the plan was reasonable enough .\nA -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0\n"),
}


DEV_M2 = {
    "A": ("S I has a good friend in my school class .\nA 1 2|||R:VERB:SVA|||have|||REQUIRED|||-NONE-|||0\n\n"
          "S Yesterday I go to the market with my sister .\nA 2 3|||R:VERB:TENSE|||went|||REQUIRED|||-NONE-|||0\n\n"
          "S I ate a apple at the station last week .\nA 2 3|||R:DET|||an|||REQUIRED|||-NONE-|||0\n\n"
          "S We arrived to the airport very early today .\nA 2 3|||R:PREP|||at|||REQUIRED|||-NONE-|||0\n\n"
          "S My brother is happy with his new bicycle now .\nA -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0\n\n"
          "S The children plays in the garden after lunch .\nA 2 3|||R:VERB:SVA|||play|||REQUIRED|||-NONE-|||0\n"),
    "B": ("S She said that the teacher were kind to everyone .\nA 5 6|||R:VERB:SVA|||was|||REQUIRED|||-NONE-|||0\n\n"
          "S I am interested on learning more about history .\nA 3 4|||R:PREP|||in|||REQUIRED|||-NONE-|||0\n\n"
          "S Last summer we visit many old castles together .\nA 3 4|||R:VERB:TENSE|||visited|||REQUIRED|||-NONE-|||0\n\n"
          "S The film was long but the ending was good .\nA -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0\n\n"
          "S They are more taller than their parents now .\nA 2 4|||R:ADJ:FORM|||taller|||REQUIRED|||-NONE-|||0\n"),
    "C": ("S The committee have not reached any decision yet .\nA 2 3|||R:VERB:SVA|||has|||REQUIRED|||-NONE-|||0\n\n"
          "S Prices are depending of the global market situation .\nA 3 4|||R:PREP|||on|||REQUIRED|||-NONE-|||0\n\n"
          "S Had she known the truth she would helped him .\nA 7 8|||R:VERB:TENSE|||have helped|||REQUIRED|||-NONE-|||0\n\n"
          "S Nothing in the report suggested a serious problem here .\nA -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0\n\n"
          "S Several researchers argue that the results is reliable enough .\nA 6 7|||R:VERB:SVA|||are|||REQUIRED|||-NONE-|||0\n"),
}


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    root = tmp_path_factory.mktemp("kgfix")
    snaps, data, m2 = root / "snapshots", root / "data", root / "m2"
    for d in (snaps, data / "kg", m2):
        d.mkdir(parents=True)
    (data / "kg" / "seed_graph.json").write_text(json.dumps(SEED_FILE))
    (data / "kg" / "07_vocabulary_anki.json").write_text(json.dumps(VOCAB_FILE))
    _db(snaps / ko.SNAPSHOT_FILES[ko.FILTERED], [SEED_FILE, VOCAB_FILE])
    _db(snaps / ko.SNAPSHOT_FILES[ko.STALE], [SEED_FILE, VOCAB_FILE, STALE_EXTRA])
    from api.services.kg_data_loader import file_md5

    md5 = {"seed_graph.json": file_md5(str(data / "kg" / "seed_graph.json")), "07_vocabulary_anki.json": file_md5(str(data / "kg" / "07_vocabulary_anki.json"))}
    pins = {}
    for key, name in ko.SNAPSHOT_FILES.items():
        pins[name] = {"file": name, "sha256": ko.sha256_file(snaps / name), "size_bytes": (snaps / name).stat().st_size,
                      "concepts": 17 if key == ko.FILTERED else 17, "edges": 12 if key == ko.FILTERED else 14, "source_files_md5": md5}
    (root / "kg_snapshots.json").write_text(json.dumps({"snapshots": pins}))
    for lvl, text in M2.items():
        (m2 / f"{lvl}.train.gold.bea19.m2").write_text(text, encoding="utf-8")
    summary = wl.build(m2, root / "splits")
    (root / "wi_manifest.json").write_text(json.dumps({"splits": summary["pools"]}))
    for lvl, text in DEV_M2.items():
        (m2 / f"{lvl}.dev.gold.bea19.m2").write_text(text, encoding="utf-8")
    dev_summary = wl.build(m2, root / "splits-dev", split="dev")
    (root / "wi_dev_manifest.json").write_text(json.dumps({"splits": dev_summary["pools"]}))
    return root


def make_cfg(fixture, out, **kw):
    base = dict(out=out, date="2026-11-06", snapshots_dir=fixture / "snapshots", snapshots_json=fixture / "kg_snapshots.json",
                splits_dir=fixture / "splits", splits_manifest=fixture / "wi_manifest.json", kg_data_root=fixture / "data",
                dev_splits_dir=fixture / "splits-dev", dev_splits_manifest=fixture / "wi_dev_manifest.json",
                n_error=1000, n_clean=1000, n_personal=10, n_gate=6, n_latency=5, dev_n_error=1000, dev_n_clean=500, dev_n_personal=8, dev_n_gate=4, log=False)
    base.update(kw)
    return ko.Config(**base)


@pytest.fixture(scope="module")
def tiny_env():
    mp = pytest.MonkeyPatch()
    mp.setenv("V3_FORCE_HASH_EMBEDDINGS", "true")
    mp.setenv("V3_ENABLE_GRAPH_ANALYTICS", "false")
    yield
    mp.undo()


@pytest.fixture(scope="module")
def first_run(fixture, tiny_env, tmp_path_factory):
    out = tmp_path_factory.mktemp("out1")
    snaps = {n: ko.stat_key(fixture / "snapshots" / n) for n in ko.SNAPSHOT_FILES.values()}
    import kuzu

    opened, real = [], kuzu.Database

    def spy(path, *a, **k):
        opened.append(str(path))
        return real(path, *a, **k)

    kuzu.Database = spy
    try:
        path = ko.run(make_cfg(fixture, out))
    finally:
        kuzu.Database = real
    return {"path": path, "out": out, "report": json.loads(path.read_text()), "opened": opened, "stats_before": snaps}


# ------------------------------------------------------------------ isolation


def test_provider_stub_raises_everywhere_and_counts(tmp_path):
    with ko.isolated(tmp_path / "x.db") as counters:
        from api.services.trace_cag import generate, llm_client, nodes_v2

        stub = llm_client._throttled_post_json
        assert nodes_v2._throttled_post_json is stub and generate._throttled_post_json is stub
        for _ in range(2):
            with pytest.raises(ko.LLMCallAttempted):
                import asyncio

                asyncio.run(stub(provider="groq", url="https://api.groq.com/x", payload={}))
        assert counters.llm_calls == 2
        import socket

        with pytest.raises(ko.NetworkAttempted):
            socket.socket().connect(("example.com", 80))
        assert counters.network_attempts == 1
    assert llm_client._throttled_post_json is not stub and nodes_v2._throttled_post_json is llm_client._throttled_post_json


def test_isolation_sets_the_documented_environment(tmp_path):
    import os

    with ko.isolated(tmp_path / "x.db"):
        assert os.environ["TRACECAG_KG_STRICT_SNAPSHOT"] == "true" and os.environ["TRACECAG_KG_SKIP_SYNC"] == "true"
        assert os.environ["BENCHMARK_REDIS_DISABLED"] == "true" and os.environ["KUZU_DB_PATH"] == str(tmp_path / "x.db")
        assert all(os.environ[k] == "" for k in ("GROQ_API_KEY", "GROQ_API_KEYS", "GROQ_KEYS", "GEMINI_API_KEY"))
    assert os.environ.get("KUZU_DB_PATH") != str(tmp_path / "x.db")


def test_snapshot_sha_mismatch_aborts_and_writes_nothing(fixture, tmp_path):
    pins = json.loads((fixture / "kg_snapshots.json").read_text())
    pins["snapshots"][ko.SNAPSHOT_FILES[ko.FILTERED]]["sha256"] = "0" * 64
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(pins))
    before = {n: ko.stat_key(fixture / "snapshots" / n) for n in ko.SNAPSHOT_FILES.values()}
    out = tmp_path / "out"
    with pytest.raises(ko.IntegrityError, match="sha256"):
        ko.run(make_cfg(fixture, out, snapshots_json=bad))
    assert not out.exists() or not any(out.rglob("*.json*"))
    assert before == {n: ko.stat_key(fixture / "snapshots" / n) for n in ko.SNAPSHOT_FILES.values()}


def test_cli_exits_nonzero_when_the_pinned_sha_does_not_match_and_frozen_files_are_checked(fixture, tmp_path):
    # the repo's pins (benchmark/data/kg_snapshots.json) are not the fixture's databases, so every sha differs
    rc = ko.main(["--out", str(tmp_path / "o1"), "--snapshots-dir", str(fixture / "snapshots")])
    assert rc == 2 and not (tmp_path / "o1" / "kg_offline").exists()
    cfg = make_cfg(fixture, tmp_path / "o2", frozen_sha256={**wl.FROZEN_SHA256, "errant_concept_map.json": "1" * 64})
    with pytest.raises(ko.IntegrityError, match="changed after the freeze"):
        ko.run(cfg)
    assert not (tmp_path / "o2").exists()


def test_pinned_files_are_neither_opened_nor_modified(first_run, fixture):
    pinned = {str((fixture / "snapshots" / n).resolve()) for n in ko.SNAPSHOT_FILES.values()}
    assert first_run["opened"] and not pinned & {str(Path(p).resolve()) for p in first_run["opened"]}
    assert all(Path(p).name in ko.SNAPSHOT_FILES.values() for p in first_run["opened"])
    assert first_run["stats_before"] == {n: ko.stat_key(fixture / "snapshots" / n) for n in ko.SNAPSHOT_FILES.values()}
    assert {"name": "pinned_snapshots_untouched"}.items() <= {k: v for i in first_run["report"]["integrity_checks"]["items"] if i["name"] == "pinned_snapshots_untouched" for k, v in i.items()}.items()


def test_llm_calls_and_network_are_zero_and_checks_pass(first_run):
    r = first_run["report"]
    assert r["llm_calls"] == 0 and r["network_attempts"] == 0
    assert r["integrity_checks"]["ok"], [i for i in r["integrity_checks"]["items"] if not i["ok"]]
    assert r["fidelity"]["ok"] and r["fidelity"]["harness_equals_kg_expand_node"] == r["fidelity"]["n"] > 0


# ------------------------------------------------------------------ arms


@pytest.mark.parametrize("arm, field", [("t1_regex", ["seed_sources"]), ("t1_tfidf", ["seed_sources"]), ("t1_keyword", ["seed_sources"]),
                                        ("t1_no_expansion", ["expansion"]), ("t1_no_cefr", ["cefr_weight"]), ("t1_stale_graph", ["graph"])])
def test_each_arm_differs_from_full_in_exactly_one_field(arm, field):
    assert ko.differing_fields(arm) == field
    assert ko.differing_fields("t1_full") == []


def test_prior_baseline_arms_read_their_own_inputs(first_run):
    t1, integ = first_run["report"]["tier1"], first_run["report"]["integrity"]
    assert t1["arms"]["t1_stale_graph"]["fields"]["graph"] == ko.STALE
    assert integ["snapshots"]["stale"]["edges"] > integ["snapshots"]["filtered"]["edges"]
    seeds = {a: v["metrics"]["mean_seeds"] for a, v in t1["arms"].items()}
    assert seeds["t1_regex"] < seeds["t1_full"] and seeds["t1_no_expansion"] == seeds["t1_full"]
    assert t1["paired_vs_t1_full"]["t1_regex"]["differs_from_t1_full_in"] == ["seed_sources"]
    assert t1["expansion_gain"]["definition"].startswith("recall@all(t1_full)")
    assert t1["arms"]["t1_no_expansion"]["metrics"]["recall@all"] <= t1["arms"]["t1_full"]["metrics"]["recall@all"]


def test_expansion_kwarg_is_the_product_one():
    from api.services.kg_service_v3 import KnowledgeGraphServiceV3

    params = inspect.signature(KnowledgeGraphServiceV3.expand_best_first).parameters
    assert params["cefr_weight"].kind is inspect.Parameter.KEYWORD_ONLY and params["cefr_weight"].default is True


def test_rule_table_is_complete_and_never_prints_zero_for_unmeasurable(first_run):
    rules = first_run["report"]["tier1"]["rules"]
    assert len(rules) == 42 and {r["class"] for r in rules} == {"error_rule", "presence_rule"}
    unmeasurable = [r for r in rules if not r["target_in_any_accept_set"]]
    assert unmeasurable and all(r["target_in_gold_when_fired"] == "n/a" for r in unmeasurable)
    assert first_run["report"]["tier1"]["rule_summary"]["error_rule"]["rules"] == 27


# ------------------------------------------------------------------ null, not zero


def test_unmeasured_values_are_null_with_a_reason(first_run, fixture, tmp_path):
    r = first_run["report"]
    assert r["runtime_db_drift"]["value"] is None and r["runtime_db_drift"]["reason"]
    assert r["contended"]["value"] is None and r["contended"]["reason"]
    cfg = make_cfg(fixture, tmp_path)
    cfg.runtime_db = tmp_path / "missing.db"
    assert ko.runtime_db_drift(cfg, {}, {}) == {"value": None, "reason": "not a file: missing.db"}
    junk = tmp_path / "junk.db"
    junk.write_bytes(b"not a kuzu file" * 100)
    cfg.runtime_db = junk
    out = ko.runtime_db_drift(cfg, {}, {})
    assert out["value"] is None and out["reason"]
    cfg.campaign_state = tmp_path / "nope.json"
    assert ko.contended(cfg)["value"] is None
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"units": {"a": {"status": "done"}, "b": {"status": "running"}}}))
    cfg.campaign_state = state
    assert ko.contended(cfg) == {"value": True, "running_units": ["b"], "reason": None}
    state.write_text(json.dumps({"units": {"a": {"status": "done"}}}))
    assert ko.contended(cfg)["value"] is False
    assert ko.level_default_report({"available": False, "reason": "no source directory"}, {}) == {"value": None, "reason": "no source directory"}
    assert ko.load_json_sources(cfg, {}, [])["available"] is False


def test_json_replay_matches_the_snapshot_and_reports_dangling_and_defaults(first_run):
    j = first_run["report"]["integrity"]["json_vs_snapshot"]
    assert j["sources_verified"] and j["concepts"]["only_in_json"] == 0 == j["concepts"]["only_in_db"]
    assert j["edges"]["json"] == j["edges"]["db"] and j["edges"]["only_in_db"] == 0
    assert j["per_origin_file"]["07_vocabulary_anki.json"]["edges_dangling"] == 1
    levels = first_run["report"]["level_defaulted_to_b1"]
    assert levels["defaulted_to_b1"] == 4 and levels["by_last_writer_file"] == {"07_vocabulary_anki.json": 4} and levels["of_concepts"] == 17


# ------------------------------------------------------------------ gate arithmetic


def test_wilson_threshold_is_35_of_500():
    lo34, lo35 = ko.wilson_interval(34, 500)[0], ko.wilson_interval(35, 500)[0]
    assert lo34 < 0.05 <= lo35
    assert round(lo35, 4) == 0.0508 and round(lo34, 4) == 0.0491
    assert ko.min_count_to_pass(500) == 35


def test_gate_passed_both_ways_and_void_when_harness_invalid():
    assert ko.build_gate(35, 500, 0)["passed"] is True
    assert ko.build_gate(34, 500, 0)["passed"] is False
    void = ko.build_gate(500, 500, 1)
    assert void["valid"] is False and void["passed"] is False and "invalid" in void["decision"]
    assert isinstance(ko.build_gate(0, 0, 0)["passed"], bool)


def test_report_gate_is_machine_readable(first_run):
    g = first_run["report"]["gate"]
    assert isinstance(g["passed"], bool) and isinstance(g["valid"], bool) and g["floor"] == 0.05
    assert g["n"] == 6 and g["harness_check"]["overlay_run_twice_prompt_diff_count"] == 0
    assert g == first_run["report"]["personalisation"]["gate"]


# ------------------------------------------------------------------ simulated learner


def test_fake_learner_follows_the_spec_and_the_real_client_signature():
    ids = [f"concept:x.{i}" for i in range(200)]
    a, b = fls.fake_states("opp_a", ids), fls.fake_states("opp_b", ids)
    assert all(a[i]["mastery_probability"] + b[i]["mastery_probability"] == pytest.approx(1.0) for i in ids)
    assert {a[i]["mastery_probability"] for i in ids} == {0.2, 0.8}
    sparse = fls.fake_states("opp_a", ids, density=0.1)
    assert 0 < len(sparse) < 60 and all(sparse[i] == a[i] | {"last_interacted_at": sparse[i]["last_interacted_at"]} for i in sparse)
    assert fls.fake_states("oracle", ids, gold=ids[:3])[ids[0]]["mastery_probability"] == 0.2
    assert fls.fake_states("oracle", ids, gold=ids[:3])[ids[5]]["mastery_probability"] == 0.8
    from api.clients.learner_state_client import LearnerStateClient

    assert list(inspect.signature(fls.FakeLearnerStateClient.batch_get).parameters) == list(inspect.signature(LearnerStateClient.batch_get).parameters)


# ------------------------------------------------------------------ outputs


def test_overlay_clock_is_frozen_so_forgetting_is_exactly_zero(first_run):
    assert "forgetting is exactly 0" in first_run["report"]["personalisation"]["pipeline"]["clock"]
    from datetime import datetime, timezone

    instant = datetime(2026, 1, 1, tzinfo=timezone.utc)
    client = fls.FakeLearnerStateClient(now=instant)
    import asyncio

    got = asyncio.run(client.batch_get("u", ["concept:x.1"], deadline=0.0))
    assert got.states["concept:x.1"]["last_interacted_at"] == instant.isoformat()


def test_hash_seed_is_pinned_by_reexecuting_once():
    from unittest import mock

    with mock.patch.dict(ko.os.environ):
        ko.os.environ.pop("PYTHONHASHSEED", None)
        with mock.patch.object(ko.os, "execv") as execv:
            ko._pin_hash_seed()
        assert execv.call_count == 1 and ko.os.environ["PYTHONHASHSEED"] == "0" and execv.call_args[0][1][1:] == list(sys.orig_argv[1:])
        with mock.patch.object(ko.os, "execv") as execv:
            ko._pin_hash_seed()
        assert execv.call_count == 0


def test_adjacency_memo_is_keyed_by_statement_and_leaves_other_queries_alone():
    import asyncio

    class FakeKG:
        def __init__(self):
            self.calls = []

        async def _execute(self, stmt, params=None):
            self.calls.append((stmt, dict(params or {})))
            return ko._MemoResult([[stmt[-1], params and params.get("cid")]])

    kg = FakeKG()
    neighbours = ko._NEIGHBOUR_QUERY + " WHERE a.id = $cid RETURN b.id, e.relation, b.level, b.title, b.keywords LIMIT 50"
    prereq = ko._NEIGHBOUR_QUERY + " WHERE b.id = $cid AND e.relation = 'prerequisite_of' RETURN a.id"

    async def go():
        got = []
        for stmt, params in ((neighbours, {"cid": "c1"}), (neighbours, {"cid": "c1"}), (prereq, {"cid": "c1"}), ("MERGE (u:User {id: $id})", {"id": "u"}), (neighbours, {"seed": "c1"})):
            res = await kg._execute(stmt, params)
            got.append(res.get_next())
        return got

    with ko.adjacency_memo(kg):
        got = asyncio.run(go())
    assert len(kg.calls) == 4 and got[0] == got[1] and got[2] != got[0]
    assert "_execute" not in kg.__dict__


def test_history_has_one_row_per_date_and_replaces_on_rerun(first_run, tmp_path):
    report = first_run["report"]
    cfg = ko.Config(out=tmp_path, date="2026-11-06")
    ko.write_outputs(cfg, report, True)
    ko.write_outputs(cfg, report, True)
    hist = tmp_path / "kg_offline" / "history.jsonl"
    assert len(hist.read_text().splitlines()) == 1
    changed = copy.deepcopy(report)
    changed["tier1"]["clean_false_rule"]["rate"] = 0.123
    ko.write_outputs(cfg, changed, True)
    rows = [json.loads(line) for line in hist.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["clean_false_rule"] == 0.123
    cfg2 = ko.Config(out=tmp_path, date="2026-11-07")
    ko.write_outputs(cfg2, {**report, "date": "2026-11-07"}, True)
    assert [json.loads(line)["date"] for line in hist.read_text().splitlines()] == ["2026-11-06", "2026-11-07"]
    assert sorted(p.name for p in (tmp_path / "kg_offline").glob("2026*")) == ["2026-11-06.json", "2026-11-07.json"]


def test_invalid_report_is_kept_aside_and_not_put_in_history(first_run, tmp_path):
    cfg = ko.Config(out=tmp_path, date="2026-11-06")
    path = ko.write_outputs(cfg, first_run["report"], False)
    assert path.name == "2026-11-06.invalid.json" and not (tmp_path / "kg_offline" / "history.jsonl").exists()


def first_difference(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return f"{path}/{k} missing on one side"
            found = first_difference(a[k], b[k], f"{path}/{k}")
            if found:
                return found
        return None
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            found = first_difference(x, y, f"{path}[{i}]")
            if found:
                return found
        return None
    return None if a == b else f"{path}: {a!r} != {b!r}"


def test_rerun_is_deterministic_outside_the_latency_section(fixture, first_run, tmp_path):
    second = json.loads(ko.run(make_cfg(fixture, tmp_path / "out2")).read_text())
    a, b = ko.strip_volatile(first_run["report"]), ko.strip_volatile(second)
    assert first_difference(a, b) is None, first_difference(a, b)
    assert "latency" in first_run["report"] and ko.strip_volatile({"latency": 1, "x": 2}) == {"x": 2}
    assert (first_run["out"] / "kg_offline" / "history.jsonl").read_text().count("\n") == 1


# ------------------------------------------------------------------ 5.7.8: schema 2, dev arms, the bridge

FROZEN_V1 = BENCH / "tests" / "fixtures" / "kg_offline_v1_train_fixture.json"
CHILD = """
import dataclasses, importlib.util, json, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("kg_offline_child", sys.argv[1])
ko = importlib.util.module_from_spec(spec)
sys.modules["kg_offline_child"] = ko
spec.loader.exec_module(ko)
raw = json.loads(sys.argv[2])
kinds = {f.name: f.type for f in dataclasses.fields(ko.Config)}
print(ko.run(ko.Config(**{k: (Path(v) if v is not None and "Path" in kinds[k] else v) for k, v in raw.items()})))
"""


def _train_sections(report):
    keep = {k: ko.strip_volatile(report[k]) for k in ("tier1", "personalisation", "gate", "fidelity", "level_defaulted_to_b1")}
    keep["integrity"] = {k: v for k, v in ko.strip_volatile(report["integrity"]).items() if k != "snapshots"}
    return json.loads(json.dumps(keep, sort_keys=True, default=str))


def test_train_numbers_are_unchanged_field_by_field_against_the_pre_edit_output(fixture, tiny_env, tmp_path):
    """The keyword seed finder breaks ties by set order, so the comparison runs in a child pinned to PYTHONHASHSEED=0, as the real run is."""
    import dataclasses
    import os
    import subprocess

    cfg = make_cfg(fixture, tmp_path / "frozen")
    out = subprocess.run([sys.executable, "-c", CHILD, str(BENCH / "kg_offline.py"), json.dumps(dataclasses.asdict(cfg), default=str)],
                         capture_output=True, text=True, env={**os.environ, "PYTHONHASHSEED": "0", "PYTHONPATH": os.pathsep.join(sys.path)})
    assert out.returncode == 0, out.stderr[-2000:]
    got = _train_sections(json.loads(Path(out.stdout.strip().splitlines()[-1]).read_text()))
    want = json.loads(FROZEN_V1.read_text())
    assert first_difference(want, got) is None, first_difference(want, got)


DEV_ARM_NAMES = ["d1_regex", "d1_tfidf", "d1_keyword", "d1_no_expansion", "d1_no_cefr", "d1_stale_graph", "d1_rc_rules", "d1_rc_bridge", "d1_rc_bridge_rcx"]


@pytest.mark.parametrize("arm, field", [("d1_regex", ["seed_sources"]), ("d1_tfidf", ["seed_sources"]), ("d1_keyword", ["seed_sources"]), ("d1_no_expansion", ["expansion"]),
                                        ("d1_no_cefr", ["cefr_weight"]), ("d1_stale_graph", ["graph"]), ("d1_rc_rules", ["root_causes"]), ("d1_rc_bridge", ["root_causes"]),
                                        ("d1_rc_bridge_rcx", ["rc_expansion"])])
def test_each_dev_arm_differs_from_its_compare_to_in_exactly_one_field(arm, field):
    assert ko.differing_fields(arm, ko.DEV_ARMS, ko.DEV_COMPARE_TO[arm]) == field
    assert ko.DEV_COMPARE_TO["d1_rc_bridge_rcx"] == "d1_rc_bridge" and all(v == "d1_full" for k, v in ko.DEV_COMPARE_TO.items() if k != "d1_rc_bridge_rcx")
    assert ko.differing_fields("d1_full", ko.DEV_ARMS, "d1_full") == []


def test_dev_copies_carry_the_train_fields_and_the_train_arms_are_untouched():
    from dataclasses import asdict

    for name, arm in ko.ARMS.items():
        copy_ = ko.DEV_ARMS["d1_" + name[3:]]
        assert {k: v for k, v in asdict(copy_).items() if k not in ("root_causes", "rc_expansion")} == asdict(arm)
        assert copy_.root_causes == "none" and copy_.rc_expansion is False
    assert [f.name for f in __import__("dataclasses").fields(ko.Arm)] == ["seed_sources", "expansion", "cefr_weight", "graph"]


def test_rc_list_is_deduplicated_before_any_top_k_and_root_causes_lead():
    ranked = ko.rc_ranked(["c:b", "c:a", "c:b"], ["c:x", "c:a", "c:y", "c:b"])
    assert ranked == ["c:b", "c:a", "c:x", "c:y"] and ranked[:2] == ["c:b", "c:a"]
    assert ko.rc_ranked(["c:r"], ["c:x", "c:y"], pass_two=["c:p", "c:x"]) == ["c:r", "c:p", "c:x", "c:y"]
    assert ko.rc_ranked([], ["c:x", "c:x"]) == ["c:x"]


def test_rule_root_causes_use_the_corrected_ids_with_the_bridge_on_and_the_old_ones_off(first_run):
    text = "I ate a apple yesterday I go home"
    assert ko.rule_root_causes(text, "off") == ["concept:grammar.past_tense", "concept:grammar.article"]
    assert ko.rule_root_causes(text, "map") == ["concept:grammar.past_simple", "concept:grammar.articles_a_an"]
    assert ko.rule_root_causes(text, "closed") == ko.rule_root_causes(text, "map")
    assert ko.rule_root_causes("she go and he go", "off") == ["concept:grammar.third_person_s", "concept:grammar.third_person_s"]
    assert ko.rule_root_causes("she go and he go", "map") == ["concept:grammar.third_person_s"]
    t = first_run["report"]["bridge_dev"]["targets"]
    assert {"concept:grammar.article", "concept:grammar.past_tense"} <= set(t["rule_based_unfixed"]["missing"])
    assert not {"concept:grammar.article", "concept:grammar.past_tense"} & set(t["rule_based_with_bridge"]["ids"])
    assert {"concept:grammar.articles_a_an", "concept:grammar.past_simple"} <= set(t["rule_based_with_bridge"]["ids"])


def test_report_is_schema_2_with_both_dev_sections_and_every_frozen_sha(first_run):
    r = first_run["report"]
    assert r["schema_version"] == 2 == ko.SCHEMA_VERSION and r["valid"] is True and r["integrity_checks"]["ok"]
    assert r["llm_calls"] == 0 and r["network_attempts"] == 0
    assert r["tier1_dev"]["protocol_ref"] == r["bridge_dev"]["protocol_ref"] == "docs/TRACE_CAG.md 5.7.8"
    assert set(r["frozen_files_sha256"]) == {*ko.wl.FROZEN_SHA256, ko.LABEL_MAP_NAME}
    assert r["frozen_files_sha256"][ko.LABEL_MAP_NAME] == ko.LABEL_MAP_SHA256 == ko.sha256_file(ko.DATA_DIR / ko.LABEL_MAP_NAME)
    assert set(r["dev_split_files_sha256"]) == {"error.jsonl", "clean.jsonl"} and len(r["dev_manifest_sha256"]) == 64
    assert r["tier1_dev"]["split"]["shared_with_train"] == {"ids": 0, "texts": 0}
    assert set(r["tier1_dev"]["arms"]) == set(ko.DEV_ARMS)
    assert r["tier1"]["arms"].keys() == ko.ARMS.keys() and "tier1_dev" not in r["tier1"]
    names = {i["name"] for i in r["integrity_checks"]["items"]}
    assert {"dev_gate_harness_valid", "dev_disjoint_from_train", "label_map_matches_product_copy", "dev_arms_differ_in_exactly_one_field"} <= names


def test_dev_sizes_are_recorded_and_clipped_to_what_exists_and_say_so(first_run):
    s = first_run["report"]["tier1_dev"]["split"]
    assert s["sizes"]["conformant"] is False and s["sizes"]["protocol_sizes"] == ko.DEV_SIZES
    assert s["effective"]["n_error"] == s["available_rows"]["error"] == first_run["report"]["tier1_dev"]["n_error"]
    assert s["clipped_to_available"]["dev_n_error"] is True and s["clipped_to_available"]["dev_n_personal"] is False
    assert ko.DEV_SIZES == {"dev_n_error": 1000, "dev_n_clean": 500, "dev_n_personal": 500, "dev_n_gate": 500}
    d = ko.Config(out=Path("."), date="x")
    assert (d.dev_n_error, d.dev_n_clean, d.dev_n_personal, d.dev_n_gate) == (1000, 500, 500, 500)


def test_gate_is_recomputed_on_dev_and_the_train_gate_is_kept(first_run):
    r = first_run["report"]
    g = r["tier1_dev"]["gate"]
    assert g["name"] == "kg-traversal-gate" and g["n"] == 4 and g["harness_check"]["overlay_run_twice_prompt_diff_count"] == 0 and g["valid"] is True
    assert g == r["tier1_dev"]["personalisation"]["gate"] and g is not r["gate"]
    assert r["gate"]["n"] == 6 and r["gate"]["decision"] == r["personalisation"]["gate"]["decision"]
    on = r["bridge_dev"]["personalisation_bridge_on"]
    assert on["diagnosis_bridge"] == "map" and r["tier1_dev"]["personalisation"]["diagnosis_bridge"] == "off"
    assert set(on["hint_rate"]) == set(on["hint_rate_bridge_off"]) == {"d=1.0", "d=0.1"}


def test_no_diagnosis_store_means_unavailable_with_a_reason_and_null_not_zero(first_run):
    r = first_run["report"]
    rep = r["bridge_dev"]["replay"]
    assert rep["available"] == 0 and "no --diagnosis-store" in rep["reason"] and "no --bridge-mode" in rep["reason"] and "root_causes" not in rep
    arm = r["tier1_dev"]["arms"]["d1_rc_bridge"]
    assert arm["status"] == "unavailable" and arm["metrics"] is None and "replayed diagnosis" in arm["reason"]
    assert r["tier1_dev"]["paired_vs_d1_full"]["d1_rc_bridge"]["status"] == "unavailable"
    assert "recall@5" not in r["tier1_dev"]["paired_vs_d1_full"]["d1_rc_bridge"]
    rules = r["tier1_dev"]["arms"]["d1_rc_rules"]
    assert rules["metrics"]["recall@5"] is not None and rules["clean_false_diag@5"]["value"] is None and rules["clean_false_diag@5"]["reason"]
    row = json.loads((first_run["out"] / "kg_offline" / "history.jsonl").read_text().splitlines()[-1])
    assert row["tier1_dev"]["recall@5"]["d1_rc_bridge"] is None and row["tier1_dev"]["status"]["d1_rc_bridge"] == "unavailable"
    assert row["bridge_dev"]["replay_available"] == 0 and row["schema_version"] == 2


@pytest.mark.skipif(ko.rcx_capability()["implemented"], reason="the flag exists now; the not_implemented path is then not reachable")
def test_rcx_arm_is_not_implemented_instead_of_failing_and_names_the_missing_part(first_run):
    arm = first_run["report"]["tier1_dev"]["arms"]["d1_rc_bridge_rcx"]
    assert arm["status"] == "not_implemented" and arm["metrics"] is None
    assert "KG_ROOT_CAUSE_EXPANSION" in arm["missing"][0] and arm["also_unavailable"]
    assert first_run["report"]["bridge_dev"]["rcx_capability"]["implemented"] is False
    assert first_run["report"]["bridge_dev"]["kg_rcx_gate"]["status"] == "not_run"
    assert first_run["report"]["tier1_dev"]["paired_vs_d1_full"]["d1_rc_bridge_rcx"]["compare_to"] == "d1_rc_bridge"


def test_rcx_nodes_take_at_most_two_root_causes_in_the_graph_and_only_new_nodes():
    import asyncio
    from types import SimpleNamespace

    calls = []

    class FakeKG:
        async def expand_best_first(self, seeds, level, hops, nodes, **kw):
            calls.append((list(seeds), level, hops, nodes, kw))
            return SimpleNamespace(expanded_nodes=[SimpleNamespace(id=i) for i in ("c:n1", "c:r2", "c:old", "c:n2", "c:s")])

    got = asyncio.run(ko.rcx_nodes(FakeKG(), ["c:gone", "c:r1", "c:r2", "c:r3"], "B1", frozenset({"c:r1", "c:r2", "c:r3"}), ["c:old", "c:s"]))
    assert calls == [(["c:r1", "c:r2"], "B1", 1, 5, {})] and got == ["c:n1", "c:n2"]
    assert asyncio.run(ko.rcx_nodes(FakeKG(), ["c:gone"], "B1", frozenset(), [])) == [] and len(calls) == 1


def _write_store(path, rows, mode, skip=()):
    try:
        from benchmark.tracecag_bench.runtime import tutor
    except ImportError:  # `benchmark` resolves to benchmark/benchmark.py under pytest
        from tracecag_bench.runtime import tutor

    store = tutor.DiagnosisStore(path)
    kinds = ["subject_verb_agreement", "preposition", "verb_tense", "article_a_an", "spelling"]
    for i, row in enumerate(rows):
        if row["id"] in skip:
            continue
        errors = [{"span": "x", "type": kinds[i % len(kinds)], "correction": "y", "explanation": "z"}, {"span": "x", "type": kinds[i % len(kinds)].upper(), "correction": "y", "explanation": "z"}]
        store.add(row["id"], row["text"], {"diagnosis_errors": errors, "models_used": [f"groq/{store.reader}"]}, [], True,
                  prompt_sha256=tutor.diagnosis_prompt_sha256(row["text"], row["simulated_level"], mode == "closed"), raw=["{}"])
    return store


def _dev_error_rows(fixture):
    return ko.wl.load_wi_locness(fixture / "splits-dev" / "error.jsonl")


def test_replay_only_store_with_a_missing_entry_is_unavailable_not_an_error_and_not_a_provider_call(fixture, tmp_path):
    rows = _dev_error_rows(fixture)
    path = tmp_path / "partial.jsonl"
    _write_store(path, rows, "map", skip={rows[3]["id"], rows[4]["id"]})
    before = path.read_bytes()
    cfg = make_cfg(fixture, tmp_path, diagnosis_store=path, bridge_mode="map")
    with ko.isolated(tmp_path / "x.db") as counters:
        got = ko.load_replay(cfg, rows)
    assert counters.llm_calls == 0 and counters.network_attempts == 0
    assert got["available"] == 0 and got["missing"] == 2 and got["found"] == len(rows) - 2 and got["root_causes"] is None
    assert "2 of" in got["reason"] and "v1" in got["reason"] and path.read_bytes() == before
    gone = ko.load_replay(make_cfg(fixture, tmp_path, diagnosis_store=tmp_path / "none.jsonl", bridge_mode="map"), rows)
    assert gone["available"] == 0 and "does not exist" in gone["reason"]
    closed = ko.load_replay(make_cfg(fixture, tmp_path, diagnosis_store=path, bridge_mode="closed"), rows)
    assert closed["available"] == 0 and closed["missing"] == len(rows) and "closed" in closed["reason"]
    assert ko.load_replay(make_cfg(fixture, tmp_path, diagnosis_store=path), rows)["reason"] == "no --bridge-mode: kg-bridge-gate has not selected a branch"


def test_replay_recomputes_root_causes_per_mode_from_one_stored_diagnosis(fixture, tmp_path):
    rows = _dev_error_rows(fixture)
    path = tmp_path / "full.jsonl"
    _write_store(path, rows, "map")
    got = ko.load_replay(make_cfg(fixture, tmp_path, diagnosis_store=path, bridge_mode="map"), rows)
    assert got["available"] == 1 and got["reason"] is None and got["missing"] == 0 and len(got["store_sha256"]) == 64
    assert got["root_causes"][rows[0]["id"]] == ["concept:grammar.subject_verb_agreement"]
    assert got["root_causes"][rows[4]["id"]] == []
    assert got["root_causes"][rows[1]["id"]] == ["concept:error.preposition_confusion"]


@pytest.fixture(scope="module")
def run_with_store(fixture, tiny_env, tmp_path_factory):
    from unittest import mock

    path = tmp_path_factory.mktemp("store") / "diag.jsonl"
    _write_store(path, _dev_error_rows(fixture), "map")
    out = tmp_path_factory.mktemp("out_store")
    with mock.patch.object(ko, "rcx_capability", return_value={"implemented": True, "missing": []}):
        report = json.loads(ko.run(make_cfg(fixture, out, diagnosis_store=path, bridge_mode="map")).read_text())
    return {"report": report, "out": out}


def test_with_a_stored_diagnosis_the_bridge_arms_are_computed_and_compared_to_their_own_base(run_with_store):
    r = run_with_store["report"]
    arms, paired_ = r["tier1_dev"]["arms"], r["tier1_dev"]["paired_vs_d1_full"]
    assert r["valid"] and r["llm_calls"] == 0 and r["bridge_dev"]["replay"]["available"] == 1 and r["bridge_dev"]["replay"]["bridge_mode"] == "map"
    for name in ("d1_rc_rules", "d1_rc_bridge", "d1_rc_bridge_rcx"):
        assert arms[name]["metrics"]["recall@5"] is not None and "status" not in arms[name]
    assert paired_["d1_rc_bridge"]["compare_to"] == "d1_full" and paired_["d1_rc_bridge"]["differs_from_compare_to_in"] == ["root_causes"]
    assert paired_["d1_rc_bridge_rcx"]["compare_to"] == "d1_rc_bridge" and paired_["d1_rc_bridge_rcx"]["differs_from_compare_to_in"] == ["rc_expansion"]
    assert paired_["d1_rc_bridge_rcx"]["recall@5"]["n"] == r["tier1_dev"]["n_error"]
    assert arms["d1_rc_bridge"]["metrics"]["recall@all"] >= arms["d1_full"]["metrics"]["recall@all"]
    assert r["tier1_dev"]["rc_arm_root_causes"]["d1_rc_bridge"]["ids_not_in_graph"] == []
    row = json.loads((run_with_store["out"] / "kg_offline" / "history.jsonl").read_text().splitlines()[-1])
    assert row["bridge_dev"]["replay_available"] == 1 and row["tier1_dev"]["recall@5"]["d1_rc_bridge"] is not None and row["bridge_dev"]["rcx"] is True


def test_history_keeps_both_protocols_old_rows_load_and_a_same_date_rerun_replaces(first_run, tmp_path):
    old = json.loads((first_run["out"] / "kg_offline" / "history.jsonl").read_text().splitlines()[0])
    for k in ("schema_version", "tier1_dev", "bridge_dev"):
        old.pop(k)
    old["date"] = "2026-11-06"
    root = tmp_path / "kg_offline"
    root.mkdir()
    old_line = json.dumps(old, ensure_ascii=False) + "\n"
    (root / "history.jsonl").write_text(old_line)
    cfg = ko.Config(out=tmp_path, date="2026-11-07")
    report = {**first_run["report"], "date": "2026-11-07"}
    ko.write_outputs(cfg, report, True)
    ko.write_outputs(cfg, report, True)
    lines = (root / "history.jsonl").read_text().splitlines(keepends=True)
    assert len(lines) == 2 and lines[0] == old_line
    new = json.loads(lines[1])
    assert new["schema_version"] == 2 and new["tier1_dev"]["n_error"] and "bridge_dev" in new and new["recall@5"] and new["gate"]
    rows = [json.loads(line) for line in lines]
    assert [r.get("schema_version") for r in rows] == [None, 2] and rows[0].get("tier1_dev") is None
    legacy = {k: v for k, v in first_run["report"].items() if k not in ("tier1_dev", "bridge_dev", "schema_version")}
    assert "tier1_dev" not in ko.history_row(legacy) and "schema_version" not in ko.history_row(legacy)


def test_label_map_and_dev_split_shas_are_checked_and_abort_without_writing(fixture, tmp_path):
    out = tmp_path / "o"
    with pytest.raises(ko.IntegrityError, match="diagnosis_label_map.json changed after the freeze"):
        ko.run(make_cfg(fixture, out, label_map_sha256="2" * 64))
    manifest = json.loads((fixture / "wi_dev_manifest.json").read_text())
    manifest["splits"]["error"]["sha256"] = "3" * 64
    bad = tmp_path / "bad_dev.json"
    bad.write_text(json.dumps(manifest))
    with pytest.raises(ko.IntegrityError, match="error.jsonl sha256"):
        ko.run(make_cfg(fixture, out, dev_splits_manifest=bad))
    assert not out.exists() or not any(out.rglob("*.json*"))


def test_cli_takes_the_store_and_the_mode_and_rejects_an_unknown_mode(fixture, tmp_path, capsys):
    with pytest.raises(SystemExit):
        ko.main(["--out", str(tmp_path), "--bridge-mode", "bogus"])
    rc = ko.main(["--out", str(tmp_path / "o"), "--snapshots-dir", str(fixture / "snapshots"), "--diagnosis-store", str(tmp_path / "s.jsonl"), "--bridge-mode", "map",
                  "--dev-n-error", "5"])
    assert rc == 2
