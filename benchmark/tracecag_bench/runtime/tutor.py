"""Everything the tutor arms need around `TraceCAGPipeline.analyze`; protocol: docs/TRACE_CAG.md 5.7.3 and 5.7.6.

`settings` is a process global, so arms run strictly one after another and `tutor_arm` sets and restores their flags.
Nothing here spends quota by itself: the provider sits behind `api.services.trace_cag.llm_client._throttled_post_json`,
and `FakeGroq` replaces that one function for the tests and for `--dry-run`.
"""
from __future__ import annotations

import contextlib
import contextvars
import copy
import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import socket
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, Mapping
from unittest import mock

from ..catalog import ModeSpec
from ..config import MODEL_DEV
from ..datasets.wi_locness import FROZEN_SHA256, sha256_file
from ..schemas import RunObservation

READER = "qwen/qwen3.8-27b"
SNAPSHOT_NAME = os.getenv("TRACECAG_KG_SNAPSHOT") or "kg-filtered-20261106.db"   # 5.7.12 units name the rebuilt snapshot here
SNAPSHOT_DIR = MODEL_DEV / "benchmark" / "snapshots"
SNAPSHOT_MANIFEST = MODEL_DEV / "benchmark" / "data" / "kg_snapshots.json"
# Long enough for Settings' validator, and worth nothing: the learner client is a local fake.
THROWAWAY_LEARNER_TOKEN = "dry-" + "0" * 36
SAFE_FALLBACK_MARKER = "temporarily unable"
INFRA_ROLES = {"tutor", "diagnose", "replayed_diagnose"}

# 5.7.6: identical in every arm, printed in the report. Name -> value as the code reads it.
PINS: dict[str, str] = {
    "TRACECAG_TUTOR_TEMPERATURE": "0",
    "GEMINI_API_KEY": "",
    "TRACECAG_RETRIEVE_BUDGET_VECTOR_MS": "5000",
    "TRACECAG_USE_LEARNED_RANKER": "off",
    "TRACECAG_ENABLE_JIT_MINIGRAPH": "false",
    "V3_ENABLE_GRAPH_ANALYTICS": "true",
    "TRACECAG_KG_STRICT_SNAPSHOT": "true",
    "TRACECAG_KG_SKIP_SYNC": "true",
    "TRACECAG_ENABLE_LOCAL_LLAMA_KV": "false",
    "BENCHMARK_REDIS_DISABLED": "true",
    "GROQ_MODEL": READER,
    "GROQ_MODEL_DIAGNOSE": READER,
}
ARM_FLAGS = ("KG_ENABLED", "KG_EXPANSION_ENABLED", "KG_MASTERY_TRAVERSAL", "LEARNER_STATE_MODE", "KG_DIAGNOSIS_BRIDGE")
_STRUGGLE_HINT = re.compile(r"track record of struggling with '(.*?)' across past sessions")


class TutorStartupError(RuntimeError):
    pass


def tutor_concurrency() -> int:
    """Always 1: arms flip process-global settings. An explicit request for more is refused, not clamped."""
    raw = os.getenv("TRACECAG_BENCHMARK_CONCURRENCY", "").strip()
    if raw and int(raw) > 1:
        raise TutorStartupError(
            f"TRACECAG_BENCHMARK_CONCURRENCY={raw}: tutor arms set process-global flags and cannot run concurrently"
        )
    return 1


@contextlib.contextmanager
def pinned_environment(extra: Mapping[str, str] | None = None) -> Iterator[dict[str, str]]:
    wanted = {**PINS, **(extra or {})}
    saved = {k: os.environ.get(k) for k in wanted}
    os.environ.update(wanted)
    try:
        yield dict(wanted)
    finally:
        for key, old in saved.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


def _env_on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def startup_assertions() -> dict[str, bool]:
    """Abort unless nothing but Groq can answer. With Ollama on, `_invoke_cloud` posts to Groq by raw httpx with no
    ledger entry, so the cost would be silently undercounted (G1 finding)."""
    from api.core.config import get_settings
    from api.services.model_gateway import get_model_gateway

    checks = {
        "ollama_disabled": get_settings().OLLAMA_ENABLED is False and not _env_on("OLLAMA_ENABLED"),
        "qwen_not_in_gateway": "qwen" not in get_model_gateway()._models,
        "gemini_key_empty": not os.environ.get("GEMINI_API_KEY", "").strip(),
        "local_llama_kv_off": not _env_on("TRACECAG_ENABLE_LOCAL_LLAMA_KV"),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise TutorStartupError(f"tutor run refused, startup assertions failed: {failed}")
    return checks


def frozen_sha256() -> dict[str, str]:
    from ..datasets.wi_locness import DATA_DIR

    return {name: sha256_file(DATA_DIR / name) for name in FROZEN_SHA256}


@contextlib.contextmanager
def kg_snapshot_copy(workdir: Path, name: str = SNAPSHOT_NAME, source_dir: Path | None = None,
                     manifest: Path = SNAPSHOT_MANIFEST) -> Iterator[dict[str, Any]]:
    """Verify the pinned snapshot, copy it, point the KG service at the COPY (Kuzu opens read-write) and drop the singletons."""
    from api.core.config import settings
    import api.services.graph_analytics as analytics
    import api.services.kg_service_v3 as kg_module
    import api.services.trace_cag.retrieve as retrieve

    want = json.loads(Path(manifest).read_text(encoding="utf-8"))["snapshots"][name]["sha256"]
    src = (source_dir or SNAPSHOT_DIR) / name
    source_sha = sha256_file(src)
    if source_sha != want:
        raise TutorStartupError(f"{name}: sha256 {source_sha} is not the pinned {want}")
    dst = Path(workdir) / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    copy_sha = sha256_file(dst)
    if copy_sha != want:
        raise TutorStartupError(f"{name}: the copy hashes to {copy_sha}, not {want}")

    old_env, old_path = os.environ.get("KUZU_DB_PATH"), settings.KUZU_DB_PATH

    def drop_singletons() -> None:
        kg_module._kg_instance = None
        analytics._analytics_instance = None
        retrieve._retrieval_v3_instance = None

    os.environ["KUZU_DB_PATH"], settings.KUZU_DB_PATH = str(dst), str(dst)
    drop_singletons()
    try:
        yield {"name": name, "expected_sha256": want, "source_sha256": source_sha, "copy_sha256_before": copy_sha, "copy_path": str(dst)}
    finally:
        drop_singletons()
        settings.KUZU_DB_PATH = old_path
        if old_env is None:
            os.environ.pop("KUZU_DB_PATH", None)
        else:
            os.environ["KUZU_DB_PATH"] = old_env


@contextlib.contextmanager
def tutor_arm(mode: ModeSpec, *, density: float = 1.0) -> Iterator[Any]:
    """Set the arm's flags and a fake learner client, reset every cache, and put it all back afterwards."""
    from api.clients import learner_state_client
    from api.core.config import settings
    from .fake_learner_state import STATE_POLICIES, AlignedLearnerStateClient, FakeLearnerStateClient
    from .reset import reset_runtime_state

    if mode.learner not in ("", "opp_a", "opp_b"):
        raise TutorStartupError(f"{mode.name}: learner {mode.learner!r} is not a tutor learner (oracle is an upper bound for tier 1 only)")
    if mode.diag_bridge not in ("off", "map", "closed"):
        raise TutorStartupError(f"{mode.name}: diag_bridge {mode.diag_bridge!r} is not off, map or closed")
    if mode.state_policy and (mode.state_policy not in STATE_POLICIES or mode.learner_state_mode == "off"):
        raise TutorStartupError(f"{mode.name}: state_policy {mode.state_policy!r} needs a known policy and learner_state_mode read")
    names = (*ARM_FLAGS, "LEARNER_STATE_INTERNAL_TOKEN")
    saved = {n: getattr(settings, n) for n in names}
    old_client = learner_state_client._CLIENT
    settings.KG_ENABLED = mode.kg_enabled
    settings.KG_EXPANSION_ENABLED = mode.kg_expansion
    settings.KG_MASTERY_TRAVERSAL = mode.kg_mastery_traversal
    settings.LEARNER_STATE_MODE = mode.learner_state_mode
    settings.KG_DIAGNOSIS_BRIDGE = mode.diag_bridge
    if mode.learner_state_mode != "off":
        settings.LEARNER_STATE_INTERNAL_TOKEN = THROWAWAY_LEARNER_TOKEN
    client = AlignedLearnerStateClient(mode.state_policy) if mode.state_policy else FakeLearnerStateClient(mode.learner or "opp_a", density)
    learner_state_client._CLIENT = client
    reset_runtime_state()
    try:
        yield client
    finally:
        for name, value in saved.items():
            setattr(settings, name, value)
        learner_state_client._CLIENT = old_client
        reset_runtime_state()


# ── diagnosis: asked once per sentence, replayed to every arm ────────────────

_ROW_DIAG: contextvars.ContextVar[dict | None] = contextvars.ContextVar("tutor_row_diag", default=None)
_TAP: contextvars.ContextVar[list | None] = contextvars.ContextVar("tutor_tap", default=None)
_DIAG_RAW: contextvars.ContextVar[list | None] = contextvars.ContextVar("tutor_diag_raw", default=None)
_JSON_OBJECT = re.compile(r"\{[\s\S]*\}")


class DiagnosisIntegrityError(RuntimeError):
    """A diagnosis that must exist in the store does not: never answered by a provider call."""


class DiagnosisStore:
    """JSONL keyed by (sentence id, reader, sha256 of the RENDERED diagnosis prompt), docs/TRACE_CAG.md 5.7.8.

    A diagnosis made with one prompt is never replayed for another: the v1 and the closed prompt of the same sentence are two
    entries. The RAW model content is stored next to the parsed node result, and root causes are recomputed at replay (see
    `make_replay`), so one v1 diagnosis serves every mapper. Only diagnoses that parsed are reused across runs; a fallback is
    remembered for this run so that every arm sees the same thing, and asked again by the next one.

    Migration: a line without `prompt_sha256` (the T10 format, keyed by sentence only) is counted in `legacy_skipped` and never
    loaded: its prompt cannot be reconstructed from the line (the level is not stored), so reusing it could serve a diagnosis
    made with a different prompt. The sentence is asked again. Nothing real was ever stored in that format (the first real use
    of the store is the 30-sentence probe of 5.7.8), so the cost of this decision is zero.

    `replay_only`: a missing key raises `DiagnosisIntegrityError` and `add` is refused; tier 1 uses it, which is what keeps its
    `llm_calls=0` true.
    """

    def __init__(self, path: str | os.PathLike | None, reader: str = READER, *, replay_only: bool = False) -> None:
        self.path = Path(path) if path else None
        self.reader = reader
        self.replay_only = replay_only
        self.entries: dict[tuple[str, str], dict[str, Any]] = {}
        self.failed: dict[tuple[str, str], dict[str, Any]] = {}
        self.prior: set[tuple[str, str]] = set()
        self.legacy_skipped = 0
        if replay_only and not (self.path and self.path.exists()):
            raise DiagnosisIntegrityError(f"replay-only store {self.path} does not exist")
        if self.path and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                with contextlib.suppress(ValueError):
                    row = json.loads(line)
                    if row.get("reader") != reader or not row.get("ok"):
                        continue
                    if not row.get("prompt_sha256"):
                        self.legacy_skipped += 1
                        continue
                    key = (row["sentence_id"], row["prompt_sha256"])
                    self.entries[key] = row
                    self.prior.add(key)

    def lookup(self, sentence_id: str, text: str, prompt_sha256: str) -> dict[str, Any] | None:
        key = (sentence_id, prompt_sha256)
        entry = self.entries.get(key) or self.failed.get(key)
        if entry is None and self.replay_only:
            raise DiagnosisIntegrityError(f"replay-only store has no diagnosis of {sentence_id} for prompt {prompt_sha256[:12]}")
        if entry and entry["text_sha256"] != hashlib.sha256(text.encode("utf-8")).hexdigest():
            raise RuntimeError(f"stored diagnosis of {sentence_id} was made for another text")
        return entry

    def forget_failed(self, sentence_id: str) -> None:
        """Drop this run's remembered fallbacks of a sentence (every prompt) so that the next ask goes to the provider."""
        for key in [k for k in self.failed if k[0] == sentence_id]:
            del self.failed[key]

    def add(self, sentence_id: str, text: str, result: dict, usage: list[dict], ok: bool, *, prompt_sha256: str,
            raw: list[str] | None = None) -> dict[str, Any]:
        if self.replay_only:
            raise DiagnosisIntegrityError("replay-only store: a diagnosis would have needed a provider call")
        entry = {"sentence_id": sentence_id, "reader": self.reader, "prompt_sha256": prompt_sha256,
                 "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "ok": ok, "raw": list(raw or []),
                 "result": result, "usage": usage}
        (self.entries if ok else self.failed)[(sentence_id, prompt_sha256)] = entry
        if ok and self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        return entry


def diagnosis_prompt_sha256(text: str, level: str, closed: bool) -> str:
    from api.services.trace_cag.nodes_v2 import build_diagnosis_prompt

    return hashlib.sha256(build_diagnosis_prompt(text, level, closed).encode("utf-8")).hexdigest()


def _placebo_root_causes(root_causes: list[str]) -> list[str]:
    """5.7.10 placebo: the sentence's root concept `g` is replaced by the concept `d` of another sentence; the errors are untouched."""
    from .fake_learner_state import PERS_ROW

    pers = PERS_ROW.get()
    if not pers or pers.get("policy") != "placebo_g":
        return root_causes
    return list(dict.fromkeys(pers["d"] if c == pers["g"] else c for c in root_causes))


def make_replay(store: DiagnosisStore, real_diagnose):
    """A `diagnose_node` that asks the provider on a (sentence, prompt) pair's first turn and replays that answer afterwards.

    Root causes are recomputed at every replay from the stored errors with `root_causes_for(errors, mode)`, `mode` being the
    arm's `KG_DIAGNOSIS_BRIDGE`; that is what lets one v1 diagnosis serve shipped, map and every later arm.
    """
    from api.core.config import settings
    from api.services.trace_cag import nodes_v2
    from api.services.trace_cag.benchmark.qa_generation import _USAGE_LEDGER

    async def replay(state):
        meta = _ROW_DIAG.get()
        sid = str((state.get("benchmark_metadata") or {}).get("sentence_id") or "")
        text = str(state.get("user_input") or "")
        if not sid or meta is None:
            raise RuntimeError("diagnosis replay needs a sentence id and an open tutor row")
        bridge = settings.KG_DIAGNOSIS_BRIDGE
        level = str((state.get("learner_profile") or {}).get("level") or "B1")
        sha = diagnosis_prompt_sha256(text, level, bridge == "closed")
        ledger = _USAGE_LEDGER.get()
        entry = store.lookup(sid, text, sha)
        if entry is not None:
            meta.update(source="replayed", ok=entry["ok"], fell_back=not entry["ok"], prompt_sha256=sha, prior_run=(sid, sha) in store.prior)
            if ledger is not None:
                ledger.extend({**u, "role": "replayed_diagnose"} for u in entry["usage"])
            result = copy.deepcopy(entry["result"])
            if entry["ok"]:
                result["diagnosis_root_causes"] = _placebo_root_causes(nodes_v2.root_causes_for(result.get("diagnosis_errors") or [], bridge))
            return result
        before = len(ledger) if ledger is not None else 0
        spy = mock.create_autospec(nodes_v2._rule_based_diagnosis, side_effect=nodes_v2._rule_based_diagnosis)
        raw: list[str] = []
        token = _DIAG_RAW.set(raw)
        try:
            with mock.patch.object(nodes_v2, "_rule_based_diagnosis", spy):
                result = await real_diagnose(state)
        finally:
            _DIAG_RAW.reset(token)
        # Three ways to a diagnosis that is not the model's: rules were called (no key, a non-200, unparseable JSON), another
        # label answered, or a 200 with no JSON object at all, which the node reads as "no errors" without calling rules.
        fell_back = spy.called or list(result.get("models_used") or []) != [f"groq/{store.reader}"] or not any(_JSON_OBJECT.search(c) for c in raw)
        usage = [dict(u) for u in (ledger[before:] if ledger is not None else []) if u["role"] == "diagnose"]
        store.add(sid, text, copy.deepcopy(result), usage, ok=not fell_back, prompt_sha256=sha, raw=raw)
        meta.update(source="fresh", ok=not fell_back, fell_back=fell_back, prompt_sha256=sha, prior_run=False)
        return result

    return replay


@contextlib.contextmanager
def diagnosis_patches(store: DiagnosisStore) -> Iterator[None]:
    """The real `diagnose_node` behind the store, with a tap on its provider call that keeps the raw content."""
    from api.services.trace_cag import llm_client, nodes_v2

    inner_diag = nodes_v2._throttled_post_json

    async def tap_diag(*, provider, url, payload, headers=None, timeout=30.0, max_retries=3):
        resp = await inner_diag(provider=provider, url=url, payload=payload, headers=headers, timeout=timeout, max_retries=max_retries)
        raw = _DIAG_RAW.get()
        if raw is not None and resp is not None and getattr(resp, "status_code", 0) == 200:
            with contextlib.suppress(Exception):
                raw.append(str(resp.json()["choices"][0]["message"]["content"]))
        return resp

    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(nodes_v2, "_throttled_post_json", mock.create_autospec(llm_client._throttled_post_json, side_effect=tap_diag)))
        stack.enter_context(mock.patch.object(nodes_v2, "diagnose_node", make_replay(store, nodes_v2.diagnose_node)))
        yield


@contextlib.contextmanager
def tutor_patches(store: DiagnosisStore) -> Iterator[None]:
    """Diagnosis replay, the L2 stub (empty, identical in every arm), and a tap on the tutor's provider call."""
    import api.services.trace_cag.generate as generate
    import api.services.trace_cag.retrieve as retrieve
    from api.services.document_intelligence import DocumentIntelligenceService
    from api.services.trace_cag import llm_client, nodes_v2

    doc = mock.create_autospec(DocumentIntelligenceService, instance=True)
    doc.query_l2.return_value = []
    inner = generate._throttled_post_json

    async def tap(*, provider, url, payload, headers=None, timeout=30.0, max_retries=3):
        resp = await inner(provider=provider, url=url, payload=payload, headers=headers, timeout=timeout, max_retries=max_retries)
        calls = _TAP.get()
        if calls is not None and provider == "groq":
            try:
                body = resp.json() if resp is not None and resp.status_code == 200 else {}
                system = str((payload.get("messages") or [{}])[0].get("content") or "")
                calls.append({
                    "model": payload.get("model"), "temperature": payload.get("temperature"),
                    "system_sha256": hashlib.sha256(system.encode("utf-8")).hexdigest(), "system_chars": len(system),
                    "has_struggle_hint": "persistent track record of struggling" in system,
                    "hint_phrase": (_STRUGGLE_HINT.search(system) or [None, ""])[1],
                    "finish_reason": ((body.get("choices") or [{}])[0]).get("finish_reason"),
                })
            except Exception:  # the tap must never change an answer
                pass
        return resp

    with contextlib.ExitStack() as stack:
        stack.enter_context(diagnosis_patches(store))
        stack.enter_context(mock.patch.object(retrieve, "get_doc_intel_service", mock.create_autospec(retrieve.get_doc_intel_service, return_value=doc)))
        stack.enter_context(mock.patch.object(generate, "_throttled_post_json", mock.create_autospec(llm_client._throttled_post_json, side_effect=tap)))
        yield


# ── one turn ─────────────────────────────────────────────────────────────────

def row_problems(*, result: Mapping[str, Any], models: list[str], summary: Mapping[str, Any] | None,
                 diag: Mapping[str, Any], reader: str) -> list[str]:
    """Why a finished turn is not usable evidence (5.7.3 "error rows"). Cost is never estimated: no ledger, no row."""
    from api.services.trace_cag.generate import SAFE_TUTOR_FALLBACK

    problems = []
    if result.get("error"):
        problems.append(f"error: {result['error']}")
    text = str(result.get("tutor_response") or "").strip()
    if not text or text == SAFE_TUTOR_FALLBACK or SAFE_FALLBACK_MARKER in text.lower():
        problems.append("empty or fallback tutor_response")
    if not models or models[-1] != f"groq/{reader}":
        problems.append(f"answered by {models[-1] if models else 'nothing'}, not groq/{reader}")
    if diag.get("fell_back"):
        problems.append("diagnosis fell back to rules")
    elif diag.get("source") is None:
        problems.append("diagnosis never ran")
    if summary is None:
        problems.append("no usage ledger entries")
    else:
        roles = summary.get("by_role") or {}
        calls = lambda r: int((roles.get(r) or {}).get("calls") or 0)  # noqa: E731
        if calls("tutor") != 1:
            problems.append(f"tutor calls={calls('tutor')}, expected 1")
        want = {"fresh": ("diagnose", "replayed_diagnose"), "replayed": ("replayed_diagnose", "diagnose")}.get(diag.get("source"))
        if want and (calls(want[0]) != 1 or calls(want[1]) != 0):
            problems.append(f"{want[0]} calls={calls(want[0])} and {want[1]} calls={calls(want[1])}")
        extra = sorted(set(roles) - INFRA_ROLES)
        if extra:
            problems.append(f"unexpected provider calls: {extra}")
    return problems


async def run_turn(pipeline, row: Mapping[str, Any], mode: ModeSpec, *, session_id: str, generation_policy: str, reader: str,
                   markers: Mapping[str, Any]) -> RunObservation:
    from api.services.trace_cag.benchmark.qa_generation import summarize_usage_ledger, usage_ledger
    from ..metrics.tutor import donor_mention, score_row
    from .ai_service import classify_provider
    from .fake_learner_state import PERS_ROW

    started = time.monotonic()
    diag: dict[str, Any] = {}
    tap: list[dict] = []
    pers = {**row["pers"], "policy": mode.state_policy} if mode.state_policy and row.get("pers") else None
    token_d, token_t, token_p = _ROW_DIAG.set(diag), _TAP.set(tap), PERS_ROW.set(pers)
    result: dict[str, Any] = {}
    exc_text = ""
    try:
        with usage_ledger() as entries:
            try:
                result = await pipeline.analyze(
                    user_input=row["text"], session_id=session_id, user_id=f"synth:{mode.learner or 'opp_a'}",
                    learner_profile={"level": str(row["simulated_level"])}, conversation_history=[],
                    cache_policy=mode.cache_policy, retrieval_policy=mode.retrieval_policy, diagnosis_policy="auto",
                    generation_policy=generation_policy, benchmark_task=None,
                    benchmark_metadata={"sentence_id": row["id"], "source_id": row["id"]}, return_raw_state=True,
                )
            except Exception as exc:  # a failed turn is an error row, not a crashed run
                exc_text = f"{type(exc).__name__}: {exc}"
    finally:
        _ROW_DIAG.reset(token_d)
        _TAP.reset(token_t)
        PERS_ROW.reset(token_p)
    summary = summarize_usage_ledger(entries)
    models = [str(m) for m in result.get("models_used") or []]
    problems = row_problems(result={**result, "error": exc_text or result.get("error")}, models=models, summary=summary, diag=diag, reader=reader)
    if mode.state_policy and (pers is None or diag.get("source") != "replayed"):
        problems.append("aligned-state arm needs an S1 row (row['pers']) and a stored closed diagnosis, never a fresh one")
    response = str(result.get("tutor_response") or "")
    provider, model, fallback = classify_provider(models)
    usage = summary or {}
    meta = dict(result.get("retrieval_meta") or {})
    scores = score_row(response, row, markers, (tap[0] if tap else {}).get("hint_phrase", ""))
    kq = row.get("kgqa")
    if kq:   # 5.7.12: a knowledge question, graded by rule; the tutor scores above are empty for it (no edits)
        from ..metrics.kgqa import cefr_profile, grade

        scores.update(grade(kq["item"], response))
        scores.update(cefr_profile(response, row["text"]))
        meta["kgqa"] = {"suite": kq["suite"], "type": kq["item"]["type"], "stratum": kq["item"]["stratum"], "item_id": kq["item"]["id"],
                        "level": row["simulated_level"]}
    if pers:
        scores["donor_mention"] = donor_mention(response, row, markers, pers.get("donor_types") or ()) if pers["policy"] == "placebo_g" else None
        meta["pers"] = {k: pers.get(k) for k in ("policy", "g", "d", "donor_id")}
    meta.update(
        llm_usage=summary, tutor_call=(tap[0] if tap else None), diagnosis=dict(diag), level=row["level"],
        error_types=sorted({e["type"] for e in row.get("edits") or () if e.get("status") == "mapped"}),
        tutor_scores=scores,
    )
    return RunObservation(
        sample_id=row["id"], mode=mode.name, answer=response, gold_answers=(),
        latency_ms=(time.monotonic() - started) * 1000.0, ttft_ms=float(result.get("ttft_ms") or 0.0),
        cache_decision=str(result.get("cache_decision") or "full"), cache_layer=str(result.get("cache_layer") or "none"),
        retrieval_trace=list(result.get("retrieval_trace") or []), retrieval_meta=meta,
        kg_seed_concepts=list(result.get("kg_seed_concepts") or []), kg_expanded_nodes=list(result.get("kg_expanded_nodes") or []),
        graph_update=dict(result.get("graph_update") or {}), models_used=models,
        observed_provider=provider, observed_model=model, fallback_provider=fallback,
        prompt_tokens=int(usage.get("prompt_tokens") or 0), completion_tokens=int(usage.get("completion_tokens") or 0),
        total_tokens=int(usage.get("total_tokens") or 0), cached_tokens=int(usage.get("cached_tokens") or 0),
        effective_prompt_tokens=float(usage.get("prompt_tokens") or 0), usage_source="provider" if summary else "missing",
        error="; ".join(problems),
    )


# ── a provider that cannot reach anything ────────────────────────────────────

class FakeResponse(SimpleNamespace):
    pass


class FakeGroq:
    """Groq-shaped replies at the `_throttled_post_json` boundary, with `usage` so the ledger path is the real one.

    The diagnosis comes back with the first `gold_spans[sentence]` error when given one, so a dry run exercises the
    corrections branch of the prompt; the tutor text carries a hash of its system prompt, so two prompts that differ
    give two replies that differ.
    """

    def __init__(self, gold_spans: Mapping[str, list[tuple[str, str]]] | None = None, finish_reason: str = "stop",
                 diagnosis_text: str | None = None, open_type: str = "grammar", closed_type: str = "grammar",
                 closed_type_of: Mapping[str, str] | None = None) -> None:
        self.open_type, self.closed_type = open_type, closed_type   # the `type` a v1 / a closed-prompt diagnosis carries
        self.closed_type_of = dict(closed_type_of or {})   # sentence text -> the closed label its diagnosis carries (a perfect fake diagnosis)
        self.gold_spans = dict(gold_spans or {})
        self.finish_reason = finish_reason
        self.diagnosis_text = diagnosis_text   # raw diagnosis content, for the parse-failure case
        self.calls: list[dict[str, Any]] = []

    async def __call__(self, *, provider, url, payload, headers=None, timeout=30.0, max_retries=3):
        messages = payload.get("messages") or []
        system, user = str(messages[0]["content"]), str(messages[-1]["content"])
        kind = "diagnose" if "grammar analyzer" in system else "tutor"
        self.calls.append({"kind": kind, "provider": provider, "url": url, "authorization": (headers or {}).get("Authorization", ""),
                           "system": system, "user": user, "payload": payload})
        if provider != "groq":
            return None
        if kind == "diagnose":
            text = (re.search(r'Sentence: "(.*)"\n', user) or re.search(r'Sentence: "(.*)"', user)).group(1)
            etype = self.closed_type_of.get(text, self.closed_type) if "\nTYPES: " in user else self.open_type
            errors = [{"span": s, "type": etype, "correction": c, "explanation": "fake diagnosis"} for s, c in self.gold_spans.get(text, [])[:1]]
            content = self.diagnosis_text if self.diagnosis_text is not None else json.dumps(
                {"errors": errors, "intent": "correct", "fluency_score": 0.8, "grammar_score": 0.8, "confidence": 0.9, "facts": {}})
        else:
            content = f"Thanks for writing that. [{hashlib.sha256(system.encode()).hexdigest()[:8]}]"
        prompt_tokens = -(-sum(len(str(m.get("content") or "")) for m in messages) // 4)
        completion_tokens = max(1, -(-len(content) // 4))
        body = {"choices": [{"message": {"content": content}, "finish_reason": self.finish_reason}],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "total_tokens": prompt_tokens + completion_tokens}}
        return FakeResponse(status_code=200, elapsed=_dt.timedelta(milliseconds=120), text="", json=lambda: body)


@contextlib.contextmanager
def fake_provider(fake: FakeGroq) -> Iterator[FakeGroq]:
    import api.services.trace_cag.generate as generate
    from api.core import groq_key_pool
    from api.services.trace_cag import llm_client, nodes_v2

    real = llm_client._throttled_post_json

    async def route(**kwargs):   # an instance with an async __call__ is not a coroutine function, so AsyncMock would not await it
        return await fake(**kwargs)

    with contextlib.ExitStack() as stack:
        for owner in (nodes_v2, generate):
            stack.enter_context(mock.patch.object(owner, "_throttled_post_json", mock.create_autospec(real, side_effect=route)))
        stack.enter_context(mock.patch.object(groq_key_pool, "get_available_groq_key", mock.create_autospec(groq_key_pool.get_available_groq_key, return_value="dry-run-key")))
        stack.enter_context(mock.patch.object(groq_key_pool, "record_groq_key_usage", mock.create_autospec(groq_key_pool.record_groq_key_usage)))
        yield fake


@contextlib.contextmanager
def no_network() -> Iterator[None]:
    """Any outgoing connect raises. Local models load from the cache only."""
    def refuse(self, *args, **kwargs):
        raise RuntimeError(f"network is off for this run (connect {args[:1]})")

    with mock.patch.dict(os.environ, {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}), \
            mock.patch.object(socket.socket, "connect", refuse), mock.patch.object(socket.socket, "connect_ex", refuse):
        yield
