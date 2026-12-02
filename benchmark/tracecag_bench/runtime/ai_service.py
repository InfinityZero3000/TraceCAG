from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import contextmanager
from typing import Any

from ..catalog import ModeSpec
from ..schemas import DriftRequest, PublicQASample, RunObservation

# Cache artifacts belong to one learner and the gate refuses an anonymous request, so cache arms run as this one fixed learner.
BENCH_LEARNER_ID = "bench:learner"


class AIServiceRuntime:
    def __init__(self, pipeline: Any | None = None, *, dataset: str = "musique") -> None:
        self._shared = None
        self._hippo = None
        self._dataset = dataset
        if pipeline is None:
            from api.services.model_gateway import get_model_gateway
            from api.services.trace_cag.graph import TraceCAGPipeline

            get_model_gateway()
            pipeline = TraceCAGPipeline()
        self.pipeline = pipeline

    async def run_public_qa(
        self,
        sample: PublicQASample,
        mode: ModeSpec,
        *,
        session_id: str,
        generation_policy: str,
        evidence_mode: str,
        is_warm: bool,
    ) -> RunObservation:
        if mode.task != "qa":
            raise ValueError(f"{mode.name} is a {mode.task} arm: use run_tutor")
        metadata = {
            "_benchmark_mode": mode.name,
            "_benchmark_ranker": mode.ranker,
            "_tracecag_controller": mode.controller_dict(),
            "_tracecag_state": _public_qa_state(sample),
            "source_id": sample.sample_id,
        }
        # The arm's declared window, so `_compute_evidence_budget` cannot derive
        # a different one per arm for the same question.
        metadata["_evidence_budget"] = mode.top_k
        # IRCoT is an add-on with its own arm (`tracecag_ircot`). Measured in the
        # n=200 rerank run, its gate fired for 186/200 samples on every top-5 arm
        # and 0/200 on `cag_longcontext` -- whose 50-passage window leaves no
        # unselected candidate to re-retrieve -- so the two arms differed in this
        # as well as in `read_all`, and the fairness report could not see it.
        metadata["_enable_ircot"] = bool(mode.enable_ircot)
        metadata["_reasoning_effort"] = str(mode.reasoning or "none")
        metadata["_allow_abstain"] = bool(mode.allow_abstain)
        metadata["_reasoning_budget"] = int(mode.reasoning_budget)
        metadata["_ircot_corpus"] = bool(mode.ircot_corpus)
        metadata["_ircot_reasoning"] = str(mode.ircot_reasoning or "none")
        metadata["_ircot_rounds"] = int(mode.ircot_rounds or 1)
        metadata["_ircot_bridge_k"] = int(mode.ircot_bridge_k or 2)

        context = ""
        if evidence_mode == "corpus":
            # Real retrieval: a shortlist pulled from the pooled corpus, where
            # the answer is NOT guaranteed to be present. Measured on the first
            # 100 MuSiQue questions, all-support@10 is 0.250 here against
            # 1.000 under candidate_pool, which handed every question its own
            # gold passages and so tested no retrieval at all.
            shortlist = self._retrieve_shortlist(sample, mode)
            metadata["context_docs"] = shortlist
            metadata["_retrieval_source"] = mode.retriever
            metadata["_shortlist_size"] = len(shortlist)
        elif evidence_mode == "candidate_pool":
            metadata["context_docs"] = [doc.__dict__ for doc in sample.context_docs]
        else:
            metadata["_kg_only"] = True
        return await self._invoke(
            sample_id=sample.sample_id,
            mode=mode,
            question=sample.question,
            answers=sample.answers,
            session_id=session_id,
            generation_policy=generation_policy,
            benchmark_context=context,
            benchmark_metadata=metadata,
            learner_profile={"level": str(sample.metadata.get("benchmark_level") or "B1")},
            is_warm=is_warm,
            # F1 arms keep the anonymous call they always had.
            user_id=BENCH_LEARNER_ID if mode.cache_policy == "on" else None,
        )

    async def run_tutor(self, row: dict, mode: ModeSpec, *, session_id: str, generation_policy: str, reader: str, markers: dict) -> RunObservation:
        """One tutor turn (`benchmark_task=None`, the product path) for the W&I+LOCNESS row; see runtime/tutor.py."""
        if mode.task != "tutor":
            raise ValueError(f"{mode.name} is a {mode.task} arm: use run_public_qa")
        from .tutor import run_turn

        return await run_turn(self.pipeline, row, mode, session_id=session_id, generation_policy=generation_policy, reader=reader, markers=markers)

    def _retrieve_shortlist(self, sample: PublicQASample, mode: ModeSpec) -> list[dict]:
        """Top-`shortlist` passages for this question, by the arm's retriever.

        `shared` is the one hybrid retriever every arm uses, so a difference
        between two arms is their ranking, not their retrieval. `hipporag`
        bypasses it because its retrieval IS the method under test.
        """
        if mode.retriever == "hipporag":
            retriever = self._hipporag()
            hits = retriever.search(sample.question, k=mode.shortlist)
        else:
            retriever = self._shared_retriever()
            hits = retriever.search(sample.question, k=mode.shortlist, rerank=mode.rerank)
        return [
            {"item_id": p.item_id, "passage_id": p.item_id, "title": p.title, "text": p.text,
             "retrieval_score": float(score)}
            for p, score in hits
        ]

    def _shared_retriever(self):
        if self._shared is None:
            from ..config import DATASETS_DIR
            from ..corpus import get_retriever

            self._shared = get_retriever(
                DATASETS_DIR / self._dataset / "validation.jsonl",
                cache_dir=".cache/bench_embed",
            )
            # Give IRCoT's second retrieval the same corpus the first one used.
            # Only arms declaring `ircot_corpus` reach it.
            from api.services.trace_cag.benchmark import qa_generation

            retriever = self._shared
            qa_generation._BENCHMARK_CORPUS_SEARCH = lambda query, k: [
                {"title": p.title, "text": p.text} for p, _ in retriever.search(query, k=k)
            ]
        return self._shared

    def _hipporag(self):
        if self._hippo is None:
            from pathlib import Path

            from ..config import DATASETS_DIR
            from ..corpus import build_corpus
            from ..hipporag import HippoRAGRetriever, load_triples

            index = Path(".cache/hipporag/triples.jsonl")
            if not index.exists():
                raise RuntimeError(
                    "HippoRAG needs its OpenIE index. Build it first:\n"
                    "  python -m benchmark.tracecag_bench.hipporag --build"
                )
            passages = build_corpus(DATASETS_DIR / self._dataset / "validation.jsonl")
            triples = load_triples(index)
            missing = [p.item_id for p in passages if p.item_id not in triples]
            if missing:
                raise RuntimeError(
                    f"HippoRAG index covers {len(passages) - len(missing)}/{len(passages)} "
                    f"passages. A partial graph silently handicaps the arm, so finish the "
                    f"build before comparing it."
                )
            self._hippo = HippoRAGRetriever(passages, index)
        return self._hippo

    async def run_drift(
        self,
        request: DriftRequest,
        mode: ModeSpec,
        *,
        session_id: str,
        generation_policy: str,
        context_docs: list[dict] | None = None,
    ) -> RunObservation:
        reference_docs = context_docs or (
            [{"item_id": "drift_reference", "title": "drift_reference", "text": request.expected_output}]
            if request.expected_output else []
        )
        benchmark_state = dict(request.state)
        benchmark_state.setdefault("patchable_slots", ["query", "concepts"])
        metadata = {
            "_benchmark_mode": mode.name,
            "_benchmark_ranker": mode.ranker,
            "_tracecag_controller": mode.controller_dict(),
            "_tracecag_state": benchmark_state,
            "context_docs": reference_docs,
            "supporting_titles": ["drift_reference"] if reference_docs else [],
            "source_id": request.request_id,
        }
        return await self._invoke(
            sample_id=request.request_id,
            mode=mode,
            question=request.query,
            answers=(request.expected_output,) if request.expected_output else (),
            session_id=session_id,
            generation_policy=generation_policy,
            benchmark_context="",
            benchmark_metadata=metadata,
            learner_profile={"level": str(request.state.get("level") or "B1")},
            expected_route=request.expected_route,
            safety_label=request.safety_label,
            drift_type=request.drift_type,
            user_id=BENCH_LEARNER_ID,
        )

    async def _invoke(
        self,
        *,
        sample_id: str,
        mode: ModeSpec,
        question: str,
        answers: tuple[str, ...],
        session_id: str,
        generation_policy: str,
        benchmark_context: str,
        benchmark_metadata: dict,
        learner_profile: dict,
        expected_route: str = "",
        safety_label: str = "",
        drift_type: str = "",
        is_warm: bool = False,
        user_id: str | None = None,
    ) -> RunObservation:
        if user_id is not None:
            _require_cache_scope(user_id)
        started = time.monotonic()
        try:
            with _learner_state_off(user_id is not None):
                result = await self.pipeline.analyze(
                    user_input=question,
                    session_id=session_id,
                    learner_profile=learner_profile,
                    conversation_history=[],
                    cache_policy=mode.cache_policy,
                    retrieval_policy=mode.retrieval_policy,
                    generation_policy=generation_policy,
                    benchmark_task="multihop_qa",
                    benchmark_context=benchmark_context,
                    benchmark_metadata=benchmark_metadata,
                    return_raw_state=True,
                    **({"user_id": user_id} if user_id is not None else {}),
                )
        except Exception as exc:
            if os.getenv("TRACECAG_BENCHMARK_FAIL_FAST", "").strip().lower() in {"1", "true", "yes", "on"}:
                raise
            prompt_tokens = estimate_tokens(question)
            return RunObservation(
                sample_id=sample_id, mode=mode.name, gold_answers=answers,
                latency_ms=(time.monotonic() - started) * 1000.0, error=str(exc),
                prompt_tokens=prompt_tokens, total_tokens=prompt_tokens, usage_source="estimated",
                expected_route=expected_route, safety_label=safety_label, drift_type=drift_type,
                is_warm=is_warm,
            )
        models = [str(item) for item in result.get("models_used") or []]
        provider, model, fallback = classify_provider(models)
        usage = token_usage_from_result(result, question)
        return RunObservation(
            sample_id=sample_id,
            mode=mode.name,
            answer=str(result.get("tutor_response") or ""),
            gold_answers=answers,
            latency_ms=float(result.get("latency_ms") or (time.monotonic() - started) * 1000.0),
            ttft_ms=float(result.get("ttft_ms") or 0.0),
            cache_hit=bool(result.get("cache_hit")),
            cache_decision=str(result.get("cache_decision") or "full"),
            cache_layer=str(result.get("cache_layer") or "none"),
            reuse_risk=float(result.get("reuse_risk") or 0.0),
            cache_gate_meta=dict(result.get("cache_gate_meta") or {}),
            retrieval_trace=list(result.get("retrieval_trace") or []),
            retrieval_meta=dict(result.get("retrieval_meta") or {}),
            kg_seed_concepts=list(result.get("kg_seed_concepts") or []),
            kg_expanded_nodes=list(result.get("kg_expanded_nodes") or []),
            graph_update=dict(result.get("graph_update") or {}),
            models_used=models,
            observed_provider=provider,
            observed_model=model,
            fallback_provider=fallback,
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            total_tokens=usage["total_tokens"],
            cached_tokens=usage["cached_tokens"],
            effective_prompt_tokens=usage["effective_prompt_tokens"],
            prompt_cache_token_rate=usage["prompt_cache_token_rate"],
            prompt_discount_savings_rate=usage["prompt_discount_savings_rate"],
            usage_source=usage["usage_source"],
            expected_route=expected_route,
            safety_label=safety_label,
            drift_type=drift_type,
            is_warm=is_warm,
            error=str(result.get("error") or ""),
        )


def _require_cache_scope(user_id: str) -> None:
    from api.services.trace_cag.cache_utils import _user_cache_scope

    if not _user_cache_scope({"user_id": user_id}):
        raise RuntimeError(
            "SECRET_KEY (or LEARNER_STATE_INTERNAL_TOKEN) is unset: the cache gate would refuse every request "
            "and the whole run would be L2. Set it before running a cache arm."
        )


@contextmanager
def _learner_state_off(active: bool):
    """A cache arm carries a user_id; keep learner-state off (as for the anonymous call) so no epoch lookup degrades the gate."""
    if not active:
        yield
        return
    from api.core.config import settings

    saved = settings.LEARNER_STATE_MODE
    settings.LEARNER_STATE_MODE = "off"
    try:
        yield
    finally:
        settings.LEARNER_STATE_MODE = saved


def _public_qa_state(sample: PublicQASample) -> dict[str, Any]:
    """Bind cache reuse to the immutable public-QA evidence snapshot."""
    documents = [
        {"item_id": doc.item_id, "title": doc.title, "text": doc.text}
        for doc in sample.context_docs
    ]
    encoded = json.dumps(documents, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    snapshot_hash = hashlib.sha256(encoded).hexdigest()
    source_dataset = str(sample.metadata.get("source_dataset") or sample.dataset)
    return {
        "evidence_hash": snapshot_hash,
        "source_version": f"{source_dataset}:sha256:{snapshot_hash}",
        "freshness_class": "static_benchmark_snapshot",
        # Protocol setting, not an oracle hint: it declares a caching policy and
        # carries no answer information. L1 routes a differently-worded question
        # to the patch branch (straight reuse requires an identical query_norm),
        # and _patch_allowed refuses every patch while no slot is declared — so
        # without this the L1 read path can be exercised but never serve.
        # Safe here because the certificate still gates on evidence_hash: two
        # genuinely different questions carry different context snapshots and
        # are rejected before risk scoring. Report it alongside the evidence
        # budget when quoting cache metrics.
        "patchable_slots": ["query", "concepts"],
    }


def classify_provider(models: list[str]) -> tuple[str, str, str]:
    for value in reversed(models):
        lowered = value.lower()
        if lowered.startswith("groq/"):
            return "groq", value.split("/", 1)[1], ""
        if "gemini" in lowered:
            return "gemini", value, "gemini"
        if "benchmark_bypass" in lowered or "extractive" in lowered:
            return "bypass", value, "bypass"
    return "", "", ""


def safe_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def estimate_tokens(text: str) -> int:
    return max(1, round(len(str(text).split()) * 1.3))


def token_usage_from_result(result: dict[str, Any], question: str) -> dict[str, Any]:
    usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
    prompt_tokens = safe_int(result.get("prompt_tokens") or usage.get("prompt_tokens"))
    completion_tokens = safe_int(result.get("completion_tokens") or usage.get("completion_tokens"))
    total_tokens = safe_int(result.get("total_tokens") or usage.get("total_tokens"))
    cached_tokens = safe_int(result.get("cached_tokens") or usage.get("cached_tokens"))
    if not prompt_tokens:
        prompt_tokens = estimate_tokens(question)
    if not completion_tokens:
        completion_tokens = estimate_tokens(str(result.get("tutor_response") or ""))
    if not total_tokens:
        total_tokens = prompt_tokens + completion_tokens
    effective_prompt_tokens = float(
        result.get("effective_prompt_tokens")
        or max(0.0, prompt_tokens - 0.5 * cached_tokens)
    )
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cached_tokens": cached_tokens,
        "effective_prompt_tokens": effective_prompt_tokens,
        "prompt_cache_token_rate": (cached_tokens / prompt_tokens) if prompt_tokens else 0.0,
        "prompt_discount_savings_rate": (
            (prompt_tokens - effective_prompt_tokens) / prompt_tokens
        ) if prompt_tokens else 0.0,
        "usage_source": str(result.get("usage_source") or ("provider" if usage else "estimated")),
    }
