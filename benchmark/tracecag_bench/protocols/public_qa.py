from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import fields
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

from ..catalog import ModeSpec
from ..config import BenchmarkConfig
from ..kg.preflight import run_kg_preflight
from ..metrics.cache import cache_metrics
from ..metrics.latency import latency_metrics
from ..metrics.retrieval import retrieval_metrics
from ..metrics.text import exact_match, normalize_answer, rouge_l, token_f1
from ..runtime.ai_service import AIServiceRuntime
from ..runtime.reset import reset_runtime_state
from ..schemas import PublicQASample, RunObservation
from ..reporting.figure_summary import bounded_mean, rate, scalar
from ..reporting.paired import paired_deltas
from ..reporting.three_axis import three_axis_table
from ..reporting.progress import marker_line, terminal_marker


# A run is abandoned once this share of samples has errored, so a dead provider
# costs minutes instead of a whole run that reports zeros.
_ABORT_ERROR_RATE = float(os.getenv("TRACECAG_BENCHMARK_ABORT_ERROR_RATE", "0.15"))
_ABORT_GRACE = int(os.getenv("TRACECAG_BENCHMARK_ABORT_GRACE", "20"))

# Samples in flight at once. The provider limit is per key -- 7 keys x 7,000
# input tokens/minute -- so one request per key is what the throttle is already
# sized for; running strictly sequentially spent 9,456s on 800 samples while
# using about an eighth of the available budget.
#
# Only safe where samples do not share state. Arms with a cache policy measure
# a cold pass followed by a warm one, which is an ordering, so those stay
# sequential. See `_sample_concurrency`.
def _sample_concurrency(mode: ModeSpec, repeats: int) -> int:
    requested = int(os.getenv("TRACECAG_BENCHMARK_CONCURRENCY", "7"))
    if mode.task != "qa":   # tutor arms set process-global flags: runtime/tutor.py refuses anything above 1
        return 1
    if requested <= 1 or repeats != 1 or mode.cache_policy != "off":
        return 1
    return requested


_RETRY_PAUSE_S = 5.0   # let the busy minute pass before asking again


class Checkpoint:
    """Answers already paid for, appended one line per answered question to $TRACECAG_CHECKPOINT.

    A run that reached the day's quota ceiling half way used to start again from the first question the next day,
    paying twice for what it had. Each row is keyed on everything that changes the answer, so a checkpoint written
    under another configuration is ignored rather than mixed in. Only arms without a cache: a warm pass depends on
    the order of the cold one, which a partial run cannot reproduce.
    """

    _FIELDS = {f.name for f in fields(RunObservation)}

    def __init__(self, path: str | os.PathLike | None) -> None:
        self.path = Path(path) if path else None
        self.rows: dict[tuple[str, str], RunObservation] = {}
        if not (self.path and self.path.exists()):
            return
        text = self.path.read_text()
        if text and not text.endswith("\n"):   # killed mid-write: keep the next append on its own line
            with self.path.open("a") as fh:
                fh.write("\n")
        for line in text.splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            obs = RunObservation(**{k: v for k, v in row.items() if k in self._FIELDS})
            obs.gold_answers = tuple(obs.gold_answers)
            self.rows[(row["checkpoint_key"], obs.sample_id)] = obs

    @staticmethod
    def key(mode: ModeSpec, config: BenchmarkConfig) -> str:
        blob = json.dumps({"mode": mode.name, "fields": mode.comparable_fields(), "controller": mode.controller_dict(),
                           "model": config.model, "evidence": config.evidence_mode, "policy": config.generation_policy},
                          sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def get(self, key: str, sample_id: str) -> RunObservation | None:
        return self.rows.get((key, sample_id)) if self.path else None

    def add(self, key: str, obs: RunObservation) -> None:
        if not self.path or obs.error or (key, obs.sample_id) in self.rows:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as fh:
            fh.write(json.dumps({**obs.as_dict(), "checkpoint_key": key}, default=str) + "\n")
        self.rows[(key, obs.sample_id)] = obs


async def _retry_unanswered(runtime, mode: ModeSpec, samples: list[PublicQASample], observations: list,
                            all_observations: list, config: BenchmarkConfig) -> None:
    """Ask once more, one at a time, the samples the provider never answered (a busy minute, not the model).

    Every arm gets the same second chance, so this changes no comparison; without it a silent request scores 0 and
    a run of 500 lost ~0.4% of its F1 to infrastructure. Only for arms without a cache: there a later re-ask would
    run against a warmed cache and change what is measured.
    """
    base = len(observations) - len(samples)
    for offset, sample in enumerate(samples):
        old = observations[base + offset]
        if not old.error or old.observed_provider:
            continue
        await asyncio.sleep(_RETRY_PAUSE_S)
        new = await runtime.run_public_qa(sample, mode, session_id=f"bench_{mode.name}_retry_{offset:05d}",
                                          generation_policy=config.generation_policy, evidence_mode=config.evidence_mode,
                                          is_warm=False)
        print(f"{time.strftime('%H:%M:%S')}  INFO     retry unanswered  mode={mode.name}  sample={sample.sample_id}  "
              f"{'answered' if not new.error else 'still unanswered'}", flush=True)
        if not new.error:
            observations[base + offset] = new
            all_observations[all_observations.index(old)] = new


async def run_public_qa_protocol(
    samples: list[PublicQASample],
    modes: list[ModeSpec],
    config: BenchmarkConfig,
    *,
    runtime: AIServiceRuntime | None = None,
) -> dict:
    runtime = runtime or AIServiceRuntime(dataset=(samples[0].dataset if samples else "musique"))
    all_observations: list[RunObservation] = []
    summaries = {}
    resets = []
    dataset = samples[0].dataset if samples else "public_qa"
    run_id = os.getenv("TRACECAG_RUN_ID", f"adhoc-{int(time.time())}")
    stage_id = os.getenv("TRACECAG_STAGE_ID", "full")
    suite_id = os.getenv("TRACECAG_SUITE_ID", dataset)
    progress_started = time.monotonic()
    completed_count = 0
    target_count = len(samples) * sum(config.cache_repeats if mode.cache_policy != "off" else 1 for mode in modes)
    print(f"{time.strftime('%H:%M:%S')}  INFO     run start  dataset={dataset}  n={len(samples)}", flush=True)
    checkpoint = Checkpoint(os.getenv("TRACECAG_CHECKPOINT"))
    for mode in modes:
        mode_started = time.monotonic()
        resets.append({"scope": "mode", "mode": mode.name, "cleared": reset_runtime_state()})
        observations: list[RunObservation] = []
        repeats = config.cache_repeats if mode.cache_policy != "off" else 1
        concurrency = _sample_concurrency(mode, repeats)
        ckpt_key = Checkpoint.key(mode, config) if mode.cache_policy == "off" else None
        if ckpt_key:
            kept = sum(checkpoint.get(ckpt_key, s.sample_id) is not None for s in samples)
            if kept:
                print(f"{time.strftime('%H:%M:%S')}  INFO     checkpoint  mode={mode.name}  restored={kept}/{len(samples)}", flush=True)
        for repeat in range(repeats):
            gate = asyncio.Semaphore(concurrency)

            async def run_one(index: int, sample: PublicQASample):
                if ckpt_key and (saved := checkpoint.get(ckpt_key, sample.sample_id)) is not None:
                    return saved
                async with gate:
                    return await runtime.run_public_qa(
                        sample, mode,
                        session_id=f"bench_{mode.name}_{index:05d}",
                        generation_policy=config.generation_policy,
                        evidence_mode=config.evidence_mode,
                        is_warm=repeat > 0,
                    )

            pending = [
                asyncio.create_task(run_one(index, sample))
                for index, sample in enumerate(samples)
            ]
            # Results are collected in submission order, not completion order,
            # so the summaries and the report do not depend on which request
            # the provider answered first.
            for index, (sample, task) in enumerate(zip(samples, pending)):
                item = await task
                observations.append(item)
                all_observations.append(item)
                completed_count += 1
                if ckpt_key:
                    checkpoint.add(ckpt_key, item)

                # Abort rather than report zeros. A run where the provider
                # stopped answering produced 773 errors out of 800 and printed
                # "EM=0.0% F1=0.0%" with Validation: FAIL -- a number-shaped
                # output that cost a full run to produce and means nothing. The
                # grace period lets a couple of transient failures pass.
                errors_so_far = sum(bool(o.error) for o in all_observations)
                if completed_count >= _ABORT_GRACE and (errors_so_far / completed_count) > _ABORT_ERROR_RATE:
                    for task in pending:
                        task.cancel()
                    raise RuntimeError(
                        f"aborting: {errors_so_far}/{completed_count} samples errored "
                        f"(>{_ABORT_ERROR_RATE:.0%}). Last error: "
                        f"{next((o.error for o in reversed(all_observations) if o.error), 'n/a')}"
                    )
                progress_sample_id = f"{mode.name}:{repeat}:{sample.sample_id}"
                print(marker_line(terminal_marker(
                    run_id=run_id, stage_id=stage_id, suite_id=suite_id,
                    sample_id=progress_sample_id, completed_count=completed_count,
                    target_count=target_count,
                    elapsed_seconds=time.monotonic() - progress_started,
                )), flush=True)
                quality = (
                    f"EM={exact_match(item.answer, item.gold_answers):.2f}  "
                    f"F1={token_f1(item.answer, item.gold_answers):.2f}"
                    if not item.is_warm else "EM=n/a  F1=n/a"
                )
                print(
                    f"{time.strftime('%H:%M:%S')}  DEBUG    sample[{index}]  mode={mode.name}  "
                    f"phase={'warm_cache' if item.is_warm else 'cold_quality'}  {quality}  "
                    f"cache={item.cache_decision}  lat={int(item.latency_ms)}ms  "
                    f"pt={item.prompt_tokens}  ct={item.completion_tokens}  tok={item.total_tokens}  "
                    f"cached={item.cached_tokens}  usage={item.usage_source or 'estimated'}  "
                    f"provider={item.observed_provider or 'n/a'}  model={item.observed_model or 'n/a'}",
                    flush=True,
                )
            if mode.cache_policy == "off":
                await _retry_unanswered(runtime, mode, samples, observations, all_observations, config)
                for item in observations:
                    checkpoint.add(ckpt_key, item)
        summaries[mode.name] = summarize_public_qa(samples, observations)
        print(
            f"{time.strftime('%H:%M:%S')}  INFO     mode done  {mode.name}  "
            f"n={len(observations)}  elapsed={time.monotonic() - mode_started:.1f}s",
            flush=True,
        )
    titles = [title for sample in samples for title in sample.supporting_titles]
    from ..catalog import fairness_report

    fairness = fairness_report(modes)
    rows = [item.as_dict() for item in all_observations]
    concurrency = {m.name: _sample_concurrency(m, config.cache_repeats if m.cache_policy != "off" else 1) for m in modes}

    return {
        "protocol": "public_qa",
        "run_id": run_id,
        # What varied between the arms, so a reader can check attribution
        # rather than assume it.
        "fairness": fairness,
        "stage_id": stage_id,
        "suite_id": suite_id,
        "evidence_mode": config.evidence_mode,
        # Shared across every arm, so it is a property of the run, not of an
        # arm -- but it moves all-support@5 by +0.085, so a run is not
        # comparable with another that had it set differently.
        "retrieval_config": _retrieval_config(config),
        "sample_concurrency": concurrency,
        # Cost, speed and accuracy side by side (CLAUDE.md section 0); see reporting/three_axis.py.
        "three_axis": three_axis_table(rows, fairness, concurrency),
        "summaries": summaries,
        "observations": rows,
        "kg_preflight": run_kg_preflight(titles),
        "resets": resets,
        "figure_metrics": {
            "methods": [public_qa_figure_method(mode, summaries[mode.name]) for mode in modes],
            "paired_deltas": paired_deltas(rows, fairness),
        },
    }


def _retrieval_config(config) -> dict:
    """The shared retriever's settings, read off the live instance if built."""
    if config.evidence_mode != "corpus":
        return {"mode": config.evidence_mode}
    from ..corpus import RERANK_DEPTH, RERANK_MODEL, _CACHE

    retriever = next(iter(_CACHE.values()), None)
    if retriever is None:
        return {"mode": "corpus", "built": False}
    return {
        "mode": "corpus",
        "corpus_version": retriever.version,
        "passages": len(retriever.passages),
        "dense": retriever.dense_enabled,
        "rerank": retriever.rerank_enabled,
        "rerank_model": RERANK_MODEL if retriever.rerank_enabled else None,
        "rerank_depth": RERANK_DEPTH if retriever.rerank_enabled else None,
    }


_BOOLEAN_GOLD = {"yes", "no", "true", "false"}


def _answer_kind_split(observations: list[RunObservation]) -> dict:
    """EM/F1 split by answer kind.

    Guessing a yes/no question already scores 0.5, so a single pooled EM moves
    with the boolean share of the split rather than with the system. Measured
    here: HotpotQA 16% boolean at EM 0.800 against 0.444 extractive, and
    query_clusters 25% boolean at EM 1.000 against 0.458 — the pooled number
    overstated extractive ability by up to 14 points.
    """
    boolean, extractive = [], []
    for item in observations:
        target = boolean if any(normalize_answer(gold) in _BOOLEAN_GOLD for gold in item.gold_answers) else extractive
        target.append(item)

    def mean(subset: list[RunObservation], metric) -> float | None:
        return statistics.mean([metric(o.answer, o.gold_answers) for o in subset]) if subset else None

    return {
        "n_boolean": len(boolean),
        "n_extractive": len(extractive),
        "exact_match_boolean": mean(boolean, exact_match),
        "exact_match_extractive": mean(extractive, exact_match),
        "token_f1_extractive": mean(extractive, token_f1),
    }


def summarize_public_qa(samples: list[PublicQASample], observations: list[RunObservation]) -> dict:
    sample_map = {sample.sample_id: sample for sample in samples}
    cold = [item for item in observations if not item.is_warm]
    quality_observations = cold or observations
    em_values = [exact_match(item.answer, item.gold_answers) for item in quality_observations]
    f1_values = [token_f1(item.answer, item.gold_answers) for item in quality_observations]
    rouge_values = [rouge_l(item.answer, item.gold_answers) for item in quality_observations]
    retrieval = [
        retrieval_metrics(
            item.retrieval_trace,
            sample_map[item.sample_id].supporting_titles,
            gold_answers=item.gold_answers,
        )
        for item in quality_observations if item.sample_id in sample_map
    ]
    # Union of keys, averaged over the rows that carry each one.
    # answer_in_context_at_k is only emitted when a sample has gold answers, so
    # indexing every row by the first row's keys raised KeyError as soon as one
    # sample lacked them — after the whole run's LLM calls were already spent.
    retrieval_summary = {
        key: statistics.mean([row[key] for row in retrieval if key in row])
        for key in {key for row in retrieval for key in row}
    }
    return {
        "n_total": len(quality_observations),
        "n_observations": len(observations),
        "quality_scope": "cold_only" if any(item.is_warm for item in observations) else "all",
        "exact_match": statistics.mean(em_values) if em_values else 0.0,
        "token_f1": statistics.mean(f1_values) if f1_values else 0.0,
        # Identical to token_f1 on every observation measured so far (0 of 160
        # disagreements): for a short span answer the LCS equals the bag-of-words
        # overlap. Kept for schema continuity, not read as a separate signal.
        "rouge_l": statistics.mean(rouge_values) if rouge_values else 0.0,
        **_answer_kind_split(quality_observations),
        "retrieval": retrieval_summary,
        "cache": cache_metrics(observations),
        "latency": latency_metrics(observations),
        "provider": provider_summary(observations),
        "tokens": token_summary(quality_observations),
        "ircot": ircot_summary(quality_observations),
        "errors": sum(bool(item.error) for item in observations),
    }


def ircot_summary(observations: list[RunObservation]) -> dict:
    metas = [
        item.retrieval_meta.get("ircot")
        for item in observations
        if isinstance(item.retrieval_meta.get("ircot"), dict)
    ]
    evaluated = [meta for meta in metas if bool(meta.get("evaluated"))]
    selected = [meta for meta in evaluated if bool(meta.get("selected"))]
    reason_counts = Counter(str(meta.get("reason") or "unknown") for meta in evaluated)
    contracts = [
        meta.get("contract")
        for meta in selected
        if isinstance(meta.get("contract"), dict)
    ]
    reason_latencies = [
        float(meta.get("reason_latency_ms") or 0.0)
        for meta in selected
        if meta.get("reason_latency_ms") is not None
    ]

    contract_passes = sum(bool(contract.get("passes")) for contract in contracts)
    return {
        "evaluated": len(evaluated),
        "selected": len(selected),
        "selection_rate": (len(selected) / len(evaluated)) if evaluated else 0.0,
        "reason_counts": dict(sorted(reason_counts.items())),
        "contract_pass_rate": (contract_passes / len(contracts)) if contracts else 0.0,
        "avg_reason_latency_ms": statistics.mean(reason_latencies) if reason_latencies else 0.0,
    }


def provider_summary(observations: list[RunObservation]) -> dict:
    models = sorted({item.observed_model for item in observations if item.observed_model})
    return {
        "observed_providers": sorted({item.observed_provider for item in observations if item.observed_provider}),
        "observed_models": models,
        # A comparison is attributable only if every arm read with the same
        # model. Silent substitution used to be possible: the benchmark reader
        # had an Ollama branch, so one sample could be answered by a 1.7B model
        # while its neighbours used a 27B one. That branch is gone; this
        # reports the property instead of assuming it.
        "reader_uniform": len(models) <= 1,
        "fallback_rate": sum(bool(item.fallback_provider) for item in observations) / len(observations) if observations else 0.0,
    }


def token_summary(observations: list[RunObservation]) -> dict:
    prompt_tokens = sum(item.prompt_tokens for item in observations)
    cached_tokens = sum(item.cached_tokens for item in observations)
    effective_prompt_tokens = sum(item.effective_prompt_tokens for item in observations)
    return {
        "prompt_tokens_total": prompt_tokens,
        "completion_tokens_total": sum(item.completion_tokens for item in observations),
        "total_tokens_total": sum(item.total_tokens for item in observations),
        "cached_tokens_total": cached_tokens,
        "effective_prompt_tokens_total": round(effective_prompt_tokens, 2),
        "prompt_cache_token_rate": (cached_tokens / prompt_tokens) if prompt_tokens else 0.0,
        "prompt_discount_savings_rate": (
            (prompt_tokens - effective_prompt_tokens) / prompt_tokens
        ) if prompt_tokens else 0.0,
        "usage_sources": sorted({item.usage_source for item in observations if item.usage_source}),
    }


def public_qa_figure_method(mode: ModeSpec, summary: dict) -> dict:
    n = int(summary["n_total"])
    em_numerator = int(round(float(summary["exact_match"]) * n))
    retrieval = summary["retrieval"]
    latency = summary["latency"]
    tokens = summary["tokens"]
    pending_rate = rate(availability="pending", ci_method=None)
    if n:
        exact = rate(
            numerator=em_numerator, denominator=n, ci_low=None, ci_high=None,
            ci_method=None,
        )
        f1 = bounded_mean(estimate=float(summary["token_f1"]), n=n)
        recall5 = bounded_mean(estimate=float(retrieval["recall_at_5"]), n=n)
    else:
        exact, f1, recall5 = pending_rate, bounded_mean(availability="pending"), bounded_mean(availability="pending")
    divisor = n or 1
    return {
        "method_id": mode.name,
        "label": mode.label,
        "quality": {"exact_match": exact, "f1": f1, "recall_at_5": recall5},
        "latency": {
            "p95_wall_clock_ms": scalar(float(latency["cold_p95_ms"]), unit="ms") if n else scalar(unit="ms", availability="pending")
        },
        "tokens": {
            "effective_prompt_per_sample": scalar(float(tokens["effective_prompt_tokens_total"]) / divisor, unit="tokens/sample") if n else scalar(unit="tokens/sample", availability="pending"),
            "saved_prompt_per_sample": scalar(max(0.0, float(tokens["prompt_tokens_total"] - tokens["effective_prompt_tokens_total"])) / divisor, unit="tokens/sample") if n else scalar(unit="tokens/sample", availability="pending"),
            "completion_per_sample": scalar(float(tokens["completion_tokens_total"]) / divisor, unit="tokens/sample") if n else scalar(unit="tokens/sample", availability="pending"),
        },
    }
