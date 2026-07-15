from __future__ import annotations

from collections import Counter
import os
import statistics
import time

from ..catalog import ModeSpec
from ..config import BenchmarkConfig
from ..kg.preflight import run_kg_preflight
from ..metrics.cache import cache_metrics
from ..metrics.latency import latency_metrics
from ..metrics.retrieval import retrieval_metrics
from ..metrics.text import exact_match, rouge_l, token_f1
from ..runtime.ai_service import AIServiceRuntime
from ..runtime.reset import reset_runtime_state
from ..schemas import PublicQASample, RunObservation
from ..reporting.figure_summary import bounded_mean, rate, scalar
from ..reporting.progress import marker_line, terminal_marker


async def run_public_qa_protocol(
    samples: list[PublicQASample],
    modes: list[ModeSpec],
    config: BenchmarkConfig,
    *,
    runtime: AIServiceRuntime | None = None,
) -> dict:
    runtime = runtime or AIServiceRuntime()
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
    for mode in modes:
        mode_started = time.monotonic()
        resets.append({"scope": "mode", "mode": mode.name, "cleared": reset_runtime_state()})
        observations: list[RunObservation] = []
        repeats = config.cache_repeats if mode.cache_policy != "off" else 1
        for repeat in range(repeats):
            for index, sample in enumerate(samples):
                item = await runtime.run_public_qa(
                    sample, mode,
                    session_id=f"bench_{mode.name}_{index:05d}",
                    generation_policy=config.generation_policy,
                    evidence_mode=config.evidence_mode,
                    is_warm=repeat > 0,
                )
                observations.append(item)
                all_observations.append(item)
                completed_count += 1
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
        summaries[mode.name] = summarize_public_qa(samples, observations)
        print(
            f"{time.strftime('%H:%M:%S')}  INFO     mode done  {mode.name}  "
            f"n={len(observations)}  elapsed={time.monotonic() - mode_started:.1f}s",
            flush=True,
        )
    titles = [title for sample in samples for title in sample.supporting_titles]
    return {
        "protocol": "public_qa",
        "run_id": run_id,
        "stage_id": stage_id,
        "suite_id": suite_id,
        "evidence_mode": config.evidence_mode,
        "summaries": summaries,
        "observations": [item.as_dict() for item in all_observations],
        "kg_preflight": run_kg_preflight(titles),
        "resets": resets,
        "figure_metrics": {
            "methods": [public_qa_figure_method(mode, summaries[mode.name]) for mode in modes],
            "paired_deltas": [],
        },
    }


def summarize_public_qa(samples: list[PublicQASample], observations: list[RunObservation]) -> dict:
    sample_map = {sample.sample_id: sample for sample in samples}
    cold = [item for item in observations if not item.is_warm]
    quality_observations = cold or observations
    em_values = [exact_match(item.answer, item.gold_answers) for item in quality_observations]
    f1_values = [token_f1(item.answer, item.gold_answers) for item in quality_observations]
    rouge_values = [rouge_l(item.answer, item.gold_answers) for item in quality_observations]
    retrieval = [
        retrieval_metrics(item.retrieval_trace, sample_map[item.sample_id].supporting_titles)
        for item in quality_observations if item.sample_id in sample_map
    ]
    retrieval_summary = {
        key: statistics.mean(row[key] for row in retrieval) if retrieval else 0.0
        for key in ("recall_at_1", "recall_at_3", "recall_at_5", "precision_at_5", "mrr_at_5", "ndcg_at_5")
    }
    return {
        "n_total": len(quality_observations),
        "n_observations": len(observations),
        "quality_scope": "cold_only" if any(item.is_warm for item in observations) else "all",
        "exact_match": statistics.mean(em_values) if em_values else 0.0,
        "token_f1": statistics.mean(f1_values) if f1_values else 0.0,
        "rouge_l": statistics.mean(rouge_values) if rouge_values else 0.0,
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
    return {
        "observed_providers": sorted({item.observed_provider for item in observations if item.observed_provider}),
        "observed_models": sorted({item.observed_model for item in observations if item.observed_model}),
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
