"""Tutor arms over W&I+LOCNESS sentences; protocol: docs/TRACE_CAG.md 5.7.3 and 5.7.6.

Arms run strictly one after another (they flip process-global flags), each over the same sentences in the registered
order. A sentence is diagnosed once, by whichever arm reaches it first, and every other arm replays that diagnosis.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from typing import Any, Mapping, Sequence

from ..catalog import ModeSpec, fairness_report
from ..config import BenchmarkConfig
from ..datasets.wi_locness import verify_frozen_files
from ..kg.preflight import run_kg_preflight
from ..metrics.tutor import load_markers
from ..reporting.paired import paired_metric_deltas
from ..reporting.progress import marker_line, terminal_marker
from ..reporting.three_axis import three_axis_table
from ..reporting.tutor import prompt_diff_rates, summarize_arm, tutor_scorers, verdicts
from ..runtime.ai_service import AIServiceRuntime
from ..runtime.reset import reset_runtime_state
from ..runtime.tutor import (
    PINS, READER, DiagnosisStore, frozen_sha256, startup_assertions, tutor_arm, tutor_concurrency, tutor_patches,
)
from ..schemas import RunObservation
from .public_qa import _ABORT_ERROR_RATE, _ABORT_GRACE, Checkpoint

RETRY_PAUSE_S = 5.0
AA_N = 30
TOP_UP_TARGET, TOP_UP_MAX = 500, 525
PROMPT_SOURCES = ["api/services/trace_cag/generate.py", "api/services/trace_cag/nodes_v2.py"]
# 5.7.6, as a report field so a number is never read without the ways it differs from the product.
DEVIATIONS = {
    "temperature": {"product": 0.7, "benchmark": 0},
    "diagnosis": "asked once per sentence, replayed to every arm",
    "l2": "stub returning no evidence, identical in every arm",
    "vector_budget_ms": {"product": 80, "benchmark": 5000},
    "gemini": "no key: a Groq failure is an error row",
    "native_hint": "no gateway: the fixed native_fallback string",
    "conversation": "one turn, cache_policy=off, no name, no goal, caches reset between arms",
    "learned_ranker": "off", "jit_minigraph": "off", "graph_analytics": "pinned on",
    "execution": "arms strictly sequential, flags set per arm",
}


def pins_in_effect() -> dict[str, str]:
    return {k: os.environ[k] for k in (*PINS, "KUZU_DB_PATH") if k in os.environ}


def checkpoint_key(mode: ModeSpec, config: BenchmarkConfig, context: Mapping[str, Any]) -> str:
    """Everything that changes a tutor answer: the arm's fields, the reader, the pins, the graph and the frozen files."""
    blob = json.dumps({"mode": mode.name, "fields": mode.comparable_fields(), "model": config.model, "policy": config.generation_policy,
                       "context": context}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _identical(a: Sequence[Mapping[str, Any]], b: Sequence[Mapping[str, Any]], pick) -> float | None:
    by_id = {o["sample_id"]: pick(o) for o in a if not o.get("error")}
    pairs = [(by_id[o["sample_id"]], pick(o)) for o in b if not o.get("error") and o["sample_id"] in by_id]
    return sum(x == y for x, y in pairs) / len(pairs) if pairs else None


async def _ask(runtime, row, mode, config, markers, session_id) -> RunObservation:
    return await runtime.run_tutor(row, mode, session_id=session_id, generation_policy=config.generation_policy, reader=config.model, markers=markers)


async def _arm_pass(runtime, rows, mode, config, markers, store, checkpoint, ckpt_key, counters) -> list[RunObservation]:
    observations: list[RunObservation] = []
    for index, row in enumerate(rows):
        saved = checkpoint.get(ckpt_key, row["id"])
        obs = saved or await _ask(runtime, row, mode, config, markers, f"bench_{mode.name}_{index:05d}")
        observations.append(obs)
        counters["done"] += 1
        if not saved and not obs.error:
            checkpoint.add(ckpt_key, obs)
        errors = sum(bool(o.error) for o in observations)
        if len(observations) >= _ABORT_GRACE and errors / len(observations) > _ABORT_ERROR_RATE:
            raise RuntimeError(f"aborting {mode.name}: {errors}/{len(observations)} turns are error rows (> {_ABORT_ERROR_RATE:.0%}). Last: {obs.error or 'n/a'}")
        print(marker_line(terminal_marker(
            run_id=counters["run_id"], stage_id=counters["stage_id"], suite_id=counters["suite_id"], sample_id=f"{mode.name}:0:{row['id']}",
            completed_count=counters["done"], target_count=counters["target"], elapsed_seconds=time.monotonic() - counters["started"])), flush=True)
    # One re-ask of each error row, one at a time. A diagnosis that fell back is asked afresh once; one replayed from an
    # earlier arm's fallback is not (it would fail the same way, and every arm must see the same diagnosis).
    for index, row in enumerate(rows):
        old = observations[index]
        diag = (old.retrieval_meta or {}).get("diagnosis") or {}
        if not old.error or (diag.get("fell_back") and diag.get("source") == "replayed"):
            continue
        store.forget_failed(row["id"])
        await asyncio.sleep(RETRY_PAUSE_S)
        new = await _ask(runtime, row, mode, config, markers, f"bench_{mode.name}_retry_{index:05d}")
        print(f"{time.strftime('%H:%M:%S')}  INFO     retry error row  mode={mode.name}  sample={row['id']}  {'answered' if not new.error else 'still an error row'}", flush=True)
        new.retrieval_meta = {**new.retrieval_meta, "retried_error": old.error, "retried_usage": (old.retrieval_meta or {}).get("llm_usage")}
        observations[index] = new
        if not new.error:
            checkpoint.add(ckpt_key, new)
    return observations


def valid_pairs(observations: Sequence[RunObservation], fairness: Mapping[str, Any], modes: Sequence[ModeSpec]) -> int:
    """Sentences answered cleanly by both arms of the fewest-paired comparison (a lone arm: its own clean rows)."""
    clean: dict[str, set[str]] = {m.name: set() for m in modes}
    for o in observations:
        if not o.error:
            clean[o.mode].add(o.sample_id)
    pairs = [(c["from"], c["to"]) for c in fairness.get("comparisons", []) if c["from"] in clean and c["to"] in clean]
    return min((len(clean[a] & clean[b]) for a, b in pairs), default=min(len(v) for v in clean.values()))


async def run_tutor_protocol(
    rows: list[dict], modes: list[ModeSpec], config: BenchmarkConfig, *, runtime: AIServiceRuntime | None = None,
    store: DiagnosisStore | None = None, aa_repeat: bool = False, kg_snapshot: Mapping[str, Any] | None = None,
    dry_run: bool = False, dataset: str = "wi_locness_errors", n: int | None = None, top_up: bool = False,
    valid_target: int = TOP_UP_TARGET, max_rows: int = TOP_UP_MAX,
) -> dict:
    """`rows` is everything that may be used, `n` how many to start with. With `top_up`, short of `valid_target` clean pairs the
    next sentences in list order go through every arm, up to `max_rows` (5.7.3); only provider errors can trigger it, never scores."""
    tutor_concurrency()
    if dataset in ("wi_locness_clean", "wi_locness_dev_clean") and not {m.name for m in modes} <= {"tutor_kg_off", "tutor_kg_on"}:
        raise RuntimeError("5.7.3: the clean sentences are run on tutor_kg_off and tutor_kg_on only")
    all_rows, rows = rows, rows[:n] if n else rows
    verify_frozen_files()
    markers = load_markers()
    if config.model != READER:
        raise RuntimeError(f"the tutor reader is {READER}, not {config.model}")
    assertions = startup_assertions()
    runtime = runtime or AIServiceRuntime(dataset="musique")
    store = store or DiagnosisStore(os.getenv("TRACECAG_DIAG_STORE"), READER)
    pins, frozen = pins_in_effect(), frozen_sha256()
    context = {"pins": pins, "frozen": frozen, "snapshot": (kg_snapshot or {}).get("expected_sha256"), "dataset": dataset, "density": 1.0, "dry_run": dry_run}
    run_id = os.getenv("TRACECAG_RUN_ID", f"adhoc-{int(time.time())}")
    counters = {"done": 0, "target": len(rows) * len(modes), "started": time.monotonic(), "run_id": run_id,
                "stage_id": os.getenv("TRACECAG_STAGE_ID", "full"), "suite_id": os.getenv("TRACECAG_SUITE_ID", dataset)}
    checkpoint = Checkpoint(None if dry_run else os.getenv("TRACECAG_CHECKPOINT"))
    print(f"{time.strftime('%H:%M:%S')}  INFO     run start  dataset={dataset}  n={len(rows)}  arms={[m.name for m in modes]}  dry_run={dry_run}", flush=True)

    all_obs: list[RunObservation] = []
    resets: list[dict] = []
    aa: dict[str, Any] = {}
    # The vector stage builds its concept-embedding cache on first use (minutes on CPU) against a 5 s budget: without this the
    # first sentences of the first graph arm would run with no vector evidence and every later one with it.
    warm_started = time.monotonic()
    if any(m.kg_enabled for m in modes):
        import api.services.trace_cag.retrieve as retrieve

        print(f"{time.strftime('%H:%M:%S')}  INFO     warming the retrieval service", flush=True)
        await retrieve._get_retrieval_v3()
    warm_up_s = round(time.monotonic() - warm_started, 1)
    fairness = fairness_report(modes)
    used = len(rows)
    top_ups: list[dict[str, int]] = []

    async def run_batch(batch: list[dict]) -> None:
        for mode in modes:
            started = time.monotonic()
            with tutor_arm(mode):
                resets.append({"scope": "mode", "mode": mode.name, "cleared": reset_runtime_state()})
                key = checkpoint_key(mode, config, context)
                kept = sum(checkpoint.get(key, r["id"]) is not None for r in batch)
                if kept:
                    print(f"{time.strftime('%H:%M:%S')}  INFO     checkpoint  mode={mode.name}  restored={kept}/{len(batch)}", flush=True)
                obs = await _arm_pass(runtime, batch, mode, config, markers, store, checkpoint, key, counters)
            all_obs.extend(obs)
            print(f"{time.strftime('%H:%M:%S')}  INFO     mode done  {mode.name}  n={len(obs)}  errors={sum(bool(o.error) for o in obs)}  elapsed={time.monotonic() - started:.1f}s", flush=True)

    with tutor_patches(store):
        await run_batch(rows)
        while top_up and used < min(max_rows, len(all_rows)):
            deficit = valid_target - valid_pairs(all_obs, fairness, modes)
            if deficit <= 0:
                break
            take = min(deficit, max_rows - used, len(all_rows) - used)
            top_ups.append({"from_row": used, "rows": take, "valid_pairs_before": valid_target - deficit})
            counters["target"] += take * len(modes)
            await run_batch(all_rows[used:used + take])
            used += take
        if aa_repeat:
            mode = next((m for m in modes if m.name == "tutor_kg_on"), modes[0])
            first = [o.as_dict() for o in all_obs if o.mode == mode.name][:AA_N]
            with tutor_arm(mode):
                again = [(await _ask(runtime, r, mode, config, markers, f"bench_{mode.name}_aa_{i:05d}")).as_dict() for i, r in enumerate(rows[:AA_N])]
            aa = {"mode": mode.name, "n": len(again), "errors": sum(bool(o["error"]) for o in again),
                  "identical_response_rate": _identical(first, again, lambda o: o["answer"]),
                  "identical_prompt_rate": _identical(first, again, lambda o: ((o["retrieval_meta"] or {}).get("tutor_call") or {}).get("system_sha256"))}

    rows_d = [o.as_dict() for o in all_obs]
    by_mode: dict[str, list[dict]] = {m.name: [] for m in modes}
    for o in rows_d:
        by_mode[o["mode"]].append(o)
    concurrency = {m.name: 1 for m in modes}
    scorers = tutor_scorers()
    paired = paired_metric_deltas(rows_d, fairness, scorers)
    import api.services.trace_cag.retrieve as retrieve

    embedder = getattr(getattr(retrieve._retrieval_v3_instance, "embedder", None), "_fallback_mode", None)
    return {
        "protocol": "tutor", "run_id": run_id, "stage_id": counters["stage_id"], "suite_id": counters["suite_id"],
        "evidence_mode": "tutor", "fairness": fairness, "sample_concurrency": concurrency,
        "three_axis": three_axis_table(rows_d, fairness, concurrency, scorers=scorers),
        "summaries": {name: summarize_arm(rs) for name, rs in by_mode.items()},
        "paired_metrics": paired, "verdicts": verdicts(paired), "prompt_diff": prompt_diff_rates(rows_d, fairness),
        "observations": rows_d, "kg_preflight": run_kg_preflight([]), "resets": resets, "prompt_sources": PROMPT_SOURCES,
        "tutor": {"pins": pins, "assertions": assertions, "frozen_sha256": frozen, "kg_snapshot": dict(kg_snapshot or {}),
                  "deviations": DEVIATIONS, "dry_run": dry_run, "dataset": dataset, "n_sentences": used, "top_up": {"enabled": top_up, "target": valid_target, "max_rows": max_rows, "batches": top_ups,
                                                    "valid_pairs": valid_pairs(all_obs, fairness, modes)}, "aa_repeat": aa,
                  "embedder_hash_fallback": embedder, "diagnosis_store": {"entries": len(store.entries), "failed_this_run": len(store.failed)},
                  "learner_density": 1.0, "warm_up_s": warm_up_s},
        "figure_metrics": {"methods": [{"method_id": m.name, "label": m.label} for m in modes], "paired_deltas": []},
    }
