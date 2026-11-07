"""Diagnosis-only unit of the error -> concept bridge; protocol: docs/TRACE_CAG.md 5.7.8 ("kg-diag-bridge-dev").

Only the real `diagnose_node` is called, once per sentence and prompt variant, strictly one arm after another. The store holds the
raw diagnosis under (sentence, reader, sha256 of the rendered prompt); the four arms differ in prompt or mapper only, and a
mapper arm on the same prompt replays the diagnosis of the arm that asked (cost 0 for it). Root causes are never read from the
stored result: every arm recomputes them from the stored errors.
"""
from __future__ import annotations

import asyncio
import contextlib
import os
import time
from typing import Any, Iterator, Mapping, Sequence

from ..catalog import ModeSpec, fairness_report
from ..config import BenchmarkConfig
from ..datasets.wi_locness import verify_frozen_files
from ..kg.preflight import run_kg_preflight
from ..metrics import diag_bridge as dm
from ..reporting.diag_bridge import evaluate_gate, summarize_arm
from ..reporting.progress import marker_line, terminal_marker
from ..reporting.three_axis import three_axis_table
from ..runtime.ai_service import classify_provider
from ..runtime.tutor import (
    READER, DiagnosisIntegrityError, DiagnosisStore, TutorStartupError, _ROW_DIAG, diagnosis_patches, diagnosis_prompt_sha256, frozen_sha256,
    startup_assertions, tutor_concurrency,
)
from ..schemas import RunObservation
from .public_qa import _ABORT_ERROR_RATE, _ABORT_GRACE
from .tutor import pins_in_effect

RETRY_PAUSE_S = 5.0
N_ERRORS, N_CLEAN, TOP_UP_TARGET, TOP_UP_MAX = 500, 200, 500, 525
STORE_MODES = ("fresh", "resume", "replay_only")
PROMPT_SOURCES = ["api/services/trace_cag/nodes_v2.py"]
# A pass that made no provider call still has a measured cost: zero. `shared_diagnosis` says whose diagnosis it replayed.
ZERO_USAGE = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cached_tokens": 0, "http_ms": 0, "wall_ms": 0, "by_role": {}, "source": "provider"}
DEVIATIONS = {
    "temperature": {"product": 0.0, "benchmark": 0.0},
    "unit": "diagnose_node alone: no retrieval, no tutor reply, no graph; ask_clarify cannot trigger (confidence < 0.5 is recorded as would_clarify, never excluded)",
    "diagnosis": "asked once per (sentence, prompt); mapper arms on the same prompt replay it and cost 0",
    "gemini": "no key: a Groq failure is an error row",
    "execution": "arms strictly sequential, settings flag set per arm",
}


def diag_row_problems(*, exc_text: str, models: Sequence[str], diag: Mapping[str, Any], entries: Sequence[Mapping[str, Any]], reader: str) -> list[str]:
    """Why a finished diagnosis is not usable evidence (5.7.8 error rows). Cost is never estimated: no ledger entry, no row."""
    problems = []
    if exc_text:
        problems.append(f"error: {exc_text}")
    if not models or models[-1] != f"groq/{reader}":
        problems.append(f"answered by {models[-1] if models else 'nothing'}, not groq/{reader}")
    if diag.get("fell_back"):
        problems.append("diagnosis fell back to rules")
        return problems
    if diag.get("source") is None:
        problems.append("diagnosis never ran")
        return problems
    want = "diagnose" if diag["source"] == "fresh" else "replayed_diagnose"
    roles = sorted(u["role"] for u in entries)
    if roles != [want]:
        problems.append(f"ledger roles {roles}, expected [{want!r}]")
    elif not entries[0].get("total_tokens"):
        problems.append("the provider response carried no usage")
    return problems


def root_causes(mode: ModeSpec, errors: Sequence[Mapping[str, Any]], linker: dm.TfidfLinker | None) -> list[str]:
    from api.services.trace_cag.nodes_v2 import root_causes_for

    if mode.root_cause_mapper == "shipped":
        rc = root_causes_for(errors, "off")
    elif mode.root_cause_mapper == "label_map":
        rc = root_causes_for(errors, "closed" if mode.diagnosis_prompt == "closed" else "map")
    elif mode.root_cause_mapper == "linker":
        if linker is None:
            raise TutorStartupError("the linker arm needs concept documents")
        rc = linker.root_causes(errors)
    else:
        raise ValueError(f"unknown root_cause_mapper {mode.root_cause_mapper!r}")
    return dm.dedupe(rc)


@contextlib.contextmanager
def prompt_setting(mode: ModeSpec) -> Iterator[None]:
    """`closed` is the only value that changes the prompt; the others differ only in how the node maps, which is recomputed here."""
    from api.core.config import settings

    saved = settings.KG_DIAGNOSIS_BRIDGE
    settings.KG_DIAGNOSIS_BRIDGE = "closed" if mode.diagnosis_prompt == "closed" else "map"
    try:
        yield
    finally:
        settings.KG_DIAGNOSIS_BRIDGE = saved


async def _attempt(row: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], str]:
    from api.services.trace_cag import nodes_v2
    from api.services.trace_cag.benchmark.qa_generation import usage_ledger

    diag: dict[str, Any] = {}
    token = _ROW_DIAG.set(diag)
    result: dict[str, Any] = {}
    exc_text = ""
    state = {"user_input": row["text"], "learner_profile": {"level": str(row["simulated_level"])}, "conversation_history": [],
             "benchmark_task": None, "diagnosis_policy": "auto", "benchmark_metadata": {"sentence_id": row["id"], "source_id": row["id"]}}
    try:
        with usage_ledger() as entries:
            try:
                result = await nodes_v2.diagnose_node(state)   # the patched attribute: the real node behind the store
            except DiagnosisIntegrityError:   # a missing stored diagnosis is a broken run, never an error row
                raise
            except Exception as exc:  # a failed diagnosis is an error row, not a crashed run
                exc_text = f"{type(exc).__name__}: {exc}"
    finally:
        _ROW_DIAG.reset(token)
    return result, diag, [dict(u) for u in entries], exc_text


async def diagnose_row(row: Mapping[str, Any], mode: ModeSpec, pool: str, *, store: DiagnosisStore, reader: str, linker: dm.TfidfLinker | None,
                       owners: set, retry_pause: float) -> RunObservation:
    """One sentence in one arm. A diagnosis that fell back is asked again once, as the tutor does; a replayed fallback is not."""
    started = time.monotonic()
    closed = mode.diagnosis_prompt == "closed"
    mine: list[dict[str, Any]] = []
    shared: list[dict[str, Any]] = []
    first, owner = True, False
    while True:
        result, diag, entries, exc_text = await _attempt(row)
        key = (row["id"], diag.get("prompt_sha256") or diagnosis_prompt_sha256(row["text"], str(row["simulated_level"]), closed))
        if first:   # the arm that first reaches a (sentence, prompt) owns its cost, including the tokens of a failed first attempt
            owner = key not in owners
            owners.add(key)
        (mine if owner else shared).extend({**u, "role": "diagnose"} for u in entries)
        problems = diag_row_problems(exc_text=exc_text, models=[str(m) for m in result.get("models_used") or []], diag=diag, entries=entries, reader=reader)
        if not problems or not first or (diag.get("fell_back") and diag.get("source") == "replayed"):
            break
        first = False
        store.failed.pop(key, None)
        await asyncio.sleep(retry_pause)
    from api.services.trace_cag.benchmark.qa_generation import summarize_usage_ledger
    from api.services.trace_cag.nodes_v2 import count_invalid_labels

    errors = [dict(e) for e in result.get("diagnosis_errors") or []]
    detail: dict[str, Any] = {"closed": closed, "level": row["level"], "n_errors": len(errors)}
    if not problems:
        try:
            rc = root_causes(mode, errors, linker)
        except Exception as exc:  # the shipped mapper on a `type: null`: the product would have fallen back to rules there
            problems.append(f"mapper {mode.root_cause_mapper} raised {type(exc).__name__}")
        else:
            scores = dm.score_error_row(row, errors, rc) if pool == "error" else dm.score_clean_row(errors, rc)
            confidence = result.get("diagnosis_confidence")
            detail.update(
                rc=rc, scores=scores, error_types=[str(e.get("type")) for e in errors], confidence=confidence,
                would_clarify=isinstance(confidence, (int, float)) and confidence < 0.5,   # edges.route_after_diagnosis; recorded, not excluded
                n_invalid_labels=count_invalid_labels(errors) if closed else 0,
            )
    usage = summarize_usage_ledger(mine) or dict(ZERO_USAGE)
    usage = {**usage, "shared_diagnosis": summarize_usage_ledger(shared)}
    models = [str(m) for m in result.get("models_used") or []]
    provider, model, fallback = classify_provider(models)
    return RunObservation(
        sample_id=row["id"], mode=mode.name, answer="", gold_answers=(), latency_ms=(time.monotonic() - started) * 1000.0,
        retrieval_meta={"pool": pool, "level": row["level"], "llm_usage": usage, "diagnosis": {**diag, "owner": bool(mine)}, "diag": detail},
        models_used=models, observed_provider=provider, observed_model=model, fallback_provider=fallback,
        prompt_tokens=int(usage["prompt_tokens"]), completion_tokens=int(usage["completion_tokens"]), total_tokens=int(usage["total_tokens"]),
        cached_tokens=int(usage["cached_tokens"]), effective_prompt_tokens=float(usage["prompt_tokens"]), usage_source="provider",
        error="; ".join(problems),
    )


def valid_error_pairs(observations: Sequence[RunObservation], fairness: Mapping[str, Any], modes: Sequence[ModeSpec]) -> int:
    """Error sentences answered cleanly by both arms of the fewest-paired comparison (the clean pool does not count toward 500)."""
    clean: dict[str, set[str]] = {m.name: set() for m in modes}
    for o in observations:
        if not o.error and o.retrieval_meta.get("pool") == "error":
            clean[o.mode].add(o.sample_id)
    pairs = [(c["from"], c["to"]) for c in fairness.get("comparisons", []) if c["from"] in clean and c["to"] in clean]
    return min((len(clean[a] & clean[b]) for a, b in pairs), default=min(len(v) for v in clean.values()))


def _scorers() -> dict[str, Any]:
    score = lambda name: (lambda o, n=name: ((o.get("retrieval_meta") or {}).get("diag") or {}).get("scores", {}).get(n))  # noqa: E731
    return {"rc_recall": score("rc_recall"), "diag_correction_hit": score("diag_correction_hit")}


async def run_diag_bridge_protocol(
    error_rows: list[dict], clean_rows: list[dict], modes: list[ModeSpec], config: BenchmarkConfig, *, store: DiagnosisStore,
    store_mode: str = "resume", kg_snapshot: Mapping[str, Any] | None = None, dry_run: bool = False, n_errors: int = N_ERRORS,
    n_clean: int = N_CLEAN, probe: int | None = None, top_up: bool = True, link_docs: Mapping[str, str] | None = None,
    splits: Mapping[str, Any] | None = None, retry_pause: float = RETRY_PAUSE_S,
) -> dict:
    """`probe=N` runs the first N error sentences only (5.7.8: 30; no clean ones, no top-up) and leaves their diagnoses in the store."""
    if store_mode not in STORE_MODES:
        raise ValueError(f"store_mode must be one of {STORE_MODES}")
    if (store_mode == "replay_only") != store.replay_only:
        raise TutorStartupError(f"store mode {store_mode} does not match a store opened with replay_only={store.replay_only}")
    tutor_concurrency()
    verify_frozen_files()
    label_map = dm.load_label_map()
    dm.verify_product_copy(label_map)
    if config.model != READER:
        raise RuntimeError(f"the diagnosis reader is {READER}, not {config.model}")
    assertions = startup_assertions()
    linker = None
    if any(m.root_cause_mapper == "linker" for m in modes):
        targets = dm.link_targets(label_map)
        missing = [t for t in targets if not (link_docs or {}).get(t)]
        if missing:
            raise TutorStartupError(f"no concept document for linker targets {missing}")
        linker = dm.TfidfLinker({t: link_docs[t] for t in targets})
    if probe:
        n_errors, n_clean, top_up = probe, 0, False
    all_errors, errors, clean = error_rows, error_rows[:n_errors], clean_rows[:n_clean]
    pins, frozen = pins_in_effect(), {**frozen_sha256(), "diagnosis_label_map.json": dm.LABEL_MAP_SHA256}
    run_id = os.getenv("TRACECAG_RUN_ID", f"adhoc-{int(time.time())}")
    counters = {"done": 0, "target": (len(errors) + len(clean)) * len(modes), "started": time.monotonic(), "run_id": run_id,
                "stage_id": os.getenv("TRACECAG_STAGE_ID", "full"), "suite_id": os.getenv("TRACECAG_SUITE_ID", "wi_locness_dev")}
    fairness = fairness_report(modes)
    owners: set = set()
    all_obs: list[RunObservation] = []
    top_ups: list[dict[str, int]] = []
    used = len(errors)
    print(f"{time.strftime('%H:%M:%S')}  INFO     run start  diag_bridge  errors={len(errors)}  clean={len(clean)}  arms={[m.name for m in modes]}  store={store_mode}  dry_run={dry_run}", flush=True)

    async def run_batch(error_batch: list[dict], clean_batch: list[dict]) -> None:
        for mode in modes:
            started, seen = time.monotonic(), []
            with prompt_setting(mode):
                for pool, batch in (("error", error_batch), ("clean", clean_batch)):
                    for row in batch:
                        obs = await diagnose_row(row, mode, pool, store=store, reader=config.model, linker=linker, owners=owners, retry_pause=retry_pause)
                        seen.append(obs)
                        counters["done"] += 1
                        bad = sum(bool(o.error) for o in seen)
                        if len(seen) >= _ABORT_GRACE and bad / len(seen) > _ABORT_ERROR_RATE:
                            raise RuntimeError(f"aborting {mode.name}: {bad}/{len(seen)} rows are error rows (> {_ABORT_ERROR_RATE:.0%}). Last: {obs.error or 'n/a'}")
                        print(marker_line(terminal_marker(
                            run_id=run_id, stage_id=counters["stage_id"], suite_id=counters["suite_id"], sample_id=f"{mode.name}:0:{row['id']}",
                            completed_count=counters["done"], target_count=counters["target"], elapsed_seconds=time.monotonic() - counters["started"])), flush=True)
            all_obs.extend(seen)
            print(f"{time.strftime('%H:%M:%S')}  INFO     mode done  {mode.name}  n={len(seen)}  errors={sum(bool(o.error) for o in seen)}  elapsed={time.monotonic() - started:.1f}s", flush=True)

    with diagnosis_patches(store):
        await run_batch(errors, clean)
        while top_up and used < min(TOP_UP_MAX, len(all_errors)):
            deficit = TOP_UP_TARGET - valid_error_pairs(all_obs, fairness, modes)
            if deficit <= 0:
                break
            take = min(deficit, TOP_UP_MAX - used, len(all_errors) - used)
            top_ups.append({"from_row": used, "rows": take, "valid_pairs_before": TOP_UP_TARGET - deficit})
            counters["target"] += take * len(modes)
            await run_batch(all_errors[used:used + take], [])
            used += take

    rows_d = [o.as_dict() for o in all_obs]
    by_mode: dict[str, list[dict]] = {m.name: [] for m in modes}
    for o in rows_d:
        by_mode[o["mode"]].append(o)
    concurrency = {m.name: 1 for m in modes}
    gate = evaluate_gate(by_mode)
    gate["probe"] = bool(probe)
    if probe:
        gate["evidence"] = f"exploratory (probe of {probe} sentences)"
    return {
        "protocol": "diag_bridge", "run_id": run_id, "stage_id": counters["stage_id"], "suite_id": counters["suite_id"],
        "evidence_mode": "diag_bridge", "fairness": fairness, "sample_concurrency": concurrency,
        "three_axis": three_axis_table(rows_d, fairness, concurrency, scorers=_scorers()),
        "summaries": {name: summarize_arm(rs) for name, rs in by_mode.items()},
        "bridge_gate": gate, "observations": rows_d, "kg_preflight": run_kg_preflight([]), "prompt_sources": PROMPT_SOURCES,
        "diag_bridge": {
            "pins": pins, "assertions": assertions, "frozen_sha256": frozen, "kg_snapshot": dict(kg_snapshot or {}), "splits": dict(splits or {}),
            "deviations": DEVIATIONS, "dry_run": dry_run, "store_mode": store_mode, "probe": probe,
            "n_error_sentences": used, "n_clean_sentences": len(clean),
            "top_up": {"enabled": top_up, "target": TOP_UP_TARGET, "max_rows": TOP_UP_MAX, "batches": top_ups, "valid_pairs": valid_error_pairs(all_obs, fairness, modes)},
            "diagnosis_store": {"entries": len(store.entries), "failed_this_run": len(store.failed), "prior_entries": len(store.prior), "legacy_lines_skipped": store.legacy_skipped},
        },
        "figure_metrics": {"methods": [{"method_id": m.name, "label": m.label} for m in modes], "paired_deltas": []},
    }
