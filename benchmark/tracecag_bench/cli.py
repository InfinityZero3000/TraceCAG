from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import sys

from .catalog import DATASETS, MODES, PROFILES, get_dataset, get_modes
from .config import (
    MODEL_DEV,
    BenchmarkConfig,
    env_bool,
    env_int,
    env_optional_int,
    env_str,
    load_env_file,
)
from .datasets.driftbench import load_driftbench
from .datasets.public_qa import load_public_qa
from .datasets.kgqa import load_kgqa, sample_sha256
from .datasets.wi_locness import detokenise, load_wi_locness
from .protocols.drift_safety import run_drift_safety_protocol
from .protocols.public_qa import run_public_qa_protocol
from .provider_preflight import ProviderPreflightError, require_primary_provider
from .reporting.console import print_summary
from .reporting.json_report import build_report, write_report
from .runtime.tutor import READER


def build_parser() -> argparse.ArgumentParser:
    load_env_file()
    parser = argparse.ArgumentParser(description="Production-backed TRACE-CAG benchmark")
    subparsers = parser.add_subparsers(dest="command", required=True)

    public = subparsers.add_parser("public-qa", help="Run public multi-hop QA benchmark")
    public.add_argument(
        "--dataset",
        choices=[name for name, spec in DATASETS.items() if spec.protocol == "public_qa"],
        default=env_str("TRACECAG_BENCHMARK_DATASET", "hotpotqa"),
    )
    public.add_argument("--n", type=int, default=env_int("TRACECAG_BENCHMARK_N", 20))
    public.add_argument("--offset", type=int, default=0, help="skip the first OFFSET shuffled questions (500 with --n 500: the disjoint half of a 1,000-question set)")
    public.add_argument("--seed", type=int, default=env_int("TRACECAG_BENCHMARK_SEED", 42))
    public.add_argument(
        "--profile",
        choices=list(PROFILES),
        default=env_str("TRACECAG_BENCHMARK_PROFILE", "public_cag_compare"),
    )
    public.add_argument("--modes", nargs="+", choices=[n for n, m in MODES.items() if m.task == "qa"])
    public.add_argument(
        "--cache-repeats",
        type=int,
        default=env_int("TRACECAG_BENCHMARK_CACHE_REPEATS", 2),
    )
    public.add_argument(
        "--generation-policy",
        choices=["auto", "llm", "extractive"],
        default=env_str("TRACECAG_BENCHMARK_GENERATION_POLICY", "auto"),
    )
    public.add_argument(
        "--evidence-mode",
        choices=["corpus", "candidate_pool", "kg_only"],
        default=env_str("TRACECAG_BENCHMARK_EVIDENCE_MODE", "candidate_pool"),
    )
    _common_args(public)

    tutor = subparsers.add_parser("tutor", help="Run the KG tutor arms on W&I+LOCNESS sentences (docs/TRACE_CAG.md 5.7.3)")
    tutor.add_argument("--dataset", choices=[n for n, d in DATASETS.items() if d.protocol in ("wi_locness", "wi_locness_dev", "kgqa")], default="wi_locness_errors",
                       help="the *_dev_* sets are the 5.7.8 hold-out: real runs only, a dry run never reads them")
    tutor.add_argument("--n", type=int, default=30)
    tutor.add_argument("--offset", type=int, default=0, help="skip the first OFFSET sentences in registered order (5.7.11: sentences no earlier tutor run answered)")
    tutor.add_argument("--profile", choices=list(PROFILES), default="kg_tutor")
    tutor.add_argument("--modes", nargs="+", choices=[n for n, m in MODES.items() if m.task == "tutor"])
    tutor.add_argument("--diag-store", type=Path, help="JSONL of diagnoses, one per sentence and reader; default: next to the report")
    tutor.add_argument("--stratum", choices=["s1"], help="5.7.10: the first --n error sentences whose STORED closed diagnosis hits gold (reads --diag-store, never asks the provider for a diagnosis)")
    tutor.add_argument("--top-up", action="store_true", help="short of 500 clean pairs, run the next sentences through every arm, up to 525 (5.7.3)")
    tutor.add_argument("--aa-repeat", action="store_true", help="after the arms, ask the first 30 sentences of tutor_kg_on again (5.7.6 temperature check)")
    tutor.add_argument("--dry-run", action="store_true", help="everything but the provider: a fake Groq, no network, nothing stored for a real run")
    tutor.add_argument("--generation-policy", choices=["auto", "llm", "extractive"], default="auto")
    _common_args(tutor)
    tutor.set_defaults(model=READER, evidence_mode="tutor")

    diag = subparsers.add_parser("diag-bridge", help="Diagnosis-only unit of the error -> concept bridge on the W&I+LOCNESS dev split (docs/TRACE_CAG.md 5.7.8)")
    diag.add_argument("--profile", choices=list(PROFILES), default="diag_bridge")
    diag.add_argument("--modes", nargs="+", choices=[n for n, m in MODES.items() if m.task == "diag"])
    diag.add_argument("--n", type=int, default=500, help="error sentences (5.7.8: 500, topped up to 525 on provider errors)")
    diag.add_argument("--n-clean", type=int, default=200)
    diag.add_argument("--probe", type=int, metavar="N", help="only the first N error sentences, no clean ones (5.7.8: 30); their diagnoses stay in the store")
    diag.add_argument("--no-top-up", action="store_true")
    diag.add_argument("--diag-store", type=Path, help="JSONL of diagnoses keyed by (sentence, reader, prompt sha); default: next to the report")
    diag.add_argument("--fresh", action="store_true", help="the store must not answer anything from an earlier run (a hit is a validation violation)")
    diag.add_argument("--replay-only", action="store_true", help="never call the provider: a missing diagnosis is an integrity error")
    diag.add_argument("--dry-run", action="store_true", help="everything but the provider: a fake Groq, no network, no provider preflight; needs --error-file and --clean-file")
    diag.add_argument("--error-file", type=Path, help="dry run only: constructed error sentences (the dev split is never read by a fake-provider run)")
    diag.add_argument("--clean-file", type=Path, help="dry run only: constructed clean sentences")
    _common_args(diag)
    diag.set_defaults(model=READER, evidence_mode="diag_bridge", generation_policy="auto")

    drift = subparsers.add_parser("drift-safety", help="Run production PCC/SCAR drift benchmark")
    drift.add_argument(
        "--split",
        choices=["train", "calibration", "test"],
        default=env_str("TRACECAG_BENCHMARK_DRIFT_SPLIT", "test"),
    )
    drift.add_argument(
        "--n-clusters",
        type=int,
        default=env_optional_int("TRACECAG_BENCHMARK_N_CLUSTERS"),
    )
    drift.add_argument("--dataset-path", type=Path)
    drift.add_argument(
        "--mode",
        choices=[n for n, m in MODES.items() if m.task == "qa"],
        default=env_str("TRACECAG_BENCHMARK_DRIFT_MODE", "tracecag"),
    )
    drift.add_argument(
        "--generation-policy",
        choices=["auto", "llm", "extractive"],
        default=env_str("TRACECAG_BENCHMARK_GENERATION_POLICY", "auto"),
    )
    _common_args(drift)

    all_cmd = subparsers.add_parser("all", help="Run public QA datasets followed by drift safety")
    all_cmd.add_argument("--n", type=int, default=env_int("TRACECAG_BENCHMARK_N", 20))
    all_cmd.add_argument(
        "--n-clusters",
        type=int,
        default=env_optional_int("TRACECAG_BENCHMARK_N_CLUSTERS"),
    )
    all_cmd.add_argument("--seed", type=int, default=env_int("TRACECAG_BENCHMARK_SEED", 42))
    all_cmd.add_argument(
        "--generation-policy",
        choices=["auto", "llm", "extractive"],
        default=env_str("TRACECAG_BENCHMARK_GENERATION_POLICY", "auto"),
    )
    all_cmd.add_argument(
        "--profile",
        choices=list(PROFILES),
        default=env_str("TRACECAG_BENCHMARK_PROFILE", "public_cag_compare"),
    )
    all_cmd.add_argument(
        "--cache-repeats",
        type=int,
        default=env_int("TRACECAG_BENCHMARK_CACHE_REPEATS", 2),
    )
    all_cmd.add_argument(
        "--evidence-mode",
        choices=["corpus", "candidate_pool", "kg_only"],
        default=env_str("TRACECAG_BENCHMARK_EVIDENCE_MODE", "candidate_pool"),
    )
    all_cmd.add_argument(
        "--drift-split",
        choices=["train", "calibration", "test"],
        default=env_str("TRACECAG_BENCHMARK_DRIFT_SPLIT", "test"),
    )
    all_cmd.add_argument(
        "--drift-mode",
        choices=list(MODES),
        default=env_str("TRACECAG_BENCHMARK_DRIFT_MODE", "tracecag"),
    )
    _common_args(all_cmd)
    return parser


def _common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--provider",
        default=env_str("TRACECAG_BENCHMARK_LLM_PROVIDER", "groq"),
    )
    parser.add_argument("--model", default=env_str("GROQ_MODEL", "qwen/qwen3-32b"))
    parser.add_argument(
        "--allow-fallback",
        action=argparse.BooleanOptionalAction,
        default=env_bool("TRACECAG_BENCHMARK_ALLOW_FALLBACK"),
    )
    parser.add_argument(
        "--allow-degraded-provider",
        action=argparse.BooleanOptionalAction,
        default=env_bool("TRACECAG_BENCHMARK_ALLOW_DEGRADED_PROVIDER"),
    )
    parser.add_argument(
        "--allow-degraded-kg",
        action=argparse.BooleanOptionalAction,
        default=env_bool("TRACECAG_BENCHMARK_ALLOW_DEGRADED_KG"),
    )
    parser.add_argument("--report-json", type=Path)
    parser.add_argument("--figures-dir", type=Path, help="default: <report folder>/figures/<report name>")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--stats-dir", type=Path, help="also copy the statistical figures (paired deltas, quality) here as <report>__<figure>.png, e.g. docs/figures/stats")


def _export_figures(report: dict, report_path: Path, args: argparse.Namespace) -> None:
    """Best effort: the report is already on disk, and a missing plotting
    dependency must not cost a run that spent a day of provider quota."""
    if args.no_figures:
        return
    # Next to the report, never a shared folder: a run in a temp dir (tests) or an old run cannot mix with current figures.
    out = args.figures_dir or report_path.parent / "figures" / report_path.stem
    # A figure of a run that failed validation must say so itself; the console note is gone once the PNG is pasted elsewhere.
    summary = {**report["figure_summary"], "run_validated": bool(report["run_validation"]["passed"])}
    try:
        scripts = str(MODEL_DEV / "scripts")
        if scripts not in sys.path:
            sys.path.append(scripts)
        from benchmark_figures import publish_figures

        manifest = publish_figures(summary, out, finalized=not summary["partial"])
    except Exception as exc:
        print(f"Figures: SKIPPED ({type(exc).__name__}: {exc})")
        return
    ready = [f["figure_id"] for f in manifest["figures"] if f["status"] == "ready"]
    stats = getattr(args, "stats_dir", None)
    if stats:
        import shutil

        stats.mkdir(parents=True, exist_ok=True)
        for fig in manifest["figures"]:
            if fig["figure_id"] in ("paired_delta_forest", "publicqa_quality") and fig["status"] == "ready":
                shutil.copyfile(out / fig["artifacts"]["png"]["filename"], stats / f"{report_path.stem}__{fig['figure_id']}.png")
    note = "" if report["run_validation"]["passed"] else "  (run validation FAILED: not evidence)"
    print(f"Figures: {len(ready)} ready -> {out}  [{', '.join(ready)}]{note}")


async def run_args(args: argparse.Namespace) -> int:
    if args.command == "all":
        return await _run_all(args)
    config = _config_from_args(args)
    config.apply_environment()
    if args.command == "tutor":
        return await _run_tutor(args, config)
    if args.command == "diag-bridge":
        return await _run_diag_bridge(args, config)
    if config.require_primary_provider and config.generation_policy != "extractive":
        try:
            await require_primary_provider(config.provider, config.model)
        except ProviderPreflightError as exc:
            print(f"Provider preflight: FAIL ({exc})")
            return 3
    if args.command == "public-qa":
        spec = get_dataset(args.dataset)
        samples = load_public_qa(spec.path, dataset=args.dataset, n=args.offset + args.n, seed=args.seed)[args.offset:]
        result = await run_public_qa_protocol(samples, get_modes(args.profile, args.modes), config)
        report = build_report(result=result, config=config, dataset_path=spec.path, dataset_name=args.dataset)
        if args.offset:
            report["sample_offset"] = args.offset
        path = args.report_json or config.report_dir / f"public-qa-{args.dataset}-{config.model.replace('/', '_')}.json"
    else:
        spec = get_dataset("trace_driftbench")
        path_for_split = getattr(args, "dataset_path", None) or spec.path.parent / f"{args.split}.jsonl"
        clusters = load_driftbench(path_for_split, n_clusters=args.n_clusters)
        result = await run_drift_safety_protocol(clusters, MODES[args.mode], config, split=args.split)
        review_statuses = {
            json.loads(line).get("provenance", {}).get("reviewer_status", "unknown")
            for line in path_for_split.read_text(encoding="utf-8").splitlines() if line.strip()
        }
        result["dataset_review_status"] = next(iter(review_statuses)) if len(review_statuses) == 1 else "mixed"
        result["exploratory"] = result["dataset_review_status"] != "approved"
        report = build_report(result=result, config=config, dataset_path=path_for_split, dataset_name="trace_driftbench")
        path = args.report_json or config.report_dir / f"drift-safety-{args.split}-{config.model.replace('/', '_')}.json"
    write_report(report, path)
    print_summary(report)
    print(f"Report: {path}")
    _export_figures(report, path, args)
    return 0 if report["run_validation"]["passed"] else 2


def _perfect_labels(rows: list[dict]) -> dict[str, str]:
    """Dry run only: for each sentence, the closed label whose concept is in gold (a perfect fake closed diagnosis)."""
    from api.services.trace_cag.nodes_v2 import DIAGNOSIS_LABELS

    by_concept = {c: label for label, c in DIAGNOSIS_LABELS.items() if c}
    return {r["text"]: by_concept[c] for r in rows for c in r.get("gold_concepts") or () if c in by_concept}


async def _seed_dry_store(rows: list[dict], store) -> None:
    """Dry run only, stands in for the dev diagnosis store of 5.7.10: closed diagnoses of `rows` through the fake provider, then replay-only."""
    from api.core.config import settings

    from .protocols.diag_bridge import _attempt
    from .runtime.tutor import diagnosis_patches

    saved, settings.KG_DIAGNOSIS_BRIDGE = settings.KG_DIAGNOSIS_BRIDGE, "closed"
    try:
        with diagnosis_patches(store):
            for row in rows:
                await _attempt(row)
    finally:
        settings.KG_DIAGNOSIS_BRIDGE = saved
    store.replay_only = True


def _fake_diagnoses(rows: list[dict]) -> dict[str, list[tuple[str, str]]]:
    """Dry run only: the first mapped, usable edit of each sentence as the fake provider's diagnosis, so the prompt carries a correction."""
    out = {}
    for row in rows:
        for e in row["edits"]:
            if e["status"] == "mapped" and e["usable"]:
                a, b = max(e["start"] - 1, 0), max(e["end"], e["start"] + 1)
                out[row["text"]] = [(detokenise(row["tokens"][a:b]), e["correction"])]
                break
    return out


def spec_is_kgqa(dataset: str) -> bool:
    return get_dataset(dataset).protocol == "kgqa"


async def _run_tutor(args: argparse.Namespace, config: BenchmarkConfig) -> int:
    import contextlib
    import tempfile

    from .protocols.tutor import run_tutor_protocol
    from .reporting.tutor import print_summary as print_tutor_summary
    from .runtime.tutor import (
        DiagnosisIntegrityError, DiagnosisStore, FakeGroq, TutorStartupError, fake_provider, kg_snapshot_copy, no_network, pinned_environment,
        sha256_file, tutor_concurrency,
    )

    if config.model != READER:
        print(f"The tutor reader is {READER}, not {config.model}.")
        return 3
    modes = get_modes(args.profile, args.modes)
    if spec_is_kgqa(args.dataset):
        if args.stratum or args.top_up or args.offset or args.aa_repeat or not {m.name for m in modes} <= {"tutor_kg_off", "tutor_kg_on"}:
            print("5.7.12: the knowledge suites run tutor_kg_off and tutor_kg_on only, with no --stratum, --top-up, --offset or --aa-repeat")
            return 3
    if args.stratum and (args.top_up or args.dataset not in ("wi_locness_errors", "wi_locness_dev_errors") or (not args.dry_run and not args.diag_store)):
        print("--stratum s1 goes with an error dataset, an explicit --diag-store, and no --top-up")
        return 3
    if any(m.task != "tutor" for m in modes):
        print("tutor runs tutor arms only; pass --profile kg_tutor or --modes tutor_*")
        return 3
    if args.dataset in ("wi_locness_clean", "wi_locness_dev_clean") and not {m.name for m in modes} <= {"tutor_kg_off", "tutor_kg_on"}:
        print("5.7.3: the clean sentences are run on tutor_kg_off and tutor_kg_on only")
        return 3
    if args.top_up and args.dataset not in ("wi_locness_errors", "wi_locness_dev_errors"):
        print("--top-up is for the error sentences")
        return 3
    spec = get_dataset(args.dataset)
    dev_split = None
    if spec.protocol == "wi_locness_dev":
        if args.dry_run:
            print("a dry run never reads the dev split (5.7.8 blindness); use the train sets")
            return 3
        pool = "error" if args.dataset.endswith("errors") else "clean"
        pinned = json.loads((MODEL_DEV / "benchmark" / "data" / "wi_locness_dev_dataset.json").read_text(encoding="utf-8"))["splits"][pool]["sha256"]
        got = sha256_file(spec.path)
        dev_split = {"dataset": args.dataset, "sha256": got, "pinned_sha256": pinned}
        if got != pinned:   # before a single row is read
            print(f"Tutor run refused: dev split {pool} has sha256 {got}, pinned {pinned}")
            return 3
    from .protocols.tutor import TOP_UP_MAX

    if args.offset and (args.stratum or args.top_up):
        print("--offset does not combine with --stratum or --top-up")
        return 3
    if spec_is_kgqa(args.dataset):
        rows = load_kgqa(args.dataset)
        pinned_sample = os.getenv("TRACECAG_KGQA_SHA256")
        if pinned_sample and pinned_sample != sample_sha256(rows):   # before a single row is asked
            print(f"Tutor run refused: the {args.dataset} sample hashes to {sample_sha256(rows)}, registered {pinned_sample}")
            return 3
    else:
        rows = load_wi_locness(spec.path, None if args.stratum else max(args.n, TOP_UP_MAX) if args.top_up else args.n + args.offset)[args.offset:]
    path = args.report_json or config.report_dir / f"tutor-{args.dataset}-n{args.n}{'-dryrun' if args.dry_run else ''}.json"
    try:
        tutor_concurrency()
        with contextlib.ExitStack() as stack:
            stack.enter_context(pinned_environment())
            if args.dry_run:
                os.environ.pop("TRACECAG_CHECKPOINT", None)
                stack.enter_context(no_network())
                stack.enter_context(fake_provider(FakeGroq(_fake_diagnoses(rows), closed_type_of=_perfect_labels(rows))))
                store = DiagnosisStore(None, READER)
                if args.stratum:
                    await _seed_dry_store(rows[:4 * args.n], store)
            else:
                await require_primary_provider(config.provider, config.model)
                store = DiagnosisStore(args.diag_store or path.with_name(f"diagnoses-{READER.replace('/', '_')}.jsonl"), READER, replay_only=bool(args.stratum))
            snapshot = stack.enter_context(kg_snapshot_copy(Path(stack.enter_context(tempfile.TemporaryDirectory()))))
            result = await run_tutor_protocol(rows, modes, config, store=store, aa_repeat=args.aa_repeat, kg_snapshot=snapshot,
                                              dry_run=args.dry_run, dataset=args.dataset, n=args.n, top_up=args.top_up, stratum=args.stratum or "")
            if dev_split:
                result["tutor"]["dev_split"] = dev_split
    except (TutorStartupError, ProviderPreflightError, DiagnosisIntegrityError) as exc:
        print(f"Tutor run refused: {exc}")
        return 3
    report = build_report(result=result, config=config, dataset_path=spec.path, dataset_name=args.dataset)
    write_report(report, path)
    print_tutor_summary(report)
    print(f"Report: {path}")
    violations = report["run_validation"]["violations"]
    if args.dry_run:
        diffs = {(r["from"], r["to"]): r["differing"] for r in report["prompt_diff"]}
        flagged = [pair for pair in diffs if "tutor_kg_off" in pair and "tutor_kg_on" in pair]
        if flagged and not diffs[flagged[0]]:
            print("DRY RUN: the tutor prompt is identical with the graph on and off. Stop: the flag does not reach the prompt.")
            return 4
        return 0 if all(v.startswith("dry run") for v in violations) else 2
    return 0 if report["run_validation"]["passed"] else 2


async def _run_diag_bridge(args: argparse.Namespace, config: BenchmarkConfig) -> int:
    import contextlib
    import tempfile

    from .metrics.diag_bridge import link_targets, load_label_map
    from .protocols.diag_bridge import run_diag_bridge_protocol
    from .reporting.diag_bridge import print_summary as print_diag_summary
    from .runtime.tutor import (
        DiagnosisIntegrityError, DiagnosisStore, FakeGroq, TutorStartupError, fake_provider, kg_snapshot_copy, no_network, pinned_environment,
        sha256_file, tutor_concurrency,
    )

    if config.model != READER:
        print(f"The diagnosis reader is {READER}, not {config.model}.")
        return 3
    modes = get_modes(args.profile, args.modes)
    if any(m.task != "diag" for m in modes):
        print("diag-bridge runs diagnosis arms only; pass --profile diag_bridge or --modes diag_*")
        return 3
    if args.fresh and args.replay_only:
        print("--fresh and --replay-only exclude each other")
        return 3
    if args.dry_run != bool(args.error_file and args.clean_file) or bool(args.error_file) != bool(args.clean_file):
        print("--error-file and --clean-file go with --dry-run and with nothing else: a fake provider never reads the dev split, a real run never reads another file")
        return 3
    errors_spec, clean_spec = get_dataset("wi_locness_dev_errors"), get_dataset("wi_locness_dev_clean")
    pinned = json.loads((MODEL_DEV / "benchmark" / "data" / "wi_locness_dev_dataset.json").read_text(encoding="utf-8"))["splits"]
    paths = {"error": args.error_file or errors_spec.path, "clean": args.clean_file or clean_spec.path}
    splits = {}
    for pool, path in paths.items():
        got = sha256_file(path)
        splits[pool] = {"path": str(path), "sha256": got, "pinned_sha256": pinned[pool]["sha256"]}
        if not args.dry_run and got != pinned[pool]["sha256"]:   # checked before a single row is read
            print(f"Diag-bridge run refused: dev split {pool} has sha256 {got}, pinned {pinned[pool]['sha256']}")
            return 3
    error_rows, clean_rows = load_wi_locness(paths["error"]), load_wi_locness(paths["clean"])
    store_mode = "replay_only" if args.replay_only else "fresh" if args.fresh else "resume"
    tag = f"{'-probe' + str(args.probe) if args.probe else '-n' + str(args.n)}{'-dryrun' if args.dry_run else ''}"
    path = args.report_json or config.report_dir / f"diag-bridge-dev{tag}.json"
    try:
        tutor_concurrency()
        with contextlib.ExitStack() as stack:
            stack.enter_context(pinned_environment())
            if args.dry_run:
                os.environ.pop("TRACECAG_CHECKPOINT", None)
                stack.enter_context(no_network())
                stack.enter_context(fake_provider(FakeGroq(_fake_diagnoses(error_rows), open_type="article", closed_type="article_a_an")))
                store = DiagnosisStore(None, READER)
            else:
                store_path = args.diag_store or path.with_name(f"diagnoses-{READER.replace('/', '_')}.jsonl")
                store = DiagnosisStore(store_path, READER, replay_only=args.replay_only)
                if not args.replay_only:
                    await require_primary_provider(config.provider, config.model)
            snapshot = stack.enter_context(kg_snapshot_copy(Path(stack.enter_context(tempfile.TemporaryDirectory()))))
            from api.services.kg_service_v3 import get_kg_service

            concepts = get_kg_service().get_concepts()
            docs = {t: f"{concepts[t]['title']} {concepts[t]['keywords']}" for t in link_targets(load_label_map()) if t in concepts}
            result = await run_diag_bridge_protocol(
                error_rows, clean_rows, modes, config, store=store, store_mode=store_mode, kg_snapshot=snapshot, dry_run=args.dry_run,
                n_errors=args.n, n_clean=args.n_clean, probe=args.probe, top_up=not args.no_top_up, link_docs=docs, splits=splits)
    except (TutorStartupError, ProviderPreflightError, DiagnosisIntegrityError) as exc:
        print(f"Diag-bridge run refused: {exc}")
        return 3
    report = build_report(result=result, config=config, dataset_path=paths["error"], dataset_name="wi_locness_dev_errors")
    write_report(report, path)
    print_diag_summary(report)
    print(f"Report: {path}")
    violations = report["run_validation"]["violations"]
    if args.dry_run:
        return 0 if all(v.startswith("dry run") or v.startswith("dev split") for v in violations) else 2
    return 0 if report["run_validation"]["passed"] else 2


async def _run_all(args: argparse.Namespace) -> int:
    exit_code = 0
    for dataset in ("hotpotqa", "2wikimultihopqa", "musique", "query_clusters"):
        values = vars(args).copy()
        values.update(
            command="public-qa", dataset=dataset, profile=args.profile,
            modes=None, cache_repeats=args.cache_repeats,
            evidence_mode=args.evidence_mode, report_json=None,
        )
        namespace = argparse.Namespace(**values)
        exit_code = max(exit_code, await run_args(namespace))
    values = vars(args).copy()
    values.update(
        command="drift-safety",
        split=args.drift_split,
        mode=args.drift_mode,
        report_json=None,
    )
    namespace = argparse.Namespace(**values)
    return max(exit_code, await run_args(namespace))


def _config_from_args(args: argparse.Namespace) -> BenchmarkConfig:
    return BenchmarkConfig.from_env(
        provider=args.provider,
        model=args.model,
        seed=getattr(args, "seed", 42),
        cache_repeats=getattr(args, "cache_repeats", 1),
        generation_policy=args.generation_policy,
        evidence_mode=getattr(args, "evidence_mode", "candidate_pool"),
        require_primary_provider=not args.allow_degraded_provider,
        allow_fallback=args.allow_fallback,
        allow_degraded_kg=args.allow_degraded_kg,
    )


def main() -> None:
    # The registered results (docs/TRACE_CAG.md 5.7.3-5.7.12) were measured before the KG context fixes of 2026-11-11.
    # A unit that wants the fixed behaviour says so (env KG_CONTEXT_V2=true); every other run reproduces what was registered.
    os.environ.setdefault("KG_CONTEXT_V2", "false")
    args = build_parser().parse_args()
    if getattr(args, "dry_run", False):   # touches no provider and no shared file: it must not wait for, or block, a live campaign
        raise SystemExit(asyncio.run(run_args(args)))
    with _single_process_lock():
        raise SystemExit(asyncio.run(run_args(args)))


@contextmanager
def _single_process_lock():
    lock_path = Path("/tmp/tracecag-benchmark.lock")
    with lock_path.open("w", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SystemExit("Another TRACE-CAG benchmark process is already running") from exc
        yield


if __name__ == "__main__":
    main()
