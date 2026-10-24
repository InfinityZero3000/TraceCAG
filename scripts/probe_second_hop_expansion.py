#!/usr/bin/env python3
"""Offline deterministic second-hop expansion over frozen passage pools."""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
from pathlib import Path


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("bridge_probe", HERE / "probe_bridge_rerank.py")
bridge_probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bridge_probe)


def parse_context(context: str) -> list[dict]:
    matches = list(re.finditer(r"(?m)^\[([^\]]+)\]\s*", context))
    return [
        {
            "title": match.group(1).strip(),
            "item_id": match.group(1).strip().casefold(),
            "text": context[match.end() : matches[index + 1].start() if index + 1 < len(matches) else len(context)].strip(),
        }
        for index, match in enumerate(matches)
    ]


def expand(question: str, trace: list[dict], pool: list[dict], *, seeds: int = 3) -> list[dict]:
    """Add documents whose title is explicitly mentioned by a top seed passage."""
    original = {str(item.get("title") or "").casefold(): index for index, item in enumerate(trace)}
    seed_docs = [
        (str(item.get("title") or "").casefold(), str(item.get("text") or "").casefold())
        for item in trace[:seeds]
    ]
    query_tokens = bridge_probe.tokens(question)
    scored = []
    for item in pool:
        title = str(item.get("title") or "")
        title_folded = title.casefold()
        title_tokens = bridge_probe.tokens(title)
        explicit_links = sum(
            bool(title_folded and title_folded != seed_title and title_folded in seed_text)
            for seed_title, seed_text in seed_docs
        )
        query_overlap = bridge_probe.overlap(query_tokens, title_tokens | bridge_probe.tokens(str(item.get("text") or "")))
        original_rank = original.get(title_folded)
        if original_rank is None and not explicit_links:
            continue
        base = 1 / (1 + original_rank) if original_rank is not None else 0.0
        score = base + 1.25 * explicit_links + 0.25 * query_overlap
        scored.append((score, -len(scored), item))
    return [item for _, _, item in sorted(scored, reverse=True)]


def interleave(question: str, trace: list[dict], pool: list[dict], *, seeds: int = 3) -> list[dict]:
    """Preserve the strongest first-hop item, then use second-hop order."""
    expanded = expand(question, trace, pool, seeds=seeds)
    ordered = trace[:1] + expanded + trace[1:]
    seen, result = set(), []
    for item in ordered:
        key = str(item.get("title") or "").casefold()
        if key and key not in seen:
            seen.add(key)
            result.append(item)
    return result


def bootstrap_interval(deltas: list[float], *, rounds: int = 5000, seed: int = 42) -> list[float]:
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(deltas) for _ in deltas) / len(deltas) for _ in range(rounds))
    return [means[int(0.025 * rounds)], means[int(0.975 * rounds)]]


def load_dataset(path: Path) -> dict[str, dict]:
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        rows[str(row["metadata"]["source_id"])] = row
    return rows


def evaluate(report_path: Path, dataset_path: Path) -> dict:
    report = json.loads(report_path.read_text())
    if report.get("run_validation", {}).get("passed") is not True:
        raise ValueError("report validation failed")
    dataset = load_dataset(dataset_path)
    observations = [row for row in report["observations"] if row["mode"] == "tracecag_rapid" and not row["is_warm"]]
    original_rows, expanded_rows, interleaved_rows, pool_upper = [], [], [], []
    paired = {name: {"wins": 0, "losses": 0, "ties": 0} for name in ("second_hop", "interleaved")}
    deltas = {name: [] for name in paired}
    for observation in observations:
        row = dataset[str(observation["sample_id"])]
        gold = {str(title).casefold() for title in row["output"]["supporting_facts"]["title"]}
        trace = list(observation["retrieval_trace"])
        pool = parse_context(str(row["metadata"].get("context") or ""))
        original = bridge_probe.metrics(trace, gold)
        expanded = bridge_probe.metrics(expand(str(row["text"]), trace, pool), gold)
        interleaved = bridge_probe.metrics(interleave(str(row["text"]), trace, pool), gold)
        original_rows.append(original)
        expanded_rows.append(expanded)
        interleaved_rows.append(interleaved)
        pool_upper.append(sum(str(item["title"]).casefold() in gold for item in pool) / max(1, len(gold)))
        for name, score in (("second_hop", expanded), ("interleaved", interleaved)):
            delta = score["recall_at_5"] - original["recall_at_5"]
            deltas[name].append(delta)
            paired[name]["wins" if delta > 0 else "losses" if delta < 0 else "ties"] += 1
    mean = lambda rows, key: sum(row[key] for row in rows) / len(rows)
    return {
        "report": str(report_path),
        "observations": len(observations),
        "original": {key: mean(original_rows, key) for key in original_rows[0]},
        "second_hop": {key: mean(expanded_rows, key) for key in expanded_rows[0]},
        "interleaved": {key: mean(interleaved_rows, key) for key in interleaved_rows[0]},
        "paired": paired,
        "recall_at_5_delta": {name: sum(rows) / len(rows) for name, rows in deltas.items()},
        "recall_at_5_delta_bootstrap_95": {name: bootstrap_interval(rows) for name, rows in deltas.items()},
        "full_pool_recall_upper_bound": sum(pool_upper) / len(pool_upper),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    payload = json.dumps(evaluate(args.report, args.dataset), indent=2, ensure_ascii=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload)
    print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
