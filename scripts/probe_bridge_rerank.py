#!/usr/bin/env python3
"""Offline bridge-aware reranking probe for frozen benchmark artifacts."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path


STOP = {"a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "in", "is", "of", "on", "or", "the", "to", "was", "were", "which", "who", "whose"}


def tokens(text: str) -> set[str]:
    return {word for word in re.findall(r"[^\W_]+", text.lower(), re.UNICODE) if len(word) > 1 and word not in STOP}


def overlap(left: set[str], right: set[str]) -> float:
    return len(left & right) / max(1, len(left))


def features(question: str, items: list[dict]) -> list[dict]:
    query = tokens(question)
    title_sets = [tokens(str(item.get("title") or "")) for item in items]
    text_sets = [tokens(str(item.get("text") or "")) for item in items]
    rows = []
    for index, item in enumerate(items):
        query_score = 0.65 * overlap(query, title_sets[index]) + 0.35 * overlap(query, text_sets[index])
        bridge_score = max(
            (overlap(other_title, text_sets[index]) for j, other_title in enumerate(title_sets) if j != index),
            default=0.0,
        )
        rows.append({"item": item, "original": index, "query": query_score, "bridge": bridge_score})
    return rows


def rerank(question: str, items: list[dict], method: str) -> list[dict]:
    rows = features(question, items)
    if method == "original":
        return list(items)
    if method == "query_overlap":
        key = lambda row: (row["query"], -row["original"])
    elif method == "bridge_link":
        key = lambda row: (0.65 * row["query"] + 0.35 * row["bridge"], -row["original"])
    elif method == "rrf":
        query_rank = {id(row): rank for rank, row in enumerate(sorted(rows, key=lambda x: x["query"], reverse=True), 1)}
        bridge_rank = {id(row): rank for rank, row in enumerate(sorted(rows, key=lambda x: x["bridge"], reverse=True), 1)}
        key = lambda row: (1 / (60 + row["original"] + 1) + 1 / (60 + query_rank[id(row)]) + 1 / (60 + bridge_rank[id(row)]), -row["original"])
    else:
        raise ValueError(f"unknown method: {method}")
    return [row["item"] for row in sorted(rows, key=key, reverse=True)]


def metrics(items: list[dict], supporting_titles: set[str], k: int = 5) -> dict[str, float]:
    relevant = [str(item.get("title") or "").casefold() in supporting_titles for item in items]
    recall = sum(relevant[:k]) / max(1, len(supporting_titles))
    first = next((index for index, hit in enumerate(relevant, 1) if hit), None)
    dcg = sum((1 / math.log2(index + 1)) for index, hit in enumerate(relevant[:k], 1) if hit)
    ideal = sum(1 / math.log2(index + 1) for index in range(1, min(k, len(supporting_titles)) + 1))
    return {"recall_at_5": recall, "mrr": 0.0 if first is None else 1 / first, "ndcg_at_5": dcg / ideal if ideal else 0.0}


def load_labels(path: Path) -> dict[str, tuple[str, set[str]]]:
    labels = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        metadata = row["metadata"]
        titles = row["output"]["supporting_facts"]["title"]
        labels[str(metadata["source_id"])] = (str(row["text"]), {str(title).casefold() for title in titles})
    return labels


def evaluate(report_path: Path, dataset_path: Path) -> dict:
    report = json.loads(report_path.read_text())
    if report.get("run_validation", {}).get("passed") is not True:
        raise ValueError(f"report did not pass validation: {report_path}")
    labels = load_labels(dataset_path)
    observations = [row for row in report["observations"] if row["mode"] == "tracecag_rapid" and not row["is_warm"]]
    methods = ("original", "query_overlap", "bridge_link", "rrf")
    values = {method: [] for method in methods}
    paired = {method: {"wins": 0, "losses": 0, "ties": 0} for method in methods[1:]}
    upper = []
    for observation in observations:
        sample_id = str(observation["sample_id"])
        if sample_id not in labels:
            raise KeyError(f"missing frozen label for {sample_id}")
        question, gold = labels[sample_id]
        items = list(observation["retrieval_trace"])
        baseline = metrics(items, gold)
        upper.append(sum(str(item.get("title") or "").casefold() in gold for item in items) / max(1, len(gold)))
        for method in methods:
            score = metrics(rerank(question, items, method), gold)
            values[method].append(score)
            if method != "original":
                delta = score["recall_at_5"] - baseline["recall_at_5"]
                paired[method]["wins" if delta > 0 else "losses" if delta < 0 else "ties"] += 1
    summary = {}
    for method, rows in values.items():
        summary[method] = {name: sum(row[name] for row in rows) / len(rows) for name in rows[0]}
        if method != "original":
            summary[method]["paired"] = paired[method]
    return {
        "report": str(report_path),
        "dataset": str(dataset_path),
        "observations": len(observations),
        "trace_pool_recall_upper_bound": sum(upper) / len(upper),
        "methods": summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = evaluate(args.report, args.dataset)
    payload = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload)
    print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
