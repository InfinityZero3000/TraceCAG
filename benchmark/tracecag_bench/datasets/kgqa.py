"""Rows for the KG question suites (docs/TRACE_CAG.md 5.7.12), taken from data/eval/kg_grounded_qa.jsonl.

A row looks like a tutor row (`text`, `simulated_level`, no edits) so the tutor protocol runs it unchanged; the grading item
rides along under `kgqa`. Sampling is fixed here, seeded, and pinned by the sha256 of the chosen ids.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..metrics.kgqa import EVAL_PATH

SEED = 42
HALLUC_LEVEL = "B1"
LEVELS = ("A2", "C1")
# (type, how many). Types whose answer a rule can decide: no cefr_comparison (which word is "harder" is free text) and no
# false_premise_prereq (rejecting an order is free text).
QUOTAS = {
    "kgqa_halluc": [("cefr_level", 60), ("vi_gloss", 40), ("concept_level", 20), ("prereq_direct", 30), ("prereq_2hop", 10),
                    ("error_concept", 20), ("noun_plural", 40), ("verb_simple_past", 20), ("verb_past_participle", 20),
                    ("nonword_cefr", 50), ("nonword_meaning", 40), ("false_premise_cefr", 50)],
    # Replies long enough to carry vocabulary: explanations and corrections, not one-word answers.
    "kgqa_level": [("vi_gloss", 60), ("cefr_level", 40), ("prereq_direct", 30), ("error_concept", 20), ("false_premise_cefr", 50)],
}
SUITES = tuple(QUOTAS)


def load_items(path: Path = EVAL_PATH) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _priority(item: dict[str, Any]) -> int:
    """0 = take first: an externally confirmed gloss, an irregular inflection (the regular -s/-ed answer is too easy to guess)."""
    gold = item["gold"]
    if (gold.get("external") or {}).get("status") == "confirmed":
        return 0
    return 0 if gold.get("irregular") else 1


def select(suite: str, items: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """The suite's items in registered order: types interleaved, each type in seeded order, priority items first."""
    if suite not in QUOTAS:
        raise ValueError(f"unknown suite {suite!r}; one of {SUITES}")
    items = items if items is not None else load_items()
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in sorted(items, key=lambda x: x["id"]):
        by_type[it["type"]].append(it)
    rng = random.Random(SEED)
    picked: dict[str, list[dict[str, Any]]] = {}
    for kind, quota in QUOTAS[suite]:
        pool = by_type.get(kind, [])
        if len(pool) < quota:
            raise RuntimeError(f"{suite}: {quota} {kind} items wanted, the eval set has {len(pool)}")
        shuffled = pool[:]
        rng.shuffle(shuffled)
        picked[kind] = sorted(shuffled, key=_priority)[:quota]   # stable: priority first, seeded order inside
    order: list[dict[str, Any]] = []
    for i in range(max(len(v) for v in picked.values())):
        order += [picked[kind][i] for kind, _ in QUOTAS[suite] if i < len(picked[kind])]
    return order


def _row(item: dict[str, Any], suite: str, level: str, row_id: str) -> dict[str, Any]:
    return {"id": row_id, "text": item["question_en"], "simulated_level": level, "level": level, "edits": [], "gold_concepts": [],
            "kgqa": {"suite": suite, "item": {k: item[k] for k in ("id", "type", "stratum", "gold", "question_en")}}}


def load_kgqa(suite: str, n: int | None = None, items: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Tutor-shaped rows. `kgqa_level` asks every question twice, once per level, the two rows next to each other."""
    chosen = select(suite, items)
    if suite == "kgqa_halluc":
        rows = [_row(it, suite, HALLUC_LEVEL, it["id"]) for it in chosen]
    else:
        rows = [_row(it, suite, lv, f"{it['id']}@{lv}") for it in chosen for lv in LEVELS]
    return rows[:n] if n else rows


def sample_sha256(rows: list[dict[str, Any]]) -> str:
    return hashlib.sha256(json.dumps([r["id"] for r in rows]).encode()).hexdigest()
