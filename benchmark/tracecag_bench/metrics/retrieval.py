from __future__ import annotations

import math
import re

CUTOFFS = (1, 3, 5, 10)
_BOOLEAN_GOLD = {"yes", "no", "true", "false"}


def retrieval_metrics(
    trace: list[dict],
    relevant_titles: tuple[str, ...],
    k: int = 5,
    gold_answers: tuple[str, ...] = (),
) -> dict[str, float]:
    relevant = {_norm(item) for item in relevant_titles if item}
    flags = [_is_relevant(item, relevant) for item in trace]
    total_relevant = len(relevant)
    result: dict[str, float] = {}

    for cutoff in CUTOFFS:
        selected = flags[:cutoff]
        hits = sum(selected)
        result[f"recall_at_{cutoff}"] = hits / total_relevant if total_relevant else 0.0
        result[f"precision_at_{cutoff}"] = hits / len(selected) if selected else 0.0
        # Top-k accuracy: at least one supporting passage surfaced.
        result[f"hit_at_{cutoff}"] = 1.0 if hits else 0.0
        # The multi-hop gate: a 2-hop question is only answerable when EVERY
        # supporting passage is in the reader's window. recall@k averages over
        # hops and so scores 0.5 for a question that is actually unanswerable —
        # this one is the metric that tracks end-to-end EM on bridge questions.
        result[f"all_support_at_{cutoff}"] = (
            1.0 if total_relevant and hits >= total_relevant else 0.0
        )

    ranked = flags[:k]
    result[f"mrr_at_{k}"] = next((1.0 / rank for rank, hit in enumerate(ranked, 1) if hit), 0.0)
    dcg = sum((1.0 if hit else 0.0) / math.log2(rank + 1) for rank, hit in enumerate(ranked, 1))
    ideal_count = min(total_relevant, k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    result[f"ndcg_at_{k}"] = dcg / idcg if idcg else 0.0

    running = 0
    precisions = []
    for rank, hit in enumerate(ranked, 1):
        if hit:
            running += 1
            precisions.append(running / rank)
    result[f"map_at_{k}"] = sum(precisions) / min(total_relevant, k) if total_relevant else 0.0

    # How much of the pool the reader actually saw. Without it a cutoff above
    # the window length reads as a real cutoff: with a 5-7 item trace,
    # recall_at_10 is recall over everything and precision_at_10 divides by the
    # window, not by 10.
    result["retrieved_count"] = float(len(trace))

    # Reader ceiling: EM is unreachable when the gold string never made it into
    # the retrieved window, no matter how good the reader is. Undefined for a
    # yes/no gold — the string is never in the passage, so a boolean question
    # scored 0 here however well the reader reasoned, and mixing those zeros in
    # dragged the mean down by the boolean share of the split (9-25% here). The
    # key is omitted rather than set to 0 so the mean is taken over the
    # questions the metric actually applies to.
    spans = tuple(gold for gold in gold_answers if gold and _squash(gold) not in _BOOLEAN_GOLD)
    if spans:
        window = " ".join(str(item.get("text") or "") for item in trace[:k])
        result[f"answer_in_context_at_{k}"] = (
            1.0 if any(_contains(window, gold) for gold in spans) else 0.0
        )

    return result


def _contains(haystack: str, needle: str) -> bool:
    return _squash(needle) in _squash(haystack)


def _squash(value: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", "", value.lower()).split())


def _is_relevant(item: dict, relevant: set[str]) -> bool:
    if "is_relevant" in item:
        return bool(item["is_relevant"])
    return _norm(str(item.get("title") or item.get("item_id") or "")) in relevant


def _norm(value: str) -> str:
    return " ".join(value.lower().split())
