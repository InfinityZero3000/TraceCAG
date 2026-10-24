# REJECTED. Measured on MuSiQue n=150, budget 5, graph weight 3.0:
#   trim to anchor closure : F1 0.549 -> 0.524  (and no better than a fixed budget 3)
#   reorder, strongest last: F1 0.549 -> 0.519  (retrieved set identical)
# Neither loss is significant, neither is a gain. Removed from production.

# ── ACAC: Anchor-Closure Adaptive Context ─────────────────────────────────────
# Motivation, measured on MuSiQue (n=150, budget=5, graph ranker):
#   all_support rose +26.0 points over the PPR baseline while token-F1 moved
#   +1.8 (not significant). The reader converts "gold answer is in the window"
#   into a correct answer only 61% of the time, and precision@5 is 33.7%, so two
#   of every three passages it reads are distractors. Cuconasu et al. (SIGIR
#   2024) measure that a single high-scoring passage that does not contain the
#   answer costs up to 25% accuracy, and Liu et al. (TACL 2024) find reader
#   accuracy saturates long before retriever recall and is highest when the
#   relevant passage sits at an edge of the context.
#
# So ACAC spends the budget as a CEILING rather than a quota:
#   1. walk the ranked list, keeping a passage only while it still covers a
#      query anchor no kept passage covers yet;
#   2. stop at closure (every anchor covered) or at saturation (k consecutive
#      passages add no anchor) — never padding out to the budget;
#   3. emit the strongest passage LAST, adjacent to the question.
# Baselines cannot do step 1: a PPR score orders passages but says nothing about
# which part of the question a passage answers.

def _acac_enabled() -> bool:
    return _env_flag("TRACECAG_ACAC", False)


def apply_acac(
    *,
    question: str,
    selected: list[Dict[str, Any]],
    min_keep: int | None = None,
    patience: int | None = None,
    reorder: bool = True,
) -> list[Dict[str, Any]]:
    """Trim a ranked selection to its anchor-closure prefix, strongest passage last.

    Setting TRACECAG_ACAC_MIN_KEEP at or above the budget disables trimming and
    leaves only the recency reordering, which is how the two halves of the method
    are measured apart.
    """
    if min_keep is None:
        min_keep = max(1, _env_int("TRACECAG_ACAC_MIN_KEEP", 2))
    if patience is None:
        patience = max(0, _env_int("TRACECAG_ACAC_PATIENCE", 1))
    # Recency reordering applies even when there is nothing to trim, so both
    # early exits fall through to the single return at the end.
    anchors = _extract_query_anchors(question)
    if len(selected) <= min_keep or not anchors:
        return list(reversed(selected)) if (anchors and reorder) else list(selected)

    kept: list[Dict[str, Any]] = []
    covered: set[str] = set()
    misses = 0
    for item in selected:
        present = _anchors_present(
            anchors, str(item.get("title") or ""), str(item.get("text") or "")
        )
        if present - covered:
            kept.append(item)
            covered |= present
            misses = 0
        elif len(kept) < min_keep:
            kept.append(item)
        else:
            misses += 1
            if misses > patience:
                break
            kept.append(item)

    # Drop any trailing passage that covers no anchor at all: it was kept only by
    # the patience allowance and is exactly the "high score, no answer" distractor
    # Cuconasu et al. measure as harmful.
    while len(kept) > min_keep and not _anchors_present(
        anchors, str(kept[-1].get("title") or ""), str(kept[-1].get("text") or "")
    ):
        kept.pop()

    # Recency: the reader attends best to what sits next to the question.
    return list(reversed(kept)) if reorder else kept
