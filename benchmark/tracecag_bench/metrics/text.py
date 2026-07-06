from __future__ import annotations

from collections import Counter
import re


def normalize_answer(text: str) -> str:
    # Match the official SQuAD/HotpotQA normalize used by published baselines
    # (HippoRAG etc.): lowercase, DELETE punctuation (not replace with a space),
    # then drop articles, then collapse whitespace. Replacing punctuation with a
    # space split "U.S.A."→"u s a" and "rock'n'roll"→"rock n roll", and removing
    # articles before stripping punctuation exposed the trailing "a" in "U.S.A."
    # to the \ba\b rule — both systematically understated EM/F1 on punctuated
    # gold answers (e.g. "J.R.R. Tolkien" vs "JRR Tolkien" scored EM=0/F1=0.33).
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def exact_match(prediction: str, answers: tuple[str, ...]) -> float:
    normalized = normalize_answer(prediction)
    return float(any(normalized == normalize_answer(answer) for answer in answers))


def token_f1(prediction: str, answers: tuple[str, ...]) -> float:
    return max((_single_f1(prediction, answer) for answer in answers), default=0.0)


def _single_f1(prediction: str, answer: str) -> float:
    pred = normalize_answer(prediction).split()
    gold = normalize_answer(answer).split()
    if not pred or not gold:
        return float(pred == gold)
    common = sum((Counter(pred) & Counter(gold)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred)
    recall = common / len(gold)
    return 2 * precision * recall / (precision + recall)


def rouge_l(prediction: str, answers: tuple[str, ...]) -> float:
    return max((_single_rouge_l(prediction, answer) for answer in answers), default=0.0)


def _single_rouge_l(prediction: str, answer: str) -> float:
    pred = normalize_answer(prediction).split()
    gold = normalize_answer(answer).split()
    if not pred or not gold:
        return float(pred == gold)
    lcs = _lcs_length(pred, gold)
    if lcs == 0:
        return 0.0
    precision = lcs / len(pred)
    recall = lcs / len(gold)
    return 2 * precision * recall / (precision + recall)


def _lcs_length(a: list[str], b: list[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = [0] * (len(b) + 1)
    for token_a in a:
        current = [0]
        for j, token_b in enumerate(b, start=1):
            if token_a == token_b:
                current.append(previous[j - 1] + 1)
            else:
                current.append(max(previous[j], current[j - 1]))
        previous = current
    return previous[-1]
