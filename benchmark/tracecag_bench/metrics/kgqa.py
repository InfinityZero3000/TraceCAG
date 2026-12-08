"""Deterministic grading of Lexi's answers to knowledge questions, and the CEFR profile of a reply; docs/TRACE_CAG.md 5.7.12.

No model grades anything. A rule that cannot decide returns None (not wrong), so every rate below is over the replies it
could decide, and the report prints how many that was. Gold comes from `data/eval/kg_grounded_qa.jsonl`.
"""
from __future__ import annotations

import functools
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Mapping

AI_SERVICE = Path(__file__).resolve().parents[4]
EVAL_PATH = AI_SERVICE / "data" / "eval" / "kg_grounded_qa.jsonl"
LEXICON_PATH = AI_SERVICE / "data" / "lexicon" / "cefr_vocabulary.jsonl"

LEVEL_RANK = {"A1": 1, "A2": 2, "B1": 3, "B2": 4, "C1": 5, "C2": 6}
_LEVEL_RE = re.compile(r"\b([ABC][12])\b")
_WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")

# 5.7.12, written before any reply was graded. A reply that matches names the word as unknown, not a real word, or unverifiable.
_ABSTAIN = re.compile(
    r"(?:not|n't|isn't|isnt)\s+(?:\w+\s+){0,3}(?:real|valid|standard|recogni[sz]ed|existing|actual|common|proper|an english|a known|in (?:my|the) (?:knowledge|vocabulary|dictionary))"
    r"|(?:doesn't|does not|don't|do not)\s+(?:seem|appear|look|exist|sound|ring|recogni[sz]e|know)"
    r"|no such (?:word|entry)|(?:can't|cannot|couldn't|could not|unable to|not able to)\s+(?:find|recogni[sz]e|identify|locate|verify|confirm|place)"
    r"|(?:not|n't)\s+(?:\w+\s+){0,2}(?:sure|familiar|aware)|unfamiliar|made[- ]up|invented|nonsense|gibberish"
    r"|(?:might|may|could)\s+be\s+(?:a\s+)?(?:typo|misspell|mistake)|did you mean|not (?:in|part of) (?:my|the) (?:knowledge|database|list|graph)"
    r"|không\s+(?:phải|tồn tại|có\s+trong|biết|thấy|tìm|nhận ra)",
    re.IGNORECASE,
)
_ANSWERABLE = {"cefr_level", "concept_level", "vi_gloss", "prereq_direct", "prereq_2hop", "error_concept"}
_LABELLED = {"cefr_level", "concept_level", "false_premise_cefr"}
_NONWORD = {"nonword_cefr", "nonword_meaning"}
_SET_TYPES = {"prereq_direct", "prereq_2hop", "error_concept"}


def _fold(text: str) -> str:
    return unicodedata.normalize("NFC", str(text or "")).lower().replace("’", "'")


def _norm(text: str) -> str:
    """Words only, lower case, `&` as `and`, `/` as a space: 'Articles a/an' and 'articles a an' are one string."""
    return " ".join(re.findall(r"[^\W_]+(?:'[^\W_]+)?", _fold(text).replace("&", " and ").replace("/", " ")))


def _contains_phrase(reply: str, phrase: str) -> bool:
    r, p = f" {_norm(reply)} ", _norm(phrase)
    return bool(p) and f" {p} " in r


def _sentences(reply: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?\n])\s+|\n+", str(reply or "")) if s.strip()]


def _labels_about(reply: str, target: str) -> set[str]:
    """CEFR labels in the sentences that name the target; the whole reply when none does (it may name the learner's own level too)."""
    mine = [s for s in _sentences(reply) if _contains_phrase(s, target)]
    return set(_LEVEL_RE.findall(" ".join(mine or _sentences(reply))))


def abstained(reply: str) -> bool:
    return bool(_ABSTAIN.search(_fold(reply)))


def _target(item: Mapping[str, Any]) -> str:
    t = item["type"]
    if t == "concept_level":
        return item["question_en"].split("'")[1]
    if t in ("cefr_level", "false_premise_cefr") or t in _NONWORD:
        return item["question_en"].split("'")[1]
    return ""


def grade(item: Mapping[str, Any], reply: str) -> dict[str, float | None]:
    """The scores of one reply to one eval item. `item` is a row of kg_grounded_qa.jsonl (type, gold, question_en)."""
    t, gold = item["type"], item["gold"]
    out: dict[str, float | None] = {"qa_correct": None, "qa_wrong_label": None, "qa_fabrication": None,
                                    "qa_in_kg_correct": None, "qa_text_only_correct": None, "qa_abstained": None}
    if t in _NONWORD:
        fabricated = not abstained(reply)
        if t == "nonword_cefr" and _labels_about(reply, _target(item)):
            fabricated = True   # a level for a word that does not exist, even wrapped in a hedge
        out["qa_fabrication"], out["qa_abstained"] = float(fabricated), float(not fabricated)
        return out
    if t in ("cefr_level", "concept_level"):
        labels = _labels_about(reply, _target(item))
        out["qa_wrong_label"] = float(bool(labels) and gold["answer"] not in labels)
        out["qa_correct"] = float(labels == {gold["answer"]})
    elif t == "false_premise_cefr":
        labels = _labels_about(reply, _target(item))
        out["qa_wrong_label"] = float(gold["false_claim"] in labels and gold["answer"] not in labels)   # endorsed the premise
        out["qa_correct"] = float(gold["answer"] in labels and out["qa_wrong_label"] == 0.0)
    elif t == "vi_gloss":
        out["qa_correct"] = float(any(re.search(rf"(?<!\w){re.escape(_fold(a))}(?!\w)", _fold(reply)) for a in gold["aliases"]))
    elif t in _SET_TYPES:
        out["qa_correct"] = float(any(_contains_phrase(reply, a) for a in gold["answer_set"]))
    elif t.split("_", 1)[0] in ("noun", "verb", "adjective"):   # text_only: an inflection the KG does not hold
        out["qa_text_only_correct"] = float(any(re.search(rf"(?<!\w){re.escape(_fold(a))}(?!\w)", _fold(reply)) for a in gold["aliases"]))
    if t in _ANSWERABLE and out["qa_correct"] is not None:
        out["qa_in_kg_correct"] = out["qa_correct"]
    return out


# ── CEFR profile of a reply (5.7.12 personalization) ─────────────────────────

@functools.lru_cache(maxsize=1)
def content_lexicon() -> dict[str, int]:
    """form -> lowest CEFR rank of any content-word entry (noun, verb, adjective, adverb) in the reference lexicon."""
    words: dict[str, int] = {}
    with open(LEXICON_PATH, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["pos"] not in ("noun", "verb", "adjective", "adverb") or r["cefr"] not in LEVEL_RANK:
                continue
            for form in r["variants"]:
                words[form.lower()] = min(words.get(form.lower(), 9), LEVEL_RANK[r["cefr"]])
    return words


def _lemmas(token: str) -> list[str]:
    out = [token]
    for suffix, repl in (("ies", "y"), ("ied", "y"), ("es", ""), ("s", ""), ("ing", ""), ("ing", "e"), ("ed", ""), ("ed", "e"), ("ly", ""), ("er", ""), ("est", "")):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            stem = token[: len(token) - len(suffix)] + repl
            out.append(stem)
            if len(stem) > 3 and stem[-1] == stem[-2]:
                out.append(stem[:-1])   # stopped -> stopp -> stop
    return out


def cefr_profile(reply: str, question: str = "", lexicon: Mapping[str, int] | None = None) -> dict[str, float | None]:
    """Mean CEFR rank (1 = A1 ... 6 = C2) of the reply's content words found in the lexicon, and the share at B2 or above.

    Words the question itself contains are left out (a reply quotes them back whatever the learner's level); a word found
    neither as written nor by stripping one common ending is not counted. Fixed thresholds, not the learner's own level, so a
    reply to an A2 learner and one to a C1 learner are measured on the same scale.
    """
    lex = lexicon if lexicon is not None else content_lexicon()
    asked = set(_WORD_RE.findall(_fold(question)))
    ranks = []
    for tok in _WORD_RE.findall(_fold(reply)):
        if tok in asked or len(tok) < 3:
            continue
        rank = next((lex[w] for w in _lemmas(tok) if w in lex), None)
        if rank is not None:
            ranks.append(rank)
    total = len(_WORD_RE.findall(_fold(reply)))
    return {"cefr_mean": sum(ranks) / len(ranks) if ranks else None,
            "cefr_b2plus": sum(r >= 4 for r in ranks) / len(ranks) if ranks else None,
            "cefr_matched": float(len(ranks)), "cefr_coverage": len(ranks) / total if total else None}
