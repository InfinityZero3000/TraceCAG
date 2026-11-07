"""Tutor-response metrics, docs/TRACE_CAG.md 5.7.3.

Not `metrics/text.py`: its `normalize_answer` deletes a/an/the, and an article edit is exactly what `correction_hit`
has to see. Tokens here are the regex matches of the frozen definition, nothing is removed.
"""
from __future__ import annotations

import functools
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..datasets.wi_locness import DATA_DIR, FROZEN_SHA256, sha256_file

_TOKEN_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
MARKERS_PATH = DATA_DIR / "concept_mention_markers.json"


def tutor_tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(unicodedata.normalize("NFKC", str(text or "")).lower().replace("’", "'"))


def _contains(seq: Sequence[str], window: Sequence[str]) -> bool:
    n = len(window)
    return n > 0 and any(tuple(seq[i:i + n]) == tuple(window) for i in range(len(seq) - n + 1))


def _usable(row: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [e for e in row.get("edits") or () if e.get("status") == "mapped" and e.get("usable")]


def correction_hit(response: str, row: Mapping[str, Any]) -> float | None:
    """Usable edits whose corrected window appears contiguously in the response / usable edits; None on a sentence with none."""
    edits = _usable(row)
    if not edits:
        return None
    tokens = tutor_tokens(response)
    return sum(any(_contains(tokens, w) for w in e["windows"]) for e in edits) / len(edits)


def correction_any(response: str, row: Mapping[str, Any]) -> float | None:
    hit = correction_hit(response, row)
    return None if hit is None else float(hit > 0)


def load_markers(path: Path = MARKERS_PATH) -> dict[str, Any]:
    """The frozen marker file; refuses to load if its bytes are not the ones pinned in 5.7."""
    got = sha256_file(path)
    if got != FROZEN_SHA256["concept_mention_markers.json"]:
        raise RuntimeError(f"concept_mention_markers.json changed after the freeze: {got}")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _fold(text: str) -> str:
    return unicodedata.normalize("NFC", str(text or "")).lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')


@functools.lru_cache(maxsize=4096)
def _term_re(term: str) -> re.Pattern[str]:
    return re.compile(r"(?<!\w)" + r"\s+".join(re.escape(p) for p in _fold(term).split()) + r"(?!\w)")


def _named_terms(response: str, learner_text: str, terms: Sequence[str]) -> list[str]:
    reply, own = _fold(response), _fold(learner_text)
    return [t for t in terms if _term_re(t).search(reply) and not _term_re(t).search(own)]


def concept_mention(response: str, row: Mapping[str, Any], markers: Mapping[str, Any]) -> float | None:
    """1 when the reply names (by a frozen marker the learner did not write) the error type of any mapped edit."""
    types = {e["type"] for e in row.get("edits") or () if e.get("status") == "mapped"}
    if not types:
        return None
    terms = [t for ty in sorted(types) for t in markers["markers"].get(ty, ())]
    return float(bool(_named_terms(response, row.get("text", ""), terms)))


def any_marker(response: str, row: Mapping[str, Any], markers: Mapping[str, Any]) -> float:
    """Clean sentences: 1 when the reply names any error type at all (the false-alarm rate, `clean_marker_rate`)."""
    terms = [t for ts in markers["markers"].values() for t in ts]
    return float(bool(_named_terms(response, row.get("text", ""), terms)))


def score_row(response: str, row: Mapping[str, Any], markers: Mapping[str, Any]) -> dict[str, float | None]:
    return {
        "correction_hit": correction_hit(response, row),
        "correction_any": correction_any(response, row),
        "concept_mention": concept_mention(response, row, markers),
        "marker_any": any_marker(response, row, markers),
        "response_tokens": float(len(tutor_tokens(response))),
    }
