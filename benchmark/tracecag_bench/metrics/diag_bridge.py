"""Row metrics and the exploratory linker of the diagnosis bridge, docs/TRACE_CAG.md 5.7.8. Pure functions, no model call.

`rc_*` score the root causes `RC(s)` against the frozen ERRANT map as gold (`gold_labels`, `gold_concepts` of the row).
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..datasets.wi_locness import DATA_DIR, sha256_file
from .tutor import correction_hit

LABEL_MAP_PATH = DATA_DIR / "diagnosis_label_map.json"
LABEL_MAP_SHA256 = "034ba554ef52117ea89083e4dd4c9b06af20fb9f31a2be8f911c5e8f71807324"


def load_label_map(path: Path = LABEL_MAP_PATH) -> dict[str, Any]:
    """The pinned map; refuses to load if its bytes are not the ones pinned in 5.7.8."""
    got = sha256_file(path)
    if got != LABEL_MAP_SHA256:
        raise RuntimeError(f"diagnosis_label_map.json changed after the pin: {got} != {LABEL_MAP_SHA256}")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_product_copy(label_map: Mapping[str, Any]) -> None:
    """The product keeps a copy of the map; the pinned file wins, a difference stops the run."""
    from api.services.trace_cag import nodes_v2

    problems = []
    if list(nodes_v2.DIAGNOSIS_LABELS.items()) != [(k, v["concept"]) for k, v in label_map["labels"].items()]:
        problems.append("DIAGNOSIS_LABELS")
    if {k: v for k, v in nodes_v2.DIAGNOSIS_LABEL_ALIASES.items()} != {k: v for k, v in label_map["aliases"].items() if not k.startswith("_")}:
        problems.append("DIAGNOSIS_LABEL_ALIASES")
    if dict(nodes_v2.DIAGNOSIS_RULE_ID_FIXES) != {k: v for k, v in label_map["rule_id_fixes"].items() if not k.startswith("_")}:
        problems.append("DIAGNOSIS_RULE_ID_FIXES")
    if problems:
        raise RuntimeError(f"the product copy differs from the pinned diagnosis_label_map.json: {problems}")


def link_targets(label_map: Mapping[str, Any]) -> list[str]:
    """The distinct concept ids the table points at, in table order (20)."""
    return list(dict.fromkeys(v["concept"] for v in label_map["labels"].values() if v["concept"]))


def dedupe(items: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(items))


# ── the exploratory linker: TF-IDF over the targets' own title + keywords ────────────────────────────────────────

_TOKEN = re.compile(r"[a-z0-9_']+")


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(str(text or "").lower()) if len(t) >= 3]   # like the product's index: "a" and "an" are lost


class TfidfLinker:
    """`type + explanation` -> at most one of the table's targets: the best TF-IDF cosine above 0 (earlier target wins a tie).

    Benchmark side only, never product code. The index is built over exactly the targets (title + keywords of each), mirroring
    `KnowledgeGraphServiceV3._build_tfidf_index`, so its blind spots (short tokens, explanations that use words no keyword has)
    are the product retriever's. It is the exploratory arm of the bridge and can never pass the gate.
    """

    def __init__(self, docs: Mapping[str, str]) -> None:
        self.ids = list(docs)
        tokenised = [_tokens(docs[i]) for i in self.ids]
        n = len(tokenised)
        df: dict[str, int] = {}
        for toks in tokenised:
            for t in set(toks):
                df[t] = df.get(t, 0) + 1
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}
        self.vectors = [self._vector(toks) for toks in tokenised]

    def _vector(self, toks: Sequence[str]) -> dict[str, float]:
        if not toks:
            return {}
        tf: dict[str, float] = {}
        for t in toks:
            tf[t] = tf.get(t, 0.0) + 1.0
        vec = {t: (c / len(toks)) * self.idf.get(t, 1.0) for t, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        return {t: v / norm for t, v in vec.items()} if norm else {}

    def link(self, text: str) -> str | None:
        query = self._vector([t for t in _tokens(text) if t in self.idf])
        best, best_score = None, 0.0
        for cid, vec in zip(self.ids, self.vectors):
            score = sum(w * vec.get(t, 0.0) for t, w in query.items())
            if score > best_score:
                best, best_score = cid, score
        return best

    def root_causes(self, errors: Sequence[Mapping[str, Any]]) -> list[str]:
        return dedupe([c for e in errors if (c := self.link(f"{e.get('type') or ''} {e.get('explanation') or ''}"))])


# ── scoring ──────────────────────────────────────────────────────────────────────────────────────────────────────

def label_recall(rc: Sequence[str], labels: Sequence[Mapping[str, Any]]) -> float:
    """Share of the sentence's ERRANT types with at least one accepted id in RC (kg_offline.label_recall with k=None)."""
    top = set(rc)
    return sum(bool(top & set(lab["accept"])) for lab in labels) / len(labels)


def rc_precision(rc: Sequence[str], gold: Sequence[str]) -> float | None:
    return len(set(rc) & set(gold)) / len(rc) if rc else None


def corrected_sentence(text: str, errors: Sequence[Mapping[str, Any]]) -> str:
    """The sentence as the diagnosis corrects it: the first occurrence (any case) of each span becomes its correction."""
    out = str(text)
    for e in errors:
        span = str(e.get("span") or "")
        if span:
            out = re.sub(re.escape(span), lambda _m, c=str(e.get("correction") or ""): c, out, count=1, flags=re.IGNORECASE)
    return out


def score_error_row(row: Mapping[str, Any], errors: Sequence[Mapping[str, Any]], rc: Sequence[str]) -> dict[str, Any]:
    labels = row["gold_labels"]
    return {
        "rc_recall": label_recall(rc, labels),
        "rc_precision": rc_precision(rc, row["gold_concepts"]),
        "rc_nonempty": bool(rc),
        "diag_correction_hit": correction_hit(corrected_sentence(row["text"], errors), row),
        "error_found": bool(errors),
        "label_hits": {lab["type"]: bool(set(rc) & set(lab["accept"])) for lab in labels},
    }


def score_clean_row(errors: Sequence[Mapping[str, Any]], rc: Sequence[str]) -> dict[str, Any]:
    return {"rc_nonempty": bool(rc), "error_found": bool(errors)}
