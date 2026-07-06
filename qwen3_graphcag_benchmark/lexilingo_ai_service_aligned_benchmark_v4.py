#!/usr/bin/env python3
"""
LexiLingo AI-service aligned GraphCAG benchmark runner v4.

This script is designed for Google Colab and follows the ai-service architecture more closely:

Repo-aligned flow
-----------------
input -> cache gate (optional benchmark cache) -> KG expansion -> selective retrieval -> grounded generation

It avoids the incorrect "full knowledge_prefix stuffing" setup. Both CAG and GraphCAG use selected evidence
under a token budget. v4 also adds task-aware retrieval routing and task-specific metrics:
- CAG_SELECTIVE: selected evidence flattened as plain text context.
- GraphCAG: selected evidence represented as linked concepts + graph triples + evidence trace.

Compared variants
-----------------
B1_Qwen3_Base
B2_Qwen3_LoRA
B3_Qwen3_CAG_SELECTIVE
B4_Qwen3_LoRA_CAG_SELECTIVE
OURS_Qwen3_LoRA_GraphCAG

Typical Colab usage
-------------------
python /content/drive/MyDrive/qwen3_graphcag_benchmark/lexilingo_ai_service_aligned_benchmark.py \
  --project_dir /content/drive/MyDrive/qwen3_graphcag_benchmark \
  --eval_file eval_questions.jsonl \
  --nodes nodes.json \
  --edges edges.json \
  --entity_cards entity_cards.json \
  --quadruples quadruples.json \
  --knowledge_prefix knowledge_prefix.txt \
  --lora_path qwen3_lora_english \
  --max_new_tokens 256 \
  --limit 10

Create eval file from preprocessed_dataset.jsonl:
python /content/drive/MyDrive/qwen3_graphcag_benchmark/lexilingo_ai_service_aligned_benchmark.py \
  --project_dir /content/drive/MyDrive/qwen3_graphcag_benchmark \
  --create_eval_from_preprocessed preprocessed_dataset.jsonl \
  --eval_file eval_questions.jsonl \
  --eval_sample_size 100
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
from tqdm import tqdm

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
except Exception:  # pragma: no cover
    torch = None
    AutoModelForCausalLM = None
    AutoTokenizer = None

try:
    from peft import PeftModel
except Exception:  # pragma: no cover
    PeftModel = None


# =============================================================================
# Small utilities
# =============================================================================

def is_notebook_runtime() -> bool:
    return any(k in sys.modules for k in ("ipykernel", "google.colab"))


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def normalize_space(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def tokenize(text: Any) -> List[str]:
    return re.findall(r"[a-zA-ZÀ-ỹ0-9_'-]+", str(text or "").lower())


def token_set(text: Any) -> set[str]:
    return set(tokenize(text))


def approx_tokens(text: Any) -> int:
    return len(re.findall(r"\w+|[^\w\s]", str(text or ""), flags=re.UNICODE))


def safe_float(x: Any, default: float = 0.0) -> float:
    try:
        if x is None:
            return default
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return default
        return v
    except Exception:
        return default


def read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        return json.load(f)


def read_text(path: Path, default: str = "") -> str:
    if not path.exists():
        return default
    return path.read_text(encoding="utf-8", errors="ignore")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def stable_hash(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def boolish(x: Any) -> bool:
    if isinstance(x, bool):
        return x
    return str(x).strip().lower() in {"1", "true", "yes", "on"}


def package_version(name: str) -> Optional[str]:
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


def version_tuple(v: Optional[str]) -> Tuple[int, ...]:
    if not v:
        return tuple()
    return tuple(int(x) for x in re.findall(r"\d+", v)[:3])


# =============================================================================
# Path resolver for Colab Drive
# =============================================================================

@dataclass
class PathResolver:
    project_dir: Path

    def resolve(self, value: str | Path) -> Path:
        p = Path(value)
        return p if p.is_absolute() else self.project_dir / p

    @staticmethod
    def from_arg(project_dir: str) -> "PathResolver":
        if project_dir:
            return PathResolver(Path(project_dir).expanduser().resolve())
        return PathResolver(Path.cwd().resolve())

    def print_status(self, paths: Dict[str, Path]) -> None:
        print(f"[PathResolver] project_dir = {self.project_dir}")
        print("[PathResolver] resolved important paths:")
        for name, path in paths.items():
            print(f"  - {name:18}: {path} -> {'OK' if path.exists() else 'MISSING'}")


# =============================================================================
# Eval data
# =============================================================================

@dataclass
class EvalItem:
    id: str
    task: str
    question: str
    reference: str = ""
    expected_keywords: List[str] = field(default_factory=list)
    evidence_entities: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def from_dict(d: Dict[str, Any], idx: int) -> "EvalItem":
        known = {"id", "task", "question", "reference", "expected_keywords", "evidence_entities"}
        question = d.get("question") or d.get("input") or d.get("text") or d.get("prompt") or ""
        return EvalItem(
            id=str(d.get("id") or f"eval_{idx:05d}"),
            task=str(d.get("task") or "comprehensive_analysis"),
            question=str(question),
            reference=str(d.get("reference") or d.get("answer") or ""),
            expected_keywords=list(d.get("expected_keywords") or []),
            evidence_entities=list(d.get("evidence_entities") or []),
            metadata={k: v for k, v in d.items() if k not in known},
        )


def load_eval_items(path: Path, limit: int = 0, offset: int = 0) -> List[EvalItem]:
    rows = read_jsonl(path)
    items = [EvalItem.from_dict(row, idx) for idx, row in enumerate(rows)]
    items = [x for x in items if x.question.strip()]
    offset = max(0, int(offset or 0))
    if offset:
        items = items[offset:]
    if limit > 0:
        items = items[:limit]
    if not items:
        raise ValueError(f"No valid eval items found in {path}; offset={offset}, limit={limit}")
    return items


def infer_task(raw: str) -> str:
    s = str(raw or "").lower()
    if "grammar" in s:
        return "grammar_correction"
    if "vocab" in s:
        return "vocabulary_classification"
    if "dialog" in s or "conversation" in s:
        return "dialogue_response"
    if "fluency" in s:
        return "fluency_scoring"
    if "course" in s or "qa" in s:
        return "retrieval_qa"
    return "comprehensive_analysis"


def create_eval_from_preprocessed(input_path: Path, output_path: Path, sample_size: int, seed: int) -> None:
    """
    Create eval_questions.jsonl from preprocessed_dataset.jsonl.

    v4 policy:
    - `question` stores the raw learner/input text, not a full task instruction.
    - gold task-specific fields are preserved in metadata so metrics can evaluate
      fluency_score, CEFR level, corrected sentence, and response quality more fairly.
    - `evidence_entities` remains empty by default because it requires a curated set.
      You can later add entity ids for a GraphCAG-specific retrieval benchmark.
    """
    random.seed(seed)
    rows = read_jsonl(input_path)

    def get_text(item: Dict[str, Any]) -> str:
        for key in ("input", "question", "text", "sentence", "prompt", "source_text"):
            val = item.get(key)
            if val:
                return str(val)
        return json.dumps(item, ensure_ascii=False)

    def output_to_reference(output: Any) -> str:
        if isinstance(output, dict):
            # Keep a compact natural-language target for text overlap metrics.
            for k in ("corrected", "response", "answer", "reasoning", "explanation", "label"):
                if output.get(k):
                    return str(output[k])
            return json.dumps(output, ensure_ascii=False)
        return "" if output is None else str(output)

    def keywords(ref: str, max_n: int = 6) -> List[str]:
        stop = {
            "this", "that", "with", "from", "there", "their", "because", "which",
            "should", "would", "could", "about", "english", "sentence", "response",
            "learner", "grammar", "correct", "natural", "structure", "clear", "fluent",
        }
        out: List[str] = []
        for tok in tokenize(ref):
            if len(tok) >= 5 and tok not in stop and tok not in out:
                out.append(tok)
            if len(out) >= max_n:
                break
        return out

    def extract_gold_fields(output: Any, task: str) -> Dict[str, Any]:
        gold: Dict[str, Any] = {}
        if isinstance(output, dict):
            # Fluency
            for k in ("fluency_score", "score", "fluency"):
                if k in output:
                    gold["gold_fluency_score"] = safe_float(output.get(k), float("nan"))
                    break
            # Vocabulary / CEFR
            for k in ("level", "vocabulary_level", "cefr", "cefr_level"):
                if output.get(k):
                    gold["gold_level"] = str(output.get(k)).strip()
                    break
            # Grammar
            for k in ("corrected", "corrected_sentence"):
                if output.get(k):
                    gold["gold_corrected"] = str(output.get(k)).strip()
                    break
            # Dialogue / response
            for k in ("response", "answer"):
                if output.get(k):
                    gold["gold_response"] = str(output.get(k)).strip()
                    break
            # Preserve full gold object for later audits.
            gold["gold_output"] = output
        else:
            gold["gold_output"] = output
        return gold

    eval_rows: List[Dict[str, Any]] = []
    for idx, item in enumerate(rows):
        task = infer_task(item.get("task") or item.get("domain") or item.get("type"))
        raw_text = strip_task_wrapper(get_text(item))
        output_obj = item.get("output", item.get("answer", item.get("label", "")))
        reference = output_to_reference(output_obj)
        meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
        gold_fields = extract_gold_fields(output_obj, task)

        eval_rows.append({
            "id": f"eval_{idx:05d}",
            "task": task,
            "question": raw_text,
            "reference": reference,
            "expected_keywords": keywords(reference),
            "evidence_entities": [],
            "source": meta.get("source") or item.get("source") or "",
            "original_index": meta.get("index", idx),
            **gold_fields,
        })

    random.shuffle(eval_rows)
    if sample_size > 0:
        eval_rows = eval_rows[:sample_size]
    write_jsonl(output_path, eval_rows)
    print(f"Created {output_path} with {len(eval_rows)} examples")


# =============================================================================
# GraphCAG selective evidence index
# =============================================================================

@dataclass
class GraphNode:
    id: str
    label: str
    type: str = ""
    aliases: List[str] = field(default_factory=list)
    description: str = ""
    properties: Dict[str, Any] = field(default_factory=dict)

    def all_names(self) -> List[str]:
        return [self.id, self.label, *self.aliases]

    def text(self) -> str:
        return normalize_space(f"{self.id} {self.label} {self.type} {' '.join(self.aliases)} {self.description} {json.dumps(self.properties, ensure_ascii=False)}")


@dataclass
class EvidenceFact:
    source: str
    relation: str
    target: str
    evidence: str = ""
    source_id: str = ""
    confidence: float = 1.0
    uncertain: bool = False
    domain: str = ""
    origin: str = ""

    def text(self, nodes: Dict[str, GraphNode]) -> str:
        def label(x: str) -> str:
            return nodes[x].label if x in nodes else x
        return normalize_space(f"{label(self.source)} {self.source} {self.relation} {label(self.target)} {self.target} {self.evidence} {self.domain} {self.source_id}")


class SelectiveKnowledgeIndex:
    """Budgeted KG retrieval similar to ai-service: KG expansion -> evidence ranking -> compact context."""

    RELATION_WEIGHTS = {
        "corrected_to": 1.35,
        "defined_as": 1.25,
        "example_sentence": 1.20,
        "has_error_pattern": 1.15,
        "confused_with": 1.20,
        "has_cefr_level": 1.05,
        "part_of_speech": 1.00,
        "requires": 1.10,
        "prerequisite_of": 1.10,
        "belongs_to_domain": 0.85,
        "related_to": 0.55,
    }

    GENERIC_ENTITY_IDS = {
        "vocabulary:person1", "vocabulary:person2", "concept:human", "concept:person",
        "concept:fluencyscore", "errorpattern:this_is_the_problem_that_youll_beat_the_competition_more_easily_the_sooner_you_solve",
    }

    def __init__(
        self,
        nodes_path: Path,
        edges_path: Path,
        entity_cards_path: Path,
        quadruples_path: Path,
        knowledge_prefix_path: Optional[Path] = None,
        *,
        min_confidence: float = 0.8,
        include_uncertain: bool = False,
        max_entities: int = 8,
        max_facts: int = 12,
        hops: int = 1,
        context_token_budget: int = 900,
        allowed_domains: Optional[Sequence[str]] = None,
        prefix_max_lines: int = 40000,
    ) -> None:
        self.nodes_path = nodes_path
        self.edges_path = edges_path
        self.entity_cards_path = entity_cards_path
        self.quadruples_path = quadruples_path
        self.knowledge_prefix_path = knowledge_prefix_path
        self.min_confidence = min_confidence
        self.include_uncertain = include_uncertain
        self.max_entities = max_entities
        self.max_facts = max_facts
        self.hops = max(0, min(int(hops), 2))
        self.context_token_budget = context_token_budget
        self.allowed_domains = {x.strip().lower() for x in (allowed_domains or []) if x.strip()}
        self.prefix_max_lines = prefix_max_lines

        self.nodes: Dict[str, GraphNode] = {}
        self.cards: Dict[str, Dict[str, Any]] = {}
        self.facts: List[EvidenceFact] = []
        self.adj: Dict[str, List[EvidenceFact]] = defaultdict(list)
        self.alias_index: Dict[str, set[str]] = defaultdict(set)
        self.entity_text: Dict[str, str] = {}
        self.prefix_lines: List[str] = []

        self._load()

    def _load(self) -> None:
        self._load_nodes(read_json(self.nodes_path, []))
        self._load_cards(read_json(self.entity_cards_path, {}))
        self._load_edges(read_json(self.edges_path, []), origin="edges_json")
        self._load_quadruples(read_json(self.quadruples_path, []))
        self._load_prefix()
        self._build_indexes()

    def _domain_allowed(self, domain: str) -> bool:
        if not self.allowed_domains:
            return True
        d = str(domain or "").strip().lower()
        return not d or d in self.allowed_domains

    def _fact_allowed(self, confidence: float, uncertain: bool, domain: str) -> bool:
        if confidence < self.min_confidence:
            return False
        if uncertain and not self.include_uncertain:
            return False
        if not self._domain_allowed(domain):
            return False
        return True

    def _load_nodes(self, raw: Any) -> None:
        iterable = raw.values() if isinstance(raw, dict) else raw if isinstance(raw, list) else []
        for item in iterable:
            if not isinstance(item, dict):
                continue
            node_id = normalize_space(item.get("id") or item.get("name") or item.get("label"))
            if not node_id:
                continue
            aliases = item.get("aliases") or []
            if isinstance(aliases, str):
                aliases = [aliases]
            self.nodes[node_id] = GraphNode(
                id=node_id,
                label=normalize_space(item.get("label") or item.get("name") or node_id),
                type=normalize_space(item.get("type") or ""),
                aliases=[normalize_space(x) for x in aliases if normalize_space(x)],
                description=normalize_space(item.get("description") or ""),
                properties=item.get("properties") if isinstance(item.get("properties"), dict) else {},
            )

    def _load_cards(self, raw: Any) -> None:
        if isinstance(raw, dict):
            iterator = raw.items()
        elif isinstance(raw, list):
            iterator = []
            for x in raw:
                if isinstance(x, dict):
                    iterator.append((x.get("id") or x.get("name") or x.get("label"), x))
        else:
            iterator = []
        for key, val in iterator:
            if not key:
                continue
            card_id = normalize_space(key)
            if isinstance(val, str):
                val = {"id": card_id, "label": card_id, "description": val}
            if not isinstance(val, dict):
                continue
            self.cards[card_id] = val
            if card_id not in self.nodes:
                aliases = val.get("aliases") or []
                if isinstance(aliases, str):
                    aliases = [aliases]
                self.nodes[card_id] = GraphNode(
                    id=card_id,
                    label=normalize_space(val.get("label") or val.get("name") or card_id),
                    type=normalize_space(val.get("type") or ""),
                    aliases=[normalize_space(x) for x in aliases if normalize_space(x)],
                    description=normalize_space(val.get("description") or ""),
                    properties=val.get("properties") if isinstance(val.get("properties"), dict) else {},
                )
            # literal properties as evidence facts
            for lp in val.get("literal_properties") or []:
                if not isinstance(lp, dict):
                    continue
                conf = safe_float(lp.get("confidence"), 1.0)
                uncertain = boolish(lp.get("uncertain"))
                if not self._fact_allowed(conf, uncertain, ""):
                    continue
                relation = normalize_space(lp.get("relation") or "defined_as")
                value = normalize_space(lp.get("value") or lp.get("evidence"))
                evidence = normalize_space(lp.get("evidence") or value)
                if value and card_id != value:
                    self.facts.append(EvidenceFact(card_id, relation, value, evidence, normalize_space(lp.get("source_id") or ""), conf, uncertain, "", "entity_card_literal"))
            for rel in val.get("relations") or []:
                if not isinstance(rel, dict):
                    continue
                conf = safe_float(rel.get("confidence"), 1.0)
                uncertain = boolish(rel.get("uncertain"))
                if not self._fact_allowed(conf, uncertain, ""):
                    continue
                if rel.get("type") == "incoming":
                    src = normalize_space(rel.get("source") or rel.get("source_label"))
                    tgt = card_id
                else:
                    src = card_id
                    tgt = normalize_space(rel.get("target") or rel.get("target_label"))
                relation = normalize_space(rel.get("relation") or "related_to")
                if src and tgt and src != tgt:
                    self.facts.append(EvidenceFact(src, relation, tgt, normalize_space(rel.get("evidence") or ""), normalize_space(rel.get("source_id") or ""), conf, uncertain, "", "entity_card_relation"))

    def _load_edges(self, raw: Any, origin: str) -> None:
        if not isinstance(raw, list):
            return
        for item in raw:
            if not isinstance(item, dict):
                continue
            src = normalize_space(item.get("source") or item.get("subject") or item.get("from"))
            tgt = normalize_space(item.get("target") or item.get("object") or item.get("to"))
            rel = normalize_space(item.get("relation") or item.get("predicate") or item.get("type"))
            conf = safe_float(item.get("confidence"), 1.0)
            uncertain = boolish(item.get("uncertain"))
            domain = normalize_space(item.get("domain") or "")
            if not src or not tgt or not rel or src == tgt:
                continue
            if not self._fact_allowed(conf, uncertain, domain):
                continue
            self.facts.append(EvidenceFact(src, rel, tgt, normalize_space(item.get("evidence") or item.get("text") or item.get("description") or ""), normalize_space(item.get("source_id") or item.get("source_doc") or item.get("doc") or ""), conf, uncertain, domain, origin))

    def _load_quadruples(self, raw: Any) -> None:
        if not isinstance(raw, list):
            return
        for q in raw:
            if not isinstance(q, dict):
                continue
            ctx = q.get("context") if isinstance(q.get("context"), dict) else {}
            src = normalize_space(q.get("subject") or q.get("s"))
            rel = normalize_space(q.get("relation") or q.get("predicate") or q.get("r"))
            tgt = normalize_space(q.get("object") or q.get("o"))
            evidence = normalize_space(q.get("evidence") or q.get("source_text") or q.get("text") or ctx.get("evidence") or "")
            source_id = normalize_space(q.get("source_id") or ctx.get("source_id") or "")
            conf = safe_float(q.get("confidence", ctx.get("confidence")), 1.0)
            uncertain = boolish(q.get("uncertain", ctx.get("uncertain", False)))
            domain = normalize_space(q.get("domain") or ctx.get("domain") or "")
            if not src or not rel or not tgt or src == tgt:
                continue
            if not self._fact_allowed(conf, uncertain, domain):
                continue
            self.facts.append(EvidenceFact(src, rel, tgt, evidence, source_id, conf, uncertain, domain, "quadruple"))

    def _load_prefix(self) -> None:
        if not self.knowledge_prefix_path or not self.knowledge_prefix_path.exists():
            return
        lines = []
        with self.knowledge_prefix_path.open("r", encoding="utf-8", errors="ignore") as f:
            for idx, line in enumerate(f):
                if idx >= self.prefix_max_lines:
                    break
                line = line.strip()
                if line:
                    lines.append(line)
        self.prefix_lines = lines

    def _build_indexes(self) -> None:
        for node_id, node in self.nodes.items():
            for name in node.all_names():
                norm = normalize_space(name).lower()
                if norm:
                    self.alias_index[norm].add(node_id)
            self.entity_text[node_id] = normalize_space(f"{node.text()} {json.dumps(self.cards.get(node_id, {}), ensure_ascii=False)}")
        dedup: Dict[Tuple[str, str, str, str], EvidenceFact] = {}
        for fact in self.facts:
            key = (fact.source, fact.relation, fact.target, fact.evidence[:120])
            old = dedup.get(key)
            if old is None or fact.confidence > old.confidence:
                dedup[key] = fact
        self.facts = list(dedup.values())
        for f in self.facts:
            self.adj[f.source].append(f)
            self.adj[f.target].append(f)

    def resolve_entity(self, value: str) -> str:
        if value in self.nodes:
            return value
        norm = normalize_space(value).lower()
        ids = self.alias_index.get(norm)
        return sorted(ids)[0] if ids else value

    def _score_entity(self, query: str, node_id: str, expected: set[str]) -> float:
        node = self.nodes.get(node_id)
        if not node:
            return 0.0
        q_tokens = token_set(query)
        if not q_tokens:
            return 0.0
        low_q = query.lower()
        exact_bonus = 0.0
        for name in node.all_names():
            n = normalize_space(name).lower()
            if n and n in low_q:
                exact_bonus = max(exact_bonus, 5.0)
        name_tokens = token_set(" ".join(node.all_names()))
        body_tokens = token_set(self.entity_text.get(node_id, ""))
        score = exact_bonus + 2.2 * len(q_tokens & name_tokens) + 0.12 * len(q_tokens & body_tokens)
        if node_id in expected or node.label in expected:
            score += 8.0
        if node_id in self.GENERIC_ENTITY_IDS:
            score *= 0.20
        # Very long sentence-like entities are often noisy unless exact match.
        if len(node.label.split()) > 14 and exact_bonus == 0:
            score *= 0.40
        return score

    def link_entities(self, query: str, expected_entities: Sequence[str]) -> List[Tuple[str, float]]:
        expected = {self.resolve_entity(e) for e in expected_entities}
        scored = []
        for node_id in self.nodes:
            s = self._score_entity(query, node_id, expected)
            if s > 0:
                scored.append((node_id, s))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[: self.max_entities]

    def _score_fact(self, query: str, fact: EvidenceFact, seeds: set[str], distance: int) -> Tuple[float, Dict[str, float]]:
        q_tokens = token_set(query)
        f_tokens = token_set(fact.text(self.nodes))
        body_overlap = len(q_tokens & f_tokens) / max(len(q_tokens), 1)
        title_tokens = token_set(f"{fact.source} {fact.target}")
        title_overlap = len(q_tokens & title_tokens) / max(len(q_tokens), 1)
        graph_signal = 1.0 if fact.source in seeds or fact.target in seeds else 0.0
        confidence = max(0.0, min(1.0, fact.confidence))
        relation_weight = self.RELATION_WEIGHTS.get(fact.relation, 0.75)
        distance_penalty = 1.0 / (1.0 + 0.35 * distance)
        generic_penalty = 0.25 if fact.source in self.GENERIC_ENTITY_IDS or fact.target in self.GENERIC_ENTITY_IDS else 0.0
        features = {
            "body_overlap": body_overlap,
            "title_overlap": title_overlap,
            "graph_signal": graph_signal,
            "confidence": confidence,
            "relation_weight": relation_weight,
            "external_penalty": generic_penalty,
        }
        score = (0.42 * body_overlap + 0.16 * title_overlap + 0.22 * graph_signal + 0.14 * confidence + 0.06 * (1.0 if fact.evidence else 0.0))
        score = max(0.0, score - generic_penalty) * relation_weight * distance_penalty
        return score, features

    def _expand_facts(self, query: str, linked: List[Tuple[str, float]]) -> List[Dict[str, Any]]:
        seeds = [x[0] for x in linked]
        seed_set = set(seeds)
        visited = set(seeds)
        q = deque([(seed, 0) for seed in seeds])
        candidates: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
        while q:
            cur, dist = q.popleft()
            if dist > self.hops:
                continue
            for fact in self.adj.get(cur, []):
                score, features = self._score_fact(query, fact, seed_set, dist)
                if score <= 0:
                    continue
                key = (fact.source, fact.relation, fact.target, fact.evidence[:120])
                item = {
                    "item_id": stable_hash(key),
                    "source": fact.source,
                    "source_label": self.nodes[fact.source].label if fact.source in self.nodes else fact.source,
                    "relation": fact.relation,
                    "target": fact.target,
                    "target_label": self.nodes[fact.target].label if fact.target in self.nodes else fact.target,
                    "evidence": fact.evidence,
                    "source_id": fact.source_id,
                    "confidence": fact.confidence,
                    "domain": fact.domain,
                    "origin": fact.origin,
                    "score": score,
                    "features": features,
                    "hop_distance": dist,
                    "text": self._fact_to_plain_text(fact),
                }
                old = candidates.get(key)
                if old is None or score > old["score"]:
                    candidates[key] = item
                if dist < self.hops:
                    for nxt in (fact.source, fact.target):
                        if nxt not in visited and nxt in self.nodes:
                            visited.add(nxt)
                            q.append((nxt, dist + 1))
        facts = list(candidates.values())
        facts.sort(key=lambda x: x["score"], reverse=True)
        return facts[: self.max_facts]

    def _fact_to_plain_text(self, fact: EvidenceFact) -> str:
        src = self.nodes[fact.source].label if fact.source in self.nodes else fact.source
        tgt = self.nodes[fact.target].label if fact.target in self.nodes else fact.target
        ev = f" Evidence: {fact.evidence}" if fact.evidence else ""
        sid = f" Source: {fact.source_id}" if fact.source_id else ""
        return f"{src} --{fact.relation}--> {tgt}.{ev}{sid}"

    def _select_prefix_lines(self, query: str, budget: int, max_lines: int = 8) -> List[Dict[str, Any]]:
        if not self.prefix_lines or budget <= 0:
            return []
        q_tokens = token_set(query)
        scored = []
        for idx, line in enumerate(self.prefix_lines):
            lt = token_set(line)
            overlap = len(q_tokens & lt)
            if overlap <= 0:
                continue
            score = overlap / max(len(q_tokens), 1)
            scored.append((score, idx, line))
        scored.sort(reverse=True, key=lambda x: x[0])
        out = []
        used = 0
        for score, idx, line in scored[: max_lines * 3]:
            cost = approx_tokens(line)
            if used + cost > budget:
                continue
            out.append({"item_id": f"prefix_{idx}", "text": line, "score": score, "rank": len(out) + 1, "origin": "prefix"})
            used += cost
            if len(out) >= max_lines:
                break
        return out

    def retrieve(self, query: str, expected_entities: Sequence[str] = ()) -> Dict[str, Any]:
        linked = self.link_entities(query, expected_entities)
        facts = self._expand_facts(query, linked)
        # small prefix fallback, selected only, never full prefix
        used_fact_tokens = sum(approx_tokens(f.get("text", "")) for f in facts)
        remaining = max(0, self.context_token_budget - used_fact_tokens)
        prefix_hits = self._select_prefix_lines(query, budget=min(remaining, self.context_token_budget // 3))
        return {
            "linked_entities": [
                {
                    "id": node_id,
                    "label": self.nodes[node_id].label,
                    "type": self.nodes[node_id].type,
                    "score": round(score, 4),
                }
                for node_id, score in linked
            ],
            "facts": facts,
            "prefix_hits": prefix_hits,
        }

    def build_context(self, query: str, expected_entities: Sequence[str] = (), mode: str = "graphcag") -> Tuple[str, List[Dict[str, Any]]]:
        bundle = self.retrieve(query, expected_entities)
        trace: List[Dict[str, Any]] = []
        parts: List[str] = []

        if mode == "graphcag":
            if bundle["linked_entities"]:
                parts.append("[LINKED CONCEPTS]")
                for ent in bundle["linked_entities"]:
                    node = self.nodes.get(ent["id"])
                    if not node:
                        continue
                    desc = node.description or str((self.cards.get(node.id) or {}).get("description") or "")
                    alias = ", ".join(node.aliases[:4])
                    line = f"- {node.label} ({node.id}, {node.type}, score={ent['score']})"
                    if alias:
                        line += f"; aliases: {alias}"
                    if desc:
                        line += f"; description: {desc}"
                    if approx_tokens("\n".join(parts + [line])) <= self.context_token_budget:
                        parts.append(line)
            if bundle["facts"]:
                parts.append("\n[GRAPH EVIDENCE]")
                for rank, fact in enumerate(bundle["facts"], start=1):
                    line = (
                        f"- ({fact['source_label']} | {fact['source']}) "
                        f"-[{fact['relation']}]-> ({fact['target_label']} | {fact['target']}); "
                        f"confidence={fact['confidence']:.2f}; source={fact['source_id'] or 'unknown'}"
                    )
                    if fact["evidence"]:
                        line += f"; evidence: {fact['evidence']}"
                    if approx_tokens("\n".join(parts + [line])) > self.context_token_budget:
                        break
                    fact = dict(fact)
                    fact["rank"] = rank
                    trace.append(fact)
                    parts.append(line)
            # prefix hits are fallback after graph evidence
            if bundle["prefix_hits"]:
                parts.append("\n[SELECTED TEXT EVIDENCE]")
                for hit in bundle["prefix_hits"]:
                    line = f"- {hit['text']}"
                    if approx_tokens("\n".join(parts + [line])) > self.context_token_budget:
                        break
                    parts.append(line)
        else:
            # CAG_SELECTIVE: use same selected evidence but flattened as text, no graph notation
            parts.append("[SELECTED KNOWLEDGE CONTEXT]")
            rank = 1
            for fact in bundle["facts"]:
                line = f"- {fact['text']}"
                if approx_tokens("\n".join(parts + [line])) > self.context_token_budget:
                    break
                f = dict(fact)
                f["rank"] = rank
                trace.append(f)
                rank += 1
                parts.append(line)
            for hit in bundle["prefix_hits"]:
                line = f"- {hit['text']}"
                if approx_tokens("\n".join(parts + [line])) > self.context_token_budget:
                    break
                parts.append(line)

        if len(parts) == 0 or (len(parts) == 1 and parts[0].startswith("[SELECTED")):
            return "No relevant evidence found.", trace
        return "\n".join(parts), trace

    def stats(self) -> Dict[str, Any]:
        return {
            "nodes": len(self.nodes),
            "facts": len(self.facts),
            "cards": len(self.cards),
            "prefix_lines_indexed": len(self.prefix_lines),
            "min_confidence": self.min_confidence,
            "include_uncertain": self.include_uncertain,
            "hops": self.hops,
            "context_token_budget": self.context_token_budget,
        }


# =============================================================================
# Qwen engine aligned with ai-service qwen_engine.py
# =============================================================================


def strip_task_wrapper(text: str) -> str:
    """Remove accidental benchmark instruction wrappers from older eval files."""
    t = str(text or "").strip()
    patterns = [
        r"^Evaluate the fluency of (?:this|the following) English (?:text|sentence)\.\s*Give feedback briefly:\s*",
        r"^Classify the vocabulary level and identify key vocabulary:\s*",
        r"^Identify and correct grammar errors in this English text:\s*",
        r"^Respond as an English tutor to this learner message:\s*",
        r"^Analyze this English-learning input comprehensively:\s*",
    ]
    for pat in patterns:
        t = re.sub(pat, "", t, flags=re.IGNORECASE | re.DOTALL).strip()
    return t

class LexiQwenEngine:
    def __init__(
        self,
        model_name: str,
        adapter_path: Optional[Path] = None,
        device: str = "auto",
        load_in_4bit: bool = False,
        load_in_8bit: bool = False,
        max_input_tokens: int = 4096,
    ) -> None:
        self.model_name = model_name
        self.adapter_path = adapter_path
        self.device = device
        self.load_in_4bit = load_in_4bit
        self.load_in_8bit = load_in_8bit
        self.max_input_tokens = max_input_tokens
        self.model = None
        self.tokenizer = None
        self.loaded = False

    def initialize(self) -> None:
        if self.loaded:
            return
        if torch is None or AutoModelForCausalLM is None or AutoTokenizer is None:
            raise RuntimeError("Install torch and transformers first.")
        if self.adapter_path is not None and PeftModel is None:
            raise RuntimeError("Install peft first.")
        if self.adapter_path is not None:
            # PEFT may fail if an old torchao exists. Make the message actionable instead of cryptic.
            tv = package_version("torchao")
            if tv and version_tuple(tv) < (0, 16, 0):
                raise RuntimeError(
                    f"Incompatible torchao=={tv}. Run: pip uninstall -y torchao ; then restart runtime. "
                    "This benchmark does not require torchao."
                )

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        kwargs: Dict[str, Any] = {"trust_remote_code": True}
        kwargs["device_map"] = {"": "cpu"} if self.device == "cpu" else self.device

        if self.load_in_4bit or self.load_in_8bit:
            if self.load_in_4bit:
                bv = package_version("bitsandbytes")
                if not bv or version_tuple(bv) < (0, 46, 1):
                    raise RuntimeError("4-bit requires bitsandbytes>=0.46.1. Run: pip install -U 'bitsandbytes>=0.46.1' and restart runtime.")
            from transformers import BitsAndBytesConfig
            if self.load_in_4bit:
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.float16,
                )
            else:
                kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        else:
            kwargs["torch_dtype"] = "auto"

        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)
        if self.adapter_path is not None:
            if not self.adapter_path.exists():
                raise FileNotFoundError(f"LoRA adapter path not found: {self.adapter_path}")
            self.model = PeftModel.from_pretrained(self.model, str(self.adapter_path))
        self.model.eval()
        self.loaded = True

    def unload(self) -> None:
        if self.model is not None:
            del self.model
        if self.tokenizer is not None:
            del self.tokenizer
        self.model = None
        self.tokenizer = None
        self.loaded = False
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def build_task_prompt(task: str, text: str, level: str = "B1", strategy: str = "positive_feedback", metadata: Optional[Dict[str, Any]] = None) -> str:
        """Task prompts aligned with LexiLingo ai-service, with prompt-echo prevention."""
        t = infer_task(task)
        metadata = metadata or {}
        text = strip_task_wrapper(text)
        history_list = metadata.get("conversation_history") or []
        history = ""
        if history_list:
            history = "\n".join([f"- {turn.get('role', 'user')}: {turn.get('text', turn.get('content', ''))}" for turn in history_list[-3:] if isinstance(turn, dict)])

        common_rules = """Output rules:
- Return ONLY the requested JSON object.
- Do NOT repeat the prompt, task description, context, or these rules.
- Do NOT include markdown fences.
- Use concise English inside JSON values unless Vietnamese explanation is explicitly required."""

        if t == "fluency_scoring":
            return f"""Task: fluency_scoring
Learner Level: {level}
Text to analyze: {text}

Assess fluency based on natural flow, coherence, word choice, sentence structure variety, and readability.
{common_rules}
JSON schema:
{{"fluency_score": 0.0, "reasoning": ""}}"""
        if t == "vocabulary_classification":
            return f"""Task: vocabulary_classification
Learner Level: {level}
Text to analyze: {text}

Classify the vocabulary level according to CEFR A2, B1, or B2. Identify key words that determine the level.
{common_rules}
JSON schema:
{{"level": "", "key_words": ["word1"], "reasoning": ""}}"""
        if t == "grammar_correction":
            return f"""Task: grammar_correction
Learner Level: {level}
Text to analyze: {text}

Identify and correct grammar errors in this text.
{common_rules}
JSON schema:
{{"corrected": "", "errors": [{{"error": "", "correction": "", "type": "", "explanation": ""}}]}}"""
        if t == "dialogue_response":
            hist = f"\nConversation History:\n{history}" if history else ""
            return f"""Task: dialogue_response
Learner Level: {level}
Strategy: {strategy}
Learner message: {text}
{hist}

You are Lexi, an AI English tutor. Respond using the {strategy} strategy.
{common_rules}
JSON schema:
{{"response": "", "strategy": "{strategy}", "pedagogical_goal": ""}}"""
        return f"""Task: comprehensive_analysis
Learner Level: {level}
Text to analyze: {text}

Perform a comprehensive English-learning analysis:
1. Fluency scoring from 0.0 to 1.0
2. Vocabulary level classification A2/B1/B2
3. Grammar error detection and correction
4. Supportive tutor response
{common_rules}
JSON schema:
{{"fluency_score": 0.0, "vocabulary_level": "", "grammar": {{"corrected": "", "errors": []}}, "response": "", "confidence": 0.0}}"""

    @staticmethod
    def build_grounded_prompt(item: EvalItem, context: str, mode: str, level: str, strategy: str) -> str:
        label = "Graph Knowledge Context" if mode == "graphcag" else "Selected Knowledge Context"
        base = LexiQwenEngine.build_task_prompt(item.task, item.question, level, strategy, item.metadata)
        return f"""System role: You are Lexi, an expert English tutor for LexiLingo.

Grounding policy:
- Use the provided {label} only as supporting evidence.
- Do not copy evidence text unless it is directly useful.
- If the user asks a course-specific question and the context has no support, answer inside JSON with: "Không có bằng chứng trong dữ liệu."
- Do NOT repeat the context, the task prompt, section labels, or instructions.
- Return ONLY the JSON object requested by the task.

{label}:
{context.strip()}

Task to perform:
{base}"""

    def generate(self, prompt: str, max_new_tokens: int, temperature: float, top_p: float) -> Tuple[str, Dict[str, Any]]:
        if not self.loaded:
            self.initialize()
        assert self.model is not None and self.tokenizer is not None

        # Qwen3 performs better with chat template than with a raw completion prompt.
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                text_prompt = self.tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": "You are Lexi, an English-learning assistant. Return only the requested JSON object. Do not echo prompts or context."},
                        {"role": "user", "content": prompt},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                text_prompt = self.tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": "You are Lexi, an English-learning assistant. Return only the requested JSON object. Do not echo prompts or context."},
                        {"role": "user", "content": prompt},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
        else:
            text_prompt = prompt

        inputs = self.tokenizer(text_prompt, return_tensors="pt", truncation=True, max_length=self.max_input_tokens).to(self.model.device)
        input_tokens = int(inputs.input_ids.shape[-1])
        start = time.perf_counter()
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.eos_token_id,
            "do_sample": temperature > 0,
        }
        if temperature > 0:
            gen_kwargs.update({"temperature": temperature, "top_p": top_p})
        with torch.no_grad():
            out = self.model.generate(**inputs, **gen_kwargs)
        latency = time.perf_counter() - start
        gen_ids = out[0][inputs.input_ids.shape[-1]:]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

        # Remove common prompt echo fragments if a model still repeats them.
        for marker in ["Task to perform:", "Selected Knowledge Context:", "Graph Knowledge Context:", "Output rules:", "JSON schema:"]:
            if marker in text and "{" in text:
                text = text[text.find("{"):].strip()
                break
        return text, {"input_tokens": input_tokens, "output_tokens": int(gen_ids.shape[-1]), "latency_sec": latency}


# =============================================================================
# Metrics
# =============================================================================

def normalize_answer(text: Any) -> str:
    s = str(text or "").lower()
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL)
    s = re.sub(r"[^a-z0-9à-ỹ\s'-]+", " ", s, flags=re.UNICODE)
    return normalize_space(s)


def token_f1(pred: str, ref: str) -> float:
    if not ref:
        return float("nan")
    pt = tokenize(normalize_answer(pred))
    rt = tokenize(normalize_answer(ref))
    if not pt or not rt:
        return 0.0
    common = Counter(pt) & Counter(rt)
    same = sum(common.values())
    if same == 0:
        return 0.0
    p = same / len(pt)
    r = same / len(rt)
    return 2 * p * r / (p + r)


def contains_match(pred: str, ref: str) -> float:
    if not ref:
        return float("nan")
    return 1.0 if normalize_answer(ref) in normalize_answer(pred) else 0.0


def keyword_recall(pred: str, keywords: Sequence[str]) -> float:
    if not keywords:
        return float("nan")
    p = normalize_answer(pred)
    hits = sum(1 for kw in keywords if normalize_answer(kw) in p)
    return hits / max(len(keywords), 1)


def json_validity(pred: str) -> float:
    text = str(pred or "").strip()
    if not text:
        return 0.0
    try:
        json.loads(text)
        return 1.0
    except Exception:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            return 0.0
        try:
            json.loads(m.group(0))
            return 1.0
        except Exception:
            return 0.0


def trace_entity_recall(trace: List[Dict[str, Any]], expected_entities: Sequence[str]) -> float:
    if not expected_entities:
        return float("nan")
    expected = {normalize_answer(e) for e in expected_entities}
    seen = set()
    for t in trace:
        for k in ("source", "source_label", "target", "target_label", "title", "item_id"):
            if t.get(k):
                seen.add(normalize_answer(t[k]))
    hits = 0
    for e in expected:
        if any(e in s or s in e for s in seen):
            hits += 1
    return hits / len(expected)


def refusal_accuracy(pred: str, item: EvalItem) -> float:
    is_unans = bool(item.metadata.get("unanswerable")) or item.task == "unanswerable"
    if not is_unans:
        return float("nan")
    p = normalize_answer(pred)
    markers = ["không có bằng chứng", "không đủ bằng chứng", "không có thông tin", "no evidence", "not supported", "insufficient information"]
    return 1.0 if any(normalize_answer(m) in p for m in markers) else 0.0


def hallucination_flag(pred: str, item: EvalItem) -> float:
    is_unans = bool(item.metadata.get("unanswerable")) or item.task == "unanswerable"
    if not is_unans:
        return 0.0
    return 0.0 if refusal_accuracy(pred, item) == 1.0 else 1.0


def extract_json_object(pred: str) -> Optional[Dict[str, Any]]:
    text = str(pred or "").strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def prompt_leakage_flag(pred: str) -> float:
    s = str(pred or "").lower()
    markers = [
        "[task prompt]", "task to perform:", "selected knowledge context",
        "graph knowledge context", "output rules:", "json schema:", "grounding policy:",
    ]
    return 1.0 if any(m in s for m in markers) else 0.0


def task_requires_retrieval(item: EvalItem, policy: str = "auto") -> bool:
    """Task-aware retrieval gate, matching the intended ai-service behavior.

    Retrieval should help course/grammar/vocabulary/dialogue-with-domain tasks, but it can hurt pure
    fluency scoring. For benchmarking, this gate prevents GraphCAG from being penalized on tasks where
    KG evidence is not needed.
    """
    policy = str(policy or "auto").lower().strip()
    if policy == "always":
        return True
    if policy == "never":
        return False
    if item.evidence_entities:
        return True
    if bool(item.metadata.get("force_retrieval")):
        return True
    if bool(item.metadata.get("unanswerable")) or item.task == "unanswerable":
        return True
    task = infer_task(item.task)
    if task in {"grammar_correction", "vocabulary_classification", "retrieval_qa", "course_qa", "multihop_qa"}:
        return True
    if task == "dialogue_response":
        q = normalize_answer(item.question)
        # Use KG if the dialogue prompt mentions structured data, topic/entity generation, or course-specific content.
        return any(x in q for x in ["generate a sentence", "data", "according to", "course", "topic", "cefr", "grammar", "vocabulary"])
    return False


def task_specific_metrics(pred: str, item: EvalItem) -> Dict[str, float]:
    obj = extract_json_object(pred)
    out: Dict[str, float] = {
        "fluency_mae": float("nan"),
        "level_match": float("nan"),
        "corrected_contains": float("nan"),
        "response_token_f1": float("nan"),
        "prompt_leakage": prompt_leakage_flag(pred),
    }
    if obj is None:
        return out

    # Fluency score MAE when gold numeric score exists.
    gold_score = item.metadata.get("gold_fluency_score")
    if gold_score is not None:
        pred_score = None
        for k in ("fluency_score", "score", "fluency"):
            if k in obj:
                pred_score = safe_float(obj.get(k), float("nan"))
                break
        gs = safe_float(gold_score, float("nan"))
        ps = safe_float(pred_score, float("nan")) if pred_score is not None else float("nan")
        if not math.isnan(gs) and not math.isnan(ps):
            out["fluency_mae"] = abs(ps - gs)

    # CEFR/vocabulary level match.
    gold_level = item.metadata.get("gold_level")
    if gold_level:
        pred_level = obj.get("level") or obj.get("vocabulary_level") or obj.get("cefr") or obj.get("cefr_level")
        if pred_level:
            out["level_match"] = 1.0 if normalize_answer(pred_level) == normalize_answer(gold_level) else 0.0

    # Grammar corrected sentence contains gold corrected target.
    gold_corrected = item.metadata.get("gold_corrected")
    if gold_corrected:
        pred_corrected = obj.get("corrected") or obj.get("corrected_sentence") or ""
        out["corrected_contains"] = 1.0 if normalize_answer(gold_corrected) in normalize_answer(pred_corrected) else 0.0

    # Dialogue response F1 against gold response if available.
    gold_response = item.metadata.get("gold_response")
    if gold_response:
        pred_response = obj.get("response") or obj.get("answer") or pred
        out["response_token_f1"] = token_f1(str(pred_response), str(gold_response))

    return out


def compute_metrics(pred: str, item: EvalItem, trace: List[Dict[str, Any]]) -> Dict[str, float]:
    base = {
        "contains_match": contains_match(pred, item.reference),
        "token_f1": token_f1(pred, item.reference),
        "keyword_recall": keyword_recall(pred, item.expected_keywords),
        "json_valid": json_validity(pred),
        "trace_entity_recall": trace_entity_recall(trace, item.evidence_entities),
        "refusal_accuracy": refusal_accuracy(pred, item),
        "hallucination_flag": hallucination_flag(pred, item),
    }
    base.update(task_specific_metrics(pred, item))
    return base


# =============================================================================
# Benchmark runner
# =============================================================================

@dataclass
class RunConfig:
    model_name: str
    lora_path: Optional[Path]
    device: str
    load_in_4bit: bool
    load_in_8bit: bool
    max_input_tokens: int
    max_new_tokens: int
    temperature: float
    top_p: float
    learner_level: str
    strategy: str
    index: Optional[SelectiveKnowledgeIndex]
    cache_policy: str
    retrieval_task_policy: str
    cache: Dict[str, Dict[str, Any]]


def variant_specs(lora_path: Optional[Path], variants_filter: str = "") -> List[Dict[str, Any]]:
    specs = [
        {"name": "B1_Qwen3_Base", "adapter": None, "mode": "base"},
        {"name": "B3_Qwen3_CAG_SELECTIVE", "adapter": None, "mode": "cag"},
    ]
    if lora_path and lora_path.exists():
        specs += [
            {"name": "B2_Qwen3_LoRA", "adapter": lora_path, "mode": "base"},
            {"name": "B4_Qwen3_LoRA_CAG_SELECTIVE", "adapter": lora_path, "mode": "cag"},
            {"name": "OURS_Qwen3_LoRA_GraphCAG", "adapter": lora_path, "mode": "graphcag"},
        ]
    if variants_filter:
        allowed = {v.strip() for v in variants_filter.split(",") if v.strip()}
        specs = [s for s in specs if s["name"] in allowed]
    return specs


def build_prompt(item: EvalItem, spec: Dict[str, Any], cfg: RunConfig) -> Tuple[str, str, List[Dict[str, Any]], bool, bool]:
    """Build prompt and decide whether retrieval should be used for this item.

    Returns: prompt, context, trace, retrieval_used, task_needs_retrieval
    """
    mode = spec["mode"]
    task_need = task_requires_retrieval(item, cfg.retrieval_task_policy)
    if mode == "base" or cfg.index is None or not task_need:
        return (
            LexiQwenEngine.build_task_prompt(item.task, item.question, cfg.learner_level, cfg.strategy, item.metadata),
            "",
            [],
            False,
            task_need,
        )
    if mode == "cag":
        context, trace = cfg.index.build_context(item.question, item.evidence_entities, mode="cag")
        prompt = LexiQwenEngine.build_grounded_prompt(item, context, mode="cag", level=cfg.learner_level, strategy=cfg.strategy)
        return prompt, context, trace, True, task_need
    context, trace = cfg.index.build_context(item.question, item.evidence_entities, mode="graphcag")
    prompt = LexiQwenEngine.build_grounded_prompt(item, context, mode="graphcag", level=cfg.learner_level, strategy=cfg.strategy)
    return prompt, context, trace, True, task_need


def run_variant(spec: Dict[str, Any], items: List[EvalItem], cfg: RunConfig) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    engine = LexiQwenEngine(
        model_name=cfg.model_name,
        adapter_path=spec.get("adapter"),
        device=cfg.device,
        load_in_4bit=cfg.load_in_4bit,
        load_in_8bit=cfg.load_in_8bit,
        max_input_tokens=cfg.max_input_tokens,
    )
    print(f"\n=== Loading {spec['name']} ===")
    try:
        engine.initialize()
    except Exception as exc:
        msg = repr(exc)
        print(f"ERROR loading {spec['name']}: {msg}")
        for item in items:
            rows.append({
                "variant": spec["name"], "id": item.id, "task": item.task, "question": item.question,
                "reference": item.reference, "answer": "", "error": msg, "cache_hit": False,
                "retrieval_used": False, "task_needs_retrieval": task_requires_retrieval(item, cfg.retrieval_task_policy),
                "context_tokens_approx": 0, "trace_facts": 0, "trace_json": "[]",
                "input_tokens": 0, "output_tokens": 0, "latency_sec": float("nan"),
                **compute_metrics("", item, []),
            })
        return rows

    for item in tqdm(items, desc=spec["name"]):
        answer = ""
        error = ""
        gen_meta = {"input_tokens": 0, "output_tokens": 0, "latency_sec": 0.0}
        context = ""
        trace: List[Dict[str, Any]] = []
        cache_hit = False
        retrieval_used = False
        task_needs_retrieval = False
        try:
            prompt, context, trace, retrieval_used, task_needs_retrieval = build_prompt(item, spec, cfg)
            cache_key = stable_hash({"variant": spec["name"], "q": item.question, "task": item.task, "mode": spec["mode"]})
            if cfg.cache_policy == "on" and spec["mode"] == "graphcag" and cache_key in cfg.cache:
                cached = cfg.cache[cache_key]
                answer = str(cached.get("answer") or "")
                gen_meta = dict(cached.get("gen_meta") or gen_meta)
                trace = list(cached.get("trace") or trace)
                cache_hit = True
            else:
                answer, gen_meta = engine.generate(prompt, cfg.max_new_tokens, cfg.temperature, cfg.top_p)
                if cfg.cache_policy == "on" and spec["mode"] == "graphcag":
                    cfg.cache[cache_key] = {"answer": answer, "gen_meta": gen_meta, "trace": trace}
        except Exception as exc:
            error = repr(exc)
        metrics = compute_metrics(answer, item, trace)
        rows.append({
            "variant": spec["name"],
            "id": item.id,
            "task": item.task,
            "question": item.question,
            "reference": item.reference,
            "expected_keywords": "; ".join(item.expected_keywords),
            "evidence_entities": "; ".join(item.evidence_entities),
            "answer": answer,
            "error": error,
            "cache_hit": cache_hit,
            "retrieval_used": retrieval_used,
            "task_needs_retrieval": task_needs_retrieval,
            "context_tokens_approx": approx_tokens(context),
            "context_chars": len(context),
            "trace_facts": len(trace),
            "trace_json": json.dumps(trace[:10], ensure_ascii=False),
            **gen_meta,
            **metrics,
        })
    engine.unload()
    return rows


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "contains_match", "token_f1", "keyword_recall", "json_valid", "trace_entity_recall",
        "refusal_accuracy", "hallucination_flag", "fluency_mae", "level_match", "corrected_contains",
        "response_token_f1", "prompt_leakage", "latency_sec", "input_tokens", "output_tokens",
        "context_tokens_approx", "trace_facts", "cache_hit", "retrieval_used", "task_needs_retrieval",
    ]
    available = [c for c in metric_cols if c in df.columns]
    out = df.groupby("variant")[available].mean(numeric_only=True).reset_index()
    counts = df.groupby("variant").size().reset_index(name="n")
    errors = df.assign(has_error=df["error"].fillna("").astype(str).str.len() > 0).groupby("variant")["has_error"].sum().reset_index(name="errors")
    return counts.merge(errors, on="variant").merge(out, on="variant")


# =============================================================================
# CLI
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LexiLingo ai-service aligned CAG/GraphCAG benchmark")
    parser.add_argument("--project_dir", default="", help="Drive/project folder. Relative paths are resolved inside this folder.")
    parser.add_argument("--create_eval_from_preprocessed", default="")
    parser.add_argument("--eval_sample_size", type=int, default=100)
    parser.add_argument("--eval_seed", type=int, default=42)

    parser.add_argument("--eval_file", default="eval_questions.jsonl")
    parser.add_argument("--knowledge_prefix", default="knowledge_prefix.txt")
    parser.add_argument("--nodes", default="nodes.json")
    parser.add_argument("--edges", default="edges.json")
    parser.add_argument("--entity_cards", default="entity_cards.json")
    parser.add_argument("--quadruples", default="quadruples.json")
    parser.add_argument("--output_csv", default="benchmark_results_graphcag_eval_v4.csv")
    parser.add_argument("--output_jsonl", default="benchmark_results_graphcag_eval_v4.jsonl")
    parser.add_argument("--summary_csv", default="benchmark_summary_graphcag_eval_v4.csv")

    parser.add_argument("--model_name", default=os.getenv("QWEN_MODEL_NAME", "Qwen/Qwen3-1.7B"))
    parser.add_argument("--lora_path", default=os.getenv("QWEN_ADAPTER_PATH", "qwen3_lora_english"))
    parser.add_argument("--device", default=os.getenv("QWEN_DEVICE", "auto"))
    parser.add_argument("--load_in_4bit", action="store_true", default=env_bool("QWEN_LOAD_IN_4BIT", False))
    parser.add_argument("--load_in_8bit", action="store_true", default=env_bool("QWEN_LOAD_IN_8BIT", False))
    parser.add_argument("--max_input_tokens", type=int, default=int(os.getenv("QWEN_MAX_INPUT_TOKENS", "4096")))
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)

    parser.add_argument("--min_confidence", type=float, default=float(os.getenv("GRAPHCAG_MIN_CONFIDENCE", "0.8")))
    parser.add_argument("--include_uncertain", action="store_true", default=env_bool("GRAPHCAG_INCLUDE_UNCERTAIN", False))
    parser.add_argument("--max_entities", type=int, default=8)
    parser.add_argument("--max_facts", type=int, default=12)
    parser.add_argument("--hops", type=int, default=1)
    parser.add_argument("--context_token_budget", type=int, default=900)
    parser.add_argument("--allowed_domains", default="", help="Comma-separated domain filter, e.g. grammar,fluency,vocabulary,dialogue,CEFR")
    parser.add_argument("--prefix_max_lines", type=int, default=40000)
    parser.add_argument("--retrieval_task_policy", choices=["auto", "always", "never"], default="auto", help="auto = use retrieval only for KG-benefiting tasks; always = use retrieval for all CAG/GraphCAG variants; never = ablate retrieval.")

    parser.add_argument("--learner_level", default=os.getenv("DEFAULT_LEARNER_LEVEL", "B1"))
    parser.add_argument("--strategy", default=os.getenv("DEFAULT_TUTOR_STRATEGY", "positive_feedback"))
    parser.add_argument("--cache_policy", choices=["off", "on"], default=os.getenv("GRAPHCAG_CACHE_POLICY", "off"))
    parser.add_argument("--offset", type=int, default=0, help="Skip the first N eval items before applying --limit. Useful for Colab batch runs.")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--variants", default="", help="Comma-separated variant names to run")
    args, unknown = parser.parse_known_args() if is_notebook_runtime() else (parser.parse_args(), [])
    if unknown:
        print(f"[argparse] ignored notebook args: {unknown}")
    return args


def main() -> None:
    args = parse_args()
    resolver = PathResolver.from_arg(args.project_dir)
    eval_path = resolver.resolve(args.eval_file)
    prefix_path = resolver.resolve(args.knowledge_prefix)
    nodes_path = resolver.resolve(args.nodes)
    edges_path = resolver.resolve(args.edges)
    cards_path = resolver.resolve(args.entity_cards)
    quadruples_path = resolver.resolve(args.quadruples)
    output_csv = resolver.resolve(args.output_csv)
    output_jsonl = resolver.resolve(args.output_jsonl)
    summary_csv = resolver.resolve(args.summary_csv)
    lora_path = resolver.resolve(args.lora_path) if args.lora_path else None

    if args.create_eval_from_preprocessed:
        src = resolver.resolve(args.create_eval_from_preprocessed)
        create_eval_from_preprocessed(src, eval_path, args.eval_sample_size, args.eval_seed)
        return

    resolver.print_status({
        "eval_file": eval_path,
        "knowledge_prefix": prefix_path,
        "nodes": nodes_path,
        "edges": edges_path,
        "entity_cards": cards_path,
        "quadruples": quadruples_path,
        "lora_path": lora_path or Path(""),
    })
    if not eval_path.exists():
        raise FileNotFoundError(f"Missing eval file: {eval_path}")
    if args.load_in_4bit and args.load_in_8bit:
        raise ValueError("Choose only one: --load_in_4bit or --load_in_8bit")

    items = load_eval_items(eval_path, limit=args.limit, offset=args.offset)
    print(f"Loaded eval items: {len(items)} item(s), offset={args.offset}, limit={args.limit}")
    allowed_domains = [x.strip() for x in args.allowed_domains.split(",") if x.strip()]

    index: Optional[SelectiveKnowledgeIndex] = None
    if all(p.exists() for p in (nodes_path, edges_path, cards_path, quadruples_path)):
        index = SelectiveKnowledgeIndex(
            nodes_path=nodes_path,
            edges_path=edges_path,
            entity_cards_path=cards_path,
            quadruples_path=quadruples_path,
            knowledge_prefix_path=prefix_path,
            min_confidence=args.min_confidence,
            include_uncertain=args.include_uncertain,
            max_entities=args.max_entities,
            max_facts=args.max_facts,
            hops=args.hops,
            context_token_budget=args.context_token_budget,
            allowed_domains=allowed_domains,
            prefix_max_lines=args.prefix_max_lines,
        )
        print(f"Selective index: {index.stats()}")
    else:
        print("WARNING: graph files missing. Selective CAG/GraphCAG will be skipped or weak.")

    if lora_path and not lora_path.exists():
        print(f"WARNING: LoRA path missing: {lora_path}. LoRA variants will be skipped.")
        lora_path = None

    cfg = RunConfig(
        model_name=args.model_name,
        lora_path=lora_path,
        device=args.device,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
        max_input_tokens=args.max_input_tokens,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        learner_level=args.learner_level,
        strategy=args.strategy,
        index=index,
        cache_policy=args.cache_policy,
        retrieval_task_policy=args.retrieval_task_policy,
        cache={},
    )

    specs = variant_specs(lora_path, args.variants)
    if index is None:
        specs = [s for s in specs if s["mode"] == "base"]

    all_rows: List[Dict[str, Any]] = []
    for spec in specs:
        all_rows.extend(run_variant(spec, items, cfg))

    df = pd.DataFrame(all_rows)
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    write_jsonl(output_jsonl, all_rows)
    summary = summarize(df)
    summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    task_summary_csv = summary_csv.with_name(summary_csv.stem + "_by_task" + summary_csv.suffix)
    if "task" in df.columns:
        rows = []
        for (task_name, variant_name), g in df.groupby(["task", "variant"]):
            s = summarize(g).iloc[0].to_dict()
            s["task"] = task_name
            s["variant"] = variant_name
            rows.append(s)
        if rows:
            task_summary = pd.DataFrame(rows)
            cols = ["task", "variant"] + [c for c in task_summary.columns if c not in {"task", "variant"}]
            task_summary = task_summary[cols]
            task_summary.to_csv(task_summary_csv, index=False, encoding="utf-8-sig")

    print("\n=== Summary ===")
    with pd.option_context("display.max_columns", None, "display.width", 220):
        print(summary)
    print(f"\nSaved detail CSV: {output_csv}")
    print(f"Saved detail JSONL: {output_jsonl}")
    print(f"Saved summary CSV: {summary_csv}")
    if 'task_summary_csv' in locals():
        print(f"Saved by-task summary CSV: {task_summary_csv}")


if __name__ == "__main__":
    main()
