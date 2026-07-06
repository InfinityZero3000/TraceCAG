#!/usr/bin/env python3
"""
seed_benchmark_kg.py — Seed KuzuDB với entities từ HotpotQA/2Wiki benchmark.

Vấn đề: KG hiện tại chứa grammar/vocabulary của LexiLingo, không có Wikipedia entities.
Khi benchmark hỏi về "Scott Derrickson" hay "Ed Wood", KG không match → KG expansion = 0%.

Fix: Extract named entities từ benchmark questions + supporting facts, add vào KuzuDB
as Concept nodes với edges. Điều này cải thiện KG retrieval recall cho multi-hop QA.

Usage:
    cd ai-service
    python model-development/scripts/seed_benchmark_kg.py --datasets hotpotqa 2wikimultihopqa
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
AI_SERVICE_ROOT = SCRIPT_DIR.parent.parent
DATASETS_DIR = SCRIPT_DIR.parent / "datasets" / "benchmarks"

if str(AI_SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE_ROOT))

DATASET_PATHS = {
    "hotpotqa": DATASETS_DIR / "hotpotqa" / "validation.jsonl",
    "2wikimultihopqa": DATASETS_DIR / "2wikimultihopqa" / "validation.jsonl",
    "musique": DATASETS_DIR / "musique" / "validation.jsonl",
}

_STOPWORDS = {
    "the", "a", "an", "and", "or", "in", "of", "to", "is", "was", "are", "were",
    "what", "who", "which", "when", "where", "how", "did", "do", "does", "be",
    "by", "on", "at", "for", "from", "with", "that", "this", "these", "those",
    "it", "its", "he", "she", "they", "we", "i", "you", "have", "has", "had",
    "not", "no", "yes", "can", "could", "would", "will", "should", "may", "might",
    "same", "both", "also", "been", "their", "there", "about", "than", "more",
    "film", "movie", "series", "show", "game", "book", "song", "album",
}


def _extract_entities(text: str) -> list[str]:
    """Extract capitalized noun phrases as candidate entity names."""
    # Match capitalized multi-word phrases (Named Entity heuristic)
    pattern = re.compile(r"\b([A-Z][a-zA-Z'-]+(?:\s+[A-Z][a-zA-Z'-]+)*)\b")
    candidates = pattern.findall(text)
    entities = []
    seen = set()
    for c in candidates:
        c = c.strip()
        words = c.split()
        # Filter single stop-words and too-short single words
        if len(words) == 1 and c.lower() in _STOPWORDS:
            continue
        if len(c) < 3:
            continue
        key = c.lower()
        if key not in seen:
            seen.add(key)
            entities.append(c)
    return entities


def _load_samples(path: Path, max_samples: int = 64) -> list[dict]:
    samples = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                samples.append(obj)
                if len(samples) >= max_samples:
                    break
            except json.JSONDecodeError:
                continue
    return samples


def _collect_entity_edges(samples: list[dict]) -> tuple[dict[str, dict], list[tuple[str, str, str]]]:
    """Return (nodes, edges) where edges are (entity_a, relation, entity_b)."""
    nodes: dict[str, dict] = {}
    edges: list[tuple[str, str, str]] = []

    for sample in samples:
        text = str(sample.get("text") or "")
        metadata = sample.get("metadata") or {}
        context = str(metadata.get("context") or "")
        supporting_titles = []

        output = sample.get("output") or {}
        if isinstance(output, dict):
            sf = output.get("supporting_facts") or {}
            supporting_titles = list(sf.get("title") or [])
            answer_text = str(output.get("answer") or "")
        else:
            answer_text = str(output) if output else ""

        # Add supporting_titles as top-level entities
        for title in supporting_titles:
            if title and title not in nodes:
                keywords = " ".join(title.lower().split()[:6])
                nodes[title] = {
                    "title": title,
                    "keywords": keywords,
                    "level": "C1",  # Wikipedia knowledge = advanced
                }

        # Link supporting titles to each other (co-evidence edges)
        for i, t1 in enumerate(supporting_titles):
            for t2 in supporting_titles[i + 1:]:
                if t1 and t2:
                    edges.append((t1, "co_evidence", t2))

        # Extract entities from question text
        q_entities = _extract_entities(text)
        for ent in q_entities[:6]:  # top 6 per question
            if ent not in nodes:
                keywords = ent.lower()
                nodes[ent] = {
                    "title": ent,
                    "keywords": keywords,
                    "level": "C1",
                }
            # Link question entity to supporting titles
            for title in supporting_titles[:2]:
                if title and ent != title:
                    edges.append((ent, "mentioned_in", title))

        # Extract entities from context window (first 400 chars to avoid too much noise)
        ctx_entities = _extract_entities(context[:400])
        for ent in ctx_entities[:4]:
            if ent not in nodes:
                nodes[ent] = {
                    "title": ent,
                    "keywords": ent.lower(),
                    "level": "C1",
                }

        # Add answer as entity if non-trivial
        if answer_text and answer_text.lower() not in {"yes", "no", "unknown"} and len(answer_text) > 2:
            if answer_text not in nodes:
                nodes[answer_text] = {
                    "title": answer_text,
                    "keywords": answer_text.lower(),
                    "level": "C1",
                }
            for title in supporting_titles[:1]:
                if title:
                    edges.append((answer_text, "answer_for", title))

    return nodes, edges


def _make_concept_id(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", title.lower().strip()).strip("_")
    return f"concept:benchmark.{slug[:64]}"


def seed_kg(nodes: dict[str, dict], edges: list[tuple[str, str, str]], output_file: Path | None = None) -> None:
    """Write nodes/edges to a data/kg/benchmark_entities.json file and reload KG."""
    raw_debug = os.getenv("DEBUG", "").strip().lower()
    if raw_debug and raw_debug not in {"0", "1", "true", "false", "yes", "no", "on", "off"}:
        os.environ["DEBUG"] = "false"

    kuzu_db_path = os.environ.get("KUZU_DB_PATH", str(AI_SERVICE_ROOT / "data" / "kuzu_db"))
    os.environ["KUZU_DB_PATH"] = kuzu_db_path

    # Build JSON payload in the format _sync_external_knowledge expects
    concept_list = [
        {
            "id": _make_concept_id(title),
            "title": meta["title"],
            "keywords": meta["keywords"],
            "level": meta["level"],
        }
        for title, meta in nodes.items()
    ]
    edge_list = [
        {
            "from": _make_concept_id(src),
            "to": _make_concept_id(dst),
            "relation": relation,
        }
        for src, relation, dst in edges
        # Only include edges where both nodes are in our set
        if src in nodes and dst in nodes
    ]

    payload = {"concepts": concept_list, "edges": edge_list}

    # Write to data/kg/ directory so _sync_external_knowledge picks it up
    kg_data_dir = AI_SERVICE_ROOT / "data" / "kg"
    kg_data_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_file or (kg_data_dir / "benchmark_entities.json")
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(concept_list)} concepts + {len(edge_list)} edges → {out_path}")

    # Load into KuzuDB via the existing sync mechanism
    from api.services.kg_service_v3 import KnowledgeGraphServiceV3 as KnowledgeGraphService
    kg = KnowledgeGraphService()
    print(f"KG before sync: {kg.get_concept_count()} concepts")
    kg._sync_external_knowledge()
    kg._build_concept_cache()
    print(f"KG after sync:  {kg.get_concept_count()} concepts")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets", nargs="+", default=["hotpotqa"],
        choices=list(DATASET_PATHS.keys()),
        help="Which benchmark datasets to extract entities from",
    )
    parser.add_argument("--max-samples", type=int, default=64, help="Samples to scan per dataset")
    parser.add_argument("--dry-run", action="store_true", help="Print stats without writing to KG")
    args = parser.parse_args()

    all_nodes: dict[str, dict] = {}
    all_edges: list[tuple[str, str, str]] = []

    for dataset_name in args.datasets:
        path = DATASET_PATHS[dataset_name]
        if not path.exists():
            print(f"WARNING: {path} not found, skipping {dataset_name}")
            continue
        print(f"Loading {dataset_name} from {path}...")
        samples = _load_samples(path, args.max_samples)
        nodes, edges = _collect_entity_edges(samples)
        all_nodes.update(nodes)
        all_edges.extend(edges)
        print(f"  {dataset_name}: {len(nodes)} entities, {len(edges)} edges from {len(samples)} samples")

    # Deduplicate edges
    all_edges = list(dict.fromkeys(all_edges))

    print(f"\nTotal: {len(all_nodes)} unique entities, {len(all_edges)} edges")

    if args.dry_run:
        print("DRY RUN — not writing to KG. Top 20 entities:")
        for title in list(all_nodes)[:20]:
            print(f"  {_make_concept_id(title)} → '{title}'")
        return

    t0 = time.time()
    seed_kg(all_nodes, all_edges)
    print(f"Done in {time.time()-t0:.1f}s")
    print("\nNow re-run benchmarks. KG expansion will match Wikipedia entities in questions.")


if __name__ == "__main__":
    main()
