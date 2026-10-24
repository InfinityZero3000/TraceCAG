#!/usr/bin/env python3
"""
seed_benchmark_kg.py — Seed KuzuDB với entities từ HotpotQA/2Wiki benchmark.

Vấn đề: KG hiện tại chứa grammar/vocabulary của LexiLingo, không có Wikipedia entities.
Khi benchmark hỏi về "Scott Derrickson" hay "Ed Wood", KG không match → KG expansion = 0%.

Fix: Extract named entities từ benchmark questions + supporting facts, add vào KuzuDB
as Concept nodes với edges. Điều này cải thiện KG retrieval recall cho multi-hop QA.

Usage:
    cd ai-service
    python model-development/scripts/seed_benchmark_kg.py \
      --datasets hotpotqa 2wikimultihopqa \
      --db-path model-development/benchmark/work/benchmark-kuzu.db \
      --output-file model-development/benchmark/work/benchmark_entities.json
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
    "query_clusters": DATASETS_DIR / "query_clusters" / "validation.jsonl",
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


# One passage yields far more capitalised phrases than are useful; the cap keeps
# the graph at corpus scale instead of exploding on long Wikipedia paragraphs.
_MAX_ENTITIES_PER_PASSAGE = 12


def _add_node(nodes: dict[str, dict], name: str) -> None:
    if name and name not in nodes:
        nodes[name] = {"title": name, "keywords": name.lower(), "level": "C1"}


def _collect_entity_edges(samples: list[dict]) -> tuple[dict[str, dict], list[tuple[str, str, str]]]:
    """Return (nodes, edges) built ONLY from the retrievable corpus.

    Nothing here may read ``supporting_facts`` or ``answer``. An earlier version
    added the gold answer as a node with an ``answer_for`` edge to its gold
    passage, and ``co_evidence`` edges between the gold supporting titles — i.e.
    it wrote the 2-hop bridge the benchmark asks the system to discover straight
    into the graph. The resulting snapshot held 53/53 non-boolean gold answers as
    nodes, 112 ``answer_for`` and 236 ``co_evidence`` edges, so any score it
    produced measured the oracle, not retrieval.

    The bridge still exists, and legitimately: an entity mentioned in passage A
    and in passage B leaves A and B two hops apart through that entity. That is
    derivable from the passages alone, distractors included, which is exactly
    what a live system has at query time.
    """
    nodes: dict[str, dict] = {}
    edges: list[tuple[str, str, str]] = []

    for sample in samples:
        question = str(sample.get("text") or "")
        metadata = sample.get("metadata") or {}
        docs = metadata.get("context_docs") or sample.get("context_docs") or []
        passages: list[tuple[str, str]] = []
        for doc in docs:
            if not isinstance(doc, dict):
                continue
            title = str(doc.get("title") or doc.get("item_id") or "").strip()
            text = str(doc.get("text") or doc.get("content") or "")
            if title:
                passages.append((title, text))
        if not passages:
            # Datasets that ship only a flat context string give no per-passage
            # attribution, so entities are recorded without a mentioned_in edge.
            for entity in _extract_entities(str(metadata.get("context") or ""))[:_MAX_ENTITIES_PER_PASSAGE]:
                _add_node(nodes, entity)
            continue

        for title, text in passages:
            _add_node(nodes, title)
            for entity in _extract_entities(text)[:_MAX_ENTITIES_PER_PASSAGE]:
                if entity.lower() == title.lower():
                    continue
                _add_node(nodes, entity)
                edges.append((entity, "mentioned_in", title))

        # Question entities attach to the passages that actually contain them —
        # a containment test, never to the gold title.
        for entity in _extract_entities(question):
            matched = [title for title, text in passages if entity.lower() in f"{title} {text}".lower()]
            if not matched:
                continue
            _add_node(nodes, entity)
            for title in matched:
                if entity.lower() != title.lower():
                    edges.append((entity, "mentioned_in", title))

    return nodes, list(dict.fromkeys(edges))



def _make_concept_id(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", title.lower().strip()).strip("_")
    return f"concept:benchmark.{slug[:64]}"


def _is_within(path: Path, directory: Path) -> bool:
    try:
        path.resolve().relative_to(directory.resolve())
        return True
    except ValueError:
        return False


def _validate_benchmark_destinations(db_path: Path, output_path: Path) -> None:
    runtime_db = Path(os.getenv("KUZU_DB_PATH", AI_SERVICE_ROOT / "data" / "kuzu_runtime.db"))
    forbidden_dbs = {
        runtime_db.resolve(),
        (AI_SERVICE_ROOT / "data" / "kuzu_db").resolve(),
        (AI_SERVICE_ROOT / "data" / "kuzu_runtime.db").resolve(),
    }
    runtime_sources = Path(os.getenv("KG_DATA_DIR", AI_SERVICE_ROOT / "data" / "kg"))
    if db_path.resolve() in forbidden_dbs or _is_within(db_path, runtime_sources):
        raise ValueError(f"Benchmark DB must not use the runtime KG path: {db_path}")
    if _is_within(output_path, runtime_sources):
        raise ValueError(f"Benchmark output must not be written to runtime KG sources: {output_path}")


def seed_kg(
    nodes: dict[str, dict],
    edges: list[tuple[str, str, str]],
    *,
    db_path: Path,
    output_file: Path,
) -> None:
    """Write nodes/edges to a data/kg/benchmark_entities.json file and reload KG."""
    raw_debug = os.getenv("DEBUG", "").strip().lower()
    if raw_debug and raw_debug not in {"0", "1", "true", "false", "yes", "no", "on", "off"}:
        os.environ["DEBUG"] = "false"

    _validate_benchmark_destinations(db_path, output_file)
    os.environ["KUZU_DB_PATH"] = str(db_path.resolve())
    os.environ["KG_DATA_DIR"] = str(output_file.resolve().parent)
    os.environ["KG_EXTENDED_KNOWLEDGE_PATH"] = str(output_file.resolve().parent / "disabled.json")
    os.environ["TRACECAG_KG_ALLOW_BENCHMARK"] = "true"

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

    output_file.parent.mkdir(parents=True, exist_ok=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(concept_list)} concepts + {len(edge_list)} edges → {output_file}")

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
    parser.add_argument("--db-path", type=Path, required=True, help="Benchmark-only Kuzu DB path")
    parser.add_argument("--output-file", type=Path, required=True, help="Benchmark-only entity JSON path")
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
    seed_kg(all_nodes, all_edges, db_path=args.db_path, output_file=args.output_file)
    print(f"Done in {time.time()-t0:.1f}s")
    print("\nNow re-run benchmarks. KG expansion will match Wikipedia entities in questions.")


if __name__ == "__main__":
    main()
