#!/usr/bin/env python3
"""
Download and convert the MuSiQue answerable validation set to benchmark JSONL format.

MuSiQue: Multi-hop QA benchmark used by HippoRAG for evaluation.
Source: https://github.com/StonyBrookNLP/musique

Usage:
    python3 model-development/scripts/download_musique.py [--max-samples 500]
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import sys
import urllib.request
from pathlib import Path

MODEL_DEV_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = MODEL_DEV_ROOT / "datasets" / "benchmarks" / "musique"
OUTPUT_PATH = OUTPUT_DIR / "validation.jsonl"

# Primary: dgslibisey/MuSiQue on HuggingFace (public mirror of StonyBrookNLP/musique answerable set)
MUSIQUE_URL = (
    "https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/main/musique_ans_v1.0_dev.jsonl"
)

# Fallback: another public mirror
MUSIQUE_URL_FALLBACK = (
    "https://huggingface.co/datasets/rohanparekh/musique/resolve/main/data/dev.jsonl"
)


def _download_bytes(url: str, label: str = "") -> bytes:
    print(f"Downloading {label or url} ...", flush=True)
    headers = {"User-Agent": "Mozilla/5.0 (compatible; LexiLingo/1.0)"}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        buf = io.BytesIO()
        downloaded = 0
        chunk = 65536
        while True:
            data = resp.read(chunk)
            if not data:
                break
            buf.write(data)
            downloaded += len(data)
            if total:
                pct = int(downloaded / total * 100)
                print(f"\r  {pct}% ({downloaded}/{total} bytes) ", end="", flush=True)
        print()
    return buf.getvalue()


def _load_musique_records(max_samples: int | None = None, *, sample_seed: int | None = None) -> list[dict]:
    """Download and parse MuSiQue JSONL records."""
    try:
        raw = _download_bytes(MUSIQUE_URL, "musique_ans_v1.0_dev.jsonl (dgslibisey/MuSiQue)")
        try:
            raw = gzip.decompress(raw)
        except Exception:
            pass  # not compressed
        lines = raw.decode("utf-8").splitlines()
    except Exception as e:
        print(f"Primary URL failed ({e}), trying fallback...", flush=True)
        raw = _download_bytes(MUSIQUE_URL_FALLBACK, "musique dev.jsonl (fallback)")
        lines = raw.decode("utf-8").splitlines()

    records: list[dict] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        # Only keep answerable questions (like HippoRAG does)
        if not obj.get("answerable", True):
            continue
        records.append(obj)
        # The dev file is ordered by hop count, so stopping at the first
        # `max_samples` keeps only 2-hop questions: the 500-row file this wrote
        # by default is 500/500 2-hop. That is the easiest slice of MuSiQue, and
        # it made our F1 incomparable with published numbers, which mix 2/3/4-hop.
        if sample_seed is None and max_samples and len(records) >= max_samples:
            break

    if sample_seed is not None and max_samples and len(records) > max_samples:
        import random

        records = random.Random(sample_seed).sample(records, max_samples)
    return records


def _convert_to_benchmark_format(record: dict) -> dict:
    """Convert MuSiQue record to the project's benchmark JSONL schema.

    MuSiQue schema:
      id, question, answer, answer_aliases, answerable,
      paragraphs: [{idx, title, paragraph_text, is_supporting}]

    Target schema (matches hotpotqa format):
      text, task, output: {answer, ...}, metadata: {context_docs, supporting_titles, ...}
    """
    paragraphs = record.get("paragraphs") or []

    # All paragraphs as context docs
    context_docs = [
        {
            "item_id": str(p.get("idx", i)),
            "title": p.get("title", ""),
            "text": p.get("paragraph_text", ""),
        }
        for i, p in enumerate(paragraphs)
    ]

    # Supporting paragraphs only (is_supporting == True)
    supporting = [p for p in paragraphs if p.get("is_supporting", False)]
    supporting_titles = [p.get("title", "") for p in supporting]
    supporting_texts = "\n".join(
        f"[{p['title']}] {p['paragraph_text']}" for p in paragraphs
    )

    return {
        "text": record["question"],
        "task": "multihop_qa",
        "output": {
            "answer": record.get("answer", ""),
            "answer_aliases": record.get("answer_aliases") or [],
        },
        "metadata": {
            "source_dataset": "musique/musique_ans_v1.0",
            "source_id": record.get("id", ""),
            "question_type": "multihop",
            "difficulty": "hard",
            "raw_text": record["question"],
            "context": supporting_texts,
            "context_docs": context_docs,
            "supporting_titles": supporting_titles,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=500,
        help="Maximum answerable validation samples to keep (default 500, matching HippoRAG eval size)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_PATH,
        help=f"Output path (default: {OUTPUT_PATH})",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=None,
        help="Draw max-samples at random across ALL answerable questions (2/3/4-hop) "
             "instead of taking the first ones in file order, which are all 2-hop.",
    )
    args = parser.parse_args()

    print(f"Downloading MuSiQue validation set (max {args.max_samples} answerable samples)...")
    records = _load_musique_records(max_samples=args.max_samples, sample_seed=args.sample_seed)
    print(f"Loaded {len(records)} answerable records from MuSiQue.")

    converted = [_convert_to_benchmark_format(r) for r in records]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for row in converted:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Saved {len(converted)} samples → {args.output}")

    # Quick sanity check
    with args.output.open() as f:
        sample = json.loads(f.readline())
    print("\nSample record:")
    print(f"  question : {sample['text'][:120]}")
    print(f"  answer   : {sample['output']['answer']}")
    print(f"  n_docs   : {len(sample['metadata']['context_docs'])}")
    print(f"  sup_titles: {sample['metadata']['supporting_titles']}")


if __name__ == "__main__":
    main()
