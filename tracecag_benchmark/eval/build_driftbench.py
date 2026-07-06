"""Build TRACE-DriftBench train/cal/test splits.

Usage:
  python -m eval.build_driftbench
"""
import json
import random
import sys
import os
from pathlib import Path
from typing import List

DATA_DIR = Path(__file__).parent.parent / "data" / "driftbench"


def load_clusters(path: Path) -> List[dict]:
    clusters = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                clusters.append(json.loads(line))
    return clusters


def split_clusters(clusters: List[dict], seed: int = 42) -> tuple:
    rng = random.Random(seed)
    shuffled = clusters[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    train_end = int(0.20 * n)
    cal_end = train_end + int(0.40 * n)
    return shuffled[:train_end], shuffled[train_end:cal_end], shuffled[cal_end:]


def write_jsonl(clusters: List[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for c in clusters:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"  Written {len(clusters)} clusters → {path}")


def main():
    src = DATA_DIR / "clusters_all.jsonl"
    if not src.exists():
        print(f"[ERROR] {src} not found", file=sys.stderr)
        sys.exit(1)

    clusters = load_clusters(src)
    print(f"Loaded {len(clusters)} clusters from {src}")

    train, cal, test = split_clusters(clusters)
    print(f"Split: train={len(train)} cal={len(cal)} test={len(test)}")

    write_jsonl(train, DATA_DIR / "clusters_train.jsonl")
    write_jsonl(cal, DATA_DIR / "clusters_cal.jsonl")
    write_jsonl(test, DATA_DIR / "clusters_test.jsonl")

    total_variants = sum(len(c["variants"]) for c in clusters)
    print(f"\nTotal benchmark cases (variants): {total_variants}")
    print("Done.")


if __name__ == "__main__":
    main()
