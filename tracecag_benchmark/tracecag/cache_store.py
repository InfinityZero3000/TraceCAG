"""In-memory L0/L1 cache store for TRACE-CAG benchmark."""
from typing import Dict, List, Optional
from .schema import Artifact


class CacheStore:
    def __init__(self):
        self.l0: Dict[str, Artifact] = {}
        self.l1: Dict[str, List[Artifact]] = {}

    def get_l0(self, key: str) -> Optional[Artifact]:
        return self.l0.get(key)

    def put_l0(self, key: str, artifact: Artifact) -> None:
        self.l0[key] = artifact

    def get_l1_bucket(self, key: str) -> List[Artifact]:
        return self.l1.get(key, [])

    def put_l1(self, key: str, artifact: Artifact, max_bucket_size: int = 10) -> None:
        bucket = self.l1.setdefault(key, [])
        bucket.append(artifact)
        self.l1[key] = bucket[-max_bucket_size:]

    def stats(self) -> Dict:
        return {
            "l0_entries": len(self.l0),
            "l1_buckets": len(self.l1),
            "l1_total_candidates": sum(len(v) for v in self.l1.values()),
        }
