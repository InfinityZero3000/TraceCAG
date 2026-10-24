from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Iterable

from ..config import REPO_ROOT


def snapshot_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    if root.is_file():
        return hashlib.sha256(root.read_bytes()).hexdigest()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def run_kg_preflight(titles: Iterable[str] = ()) -> dict:
    # Must match api/core/config.py's KUZU_DB_PATH default. It used to read
    # "kuzu_db", so every run that did not export KUZU_DB_PATH reported
    # status="missing" with sha256=None while the service was in fact using a
    # healthy graph — kg_expand_node returned seed concepts in the same runs.
    # That also made TRACECAG_EXPECTED_KG_SHA256 pinning impossible, since the
    # observed hash was always None.
    default_path = REPO_ROOT / "data" / "kuzu_runtime.db"
    root = Path(os.getenv("KUZU_DB_PATH", str(default_path)))
    exists = root.exists()
    title_list = [item for item in titles if item]
    snapshot = {
        "path": str(root.resolve()) if exists else str(root),
        "available": exists,
        "file_count": sum(1 for item in root.rglob("*") if item.is_file()) if exists and root.is_dir() else int(exists),
        "sha256": snapshot_sha256(root) if exists else None,
        "source_sha256": os.getenv("TRACECAG_KG_SOURCE_SHA256") or None,
        "requested_title_count": len(set(title_list)),
        "status": "ready" if exists else "missing",
    }
    if exists:
        try:
            import kuzu  # noqa: F401
        except ImportError as exc:
            snapshot["status"] = "driver_missing"
            snapshot["driver_error"] = str(exc)
        if not os.access(root, os.W_OK):
            snapshot["status"] = "not_writable"
    return snapshot
