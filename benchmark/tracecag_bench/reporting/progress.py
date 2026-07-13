"""Progress marker creation and strict progress-summary validation."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any, Iterable, Mapping


SCHEMA_VERSION = "tracecag.progress-summary.v1"
MARKER_PREFIX = "TRACECAG_PROGRESS "


class ProgressError(ValueError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def terminal_marker(
    *, run_id: str, stage_id: str, suite_id: str, sample_id: str,
    completed_count: int, target_count: int, elapsed_seconds: float,
    completed_at: str | None = None,
) -> dict[str, Any]:
    marker = {
        "schema_version": SCHEMA_VERSION,
        "record_type": "terminal_sample",
        "run_id": run_id, "stage_id": stage_id, "suite_id": suite_id,
        "sample_id": sample_id, "completed_at": completed_at or utc_now(),
        "elapsed_seconds": float(elapsed_seconds),
        "completed_count": completed_count, "target_count": target_count,
    }
    _validate_marker(marker)
    return marker


def marker_line(marker: Mapping[str, Any]) -> str:
    return MARKER_PREFIX + json.dumps(marker, sort_keys=True, separators=(",", ":"))


def parse_progress(lines: Iterable[str]) -> dict[str, Any]:
    markers = []
    for line in lines:
        if line.startswith(MARKER_PREFIX):
            marker = json.loads(line[len(MARKER_PREFIX):])
            if marker.get("record_type") == "terminal_sample":
                markers.append(marker)
    if not markers:
        raise ProgressError("no terminal progress observations")
    for marker in markers:
        _validate_marker(marker)
    identity = tuple(markers[0][key] for key in ("run_id", "stage_id", "suite_id", "target_count"))
    seen: set[str] = set()
    previous_time = ""
    previous_elapsed = -1.0
    for index, marker in enumerate(markers, 1):
        if tuple(marker[key] for key in ("run_id", "stage_id", "suite_id", "target_count")) != identity:
            raise ProgressError("mixed progress identity")
        if marker["sample_id"] in seen:
            raise ProgressError(f"duplicate sample_id: {marker['sample_id']}")
        seen.add(marker["sample_id"])
        if marker["completed_count"] != index:
            raise ProgressError("completed_count is not monotonic and contiguous")
        if marker["completed_at"] < previous_time or marker["elapsed_seconds"] < previous_elapsed:
            raise ProgressError("progress timestamps are out of order")
        previous_time, previous_elapsed = marker["completed_at"], marker["elapsed_seconds"]
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": identity[0], "stage_id": identity[1], "suite_id": identity[2],
        "target_count": identity[3],
        "observations": [
            {key: marker[key] for key in ("sample_id", "completed_at", "elapsed_seconds", "completed_count")}
            for marker in markers
        ],
        "availability": "ready",
    }


def _validate_marker(marker: Mapping[str, Any]) -> None:
    if marker.get("schema_version") != SCHEMA_VERSION or marker.get("record_type") != "terminal_sample":
        raise ProgressError("not a terminal progress marker")
    if any(not marker.get(field) for field in ("run_id", "stage_id", "suite_id", "sample_id")):
        raise ProgressError("progress identity and sample_id are required")
    count, target = marker.get("completed_count"), marker.get("target_count")
    if not isinstance(count, int) or not isinstance(target, int) or not 1 <= count <= target:
        raise ProgressError("completed_count must be within target_count")
    try:
        timestamp = str(marker["completed_at"])
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise ProgressError("completed_at must be an ISO UTC timestamp") from None
    elapsed = marker.get("elapsed_seconds")
    if not isinstance(elapsed, (int, float)) or elapsed < 0:
        raise ProgressError("elapsed_seconds must be non-negative")
