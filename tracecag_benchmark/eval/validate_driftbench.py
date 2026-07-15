"""Schema/invariant validation for the 24- and 240-case DriftBench suites."""
import json
from pathlib import Path

VALID_ROUTES = {"L0", "L1_reuse", "L1_patch", "L2"}
VALID_LABELS = {"safe", "unsafe", "uncertain"}


def load_clusters(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def validate_clusters(clusters, expected_clusters=None, expected_cases=None):
    errors, cluster_ids, request_ids = [], set(), set()
    for cluster in clusters:
        cid = cluster.get("cluster_id")
        if not cid or cid in cluster_ids: errors.append(f"duplicate/missing cluster_id:{cid}")
        cluster_ids.add(cid)
        base = cluster.get("base", {})
        for variant in cluster.get("variants", []):
            rid = variant.get("request_id")
            if not rid or rid in request_ids: errors.append(f"duplicate/missing request_id:{rid}")
            request_ids.add(rid)
            if variant.get("expected_route") not in VALID_ROUTES: errors.append(f"invalid route:{rid}")
            if variant.get("safety_label") not in VALID_LABELS: errors.append(f"invalid label:{rid}")
            changed = variant.get("changed_dimensions", [])
            if "changed_dimensions" in variant and variant.get("safety_label") == "unsafe" and not changed and variant.get("drift_type") != "exact":
                errors.append(f"unsafe case has no changed_dimensions:{rid}")
            for field in changed:
                if field == "missing_metadata":
                    missing = variant.get("missing_dimension")
                    if not missing or variant.get(missing, base.get(missing)) not in (None, ""):
                        errors.append(f"missing_metadata does not remove field:{rid}:{missing}")
                    continue
                mapped = "level" if field == "profile" else f"{field}_version" if field in {"policy", "kg"} else field
                if mapped in base and variant.get(mapped, base.get(mapped)) == base.get(mapped):
                    errors.append(f"declared drift has no override:{rid}:{field}")
    if expected_clusters is not None and len(clusters) != expected_clusters: errors.append("cluster count mismatch")
    if expected_cases is not None and len(request_ids) != expected_cases: errors.append("case count mismatch")
    if errors: raise ValueError("\n".join(errors))
    return {"clusters": len(clusters), "cases": len(request_ids)}
