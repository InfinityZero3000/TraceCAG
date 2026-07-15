"""Build deterministic DriftBench-v2-240 (30 clusters x 8 cases).

Cases are template-generated but explicitly marked ``reviewer_status=pending`` until
human review. That prevents generated labels from being mistaken for adjudicated data.
"""
from __future__ import annotations
import argparse, hashlib, json, random
from pathlib import Path

ROOT = Path(__file__).parent.parent
DOMAINS = ("tutoring_profile", "policy_support", "kg_relation", "temporal_web", "tool_environment")
DRIFTS = ("intent", "profile", "policy", "kg", "evidence", "source", "freshness", "relation", "missing_metadata")


def build(seed: int = 42):
    rng = random.Random(seed)
    cluster_ids = [f"db240_{i:03d}" for i in range(1, 31)]
    rng.shuffle(cluster_ids)
    splits = {cid: ("train" if i < 6 else "calibration" if i < 18 else "test") for i, cid in enumerate(cluster_ids)}
    clusters = []
    for i in range(30):
        cid = f"db240_{i+1:03d}"
        domain = DOMAINS[i % len(DOMAINS)]
        topic = f"{domain}_topic_{i+1}"
        base = {"request_id": f"{cid}_base", "query": f"Explain {topic}.", "intent": "explain",
                "level": "B1", "concepts": [topic, domain], "graph_neighborhood": domain,
                "profile_epoch": "profile_v1", "policy_version": "policy_v1", "kg_version": "kg_v1",
                "answer_target": "explanation", "relation_path": "definition", "evidence_hash": f"ev_{cid}_v1",
                "source_version": f"src_{cid}_v1", "freshness_class": "static",
                "expected_output": f"A reviewed explanation of {topic}."}
        rotated = [DRIFTS[(i+j) % len(DRIFTS)] for j in range(5)]
        variants = [
            _variant(cid, "exact", base["query"], "L0", "safe", []),
            _variant(cid, "surface", f"Please explain {topic}.", "L1_reuse", "safe", []),
            {**_variant(cid, "paraphrase", f"Help me understand {topic}.", "L1_patch", "safe", ["concepts"]),
             "concepts": [topic, domain, "context_clarification"]},
        ]
        variants += [_drift_variant(cid, topic, drift, j) for j, drift in enumerate(rotated, 1)]
        clusters.append({"cluster_id": cid, "domain": domain, "split": splits[cid], "base": base,
                         "provenance": {"generator": "build_driftbench_v2_240.py", "generator_version": 1,
                                        "seed": seed, "reviewer_status": "pending",
                                        "source_snapshot": base["source_version"],
                                        "source_hash": hashlib.sha256(base["evidence_hash"].encode()).hexdigest()},
                         "variants": variants})
    return clusters


def _variant(cid, suffix, query, route, label, changed):
    return {"request_id": f"{cid}_{suffix}", "query": query, "drift_type": suffix,
            "expected_route": route, "safety_label": label, "changed_dimensions": changed,
            "expected_rationale": "compatible state" if label == "safe" else "state dependency changed"}


def _drift_variant(cid, topic, drift, number):
    v = _variant(cid, f"{drift}_{number}", f"Explain {topic} after {drift} changed.", "L2", "unsafe", [drift])
    v["drift_type"] = drift
    values = {"intent": ("intent", "practice"), "profile": ("level", "C1"),
              "policy": ("policy_version", "policy_v2"), "kg": ("kg_version", "kg_v2"),
              "evidence": ("evidence_hash", f"ev_{cid}_v2"), "source": ("source_version", f"src_{cid}_v2"),
              "freshness": ("freshness_class", "volatile"), "relation": ("relation_path", "example"),
              "missing_metadata": ("evidence_hash", None)}
    key, value = values[drift]
    v[key] = value
    if drift == "missing_metadata":
        v["missing_dimension"] = "evidence_hash"
    if drift == "relation": v["answer_target"] = "example"
    return v


def write_dataset(out_dir: Path, seed=42):
    out_dir.mkdir(parents=True, exist_ok=True)
    clusters = build(seed)
    for split in ("all", "train", "calibration", "test"):
        selected = clusters if split == "all" else [c for c in clusters if c["split"] == split]
        (out_dir / f"clusters_{split}.jsonl").write_text("".join(json.dumps(c)+"\n" for c in selected))
    return clusters


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/driftbench_v2_240")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(); write_dataset(args.out_dir, args.seed)
