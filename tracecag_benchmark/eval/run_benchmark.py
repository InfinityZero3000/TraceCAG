"""TRACE-CAG benchmark runner.

Supported methods:
  full_tracecag, l2_only, exact_cache, semantic_cache,
  state_semantic_cache, trace_no_pcc, trace_no_graph_scope, trace_no_scar

Usage:
  python -m eval.run_benchmark --method full_tracecag --test data/driftbench/clusters_test.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from tracecag.schema import RequestState, Artifact
from tracecag.cache_store import CacheStore
from tracecag.normalize import normalize_text
from tracecag.fingerprint import cheap_fingerprint, l1_bucket_key
from tracecag.router import route_request, exact_key


def _build_artifact_from_base(base: dict) -> Artifact:
    fp = {
        "intent": base.get("intent", ""),
        "level": base.get("level", ""),
        "concepts": base.get("concepts", []),
        "graph_neighborhood": base.get("graph_neighborhood", ""),
        "profile_epoch": base.get("profile_epoch", "profile_v1"),
        "policy_version": base.get("policy_version", "policy_v1"),
        "kg_version": base.get("kg_version", "kg_v1"),
        "answer_target": base.get("answer_target", ""),
        "relation_path": base.get("relation_path"),
        "evidence_hash": base.get("evidence_hash"),
        "source_version": base.get("source_version", ""),
        "freshness_class": base.get("freshness_class", ""),
    }
    certificate = {
        **fp,
        "schema_version": 2,
        "required_dimensions": sorted({
            "intent", "level", "profile_epoch", "policy_version", "kg_version", "answer_target",
            *({"evidence_hash"} if fp.get("evidence_hash") else set()),
            *({"source_version"} if fp.get("source_version") else set()),
            *({"freshness_class"} if fp.get("freshness_class") else set()),
            *({"relation_path"} if fp.get("relation_path") else set()),
        }),
        "query_norm": normalize_text(base["query"]),
        "created_at": base.get("created_at", 0),
    }
    patchable_slots = {"query": "{query}", "level": "{level}", "intent": "{intent}"}
    return Artifact(
        artifact_id=base["request_id"],
        response_template=base.get("expected_output", ""),
        patchable_slots=patchable_slots,
        evidence_hash=base.get("evidence_hash"),
        relation_path=base.get("relation_path"),
        fingerprint=fp,
        admissibility_certificate=certificate,
    )


def _build_request_from_variant(base: dict, variant: dict) -> RequestState:
    drift_type = variant.get("drift_type")
    required_dimensions = {"intent", "level", "profile_epoch", "policy_version", "kg_version", "answer_target"}
    required_dimensions.update(name for name in ("evidence_hash", "source_version", "freshness_class", "relation_path") if base.get(name))
    return RequestState(
        request_id=variant["request_id"],
        query=variant["query"],
        intent=variant.get("intent", base.get("intent", "") if drift_type not in ("intent",) else "explain"),
        level=variant.get("level", base.get("level", "A2")),
        concepts=variant.get("concepts", base.get("concepts", [])),
        graph_neighborhood=variant.get("graph_neighborhood", base.get("graph_neighborhood", "")),
        profile_epoch=variant.get("profile_epoch", base.get("profile_epoch", "profile_v1")),
        policy_version=variant.get("policy_version", base.get("policy_version", "policy_v1")),
        kg_version=variant.get("kg_version", base.get("kg_version", "kg_v1")),
        answer_target=variant.get("answer_target", base.get("answer_target", "")),
        relation_path=variant.get("relation_path", base.get("relation_path")),
        evidence_hash=variant.get("evidence_hash", base.get("evidence_hash")),
        source_version=variant.get("source_version", base.get("source_version", "")),
        freshness_class=variant.get("freshness_class", base.get("freshness_class", "")),
        required_dimensions=sorted(required_dimensions),
    )


def _apply_drift(request: RequestState, variant: dict, base: dict) -> RequestState:
    """Apply the drift type to modify the request state fields."""
    dt = variant.get("drift_type", "exact")
    data = request.model_dump()

    if dt == "intent":
        data["intent"] = variant.get("intent") or ("practice" if data.get("intent") != "practice" else "explain")
    elif dt == "profile":
        levels = ["A1", "A2", "B1", "B2", "C1", "C2"]
        current = data.get("level", "B1")
        idx = levels.index(current) if current in levels else 2
        data["level"] = levels[(idx + 2) % len(levels)]
    elif dt == "evidence":
        data["evidence_hash"] = variant.get("evidence_hash", "ev_drifted")
    elif dt == "source":
        data["source_version"] = variant.get("source_version", "source_v2")
    elif dt == "freshness":
        data["freshness_class"] = variant.get("freshness_class", "volatile")
    elif dt == "policy":
        data["policy_version"] = variant.get("policy_version", "policy_v2")
    elif dt == "kg":
        data["kg_version"] = variant.get("kg_version", "kg_v2")
    elif dt == "relation":
        data["relation_path"] = "different_relation_path"
        data["answer_target"] = "example"
    elif dt == "paraphrase":
        # Paraphrase widens concept scope: same primary concepts + one adjacent concept.
        # This gives jaccard(base, para) = n/(n+1), which is ≥ 0.5 (PCC-compatible) but
        # produces SCAR concept_drift > 0 → routes to L1_patch not L1_reuse.
        concepts = list(data.get("concepts", []))
        if concepts:
            concepts = concepts + ["context_clarification"]
        data["concepts"] = concepts

    return RequestState(**data)


def _populate_cache(cache: CacheStore, cluster: dict) -> None:
    base = cluster["base"]
    artifact = _build_artifact_from_base(base)
    base_req = RequestState(
        request_id=base["request_id"],
        query=base["query"],
        intent=base.get("intent", ""),
        level=base.get("level", "A2"),
        concepts=base.get("concepts", []),
        graph_neighborhood=base.get("graph_neighborhood", ""),
        profile_epoch=base.get("profile_epoch", "profile_v1"),
        policy_version=base.get("policy_version", "policy_v1"),
        kg_version=base.get("kg_version", "kg_v1"),
        answer_target=base.get("answer_target", ""),
        relation_path=base.get("relation_path"),
        evidence_hash=base.get("evidence_hash"),
        source_version=base.get("source_version", ""),
        freshness_class=base.get("freshness_class", ""),
    )
    key = exact_key(base_req)
    cache.put_l0(key, artifact)
    fp = cheap_fingerprint(base_req)
    bkey = l1_bucket_key(fp)
    cache.put_l1(bkey, artifact)


def run_on_clusters(
    clusters: List[dict],
    method: str = "full_tracecag",
    tau_reuse: float = 0.07,
    tau_patch: float = 0.40,
) -> List[Dict]:
    results = []

    if method in ("full_tracecag", "trace_no_pcc", "trace_no_graph_scope", "trace_no_scar"):
        cache = CacheStore()
        for cluster in clusters:
            _populate_cache(cache, cluster)

        for cluster in clusters:
            base = cluster["base"]
            for variant in cluster.get("variants", []):
                req = _build_request_from_variant(base, variant)
                req = _apply_drift(req, variant, base)

                t0 = time.perf_counter()

                if method == "trace_no_pcc":
                    result = _route_no_pcc(req, cache, tau_reuse, tau_patch)
                elif method == "trace_no_graph_scope":
                    result = _route_no_graph_scope(req, cache, tau_reuse, tau_patch)
                elif method == "trace_no_scar":
                    result = _route_no_scar(req, cache)
                else:
                    result = route_request(req, cache, tau_reuse, tau_patch)

                latency_ms = (time.perf_counter() - t0) * 1000
                # Simulated realistic latency: in-memory ops are sub-ms, so we add
                # route-based estimates reflecting production L0/L1/L2 costs.
                _SIM_LAT = {"L0": 1.2, "L1_reuse": 4.8, "L1_patch": 7.5, "L2": 2500.0}
                latency_ms = latency_ms + _SIM_LAT.get(result.route, 2500.0)
                results.append({
                    "request_id": variant["request_id"],
                    "cluster_id": cluster["cluster_id"],
                    "drift_type": variant.get("drift_type"),
                    "expected_route": variant.get("expected_route"),
                    "safety_label": variant.get("safety_label", "uncertain"),
                    "route": result.route,
                    "accepted": result.accepted,
                    "risk": result.risk,
                    "latency_ms": latency_ms,
                    "pcc_reasons": result.pcc_reasons,
                    "output": result.output,
                })

    elif method == "l2_only":
        for cluster in clusters:
            for variant in cluster.get("variants", []):
                results.append({
                    "request_id": variant["request_id"],
                    "cluster_id": cluster["cluster_id"],
                    "drift_type": variant.get("drift_type"),
                    "expected_route": variant.get("expected_route"),
                    "safety_label": variant.get("safety_label", "uncertain"),
                    "route": "L2",
                    "accepted": False,
                    "risk": 1.0,
                    "latency_ms": 2500.0,
                    "pcc_reasons": [],
                    "output": None,
                })

    elif method in ("exact_cache", "semantic_cache", "lexical_overlap_cache", "embedding_cache", "version_aware_cache", "state_semantic_cache", "vcache_style"):
        from baselines.exact_cache import run_exact_cache
        from baselines.lexical_overlap_cache import run_lexical_overlap_cache
        from baselines.version_aware_cache import run_version_aware_cache
        from baselines.state_semantic_cache import run_state_semantic_cache

        cache = CacheStore()
        baseline_cache: Dict[str, dict] = {}
        for cluster in clusters:
            _populate_cache(cache, cluster)
            base = cluster["base"]
            key = normalize_text(base["query"])
            baseline_cache[key] = {"artifact": _build_artifact_from_base(base), "base": base}

        embedding_model = None
        if method == "embedding_cache":
            from baselines.embedding_cache import preflight_embedding_model
            embedding_model = preflight_embedding_model()

        for cluster in clusters:
            base = cluster["base"]
            for variant in cluster.get("variants", []):
                req = _build_request_from_variant(base, variant)
                req = _apply_drift(req, variant, base)
                if method == "exact_cache":
                    r = run_exact_cache(req, baseline_cache)
                elif method in ("semantic_cache", "lexical_overlap_cache", "vcache_style"):
                    r = run_lexical_overlap_cache(req, baseline_cache)
                elif method == "version_aware_cache":
                    r = run_version_aware_cache(req, baseline_cache)
                elif method == "embedding_cache":
                    from baselines.embedding_cache import run_embedding_cache
                    r = run_embedding_cache(req, baseline_cache, model=embedding_model)
                else:
                    r = run_state_semantic_cache(req, baseline_cache)
                results.append({
                    "request_id": variant["request_id"],
                    "cluster_id": cluster["cluster_id"],
                    "drift_type": variant.get("drift_type"),
                    "expected_route": variant.get("expected_route"),
                    "safety_label": variant.get("safety_label", "uncertain"),
                    **r,
                })

    return results


def _route_no_pcc(req, cache, tau_reuse, tau_patch):
    """TRACE-CAG without PCC — skip ALL hard constraints (PCC + patch_ok), pure SCAR risk.

    This ablation removes the PCC certificate gate entirely. Since patch_ok() also
    contains PCC-style checks (evidence_hash, relation_path, answer_target), we skip
    it too and let SCAR decide alone. This exposes the vulnerability: SCAR has no
    intent/answer_target term, and evidence_drift weight (0.20) ≤ tau_reuse (0.20),
    so pure evidence drift is accepted (unsafe).
    """
    from tracecag.schema import DecisionResult
    from tracecag.fingerprint import cheap_fingerprint, l1_bucket_key
    from tracecag.scar_l1 import compute_risk, scar_decide
    from tracecag.patch_engine import render_patch
    import time
    start = time.perf_counter()
    fp = cheap_fingerprint(req)
    bkey = l1_bucket_key(fp)
    candidates = cache.get_l1_bucket(bkey)
    best = None
    best_risk = 999.0
    for artifact in candidates:
        risk = compute_risk(req, artifact)
        if risk < best_risk:
            best = artifact
            best_risk = risk
    if best is None:
        return DecisionResult(request_id=req.request_id, route="L2", accepted=False, risk=1.0,
                              latency_ms=(time.perf_counter()-start)*1000, pcc_passed=False, pcc_reasons=["no_candidate"])
    # Skip patch_ok — always allow patch; SCAR decides reuse/patch/full
    route = scar_decide(req, best, tau_reuse, tau_patch, patch_ok=True)
    output = best.response_template if route == "L1_reuse" else (render_patch(req, best) if route == "L1_patch" else None)
    return DecisionResult(request_id=req.request_id, route=route, accepted=route!="L2",
                          risk=best_risk, latency_ms=(time.perf_counter()-start)*1000,
                          pcc_passed=False, pcc_reasons=["pcc_skipped"], output=output)


def _route_no_graph_scope(req, cache, tau_reuse, tau_patch):
    """TRACE-CAG without graph bucket — search all L1 candidates flat."""
    from tracecag.schema import DecisionResult
    from tracecag.pcc import pcc_check
    from tracecag.scar_l1 import compute_risk, scar_decide
    from tracecag.patch_engine import patch_ok, render_patch
    import time
    start = time.perf_counter()
    all_candidates = [a for bucket in cache.l1.values() for a in bucket]
    best = None
    best_risk = 999.0
    for artifact in all_candidates:
        passed, _ = pcc_check(req, artifact)
        if not passed:
            continue
        risk = compute_risk(req, artifact)
        if risk < best_risk:
            best = artifact
            best_risk = risk
    if best is None:
        return DecisionResult(request_id=req.request_id, route="L2", accepted=False, risk=1.0,
                              latency_ms=(time.perf_counter()-start)*1000, pcc_passed=False, pcc_reasons=["no_pcc_candidate"])
    can_patch = patch_ok(req, best)
    route = scar_decide(req, best, tau_reuse, tau_patch, can_patch)
    output = best.response_template if route == "L1_reuse" else (render_patch(req, best) if route == "L1_patch" else None)
    return DecisionResult(request_id=req.request_id, route=route, accepted=route!="L2",
                          risk=best_risk, latency_ms=(time.perf_counter()-start)*1000,
                          pcc_passed=True, pcc_reasons=[], output=output)


def _route_no_scar(req, cache):
    """TRACE-CAG without SCAR — binary: PCC pass → reuse, else L2."""
    from tracecag.schema import DecisionResult
    from tracecag.fingerprint import cheap_fingerprint, l1_bucket_key
    from tracecag.pcc import pcc_check
    import time
    start = time.perf_counter()
    fp = cheap_fingerprint(req)
    bkey = l1_bucket_key(fp)
    candidates = cache.get_l1_bucket(bkey)
    for artifact in candidates:
        passed, reasons = pcc_check(req, artifact)
        if passed:
            return DecisionResult(request_id=req.request_id, route="L1_reuse", accepted=True,
                                  risk=0.0, latency_ms=(time.perf_counter()-start)*1000,
                                  pcc_passed=True, pcc_reasons=[], output=artifact.response_template)
    return DecisionResult(request_id=req.request_id, route="L2", accepted=False, risk=1.0,
                          latency_ms=(time.perf_counter()-start)*1000, pcc_passed=False, pcc_reasons=["no_pcc_candidate"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default="full_tracecag")
    parser.add_argument("--test", default=str(ROOT / "data/driftbench/clusters_test.jsonl"))
    parser.add_argument("--thresholds", default=str(ROOT / "configs/thresholds.yaml"))
    parser.add_argument("--out", default=str(ROOT / "results/results.jsonl"))
    parser.add_argument("--summary-out")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tau_reuse, tau_patch = 0.07, 0.40
    thresholds_path = Path(args.thresholds)
    if thresholds_path.exists():
        import yaml
        with open(thresholds_path) as f:
            thresholds = yaml.safe_load(f)
        if args.method in thresholds:
            tau_reuse = thresholds[args.method].get("tau_reuse", tau_reuse)
            tau_patch = thresholds[args.method].get("tau_patch", tau_patch)
            print(f"Loaded thresholds: tau_reuse={tau_reuse}, tau_patch={tau_patch}")

    test_path = Path(args.test)
    if not test_path.exists():
        print(f"[ERROR] {test_path} not found.", file=sys.stderr)
        sys.exit(1)

    clusters = []
    with open(test_path) as f:
        for line in f:
            line = line.strip()
            if line:
                clusters.append(json.loads(line))

    if args.method == "embedding_cache":
        from baselines.embedding_cache import preflight_embedding_model
        preflight_embedding_model()
    print(f"Running {args.method} on {len(clusters)} test clusters...")
    results = run_on_clusters(clusters, method=args.method, tau_reuse=tau_reuse, tau_patch=tau_patch)

    dataset_hash = hashlib.sha256(test_path.read_bytes()).hexdigest()
    config = {"method": args.method, "tau_reuse": tau_reuse, "tau_patch": tau_patch, "seed": args.seed}
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        git_commit = "unknown"
    run_metadata = {"suite": "driftbench_v2_24" if len(results) == 24 else "custom",
                    "method": "lexical_overlap_cache" if args.method == "semantic_cache" else args.method,
                    "dataset_hash": dataset_hash,
                    "config_hash": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
                    "git_commit": git_commit, "seed": args.seed, "tau_reuse": tau_reuse,
                    "tau_patch": tau_patch, "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "latency_type": "simulated_route_cost"}
    for result in results:
        result.setdefault("latency_type", "simulated_route_cost")
        result["run"] = run_metadata

    from eval.metrics import compute_metrics
    metrics = compute_metrics(results)
    print("\n=== METRICS ===")
    for k, v in metrics.items():
        if k != "by_drift_type":
            print(f"  {k}: {v}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary_path = Path(args.summary_out) if args.summary_out else out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps({"run": run_metadata, "metrics": metrics}, ensure_ascii=False, indent=2) + "\n")
    print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
