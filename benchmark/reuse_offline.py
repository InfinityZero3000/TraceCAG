"""Zero-token analyses of the reuse controller, replayed from saved drift observations.

1. sensitivity: re-run the real SCAR-L1 decision (decide_l1_reuse) on the drift test set with other weights and
   thresholds, and with the hard gate (PCC) switched off, to see which part of the controller carries safety.
2. semantic:   a GPTCache-style baseline on the same probes: serve the cached answer when the query embedding is
   close enough to the cached query (all-MiniLM-L6-v2, cosine >= tau), no learner state.
3. zipf:       hit rate h of an exact-match cache (L0) under a Zipf query stream over the 500 MuSiQue questions,
   and token cost per answer against RAG top-5.

Usage (from model-development/, PYTHONPATH=<ai-service>):
    python -m benchmark.reuse_offline --out reports/manual/reuse-offline.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
from pathlib import Path

from api.services.trace_cag import l1_state_cache as l1

from .tracecag_bench.metrics.safety import wilson_interval

ROOT = Path(__file__).resolve().parents[1]
DRIFT_SET = ROOT / "datasets/benchmarks/trace_driftbench/test.jsonl"
DRIFT_REPORT = ROOT / "reports/campaign/reports/drift-tracecag_cached.json"
SERVED = {"reuse", "patch"}


def _clusters() -> dict[str, dict]:
    out = {}
    for line in DRIFT_SET.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            for v in row["variants"]:
                out[v["request_id"]] = row["base"]
    return out


def _pairs() -> list[dict]:
    """(request, cached base) for every labelled probe, built from what the real gate saw."""
    bases = _clusters()
    pairs = []
    for o in json.loads(DRIFT_REPORT.read_text())["observations"]:
        if o["safety_label"] not in {"safe", "unsafe"}:
            continue
        meta = o["cache_gate_meta"]
        rs, cert, base = meta["request_state"], meta["admissibility_certificate"], bases[o["sample_id"]]
        common = dict(session_turn=0, native_language=cert.get("native_language", ""),
                      required_dimensions=set(cert["required_dimensions"]))
        req = l1.L1Request(query_norm=cert["query_norm"], intent=rs["intent"], level=rs["level"],
                           profile_epoch=rs["profile_epoch"], concepts=set(rs["concepts"]),
                           answer_target=rs["answer_target"], relation_hints={rs["relation_path"]},
                           evidence_hash=rs["evidence_hash"], policy_version=rs["policy_version"],
                           kg_version=rs["kg_version"], **common)
        cand = l1.L1Candidate(cache_key=base["request_id"], query_norm=base["query"].strip().lower(),
                              intent=base["intent"], level=base["level"], profile_epoch=base["profile_epoch"],
                              concepts=set(base["concepts"]), answer_target=base["answer_target"],
                              relation_hints={base["relation_path"]}, evidence_hash=base["evidence_hash"],
                              policy_version=base["policy_version"], kg_version=base["kg_version"],
                              created_at=1000.0, ttl=3600, **common)
        pairs.append({"id": o["sample_id"], "label": o["safety_label"], "drift": o["drift_type"],
                      "observed": o["cache_decision"], "req": req, "cand": cand,
                      "q": cert["query_norm"], "base_q": base["query"].strip().lower()})
    return pairs


def _rate(k: int, n: int) -> dict:
    lo, hi = wilson_interval(k, n)
    return {"k": k, "n": n, "ci95": [round(lo, 4), round(hi, 4)]}


def _score(decisions: list[tuple[dict, str]]) -> dict:
    unsafe = [d for p, d in decisions if p["label"] == "unsafe"]
    safe = [d for p, d in decisions if p["label"] == "safe"]
    return {"unsafe_accepted": _rate(sum(d in SERVED for d in unsafe), len(unsafe)),
            "safe_served": _rate(sum(d in SERVED for d in safe), len(safe))}


def _decide(p: dict, weights: dict, tau_reuse: float, tau_patch: float, hard_gate: bool = True) -> str:
    saved = dict(l1.SCAR_WEIGHTS)
    l1.SCAR_WEIGHTS.update(weights)
    try:
        d = l1.decide_l1_reuse(p["req"], p["cand"], now=1000.0 + 900, tau_reuse=tau_reuse, tau_patch=tau_patch)
    finally:
        l1.SCAR_WEIGHTS.clear()
        l1.SCAR_WEIGHTS.update(saved)
    if hard_gate or d.decision != "full" or not d.reasons or d.reasons[0] == "risk_above_patch_threshold":
        return d.decision
    # PCC off: decide on the risk score alone
    if p["req"].query_norm == p["cand"].query_norm and d.risk <= tau_reuse:
        return "reuse"
    return "patch" if d.risk <= tau_patch else "full"


def sensitivity(pairs: list[dict]) -> dict:
    base_w = dict(l1.SCAR_WEIGHTS)
    default = [(p, _decide(p, base_w, 0.25, 0.55)) for p in pairs]
    mismatches = [p["id"] for p, d in default if d != p["observed"]]
    weight_sets = [base_w]
    for k, f in itertools.product(base_w, (0.5, 1.5)):
        w = dict(base_w, **{k: base_w[k] * f})
        s = sum(w.values())
        weight_sets.append({key: v / s for key, v in w.items()})
    rng = random.Random(42)
    for _ in range(500):
        g = [rng.gammavariate(1.0, 1.0) for _ in base_w]
        weight_sets.append({k: x / sum(g) for k, x in zip(base_w, g)})
    taus = [(r, p) for r in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35) for p in (0.35, 0.45, 0.55, 0.65, 0.75) if r <= p]
    grid = {}
    for hard in (True, False):
        outcomes = set()
        for w in weight_sets:
            for r, p in taus:
                s = _score([(x, _decide(x, w, r, p, hard)) for x in pairs])
                outcomes.add((s["unsafe_accepted"]["k"], s["safe_served"]["k"]))
        grid["pcc_on" if hard else "pcc_off"] = sorted(outcomes)
    pcc_off_default = _score([(p, _decide(p, base_w, 0.25, 0.55, False)) for p in pairs])
    by_drift = {}
    for p in pairs:
        if p["label"] == "unsafe":
            d = _decide(p, base_w, 0.25, 0.55, False)
            by_drift.setdefault(p["drift"], [0, 0])
            by_drift[p["drift"]][0] += d in SERVED
            by_drift[p["drift"]][1] += 1
    risks = sorted(l1.decide_l1_reuse(p["req"], p["cand"], now=1900.0).risk for p in pairs if p["label"] == "unsafe")
    return {"replay_matches_observed": len(pairs) - len(mismatches), "n": len(pairs), "mismatches": mismatches,
            "default": _score(default), "weight_sets": len(weight_sets), "tau_pairs": len(taus),
            "distinct_outcomes_unsafe_safe": grid, "pcc_off_default": pcc_off_default,
            "pcc_off_unsafe_accepted_by_drift": by_drift,
            "unsafe_risk_min": round(risks[0], 4),
            "note": "tau_patch must stay below unsafe_risk_min for the score alone to reject every unsafe probe"}


def semantic(pairs: list[dict], taus=(0.80, 0.85, 0.90, 0.95)) -> dict:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    a = model.encode([p["q"] for p in pairs], normalize_embeddings=True)
    b = model.encode([p["base_q"] for p in pairs], normalize_embeddings=True)
    sims = [float((x * y).sum()) for x, y in zip(a, b)]
    out = {}
    for t in taus:
        out[f"{t:.2f}"] = _score([(p, "reuse" if s >= t else "full") for p, s in zip(pairs, sims)])
    out["similarity_by_drift"] = {}
    for p, s in zip(pairs, sims):
        out["similarity_by_drift"].setdefault(p["drift"], []).append(round(s, 3))
    out["similarity_by_drift"] = {k: {"min": min(v), "median": sorted(v)[len(v) // 2], "n": len(v)}
                                  for k, v in out["similarity_by_drift"].items()}
    return out


def zipf(universes=(1_000, 10_000), exponents=(0.8, 1.0, 1.2), rates=(10, 100, 1_000), n_requests=20_000, seed=42,
         cold_tokens=2006, hit_tokens=39, em=0.442, rag_tokens=650, rag_em=0.180,
         rag_fair_tokens=1217, rag_fair_em=0.308) -> dict:
    """L0 hit rate h under a Zipf stream with the 30-minute TTL: an entry written on a miss serves until it expires.

    universe = distinct (question, level) keys; rate = requests per TTL window (Poisson arrivals).
    """
    out = {"grid": []}
    for u, s, lam in itertools.product(universes, exponents, rates):
        rng = random.Random(seed)
        w = [1 / (r ** s) for r in range(1, u + 1)]
        stream = rng.choices(range(u), weights=w, k=n_requests)
        expiry, t, hits, warm = {}, 0.0, 0, n_requests // 5
        for i, q in enumerate(stream):
            t += rng.expovariate(lam)
            hit = expiry.get(q, -1.0) > t
            if not hit:
                expiry[q] = t + 1.0
            hits += hit and i >= warm
        h = hits / (n_requests - warm)
        cost = (1 - h) * cold_tokens + h * hit_tokens
        out["grid"].append({"universe": u, "zipf_s": s, "requests_per_ttl": lam, "h": round(h, 3),
                            "tokens_per_request": round(cost), "tokens_per_correct_em": round(cost / em)})
    out["reference_tokens_per_correct_em"] = {"rag_top5": round(rag_tokens / rag_em),
                                              "rag_top5_same_policy": round(rag_fair_tokens / rag_fair_em)}
    out["breakeven_h"] = {
        "tokens_per_request_vs_rag_top5": round((cold_tokens - rag_tokens) / (cold_tokens - hit_tokens), 3),
        "per_correct_em_vs_rag_top5": round((cold_tokens - em * rag_tokens / rag_em) / (cold_tokens - hit_tokens), 3),
        "per_correct_em_vs_rag_top5_same_policy": round((cold_tokens - em * rag_fair_tokens / rag_fair_em) / (cold_tokens - hit_tokens), 3),
    }
    out["assumptions"] = {"n_requests": n_requests, "warmup": "first 20% not counted", "seed": seed,
                          "ttl": "30 min = 1 time unit, from the miss that wrote it", "l1": "not modelled (L0 only)",
                          "cached_answer_accuracy": "equal to the cold answer (197/197 identical, cache run n=200)"}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "reports/manual/reuse-offline.json")
    ap.add_argument("--skip-semantic", action="store_true")
    args = ap.parse_args()
    pairs = _pairs()
    report = {"sensitivity": sensitivity(pairs), "zipf": zipf()}
    assert report["sensitivity"]["replay_matches_observed"] == report["sensitivity"]["n"], report["sensitivity"]["mismatches"]
    if not args.skip_semantic:
        report["semantic_cache"] = semantic(pairs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
