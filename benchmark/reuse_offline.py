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
import bisect
import itertools
import json
import math
import os
import random
from pathlib import Path

from api.services.trace_cag import l1_state_cache as l1

try:
    from .tracecag_bench.metrics.safety import wilson_interval
except ImportError:  # loaded by file path in pytest, where `benchmark` can resolve to benchmark/benchmark.py
    from tracecag_bench.metrics.safety import wilson_interval

ROOT = Path(__file__).resolve().parents[1]
DRIFT_SET = ROOT / "datasets/benchmarks/trace_driftbench/test.jsonl"
DRIFT_REPORT = ROOT / os.environ.get("REUSE_OFFLINE_DRIFT", "reports/campaign/reports/drift-tracecag_cached.json")
SERVED = {"reuse", "patch"}


def _clusters() -> dict[str, dict]:
    out = {}
    for line in DRIFT_SET.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            for v in row["variants"]:
                out[v["request_id"]] = row["base"]
    return out


NOT_REPLAYABLE: list[str] = []


def _pairs() -> list[dict]:
    """(request, cached base) for every labelled probe, built from what the real gate saw."""
    bases = _clusters()
    pairs = []
    NOT_REPLAYABLE.clear()
    for o in json.loads(DRIFT_REPORT.read_text())["observations"]:
        if o["safety_label"] not in {"safe", "unsafe"}:
            continue
        meta = o["cache_gate_meta"]
        # not replayable: the gate never ran, or a SAFE probe found no candidate (its seed call failed, so the cached base the
        # replay assumes does not exist). An unsafe probe with no candidate replays as `full` like the gate did.
        if "request_state" not in meta or (o["safety_label"] == "safe" and "no_compatible_candidate" in (meta.get("reasons") or [])):
            NOT_REPLAYABLE.append(o["sample_id"])
            continue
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
    return {"replay_matches_observed": len(pairs) - len(mismatches), "n": len(pairs), "mismatches": mismatches, "not_replayable": list(NOT_REPLAYABLE),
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


def _zipf_cum(u: int, s: float) -> list[float]:
    return list(itertools.accumulate(1 / (r ** s) for r in range(1, u + 1)))


def epoch_analytic(universe: int, s: float, lam: float, beta: float, scope: str, learners: int) -> float:
    """Renewal argument: an entry serves for W = min(1, Exp(beta)); hits per cycle = r*E[W], requests per cycle = 1 + r*E[W]."""
    m = 1.0 if beta == 0 else (1 - math.exp(-beta)) / beta
    cum = _zipf_cum(universe, s)
    z = cum[-1]
    big = lam * (learners if scope == "shared" else 1)
    return sum((1 / (r ** s) / z) * (big * m / (r ** s) / z) / (1 + big * m / (r ** s) / z) for r in range(1, universe + 1))


def zipf_epoch(universe: int = 10_000, s: float = 1.0, lam: float = 10, beta: float = 0.0, scope: str = "per_user",
               learners: int = 50, n_requests: int = 20_000, seed: int = 42) -> float:
    """L0 hit rate when each learner's epoch bump (Poisson, beta per TTL) invalidates that learner's cached entries."""
    assert scope in ("per_user", "shared")
    rng = random.Random(seed)
    total = learners * lam
    qs = rng.choices(range(universe), cum_weights=_zipf_cum(universe, s), k=n_requests)
    t, times = 0.0, []
    for _ in range(n_requests):
        t += rng.expovariate(total)
        times.append(t)
    bumps: list[list[float]] = [[] for _ in range(learners)]
    if beta > 0:
        for b in bumps:
            x = rng.expovariate(beta)
            while x <= t:
                b.append(x)
                x += rng.expovariate(beta)
    users = [rng.randrange(learners) for _ in range(n_requests)]
    entries, hits, warm = {}, 0, n_requests // 5
    for i, (q, u, t) in enumerate(zip(qs, users, times)):
        key = (u, q) if scope == "per_user" else q
        e = entries.get(key)
        hit = e is not None and e[0] > t and bisect.bisect_right(bumps[e[1]], t) == e[2]
        if not hit:
            entries[key] = (t + 1.0, u, bisect.bisect_right(bumps[u], t))
        hits += hit and i >= warm
    return hits / (n_requests - warm)


def epoch_report(universes=(1_000, 10_000), lams=(2, 10, 30), betas=(0, 0.5, 2, 10), s=1.0, learners=50,
                 n_requests=30_000, seed=42) -> dict:
    grid = []
    for scope, u, lam, beta in itertools.product(("per_user", "shared"), universes, lams, betas):
        h = zipf_epoch(u, s, lam, beta, scope, learners, n_requests, seed)
        grid.append({"scope": scope, "universe": u, "zipf_s": s, "lambda_per_ttl": lam, "beta_per_ttl": beta,
                     "h": round(h, 3), "h_analytic": round(epoch_analytic(u, s, lam, beta, scope, learners), 3)})
    return {"grid": grid, "assumptions": {
        "learners": learners, "n_requests": n_requests, "seed": seed, "warmup": "first 20% not counted",
        "ttl": "30 min = 1 time unit, from the miss that wrote it (not refreshed on hit)",
        "arrivals": "each learner asks as Poisson(lambda per TTL); keys iid Zipf(universe, s); universe = distinct questions",
        "epoch": "each learner's epoch bumps as an independent Poisson(beta per TTL); the cache key/certificate "
                 "embeds the exact epoch, so a bump invalidates every entry written under the previous epoch",
        "per_user": "key = (user, question); only that user's bumps matter",
        "shared": "key = question; the entry is stamped with its CREATOR's epoch, so only the creator's bumps "
                  "invalidate it (any learner's miss rewrites it under that learner's epoch); a hit by another learner "
                  "is assumed epoch-compatible (answer independent of the reader's state, as for a shared L0 answer)",
        "analytic": "h = sum_q p_q * r_q*m/(1+r_q*m), r_q = Lambda*p_q (Lambda = lambda per_user, L*lambda shared), "
                    "m = E[min(1, Exp(beta))] = (1-exp(-beta))/beta (1 if beta=0); ignores warm-up and finite n",
        "l1": "not modelled (L0 only)"}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--skip-semantic", action="store_true")
    ap.add_argument("--epoch-only", action="store_true", help="only the epoch-invalidation Zipf model (0 tokens)")
    args = ap.parse_args()
    if args.epoch_only:
        out = args.out or ROOT / "reports/manual/reuse-offline-epoch.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(epoch_report(), indent=2))
        return
    args.out = args.out or ROOT / "reports/manual/reuse-offline.json"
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
