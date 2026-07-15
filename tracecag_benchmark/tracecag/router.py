"""TRACE Gate — hierarchical routing: L0 → L1 → L2.

Cost-bounded fingerprinting (Eq. 3):
  c_route(x) ≤ η · c_L2(x)

If routing cost exceeds budget → bypass L1, route to L2.
"""
import time
from .schema import RequestState, Artifact, DecisionResult
from .normalize import normalize_text
from .fingerprint import cheap_fingerprint, l1_bucket_key
from .pcc import pcc_check
from .scar_l1 import compute_risk, scar_decide
from .patch_engine import patch_ok, render_patch


def exact_key(x: RequestState) -> str:
    return "::".join([
        normalize_text(x.query),
        x.level,
        x.intent,
        x.answer_target,
        x.profile_epoch,
        x.policy_version,
        x.kg_version,
        x.source_version,
        x.freshness_class,
    ])


def route_request(
    x: RequestState,
    cache,
    tau_reuse: float,
    tau_patch: float,
    eta: float = 0.5,
    estimated_l2_ms: float = 2500.0,
) -> DecisionResult:
    start = time.perf_counter()

    # L0: normalized exact match
    key = exact_key(x)
    l0_artifact = cache.get_l0(key)
    if l0_artifact:
        passed, reasons = pcc_check(x, l0_artifact)
        if passed:
            latency = (time.perf_counter() - start) * 1000
            return DecisionResult(
                request_id=x.request_id,
                route="L0",
                accepted=True,
                risk=0.0,
                latency_ms=latency,
                pcc_passed=True,
                pcc_reasons=[],
                output=l0_artifact.response_template,
            )

    # Routing budget check
    fp = cheap_fingerprint(x)
    bucket_key = l1_bucket_key(fp)
    routing_cost_ms = (time.perf_counter() - start) * 1000

    if routing_cost_ms > eta * estimated_l2_ms:
        return DecisionResult(
            request_id=x.request_id,
            route="L2",
            accepted=False,
            risk=1.0,
            latency_ms=routing_cost_ms,
            pcc_passed=False,
            pcc_reasons=["routing_budget_exceeded"],
            output=None,
        )

    # L1: graph-scoped near-hit
    candidates = cache.get_l1_bucket(bucket_key)
    best: Artifact | None = None
    best_risk = 999.0
    best_reasons: list[str] = []

    for artifact in candidates:
        passed, reasons = pcc_check(x, artifact)
        if not passed:
            continue
        risk = compute_risk(x, artifact)
        if risk < best_risk:
            best = artifact
            best_risk = risk
            best_reasons = reasons

    if best is None:
        latency = (time.perf_counter() - start) * 1000
        return DecisionResult(
            request_id=x.request_id,
            route="L2",
            accepted=False,
            risk=1.0,
            latency_ms=latency,
            pcc_passed=False,
            pcc_reasons=["no_pcc_candidate"],
            output=None,
        )

    can_patch = patch_ok(x, best)
    route = scar_decide(x, best, tau_reuse, tau_patch, can_patch)
    latency = (time.perf_counter() - start) * 1000

    if route == "L1_reuse":
        output = best.response_template
        accepted = True
    elif route == "L1_patch":
        output = render_patch(x, best)
        accepted = True
    else:
        output = None
        accepted = False

    return DecisionResult(
        request_id=x.request_id,
        route=route,
        accepted=accepted,
        risk=best_risk,
        latency_ms=latency,
        pcc_passed=True,
        pcc_reasons=best_reasons,
        output=output,
    )
