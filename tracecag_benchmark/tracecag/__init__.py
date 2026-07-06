"""TRACE-CAG benchmark core package."""
from .schema import RequestState, Artifact, DecisionResult, Route, SafetyLabel
from .normalize import normalize_text
from .fingerprint import cheap_fingerprint, l1_bucket_key
from .pcc import pcc_check, jaccard
from .scar_l1 import compute_risk, scar_decide
from .patch_engine import patch_ok, render_patch
from .cache_store import CacheStore
from .router import route_request

__all__ = [
    "RequestState", "Artifact", "DecisionResult", "Route", "SafetyLabel",
    "normalize_text",
    "cheap_fingerprint", "l1_bucket_key",
    "pcc_check", "jaccard",
    "compute_risk", "scar_decide",
    "patch_ok", "render_patch",
    "CacheStore",
    "route_request",
]
