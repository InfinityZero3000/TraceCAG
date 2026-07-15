"""Core data models for TRACE-CAG benchmark."""
from __future__ import annotations

import time
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

Route = Literal["L0", "L1_reuse", "L1_patch", "L2"]
SafetyLabel = Literal["safe", "unsafe", "uncertain"]


class RequestState(BaseModel):
    """Domain-parametric request-state tuple x_D."""
    request_id: str
    query: str
    intent: str
    level: str
    concepts: List[str] = Field(default_factory=list)
    graph_neighborhood: str = ""
    profile_epoch: str = "profile_v1"
    policy_version: str = "policy_v1"
    kg_version: str = "kg_v1"
    answer_target: str = ""
    relation_path: Optional[str] = None
    evidence_hash: Optional[str] = None
    source_version: str = ""
    freshness_class: str = ""
    required_dimensions: List[str] = Field(default_factory=list)


class Artifact(BaseModel):
    """Reusable artifact m stored in the cache."""
    artifact_id: str
    response_template: str
    patchable_slots: Dict[str, str] = Field(default_factory=dict)
    evidence_hash: Optional[str] = None
    relation_path: Optional[str] = None
    fingerprint: Dict = Field(default_factory=dict)
    admissibility_certificate: Dict = Field(default_factory=dict)
    created_at: float = Field(default_factory=time.time)
    safe_hits: int = 0
    unsafe_hits: int = 0


class DecisionResult(BaseModel):
    """Output of the TRACE Gate routing decision."""
    request_id: str
    route: Route
    accepted: bool
    risk: float
    latency_ms: float
    pcc_passed: bool
    pcc_reasons: List[str] = Field(default_factory=list)
    output: Optional[str] = None
