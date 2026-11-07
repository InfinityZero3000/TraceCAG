"""Simulated learner states for the KG benchmark; protocol: docs/TRACE_CAG.md 5.7.4. Pure, no network.

Mastery is assigned from sha256(concept_id), so `opp_a` / `opp_b` neither reveal the gold concepts nor depend on
the errors in the sentence. `oracle` is the only learner that reads gold labels (tier 1 upper bound, never a headline).
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any, Iterable

WEAK, STRONG = 0.2, 0.8
STABILITY_DAYS = 30.0
STATE_EPOCH = 1
LEARNERS = ("opp_a", "opp_b", "oracle")


def _digest(concept_id: str) -> bytes:
    return hashlib.sha256(concept_id.encode("utf-8")).digest()


def has_record(concept_id: str, density: float) -> bool:
    return int.from_bytes(_digest(concept_id)[:4], "big") / 2**32 < density


def mastery_of(learner: str, concept_id: str, gold: Iterable[str] = ()) -> float:
    if learner == "oracle":
        return WEAK if concept_id in set(gold) else STRONG
    if learner not in LEARNERS:
        raise ValueError(f"unknown learner {learner!r}")
    weak_for_a = _digest(concept_id)[4] & 1 == 0
    return WEAK if weak_for_a == (learner == "opp_a") else STRONG


def fake_states(
    learner: str,
    concept_ids: Iterable[str],
    *,
    density: float = 1.0,
    gold: Iterable[str] = (),
    now: datetime | None = None,
) -> dict[str, dict[str, Any]]:
    """What `LearnerStateClient.batch_get` would return: one record per id that has one, none for the rest."""
    stamp = (now or datetime.now(timezone.utc)).isoformat()
    gold = frozenset(gold)
    out: dict[str, dict[str, Any]] = {}
    for cid in dict.fromkeys(str(c) for c in concept_ids):
        if learner != "oracle" and not has_record(cid, density):
            continue
        m = mastery_of(learner, cid, gold)
        out[cid] = {
            "concept_id": cid,
            "mastery_probability": m,
            "stability_days": STABILITY_DAYS,
            "last_interacted_at": stamp,
            "error_count": 3 if m == WEAK else 0,
        }
    return out


class FakeLearnerStateClient:
    """Drop-in for `get_learner_state_client()`; the harness sets learner, density and gold between turns. `now` pins the record time."""

    def __init__(self, learner: str = "opp_a", density: float = 1.0, gold: Iterable[str] = (), now: datetime | None = None) -> None:
        self.learner, self.density, self.gold, self.now = learner, density, frozenset(gold), now
        self.calls = 0

    async def batch_get(self, user_id: str, concept_ids: list[str], *, deadline: float):
        from api.clients.learner_state_client import LearnerStateResult

        self.calls += 1
        ids = list(dict.fromkeys(concept_ids))[:100]
        states = fake_states(self.learner, ids, density=self.density, gold=self.gold, now=self.now)
        return LearnerStateResult(state_epoch=STATE_EPOCH, states=states, degraded=False)
