"""Adaptive threshold monitoring under deployment-time distribution drift.

When D_t = Dist(P_cal(F), P_t(F)) > κ:
  - Enter safe mode
  - Contract thresholds: τ_r,t = γ_r·τ_r*, τ_p,t = γ_p·τ_p*
  - Suspend L1 promotion until traffic returns to calibrated regime
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict
import statistics


@dataclass
class DriftMonitor:
    tau_reuse_star: float = 0.20
    tau_patch_star: float = 0.45
    kappa: float = 0.15
    gamma_reuse: float = 0.70
    gamma_patch: float = 0.70
    window_size: int = 200

    _cal_fingerprints: List[Dict] = field(default_factory=list)
    _recent_fingerprints: List[Dict] = field(default_factory=list)
    safe_mode: bool = False

    def set_calibration_fingerprints(self, fps: List[Dict]) -> None:
        self._cal_fingerprints = fps

    def observe(self, fp: Dict) -> None:
        self._recent_fingerprints.append(fp)
        if len(self._recent_fingerprints) > self.window_size:
            self._recent_fingerprints.pop(0)
        if len(self._recent_fingerprints) >= 20:
            self._update_safe_mode()

    def _population_stability_index(self) -> float:
        """Approximate PSI using intent distribution as proxy."""
        if not self._cal_fingerprints or not self._recent_fingerprints:
            return 0.0

        cal_intents = [fp.get("intent", "") for fp in self._cal_fingerprints]
        rec_intents = [fp.get("intent", "") for fp in self._recent_fingerprints]
        all_intents = set(cal_intents + rec_intents)

        cal_n = max(len(cal_intents), 1)
        rec_n = max(len(rec_intents), 1)

        psi = 0.0
        for intent in all_intents:
            p_cal = max(cal_intents.count(intent) / cal_n, 0.0001)
            p_rec = max(rec_intents.count(intent) / rec_n, 0.0001)
            psi += (p_rec - p_cal) * (p_rec / p_cal) ** 0.5
        return abs(psi)

    def _update_safe_mode(self) -> None:
        drift = self._population_stability_index()
        self.safe_mode = drift > self.kappa

    @property
    def tau_reuse(self) -> float:
        if self.safe_mode:
            return self.gamma_reuse * self.tau_reuse_star
        return self.tau_reuse_star

    @property
    def tau_patch(self) -> float:
        if self.safe_mode:
            return self.gamma_patch * self.tau_patch_star
        return self.tau_patch_star

    def promote_allowed(self) -> bool:
        return not self.safe_mode

    def status(self) -> Dict:
        return {
            "safe_mode": self.safe_mode,
            "tau_reuse": self.tau_reuse,
            "tau_patch": self.tau_patch,
            "promote_allowed": self.promote_allowed(),
            "window_observed": len(self._recent_fingerprints),
        }
