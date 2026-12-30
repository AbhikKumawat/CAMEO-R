"""Active diagnosis via binary-entropy Expected Information Gain (PDF Eqs. 10-11).

Exact formulation:
    EIG(u) = H_b( E_kappa[p_u(kappa)] ) - E_kappa[ H_b(p_u(kappa)) ]
    u*     = argmax_{u in U_safe} [ EIG(u) - lambda * C(u) ]

Unified trigger rule (Settled Design Decision):
    Probe when ANY of the following holds (while probe budget B > 0):
        1. No candidate memory is currently eligible.
        2. An unexpected failure just occurred on a reused memory.
        3. The posterior belief over kappa is inconclusive.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from diagnosis.posterior import FrictionPosterior


def binary_entropy(p: np.ndarray | float) -> np.ndarray:
    """Binary entropy H_b(p) in bits, numerically safe at 0 and 1."""
    p_c = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    return -(p_c * np.log2(p_c) + (1.0 - p_c) * np.log2(1.0 - p_c))


@dataclass(frozen=True)
class ProbeCandidate:
    """Safe diagnostic test-object grasp probe u."""

    probe_id: str
    object_mass: float
    object_mu: float
    commanded_force: float
    cost: float = 1.0
    max_safe_force: float = 18.0
    min_safe_force: float = 3.5
    crush_limit: Optional[float] = None
    lift_height_m: float = 0.20
    max_safe_height_m: float = 0.30

    def is_safe(self) -> bool:
        """Enforce hard force and height safety bounds defining U_safe."""
        if not (self.min_safe_force <= self.commanded_force <= self.max_safe_force):
            return False
        if self.crush_limit is not None and self.commanded_force > self.crush_limit:
            return False
        if self.lift_height_m > self.max_safe_height_m:
            return False
        return True


def build_default_safe_probes(
    test_mass: float = 0.50,
    test_mu: float = 0.70,
    forces: Optional[List[float]] = None,
    max_safe_force: float = 18.0,
    min_safe_force: float = 3.5,
) -> List[ProbeCandidate]:
    """Build standard Stage 1 safe probe pool U_safe on a rigid reference cube."""
    if forces is None:
        forces = [4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 12.0, 14.0, 16.0, 18.0]
    return [
        ProbeCandidate(
            probe_id=f"probe_F{f:.1f}",
            object_mass=test_mass,
            object_mu=test_mu,
            commanded_force=float(f),
            cost=1.0,
            max_safe_force=max_safe_force,
            min_safe_force=min_safe_force,
        )
        for f in forces
    ]


class ProbeSelector:
    """Selects safe, maximally informative probes u* via EIG - lambda * C(u)."""

    def __init__(
        self,
        probe_pool: List[ProbeCandidate],
        cost_weight_lambda: float = 0.0,
    ) -> None:
        self.all_probes = list(probe_pool)
        self.cost_weight_lambda = float(cost_weight_lambda)

    def safe_probes(self) -> List[ProbeCandidate]:
        return [u for u in self.all_probes if u.is_safe()]

    def compute_eig(self, probe: ProbeCandidate, posterior: FrictionPosterior) -> float:
        """Compute EIG(u) = H_b(E_k[p_u(k)]) - E_k[H_b(p_u(k))] in bits."""
        p_grid = posterior.outcome_model.predict_prob(
            probe.object_mass,
            probe.object_mu,
            probe.commanded_force,
            posterior.grid,
            task_type="grasp",
        )
        w = posterior.probs
        p_marg = float(np.sum(w * p_grid))
        h_marg = float(binary_entropy(p_marg))
        e_h = float(np.sum(w * binary_entropy(p_grid)))
        return float(max(0.0, h_marg - e_h))

    def select_best(
        self, posterior: FrictionPosterior
    ) -> Tuple[ProbeCandidate, float, List[Tuple[str, float]]]:
        """Return (u*, best_eig, all_safe_scores) strictly over U_safe."""
        safe = self.safe_probes()
        if not safe:
            raise RuntimeError("No safe probes available in U_safe!")
        best_probe: Optional[ProbeCandidate] = None
        best_score = -1e18
        best_eig = 0.0
        scores: List[Tuple[str, float]] = []
        for u in safe:
            eig = self.compute_eig(u, posterior)
            score = eig - self.cost_weight_lambda * u.cost
            scores.append((u.probe_id, eig))
            if score > best_score:
                best_score = score
                best_eig = eig
                best_probe = u
        assert best_probe is not None
        return best_probe, best_eig, scores

    @staticmethod
    def should_probe(
        any_eligible: bool,
        unexpected_failure: bool,
        posterior: FrictionPosterior,
        budget_remaining: int,
    ) -> Tuple[bool, str]:
        """Unified probe trigger: ineligible OR unexpected failure OR inconclusive."""
        if budget_remaining <= 0:
            return False, "budget_exhausted"
        if unexpected_failure:
            return True, "unexpected_failure"
        if not any_eligible:
            return True, "no_eligible_memory"
        if posterior.is_inconclusive():
            return True, "inconclusive_belief"
        return False, "not_needed"


if __name__ == "__main__":
    from diagnosis.posterior import load_calibrated_outcome_model

    print("=== Unit Test: diagnosis/probes.py ===")
    model = load_calibrated_outcome_model()
    post = FrictionPosterior(model)

    pool = build_default_safe_probes(test_mass=0.5, test_mu=0.7)
    # Inject two unsafe probes that must NEVER be selected: over-force & deadzone
    pool.append(ProbeCandidate("UNSAFE_HIGH_FORCE", 0.5, 0.7, 35.0, max_safe_force=18.0))
    pool.append(ProbeCandidate("UNSAFE_CRUSH", 0.45, 0.45, 14.0, max_safe_force=18.0, crush_limit=10.0))
    pool.append(ProbeCandidate("UNSAFE_TOO_HIGH", 0.5, 0.7, 8.0, lift_height_m=0.45, max_safe_height_m=0.30))
    pool.append(ProbeCandidate("UNSAFE_DEADZONE", 0.5, 0.7, 2.0, min_safe_force=3.5))

    selector = ProbeSelector(pool, cost_weight_lambda=0.0)
    u_star, eig_star, scores = selector.select_best(post)
    print(f"Prior best probe: {u_star.probe_id} (F={u_star.commanded_force:.1f} N, EIG={eig_star:.4f} bits)")
    for pid, eig in scores:
        print(f"  {pid:<16s} EIG={eig:.4f}")
    assert u_star.is_safe()
    assert "UNSAFE" not in u_star.probe_id
    assert eig_star > 0.05

    # After observing wear failure at 8.5 N, EIG peak should shift to higher force
    post.update(0.5, 0.7, 8.5, 0, is_probe=True)
    u2, eig2, _ = selector.select_best(post)
    print(f"After failure@8.5N -> next best probe: {u2.probe_id} (F={u2.commanded_force:.1f} N, EIG={eig2:.4f} bits)")
    assert u2.is_safe() and u2.commanded_force > 8.5

    # Unified trigger check
    assert ProbeSelector.should_probe(False, False, post, 5)[0]
    assert ProbeSelector.should_probe(True, True, post, 5)[0]
    assert ProbeSelector.should_probe(True, False, post, 0) == (False, "budget_exhausted")
    print("PASS: diagnosis/probes.py unit test passed!")
