"""Stage 2 joint 2D Bayesian posterior & EIG over theta = (kappa, m).

Extends CAMEO-R from 1D friction wear (kappa) to joint causal inference over:
    theta = (kappa, m) in [kappa_min, 1.0] x [m_min, m_max]

Factorized spike-and-slab prior:
    P(kappa, m) = P(kappa) * P(m)
    P(kappa) = (1 - h_k) * delta_1(kappa) + h_k * Uniform(kappa; kappa_min, 1.0)
    P(m)     = (1 - h_m) * delta_{m_0}(m) + h_m * Uniform(m; m_min, m_max)

Three observation modalities:
    1. target_grasp    : Ambiguous! Depends on ratio kappa / m.
    2. ref_grasp       : Known reference object (m_ref, mu_ref) -> isolates kappa.
    3. wrist_lift      : Gentle vertical lift wrist load sensor
                         w_z = m * g + N(0, sigma_w^2) -> isolates m.

Zero Information Leakage:
    Ground-truth (kappa, m) is never passed to this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.special import expit

from diagnosis.posterior import GRAVITY, OutcomeModel, load_calibrated_outcome_model
from diagnosis.probes import binary_entropy


@dataclass(frozen=True)
class Stage2Probe:
    """Safe diagnostic probe candidate for Stage 2 joint inference."""

    probe_id: str
    probe_type: str  # "wrist_lift", "ref_grasp", or "target_grasp"
    object_mu: float
    commanded_force: float
    ref_mass: Optional[float] = None  # Only set for ref_grasp
    wrist_noise_n: float = 0.45       # Sensor std (N) for wrist_lift (~46 g)
    max_safe_force: float = 18.0
    min_safe_force: float = 3.5

    def is_safe(self) -> bool:
        if self.probe_type == "wrist_lift":
            return self.min_safe_force <= self.commanded_force <= self.max_safe_force
        return self.min_safe_force <= self.commanded_force <= self.max_safe_force


class JointFrictionMassPosterior:
    """2D discrete grid Bayesian posterior over theta = (kappa, m)."""

    def __init__(
        self,
        outcome_model: OutcomeModel,
        nominal_mass: float = 0.45,
        kappa_min: float = 0.30,
        kappa_max: float = 1.00,
        n_kappa: int = 71,
        mass_min: float = 0.20,
        mass_max: float = 1.20,
        n_mass: int = 61,
        h_kappa: float = 0.25,
        h_mass: float = 0.25,
        eps_kappa: float = 0.10,
        eps_mass: float = 0.10,
    ) -> None:
        self.outcome_model = outcome_model
        self.nominal_mass = float(nominal_mass)
        self.eps_kappa = float(eps_kappa)
        self.eps_mass = float(eps_mass)

        self.k_grid = np.linspace(kappa_min, kappa_max, n_kappa, dtype=np.float64)
        self.m_grid = np.linspace(mass_min, mass_max, n_mass, dtype=np.float64)
        # Snap nominal mass to closest grid index for exact discrete spike delta_{m_0}.
        self.m0_idx = int(np.argmin(np.abs(self.m_grid - nominal_mass)))
        self.m0_grid_val = float(self.m_grid[self.m0_idx])

        # Meshgrids of shape (n_kappa, n_mass)
        self.K, self.M = np.meshgrid(self.k_grid, self.m_grid, indexing="ij")

        # Factorized spike-and-slab prior P(k, m) = P(k) * P(m)
        p_k = np.full(n_kappa, h_kappa / (n_kappa - 1), dtype=np.float64)
        p_k[-1] = 1.0 - h_kappa
        p_m = np.full(n_mass, h_mass / (n_mass - 1), dtype=np.float64)
        p_m[self.m0_idx] = 1.0 - h_mass

        self.prior = np.outer(p_k, p_m)
        self.prior /= self.prior.sum()
        self.probs = self.prior.copy()
        self.history: List[Dict[str, Any]] = []

    def reset(self) -> None:
        self.probs = self.prior.copy()
        self.history.clear()

    def _normalize_log(self, log_p: np.ndarray) -> np.ndarray:
        s = log_p - np.max(log_p)
        u = np.exp(s)
        return u / np.sum(u)

    def _grasp_prob_grid(self, mu: float, force: float, ref_mass: Optional[float]) -> np.ndarray:
        """Compute p(y=1 | mu, F, kappa, m) on full (n_kappa, n_mass) grid."""
        m_eff = self.M if ref_mass is None else float(ref_mass)
        r = (2.0 * self.K * mu * force) / (m_eff * self.outcome_model.gravity)
        return np.asarray(expit((r - self.outcome_model.eta) / self.outcome_model.tau), dtype=np.float64)

    def update_grasp(
        self,
        object_mu: float,
        commanded_force: float,
        outcome_y: int,
        ref_mass: Optional[float] = None,
        label: str = "grasp",
    ) -> np.ndarray:
        """Update joint posterior from target-object or reference-object grasp outcome."""
        p = np.clip(self._grasp_prob_grid(object_mu, commanded_force, ref_mass), 1e-12, 1.0 - 1e-12)
        lik = p if int(outcome_y) == 1 else (1.0 - p)
        log_p = np.log(np.clip(self.probs, 1e-300, 1.0)) + np.log(lik)
        self.probs = self._normalize_log(log_p)
        self.history.append(
            {"type": label, "mu": object_mu, "F": commanded_force, "ref_mass": ref_mass, "y": int(outcome_y)}
        )
        return self.probs.copy()

    def update_wrist_lift(self, measured_weight_n: float, sigma_w: float = 0.45) -> np.ndarray:
        """Update joint posterior from continuous gentle wrist-force lift sensor (N)."""
        mu_w = self.m_grid * self.outcome_model.gravity  # shape (n_mass,)
        log_lik_m = -0.5 * ((float(measured_weight_n) - mu_w) / sigma_w) ** 2
        # Broadcast across kappa axis (independent of wear kappa!).
        log_p = np.log(np.clip(self.probs, 1e-300, 1.0)) + log_lik_m[None, :]
        self.probs = self._normalize_log(log_p)
        self.history.append(
            {"type": "wrist_lift", "measured_weight_n": float(measured_weight_n), "sigma_w": float(sigma_w)}
        )
        return self.probs.copy()

    def compute_eig(self, probe: Stage2Probe) -> float:
        """Compute exact mutual information EIG(u) over theta=(kappa, m) in bits."""
        if probe.probe_type == "wrist_lift":
            # Differential MI: H(sum_m P(m) N(w; mg, sigma^2)) - H(N(0, sigma^2)) in bits.
            p_m = self.probs.sum(axis=0)  # marginal over m
            sigma = probe.wrist_noise_n
            mu_w = self.m_grid * self.outcome_model.gravity
            w_min = max(0.0, float(mu_w.min()) - 4.0 * sigma)
            w_max = float(mu_w.max()) + 4.0 * sigma
            w_grid = np.linspace(w_min, w_max, 240, dtype=np.float64)
            dw = float(w_grid[1] - w_grid[0])
            # Evaluate Gaussian density matrix (n_w, n_mass)
            diff = (w_grid[:, None] - mu_w[None, :]) / sigma
            gauss = (1.0 / (np.sqrt(2.0 * np.pi) * sigma)) * np.exp(-0.5 * diff**2)
            p_w = gauss @ p_m
            p_w = np.clip(p_w, 1e-300, None)
            h_marg = float(-np.sum(p_w * np.log2(p_w)) * dw)
            h_cond = float(0.5 * np.log2(2.0 * np.pi * np.e * sigma**2))
            return float(max(0.0, h_marg - h_cond))

        ref_m = probe.ref_mass if probe.probe_type == "ref_grasp" else None
        p = self._grasp_prob_grid(probe.object_mu, probe.commanded_force, ref_m)
        p_marg = float(np.sum(self.probs * p))
        h_marg = float(binary_entropy(p_marg))
        e_h = float(np.sum(self.probs * binary_entropy(p)))
        return float(max(0.0, h_marg - e_h))

    def select_best_probe(
        self, probe_pool: List[Stage2Probe]
    ) -> Tuple[Stage2Probe, float, Dict[str, float]]:
        """Select safe probe maximizing exact joint EIG over theta=(kappa, m)."""
        safe = [u for u in probe_pool if u.is_safe()]
        if not safe:
            raise RuntimeError("No safe probes available!")
        best_u: Optional[Stage2Probe] = None
        best_eig = -1.0
        scores: Dict[str, float] = {}
        for u in safe:
            eig = self.compute_eig(u)
            scores[u.probe_id] = eig
            if eig > best_eig:
                best_eig = eig
                best_u = u
        assert best_u is not None
        return best_u, best_eig, scores

    # Marginals & Summaries
    def marginal_kappa(self) -> np.ndarray:
        return self.probs.sum(axis=1)

    def marginal_mass(self) -> np.ndarray:
        return self.probs.sum(axis=0)

    def mean_kappa(self) -> float:
        return float(np.sum(self.marginal_kappa() * self.k_grid))

    def mean_mass(self) -> float:
        return float(np.sum(self.marginal_mass() * self.m_grid))

    def std_kappa(self) -> float:
        mk = self.marginal_kappa()
        mu = float(np.sum(mk * self.k_grid))
        return float(np.sqrt(max(0.0, np.sum(mk * (self.k_grid - mu) ** 2))))

    def std_mass(self) -> float:
        mm = self.marginal_mass()
        mu = float(np.sum(mm * self.m_grid))
        return float(np.sqrt(max(0.0, np.sum(mm * (self.m_grid - mu) ** 2))))

    def regime_probabilities(self) -> Dict[str, float]:
        """Posterior probability over the 4 causal regimes."""
        wear_mask = self.K < (1.0 - self.eps_kappa)
        mass_mask = np.abs(self.M - self.nominal_mass) > self.eps_mass
        return {
            "healthy": float(np.sum(self.probs[(~wear_mask) & (~mass_mask)])),
            "wear_only": float(np.sum(self.probs[wear_mask & (~mass_mask)])),
            "mass_only": float(np.sum(self.probs[(~wear_mask) & mass_mask])),
            "simultaneous": float(np.sum(self.probs[wear_mask & mass_mask])),
        }

    def map_regime(self) -> str:
        rp = self.regime_probabilities()
        return max(rp.items(), key=lambda kv: kv[1])[0]


def build_stage2_probe_pool(
    target_mu: float = 0.50,
    ref_mass: float = 0.50,
    ref_mu: float = 0.70,
    wrist_noise_n: float = 0.45,
) -> List[Stage2Probe]:
    """Unified Stage 2 safe probe pool: wrist-lift + ref-object grasp + target grasp."""
    pool: List[Stage2Probe] = [
        Stage2Probe(
            probe_id="wrist_lift",
            probe_type="wrist_lift",
            object_mu=target_mu,
            commanded_force=16.0,  # Firm safe hold on rigid probe test
            wrist_noise_n=wrist_noise_n,
        )
    ]
    for f in (5.0, 6.5, 8.0, 9.5, 11.5, 14.0, 16.5):
        pool.append(
            Stage2Probe(
                probe_id=f"ref_F{f:.1f}",
                probe_type="ref_grasp",
                object_mu=ref_mu,
                commanded_force=f,
                ref_mass=ref_mass,
            )
        )
    for f in (6.5, 9.0, 12.0, 15.0):
        pool.append(
            Stage2Probe(
                probe_id=f"tgt_F{f:.1f}",
                probe_type="target_grasp",
                object_mu=target_mu,
                commanded_force=f,
                ref_mass=None,
            )
        )
    return pool


if __name__ == "__main__":
    print("=== Unit Test: diagnosis/joint_posterior.py ===")
    model = load_calibrated_outcome_model()
    post = JointFrictionMassPosterior(model, nominal_mass=0.45)
    pool = build_stage2_probe_pool(target_mu=0.50, ref_mass=0.50, ref_mu=0.70)

    assert abs(post.probs.sum() - 1.0) < 1e-12
    print("Initial regime probs:", {k: round(v, 3) for k, v in post.regime_probabilities().items()})

    # 1. Ambiguous target grasp slip -> mass shifts up AND kappa shifts down!
    post.update_grasp(object_mu=0.50, commanded_force=9.0, outcome_y=0, ref_mass=None, label="target_grasp")
    print("After target slip@9N ->", f"E[k]={post.mean_kappa():.3f}, E[m]={post.mean_mass():.3f}, regimes={ {k: round(v,3) for k,v in post.regime_probabilities().items()} }")

    # 2. EIG should prefer the continuous wrist-lift probe (huge MI resolving m!)
    u1, eig1, _ = post.select_best_probe(pool)
    print(f"Best probe #1: {u1.probe_id} ({u1.probe_type}) EIG={eig1:.3f} bits")
    assert u1.probe_type == "wrist_lift"

    # 3. True simultaneous case (k=0.50, m=0.90 kg): wrist lift reveals ~0.90 kg
    post.update_wrist_lift(measured_weight_n=0.90 * GRAVITY + 0.12, sigma_w=0.45)
    print("After wrist lift (0.90kg) ->", f"E[k]={post.mean_kappa():.3f}, E[m]={post.mean_mass():.3f}")

    # 4. Next EIG probe should be a ref_grasp probe (resolving kappa!)
    u2, eig2, _ = post.select_best_probe(pool)
    print(f"Best probe #2: {u2.probe_id} ({u2.probe_type}) EIG={eig2:.3f} bits")
    assert u2.probe_type == "ref_grasp"

    post.update_grasp(0.70, 6.5, outcome_y=0, ref_mass=0.50, label="ref_grasp")
    post.update_grasp(0.70, 9.5, outcome_y=1, ref_mass=0.50, label="ref_grasp")
    rp = post.regime_probabilities()
    print(f"After ref probes -> E[k]={post.mean_kappa():.3f}, E[m]={post.mean_mass():.3f}, MAP={post.map_regime()}, regimes={ {k: round(v,3) for k,v in rp.items()} }")
    assert post.map_regime() == "simultaneous"
    assert abs(post.mean_mass() - 0.90) < 0.08
    assert abs(post.mean_kappa() - 0.50) < 0.18
    print("PASS: diagnosis/joint_posterior.py unit test passed!")
