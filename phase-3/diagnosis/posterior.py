"""Stage 1 grid Bayesian posterior over gripper wear factor kappa (PDF Eqs. 2-5).

Exact formulation:
    Prior (Eq. 2):
        P(kappa) = (1 - h) * delta_1(kappa) + h * Uniform(kappa; kappa_min, 1)
    Causal outcome model (Eqs. 4-5):
        M(x, a, kappa) = (2 * kappa * mu * F) / (m * g) - eta
        p(x, a, kappa) = sigmoid(M(x, a, kappa) / tau)
    Recursive Bayesian update (Eq. 3):
        P(kappa | D_t) proportional to P(y_t | x_t, a_t, kappa) * P(kappa | D_{t-1})

Zero Information Leakage:
    This module receives only observed task contexts x_t, commanded actions a_t,
    and binary outcomes y_t. Ground-truth kappa is never passed in.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.special import expit

GRAVITY: float = 9.81


@dataclass(frozen=True)
class OutcomeModel:
    """Calibrated Stage 1 logistic causal outcome model (PDF Eq. 4)."""

    eta: float
    tau: float
    gravity: float = GRAVITY
    x_cal: Optional[Dict[str, Tuple[float, float]]] = None

    def friction_ratio(
        self,
        object_mass: float,
        object_mu: float,
        commanded_force: float,
        kappa: np.ndarray | float,
    ) -> np.ndarray:
        """Compute r(x, a, kappa) = 2 * kappa * mu * F / (m * g)."""
        return (2.0 * np.asarray(kappa, dtype=np.float64) * object_mu * commanded_force) / (
            object_mass * self.gravity
        )

    def predict_prob(
        self,
        object_mass: float,
        object_mu: float,
        commanded_force: float,
        kappa: np.ndarray | float,
        task_type: str = "grasp",
        nominal_push_prob: float = 0.95,
    ) -> np.ndarray:
        """Predict success probability p(x, a, kappa) across scalar or grid kappa."""
        k_arr = np.asarray(kappa, dtype=np.float64)
        if task_type == "push":
            # Friction-independent flat push: invariant to gripper pad wear kappa.
            return np.full_like(k_arr, float(nominal_push_prob), dtype=np.float64)
        r = self.friction_ratio(object_mass, object_mu, commanded_force, k_arr)
        return np.asarray(expit((r - self.eta) / self.tau), dtype=np.float64)

    def in_calibrated_range(
        self, object_mass: float, object_mu: float, commanded_force: float
    ) -> bool:
        """Return True iff context x_t lies inside calibrated domain X_cal."""
        if not self.x_cal:
            return True
        checks = {
            "object_mass": object_mass,
            "object_mu": object_mu,
            "commanded_force": commanded_force,
        }
        for key, val in checks.items():
            if key in self.x_cal:
                lo, hi = self.x_cal[key]
                if not (lo <= val <= hi):
                    return False
        return True


def load_calibrated_outcome_model(json_path: Optional[str] = None) -> OutcomeModel:
    """Load frozen Stage 1 calibration parameters from results/stage1_calibration.json."""
    if json_path is None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        json_path = os.path.join(root, "results", "stage1_calibration.json")
    with open(json_path, "r", encoding="utf-8") as f:
        cal = json.load(f)
    x_cal = {k: (float(v[0]), float(v[1])) for k, v in cal["x_cal"].items()}
    return OutcomeModel(
        eta=float(cal["eta"]),
        tau=float(cal["tau"]),
        gravity=GRAVITY,
        x_cal=x_cal,
    )


@dataclass(frozen=True)
class TrialObservation:
    """Single observed interaction stored for exact leave-memory-out updates."""

    object_mass: float
    object_mu: float
    commanded_force: float
    outcome_y: int
    task_type: str = "grasp"
    memory_id: Optional[str] = None
    is_probe: bool = False


class FrictionPosterior:
    """Discrete 141-point grid Bayesian belief over kappa in [kappa_min, 1.0]."""

    def __init__(
        self,
        outcome_model: OutcomeModel,
        kappa_min: float = 0.3,
        kappa_max: float = 1.0,
        grid_points: int = 141,
        wear_prior_h: float = 0.2,
    ) -> None:
        if grid_points < 2:
            raise ValueError("grid_points must be >= 2.")
        if not (0.0 < kappa_min < kappa_max <= 1.0):
            raise ValueError("Require 0 < kappa_min < kappa_max <= 1.")
        if not (0.0 <= wear_prior_h <= 1.0):
            raise ValueError("wear_prior_h must be in [0, 1].")

        self.outcome_model = outcome_model
        self.kappa_min = float(kappa_min)
        self.kappa_max = float(kappa_max)
        self.grid_points = int(grid_points)
        self.wear_prior_h = float(wear_prior_h)

        self.grid: np.ndarray = np.linspace(kappa_min, kappa_max, grid_points, dtype=np.float64)
        self.prior: np.ndarray = self._build_spike_and_slab_prior()
        self.probs: np.ndarray = self.prior.copy()
        self.observations: List[TrialObservation] = []

    def _build_spike_and_slab_prior(self) -> np.ndarray:
        """Spike-and-slab prior P(kappa) = (1-h)*delta_1 + h*Uniform(k_min, 1)."""
        p = np.zeros(self.grid_points, dtype=np.float64)
        # Put exact wear slab mass h uniformly over kappa < 1.0, and (1-h) at kappa = 1.0.
        p[:-1] = self.wear_prior_h / (self.grid_points - 1)
        p[-1] = 1.0 - self.wear_prior_h
        p /= p.sum()
        return p

    def reset(self) -> None:
        """Reset belief to spike-and-slab prior and clear observation history."""
        self.probs = self.prior.copy()
        self.observations.clear()

    def _likelihood(self, obs: TrialObservation) -> np.ndarray:
        p = self.outcome_model.predict_prob(
            obs.object_mass,
            obs.object_mu,
            obs.commanded_force,
            self.grid,
            task_type=obs.task_type,
        )
        p = np.clip(p, 1e-12, 1.0 - 1e-12)
        return p if obs.outcome_y == 1 else (1.0 - p)

    def _normalize_log_update(self, log_probs: np.ndarray) -> np.ndarray:
        shifted = log_probs - np.max(log_probs)
        unnorm = np.exp(shifted)
        return unnorm / np.sum(unnorm)

    def update(
        self,
        object_mass: float,
        object_mu: float,
        commanded_force: float,
        outcome_y: int,
        task_type: str = "grasp",
        memory_id: Optional[str] = None,
        is_probe: bool = False,
    ) -> np.ndarray:
        """Apply one exact Bayesian update P(kappa | D_t) and record observation."""
        obs = TrialObservation(
            object_mass=float(object_mass),
            object_mu=float(object_mu),
            commanded_force=float(commanded_force),
            outcome_y=int(outcome_y),
            task_type=task_type,
            memory_id=memory_id,
            is_probe=is_probe,
        )
        if obs.outcome_y not in (0, 1):
            raise ValueError(f"outcome_y must be binary 0/1, got {obs.outcome_y}")
        lik = self._likelihood(obs)
        log_post = np.log(np.clip(self.probs, 1e-300, 1.0)) + np.log(lik)
        self.probs = self._normalize_log_update(log_post)
        self.observations.append(obs)
        return self.probs.copy()

    def posterior_excluding(self, exclude_memory_id: Optional[str]) -> np.ndarray:
        """Compute P(kappa | D_{-i}) excluding memory i's post-change trials."""
        if exclude_memory_id is None:
            return self.probs.copy()
        log_p = np.log(np.clip(self.prior, 1e-300, 1.0))
        for obs in self.observations:
            if obs.memory_id == exclude_memory_id and not obs.is_probe:
                continue
            log_p = log_p + np.log(self._likelihood(obs))
        return self._normalize_log_update(log_p)

    def mean(self, probs: Optional[np.ndarray] = None) -> float:
        w = self.probs if probs is None else probs
        return float(np.sum(w * self.grid))

    def variance(self, probs: Optional[np.ndarray] = None) -> float:
        w = self.probs if probs is None else probs
        mu = self.mean(w)
        return float(np.sum(w * (self.grid - mu) ** 2))

    def std(self, probs: Optional[np.ndarray] = None) -> float:
        return float(np.sqrt(max(0.0, self.variance(probs))))

    def map_estimate(self, probs: Optional[np.ndarray] = None) -> float:
        w = self.probs if probs is None else probs
        return float(self.grid[int(np.argmax(w))])

    def prob_degraded(self, epsilon: float = 0.1, probs: Optional[np.ndarray] = None) -> float:
        """Return P(kappa < 1 - epsilon | D_t)."""
        w = self.probs if probs is None else probs
        return float(np.sum(w[self.grid < (1.0 - epsilon)]))

    def is_inconclusive(
        self,
        epsilon: float = 0.1,
        low_conf: float = 0.05,
        high_conf: float = 0.95,
    ) -> bool:
        """True when wear probability lies strictly in (low_conf, high_conf)."""
        p_deg = self.prob_degraded(epsilon=epsilon)
        return bool(low_conf < p_deg < high_conf)

    def credible_interval(
        self, level: float = 0.90, probs: Optional[np.ndarray] = None
    ) -> Tuple[float, float]:
        """Return central equal-tailed credible interval over kappa."""
        w = self.probs if probs is None else probs
        cdf = np.cumsum(w)
        alpha = (1.0 - level) / 2.0
        lo = float(self.grid[int(np.searchsorted(cdf, alpha))])
        hi = float(self.grid[int(np.searchsorted(cdf, 1.0 - alpha))])
        return (lo, hi)

    def summary(self) -> Dict[str, float]:
        lo, hi = self.credible_interval(0.90)
        return {
            "mean": self.mean(),
            "std": self.std(),
            "map": self.map_estimate(),
            "p_degraded_0.1": self.prob_degraded(0.1),
            "ci90_low": lo,
            "ci90_high": hi,
            "n_obs": float(len(self.observations)),
        }


if __name__ == "__main__":
    print("=== Unit Test: diagnosis/posterior.py ===")
    model = load_calibrated_outcome_model()
    print(f"Loaded calibrated model: eta={model.eta:.4f}, tau={model.tau:.4f}")

    # Test 1: Prior sanity
    post = FrictionPosterior(model)
    assert abs(post.probs.sum() - 1.0) < 1e-12
    assert abs(post.probs[-1] - 0.8) < 1e-12
    assert abs(post.probs[:-1].sum() - 0.2) < 1e-12
    print(f"Prior check OK: P(k=1.0)={post.probs[-1]:.3f}, P(k<1.0)={post.probs[:-1].sum():.3f}")

    # Test 2: Convergence toward true worn kappa = 0.45 from noisy simulated draws
    rng = np.random.default_rng(7)
    true_k = 0.45
    post.reset()
    test_forces = [12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 26.0]
    for i, f_cmd in enumerate(test_forces):
        p_true = float(model.predict_prob(0.5, 0.5, f_cmd, true_k))
        y = int(rng.random() < p_true)
        post.update(0.5, 0.5, f_cmd, y, memory_id=f"trial_{i}")
    s_worn = post.summary()
    print(
        f"Worn true k={true_k:.2f} -> post mean={s_worn['mean']:.3f} ± {s_worn['std']:.3f}, "
        f"90% CI=[{s_worn['ci90_low']:.3f}, {s_worn['ci90_high']:.3f}], P(wear)={s_worn['p_degraded_0.1']:.3f}"
    )
    assert abs(s_worn["mean"] - true_k) < 0.12, "Posterior failed to converge near true worn kappa!"
    assert s_worn["p_degraded_0.1"] > 0.90

    # Test 3: Leave-memory-out excludes memory's own trial
    p_full = post.probs.copy()
    p_excl = post.posterior_excluding("trial_0")
    assert not np.allclose(p_full, p_excl) or abs(float(model.predict_prob(0.5, 0.5, 12.0, 0.45))) < 1e-6
    print("Leave-memory-out posterior D_{-i} check OK.")

    # Test 4: Healthy kappa = 1.0 stays healthy
    post.reset()
    for f_cmd in [10.0, 9.0, 8.0, 7.5, 11.0]:
        post.update(0.5, 0.5, f_cmd, 1)
    s_ok = post.summary()
    print(
        f"Healthy true k=1.00 -> post mean={s_ok['mean']:.3f}, P(wear)={s_ok['p_degraded_0.1']:.3f}"
    )
    assert s_ok["mean"] > 0.93 and s_ok["p_degraded_0.1"] < 0.10

    # Test 5: Friction-independent push leaves belief unchanged
    before = post.probs.copy()
    post.update(0.5, 0.5, 10.0, 1, task_type="push")
    assert np.allclose(before, post.probs)
    print("Friction-independent push invariance check OK.")
    print("PASS: diagnosis/posterior.py unit test passed!")
