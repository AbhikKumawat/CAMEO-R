"""Per-episode transferability assessment via Beta moment-matching (PDF Eqs. 6-8).

Exact formulation:
    Under P(kappa | D_{-i}) (excluding memory i's own post-change trials):
        p_bar_i = E[p(x_t, a_i, kappa)]
        V_i     = Var[p(x_t, a_i, kappa)]
        n_i     = min{ p_bar_i * (1 - p_bar_i) / V_i - 1, n_max }  (n_max if V_i == 0)
        q_i     = Q_delta[ Beta(n_i * p_bar_i + s_i,  n_i * (1 - p_bar_i) + f_i) ]
        G_i     = 1[ q_i >= p_min  and  x_t in X_cal ]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
from scipy.stats import beta as beta_dist

from diagnosis.posterior import FrictionPosterior
from memory.store import Episode


@dataclass(frozen=True)
class EligibilityResult:
    """Output of CAMEO-R Beta transferability assessment for one episode."""

    episode_id: str
    eligible: bool
    q_delta: float
    p_mean: float
    p_var: float
    n_eff: float
    alpha: float
    beta_param: float
    s_i: int
    f_i: int
    in_x_cal: bool
    within_crush_limit: bool


def check_eligibility(
    episode: Episode,
    context_x: Dict[str, Any],
    posterior: FrictionPosterior,
    delta: float = 0.1,
    p_min: float = 0.8,
    n_max: float = 50.0,
    use_outcome_records: bool = True,
    use_leave_one_out: bool = True,
) -> EligibilityResult:
    """Assess physical transferability G_i of memory ``episode`` at context ``context_x``."""
    model = posterior.outcome_model
    obj_mass = float(context_x["object_mass"])
    obj_mu = float(context_x["object_mu"])
    cmd_force = float(episode.action_a["commanded_force"])
    crush_limit: Optional[float] = context_x.get("crush_limit")

    # Select belief excluding memory i's own post-change trials to avoid double-counting.
    exclude_id = episode.episode_id if (use_leave_one_out and use_outcome_records) else None
    w = posterior.posterior_excluding(exclude_id)

    p_grid = model.predict_prob(
        obj_mass,
        obj_mu,
        cmd_force,
        posterior.grid,
        task_type=episode.task_type,
    )
    p_mean = float(np.sum(w * p_grid))
    p_var = float(np.sum(w * (p_grid - p_mean) ** 2))

    if p_var <= 1e-12:
        n_eff = float(n_max)
    else:
        raw_n = (p_mean * (1.0 - p_mean)) / p_var - 1.0
        n_eff = float(min(max(raw_n, 1e-3), n_max))

    s_i = int(episode.post_successes_s) if use_outcome_records else 0
    f_i = int(episode.post_failures_f) if use_outcome_records else 0

    alpha = max(n_eff * p_mean + s_i, 1e-3)
    beta_param = max(n_eff * (1.0 - p_mean) + f_i, 1e-3)
    q_delta = float(beta_dist.ppf(delta, alpha, beta_param))

    if episode.task_type == "push":
        in_x_cal = True
        within_crush = True
    else:
        in_x_cal = model.in_calibrated_range(obj_mass, obj_mu, cmd_force)
        within_crush = (crush_limit is None) or (cmd_force <= float(crush_limit))

    eligible = bool((q_delta >= p_min) and in_x_cal and within_crush)
    return EligibilityResult(
        episode_id=episode.episode_id,
        eligible=eligible,
        q_delta=q_delta,
        p_mean=p_mean,
        p_var=p_var,
        n_eff=n_eff,
        alpha=alpha,
        beta_param=beta_param,
        s_i=s_i,
        f_i=f_i,
        in_x_cal=in_x_cal,
        within_crush_limit=within_crush,
    )


if __name__ == "__main__":
    from diagnosis.posterior import load_calibrated_outcome_model

    print("=== Unit Test: memory/eligibility.py ===")
    model = load_calibrated_outcome_model()
    post = FrictionPosterior(model)

    ctx = {"object_mass": 0.5, "object_mu": 0.5}
    ep = Episode("ep_test", "grasp medium cube", "grasp", ctx, {"commanded_force": 10.0}, 1)

    res0 = check_eligibility(ep, ctx, post)
    print(f"Baseline (0,0): q={res0.q_delta:.3f}, eligible={res0.eligible}, p_mean={res0.p_mean:.3f}, n_eff={res0.n_eff:.1f}")

    # Adding post-change failures must strictly lower q_delta.
    ep.record_post_change_outcome(0)
    ep.record_post_change_outcome(0)
    ep.record_post_change_outcome(0)
    res_fail = check_eligibility(ep, ctx, post)
    print(f"After 3 fails : q={res_fail.q_delta:.3f}, eligible={res_fail.eligible}")
    assert res_fail.q_delta < res0.q_delta

    # Adding post-change successes must strictly raise q_delta back up.
    for _ in range(10):
        ep.record_post_change_outcome(1)
    res_succ = check_eligibility(ep, ctx, post)
    print(f"After 10 succ : q={res_succ.q_delta:.3f}, eligible={res_succ.eligible}")
    assert res_succ.q_delta > res_fail.q_delta

    # Out-of-calibration-range context must be rejected.
    oot_ctx = {"object_mass": 5.0, "object_mu": 0.5}
    res_oot = check_eligibility(ep, oot_ctx, post)
    assert not res_oot.in_x_cal and not res_oot.eligible
    print(f"Out-of-range check OK: in_x_cal={res_oot.in_x_cal}, eligible={res_oot.eligible}")

    # Crush-limit safety check must reject force > crush_limit.
    fragile_ctx = {"object_mass": 0.45, "object_mu": 0.45, "crush_limit": 8.0}
    res_crush = check_eligibility(ep, fragile_ctx, post)
    assert not res_crush.within_crush_limit and not res_crush.eligible
    print(f"Crush-limit check OK: within_crush={res_crush.within_crush_limit}, eligible={res_crush.eligible}")
    print("PASS: memory/eligibility.py unit test passed!")
