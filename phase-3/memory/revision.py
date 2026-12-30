"""Selective revision, expected loss scoring, and versioned forking (PDF Eq. 9).

Exact formulation:
    d_i = E_{kappa ~ P(kappa | D_t)}[ max{0, p(x_i, a_i, 1) - p(x_i, a_i, kappa)} ]

Rules:
    - Flag memory i for review if d_i >= tau_d (tau_d = 0.1). Never delete!
    - Friction-independent tasks (e.g., flat push) have d_i = 0 and stay unflagged.
    - Fork a new version (preserving history) when P(kappa < 1 - epsilon | D_t) >= tau_c
      (epsilon = 0.1, tau_c = 0.95).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from diagnosis.posterior import FrictionPosterior
from memory.store import Episode, EpisodeStore


@dataclass(frozen=True)
class RevisionReport:
    """Summary of selective revision pass over the memory store."""

    prob_degraded: float
    change_confirmed: bool
    forked_count: int
    flagged_ids: List[str]
    unflagged_ids: List[str]
    expected_losses: Dict[str, float]


def compute_expected_loss(episode: Episode, posterior: FrictionPosterior) -> float:
    """Compute d_i = E_kappa[max{0, p(x_i, a_i, 1) - p(x_i, a_i, kappa)}]."""
    if not episode.friction_dependent:
        return 0.0
    model = posterior.outcome_model
    obj_mass = float(episode.context_x["object_mass"])
    obj_mu = float(episode.context_x["object_mu"])
    cmd_force = float(episode.action_a["commanded_force"])

    p_healthy = float(
        model.predict_prob(obj_mass, obj_mu, cmd_force, 1.0, task_type=episode.task_type)
    )
    p_grid = model.predict_prob(
        obj_mass, obj_mu, cmd_force, posterior.grid, task_type=episode.task_type
    )
    loss = np.maximum(0.0, p_healthy - p_grid)
    return float(np.sum(posterior.probs * loss))


def evaluate_selective_revision(
    store: EpisodeStore,
    posterior: FrictionPosterior,
    tau_d: float = 0.1,
    epsilon: float = 0.1,
    tau_c: float = 0.95,
    allow_fork: bool = True,
    forked_once_version: Optional[int] = None,
) -> RevisionReport:
    """Compute d_i for every memory, update review flags, and fork if confirmed."""
    p_deg = posterior.prob_degraded(epsilon=epsilon)
    change_confirmed = bool(p_deg >= tau_c)

    flagged_ids: List[str] = []
    unflagged_ids: List[str] = []
    expected_losses: Dict[str, float] = {}
    forked_count = 0

    for ep in store.all_episodes():
        d_i = compute_expected_loss(ep, posterior)
        ep.expected_loss_d = d_i
        expected_losses[ep.episode_id] = d_i

        if d_i >= tau_d:
            ep.review_flag = True
            flagged_ids.append(ep.episode_id)
        else:
            ep.review_flag = False
            unflagged_ids.append(ep.episode_id)

        if allow_fork and change_confirmed and ep.friction_dependent and d_i >= tau_d:
            if forked_once_version is None or ep.version_v == forked_once_version:
                ep.fork_new_version(reason=f"wear_confirmed_p={p_deg:.3f}")
                forked_count += 1

    return RevisionReport(
        prob_degraded=p_deg,
        change_confirmed=change_confirmed,
        forked_count=forked_count,
        flagged_ids=flagged_ids,
        unflagged_ids=unflagged_ids,
        expected_losses=expected_losses,
    )


if __name__ == "__main__":
    from diagnosis.posterior import load_calibrated_outcome_model

    print("=== Unit Test: memory/revision.py ===")
    model = load_calibrated_outcome_model()
    post = FrictionPosterior(model)
    store = EpisodeStore()

    store.add(
        Episode(
            "low_force_grasp",
            "grasp cube low force",
            "grasp",
            {"object_mass": 0.5, "object_mu": 0.5},
            {"commanded_force": 8.0},
            1,
        )
    )
    store.add(
        Episode(
            "high_force_grasp",
            "grasp cube high force",
            "grasp",
            {"object_mass": 0.5, "object_mu": 0.5},
            {"commanded_force": 28.0},
            1,
        )
    )
    store.add(
        Episode(
            "flat_push",
            "flat push cube across table",
            "push",
            {"object_mass": 0.5, "object_mu": 0.5},
            {"commanded_force": 6.0},
            1,
        )
    )

    # Drive posterior toward severe wear kappa ~ 0.40
    for f_cmd, y in [(10.0, 0), (12.0, 0), (14.0, 0), (18.0, 1), (20.0, 1)]:
        post.update(0.5, 0.5, f_cmd, y)

    report = evaluate_selective_revision(store, post, tau_d=0.1, epsilon=0.1, tau_c=0.95)
    print(f"P(kappa < 0.9) = {report.prob_degraded:.4f}, confirmed={report.change_confirmed}")
    for eid, d in report.expected_losses.items():
        ep = store.get(eid)
        print(f"  {eid:<18s} d_i={d:.4f} flag={str(ep.review_flag):5s} version=v{ep.version_v} history={len(ep.history)}")

    assert "low_force_grasp" in report.flagged_ids
    assert "flat_push" in report.unflagged_ids
    assert report.expected_losses["flat_push"] == 0.0
    assert "high_force_grasp" in report.unflagged_ids
    assert store.get("low_force_grasp").version_v == 2
    assert store.get("flat_push").version_v == 1
    print("PASS: memory/revision.py unit test passed!")
