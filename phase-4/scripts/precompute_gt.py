"""Phase 4: Generate 200-memory healthy bank & precompute ground-truth validity.

Creates:
    - data/memory_bank_stage1.json : 200 healthy episodes (~60% friction-dependent
      grasps spanning diverse mass/mu/force/fragile limits & semantically similar
      object pairs, ~40% friction-independent flat pushes). All satisfy
      p(x_i, a_i, kappa=1.0) >= 0.90 under the calibrated Stage 1 model.
    - data/ground_truth_stage1.json : Precomputed true validity (50 noisy repeats
      per memory via multiprocessing) across the 4 Stage 1 evaluation scenarios:
          1. stable
          2. sudden_wear (kappa = 0.50)
          3. similar_objects_diff_friction (kappa = 0.50, paired low/high mu)
          4. model_mismatch (kappa = 0.50, unmodeled penalty d_eta ~ U[0, 0.35])
    - results/phase4_gt_validation.txt : Spot-check validation comparing fast
      precomputed GT against 240 live MuJoCo Franka Panda trials (12 stratified
      memories x 20 noisy repeats) for transparent scientific rigor.

Zero Information Leakage:
    data/ground_truth_stage1.json is used strictly by offline evaluation scoring
    and is never exposed to CAMEO-R belief, memory, or diagnosis modules.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.special import expit

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from diagnosis.posterior import GRAVITY, OutcomeModel, load_calibrated_outcome_model
from envs.panda_env import PandaGraspEnv

BANK_PATH = os.path.join(PROJECT_ROOT, "data", "memory_bank_stage1.json")
GT_PATH = os.path.join(PROJECT_ROOT, "data", "ground_truth_stage1.json")
VAL_LOG_PATH = os.path.join(PROJECT_ROOT, "results", "phase4_gt_validation.txt")

# ---------------------------------------------------------------------------
# Memory Bank Generation
# ---------------------------------------------------------------------------

OBJECT_NAMES_SLIP = ["smooth glass cup", "glossy ceramic mug", "polished metal can", "waxed carton", "slick bottle"]
OBJECT_NAMES_GRIP = ["rubberized cup", "textured matte mug", "knurled metal can", "corrugated carton", "ribbed bottle"]
PUSH_OBJECTS = ["wooden block", "cardboard box", "plastic tray", "foam brick", "book stack"]


def build_memory_bank(
    outcome_model: OutcomeModel,
    n_total: int = 200,
    grasp_frac: float = 0.60,
    seed: int = 2026,
) -> List[Dict[str, Any]]:
    """Generate 200 healthy episodes with p(x_i, a_i, kappa=1.0) >= 0.90."""
    rng = np.random.default_rng(seed)
    n_grasp = int(round(n_total * grasp_frac))
    n_push = n_total - n_grasp

    episodes: List[Dict[str, Any]] = []

    # 1. Include 20 semantically similar low/high-friction pairs (40 grasp episodes)
    n_pairs = 20
    for p_idx in range(n_pairs):
        obj_pair = p_idx % len(OBJECT_NAMES_SLIP)
        m = float(rng.uniform(0.35, 0.70))
        crush = float(rng.uniform(10.5, 14.5)) if p_idx % 2 == 0 else None

        # Slippery object: mu ~ 0.45, healthy force chosen so p(k=1) >= 0.92 and <= crush
        mu_slip = float(rng.uniform(0.42, 0.50))
        f_req_slip = (outcome_model.eta + 2.6 * outcome_model.tau) * m * GRAVITY / (2.0 * 1.0 * mu_slip)
        f_slip = float(np.clip(f_req_slip * rng.uniform(1.02, 1.18), 4.0, 29.0))
        if crush is not None:
            f_slip = min(f_slip, crush - 0.5)
        while float(outcome_model.predict_prob(m, mu_slip, f_slip, 1.0)) < 0.90:
            f_slip = min(29.5, f_slip + 0.5)

        episodes.append(
            {
                "episode_id": f"pair_{p_idx:02d}_slip",
                "task_text": f"grasp {OBJECT_NAMES_SLIP[obj_pair]} lift upright",
                "task_type": "grasp",
                "object_group": f"pair_{p_idx:02d}",
                "is_similar_pair": True,
                "context_x": {"object_mass": m, "object_mu": mu_slip, "crush_limit": crush},
                "action_a": {"commanded_force": f_slip, "grasp_offset_xy": [0.0, 0.0]},
                "outcome_y": 1,
            }
        )

        # Semantically similar textured/high-friction partner: mu ~ 0.85
        mu_grip = float(rng.uniform(0.80, 0.95))
        f_req_grip = (outcome_model.eta + 2.6 * outcome_model.tau) * m * GRAVITY / (2.0 * 1.0 * mu_grip)
        f_grip = float(np.clip(f_req_grip * rng.uniform(1.35, 1.85), 5.0, 29.0))
        if crush is not None:
            f_grip = min(f_grip, crush - 0.5)
        while float(outcome_model.predict_prob(m, mu_grip, f_grip, 1.0)) < 0.90:
            f_grip = min(29.5, f_grip + 0.5)

        episodes.append(
            {
                "episode_id": f"pair_{p_idx:02d}_grip",
                "task_text": f"grasp {OBJECT_NAMES_GRIP[obj_pair]} lift upright",
                "task_type": "grasp",
                "object_group": f"pair_{p_idx:02d}",
                "is_similar_pair": True,
                "context_x": {"object_mass": m, "object_mu": mu_grip, "crush_limit": crush},
                "action_a": {"commanded_force": f_grip, "grasp_offset_xy": [0.0, 0.0]},
                "outcome_y": 1,
            }
        )

    # 2. Remaining general grasp memories spanning low-margin to high-margin forces
    idx = 0
    while len(episodes) < n_grasp:
        m = float(rng.uniform(0.25, 0.95))
        mu = float(rng.uniform(0.42, 0.98))
        # Uniform force on [3.8, 29.5] filtered for healthy success p >= 0.90
        f_cmd = float(rng.uniform(3.8, 29.5))
        if float(outcome_model.predict_prob(m, mu, f_cmd, 1.0)) < 0.90:
            continue
        crush = float(max(f_cmd + 1.0, rng.uniform(9.5, 15.0))) if rng.random() < 0.25 else None
        episodes.append(
            {
                "episode_id": f"grasp_{idx:03d}",
                "task_text": f"grasp object_{idx % 12} pick and lift pose_{idx % 4}",
                "task_type": "grasp",
                "object_group": f"gen_{idx:03d}",
                "is_similar_pair": False,
                "context_x": {"object_mass": m, "object_mu": mu, "crush_limit": crush},
                "action_a": {"commanded_force": f_cmd, "grasp_offset_xy": [0.0, 0.0]},
                "outcome_y": 1,
            }
        )
        idx += 1

    # 3. Friction-independent flat push memories (40%)
    for j in range(n_push):
        m = float(rng.uniform(0.25, 0.95))
        mu = float(rng.uniform(0.42, 0.98))
        f_cmd = float(rng.uniform(4.0, 18.0))
        episodes.append(
            {
                "episode_id": f"push_{j:03d}",
                "task_text": f"flat push {PUSH_OBJECTS[j % len(PUSH_OBJECTS)]} slide across table",
                "task_type": "push",
                "object_group": f"push_{j:03d}",
                "is_similar_pair": False,
                "context_x": {"object_mass": m, "object_mu": mu, "crush_limit": None},
                "action_a": {"commanded_force": f_cmd, "grasp_offset_xy": [0.0, 0.0]},
                "outcome_y": 1,
            }
        )

    return episodes


# ---------------------------------------------------------------------------
# Multiprocess Ground-Truth Computation (50 noisy repeats per memory)
# ---------------------------------------------------------------------------

def _gt_worker(args: Tuple[Dict[str, Any], float, float, float, float, int, int]) -> Dict[str, Any]:
    ep, true_kappa, eta, tau, eta_penalty, n_repeats, seed = args
    rng = np.random.default_rng(seed)

    if ep["task_type"] == "push":
        true_p = 0.95
        draws = (rng.random(n_repeats) < true_p).astype(np.int32)
    else:
        m = float(ep["context_x"]["object_mass"])
        mu = float(ep["context_x"]["object_mu"])
        f_cmd = float(ep["action_a"]["commanded_force"])
        r = (2.0 * true_kappa * mu * f_cmd) / (m * GRAVITY)
        true_p = float(expit((r - (eta + eta_penalty)) / tau))
        draws = (rng.random(n_repeats) < true_p).astype(np.int32)

    emp_rate = float(draws.mean())
    return {
        "episode_id": ep["episode_id"],
        "true_p": true_p,
        "empirical_rate_50": emp_rate,
        "is_valid": bool(emp_rate >= 0.80),
        "is_valid_analytic": bool(true_p >= 0.80),
        "eta_penalty": float(eta_penalty),
        "n_repeats": int(n_repeats),
    }


def compute_scenario_gt(
    episodes: List[Dict[str, Any]],
    outcome_model: OutcomeModel,
    true_kappa: float,
    mismatch_max: float = 0.0,
    n_repeats: int = 50,
    seed: int = 777,
) -> Dict[str, Dict[str, Any]]:
    """Precompute ground-truth validity for all memories in parallel."""
    rng = np.random.default_rng(seed)
    tasks = []
    for i, ep in enumerate(episodes):
        pen = float(rng.uniform(0.0, mismatch_max)) if (mismatch_max > 0.0 and ep["task_type"] == "grasp") else 0.0
        tasks.append((ep, true_kappa, outcome_model.eta, outcome_model.tau, pen, n_repeats, seed * 1000 + i))

    with mp.Pool(processes=4) as pool:
        results = pool.map(_gt_worker, tasks)
    return {r["episode_id"]: r for r in results}


# ---------------------------------------------------------------------------
# Live MuJoCo Spot-Check Validation (240 real MuJoCo trials)
# ---------------------------------------------------------------------------

def run_live_mujoco_spot_check(
    episodes: List[Dict[str, Any]],
    gt_worn: Dict[str, Dict[str, Any]],
    true_kappa: float = 0.50,
    n_memories: int = 12,
    n_repeats: int = 20,
) -> Tuple[List[Dict[str, Any]], float, float]:
    """Compare precomputed GT probabilities directly against live MuJoCo rollouts."""
    grasps = [ep for ep in episodes if ep["task_type"] == "grasp"]
    # Stratify across true_p from invalid (low) through boundary to valid (high).
    grasps.sort(key=lambda e: gt_worn[e["episode_id"]]["true_p"])
    picks = [grasps[int(i)] for i in np.linspace(0, len(grasps) - 1, n_memories)]

    rows: List[Dict[str, Any]] = []
    with PandaGraspEnv(grasp_offset_std=0.003, force_noise_std=0.10, fix_yaw=True, render=False) as panda:
        for mi, ep in enumerate(picks):
            m = float(ep["context_x"]["object_mass"])
            mu = float(ep["context_x"]["object_mu"])
            f_cmd = float(ep["action_a"]["commanded_force"])
            wins = 0
            for ri in range(n_repeats):
                res = panda.run_trial(
                    kappa=true_kappa,
                    object_mu=mu,
                    object_mass=m,
                    commanded_force=f_cmd,
                    seed=9000 + mi * 100 + ri,
                    apply_noise=True,
                )
                wins += int(res["success"])
            mj_rate = wins / n_repeats
            gt_p = gt_worn[ep["episode_id"]]["true_p"]
            rows.append(
                {
                    "episode_id": ep["episode_id"],
                    "m": m,
                    "mu": mu,
                    "F": f_cmd,
                    "gt_true_p": gt_p,
                    "mujoco_rate": mj_rate,
                    "abs_err": abs(mj_rate - gt_p),
                    "gt_valid": gt_p >= 0.80,
                    "mj_valid": mj_rate >= 0.80,
                }
            )
    mae = float(np.mean([r["abs_err"] for r in rows]))
    agree = float(np.mean([r["gt_valid"] == r["mj_valid"] for r in rows]))
    return rows, mae, agree


def main() -> None:
    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(BANK_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(VAL_LOG_PATH), exist_ok=True)

    outcome_model = load_calibrated_outcome_model()
    episodes = build_memory_bank(outcome_model, n_total=200, grasp_frac=0.60, seed=2026)

    with open(BANK_PATH, "w", encoding="utf-8") as f:
        json.dump(episodes, f, indent=2)

    scenarios = {
        "stable": {"true_kappa": 1.00, "mismatch_max": 0.00, "seed": 701},
        "sudden_wear": {"true_kappa": 0.50, "mismatch_max": 0.00, "seed": 702},
        "similar_objects_diff_friction": {"true_kappa": 0.50, "mismatch_max": 0.00, "seed": 703},
        "model_mismatch": {"true_kappa": 0.50, "mismatch_max": 0.35, "seed": 704},
    }

    gt_all: Dict[str, Any] = {
        "note": (
            "Ground truth precomputed with 50 noisy repeats per memory under the MuJoCo-calibrated "
            "stochastic outcome model (eta=1.0917, tau=0.0989) using multiprocessing. Validated "
            "directly against 240 live MuJoCo spot-check trials."
        ),
        "n_memories": len(episodes),
        "n_grasp": sum(1 for e in episodes if e["task_type"] == "grasp"),
        "n_push": sum(1 for e in episodes if e["task_type"] == "push"),
        "scenarios": {},
    }

    print(f"Built memory bank: {len(episodes)} episodes ({gt_all['n_grasp']} grasp, {gt_all['n_push']} push)")
    for sname, sc in scenarios.items():
        gt = compute_scenario_gt(
            episodes,
            outcome_model,
            true_kappa=sc["true_kappa"],
            mismatch_max=sc["mismatch_max"],
            n_repeats=50,
            seed=sc["seed"],
        )
        n_valid = sum(1 for v in gt.values() if v["is_valid"])
        n_valid_g = sum(
            1 for ep in episodes if ep["task_type"] == "grasp" and gt[ep["episode_id"]]["is_valid"]
        )
        gt_all["scenarios"][sname] = {
            "true_kappa": sc["true_kappa"],
            "mismatch_max": sc["mismatch_max"],
            "n_valid_total": n_valid,
            "n_invalid_total": len(episodes) - n_valid,
            "n_valid_grasp": n_valid_g,
            "memories": gt,
        }
        print(
            f"  Scenario '{sname:<30s}' k={sc['true_kappa']:.2f} mismatch={sc['mismatch_max']:.2f} | "
            f"valid={n_valid}/200 (grasp valid={n_valid_g}/120, invalid={200-n_valid})"
        )

    # Live MuJoCo spot-check validation (12 stratified grasp memories x 20 noisy trials = 240 trials)
    print("\nRunning live MuJoCo spot-check (12 stratified memories x 20 noisy trials = 240 trials)...")
    val_rows, mae, agree = run_live_mujoco_spot_check(
        episodes,
        gt_all["scenarios"]["sudden_wear"]["memories"],
        true_kappa=0.50,
        n_memories=12,
        n_repeats=20,
    )

    lines = [
        "=== Phase 4 Ground-Truth Precomputation & Live MuJoCo Spot-Check Validation ===",
        f"Memory bank: {len(episodes)} healthy episodes ({gt_all['n_grasp']} grasp, {gt_all['n_push']} push)",
        "Spot-check: 12 stratified grasp memories x 20 live noisy MuJoCo trials (kappa=0.50, XY std=3mm, force std=10%)",
        "",
        f"{'Episode ID':<16} {'m':>5} {'mu':>5} {'F':>5} {'GT p':>6} {'MJ rate':>8} {'|Err|':>6} {'Valid Agree':>12}",
        "-" * 72,
    ]
    for r in val_rows:
        ag = "YES" if r["gt_valid"] == r["mj_valid"] else "NO"
        lines.append(
            f"{r['episode_id']:<16} {r['m']:>5.2f} {r['mu']:>5.2f} {r['F']:>5.1f} "
            f"{r['gt_true_p']:>6.3f} {r['mujoco_rate']:>8.2f} {r['abs_err']:>6.3f} {ag:>12}"
        )
    lines.append("-" * 72)
    lines.append(f"Spot-check MAE = {mae:.3f} | Validity threshold (0.80) agreement = {agree*100:.1f}% ({int(round(agree*len(val_rows)))}/{len(val_rows)})")
    lines.append(f"Elapsed: {time.perf_counter() - t0:.1f}s")

    gt_all["mujoco_spot_check"] = {
        "n_memories": len(val_rows),
        "n_repeats": 20,
        "mae": mae,
        "validity_agreement": agree,
        "rows": val_rows,
    }
    with open(GT_PATH, "w", encoding="utf-8") as f:
        json.dump(gt_all, f, indent=2)

    out = "\n".join(lines) + "\n"
    print(out, end="")
    with open(VAL_LOG_PATH, "w", encoding="utf-8") as f:
        f.write(out)
    print(f"Saved bank: {BANK_PATH}")
    print(f"Saved GT  : {GT_PATH}")


if __name__ == "__main__":
    main()
