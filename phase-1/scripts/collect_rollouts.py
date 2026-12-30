"""Collect noisy Stage 1 Franka Panda grasp rollouts into data/rollouts_stage1.csv.

Samples (m, mu, kappa, F) spanning the slip/lift boundary using 75% boundary-
focused target friction ratios in [0.65, 1.75] and 25% wider coverage in
[0.35, 3.00] to anchor both sigmoid tails and maximize Fisher information for
calibrating (eta, tau).
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from envs.panda_env import GRAVITY, PandaGraspEnv, compute_friction_ratio

CSV_FIELDS: Tuple[str, ...] = (
    "seed",
    "kappa",
    "object_mu",
    "object_mass",
    "commanded_force",
    "actual_force",
    "measured_pad_fn",
    "grasp_offset_x",
    "grasp_offset_y",
    "task_type",
    "success",
    "lift_dz",
)

_WORKER_ENV: Optional[PandaGraspEnv] = None


def _init_worker(cfg_physics: Dict[str, Any]) -> None:
    """Create one reusable PandaGraspEnv per worker process."""
    global _WORKER_ENV
    _WORKER_ENV = PandaGraspEnv(
        control_freq=int(cfg_physics["control_freq"]),
        horizon=int(cfg_physics["horizon"]),
        grasp_offset_std=float(cfg_physics["grasp_offset_std_m"]),
        force_noise_std=float(cfg_physics["force_noise_std"]),
        lift_success_threshold=float(cfg_physics["lift_success_threshold_m"]),
        fix_yaw=True,
        render=False,
    )


def _run_one(spec: Dict[str, Any]) -> Dict[str, Any]:
    assert _WORKER_ENV is not None
    return _WORKER_ENV.run_trial(
        kappa=spec["kappa"],
        object_mu=spec["object_mu"],
        object_mass=spec["object_mass"],
        commanded_force=spec["commanded_force"],
        seed=spec["seed"],
        task_type="grasp",
        apply_noise=True,
    )


def build_rollout_specs(
    n_rollouts: int,
    base_seed: int,
    mass_range: Tuple[float, float],
    mu_range: Tuple[float, float],
    kappa_range: Tuple[float, float],
    force_range: Tuple[float, float],
) -> List[Dict[str, Any]]:
    """Build deterministic rollout parameter specifications."""
    rng = np.random.default_rng(base_seed)
    specs: List[Dict[str, Any]] = []
    for idx in range(n_rollouts):
        seed = base_seed + idx
        object_mass = float(rng.uniform(*mass_range))
        object_mu = float(rng.uniform(*mu_range))
        kappa = float(rng.uniform(*kappa_range))

        if rng.random() < 0.75:
            target_r = float(rng.uniform(0.65, 1.75))
        else:
            target_r = float(rng.uniform(0.35, 3.00))

        cmd_force = (target_r * object_mass * GRAVITY) / (2.0 * kappa * object_mu)
        cmd_force = float(np.clip(cmd_force, force_range[0], force_range[1]))

        specs.append(
            {
                "seed": seed,
                "kappa": kappa,
                "object_mu": object_mu,
                "object_mass": object_mass,
                "commanded_force": cmd_force,
            }
        )
    return specs


def main() -> None:
    cfg_path = os.path.join(PROJECT_ROOT, "configs", "stage1.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    parser = argparse.ArgumentParser(description="Collect Stage 1 Panda rollouts.")
    parser.add_argument("--n-rollouts", type=int, default=cfg["rollouts"]["n_rollouts"])
    parser.add_argument("--base-seed", type=int, default=cfg["rollouts"]["base_seed"])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(PROJECT_ROOT, "data", "rollouts_stage1.csv"),
    )
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    rc = cfg["rollouts"]
    specs = build_rollout_specs(
        n_rollouts=args.n_rollouts,
        base_seed=args.base_seed,
        mass_range=tuple(rc["mass_range_kg"]),
        mu_range=tuple(rc["mu_range"]),
        kappa_range=tuple(rc["kappa_range"]),
        force_range=tuple(rc["force_range_n"]),
    )

    t0 = time.perf_counter()
    print(
        f"Collecting {len(specs)} noisy rollouts with {args.workers} worker(s) "
        f"-> {args.output}"
    )

    if args.workers <= 1:
        _init_worker(cfg["physics"])
        rows = []
        for i, spec in enumerate(specs, start=1):
            rows.append(_run_one(spec))
            if i % 25 == 0 or i == len(specs):
                print(f"  completed {i}/{len(specs)} ({time.perf_counter() - t0:.1f}s)")
        assert _WORKER_ENV is not None
        _WORKER_ENV.close()
    else:
        ctx = mp.get_context("spawn")
        rows = []
        with ctx.Pool(
            processes=args.workers,
            initializer=_init_worker,
            initargs=(cfg["physics"],),
        ) as pool:
            for i, row in enumerate(pool.imap(_run_one, specs, chunksize=4), start=1):
                rows.append(row)
                if i % 50 == 0 or i == len(specs):
                    print(
                        f"  completed {i}/{len(specs)} ({time.perf_counter() - t0:.1f}s)"
                    )

    rows.sort(key=lambda r: r["seed"])
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    elapsed = time.perf_counter() - t0
    successes = np.array([r["success"] for r in rows], dtype=np.float64)
    rs = np.array(
        [
            compute_friction_ratio(
                r["kappa"], r["object_mu"], r["commanded_force"], r["object_mass"]
            )
            for r in rows
        ]
    )
    in_band = int(((rs >= 0.8) & (rs <= 1.6)).sum())
    print(f"Done in {elapsed:.1f}s | saved {len(rows)} rows to {args.output}")
    print(
        f"Success rate: {successes.mean():.3f} ({int(successes.sum())}/{len(rows)}) | "
        f"r range: [{rs.min():.2f}, {rs.max():.2f}] | "
        f"r in [0.8, 1.6]: {in_band}"
    )


if __name__ == "__main__":
    main()
