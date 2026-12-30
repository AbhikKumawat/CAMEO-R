"""Franka Panda grasp environment wrapper for CAMEO-R (Stage 1 & extensible).

Wraps robosuite's ``Lift`` environment (Franka Panda) with:
- Controllable gripper pad wear factor ``kappa`` (priority=1 override).
- Controllable object mass ``object_mass`` (with proportional inertia scaling)
  and object surface friction ``object_mu``.
- Clamped gripper actuator force ``[-actual_force, actual_force]``.
- Measured total pad normal contact force via ``mujoco.mj_contactForce``.
- Fixed cube yaw (canonical pose) with configurable XY grasp offset noise
  (~3 mm std) and multiplicative grip-force execution noise (~10% std).
- Optional grasp pose offset / orientation hooks ready for multi-pose memory
  experiments in Phase 2+.

Zero Information Leakage:
    Ground-truth ``kappa`` (and true mass in Stage 2) is logged solely in the
    returned telemetry dict for calibration and offline evaluation. No CAMEO-R
    belief, memory, or diagnosis module may read ground-truth parameters.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any, Callable, Dict, Optional, Tuple

import mujoco
import numpy as np

warnings.filterwarnings("ignore", category=UserWarning, module="robosuite")
logging.getLogger("robosuite_logs").setLevel(logging.ERROR)

import robosuite as suite  # noqa: E402

PAD_GEOMS: Tuple[str, str] = (
    "gripper0_right_finger1_pad_collision",
    "gripper0_right_finger2_pad_collision",
)
GRAVITY: float = 9.81


def compute_friction_ratio(
    kappa: float, object_mu: float, force: float, object_mass: float
) -> float:
    """Compute dimensionless friction ratio r(x, a, kappa) = 2*kappa*mu*F/(m*g)."""
    return (2.0 * kappa * object_mu * force) / (object_mass * GRAVITY)


class PandaGraspEnv:
    """Reusable MuJoCo/robosuite Franka Panda grasp simulator (Windows-native)."""

    def __init__(
        self,
        control_freq: int = 20,
        horizon: int = 200,
        grasp_offset_std: float = 0.003,
        force_noise_std: float = 0.10,
        min_force: float = 0.5,
        lift_success_threshold: float = 0.08,
        fix_yaw: bool = True,
        render: bool = False,
        camera_name: str = "frontview",
        camera_size: Tuple[int, int] = (640, 480),
    ) -> None:
        self.control_freq = control_freq
        self.horizon = horizon
        self.grasp_offset_std = grasp_offset_std
        self.force_noise_std = force_noise_std
        self.min_force = min_force
        self.lift_success_threshold = lift_success_threshold
        self.fix_yaw = fix_yaw
        self.render = render
        self.camera_name = camera_name
        self.camera_width, self.camera_height = camera_size

        self.env = suite.make(
            env_name="Lift",
            robots="Panda",
            has_renderer=False,
            has_offscreen_renderer=render,
            use_camera_obs=render,
            camera_names=camera_name if render else None,
            camera_heights=self.camera_height if render else 84,
            camera_widths=self.camera_width if render else 84,
            control_freq=control_freq,
            horizon=horizon,
            hard_reset=False,
        )

        model = self.env.sim.model
        self.cube_body_id = model.body_name2id("cube_main")
        self.cube_geom_id = model.geom_name2id("cube_g0")
        self.cube_joint_id = model.joint_name2id("cube_joint0")
        self.cube_qpos_adr = int(model.jnt_qposadr[self.cube_joint_id])
        self.cube_dof_adr = int(model.jnt_dofadr[self.cube_joint_id])
        self.base_cube_mass = float(model.body_mass[self.cube_body_id])
        self.base_cube_inertia = model.body_inertia[self.cube_body_id].copy()
        self.pad_geom_ids = [model.geom_name2id(name) for name in PAD_GEOMS]
        self.gripper_actuator_ids = [
            i
            for i in range(model.nu)
            if (name := model.actuator_id2name(i))
            and ("gripper" in name or "finger" in name)
        ]
        if not self.gripper_actuator_ids:
            raise RuntimeError("No Panda gripper actuators found in MuJoCo model.")

    def __enter__(self) -> "PandaGraspEnv":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close underlying robosuite/MuJoCo environment."""
        if self.env is not None:
            self.env.close()
            self.env = None

    def _apply_physics(
        self,
        kappa: float,
        object_mu: float,
        object_mass: float,
        actual_force: float,
    ) -> None:
        """Set object mass/inertia, surface friction, pad priority, and force clamp."""
        model = self.env.sim.model

        # Scale inertia proportionally with mass to preserve rotational dynamics.
        model.body_mass[self.cube_body_id] = object_mass
        model.body_inertia[self.cube_body_id] = self.base_cube_inertia * (
            object_mass / self.base_cube_mass
        )

        # Keep cube priority at 0 so worn pads (priority 1) control contact friction.
        model.geom_priority[self.cube_geom_id] = 0
        model.geom_friction[self.cube_geom_id, 0] = object_mu

        effective_pad_mu = kappa * object_mu
        for gid in self.pad_geom_ids:
            model.geom_priority[gid] = 1
            model.geom_friction[gid, 0] = effective_pad_mu

        # Clamp each gripper finger actuator force to [-actual_force, actual_force].
        for aid in self.gripper_actuator_ids:
            model.actuator_forcelimited[aid] = 1
            model.actuator_forcerange[aid] = [-actual_force, actual_force]

    def measure_pad_normal_force(self) -> float:
        """Return summed normal contact force (N) across both pads and the cube."""
        model = self.env.sim.model
        data = self.env.sim.data
        total_fn = 0.0
        c_force = np.zeros(6, dtype=np.float64)
        for idx in range(data.ncon):
            con = data.contact[idx]
            if (con.geom1 in self.pad_geom_ids and con.geom2 == self.cube_geom_id) or (
                con.geom2 in self.pad_geom_ids and con.geom1 == self.cube_geom_id
            ):
                mujoco.mj_contactForce(model._model, data._data, idx, c_force)
                total_fn += abs(float(c_force[0]))
        return total_fn

    def _reset_scene(self, seed: int) -> Dict[str, Any]:
        """Reset scene and pin cube to canonical pose and identity yaw if enabled."""
        np.random.seed(seed)
        obs = self.env.reset()
        model = self.env.sim.model
        data = self.env.sim.data

        if self.fix_yaw:
            resting_z = float(obs["cube_pos"][2])
            data.qpos[self.cube_qpos_adr : self.cube_qpos_adr + 3] = [
                0.0,
                0.0,
                resting_z,
            ]
            data.qpos[self.cube_qpos_adr + 3 : self.cube_qpos_adr + 7] = [
                1.0,
                0.0,
                0.0,
                0.0,
            ]
            data.qvel[self.cube_dof_adr : self.cube_dof_adr + 6] = 0.0
            self.env.sim.forward()
            obs = self.env._get_observations(force_update=True)

        self.cube_body_id = model.body_name2id("cube_main")
        self.cube_geom_id = model.geom_name2id("cube_g0")
        return obs

    def _sample_noise(
        self,
        commanded_force: float,
        rng: np.random.Generator,
        apply_noise: bool,
    ) -> Tuple[float, float, float]:
        """Sample (actual_force, grasp_offset_x, grasp_offset_y)."""
        if not apply_noise:
            return float(commanded_force), 0.0, 0.0
        dx, dy = rng.normal(0.0, self.grasp_offset_std, size=2)
        force_mult = 1.0 + float(rng.normal(0.0, self.force_noise_std))
        actual_force = max(self.min_force, float(commanded_force) * force_mult)
        return float(actual_force), float(dx), float(dy)

    def run_trial(
        self,
        kappa: float,
        object_mu: float,
        object_mass: float,
        commanded_force: float,
        seed: int = 0,
        task_type: str = "grasp",
        apply_noise: bool = True,
        nominal_offset_xy: Tuple[float, float] = (0.0, 0.0),
        frame_callback: Optional[Callable[[np.ndarray, Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """Execute one grasp-and-lift trial and return structured telemetry.

        Keys: ``seed, kappa, object_mu, object_mass, commanded_force,
        actual_force, measured_pad_fn, grasp_offset_x, grasp_offset_y,
        task_type, success, lift_dz``.
        """
        if task_type != "grasp":
            raise ValueError(f"Unsupported task_type in Stage 1: {task_type!r}")

        rng = np.random.default_rng(seed)
        obs = self._reset_scene(seed)
        actual_force, noise_x, noise_y = self._sample_noise(
            commanded_force, rng, apply_noise=apply_noise
        )
        offset_x = float(nominal_offset_xy[0]) + noise_x
        offset_y = float(nominal_offset_xy[1]) + noise_y

        self._apply_physics(kappa, object_mu, object_mass, actual_force)
        self.env.sim.forward()

        cube_start = obs["cube_pos"].copy()
        grasp_xy = np.array([offset_x, offset_y, 0.0], dtype=np.float64)
        peak_pad_fn = 0.0
        obs_key = f"{self.camera_name}_image"

        def step_to(
            target_pos: np.ndarray,
            grip_cmd: float,
            n_steps: int,
            phase: str,
            measure_fn: bool = False,
        ) -> None:
            nonlocal obs, peak_pad_fn
            for _ in range(n_steps):
                eef = obs["robot0_eef_pos"]
                delta = np.clip((target_pos - eef) * 5.0, -1.0, 1.0)
                action = np.array(
                    [delta[0], delta[1], delta[2], 0.0, 0.0, 0.0, grip_cmd],
                    dtype=np.float64,
                )
                obs, _, _, _ = self.env.step(action)
                cur_fn = self.measure_pad_normal_force()
                if measure_fn:
                    peak_pad_fn = max(peak_pad_fn, cur_fn)
                if frame_callback is not None and self.render:
                    frame_rgb = obs[obs_key][::-1].copy()
                    frame_callback(
                        frame_rgb,
                        {
                            "phase": phase,
                            "pad_fn": cur_fn,
                            "cube_z": float(obs["cube_pos"][2]),
                            "lift_dz": float(obs["cube_pos"][2] - cube_start[2]),
                        },
                    )

        step_to(cube_start + grasp_xy + [0.0, 0.0, 0.12], -1.0, 35, "approach")
        step_to(cube_start + grasp_xy + [0.0, 0.0, 0.00], -1.0, 35, "descend")
        step_to(cube_start + grasp_xy + [0.0, 0.0, 0.00], 1.0, 25, "close", True)
        step_to(cube_start + grasp_xy + [0.0, 0.0, 0.20], 1.0, 50, "lift", True)

        lift_dz = float(obs["cube_pos"][2] - cube_start[2])
        success = int(lift_dz > self.lift_success_threshold)

        return {
            "seed": int(seed),
            "kappa": float(kappa),
            "object_mu": float(object_mu),
            "object_mass": float(object_mass),
            "commanded_force": float(commanded_force),
            "actual_force": float(actual_force),
            "measured_pad_fn": float(peak_pad_fn),
            "grasp_offset_x": float(offset_x),
            "grasp_offset_y": float(offset_y),
            "task_type": task_type,
            "success": success,
            "lift_dz": lift_dz,
        }


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    with PandaGraspEnv() as env:
        print("=== Noiseless physics sweep (m=0.5 kg, mu=0.50, F=10.0 N) ===")
        for k in [1.0, 0.85, 0.70, 0.60, 0.50, 0.35]:
            res = env.run_trial(
                kappa=k,
                object_mu=0.5,
                object_mass=0.5,
                commanded_force=10.0,
                seed=42,
                apply_noise=False,
            )
            r = compute_friction_ratio(k, 0.5, 10.0, 0.5)
            print(
                f"kappa={k:.2f} | r={r:.2f} | ok={bool(res['success'])!s:5s} | "
                f"lift_dz={res['lift_dz']:+.3f} m | pad_Fn={res['measured_pad_fn']:.2f} N"
            )
        print("=== Noisy trial check (kappa=0.80, 3 seeds) ===")
        for s in range(3):
            res = env.run_trial(
                kappa=0.80,
                object_mu=0.5,
                object_mass=0.5,
                commanded_force=10.0,
                seed=100 + s,
                apply_noise=True,
            )
            print(
                f"seed={res['seed']} | F_cmd={res['commanded_force']:.2f} "
                f"F_act={res['actual_force']:.2f} | pad_Fn={res['measured_pad_fn']:.2f} | "
                f"dx={res['grasp_offset_x']*1e3:+.2f}mm dy={res['grasp_offset_y']*1e3:+.2f}mm | "
                f"ok={res['success']} dz={res['lift_dz']:+.3f}m"
            )
    print(f"Elapsed: {time.perf_counter() - t0:.2f} s for 9 trials")
