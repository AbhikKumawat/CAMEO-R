"""Phase 0 physics verification and healthy-vs-worn lift demo video recorder.

Verifies mandatory MuJoCo physics constraints on Franka Panda (0.5 kg, mu=0.5,
commanded grip force = 10 N, fixed cube yaw, geom_priority = 1 on both finger
pads):
    - Healthy gripper (kappa = 1.0) lifts the cube cleanly.
    - Worn gripper    (kappa = 0.4) slips and fails to lift.

Also saves ``results/videos/01_healthy_vs_worn_lift.mp4`` and writes the
verification log to ``results/phase0_verification.txt``.
"""

from __future__ import annotations

import logging
import os
import warnings
from typing import Tuple

import cv2
import mujoco
import numpy as np

warnings.filterwarnings("ignore", category=UserWarning, module="robosuite")
logging.getLogger("robosuite_logs").setLevel(logging.ERROR)

import robosuite as suite  # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEO_PATH = os.path.join(
    PROJECT_ROOT, "results", "videos", "01_healthy_vs_worn_lift.mp4"
)
LOG_PATH = os.path.join(PROJECT_ROOT, "results", "phase0_verification.txt")

PAD_GEOMS: Tuple[str, str] = (
    "gripper0_right_finger1_pad_collision",
    "gripper0_right_finger2_pad_collision",
)


def run_grasp_trial(
    env: suite.environments.base.MujocoEnv,
    kappa: float,
    object_mass: float = 0.5,
    object_mu: float = 0.5,
    grip_force: float = 10.0,
    seed: int = 0,
    writer: cv2.VideoWriter | None = None,
    label: str = "",
) -> Tuple[bool, float, float]:
    """Run a deterministic fixed-yaw grasp-and-lift trial."""
    np.random.seed(seed)
    obs = env.reset()
    model = env.sim.model
    data = env.sim.data

    # Fix cube pose and yaw at table center using reset resting Z.
    cube_jnt_id = model.joint_name2id("cube_joint0")
    qpos_addr = int(model.jnt_qposadr[cube_jnt_id])
    dof_addr = int(model.jnt_dofadr[cube_jnt_id])
    resting_z = float(obs["cube_pos"][2])
    data.qpos[qpos_addr : qpos_addr + 3] = [0.0, 0.0, resting_z]
    data.qpos[qpos_addr + 3 : qpos_addr + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[dof_addr : dof_addr + 6] = 0.0
    env.sim.forward()
    obs = env._get_observations(force_update=True)

    # Set cube mass (with proportional inertia scaling) and surface friction.
    cube_body_id = model.body_name2id("cube_main")
    cube_geom_id = model.geom_name2id("cube_g0")
    base_mass = float(model.body_mass[cube_body_id])
    model.body_mass[cube_body_id] = object_mass
    model.body_inertia[cube_body_id] *= object_mass / base_mass
    model.geom_priority[cube_geom_id] = 0
    model.geom_friction[cube_geom_id, 0] = object_mu

    # Mandatory pad friction priority override so MuJoCo uses pad friction.
    pad_ids = []
    for name in PAD_GEOMS:
        gid = model.geom_name2id(name)
        pad_ids.append(gid)
        model.geom_priority[gid] = 1
        model.geom_friction[gid, 0] = kappa * object_mu

    # Clamp gripper actuators to [-grip_force, grip_force].
    for i in range(model.nu):
        aname = model.actuator_id2name(i)
        if aname and ("gripper" in aname or "finger" in aname):
            model.actuator_forcelimited[i] = 1
            model.actuator_forcerange[i] = [-grip_force, grip_force]

    env.sim.forward()

    def get_pad_normal_force() -> float:
        total_fn = 0.0
        c_force = np.zeros(6, dtype=np.float64)
        for idx in range(data.ncon):
            con = data.contact[idx]
            if (con.geom1 in pad_ids and con.geom2 == cube_geom_id) or (
                con.geom2 in pad_ids and con.geom1 == cube_geom_id
            ):
                mujoco.mj_contactForce(model._model, data._data, idx, c_force)
                total_fn += abs(float(c_force[0]))
        return total_fn

    cube_start = obs["cube_pos"].copy()
    peak_fn = 0.0

    # Use MuJoCo's native Renderer with visual-only geomgroup (group 1) so
    # frames match robosuite's clean Panda appearance and are never black on
    # Windows OpenGL contexts (avoiding robosuite's first-trial framebuffer bug).
    mj_renderer = None
    mj_vopt = None
    if writer is not None:
        mj_renderer = mujoco.Renderer(model._model, height=480, width=640)
        mj_vopt = mujoco.MjvOption()
        mj_vopt.geomgroup[:] = 0
        mj_vopt.geomgroup[1] = 1

    def render_rgb() -> np.ndarray:
        assert mj_renderer is not None and mj_vopt is not None
        mj_renderer.update_scene(data._data, camera="frontview", scene_option=mj_vopt)
        img = mj_renderer.render()
        if img.mean() < 5.0:
            raise RuntimeError("Rendered MuJoCo frame is unexpectedly black!")
        return img

    def step_to(target_pos: np.ndarray, grip: float, steps: int, phase: str) -> None:
        nonlocal obs, peak_fn
        for _ in range(steps):
            eef = obs["robot0_eef_pos"]
            delta = np.clip((target_pos - eef) * 5.0, -1.0, 1.0)
            action = np.array([delta[0], delta[1], delta[2], 0.0, 0.0, 0.0, grip])
            obs, _, _, _ = env.step(action)
            cur_fn = get_pad_normal_force()
            if phase in ("close", "lift"):
                peak_fn = max(peak_fn, cur_fn)
            if writer is not None:
                frame = cv2.cvtColor(render_rgb(), cv2.COLOR_RGB2BGR)
                dz_now = float(obs["cube_pos"][2] - cube_start[2])
                # Crisp translucent dark-navy banner (#123B5D in BGR = (93, 59, 18))
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (640, 74), (93, 59, 18), -1)
                cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
                cv2.putText(
                    frame,
                    label,
                    (16, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.78,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    f"m={object_mass:.1f}kg  mu={object_mu:.2f}  F={grip_force:.0f}N  "
                    f"pad_Fn={cur_fn:4.1f}N  dz={dz_now:+.3f}m  [{phase}]",
                    (16, 58),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (226, 232, 240),
                    1,
                    cv2.LINE_AA,
                )
                writer.write(frame)

    step_to(cube_start + np.array([0.0, 0.0, 0.12]), grip=-1.0, steps=35, phase="approach")
    step_to(cube_start + np.array([0.0, 0.0, 0.00]), grip=-1.0, steps=35, phase="descend")
    step_to(cube_start + np.array([0.0, 0.0, 0.00]), grip=1.0, steps=25, phase="close")
    step_to(cube_start + np.array([0.0, 0.0, 0.20]), grip=1.0, steps=50, phase="lift")

    lift_dz = float(obs["cube_pos"][2] - cube_start[2])
    success = lift_dz > 0.08

    # Hold final outcome frame briefly for video clarity
    if writer is not None:
        final_frame = cv2.cvtColor(render_rgb(), cv2.COLOR_RGB2BGR)
        overlay = final_frame.copy()
        cv2.rectangle(overlay, (0, 0), (640, 74), (93, 59, 18), -1)
        cv2.addWeighted(overlay, 0.85, final_frame, 0.15, 0, final_frame)
        cv2.putText(
            final_frame, label, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 2, cv2.LINE_AA
        )
        cv2.putText(
            final_frame,
            f"m={object_mass:.1f}kg  mu={object_mu:.2f}  F={grip_force:.0f}N  "
            f"peak_Fn={peak_fn:4.1f}N  final_dz={lift_dz:+.3f}m",
            (16, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (226, 232, 240), 1, cv2.LINE_AA,
        )
        badge_color = (46, 139, 46) if success else (48, 59, 201)
        badge_text = "LIFT SUCCESS" if success else "SLIP FAILURE"
        cv2.rectangle(final_frame, (440, 420), (625, 464), badge_color, -1)
        cv2.putText(
            final_frame,
            badge_text,
            (454, 450),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.70,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        for _ in range(18):
            writer.write(final_frame)
        mj_renderer.close()

    return success, lift_dz, peak_fn


def main() -> None:
    os.makedirs(os.path.dirname(VIDEO_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

    env = suite.make(
        env_name="Lift",
        robots="Panda",
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names="frontview",
        camera_heights=480,
        camera_widths=640,
        control_freq=20,
        horizon=200,
    )

    writer = cv2.VideoWriter(
        VIDEO_PATH, cv2.VideoWriter_fourcc(*"mp4v"), 20, (640, 480)
    )
    if not writer.isOpened():
        env.close()
        raise RuntimeError(f"Failed to open VideoWriter for {VIDEO_PATH}")

    lines = [
        "=== Phase 0 Physics Verification (0.5 kg, mu=0.50, F=10.0 N, fixed yaw, priority=1) ===",
    ]
    results = {}
    for kappa, label in [
        (1.0, "Healthy Gripper Pads (kappa = 1.0)"),
        (0.4, "Worn Gripper Pads (kappa = 0.4)"),
    ]:
        ok, dz, fn = run_grasp_trial(
            env,
            kappa=kappa,
            object_mass=0.5,
            object_mu=0.5,
            grip_force=10.0,
            seed=0,
            writer=writer,
            label=label,
        )
        results[kappa] = (ok, dz, fn)
        r_val = (2.0 * kappa * 0.5 * 10.0) / (0.5 * 9.81)
        line = (
            f"kappa={kappa:.2f} | r={r_val:.2f} | success={str(ok):5s} | "
            f"lift_dz={dz:+.3f} m | peak_pad_Fn={fn:.2f} N"
        )
        lines.append(line)
        print(line)

    writer.release()
    env.close()

    # Check Phase 0 Acceptance Gate
    ok_healthy, _, _ = results[1.0]
    ok_worn, _, _ = results[0.4]
    gate = "PASS" if (ok_healthy and not ok_worn) else "FAIL"
    summary = (
        f"Phase 0 Gate: {gate} (kappa=1.0 lifts={ok_healthy}, kappa=0.4 slips={not ok_worn})"
    )
    lines.append(summary)
    lines.append(f"Saved video: {VIDEO_PATH}")
    print(summary)
    print(f"Saved video: {VIDEO_PATH}")

    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    if gate != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
