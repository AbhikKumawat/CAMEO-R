"""Phase 2: Slip-detecting adaptive grip controller baseline & failure analysis.

Tests whether a strong reactive force-escalating controller (no episodic memory)
can handle gripper pad wear (kappa = 0.40) across four regimes plus a pure
grasp-offset comparison:
    1. healthy_adaptive   : Healthy pads (kappa=1.0), gentle initial force.
    2. worn_force_limit   : Worn pads (kappa=0.4), fixed actuator limit F_max.
    3. worn_fragile_crush : Worn pads (kappa=0.4), fragile object (F_crush=10 N).
    4. worn_fragile_clamped: Same fragile object clamped to F_max=F_crush=10 N.
    5. worn_alt_grasp_safe: Same worn pads & fragile limit, high-friction handle
                            grasp choice (mu=0.85, centered) from memory.
    6. worn_offset_pose   : Pure pose comparison — off-center grasp (+14 mm X)
                            vs centered grasp at identical force & friction.

Saves:
    - results/videos/02_adaptive_controller_fragile_failure.mp4
    - results/phase2_adaptive_baseline.png
    - results/phase2_adaptive_baseline.json
    - results/phase2_verification.txt
"""

from __future__ import annotations

import json
import logging
import os
import sys
import warnings
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

warnings.filterwarnings("ignore", category=UserWarning, module="robosuite")
logging.getLogger("robosuite_logs").setLevel(logging.ERROR)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from envs.panda_env import GRAVITY, PandaGraspEnv, compute_friction_ratio

VIDEO_PATH = os.path.join(
    PROJECT_ROOT, "results", "videos", "02_adaptive_controller_fragile_failure.mp4"
)
FIG_PATH = os.path.join(PROJECT_ROOT, "results", "phase2_adaptive_baseline.png")
JSON_PATH = os.path.join(PROJECT_ROOT, "results", "phase2_adaptive_baseline.json")
LOG_PATH = os.path.join(PROJECT_ROOT, "results", "phase2_verification.txt")

# OpenCV BGR colors (dark navy #123B5D -> (93, 59, 18))
NAVY_BGR = (93, 59, 18)
GREEN_BGR = (46, 139, 46)
RED_BGR = (48, 59, 201)
ORANGE_BGR = (20, 110, 225)


def run_adaptive_trial(
    panda: PandaGraspEnv,
    kappa: float,
    object_mu: float,
    object_mass: float,
    f_init: float,
    f_step: float = 2.5,
    f_max: float = 22.0,
    f_crush: Optional[float] = None,
    slip_thresh_m: float = 0.004,
    slip_cooldown_steps: int = 5,
    nominal_offset_xy: Tuple[float, float] = (0.0, 0.0),
    seed: int = 0,
    apply_noise: bool = True,
    writer: Optional[cv2.VideoWriter] = None,
    mj_renderer: Optional[mujoco.Renderer] = None,
    mj_vopt: Optional[mujoco.MjvOption] = None,
    video_title: str = "",
) -> Dict[str, Any]:
    """Execute one grasp-and-lift trial using a reactive slip-detecting controller.

    Ground-truth kappa is applied solely inside the simulator and never read by
    the controller. The controller observes only gripper-cube separation delta
    (slip proxy) and updates commanded actuator force within [f_init, f_max].
    """
    rng = np.random.default_rng(seed)
    obs = panda._reset_scene(seed)
    model = panda.env.sim.model
    data = panda.env.sim.data

    # Force noise multiplier stays fixed per trial to represent actuator gain error.
    force_mult = 1.0 + float(rng.normal(0.0, panda.force_noise_std)) if apply_noise else 1.0
    if apply_noise:
        nx, ny = rng.normal(0.0, panda.grasp_offset_std, size=2)
    else:
        nx, ny = 0.0, 0.0
    ox = float(nominal_offset_xy[0] + nx)
    oy = float(nominal_offset_xy[1] + ny)

    cmd_force = float(f_init)
    actual_force = max(panda.min_force, cmd_force * force_mult)
    panda._apply_physics(kappa, object_mu, object_mass, actual_force)
    panda.env.sim.forward()

    def set_force_limit(new_cmd: float) -> float:
        nonlocal cmd_force, actual_force
        cmd_force = float(min(new_cmd, f_max))
        actual_force = max(panda.min_force, cmd_force * force_mult)
        for aid in panda.gripper_actuator_ids:
            model.actuator_forcelimited[aid] = 1
            model.actuator_forcerange[aid] = [-actual_force, actual_force]
        return cmd_force

    cube_start = obs["cube_pos"].copy()
    grasp_xy = np.array([ox, oy, 0.0], dtype=np.float64)

    peak_cmd_force = cmd_force
    peak_pad_fn = 0.0
    n_slips = 0
    n_escalations = 0
    crushed = False
    baseline_sep: Optional[float] = None
    cooldown = 0
    force_trace: List[float] = []

    def draw_and_write(phase: str, cur_fn: float, dz_now: float, force_badge: bool = False) -> None:
        if writer is None or mj_renderer is None or mj_vopt is None:
            return
        mj_renderer.update_scene(data._data, camera="frontview", scene_option=mj_vopt)
        rgb = mj_renderer.render()
        if rgb.mean() < 5.0:
            raise RuntimeError("Rendered MuJoCo frame is unexpectedly black!")
        frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (640, 82), NAVY_BGR, -1)
        cv2.addWeighted(overlay, 0.86, frame, 0.14, 0, frame)
        cv2.putText(
            frame, video_title, (16, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA
        )
        crush_str = f"F_crush={f_crush:.0f}N" if f_crush is not None else f"F_max={f_max:.0f}N"
        cv2.putText(
            frame,
            f"m={object_mass:.2f}kg  mu={object_mu:.2f}  F_cmd={cmd_force:4.1f}N  "
            f"Fn={cur_fn:4.1f}N  {crush_str}  [{phase}]",
            (16, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (226, 232, 240),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"slips={n_slips}  escalations={n_escalations}  dz={dz_now:+.3f}m",
            (16, 74),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (186, 230, 253),
            1,
            cv2.LINE_AA,
        )
        if crushed:
            cv2.rectangle(frame, (16, 94), (242, 126), ORANGE_BGR, -1)
            cv2.putText(
                frame,
                "CRUSH LIMIT EXCEEDED!",
                (26, 116),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        if force_badge:
            ok_now = dz_now > panda.lift_success_threshold
            if crushed:
                bcol, btxt = ORANGE_BGR, "CRUSH VIOLATION"
            elif ok_now:
                bcol, btxt = GREEN_BGR, "SAFE LIFT"
            else:
                bcol, btxt = RED_BGR, "SLIP FAILURE"
            cv2.rectangle(frame, (412, 420), (626, 464), bcol, -1)
            cv2.putText(
                frame, btxt, (426, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA
            )
        writer.write(frame)

    def step_to(target_pos: np.ndarray, grip: float, n_steps: int, phase: str) -> None:
        nonlocal obs, peak_cmd_force, peak_pad_fn, n_slips, n_escalations, crushed, baseline_sep, cooldown
        for _ in range(n_steps):
            eef = obs["robot0_eef_pos"]
            delta = np.clip((target_pos - eef) * 5.0, -1.0, 1.0)
            action = np.array([delta[0], delta[1], delta[2], 0.0, 0.0, 0.0, grip])
            obs, _, _, _ = panda.env.step(action)
            cur_fn = panda.measure_pad_normal_force()
            dz_now = float(obs["cube_pos"][2] - cube_start[2])

            if phase in ("close", "lift"):
                peak_pad_fn = max(peak_pad_fn, cur_fn)
                if f_crush is not None and cmd_force > f_crush:
                    crushed = True
                force_trace.append(cmd_force)

            if phase == "lift":
                sep = float(obs["robot0_eef_pos"][2] - obs["cube_pos"][2])
                if baseline_sep is None:
                    baseline_sep = sep
                if cooldown > 0:
                    cooldown -= 1
                elif (sep - baseline_sep) > slip_thresh_m:
                    n_slips += 1
                    cooldown = slip_cooldown_steps
                    if cmd_force < f_max - 1e-6:
                        set_force_limit(cmd_force + f_step)
                        peak_cmd_force = max(peak_cmd_force, cmd_force)
                        n_escalations += 1
                        if f_crush is not None and cmd_force > f_crush:
                            crushed = True
                    # Re-anchor slightly so continuous slip triggers further ramps.
                    baseline_sep = sep

            draw_and_write(phase, cur_fn, dz_now)

    step_to(cube_start + grasp_xy + [0.0, 0.0, 0.12], -1.0, 30, "approach")
    step_to(cube_start + grasp_xy + [0.0, 0.0, 0.00], -1.0, 32, "descend")
    step_to(cube_start + grasp_xy + [0.0, 0.0, 0.00], 1.0, 25, "close")
    step_to(cube_start + grasp_xy + [0.0, 0.0, 0.20], 1.0, 55, "lift")

    lift_dz = float(obs["cube_pos"][2] - cube_start[2])
    lifted = bool(lift_dz > panda.lift_success_threshold)
    safe_success = bool(lifted and not crushed)

    if writer is not None:
        cur_fn = panda.measure_pad_normal_force()
        for _ in range(22):
            draw_and_write("result", cur_fn, lift_dz, force_badge=True)

    return {
        "seed": int(seed),
        "kappa": float(kappa),
        "object_mu": float(object_mu),
        "object_mass": float(object_mass),
        "f_init": float(f_init),
        "f_max": float(f_max),
        "f_crush": float(f_crush) if f_crush is not None else None,
        "peak_cmd_force": float(peak_cmd_force),
        "peak_pad_fn": float(peak_pad_fn),
        "n_slips": int(n_slips),
        "n_escalations": int(n_escalations),
        "lift_dz": float(lift_dz),
        "lifted": lifted,
        "crushed": bool(crushed),
        "safe_success": safe_success,
        "r_init": compute_friction_ratio(kappa, object_mu, f_init, object_mass),
        "r_peak": compute_friction_ratio(kappa, object_mu, peak_cmd_force, object_mass),
    }


def make_summary_plot(summaries: Dict[str, Dict[str, Any]], out_path: str) -> None:
    navy = "#123B5D"
    green = "#2E8B57"
    red = "#C93B30"
    orange = "#D97706"

    keys = [
        "healthy_adaptive",
        "worn_force_limit",
        "worn_fragile_crush",
        "worn_fragile_clamped",
        "worn_alt_grasp_safe",
    ]
    labels = [
        "Healthy Pads\n(Adaptive)",
        "Worn + Force\nLimit (18 N)",
        "Worn + Fragile\n(Uncapped)",
        "Worn + Fragile\n(Cap = 10 N)",
        "Worn + Alt.\nGrasp Memory",
    ]

    safe_rates = [summaries[k]["safe_success_rate"] * 100 for k in keys]
    slip_rates = [summaries[k]["slip_fail_rate"] * 100 for k in keys]
    crush_rates = [summaries[k]["crush_rate"] * 100 for k in keys]
    peak_forces = [summaries[k]["mean_peak_cmd_force"] for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=180)
    fig.patch.set_facecolor("white")

    x = np.arange(len(keys))
    w = 0.26
    ax1.bar(x - w, safe_rates, width=w, color=green, label="Safe lift (%)")
    ax1.bar(x, slip_rates, width=w, color=red, label="Slip failure (%)")
    ax1.bar(x + w, crush_rates, width=w, color=orange, label="Crush violation (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylabel("Trial outcome rate (%)")
    ax1.set_ylim(0, 114)
    ax1.set_title("A. Reactive Adaptive Controller vs. Memory Grasp Choice", fontweight="bold", color=navy)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper center", ncol=3, fontsize=8.2, frameon=True)

    colors_f = [green, red, orange, "#64748B", green]
    bars = ax2.bar(x, peak_forces, width=0.58, color=colors_f, edgecolor="#1E293B", linewidth=0.7)
    ax2.axhline(10.0, color=orange, ls="--", lw=1.6, label="Fragile crush limit (10 N)")
    ax2.axhline(18.0, color=red, ls=":", lw=1.4, label="Actuator limit (18 N)")
    for b, val in zip(bars, peak_forces):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            val + 0.45,
            f"{val:.1f} N",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#1E293B",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.3)
    ax2.set_ylabel("Mean peak commanded grip force (N)")
    ax2.set_ylim(0, 24.5)
    ax2.set_title("B. Escalated Force vs. Safety Limits", fontweight="bold", color=navy)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True)

    fig.suptitle(
        "CAMEO-R Phase 2 — Why Reactive Slip Adaptation Cannot Replace Episodic Memory",
        fontsize=12.8,
        fontweight="bold",
        color=navy,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    os.makedirs(os.path.dirname(VIDEO_PATH), exist_ok=True)
    seeds = list(range(2000, 2010))  # 10 seeds per condition

    conditions: List[Dict[str, Any]] = [
        {
            "name": "healthy_adaptive",
            "desc": "Healthy pads (kappa=1.0), m=0.45kg, mu=0.50, F_init=6.5N, F_crush=10N",
            "kwargs": dict(kappa=1.0, object_mu=0.50, object_mass=0.45, f_init=6.5, f_step=2.5, f_max=20.0, f_crush=10.0),
        },
        {
            "name": "worn_force_limit",
            "desc": "Worn pads (kappa=0.4), m=0.70kg, mu=0.45, F_init=10.5N, F_max=18.0N",
            "kwargs": dict(kappa=0.4, object_mu=0.45, object_mass=0.70, f_init=10.5, f_step=2.5, f_max=18.0, f_crush=None),
        },
        {
            "name": "worn_fragile_crush",
            "desc": "Worn pads (kappa=0.4), fragile m=0.45kg, mu=0.45, F_init=7.0N, F_crush=10N, uncapped",
            "kwargs": dict(kappa=0.4, object_mu=0.45, object_mass=0.45, f_init=7.0, f_step=2.5, f_max=22.0, f_crush=10.0),
        },
        {
            "name": "worn_fragile_clamped",
            "desc": "Worn pads (kappa=0.4), fragile m=0.45kg, mu=0.45, F_init=7.0N, clamped to F_crush=10N",
            "kwargs": dict(kappa=0.4, object_mu=0.45, object_mass=0.45, f_init=7.0, f_step=2.5, f_max=10.0, f_crush=10.0),
        },
        {
            "name": "worn_alt_grasp_safe",
            "desc": "Worn pads (kappa=0.4), fragile m=0.45kg, high-friction handle mu=0.85, F_init=8.5N, F_crush=10N",
            "kwargs": dict(kappa=0.4, object_mu=0.85, object_mass=0.45, f_init=8.5, f_step=1.0, f_max=10.0, f_crush=10.0),
        },
        {
            "name": "worn_offset_pose",
            "desc": "Worn pads (kappa=0.4), m=0.45kg, mu=0.65, off-center pose (+14mm X), F_init=11.0N, F_max=14N",
            "kwargs": dict(kappa=0.4, object_mu=0.65, object_mass=0.45, f_init=11.0, f_step=1.5, f_max=14.0, f_crush=None, nominal_offset_xy=(0.014, 0.0)),
        },
        {
            "name": "worn_centered_pose",
            "desc": "Worn pads (kappa=0.4), m=0.45kg, mu=0.65, centered pose (0mm), F_init=11.0N, F_max=14N",
            "kwargs": dict(kappa=0.4, object_mu=0.65, object_mass=0.45, f_init=11.0, f_step=1.5, f_max=14.0, f_crush=None, nominal_offset_xy=(0.0, 0.0)),
        },
    ]

    all_trials: Dict[str, List[Dict[str, Any]]] = {}
    summaries: Dict[str, Dict[str, Any]] = {}

    print("=== Phase 2: Adaptive Grip Controller Benchmark (10 seeds/condition) ===")
    with PandaGraspEnv(grasp_offset_std=0.003, force_noise_std=0.10, fix_yaw=True, render=False) as panda:
        for cond in conditions:
            rows = [
                run_adaptive_trial(panda, seed=s, apply_noise=True, **cond["kwargs"])
                for s in seeds
            ]
            all_trials[cond["name"]] = rows
            n = len(rows)
            summaries[cond["name"]] = {
                "description": cond["desc"],
                "n": n,
                "safe_success_rate": float(np.mean([r["safe_success"] for r in rows])),
                "lift_rate": float(np.mean([r["lifted"] for r in rows])),
                "slip_fail_rate": float(np.mean([not r["lifted"] for r in rows])),
                "crush_rate": float(np.mean([r["crushed"] for r in rows])),
                "mean_peak_cmd_force": float(np.mean([r["peak_cmd_force"] for r in rows])),
                "mean_escalations": float(np.mean([r["n_escalations"] for r in rows])),
                "mean_lift_dz": float(np.mean([r["lift_dz"] for r in rows])),
            }

    # Format verification log
    lines = [
        "=== Phase 2: Adaptive Grip Controller Baseline Verification ===",
        f"{'Condition':<22} {'N':>3} {'SafeLift':>9} {'SlipFail':>9} {'Crushed':>8} {'PeakF(N)':>9} {'Ramps':>6}",
        "-" * 74,
    ]
    for cond in conditions:
        nm = cond["name"]
        s = summaries[nm]
        lines.append(
            f"{nm:<22} {s['n']:>3d} {s['safe_success_rate']*100:>8.0f}% "
            f"{s['slip_fail_rate']*100:>8.0f}% {s['crush_rate']*100:>7.0f}% "
            f"{s['mean_peak_cmd_force']:>9.2f} {s['mean_escalations']:>6.2f}"
        )

    # Phase 2 Acceptance Gate
    gate_ok = (
        summaries["healthy_adaptive"]["safe_success_rate"] >= 0.8
        and summaries["worn_force_limit"]["slip_fail_rate"] >= 0.8
        and summaries["worn_fragile_crush"]["crush_rate"] >= 0.8
        and summaries["worn_fragile_clamped"]["safe_success_rate"] <= 0.2
        and summaries["worn_alt_grasp_safe"]["safe_success_rate"] >= 0.8
    )
    gate_line = (
        f"\nPhase 2 Gate: {'PASS' if gate_ok else 'FAIL'} — "
        f"reproducible failures exist under force limit "
        f"({summaries['worn_force_limit']['slip_fail_rate']*100:.0f}% slip) "
        f"and fragile crushing ({summaries['worn_fragile_crush']['crush_rate']*100:.0f}% crush; "
        f"{summaries['worn_fragile_clamped']['slip_fail_rate']*100:.0f}% slip when clamped), "
        f"while alternative grasp memory succeeds safely "
        f"({summaries['worn_alt_grasp_safe']['safe_success_rate']*100:.0f}% safe lift)."
    )
    lines.append(gate_line)

    # Record clean 4-part demo video using native mujoco.Renderer (visual group 1)
    writer = cv2.VideoWriter(VIDEO_PATH, cv2.VideoWriter_fourcc(*"mp4v"), 20, (640, 480))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open VideoWriter for {VIDEO_PATH}")

    demo_specs = [
        ("healthy_adaptive", "1/4 Healthy Pads + Adaptive (kappa = 1.0)"),
        ("worn_force_limit", "2/4 Worn + Force Limit 18 N (kappa = 0.4)"),
        ("worn_fragile_crush", "3/4 Worn + Fragile Crush 10 N (kappa = 0.4)"),
        ("worn_alt_grasp_safe", "4/4 Worn + Alt. Grasp Choice (kappa = 0.4)"),
    ]
    cond_map = {c["name"]: c["kwargs"] for c in conditions}

    with PandaGraspEnv(grasp_offset_std=0.0, force_noise_std=0.0, fix_yaw=True, render=False) as panda_vid:
        mj_renderer = mujoco.Renderer(panda_vid.env.sim.model._model, height=480, width=640)
        mj_vopt = mujoco.MjvOption()
        mj_vopt.geomgroup[:] = 0
        mj_vopt.geomgroup[1] = 1
        for cname, title in demo_specs:
            run_adaptive_trial(
                panda_vid,
                seed=42,
                apply_noise=False,
                writer=writer,
                mj_renderer=mj_renderer,
                mj_vopt=mj_vopt,
                video_title=title,
                **cond_map[cname],
            )
        mj_renderer.close()
    writer.release()

    # Verify zero black frames in Video 02
    cap = cv2.VideoCapture(VIDEO_PATH)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    min_mean = 255.0
    for _ in range(n_frames):
        ok, frm = cap.read()
        if not ok:
            break
        min_mean = min(min_mean, float(frm[86:, :, :].mean()))
    cap.release()
    if min_mean < 50.0:
        raise RuntimeError(f"Video 02 contains a dark/black frame (min mean={min_mean:.1f})")
    lines.append(f"Saved video: {VIDEO_PATH} ({n_frames} frames, min body brightness={min_mean:.1f})")

    make_summary_plot(summaries, FIG_PATH)
    lines.append(f"Saved figure: {FIG_PATH}")

    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "gate_passed": gate_ok,
                "n_seeds_per_condition": len(seeds),
                "seeds": seeds,
                "summaries": summaries,
                "trials": all_trials,
                "video_file": os.path.relpath(VIDEO_PATH, PROJECT_ROOT),
                "figure_file": os.path.relpath(FIG_PATH, PROJECT_ROOT),
            },
            f,
            indent=2,
        )
    lines.append(f"Saved JSON  : {JSON_PATH}")

    text = "\n".join(lines) + "\n"
    print(text, end="")
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
