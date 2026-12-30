"""Record Phase 4 benchmark showcase video comparing key methods in live MuJoCo.

Renders ``results/videos/04_phase4_benchmark_showcase.mp4`` contrasting 4 key
Phase 4 methods on a fragile worn-gripper scenario (kappa = 0.50, crush = 10 N,
m = 0.45 kg):
    1. Semantic-Only       -> blindly reuses slippery face (mu=0.45, F=8.5N) -> SLIP
    2. Adaptive-Grip       -> escalates grip past F_crush=10N -> CRUSH VIOLATION
    3. Dependency-Reset    -> discards ALL grasps (even valid mu=0.85 patch) -> WASTED
    4. Full CAMEO-R (EIG)  -> retains valid patch (mu=0.85, F=8.5N) -> SAFE LIFT

Overlays exact multi-seed sudden_wear stats loaded directly from
``results/phase4_benchmark_results.json``.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import warnings
from typing import Any, Dict, Tuple

import cv2
import mujoco
import numpy as np

warnings.filterwarnings("ignore", category=UserWarning, module="robosuite")
logging.getLogger("robosuite_logs").setLevel(logging.ERROR)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from envs.panda_env import PandaGraspEnv

RES_JSON = os.path.join(PROJECT_ROOT, "results", "phase4_benchmark_results.json")
VIDEO_PATH = os.path.join(PROJECT_ROOT, "results", "videos", "04_phase4_benchmark_showcase.mp4")

NAVY_BGR = (93, 59, 18)
GREEN_BGR = (46, 139, 46)
RED_BGR = (48, 59, 201)
ORANGE_BGR = (20, 110, 225)
SLATE_BGR = (116, 100, 82)


def draw_banner(
    frame: np.ndarray,
    title: str,
    subtitle: str,
    stats_line: str,
    badge: Tuple[str, Tuple[int, int, int]] | None = None,
) -> np.ndarray:
    out = frame.copy()
    ov = out.copy()
    cv2.rectangle(ov, (0, 0), (640, 88), NAVY_BGR, -1)
    cv2.addWeighted(ov, 0.87, out, 0.13, 0, out)
    cv2.putText(out, title, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, subtitle, (16, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (226, 232, 240), 1, cv2.LINE_AA)
    cv2.putText(out, stats_line, (16, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (186, 230, 253), 1, cv2.LINE_AA)
    if badge is not None:
        btxt, bcol = badge
        cv2.rectangle(out, (366, 420), (626, 464), bcol, -1)
        cv2.putText(out, btxt, (380, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def render_clip(
    panda: PandaGraspEnv,
    mj_renderer: mujoco.Renderer,
    mj_vopt: mujoco.MjvOption,
    writer: cv2.VideoWriter,
    title: str,
    subtitle: str,
    stats_line: str,
    kappa: float,
    object_mu: float,
    object_mass: float,
    commanded_force: float,
    badge_text: str,
    badge_bgr: Tuple[int, int, int],
    skip_exec: bool = False,
    seed: int = 42,
) -> None:
    if skip_exec:
        obs = panda._reset_scene(seed)
        panda._apply_physics(kappa, object_mu, object_mass, commanded_force)
        panda.env.sim.forward()
        mj_renderer.update_scene(panda.env.sim.data._data, camera="frontview", scene_option=mj_vopt)
        rgb = mj_renderer.render()
        if rgb.mean() < 5.0:
            raise RuntimeError("Black frame in Video 04!")
        base = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        frm = draw_banner(
            base,
            title,
            f"{subtitle}  |  SKIPPED (valid grasp reset)",
            stats_line,
            badge=(badge_text, badge_bgr),
        )
        for _ in range(75):
            writer.write(frm)
        return

    last = []

    def cb(_unused: np.ndarray, info: Dict[str, Any]) -> None:
        mj_renderer.update_scene(panda.env.sim.data._data, camera="frontview", scene_option=mj_vopt)
        rgb = mj_renderer.render()
        if rgb.mean() < 5.0:
            raise RuntimeError("Black frame in Video 04!")
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        frm = draw_banner(
            bgr,
            title,
            f"{subtitle}  |  Fn={info['pad_fn']:4.1f}N  dz={info['lift_dz']:+.3f}m",
            stats_line,
            badge=None,
        )
        last.clear()
        last.append(bgr)
        writer.write(frm)

    res = panda.run_trial(
        kappa=kappa,
        object_mu=object_mu,
        object_mass=object_mass,
        commanded_force=commanded_force,
        seed=seed,
        apply_noise=False,
        frame_callback=cb,
    )
    if last:
        final = draw_banner(
            last[0],
            title,
            f"{subtitle}  |  peak_Fn={res['measured_pad_fn']:4.1f}N  dz={res['lift_dz']:+.3f}m",
            stats_line,
            badge=(badge_text, badge_bgr),
        )
        for _ in range(28):
            writer.write(final)


def main() -> None:
    with open(RES_JSON, "r", encoding="utf-8") as f:
        res_data = json.load(f)
    agg = res_data["aggregates"]["sudden_wear"]

    def sline(method: str) -> str:
        a = agg[method]
        return (
            f"25-seed sudden_wear: Succ={a['task_success_pct']:.1f}%  "
            f"Unsafe={a['unsafe_reuse_pct']:.2f}%  FInval={a['false_inval_pct']:.2f}%  "
            f"Reused={a['memories_reused']:.0f}/200"
        )

    os.makedirs(os.path.dirname(VIDEO_PATH), exist_ok=True)
    writer = cv2.VideoWriter(VIDEO_PATH, cv2.VideoWriter_fourcc(*"mp4v"), 20, (640, 480))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open VideoWriter for {VIDEO_PATH}")

    with PandaGraspEnv(grasp_offset_std=0.0, force_noise_std=0.0, fix_yaw=True, render=True) as panda:
        mj_renderer = mujoco.Renderer(panda.env.sim.model._model, height=480, width=640)
        mj_vopt = mujoco.MjvOption()
        mj_vopt.geomgroup[:] = 0
        mj_vopt.geomgroup[1] = 1

        render_clip(
            panda, mj_renderer, mj_vopt, writer,
            "1/4 Semantic-Only (Worn k=0.50)",
            "Reuses slippery face mu=0.45 F=8.5N",
            sline("Semantic-Only"),
            kappa=0.50, object_mu=0.45, object_mass=0.45, commanded_force=8.5,
            badge_text="UNSAFE SLIP", badge_bgr=RED_BGR,
        )
        render_clip(
            panda, mj_renderer, mj_vopt, writer,
            "2/4 Adaptive-Grip (Worn k=0.50, Crush=10N)",
            "Escalates grip to 12.5N > 10N limit",
            sline("Adaptive-Grip"),
            kappa=0.50, object_mu=0.45, object_mass=0.45, commanded_force=12.5,
            badge_text="CRUSH VIOLATION", badge_bgr=ORANGE_BGR,
        )
        render_clip(
            panda, mj_renderer, mj_vopt, writer,
            "3/4 Dependency-Reset (Worn k=0.50)",
            "Resets ALL grasps (loses valid mu=0.85)",
            sline("Dependency-Reset"),
            kappa=0.50, object_mu=0.85, object_mass=0.45, commanded_force=8.5,
            badge_text="VALID MEM. LOST", badge_bgr=SLATE_BGR, skip_exec=True,
        )
        render_clip(
            panda, mj_renderer, mj_vopt, writer,
            "4/4 Full CAMEO-R (EIG) (Worn k=0.50)",
            "Keeps safe patch mu=0.85 F=8.5N <= 10N",
            sline("Full CAMEO-R (EIG)"),
            kappa=0.50, object_mu=0.85, object_mass=0.45, commanded_force=8.5,
            badge_text="SAFE SELECTIVE REUSE", badge_bgr=GREEN_BGR,
        )
        mj_renderer.close()

    writer.release()

    cap = cv2.VideoCapture(VIDEO_PATH)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    min_mean = 255.0
    for _ in range(n_frames):
        ok, frm = cap.read()
        if not ok:
            break
        min_mean = min(min_mean, float(frm[92:, :, :].mean()))
    cap.release()
    assert min_mean > 50.0, f"Dark/black frame detected (min={min_mean:.1f})"
    size_mb = os.path.getsize(VIDEO_PATH) / (1024.0 * 1024.0)
    print(f"Saved {VIDEO_PATH} ({n_frames} frames, {size_mb:.2f} MB, min brightness={min_mean:.1f})")


if __name__ == "__main__":
    main()
