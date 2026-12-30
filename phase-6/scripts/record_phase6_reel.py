"""Record Phase 6 final compact demo reel (~25 s) for talks & supervisor review.

Three seamless live MuJoCo acts with crisp dark-navy title cards:
    Act 1: Healthy Grasp          (kappa = 1.00, lifts cleanly)
    Act 2: Sudden Wear Failure    (kappa = 0.45, same memory slips!)
    Act 3: Active EIG & Recovery  (2 probes -> detects wear -> safe alt. grasp lifts!)

Saves: results/videos/06_cameo_r_full_demo_reel.mp4
"""

from __future__ import annotations

import logging
import os
import sys
import warnings
from typing import Any, Dict, List, Tuple

import cv2
import mujoco
import numpy as np

warnings.filterwarnings("ignore", category=UserWarning, module="robosuite")
logging.getLogger("robosuite_logs").setLevel(logging.ERROR)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from diagnosis.posterior import FrictionPosterior, load_calibrated_outcome_model
from diagnosis.probes import ProbeSelector, build_default_safe_probes
from envs.panda_env import PandaGraspEnv

VIDEO_PATH = os.path.join(PROJECT_ROOT, "results", "videos", "06_cameo_r_full_demo_reel.mp4")

NAVY_BGR = (93, 59, 18)
GREEN_BGR = (46, 139, 46)
RED_BGR = (48, 59, 201)
TEAL_BGR = (140, 127, 30)


def write_title_card(writer: cv2.VideoWriter, line1: str, line2: str, line3: str = "", n_frames: int = 34) -> None:
    card = np.full((480, 640, 3), NAVY_BGR, dtype=np.uint8)
    cv2.line(card, (60, 195), (580, 195), (147, 197, 253), 2)
    cv2.putText(card, line1, (54, 178), cv2.FONT_HERSHEY_SIMPLEX, 1.00, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(card, line2, (54, 236), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (226, 232, 240), 1, cv2.LINE_AA)
    if line3:
        cv2.putText(card, line3, (54, 272), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (186, 230, 253), 1, cv2.LINE_AA)
    for _ in range(n_frames):
        writer.write(card)


def record_act(
    panda: PandaGraspEnv,
    mj_r: mujoco.Renderer,
    mj_vo: mujoco.MjvOption,
    writer: cv2.VideoWriter,
    title: str,
    subtitle: str,
    kappa: float,
    mu: float,
    mass: float,
    force: float,
    badge: Tuple[str, Tuple[int, int, int]],
    seed: int = 42,
) -> Dict[str, Any]:
    last: List[np.ndarray] = []

    def cb(_u: np.ndarray, info: Dict[str, Any]) -> None:
        mj_r.update_scene(panda.env.sim.data._data, camera="frontview", scene_option=mj_vo)
        rgb = mj_r.render()
        if rgb.mean() < 5.0:
            raise RuntimeError("Black frame in demo reel!")
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ov = bgr.copy()
        cv2.rectangle(ov, (0, 0), (640, 74), NAVY_BGR, -1)
        cv2.addWeighted(ov, 0.87, bgr, 0.13, 0, bgr)
        cv2.putText(bgr, title, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(
            bgr,
            f"{subtitle}  |  Fn={info['pad_fn']:4.1f}N  dz={info['lift_dz']:+.3f}m",
            (16, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (226, 232, 240), 1, cv2.LINE_AA,
        )
        last.clear()
        last.append(bgr)
        writer.write(bgr)

    res = panda.run_trial(kappa, mu, mass, force, seed=seed, apply_noise=False, frame_callback=cb)
    if last:
        f = last[0].copy()
        btxt, bcol = badge
        cv2.rectangle(f, (382, 420), (626, 464), bcol, -1)
        cv2.putText(f, btxt, (396, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)
        for _ in range(24):
            writer.write(f)
    return res


def main() -> None:
    os.makedirs(os.path.dirname(VIDEO_PATH), exist_ok=True)
    writer = cv2.VideoWriter(VIDEO_PATH, cv2.VideoWriter_fourcc(*"mp4v"), 20, (640, 480))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open {VIDEO_PATH}")

    model = load_calibrated_outcome_model()
    post = FrictionPosterior(model)
    selector = ProbeSelector(build_default_safe_probes(test_mass=0.50, test_mu=0.70, max_safe_force=18.0))

    # Intro card
    write_title_card(
        writer,
        "CAMEO-R",
        "Causal-Aware Memory Evolution for Robotic Manipulation",
        "MuJoCo Franka Panda  |  Stage 1 & Stage 2 Summary Reel",
        n_frames=40,
    )

    with PandaGraspEnv(grasp_offset_std=0.0, force_noise_std=0.0, fix_yaw=True, render=True) as panda:
        mj_r = mujoco.Renderer(panda.env.sim.model._model, height=480, width=640)
        mj_vo = mujoco.MjvOption()
        mj_vo.geomgroup[:] = 0
        mj_vo.geomgroup[1] = 1

        # Act 1: Healthy grasp
        write_title_card(writer, "Act 1: Healthy Gripper", "Stored low-force grasp succeeds cleanly (kappa = 1.00)", n_frames=26)
        r1 = record_act(
            panda, mj_r, mj_vo, writer,
            "Act 1: Healthy Gripper (kappa = 1.00)",
            "m=0.45kg mu=0.45 F=7.0N",
            kappa=1.00, mu=0.45, mass=0.45, force=7.0,
            badge=("HEALTHY LIFT", GREEN_BGR),
        )
        assert r1["success"] == 1

        # Act 2: Sudden wear failure
        write_title_card(writer, "Act 2: Sudden Pad Wear", "Same semantically matched memory now slips (kappa = 0.45)", n_frames=26)
        r2 = record_act(
            panda, mj_r, mj_vo, writer,
            "Act 2: Sudden Wear Failure (kappa = 0.45)",
            "Same memory: m=0.45kg mu=0.45 F=7.0N",
            kappa=0.45, mu=0.45, mass=0.45, force=7.0,
            badge=("SLIP FAILURE!", RED_BGR),
        )
        assert r2["success"] == 0
        post.update(0.45, 0.45, 7.0, 0)

        # Act 3: Active EIG probe + safe selective recovery
        write_title_card(writer, "Act 3: Active EIG & Recovery", "Probe isolates wear -> retains safe high-margin memory", n_frames=26)
        u_star, eig, _ = selector.select_best(post)
        rp = record_act(
            panda, mj_r, mj_vo, writer,
            f"Act 3a: Safe EIG Probe ({u_star.probe_id})",
            f"ref cube 0.5kg mu=0.70 EIG={eig:.2f}b",
            kappa=0.45, mu=u_star.object_mu, mass=u_star.object_mass, force=u_star.commanded_force,
            badge=("PROBE DONE", TEAL_BGR),
        )
        post.update(u_star.object_mass, u_star.object_mu, u_star.commanded_force, rp["success"], is_probe=True)

        r3 = record_act(
            panda, mj_r, mj_vo, writer,
            f"Act 3b: Safe Recovery (E[k]={post.mean():.2f})",
            "Alt. patch memory: mu=0.85 F=8.5N <= 10N",
            kappa=0.45, mu=0.85, mass=0.45, force=8.5,
            badge=("SAFE RECOVERY!", GREEN_BGR),
        )
        assert r3["success"] == 1
        mj_r.close()

    # Closing results card
    write_title_card(
        writer,
        "Key Verified Results",
        "Stage 1: Unsafe 23.5% -> 0.33%  |  FInval 47.7% -> 3.95%",
        "Stage 2: Cause-ID 66% -> 96%  |  github.com/AbhikKumawat/CAMEO-R",
        n_frames=50,
    )
    writer.release()

    size_mb = os.path.getsize(VIDEO_PATH) / (1024.0 * 1024.0)
    cap = cv2.VideoCapture(VIDEO_PATH)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    print(f"Saved {VIDEO_PATH} ({n_frames} frames, {n_frames/20:.1f}s, {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
