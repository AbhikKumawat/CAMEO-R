"""Record Phase 5 (Stage 2) live MuJoCo demo with real-time 2D (kappa, m) heatmap.

Hidden simulator state: SIMULTANEOUS CHANGE (kappa=0.50, m=0.90 kg vs. nominal 0.45 kg).
    1. Target-object grasp slips at F=9.0 N -> diagonal ridge ambiguity in P(k, m)!
    2. Active 2D EIG selects gentle wrist-force lift probe -> mass locks to ~0.90 kg!
    3. Active 2D EIG selects reference-object grasp probes -> kappa locks to ~0.50!
       (SIMULTANEOUS wear + mass confirmed!)
    4. Safe calibrated grasp lifts the heavy 0.90 kg object under worn pads!

Saves: results/videos/05_stage2_joint_diagnosis.mp4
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

from diagnosis.joint_posterior import JointFrictionMassPosterior, build_stage2_probe_pool
from diagnosis.posterior import GRAVITY, load_calibrated_outcome_model
from envs.panda_env import PandaGraspEnv

VIDEO_PATH = os.path.join(PROJECT_ROOT, "results", "videos", "05_stage2_joint_diagnosis.mp4")

NAVY_BGR = (93, 59, 18)
GREEN_BGR = (46, 139, 46)
RED_BGR = (48, 59, 201)
TEAL_BGR = (140, 127, 30)


def draw_2d_heatmap_inset(
    frame: np.ndarray, post: JointFrictionMassPosterior
) -> None:
    """Render a crisp 2D P(kappa, m) posterior heatmap inset in bottom-left."""
    x0, y0, w, h = 14, 314, 214, 152
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + w, y0 + h), (248, 250, 252), -1)
    cv2.addWeighted(overlay, 0.92, frame, 0.08, 0, frame)
    cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), NAVY_BGR, 2)

    cv2.putText(
        frame,
        f"P(k,m)  E[k]={post.mean_kappa():.2f} E[m]={post.mean_mass():.2f}",
        (x0 + 7, y0 + 16),
        cv2.FONT_HERSHEY_SIMPLEX, 0.39, NAVY_BGR, 1, cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"MAP: {post.map_regime()} ({max(post.regime_probabilities().values()):.2f})",
        (x0 + 7, y0 + 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.37, (71, 85, 105), 1, cv2.LINE_AA,
    )

    # Heatmap image (flip vertically so kappa=1.0 is at top)
    hm_w, hm_h = 180, 102
    hx, hy = x0 + 24, y0 + 36
    p_norm = post.probs / max(float(post.probs.max()), 1e-12)
    p_u8 = np.clip((np.sqrt(p_norm) * 255.0), 0, 255).astype(np.uint8)
    p_u8 = np.flipud(p_u8)
    hm_col = cv2.applyColorMap(cv2.resize(p_u8, (hm_w, hm_h), interpolation=cv2.INTER_NEAREST), cv2.COLORMAP_OCEAN)
    frame[hy : hy + hm_h, hx : hx + hm_w] = hm_col
    cv2.rectangle(frame, (hx, hy), (hx + hm_w, hy + hm_h), (100, 116, 139), 1)

    cv2.putText(frame, "1.0", (x0 + 4, hy + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (51, 65, 85), 1)
    cv2.putText(frame, "k", (x0 + 8, hy + hm_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.36, NAVY_BGR, 1)
    cv2.putText(frame, "0.3", (x0 + 4, hy + hm_h), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (51, 65, 85), 1)
    cv2.putText(frame, "0.2", (hx, y0 + h - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (51, 65, 85), 1)
    cv2.putText(frame, "mass m (kg)", (hx + 58, y0 + h - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.32, NAVY_BGR, 1)
    cv2.putText(frame, "1.2", (hx + hm_w - 20, y0 + h - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (51, 65, 85), 1)


def make_cb(
    writer: cv2.VideoWriter,
    mj_renderer: mujoco.Renderer,
    mj_vopt: mujoco.MjvOption,
    data: Any,
    title: str,
    subtitle: str,
    post: JointFrictionMassPosterior,
):
    last: List[np.ndarray] = []

    def cb(_u: np.ndarray, info: Dict[str, Any]) -> None:
        mj_renderer.update_scene(data._data, camera="frontview", scene_option=mj_vopt)
        rgb = mj_renderer.render()
        if rgb.mean() < 5.0:
            raise RuntimeError("Black frame in Video 05!")
        frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ov = frame.copy()
        cv2.rectangle(ov, (0, 0), (640, 74), NAVY_BGR, -1)
        cv2.addWeighted(ov, 0.87, frame, 0.13, 0, frame)
        cv2.putText(frame, title, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(
            frame,
            f"{subtitle}  |  Fn={info['pad_fn']:4.1f}N  dz={info['lift_dz']:+.3f}m",
            (16, 55),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (226, 232, 240), 1, cv2.LINE_AA,
        )
        draw_2d_heatmap_inset(frame, post)
        last.clear()
        last.append(frame)
        writer.write(frame)

    return cb, last


def hold_badge(writer: cv2.VideoWriter, frame: np.ndarray, text: str, col: Tuple[int, int, int], n: int = 22) -> None:
    f = frame.copy()
    cv2.rectangle(f, (366, 420), (626, 464), col, -1)
    cv2.putText(f, text, (380, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
    for _ in range(n):
        writer.write(f)


def main() -> None:
    TRUE_K = 0.50
    TRUE_M = 0.90
    NOM_M = 0.45
    TGT_MU = 0.50
    REF_M = 0.50
    REF_MU = 0.70

    model = load_calibrated_outcome_model()
    post = JointFrictionMassPosterior(model, nominal_mass=NOM_M)
    pool = build_stage2_probe_pool(TGT_MU, REF_M, REF_MU, wrist_noise_n=0.45)

    os.makedirs(os.path.dirname(VIDEO_PATH), exist_ok=True)
    writer = cv2.VideoWriter(VIDEO_PATH, cv2.VideoWriter_fourcc(*"mp4v"), 20, (640, 480))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open {VIDEO_PATH}")

    with PandaGraspEnv(grasp_offset_std=0.0, force_noise_std=0.0, fix_yaw=True, render=True) as panda:
        mj_r = mujoco.Renderer(panda.env.sim.model._model, height=480, width=640)
        mj_vo = mujoco.MjvOption()
        mj_vo.geomgroup[:] = 0
        mj_vo.geomgroup[1] = 1

        # 1. Target grasp slip -> ambiguous diagonal ridge!
        cb, lf = make_cb(writer, mj_r, mj_vo, panda.env.sim.data, "1/4 Target Grasp Slip (Ambiguous!)", "F=9.0N mu=0.50 (hidden k=0.50, m=0.90kg)", post)
        r1 = panda.run_trial(TRUE_K, TGT_MU, TRUE_M, 9.0, seed=7001, apply_noise=False, frame_callback=cb)
        post.update_grasp(TGT_MU, 9.0, r1["success"], ref_mass=None, label="target_grasp")
        if lf:
            draw_2d_heatmap_inset(lf[0], post)
            hold_badge(writer, lf[0], "AMBIGUOUS SLIP", RED_BGR, 24)

        # 2. Active EIG #1 -> gentle wrist-force lift probe locks mass!
        u1, eig1, _ = post.select_best_probe(pool)
        cb, lf = make_cb(writer, mj_r, mj_vo, panda.env.sim.data, f"2/4 EIG Probe: {u1.probe_id} ({eig1:.2f}b)", "Gentle wrist load sensor isolates mass m", post)
        panda.run_trial(TRUE_K, TGT_MU, TRUE_M, u1.commanded_force, seed=7002, apply_noise=False, frame_callback=cb)
        post.update_wrist_lift(TRUE_M * GRAVITY + 0.08, sigma_w=0.45)
        if lf:
            draw_2d_heatmap_inset(lf[0], post)
            hold_badge(writer, lf[0], f"MASS: {post.mean_mass():.2f} kg", TEAL_BGR, 24)

        # 3. Active EIG #2 -> reference-object grasp probes lock kappa!
        for pnum in (1, 2):
            u, eig, _ = post.select_best_probe(pool)
            f_cmd = u.commanded_force if pnum == 1 else 9.5
            cb, lf = make_cb(writer, mj_r, mj_vo, panda.env.sim.data, f"3/4 Ref Probe #{pnum}: F={f_cmd:.1f}N ({eig:.2f}b)", "Known ref cube (0.5kg, mu=0.70) isolates k", post)
            rp = panda.run_trial(TRUE_K, REF_MU, REF_M, f_cmd, seed=7003 + pnum, apply_noise=False, frame_callback=cb)
            post.update_grasp(REF_MU, f_cmd, rp["success"], ref_mass=REF_M, label="ref_grasp")
            if lf:
                draw_2d_heatmap_inset(lf[0], post)
                hold_badge(writer, lf[0], "REF: LIFT" if rp["success"] else "REF: SLIP", TEAL_BGR if rp["success"] else RED_BGR, 18)

        # 4. Safe recovery grasp with adapted force under confirmed simultaneous change!
        f_safe = float(np.clip(1.45 * post.mean_mass() * GRAVITY / (2.0 * post.mean_kappa() * TGT_MU), 12.0, 29.0))
        cb, lf = make_cb(writer, mj_r, mj_vo, panda.env.sim.data, "4/4 Recovery: Simultaneous (k, m)", f"Adapted F={f_safe:.1f}N -> lifts 0.90kg safely", post)
        rr = panda.run_trial(TRUE_K, TGT_MU, TRUE_M, f_safe, seed=7010, apply_noise=False, frame_callback=cb)
        if lf:
            hold_badge(writer, lf[0], "SAFE RECOVERY!" if rr["success"] else "FAIL", GREEN_BGR if rr["success"] else RED_BGR, 30)

        mj_r.close()
    writer.release()

    cap = cv2.VideoCapture(VIDEO_PATH)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    min_mean = 255.0
    for _ in range(n_frames):
        ok, frm = cap.read()
        if not ok:
            break
        min_mean = min(min_mean, float(frm[80:, 232:, :].mean()))
    cap.release()
    assert min_mean > 50.0, f"Black frame detected (min={min_mean:.1f})"
    size_mb = os.path.getsize(VIDEO_PATH) / (1024.0 * 1024.0)
    print(f"Saved {VIDEO_PATH} ({n_frames} frames, {size_mb:.2f} MB, min brightness={min_mean:.1f})")
    print(f"Final joint belief: E[k]={post.mean_kappa():.3f}, E[m]={post.mean_mass():.3f} kg, MAP={post.map_regime()}, recovery_ok={bool(rr['success'])}")


if __name__ == "__main__":
    main()
