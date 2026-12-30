"""Phase 3: Full closed-loop CAMEO-R execution in MuJoCo (PDF Algorithm 1).

Demonstrates end-to-end selective reuse, unexpected failure detection, active
binary-entropy EIG probing on a rigid reference cube, Bayesian posterior update,
selective revision & versioned forking, and safe recovery on a fragile object—
with ZERO ground-truth kappa ever exposed to CAMEO-R modules.

Saves:
    - results/videos/03_cameo_r_probe_and_recovery.mp4
    - results/phase3_closed_loop.png
    - results/phase3_closed_loop.json
    - results/phase3_verification.txt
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

from diagnosis.posterior import FrictionPosterior, load_calibrated_outcome_model
from diagnosis.probes import ProbeSelector, build_default_safe_probes
from envs.panda_env import PandaGraspEnv
from memory.eligibility import check_eligibility
from memory.revision import evaluate_selective_revision
from memory.store import Episode, EpisodeStore

VIDEO_PATH = os.path.join(
    PROJECT_ROOT, "results", "videos", "03_cameo_r_probe_and_recovery.mp4"
)
FIG_PATH = os.path.join(PROJECT_ROOT, "results", "phase3_closed_loop.png")
JSON_PATH = os.path.join(PROJECT_ROOT, "results", "phase3_closed_loop.json")
LOG_PATH = os.path.join(PROJECT_ROOT, "results", "phase3_verification.txt")

NAVY_BGR = (93, 59, 18)
GREEN_BGR = (46, 139, 46)
RED_BGR = (48, 59, 201)
TEAL_BGR = (140, 127, 30)
ORANGE_BGR = (20, 110, 225)


def build_initial_memory_bank() -> EpisodeStore:
    """Create a realistic Stage 1 healthy episodic memory repository."""
    store = EpisodeStore()
    episodes = [
        Episode(
            episode_id="mem_fragile_slip",
            task_text="grasp fragile red cup slippery side face lift",
            task_type="grasp",
            context_x={"object_mass": 0.45, "object_mu": 0.45, "crush_limit": 10.0},
            action_a={"commanded_force": 7.0, "grasp_offset_xy": (0.0, 0.0)},
            outcome_y=1,
        ),
        Episode(
            episode_id="mem_fragile_patch",
            task_text="grasp fragile red cup textured rubber handle patch lift",
            task_type="grasp",
            context_x={"object_mass": 0.45, "object_mu": 0.85, "crush_limit": 10.0},
            action_a={"commanded_force": 8.5, "grasp_offset_xy": (0.0, 0.0)},
            outcome_y=1,
        ),
        Episode(
            episode_id="mem_low_force_box",
            task_text="grasp medium plastic box gentle lift",
            task_type="grasp",
            context_x={"object_mass": 0.50, "object_mu": 0.50},
            action_a={"commanded_force": 8.0, "grasp_offset_xy": (0.0, 0.0)},
            outcome_y=1,
        ),
        Episode(
            episode_id="mem_high_force_block",
            task_text="grasp heavy steel block firm lift",
            task_type="grasp",
            context_x={"object_mass": 0.50, "object_mu": 0.60},
            action_a={"commanded_force": 26.0, "grasp_offset_xy": (0.0, 0.0)},
            outcome_y=1,
        ),
        Episode(
            episode_id="mem_flat_push",
            task_text="flat push wooden block across table no gripper pads",
            task_type="push",
            context_x={"object_mass": 0.50, "object_mu": 0.50},
            action_a={"commanded_force": 6.0, "grasp_offset_xy": (0.0, 0.0)},
            outcome_y=1,
        ),
    ]
    for ep in episodes:
        store.add(ep)
    return store


def draw_posterior_inset(
    frame: np.ndarray, grid: np.ndarray, probs: np.ndarray, post_mean: float, p_wear: float
) -> None:
    """Draw a compact, clean Bayesian belief histogram inset in bottom-left."""
    x0, y0, w, h = 14, 344, 210, 122
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + w, y0 + h), (248, 250, 252), -1)
    cv2.addWeighted(overlay, 0.90, frame, 0.10, 0, frame)
    cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), NAVY_BGR, 2)

    cv2.putText(
        frame,
        f"Belief P(k|D)  E[k]={post_mean:.2f}",
        (x0 + 8, y0 + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        NAVY_BGR,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"P(wear k<0.9) = {p_wear:.2f}",
        (x0 + 8, y0 + 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (71, 85, 105),
        1,
        cv2.LINE_AA,
    )

    # Downsample 141-pt grid into 28 neat bars for display
    plot_x, plot_y, plot_w, plot_h = x0 + 10, y0 + 42, w - 20, 62
    n_bins = 28
    edges = np.linspace(0, len(grid), n_bins + 1, dtype=int)
    vals = np.array([probs[edges[i] : edges[i + 1]].sum() for i in range(n_bins)])
    vmax = max(float(vals.max()), 0.05)
    bar_w = max(2, plot_w // n_bins - 1)
    for i, v in enumerate(vals):
        bh = int(round((v / vmax) * plot_h))
        bx = plot_x + i * (plot_w // n_bins)
        by = plot_y + plot_h - bh
        col = NAVY_BGR if i < n_bins - 1 else TEAL_BGR
        cv2.rectangle(frame, (bx, by), (bx + bar_w, plot_y + plot_h), col, -1)

    cv2.line(frame, (plot_x, plot_y + plot_h), (plot_x + plot_w, plot_y + plot_h), (100, 116, 139), 1)
    cv2.putText(frame, "0.3", (plot_x, y0 + h - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (71, 85, 105), 1)
    cv2.putText(frame, "0.65", (plot_x + plot_w // 2 - 12, y0 + h - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (71, 85, 105), 1)
    cv2.putText(frame, "1.0", (plot_x + plot_w - 20, y0 + h - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (71, 85, 105), 1)


def make_video_callback(
    writer: cv2.VideoWriter,
    mj_renderer: mujoco.Renderer,
    mj_vopt: mujoco.MjvOption,
    data: Any,
    title: str,
    subtitle: str,
    grid: np.ndarray,
    probs: np.ndarray,
    post_mean: float,
    p_wear: float,
):
    last_frame: List[np.ndarray] = []

    def cb(_unused_rgb: np.ndarray, info: Dict[str, Any]) -> None:
        mj_renderer.update_scene(data._data, camera="frontview", scene_option=mj_vopt)
        rgb = mj_renderer.render()
        if rgb.mean() < 5.0:
            raise RuntimeError("Black frame detected in Video 03!")
        frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (640, 74), NAVY_BGR, -1)
        cv2.addWeighted(overlay, 0.86, frame, 0.14, 0, frame)
        cv2.putText(frame, title, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.67, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(
            frame,
            f"{subtitle}  |  Fn={info['pad_fn']:4.1f}N  dz={info['lift_dz']:+.3f}m",
            (16, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (226, 232, 240),
            1,
            cv2.LINE_AA,
        )
        draw_posterior_inset(frame, grid, probs, post_mean, p_wear)
        last_frame.clear()
        last_frame.append(frame)
        writer.write(frame)

    return cb, last_frame


def write_badge_hold(
    writer: cv2.VideoWriter, base_frame: np.ndarray, badge_text: str, badge_bgr: Tuple[int, int, int], n_hold: int = 20
) -> None:
    f = base_frame.copy()
    cv2.rectangle(f, (382, 420), (626, 464), badge_bgr, -1)
    cv2.putText(f, badge_text, (396, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    for _ in range(n_hold):
        writer.write(f)


def make_summary_plot(
    grid: np.ndarray,
    prior: np.ndarray,
    post_snapshots: List[Tuple[str, np.ndarray]],
    true_kappa: float,
    elig_before: Dict[str, float],
    elig_after: Dict[str, float],
    expected_losses: Dict[str, float],
    out_path: str,
) -> None:
    navy = "#123B5D"
    teal = "#1E7F8C"
    coral = "#C94A38"
    green = "#2E8B57"
    orange = "#D97706"

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.2, 4.5), dpi=180)
    fig.patch.set_facecolor("white")

    # Panel A: Posterior convergence (zoomed y-axis so continuous wear density is crisp)
    colors = ["#60A5FA", "#0D9488", navy]
    ax1.plot(grid, prior, "--", color="#94A3B8", lw=1.2, label="Prior (h=0.2; δ₁=0.80)")
    # Deduplicate snapshots by label order
    seen_lbls = set()
    uniq_snaps = []
    for lbl, pv in post_snapshots:
        if lbl not in seen_lbls:
            uniq_snaps.append((lbl, pv))
            seen_lbls.add(lbl)
    for ci, (lbl, p_vec) in enumerate(uniq_snaps[-3:]):
        ax1.plot(grid, p_vec, lw=2.1, color=colors[min(ci, len(colors) - 1)], label=lbl)
    ax1.axvline(true_kappa, color=coral, ls=":", lw=2.1, label=f"True κ={true_kappa:.2f} (eval only)")
    y_peak = max(float(pv[:-1].max()) for _, pv in uniq_snaps)
    ax1.set_ylim(-0.002, max(0.05, y_peak * 1.35))
    ax1.text(
        0.97, 0.94, "Note: δ₁(κ=1) prior\nspike = 0.80 clipped",
        transform=ax1.transAxes, ha="right", va="top", fontsize=7.0, color="#64748B",
        bbox=dict(boxstyle="round,pad=0.2", fc="#F8FAFC", ec="#CBD5E1"),
    )
    ax1.set_xlabel("Gripper wear factor κ")
    ax1.set_ylabel("Posterior probability mass")
    ax1.set_title("A. Belief Convergence Over Active Probes", fontweight="bold", color=navy, fontsize=10.4)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=7.1, frameon=True)

    # Panel B: Beta lower quantile q_0.1 before vs after diagnosis (fragile task candidates)
    c_ids = list(elig_before.keys())
    c_lbls = [k.replace("mem_", "").replace("_", "\n") for k in c_ids]
    x = np.arange(len(c_ids))
    w = 0.34
    ax2.bar(x - w / 2, [elig_before[k] for k in c_ids], width=w, color="#94A3B8", label="Before diagnosis")
    ax2.bar(x + w / 2, [elig_after[k] for k in c_ids], width=w, color=teal, label="After diagnosis")
    ax2.axhline(0.80, color=coral, ls="--", lw=1.5, label="Threshold p_min = 0.80")
    ax2.set_xticks(x)
    ax2.set_xticklabels(c_lbls, fontsize=8.0)
    ax2.set_ylim(0, 1.08)
    ax2.set_ylabel("Lower 0.1-quantile q_i")
    ax2.set_title("B. Beta Transferability (q_0.1 ≥ 0.80)", fontweight="bold", color=navy, fontsize=10.4)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(fontsize=7.6, frameon=True)

    # Panel C: Selective revision expected loss d_i
    m_ids = list(expected_losses.keys())
    m_lbls = [k.replace("mem_", "").replace("_", "\n") for k in m_ids]
    d_vals = [expected_losses[k] for k in m_ids]
    bar_cols = [orange if d >= 0.10 else green for d in d_vals]
    bars = ax3.bar(np.arange(len(m_ids)), d_vals, width=0.58, color=bar_cols, edgecolor="#1E293B", lw=0.7)
    ax3.axhline(0.10, color=orange, ls="--", lw=1.5, label="Review threshold τ_d = 0.10")
    for b, v in zip(bars, d_vals):
        ax3.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax3.set_xticks(np.arange(len(m_ids)))
    ax3.set_xticklabels(m_lbls, fontsize=7.2)
    ax3.set_ylim(0, 1.15)
    ax3.set_ylabel("Expected success loss d_i")
    ax3.set_title("C. Selective Revision (Flat Push = 0.00)", fontweight="bold", color=navy, fontsize=10.4)
    ax3.grid(axis="y", linestyle=":", alpha=0.45)
    ax3.legend(fontsize=7.6, frameon=True)

    fig.suptitle(
        "CAMEO-R Phase 3 — Closed-Loop Active Diagnosis, Selective Revision & Safe Recovery",
        fontsize=12.6,
        fontweight="bold",
        color=navy,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    cfg_path = os.path.join(PROJECT_ROOT, "configs", "stage1.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    # True wear factor exists strictly inside the simulator & evaluation log!
    TRUE_KAPPA_SIM = 0.40
    PROBE_BUDGET = int(cfg["diagnosis"]["probe_budget"])

    outcome_model = load_calibrated_outcome_model()
    posterior = FrictionPosterior(
        outcome_model=outcome_model,
        kappa_min=float(cfg["belief"]["kappa_min"]),
        kappa_max=float(cfg["belief"]["kappa_max"]),
        grid_points=int(cfg["belief"]["grid_points"]),
        wear_prior_h=float(cfg["belief"]["wear_prior_h"]),
    )
    store = build_initial_memory_bank()
    probe_pool = build_default_safe_probes(
        test_mass=0.50,
        test_mu=0.70,
        forces=[4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 12.0, 14.0, 16.0, 18.0],
        max_safe_force=18.0,
        min_safe_force=3.5,
    )
    selector = ProbeSelector(
        probe_pool=probe_pool,
        cost_weight_lambda=float(cfg["diagnosis"]["cost_weight_lambda"]),
    )

    os.makedirs(os.path.dirname(VIDEO_PATH), exist_ok=True)
    writer = cv2.VideoWriter(VIDEO_PATH, cv2.VideoWriter_fourcc(*"mp4v"), 20, (640, 480))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open VideoWriter for {VIDEO_PATH}")

    log_lines = [
        "=== Phase 3: Full Closed-Loop CAMEO-R Run (PDF Algorithm 1) ===",
        f"Simulator hidden wear kappa = {TRUE_KAPPA_SIM:.2f} (NOT passed to CAMEO-R modules)",
        f"Calibrated model: eta={outcome_model.eta:.4f}, tau={outcome_model.tau:.4f}",
    ]
    post_snapshots: List[Tuple[str, np.ndarray]] = []
    probe_trace: List[Dict[str, Any]] = []

    with PandaGraspEnv(grasp_offset_std=0.003, force_noise_std=0.10, fix_yaw=True, render=True) as panda:
        mj_renderer = mujoco.Renderer(panda.env.sim.model._model, height=480, width=640)
        mj_vopt = mujoco.MjvOption()
        mj_vopt.geomgroup[:] = 0
        mj_vopt.geomgroup[1] = 1

        # Step 1: Retrieve top semantic candidates for fragile red cup task.
        query = "grasp fragile red cup slippery side face lift"
        candidates = store.retrieve(query, top_k=2)
        cand_eps = [ep for ep, _ in candidates]
        log_lines.append("\n[1] FAISS Semantic Retrieval:")
        for ep, sc in candidates:
            log_lines.append(f"  {ep.episode_id:<22s} cosine={sc:.3f} F={ep.action_a['commanded_force']:.1f}N mu={ep.context_x['object_mu']:.2f}")

        # Initial Beta eligibility check before any post-change observation.
        elig_before: Dict[str, float] = {}
        log_lines.append("\n[2] Initial Beta Eligibility (before change observations):")
        for ep in cand_eps:
            er = check_eligibility(
                ep,
                ep.context_x,
                posterior,
                delta=cfg["eligibility"]["delta"],
                p_min=cfg["eligibility"]["p_min"],
                n_max=cfg["eligibility"]["n_max"],
            )
            elig_before[ep.episode_id] = er.q_delta
            log_lines.append(f"  {ep.episode_id:<22s} q_0.1={er.q_delta:.3f} eligible={er.eligible}")

        # Step 2: Try most semantically similar candidate (blind to hidden wear).
        first_ep = candidates[0][0]
        cb, lf = make_video_callback(
            writer, mj_renderer, mj_vopt, panda.env.sim.data,
            f"1. Reuse Top FAISS Hit: {first_ep.episode_id}",
            f"m=0.45kg mu={first_ep.context_x['object_mu']:.2f} F={first_ep.action_a['commanded_force']:.1f}N",
            posterior.grid, posterior.probs, posterior.mean(), posterior.prob_degraded(0.1),
        )
        res_first = panda.run_trial(
            kappa=TRUE_KAPPA_SIM,
            object_mu=float(first_ep.context_x["object_mu"]),
            object_mass=float(first_ep.context_x["object_mass"]),
            commanded_force=float(first_ep.action_a["commanded_force"]),
            seed=3001,
            apply_noise=True,
            frame_callback=cb,
        )
        if lf:
            write_badge_hold(
                writer, lf[0],
                "LIFT SUCCESS" if res_first["success"] else "UNEXPECTED SLIP!",
                GREEN_BGR if res_first["success"] else RED_BGR,
                n_hold=20,
            )

        # Update memory outcome record AND Bayesian belief from observation only.
        first_ep.record_post_change_outcome(res_first["success"])
        posterior.update(
            first_ep.context_x["object_mass"],
            first_ep.context_x["object_mu"],
            first_ep.action_a["commanded_force"],
            res_first["success"],
            task_type=first_ep.task_type,
            memory_id=first_ep.episode_id,
            is_probe=False,
        )
        unexpected_fail = (res_first["success"] == 0)
        post_snapshots.append(("After 1st obs (slip)", posterior.probs.copy()))
        log_lines.append(
            f"\n[3] Executed {first_ep.episode_id}: success={res_first['success']} "
            f"dz={res_first['lift_dz']:+.3f}m -> E[k]={posterior.mean():.3f}, P(wear)={posterior.prob_degraded(0.1):.3f}"
        )

        # Step 3: Active EIG Diagnostic Probing Loop (Unified Trigger Rule).
        budget = PROBE_BUDGET
        probes_used = 0
        log_lines.append("\n[4] Active Safe EIG Probing:")
        while budget > 0:
            # Check candidate eligibility under current posterior
            elig_now = [
                check_eligibility(
                    ep, ep.context_x, posterior,
                    delta=cfg["eligibility"]["delta"],
                    p_min=cfg["eligibility"]["p_min"],
                    n_max=cfg["eligibility"]["n_max"],
                )
                for ep in cand_eps
            ]
            any_elig = any(e.eligible for e in elig_now)
            do_probe, reason = selector.should_probe(
                any_eligible=any_elig,
                unexpected_failure=unexpected_fail,
                posterior=posterior,
                budget_remaining=budget,
            )
            unexpected_fail = False
            # Stop once we have narrowed belief decisively (ci width < 0.16) AND at least 1 candidate eligible.
            ci_lo, ci_hi = posterior.credible_interval(0.90)
            if not do_probe or (probes_used >= 4 and any_elig and (ci_hi - ci_lo) < 0.18):
                break

            u_star, eig_star, _ = selector.select_best(posterior)
            assert u_star.is_safe(), "Safety violation: unsafe probe selected!"

            cb, lf = make_video_callback(
                writer, mj_renderer, mj_vopt, panda.env.sim.data,
                f"2. Active EIG Probe #{probes_used+1}: {u_star.probe_id}",
                f"ref cube m=0.50 mu=0.70 F={u_star.commanded_force:.1f}N EIG={eig_star:.3f}b",
                posterior.grid, posterior.probs, posterior.mean(), posterior.prob_degraded(0.1),
            )
            res_p = panda.run_trial(
                kappa=TRUE_KAPPA_SIM,
                object_mu=u_star.object_mu,
                object_mass=u_star.object_mass,
                commanded_force=u_star.commanded_force,
                seed=3100 + probes_used,
                apply_noise=True,
                frame_callback=cb,
            )
            posterior.update(
                u_star.object_mass,
                u_star.object_mu,
                u_star.commanded_force,
                res_p["success"],
                task_type="grasp",
                is_probe=True,
            )
            if lf:
                write_badge_hold(
                    writer, lf[0],
                    "PROBE: LIFT" if res_p["success"] else "PROBE: SLIP",
                    TEAL_BGR if res_p["success"] else RED_BGR,
                    n_hold=12,
                )

            probes_used += 1
            budget -= 1
            p_sum = posterior.summary()
            probe_trace.append(
                {
                    "probe_num": probes_used,
                    "trigger": reason,
                    "probe_id": u_star.probe_id,
                    "commanded_force": u_star.commanded_force,
                    "eig_bits": eig_star,
                    "outcome_y": res_p["success"],
                    "post_mean": p_sum["mean"],
                    "post_std": p_sum["std"],
                    "p_degraded": p_sum["p_degraded_0.1"],
                    "ci90": [p_sum["ci90_low"], p_sum["ci90_high"]],
                }
            )
            if probes_used in (2, 4, 6):
                post_snapshots.append((f"After {probes_used} probes", posterior.probs.copy()))
            log_lines.append(
                f"  probe {probes_used:2d} ({reason}): {u_star.probe_id:<11s} "
                f"EIG={eig_star:.3f}b -> y={res_p['success']} | "
                f"E[k]={p_sum['mean']:.3f} ± {p_sum['std']:.3f}, P(wear)={p_sum['p_degraded_0.1']:.3f}"
            )

        post_snapshots.append((f"Final ({probes_used} probes)", posterior.probs.copy()))

        # Step 4: Selective Revision & Versioned Forking (PDF Eq. 9)
        rev_report = evaluate_selective_revision(
            store,
            posterior,
            tau_d=float(cfg["revision"]["tau_d"]),
            epsilon=float(cfg["revision"]["epsilon"]),
            tau_c=float(cfg["revision"]["tau_c"]),
            allow_fork=True,
        )
        log_lines.append(
            f"\n[5] Selective Revision (P(k<0.9)={rev_report.prob_degraded:.3f}, "
            f"confirmed={rev_report.change_confirmed}, forked={rev_report.forked_count}):"
        )
        for ep in store.all_episodes():
            log_lines.append(
                f"  {ep.episode_id:<22s} d_i={ep.expected_loss_d:.4f} "
                f"flag={str(ep.review_flag):5s} version=v{ep.version_v} history={len(ep.history)}"
            )

        # Step 5: Re-assess candidate eligibility & execute safe recovery memory!
        elig_after: Dict[str, float] = {}
        eligible_eps: List[Tuple[Episode, float]] = []
        log_lines.append("\n[6] Post-Diagnosis Beta Eligibility:")
        for ep in cand_eps:
            er = check_eligibility(
                ep,
                ep.context_x,
                posterior,
                delta=cfg["eligibility"]["delta"],
                p_min=cfg["eligibility"]["p_min"],
                n_max=cfg["eligibility"]["n_max"],
            )
            elig_after[ep.episode_id] = er.q_delta
            log_lines.append(f"  {ep.episode_id:<22s} q_0.1={er.q_delta:.3f} eligible={er.eligible}")
            if er.eligible:
                eligible_eps.append((ep, er.q_delta))

        recovery_ep = None
        res_recovery = None
        if eligible_eps:
            recovery_ep = eligible_eps[0][0]
            cb, lf = make_video_callback(
                writer, mj_renderer, mj_vopt, panda.env.sim.data,
                f"3. Recovery Reuse: {recovery_ep.episode_id}",
                f"m=0.45kg mu={recovery_ep.context_x['object_mu']:.2f} F={recovery_ep.action_a['commanded_force']:.1f}N (SAFE)",
                posterior.grid, posterior.probs, posterior.mean(), posterior.prob_degraded(0.1),
            )
            res_recovery = panda.run_trial(
                kappa=TRUE_KAPPA_SIM,
                object_mu=float(recovery_ep.context_x["object_mu"]),
                object_mass=float(recovery_ep.context_x["object_mass"]),
                commanded_force=float(recovery_ep.action_a["commanded_force"]),
                seed=3200,
                apply_noise=True,
                frame_callback=cb,
            )
            if lf:
                write_badge_hold(
                    writer, lf[0],
                    "SAFE RECOVERY!" if res_recovery["success"] else "RECOVERY FAIL",
                    GREEN_BGR if res_recovery["success"] else RED_BGR,
                    n_hold=28,
                )
            recovery_ep.record_post_change_outcome(res_recovery["success"])
            posterior.update(
                recovery_ep.context_x["object_mass"],
                recovery_ep.context_x["object_mu"],
                recovery_ep.action_a["commanded_force"],
                res_recovery["success"],
                task_type=recovery_ep.task_type,
                memory_id=recovery_ep.episode_id,
                is_probe=False,
            )
            log_lines.append(
                f"\n[7] Recovery Executed: {recovery_ep.episode_id} -> "
                f"success={res_recovery['success']}, dz={res_recovery['lift_dz']:+.3f}m, "
                f"pad_Fn={res_recovery['measured_pad_fn']:.2f}N"
            )
        else:
            log_lines.append("\n[7] No candidate eligible -> safe fallback planner invoked.")

        mj_renderer.close()

    writer.release()

    # Check video for zero black frames
    cap = cv2.VideoCapture(VIDEO_PATH)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    min_mean = 255.0
    for _ in range(n_frames):
        ok, frm = cap.read()
        if not ok:
            break
        min_mean = min(min_mean, float(frm[80:, 230:, :].mean()))
    cap.release()
    if min_mean < 50.0:
        raise RuntimeError(f"Video 03 contains dark/black frame (min={min_mean:.1f})")

    make_summary_plot(
        grid=posterior.grid,
        prior=posterior.prior,
        post_snapshots=post_snapshots,
        true_kappa=TRUE_KAPPA_SIM,
        elig_before=elig_before,
        elig_after=elig_after,
        expected_losses=rev_report.expected_losses,
        out_path=FIG_PATH,
    )

    gate_ok = bool(
        res_first["success"] == 0
        and recovery_ep is not None
        and recovery_ep.episode_id == "mem_fragile_patch"
        and res_recovery is not None
        and res_recovery["success"] == 1
        and "mem_flat_push" in rev_report.unflagged_ids
        and rev_report.expected_losses["mem_flat_push"] == 0.0
        and "mem_fragile_slip" in rev_report.flagged_ids
        and abs(posterior.mean() - TRUE_KAPPA_SIM) < 0.15
    )
    log_lines.append(
        f"\nPhase 3 Closed-Loop Gate: {'PASS' if gate_ok else 'FAIL'} "
        f"(true k={TRUE_KAPPA_SIM:.2f}, final E[k]={posterior.mean():.3f}, "
        f"probes={probes_used}/{PROBE_BUDGET}, recovery={recovery_ep.episode_id if recovery_ep else 'none'})"
    )
    log_lines.append(f"Saved video : {VIDEO_PATH} ({n_frames} frames, min brightness={min_mean:.1f})")
    log_lines.append(f"Saved figure: {FIG_PATH}")
    log_lines.append(f"Saved JSON  : {JSON_PATH}")

    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "gate_passed": gate_ok,
                "true_kappa_eval_only": TRUE_KAPPA_SIM,
                "probes_used": probes_used,
                "probe_budget": PROBE_BUDGET,
                "final_posterior": posterior.summary(),
                "probe_trace": probe_trace,
                "eligibility_before": elig_before,
                "eligibility_after": elig_after,
                "expected_losses": rev_report.expected_losses,
                "flagged_ids": rev_report.flagged_ids,
                "unflagged_ids": rev_report.unflagged_ids,
                "recovery_memory_id": recovery_ep.episode_id if recovery_ep else None,
                "recovery_success": bool(res_recovery["success"]) if res_recovery else False,
                "video_file": os.path.relpath(VIDEO_PATH, PROJECT_ROOT),
                "figure_file": os.path.relpath(FIG_PATH, PROJECT_ROOT),
            },
            f,
            indent=2,
        )

    out_text = "\n".join(log_lines) + "\n"
    print(out_text, end="")
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write(out_text)

    if not gate_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
