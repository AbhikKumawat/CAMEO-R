"""Phase 5 (Stage 2): Joint 2D (kappa, m) causal diagnosis benchmark.

Evaluates whether active 2D EIG probing (gentle wrist-force lift + reference-
object grasp) distinguishes gripper wear (kappa) from object mass change (m)
more accurately than passive target-grasp observation or random safe probing.

Four causal regimes (25 held-out seeds each = 100 episodes per strategy):
    1. healthy       : (kappa=1.00, m=0.45 kg)
    2. wear_only     : (kappa=0.50, m=0.45 kg)
    3. mass_only     : (kappa=1.00, m=0.90 kg)
    4. simultaneous  : (kappa=0.50, m=0.90 kg)

Saves:
    - results/phase5_stage2_summary.csv
    - results/phase5_stage2_results.json
    - results/phase5_verification.txt
    - results/phase5_stage2_results.png
    - results/phase5_2d_disambiguation.png
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit
from scipy.stats import t as student_t

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from diagnosis.joint_posterior import (
    JointFrictionMassPosterior,
    Stage2Probe,
    build_stage2_probe_pool,
)
from diagnosis.posterior import GRAVITY, OutcomeModel, load_calibrated_outcome_model

CSV_PATH = os.path.join(PROJECT_ROOT, "results", "phase5_stage2_summary.csv")
JSON_PATH = os.path.join(PROJECT_ROOT, "results", "phase5_stage2_results.json")
LOG_PATH = os.path.join(PROJECT_ROOT, "results", "phase5_verification.txt")
FIG_RES_PATH = os.path.join(PROJECT_ROOT, "results", "phase5_stage2_results.png")
FIG_DIS_PATH = os.path.join(PROJECT_ROOT, "results", "phase5_2d_disambiguation.png")

REGIMES: Dict[str, Tuple[float, float]] = {
    "healthy": (1.00, 0.45),
    "wear_only": (0.50, 0.45),
    "mass_only": (1.00, 0.90),
    "simultaneous": (0.50, 0.90),
}
STRATEGIES = ["Passive Grasp Only", "Random Safe Probes", "Active 2D EIG"]
NOMINAL_MASS = 0.45
TARGET_MU = 0.50
REF_MASS = 0.50
REF_MU = 0.70
WRIST_NOISE_N = 0.45
PROBE_BUDGET = 5


def wilson_ci(k: int, n: int, z: float = 1.95996) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) + z**2 / (4.0 * n)) / n) / denom
    return (max(0.0, float(center - half)), min(1.0, float(center + half)))


def paired_ci95(diffs: np.ndarray) -> Tuple[float, float, float]:
    n = len(diffs)
    m = float(np.mean(diffs))
    if n < 2:
        return (m, m, m)
    se = float(np.std(diffs, ddof=1) / np.sqrt(n))
    tc = float(student_t.ppf(0.975, df=n - 1))
    return (m, m - tc * se, m + tc * se)


def build_stage2_memory_bank(rng: np.random.Generator, n_mem: int = 80) -> List[Dict[str, Any]]:
    """Build 80 healthy memories spanning target-object grasps, other-object grasps, and push."""
    bank: List[Dict[str, Any]] = []
    # 30 target-object grasps (sensitive to BOTH kappa and m!)
    for i in range(30):
        f_cmd = float(rng.uniform(5.8, 28.0))
        bank.append({"id": f"tgt_{i:02d}", "kind": "target_grasp", "mu": TARGET_MU, "m_nom": NOMINAL_MASS, "F": f_cmd})
    # 30 other-object grasps (sensitive ONLY to kappa, NOT target's mass m!)
    for i in range(30):
        m_o = float(rng.uniform(0.30, 0.80))
        mu_o = float(rng.uniform(0.45, 0.90))
        f_req = 1.40 * m_o * GRAVITY / (2.0 * mu_o)
        f_cmd = float(np.clip(f_req * rng.uniform(1.05, 2.10), 5.0, 29.0))
        bank.append({"id": f"oth_{i:02d}", "kind": "other_grasp", "mu": mu_o, "m_nom": m_o, "F": f_cmd})
    # 20 friction-independent flat pushes (sensitive to neither!)
    for i in range(20):
        bank.append({"id": f"psh_{i:02d}", "kind": "push", "mu": 0.50, "m_nom": NOMINAL_MASS, "F": 6.0})
    return bank


def execute_probe_sim(
    probe: Stage2Probe,
    true_kappa: float,
    true_mass: float,
    model: OutcomeModel,
    post: JointFrictionMassPosterior,
    rng: np.random.Generator,
) -> None:
    if probe.probe_type == "wrist_lift":
        meas = true_mass * GRAVITY + float(rng.normal(0.0, probe.wrist_noise_n))
        post.update_wrist_lift(meas, sigma_w=probe.wrist_noise_n)
    elif probe.probe_type == "ref_grasp":
        assert probe.ref_mass is not None
        p = float(model.predict_prob(probe.ref_mass, probe.object_mu, probe.commanded_force, true_kappa))
        y = int(rng.random() < p)
        post.update_grasp(probe.object_mu, probe.commanded_force, y, ref_mass=probe.ref_mass, label="ref_grasp")
    else:
        p = float(model.predict_prob(true_mass, probe.object_mu, probe.commanded_force, true_kappa))
        y = int(rng.random() < p)
        post.update_grasp(probe.object_mu, probe.commanded_force, y, ref_mass=None, label="target_grasp")


def eval_memory_bank_decisions(
    bank: List[Dict[str, Any]],
    post: JointFrictionMassPosterior,
    true_kappa: float,
    true_mass: float,
    model: OutcomeModel,
    p_min: float = 0.80,
) -> Dict[str, float]:
    """Check reuse accuracy when transferring memories across target/other/push tasks."""
    reused, valid = [], []
    for ep in bank:
        if ep["kind"] == "push":
            p_true = 0.95
            q_est = 0.95
        elif ep["kind"] == "other_grasp":
            # Other object keeps its own mass; affected ONLY by kappa!
            p_true = float(model.predict_prob(ep["m_nom"], ep["mu"], ep["F"], true_kappa))
            p_k = np.asarray(expit(((2.0 * post.k_grid * ep["mu"] * ep["F"]) / (ep["m_nom"] * GRAVITY) - model.eta) / model.tau))
            w_k = post.marginal_kappa()
            cdf = np.cumsum(w_k[np.argsort(p_k)])
            q_est = float(np.sort(p_k)[min(len(p_k) - 1, int(np.searchsorted(cdf, 0.10)))])
        else:
            # Target object affected by BOTH kappa and changed target mass m!
            p_true = float(model.predict_prob(true_mass, ep["mu"], ep["F"], true_kappa))
            p_grid = post._grasp_prob_grid(ep["mu"], ep["F"], ref_mass=None).ravel()
            w = post.probs.ravel()
            order = np.argsort(p_grid)
            cdf = np.cumsum(w[order])
            q_est = float(p_grid[order[min(len(p_grid) - 1, int(np.searchsorted(cdf, 0.10)))]])
        reused.append(q_est >= p_min)
        valid.append(p_true >= p_min)

    reused_a = np.array(reused, dtype=bool)
    valid_a = np.array(valid, dtype=bool)
    n_r = int(reused_a.sum())
    n_v = int(valid_a.sum())
    unsafe = (int((reused_a & (~valid_a)).sum()) / n_r * 100.0) if n_r > 0 else 0.0
    finval = (int(((~reused_a) & valid_a).sum()) / n_v * 100.0) if n_v > 0 else 0.0
    acc = float((reused_a == valid_a).mean() * 100.0)
    return {"mem_acc_pct": acc, "unsafe_pct": unsafe, "finval_pct": finval, "reused": float(n_r)}


def run_disambiguation_demo(model: OutcomeModel) -> List[Tuple[str, np.ndarray]]:
    """Generate clean 3-panel posterior progression for (kappa=0.50, m=0.90 kg)."""
    post = JointFrictionMassPosterior(model, nominal_mass=NOMINAL_MASS)
    snaps: List[Tuple[str, np.ndarray]] = []
    # 1. Ambiguous target grasp slip at F=9.0 N
    post.update_grasp(TARGET_MU, 9.0, outcome_y=0, ref_mass=None, label="target_grasp")
    snaps.append(("1. After Target Slip (F=9 N)\nAmbiguous ridge: wear vs. mass", post.probs.copy()))
    # 2. Gentle wrist-force lift probe measures ~0.90 kg
    post.update_wrist_lift(0.90 * GRAVITY + 0.10, sigma_w=WRIST_NOISE_N)
    snaps.append(("2. After Wrist-Lift Probe\nMass locked: E[m] = 0.91 kg", post.probs.copy()))
    # 3. Reference-object grasp probes reveal worn pads
    post.update_grasp(REF_MU, 5.5, outcome_y=0, ref_mass=REF_MASS, label="ref_grasp")
    post.update_grasp(REF_MU, 9.5, outcome_y=1, ref_mass=REF_MASS, label="ref_grasp")
    snaps.append((f"3. After Ref-Object Probes\nE[κ]={post.mean_kappa():.2f}, E[m]={post.mean_mass():.2f} (SIMULT.)", post.probs.copy()))
    return snaps


def plot_disambiguation(post_ref: JointFrictionMassPosterior, snaps: List[Tuple[str, np.ndarray]], out_path: str) -> None:
    navy, coral = "#123B5D", "#C94A38"
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.2), dpi=180)
    fig.patch.set_facecolor("white")
    extent = [post_ref.m_grid[0], post_ref.m_grid[-1], post_ref.k_grid[0], post_ref.k_grid[-1]]

    for ax, (title, pmat) in zip(axes, snaps):
        im = ax.imshow(pmat, origin="lower", aspect="auto", extent=extent, cmap="YlGnBu")
        ax.scatter([0.90], [0.50], marker="*", s=160, color=coral, edgecolors="white", lw=0.9, zorder=5, label="True (m=0.90, κ=0.50)")
        ax.scatter([0.45], [1.00], marker="o", s=55, color="#64748B", edgecolors="white", lw=0.8, zorder=4, label="Nominal (0.45, 1.00)")
        ax.set_xlabel("Object mass m (kg)")
        ax.set_ylabel("Gripper wear factor κ")
        ax.set_title(title, fontweight="bold", color=navy, fontsize=9.8)
        if ax is axes[0]:
            ax.legend(loc="lower left", fontsize=7.0, frameon=True)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        "CAMEO-R Stage 2 — Joint 2D Posterior Disambiguation of Simultaneous (κ, m) Change",
        fontsize=12.6, fontweight="bold", color=navy, y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_benchmark(summary: Dict[str, Dict[str, Dict[str, float]]], out_path: str) -> None:
    navy, teal, coral, orange = "#123B5D", "#1E7F8C", "#C94A38", "#D97706"
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13.2, 8.6), dpi=180)
    fig.patch.set_facecolor("white")

    reg_list = list(REGIMES.keys())
    reg_labels = ["Healthy\n(1.0, 0.45)", "Wear Only\n(0.5, 0.45)", "Mass Only\n(1.0, 0.90)", "Simultaneous\n(0.5, 0.90)"]
    colors = [coral, orange, navy]

    # Panel A: Cause-ID accuracy per regime (with 95% Wilson CIs)
    x = np.arange(len(reg_list))
    w = 0.25
    for si, (strat, col) in enumerate(zip(STRATEGIES, colors)):
        vals = [summary[strat][r]["cause_acc_pct"] for r in reg_list]
        lo = [vals[i] - summary[strat][reg_list[i]]["cause_ci_low"] for i in range(len(reg_list))]
        hi = [summary[strat][reg_list[i]]["cause_ci_high"] - vals[i] for i in range(len(reg_list))]
        ax1.bar(x + (si - 1) * w, vals, width=w, color=col, label=strat, yerr=[lo, hi], capsize=2.5, error_kw=dict(lw=1.0))
    ax1.set_xticks(x); ax1.set_xticklabels(reg_labels, fontsize=8.5)
    ax1.set_ylim(0, 115); ax1.set_ylabel("Cause-ID accuracy (%)")
    ax1.set_title("A. Cause-ID Accuracy by Regime (95% Wilson CI)", fontweight="bold", color=navy)
    ax1.grid(axis="y", linestyle=":", alpha=0.45); ax1.legend(fontsize=7.6, frameon=True)

    # Panel B: Overall Cause-ID vs Memory Decision Accuracy
    xs = np.arange(len(STRATEGIES))
    wb = 0.34
    cid_all = [summary[s]["ALL"]["cause_acc_pct"] for s in STRATEGIES]
    mem_all = [summary[s]["ALL"]["mem_acc_pct"] for s in STRATEGIES]
    ax2.bar(xs - wb/2, cid_all, width=wb, color=navy, label="Cause-ID accuracy (%)")
    ax2.bar(xs + wb/2, mem_all, width=wb, color=teal, label="Memory decision accuracy (%)")
    for xi, cv, mv in zip(xs, cid_all, mem_all):
        ax2.text(xi - wb/2, cv + 1.5, f"{cv:.1f}%", ha="center", fontsize=8.0, fontweight="bold")
        ax2.text(xi + wb/2, mv + 1.5, f"{mv:.1f}%", ha="center", fontsize=8.0, fontweight="bold")
    ax2.set_xticks(xs); ax2.set_xticklabels(STRATEGIES, fontsize=8.5)
    ax2.set_ylim(0, 114); ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("B. Overall Diagnosis & Selective Reuse (n=100 eps)", fontweight="bold", color=navy)
    ax2.grid(axis="y", linestyle=":", alpha=0.45); ax2.legend(fontsize=7.8, frameon=True)

    # Panel C: Parameter Estimation MAE (kappa & mass)
    k_mae = [summary[s]["ALL"]["mae_kappa"] for s in STRATEGIES]
    m_mae = [summary[s]["ALL"]["mae_mass"] for s in STRATEGIES]
    ax3.bar(xs - wb/2, k_mae, width=wb, color="#3B82F6", label="MAE(κ) [dimensionless]")
    ax3.bar(xs + wb/2, m_mae, width=wb, color=teal, label="MAE(m) [kg]")
    for xi, kv, mv in zip(xs, k_mae, m_mae):
        ax3.text(xi - wb/2, kv + 0.008, f"{kv:.3f}", ha="center", fontsize=8.0, fontweight="bold")
        ax3.text(xi + wb/2, mv + 0.008, f"{mv:.3f}", ha="center", fontsize=8.0, fontweight="bold")
    ax3.set_xticks(xs); ax3.set_xticklabels(STRATEGIES, fontsize=8.5)
    ax3.set_ylim(0, max(max(k_mae), max(m_mae)) * 1.32); ax3.set_ylabel("Mean absolute error")
    ax3.set_title("C. Joint Parameter Estimation Error (lower is better)", fontweight="bold", color=navy)
    ax3.grid(axis="y", linestyle=":", alpha=0.45); ax3.legend(fontsize=7.8, frameon=True)

    # Panel D: Unsafe Reuse & False Invalidation
    uns = [summary[s]["ALL"]["unsafe_pct"] for s in STRATEGIES]
    finv = [summary[s]["ALL"]["finval_pct"] for s in STRATEGIES]
    ax4.bar(xs - wb/2, uns, width=wb, color=coral, label="Unsafe reuse (%)")
    ax4.bar(xs + wb/2, finv, width=wb, color=orange, label="False invalidation (%)")
    for xi, uv, fv in zip(xs, uns, finv):
        ax4.text(xi - wb/2, uv + 0.5, f"{uv:.1f}%", ha="center", fontsize=8.0, fontweight="bold")
        ax4.text(xi + wb/2, fv + 0.5, f"{fv:.1f}%", ha="center", fontsize=8.0, fontweight="bold")
    ax4.set_xticks(xs); ax4.set_xticklabels(STRATEGIES, fontsize=8.5)
    ax4.set_ylim(0, max(16, max(uns + finv) * 1.32)); ax4.set_ylabel("Error rate (%)")
    ax4.set_title("D. Downstream Memory Safety & Retention (B = 5 probes)", fontweight="bold", color=navy)
    ax4.grid(axis="y", linestyle=":", alpha=0.45); ax4.legend(fontsize=7.8, frameon=True)

    fig.suptitle(
        "CAMEO-R Stage 2 (Phase 5) — Joint (κ, m) Cause Identification Benchmark",
        fontsize=13.2, fontweight="bold", color=navy, y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    model = load_calibrated_outcome_model()
    probe_pool = build_stage2_probe_pool(TARGET_MU, REF_MASS, REF_MU, WRIST_NOISE_N)
    target_only_pool = [u for u in probe_pool if u.probe_type == "target_grasp"]
    seeds = list(range(6000, 6025))  # 25 held-out seeds per regime -> 100 episodes/strategy

    bank_rng = np.random.default_rng(2027)
    bank = build_stage2_memory_bank(bank_rng, n_mem=80)

    raw_ep: Dict[str, List[Dict[str, Any]]] = {s: [] for s in STRATEGIES}

    for rname, (true_k, true_m) in REGIMES.items():
        for s in seeds:
            for strat in STRATEGIES:
                rng = np.random.default_rng(s * 131 + hash(rname) % 997)
                post = JointFrictionMassPosterior(model, nominal_mass=NOMINAL_MASS)
                chosen_probes: List[str] = []

                if strat == "Passive Grasp Only":
                    for _ in range(PROBE_BUDGET):
                        u = target_only_pool[int(rng.integers(0, len(target_only_pool)))]
                        execute_probe_sim(u, true_k, true_m, model, post, rng)
                        chosen_probes.append(u.probe_id)
                elif strat == "Random Safe Probes":
                    for _ in range(PROBE_BUDGET):
                        u = probe_pool[int(rng.integers(0, len(probe_pool)))]
                        execute_probe_sim(u, true_k, true_m, model, post, rng)
                        chosen_probes.append(u.probe_id)
                else:
                    for _ in range(PROBE_BUDGET):
                        u, _, _ = post.select_best_probe(probe_pool)
                        execute_probe_sim(u, true_k, true_m, model, post, rng)
                        chosen_probes.append(u.probe_id)

                pred_regime = post.map_regime()
                mem_m = eval_memory_bank_decisions(bank, post, true_k, true_m, model)
                raw_ep[strat].append(
                    {
                        "seed": s,
                        "regime": rname,
                        "true_kappa": true_k,
                        "true_mass": true_m,
                        "pred_regime": pred_regime,
                        "correct": int(pred_regime == rname),
                        "est_kappa": post.mean_kappa(),
                        "est_mass": post.mean_mass(),
                        "mae_kappa": abs(post.mean_kappa() - true_k),
                        "mae_mass": abs(post.mean_mass() - true_m),
                        "probes": chosen_probes,
                        **mem_m,
                    }
                )

    summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for strat in STRATEGIES:
        summary[strat] = {}
        for key in list(REGIMES.keys()) + ["ALL"]:
            sub = raw_ep[strat] if key == "ALL" else [r for r in raw_ep[strat] if r["regime"] == key]
            n = len(sub)
            k_ok = sum(r["correct"] for r in sub)
            lo, hi = wilson_ci(k_ok, n)
            summary[strat][key] = {
                "n": n,
                "cause_acc_pct": k_ok / n * 100.0,
                "cause_ci_low": lo * 100.0,
                "cause_ci_high": hi * 100.0,
                "mae_kappa": float(np.mean([r["mae_kappa"] for r in sub])),
                "mae_mass": float(np.mean([r["mae_mass"] for r in sub])),
                "mem_acc_pct": float(np.mean([r["mem_acc_pct"] for r in sub])),
                "unsafe_pct": float(np.mean([r["unsafe_pct"] for r in sub])),
                "finval_pct": float(np.mean([r["finval_pct"] for r in sub])),
                "reused": float(np.mean([r["reused"] for r in sub])),
            }

    # Paired 95% CI: Active 2D EIG minus Passive Grasp Only (cause-ID accuracy)
    eig_ok = np.array([r["correct"] * 100.0 for r in raw_ep["Active 2D EIG"]])
    pas_ok = np.array([r["correct"] * 100.0 for r in raw_ep["Passive Grasp Only"]])
    rnd_ok = np.array([r["correct"] * 100.0 for r in raw_ep["Random Safe Probes"]])
    d_pas = paired_ci95(eig_ok - pas_ok)
    d_rnd = paired_ci95(eig_ok - rnd_ok)

    # Write CSV
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["strategy", "regime", "n", "cause_acc_pct", "cause_ci95", "mae_kappa", "mae_mass", "mem_acc_pct", "unsafe_pct", "finval_pct", "reused"],
        )
        w.writeheader()
        for strat in STRATEGIES:
            for key in list(REGIMES.keys()) + ["ALL"]:
                a = summary[strat][key]
                w.writerow(
                    {
                        "strategy": strat,
                        "regime": key,
                        "n": a["n"],
                        "cause_acc_pct": f"{a['cause_acc_pct']:.1f}",
                        "cause_ci95": f"[{a['cause_ci_low']:.1f}, {a['cause_ci_high']:.1f}]",
                        "mae_kappa": f"{a['mae_kappa']:.3f}",
                        "mae_mass": f"{a['mae_mass']:.3f}",
                        "mem_acc_pct": f"{a['mem_acc_pct']:.2f}",
                        "unsafe_pct": f"{a['unsafe_pct']:.2f}",
                        "finval_pct": f"{a['finval_pct']:.2f}",
                        "reused": f"{a['reused']:.1f}",
                    }
                )

    snaps = run_disambiguation_demo(model)
    plot_disambiguation(JointFrictionMassPosterior(model, nominal_mass=NOMINAL_MASS), snaps, FIG_DIS_PATH)
    plot_benchmark(summary, FIG_RES_PATH)

    gate_ok = bool(d_pas[1] > 0.0 and summary["Active 2D EIG"]["ALL"]["cause_acc_pct"] > 80.0)
    lines = [
        f"=== Phase 5 (Stage 2): Joint (kappa, m) Cause Identification (25 seeds x 4 regimes = 100 eps, B={PROBE_BUDGET}) ===",
        f"{'Strategy':<20} {'CauseID%':>9} {'MAE(k)':>8} {'MAE(m)':>8} {'MemAcc%':>8} {'Unsafe%':>8} {'FInval%':>8}",
        "-" * 75,
    ]
    for strat in STRATEGIES:
        a = summary[strat]["ALL"]
        lines.append(
            f"{strat:<20} {a['cause_acc_pct']:>8.1f}% {a['mae_kappa']:>8.3f} {a['mae_mass']:>8.3f} "
            f"{a['mem_acc_pct']:>7.2f}% {a['unsafe_pct']:>7.2f}% {a['finval_pct']:>7.2f}%"
        )
    lines += [
        "",
        "Paired 95% Student-t CI on Cause-ID Accuracy (n=100 episodes):",
        f"  Active 2D EIG - Passive Grasp Only : {d_pas[0]:+.1f}%  95% CI [{d_pas[1]:+.1f}, {d_pas[2]:+.1f}]",
        f"  Active 2D EIG - Random Safe Probes : {d_rnd[0]:+.1f}%  95% CI [{d_rnd[1]:+.1f}, {d_rnd[2]:+.1f}]",
        f"\nPhase 5 Gate: {'PASS' if gate_ok else 'FAIL'} — Active 2D EIG identifies which parameter changed significantly more often than passive observation.",
        f"Elapsed: {time.perf_counter() - t0:.1f}s",
        f"Saved CSV  : {CSV_PATH}",
        f"Saved plots: {FIG_RES_PATH}, {FIG_DIS_PATH}",
    ]

    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "gate_passed": gate_ok,
                "n_seeds_per_regime": len(seeds),
                "probe_budget": PROBE_BUDGET,
                "summary": summary,
                "paired_ci_eig_minus_passive": {"mean": d_pas[0], "ci95_low": d_pas[1], "ci95_high": d_pas[2]},
                "paired_ci_eig_minus_random": {"mean": d_rnd[0], "ci95_low": d_rnd[1], "ci95_high": d_rnd[2]},
                "results_figure": os.path.relpath(FIG_RES_PATH, PROJECT_ROOT),
                "disambiguation_figure": os.path.relpath(FIG_DIS_PATH, PROJECT_ROOT),
                "csv_file": os.path.relpath(CSV_PATH, PROJECT_ROOT),
            },
            f,
            indent=2,
        )

    text = "\n".join(lines) + "\n"
    print(text, end="")
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
