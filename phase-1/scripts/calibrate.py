"""Calibrate the Stage 1 causal outcome model (PDF Eqs. 4-5) on MuJoCo rollouts.

Exact formulation from the CAMEO-R proposal PDF:
    r(x, a, kappa) = (2 * kappa * mu * F) / (m * g),   g = 9.81 m/s^2
    M(x, a, kappa) = r(x, a, kappa) - eta
    p(x, a, kappa) = sigmoid(M(x, a, kappa) / tau)

Fits (eta, tau) by minimizing binary log-loss on a stratified 75% training
split using ``commanded_force`` (so tau captures unobservable 10% force noise,
3 mm XY grasp offset noise, and dynamic lift contact effects). Reports binned
calibration, ECE, Brier score, log-loss, and accuracy on the held-out 25%.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from envs.panda_env import GRAVITY


def load_rollouts(path: str) -> Dict[str, np.ndarray]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No rows found in {path}")
    keys = [
        "seed",
        "kappa",
        "object_mu",
        "object_mass",
        "commanded_force",
        "actual_force",
        "measured_pad_fn",
        "grasp_offset_x",
        "grasp_offset_y",
        "success",
        "lift_dz",
    ]
    return {k: np.array([float(r[k]) for r in rows], dtype=np.float64) for k in keys}


def stratified_split(
    y: np.ndarray, train_frac: float = 0.75, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_parts, test_parts = [], []
    for cls in (0.0, 1.0):
        idx = np.where(y == cls)[0].copy()
        rng.shuffle(idx)
        n_train = int(round(len(idx) * train_frac))
        train_parts.append(idx[:n_train])
        test_parts.append(idx[n_train:])
    return np.sort(np.concatenate(train_parts)), np.sort(np.concatenate(test_parts))


def log_loss(y: np.ndarray, p: np.ndarray, eps: float = 1e-12) -> float:
    p_clip = np.clip(p, eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))


def fit_logistic_eta_tau(
    r: np.ndarray, y: np.ndarray
) -> Tuple[float, float, Dict[str, float]]:
    """Minimize binary cross-entropy over (eta, log_tau) and estimate SEs."""

    def objective(params: np.ndarray) -> float:
        eta, log_tau = params
        tau = np.exp(log_tau)
        z = (r - eta) / tau
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    best_res = None
    for init in ([1.05, np.log(0.15)], [1.30, np.log(0.25)], [0.90, np.log(0.10)]):
        res = minimize(
            objective,
            x0=np.array(init, dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(0.1, 5.0), (np.log(1e-3), np.log(5.0))],
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    assert best_res is not None
    eta_hat = float(best_res.x[0])
    tau_hat = float(np.exp(best_res.x[1]))

    # Numerical Hessian of total NLL for asymptotic standard errors.
    eps = 1e-5

    def total_nll(et: np.ndarray) -> float:
        e, t = et
        z = (r - e) / max(t, 1e-6)
        return float(np.sum(np.logaddexp(0.0, z) - y * z))

    theta = np.array([eta_hat, tau_hat], dtype=np.float64)
    H = np.zeros((2, 2), dtype=np.float64)
    f0 = total_nll(theta)
    for i in range(2):
        ei = np.zeros(2)
        ei[i] = eps
        H[i, i] = (total_nll(theta + ei) - 2.0 * f0 + total_nll(theta - ei)) / eps**2
    e0, e1 = np.array([eps, 0.0]), np.array([0.0, eps])
    H[0, 1] = H[1, 0] = (
        total_nll(theta + e0 + e1)
        - total_nll(theta + e0 - e1)
        - total_nll(theta - e0 + e1)
        + total_nll(theta - e0 - e1)
    ) / (4.0 * eps**2)

    try:
        cov = np.linalg.inv(H)
        se_eta = float(np.sqrt(max(cov[0, 0], 0.0)))
        se_tau = float(np.sqrt(max(cov[1, 1], 0.0)))
    except np.linalg.LinAlgError:
        se_eta, se_tau = float("nan"), float("nan")

    info = {
        "train_log_loss": float(best_res.fun),
        "eta_se": se_eta,
        "tau_se": se_tau,
        "n_train": int(len(y)),
        "converged": bool(best_res.success),
    }
    return eta_hat, tau_hat, info


def wilson_ci(k: int, n: int, z: float = 1.95996) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) + z**2 / (4.0 * n)) / n) / denom
    return (max(0.0, float(center - half)), min(1.0, float(center + half)))


def compute_calibration_bins(
    y: np.ndarray, p: np.ndarray, n_bins: int = 5
) -> Tuple[List[Dict[str, Any]], float]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: List[Dict[str, Any]] = []
    ece = 0.0
    n_total = len(y)
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        count = int(mask.sum())
        if count > 0:
            mean_p = float(p[mask].mean())
            obs_rate = float(y[mask].mean())
            gap = abs(obs_rate - mean_p)
            ece += (count / n_total) * gap
            ci_lo, ci_hi = wilson_ci(int(y[mask].sum()), count)
        else:
            mean_p = obs_rate = gap = ci_lo = ci_hi = float("nan")
        bins.append(
            {
                "bin": f"[{lo:.1f}, {hi:.1f}]",
                "count": count,
                "mean_pred": mean_p,
                "obs_rate": obs_rate,
                "abs_gap": gap,
                "ci_low": ci_lo,
                "ci_high": ci_hi,
            }
        )
    return bins, float(ece)


def make_plot(
    r_test: np.ndarray,
    y_test: np.ndarray,
    bins: List[Dict[str, Any]],
    eta: float,
    tau: float,
    metrics: Dict[str, float],
    output_path: str,
) -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
        }
    )
    navy, teal, coral = "#123B5D", "#1E7F8C", "#C94A38"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.7), dpi=180)
    fig.patch.set_facecolor("white")

    # Panel A: Calibrated logistic curve vs friction ratio r
    r_grid = np.linspace(max(0.2, r_test.min() - 0.1), r_test.max() + 0.1, 300)
    ax1.plot(
        r_grid, expit((r_grid - eta) / tau), color=navy, lw=2.3, label="Calibrated sigmoid"
    )
    rng = np.random.default_rng(0)
    jitter = rng.uniform(-0.025, 0.025, size=len(y_test))
    ax1.scatter(
        r_test,
        np.clip(y_test + jitter, -0.04, 1.04),
        s=18,
        alpha=0.35,
        color=teal,
        edgecolors="none",
        label="Held-out trials (jittered)",
    )

    r_edges = np.unique(np.quantile(r_test, np.linspace(0.0, 1.0, 7)))
    bx, by, lo_err, hi_err = [], [], [], []
    for i in range(len(r_edges) - 1):
        lo, hi = r_edges[i], r_edges[i + 1]
        mask = (r_test >= lo) & (r_test < hi if i < len(r_edges) - 2 else r_test <= hi)
        if mask.sum() >= 3:
            k, n = int(y_test[mask].sum()), int(mask.sum())
            rate = k / n
            c_lo, c_hi = wilson_ci(k, n)
            bx.append(float(r_test[mask].mean()))
            by.append(rate)
            lo_err.append(rate - c_lo)
            hi_err.append(c_hi - rate)
    ax1.errorbar(
        bx,
        by,
        yerr=[lo_err, hi_err],
        fmt="o",
        color=coral,
        ecolor=coral,
        elinewidth=1.4,
        capsize=3,
        markersize=6,
        zorder=5,
        label="Binned rate (95% Wilson CI)",
    )
    ax1.axvline(eta, color=navy, ls="--", lw=1.0, alpha=0.6)
    ax1.text(
        0.04,
        0.86,
        f"η = {eta:.3f}\nτ = {tau:.3f}",
        transform=ax1.transAxes,
        fontsize=9,
        color=navy,
        bbox=dict(boxstyle="round,pad=0.3", fc="#F2F5F8", ec="#CBD5E1"),
    )
    ax1.set_xlabel(r"Friction ratio $r = 2\kappa\mu F / (mg)$")
    ax1.set_ylabel("Grasp success probability")
    ax1.set_title("A. Causal Outcome Curve (Held-Out Set)")
    ax1.set_ylim(-0.06, 1.06)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="lower right", fontsize=8.3, frameon=True)

    # Panel B: Reliability diagram
    ax2.plot([0, 1], [0, 1], "--", color="#64748B", lw=1.4, label="Perfect calibration")
    preds, obs_rates, lo_err, hi_err, counts = [], [], [], [], []
    for b in bins:
        if b["count"] > 0:
            preds.append(b["mean_pred"])
            obs_rates.append(b["obs_rate"])
            lo_err.append(b["obs_rate"] - b["ci_low"])
            hi_err.append(b["ci_high"] - b["obs_rate"])
            counts.append(b["count"])

    ax2.errorbar(
        preds,
        obs_rates,
        yerr=[lo_err, hi_err],
        fmt="s-",
        color=navy,
        ecolor=navy,
        elinewidth=1.5,
        capsize=4,
        markersize=6.5,
        lw=1.8,
        label="Held-out bins (95% Wilson CI)",
    )
    for px, oy, c in zip(preds, obs_rates, counts):
        dy_pts = 10 if oy < 0.85 else -14
        ax2.annotate(
            f"n={c}",
            (px, oy),
            xytext=(0, dy_pts),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color="#334155",
        )

    summary_text = (
        f"n_test = {int(metrics['n_test'])}\n"
        f"Log-loss = {metrics['test_log_loss']:.3f}\n"
        f"Accuracy = {metrics['test_accuracy']:.3f}\n"
        f"Brier = {metrics['test_brier']:.3f}\n"
        f"ECE (5-bin) = {metrics['ece_5bin']:.3f}"
    )
    ax2.text(
        0.04,
        0.95,
        summary_text,
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=8.7,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", fc="#F2F5F8", ec="#CBD5E1"),
    )
    ax2.set_xlabel("Mean predicted probability")
    ax2.set_ylabel("Observed success rate")
    ax2.set_title("B. Held-Out Reliability Diagram")
    ax2.set_xlim(-0.03, 1.03)
    ax2.set_ylim(-0.03, 1.05)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="lower right", fontsize=8.3, frameon=True)

    fig.suptitle(
        "CAMEO-R Stage 1 — MuJoCo Panda Grasp Outcome Calibration",
        fontsize=13,
        fontweight="bold",
        color=navy,
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    cfg_path = os.path.join(PROJECT_ROOT, "configs", "stage1.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    parser = argparse.ArgumentParser(description="Calibrate Stage 1 outcome model.")
    parser.add_argument(
        "--input",
        type=str,
        default=os.path.join(PROJECT_ROOT, "data", "rollouts_stage1.csv"),
    )
    parser.add_argument(
        "--fig-out",
        type=str,
        default=os.path.join(PROJECT_ROOT, "results", "stage1_calibration.png"),
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default=os.path.join(PROJECT_ROOT, "results", "stage1_calibration.json"),
    )
    parser.add_argument(
        "--log-out",
        type=str,
        default=os.path.join(PROJECT_ROOT, "results", "phase1_verification.txt"),
    )
    parser.add_argument("--train-frac", type=float, default=cfg["calibration"]["train_frac"])
    parser.add_argument("--split-seed", type=int, default=cfg["calibration"]["split_seed"])
    parser.add_argument(
        "--min-force",
        type=float,
        default=float(cfg["rollouts"]["force_range_n"][0]),
        help="Exclude gripper actuator deadzone trials below this commanded force (N).",
    )
    args = parser.parse_args()

    raw_data = load_rollouts(args.input)
    n_raw = len(raw_data["success"])
    keep_mask = raw_data["commanded_force"] >= args.min_force
    n_excluded = int((~keep_mask).sum())
    data = {k: v[keep_mask] for k, v in raw_data.items()}

    y = data["success"]
    r_cmd = (2.0 * data["kappa"] * data["object_mu"] * data["commanded_force"]) / (
        data["object_mass"] * GRAVITY
    )
    r_act = (2.0 * data["kappa"] * data["object_mu"] * data["actual_force"]) / (
        data["object_mass"] * GRAVITY
    )

    train_idx, test_idx = stratified_split(
        y, train_frac=args.train_frac, seed=args.split_seed
    )

    eta, tau, fit_info = fit_logistic_eta_tau(r_cmd[train_idx], y[train_idx])
    p_train = expit((r_cmd[train_idx] - eta) / tau)
    p_test = expit((r_cmd[test_idx] - eta) / tau)
    y_test = y[test_idx]

    base_rate = float(y[train_idx].mean())
    baseline_ll = log_loss(y_test, np.full_like(y_test, base_rate))
    test_ll = log_loss(y_test, p_test)
    test_acc = float(np.mean((p_test >= 0.5) == y_test))
    test_brier = float(np.mean((p_test - y_test) ** 2))
    bins_5, ece_5 = compute_calibration_bins(y_test, p_test, n_bins=5)
    _, ece_10 = compute_calibration_bins(y_test, p_test, n_bins=10)

    # 5-fold cross-validation check for split-independent parameter & calibration stability.
    cv_rng = np.random.default_rng(args.split_seed)
    cv_idx = np.arange(len(y))
    cv_rng.shuffle(cv_idx)
    cv_folds = np.array_split(cv_idx, 5)
    cv_etas, cv_taus, cv_lls, cv_accs, cv_briers = [], [], [], [], []
    oof_p = np.zeros_like(y)
    for k in range(5):
        te = cv_folds[k]
        tr = np.concatenate([cv_folds[j] for j in range(5) if j != k])
        e_k, t_k, _ = fit_logistic_eta_tau(r_cmd[tr], y[tr])
        pk = expit((r_cmd[te] - e_k) / t_k)
        oof_p[te] = pk
        cv_etas.append(e_k)
        cv_taus.append(t_k)
        cv_lls.append(log_loss(y[te], pk))
        cv_accs.append(float(np.mean((pk >= 0.5) == y[te])))
        cv_briers.append(float(np.mean((pk - y[te]) ** 2)))
    oof_bins_5, oof_ece_5 = compute_calibration_bins(y, oof_p, n_bins=5)

    # Diagnostic fit on realized actual_force (separates force noise from dynamics).
    eta_act, tau_act, _ = fit_logistic_eta_tau(r_act[train_idx], y[train_idx])
    p_test_act = expit((r_act[test_idx] - eta_act) / tau_act)
    test_ll_act = log_loss(y_test, p_test_act)
    test_acc_act = float(np.mean((p_test_act >= 0.5) == y_test))

    metrics = {
        "n_raw": int(n_raw),
        "n_excluded_deadzone": n_excluded,
        "min_force_filter_n": float(args.min_force),
        "n_total": int(len(y)),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "train_success_rate": base_rate,
        "test_success_rate": float(y_test.mean()),
        "train_log_loss": log_loss(y[train_idx], p_train),
        "test_log_loss": test_ll,
        "constant_baseline_log_loss": baseline_ll,
        "test_accuracy": test_acc,
        "test_brier": test_brier,
        "ece_5bin": ece_5,
        "ece_10bin": ece_10,
        "cv5_eta_mean": float(np.mean(cv_etas)),
        "cv5_eta_std": float(np.std(cv_etas)),
        "cv5_tau_mean": float(np.mean(cv_taus)),
        "cv5_tau_std": float(np.std(cv_taus)),
        "cv5_log_loss_mean": float(np.mean(cv_lls)),
        "cv5_log_loss_std": float(np.std(cv_lls)),
        "cv5_accuracy_mean": float(np.mean(cv_accs)),
        "cv5_brier_mean": float(np.mean(cv_briers)),
        "cv5_oof_ece_5bin": oof_ece_5,
        "diagnostic_actual_force_eta": eta_act,
        "diagnostic_actual_force_tau": tau_act,
        "diagnostic_actual_force_test_log_loss": test_ll_act,
        "diagnostic_actual_force_test_accuracy": test_acc_act,
    }

    x_cal = {
        "object_mass": [float(data["object_mass"].min()), float(data["object_mass"].max())],
        "object_mu": [float(data["object_mu"].min()), float(data["object_mu"].max())],
        "commanded_force": [
            float(data["commanded_force"].min()),
            float(data["commanded_force"].max()),
        ],
    }

    make_plot(r_cmd[test_idx], y_test, bins_5, eta, tau, metrics, args.fig_out)

    payload = {
        "model": "p(x, a, kappa) = sigmoid((2*kappa*mu*F/(m*g) - eta) / tau)",
        "force_variable": "commanded_force",
        "eta": eta,
        "tau": tau,
        "fit_info": fit_info,
        "metrics": metrics,
        "calibration_bins_5": bins_5,
        "cv5_oof_bins_5": oof_bins_5,
        "x_cal": x_cal,
        "split_seed": args.split_seed,
        "train_frac": args.train_frac,
        "rollout_file": os.path.relpath(args.input, PROJECT_ROOT),
        "figure_file": os.path.relpath(args.fig_out, PROJECT_ROOT),
    }
    os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    lines = [
        "=== Stage 1 Causal Outcome Model Calibration ===",
        f"Data: {len(y)} valid rollouts ({n_excluded} excluded < {args.min_force:.1f} N actuator deadzone from {n_raw} raw)",
        f"Split: train={len(train_idx)}, held-out={len(test_idx)} (stratified, seed={args.split_seed})",
        f"Fitted (commanded_force): eta = {eta:.4f} (SE {fit_info['eta_se']:.4f}), "
        f"tau = {tau:.4f} (SE {fit_info['tau_se']:.4f})",
        f"Train log-loss       : {metrics['train_log_loss']:.4f}",
        f"Held-out log-loss    : {test_ll:.4f} (constant baseline: {baseline_ll:.4f})",
        f"Held-out accuracy    : {test_acc:.4f} ({int(round(test_acc * len(y_test)))}/{len(y_test)})",
        f"Held-out Brier score : {test_brier:.4f}",
        f"Held-out ECE (5-bin) : {ece_5:.4f} | ECE (10-bin): {ece_10:.4f}",
        f"5-fold CV eta / tau  : {metrics['cv5_eta_mean']:.4f} +/- {metrics['cv5_eta_std']:.4f} / "
        f"{metrics['cv5_tau_mean']:.4f} +/- {metrics['cv5_tau_std']:.4f}",
        f"5-fold CV log-loss   : {metrics['cv5_log_loss_mean']:.4f} +/- {metrics['cv5_log_loss_std']:.4f} | "
        f"acc = {metrics['cv5_accuracy_mean']:.4f} | Brier = {metrics['cv5_brier_mean']:.4f} | "
        f"OOF ECE (5-bin) = {oof_ece_5:.4f}",
        f"Diagnostic (actual_force): eta = {eta_act:.4f}, tau = {tau_act:.4f}, "
        f"log-loss = {test_ll_act:.4f}, acc = {test_acc_act:.4f}",
        "",
        "Held-Out 25% Calibration Bin Table (5 equal-width probability bins):",
        f"{'Bin':<12} {'N':>4} {'Mean Pred':>10} {'Obs Rate':>10} {'|Diff|':>8} {'95% Wilson CI':>16}",
        "-" * 64,
    ]
    for b in bins_5:
        if b["count"] > 0:
            lines.append(
                f"{b['bin']:<12} {b['count']:>4d} {b['mean_pred']:>10.3f} "
                f"{b['obs_rate']:>10.3f} {b['abs_gap']:>8.3f} "
                f"[{b['ci_low']:.3f}, {b['ci_high']:.3f}]"
            )
        else:
            lines.append(f"{b['bin']:<12} {0:>4d} {'--':>10} {'--':>10} {'--':>8} {'--':>16}")
    lines += [
        "",
        "5-Fold Out-of-Fold Calibration Bin Table (all valid rollouts):",
        f"{'Bin':<12} {'N':>4} {'Mean Pred':>10} {'Obs Rate':>10} {'|Diff|':>8} {'95% Wilson CI':>16}",
        "-" * 64,
    ]
    for b in oof_bins_5:
        if b["count"] > 0:
            lines.append(
                f"{b['bin']:<12} {b['count']:>4d} {b['mean_pred']:>10.3f} "
                f"{b['obs_rate']:>10.3f} {b['abs_gap']:>8.3f} "
                f"[{b['ci_low']:.3f}, {b['ci_high']:.3f}]"
            )
        else:
            lines.append(f"{b['bin']:<12} {0:>4d} {'--':>10} {'--':>10} {'--':>8} {'--':>16}")
    lines.append("")
    lines.append(f"Saved figure: {args.fig_out}")
    lines.append(f"Saved JSON  : {args.json_out}")

    output_text = "\n".join(lines) + "\n"
    print(output_text, end="")
    with open(args.log_out, "w", encoding="utf-8") as f:
        f.write(output_text)


if __name__ == "__main__":
    main()
