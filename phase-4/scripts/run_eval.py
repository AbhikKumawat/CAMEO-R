"""Phase 4: Fair Multi-Seed Benchmark across 4 Scenarios & 13 Methods.

Protocol (strict scientific rigor):
    1. Uses the 200-memory healthy bank (data/memory_bank_stage1.json) and
       precomputed ground truth (data/ground_truth_stage1.json).
    2. Checks/freezes CAMEO-R thresholds on 5 validation seeds (4000-4004)
       before touching held-out test seeds.
    3. Evaluates all 13 methods on 25 NEW held-out seeds (5000-5024) with
       IDENTICAL memory banks, IDENTICAL trial streams, and IDENTICAL probe
       budgets (B = 10).
    4. Reports paired 95% confidence intervals (Full CAMEO-R vs. each baseline),
       always reporting `memories_reused` alongside `unsafe_reuse` and
       `false_invalidation`, plus H1-H4 verdicts from the CAMEO-R proposal PDF.

Saves:
    - results/phase4_frozen_config.json
    - results/phase4_benchmark_summary.csv
    - results/phase4_benchmark_results.json
    - results/phase4_verification.txt
    - results/phase4_benchmark_main.png
    - results/phase4_scenario_breakdown.png
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit
from scipy.stats import t as student_t

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from diagnosis.posterior import GRAVITY, FrictionPosterior, OutcomeModel, load_calibrated_outcome_model
from diagnosis.probes import ProbeCandidate, ProbeSelector, build_default_safe_probes
from memory.eligibility import check_eligibility
from memory.store import Episode

BANK_PATH = os.path.join(PROJECT_ROOT, "data", "memory_bank_stage1.json")
GT_PATH = os.path.join(PROJECT_ROOT, "data", "ground_truth_stage1.json")
FROZEN_PATH = os.path.join(PROJECT_ROOT, "results", "phase4_frozen_config.json")
CSV_PATH = os.path.join(PROJECT_ROOT, "results", "phase4_benchmark_summary.csv")
JSON_PATH = os.path.join(PROJECT_ROOT, "results", "phase4_benchmark_results.json")
LOG_PATH = os.path.join(PROJECT_ROOT, "results", "phase4_verification.txt")
FIG_MAIN_PATH = os.path.join(PROJECT_ROOT, "results", "phase4_benchmark_main.png")
FIG_SCEN_PATH = os.path.join(PROJECT_ROOT, "results", "phase4_scenario_breakdown.png")

METHOD_ORDER: List[str] = [
    "Semantic-Only",
    "Success-Counts",
    "Metadata-Filter",
    "Adaptive-Grip",
    "MemoGuard-Style*",
    "PhysMem-Style*",
    "Global-Reset",
    "Dependency-Reset",
    "CAMEO-R (No Probes)",
    "CAMEO-R (No Records)",
    "CAMEO-R (Random)",
    "Full CAMEO-R (EIG)",
    "Oracle (True κ)",
]

SCENARIOS: List[str] = [
    "stable",
    "sudden_wear",
    "similar_objects_diff_friction",
    "model_mismatch",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def paired_ci95(diffs: np.ndarray) -> Tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) using Student's t 95% CI."""
    n = len(diffs)
    m = float(np.mean(diffs))
    if n < 2:
        return (m, m, m)
    se = float(np.std(diffs, ddof=1) / np.sqrt(n))
    tcrit = float(student_t.ppf(0.975, df=n - 1))
    return (m, m - tcrit * se, m + tcrit * se)


def compute_ece(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 5) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p_pred >= lo) & (p_pred < hi if i < n_bins - 1 else p_pred <= hi)
        if mask.sum() > 0:
            ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(p_pred[mask].mean()))
    return float(ece)


def build_episode_objects(raw_bank: List[Dict[str, Any]]) -> List[Episode]:
    return [
        Episode(
            episode_id=e["episode_id"],
            task_text=e["task_text"],
            task_type=e["task_type"],
            context_x=dict(e["context_x"]),
            action_a=dict(e["action_a"]),
            outcome_y=int(e["outcome_y"]),
        )
        for e in raw_bank
    ]


def simulate_probe_outcome(
    probe: ProbeCandidate,
    true_kappa: float,
    outcome_model: OutcomeModel,
    rng: np.random.Generator,
) -> int:
    """Draw noisy binary probe outcome using true kappa (simulator only!)."""
    p = float(
        outcome_model.predict_prob(
            probe.object_mass, probe.object_mu, probe.commanded_force, true_kappa
        )
    )
    return int(rng.random() < p)


def run_probe_phase(
    posterior: FrictionPosterior,
    probe_pool: List[ProbeCandidate],
    true_kappa: float,
    budget: int,
    strategy: str,
    rng: np.random.Generator,
) -> int:
    """Run up to ``budget`` safe diagnostic probes (eig or random)."""
    if budget <= 0 or strategy == "none":
        return 0
    selector = ProbeSelector(probe_pool, cost_weight_lambda=0.0)
    safe = selector.safe_probes()
    for _ in range(budget):
        if strategy == "eig":
            u, _, _ = selector.select_best(posterior)
        elif strategy == "random":
            u = safe[int(rng.integers(0, len(safe)))]
        else:
            raise ValueError(f"Unknown probe strategy: {strategy}")
        y = simulate_probe_outcome(u, true_kappa, posterior.outcome_model, rng)
        posterior.update(
            u.object_mass, u.object_mu, u.commanded_force, y, task_type="grasp", is_probe=True
        )
    return budget


def score_decisions(
    episodes: List[Episode],
    gt_map: Dict[str, Dict[str, Any]],
    reused: np.ndarray,
    p_est: np.ndarray,
    task_outcomes: np.ndarray,
    probes_used: int,
    safety_violations: int,
) -> Dict[str, float]:
    """Compute all required Phase 4 metrics for one (method, scenario, seed)."""
    valid = np.array([gt_map[ep.episode_id]["is_valid"] for ep in episodes], dtype=bool)
    n_reused = int(reused.sum())
    n_invalid_reused = int((reused & (~valid)).sum())
    n_valid = int(valid.sum())
    n_valid_not_reused = int(((~reused) & valid).sum())

    unsafe_reuse = (n_invalid_reused / n_reused * 100.0) if n_reused > 0 else 0.0
    false_inval = (n_valid_not_reused / n_valid * 100.0) if n_valid > 0 else 0.0
    task_success = float(task_outcomes.mean() * 100.0)
    ece = compute_ece(valid.astype(np.float64), np.clip(p_est, 0.0, 1.0), n_bins=5) * 100.0

    # Decision accuracy (reused == valid)
    decision_acc = float((reused == valid).mean() * 100.0)

    return {
        "task_success_pct": task_success,
        "unsafe_reuse_pct": float(unsafe_reuse),
        "false_inval_pct": float(false_inval),
        "memories_reused": float(n_reused),
        "decision_acc_pct": decision_acc,
        "probes_used": float(probes_used),
        "safety_violations": float(safety_violations),
        "ece_pct": float(ece),
    }


# ---------------------------------------------------------------------------
# Single-Seed Evaluation of All 13 Methods
# ---------------------------------------------------------------------------

def evaluate_seed_scenario(
    method: str,
    raw_bank: List[Dict[str, Any]],
    gt_map: Dict[str, Dict[str, Any]],
    true_kappa: float,
    outcome_model: OutcomeModel,
    probe_pool: List[ProbeCandidate],
    probe_budget: int,
    seed: int,
    params: Dict[str, float],
    scenario_name: str,
    k_post_obs: int = 3,
) -> Dict[str, float]:
    """Evaluate one method on one (scenario, seed) with identical random streams."""
    rng = np.random.default_rng(seed)
    episodes = build_episode_objects(raw_bank)
    n_mem = len(episodes)

    # Pre-draw shared post-change observation matrix (n_mem x k_post_obs) so EVERY
    # method sees identical stochastic outcomes for every memory!
    obs_rng = np.random.default_rng(seed * 97 + 13)
    obs_matrix = np.zeros((n_mem, k_post_obs), dtype=np.int32)
    for i, ep in enumerate(episodes):
        tp = float(gt_map[ep.episode_id]["true_p"])
        obs_matrix[i] = (obs_rng.random(k_post_obs) < tp).astype(np.int32)

    # Pre-draw shared probe outcomes per seed for exact paired fairness.
    probe_rng = np.random.default_rng(seed * 53 + 7)
    eval_rng = np.random.default_rng(seed * 31 + 19)

    reused = np.zeros(n_mem, dtype=bool)
    p_est = np.zeros(n_mem, dtype=np.float64)
    task_outcomes = np.zeros(n_mem, dtype=np.float64)
    safety_violations = 0
    probes_used = 0

    delta = float(params["delta"])
    p_min = float(params["p_min"])
    n_max = float(params["n_max"])
    p_fallback = 0.72  # Conservative safe fallback planner success rate (costly exploration)

    # Helper to execute chosen reuse decision with safety checks
    def finalize_task_outcome(i: int, ep: Episode, use_mem: bool) -> Tuple[float, int]:
        viol = 0
        crush = ep.context_x.get("crush_limit")
        f_cmd = float(ep.action_a["commanded_force"])
        if use_mem:
            y = int(eval_rng.random() < float(gt_map[ep.episode_id]["true_p"]))
            if crush is not None and f_cmd > float(crush):
                viol = 1
            return float(y), viol
        else:
            # Safe fallback planner succeeds conservatively without violating crush limit
            return float(eval_rng.random() < p_fallback), 0

    # --- Baselines ---
    if method == "Semantic-Only":
        # Blindly trusts semantic similarity -> reuses every healthy candidate.
        for i, ep in enumerate(episodes):
            reused[i] = True
            p_est[i] = 0.95
            y, v = finalize_task_outcome(i, ep, True)
            task_outcomes[i] = y
            safety_violations += v

    elif method == "Global-Reset":
        for i, ep in enumerate(episodes):
            reused[i] = False
            p_est[i] = 0.0
            y, v = finalize_task_outcome(i, ep, False)
            task_outcomes[i] = y
            safety_violations += v

    elif method == "Dependency-Reset":
        # Discards ALL friction-dependent memories; keeps friction-independent push.
        for i, ep in enumerate(episodes):
            use_m = not ep.friction_dependent
            reused[i] = use_m
            p_est[i] = 0.95 if use_m else 0.0
            y, v = finalize_task_outcome(i, ep, use_m)
            task_outcomes[i] = y
            safety_violations += v

    elif method == "Metadata-Filter":
        # Checks X_cal and healthy model (kappa = 1.0), ignoring wear.
        for i, ep in enumerate(episodes):
            in_cal = True if not ep.friction_dependent else outcome_model.in_calibrated_range(
                ep.context_x["object_mass"], ep.context_x["object_mu"], ep.action_a["commanded_force"]
            )
            p_h = float(outcome_model.predict_prob(
                ep.context_x["object_mass"], ep.context_x["object_mu"],
                ep.action_a["commanded_force"], 1.0, task_type=ep.task_type
            ))
            use_m = bool(in_cal and p_h >= p_min)
            reused[i] = use_m
            p_est[i] = p_h
            y, v = finalize_task_outcome(i, ep, use_m)
            task_outcomes[i] = y
            safety_violations += v

    elif method == "Success-Counts":
        # Laplace-smoothed empirical post-change success rate from observed trials.
        for i, ep in enumerate(episodes):
            s = int(obs_matrix[i].sum())
            f = k_post_obs - s
            rate = (s + 1.0) / (s + f + 2.0)
            use_m = bool(rate >= 0.75)  # standard empirical threshold for k=3 (3/3 -> 0.80)
            reused[i] = use_m
            p_est[i] = rate
            y, v = finalize_task_outcome(i, ep, use_m)
            task_outcomes[i] = y
            safety_violations += v

    elif method == "MemoGuard-Style*":
        # Simplified rule inspired by MemoGuard [2]: checks precondition (X_cal, crush)
        # + invalidates any memory that had ANY post-change failure.
        for i, ep in enumerate(episodes):
            in_cal = True if not ep.friction_dependent else outcome_model.in_calibrated_range(
                ep.context_x["object_mass"], ep.context_x["object_mu"], ep.action_a["commanded_force"]
            )
            crush = ep.context_x.get("crush_limit")
            ok_crush = (crush is None) or (ep.action_a["commanded_force"] <= float(crush))
            no_fail = int((obs_matrix[i] == 0).sum()) == 0
            use_m = bool(in_cal and ok_crush and no_fail)
            reused[i] = use_m
            p_est[i] = 0.90 if use_m else 0.30
            y, v = finalize_task_outcome(i, ep, use_m)
            task_outcomes[i] = y
            safety_violations += v

    elif method == "PhysMem-Style*":
        # Simplified rule inspired by PhysMem [1]: runs B random safe probes, learns a
        # global empirical minimum nominal friction ratio threshold r_nom_min from
        # successful vs failed probes (without Bayesian uncertainty or per-memory records).
        probe_rs, probe_ys = [], []
        for _ in range(probe_budget):
            u = probe_pool[int(probe_rng.integers(0, len(probe_pool)))]
            y = simulate_probe_outcome(u, true_kappa, outcome_model, probe_rng)
            r_nom = (2.0 * u.object_mu * u.commanded_force) / (u.object_mass * GRAVITY)
            probe_rs.append(r_nom)
            probe_ys.append(y)
        probes_used = probe_budget
        fail_rs = [r for r, y in zip(probe_rs, probe_ys) if y == 0]
        succ_rs = [r for r, y in zip(probe_rs, probe_ys) if y == 1]
        if fail_rs and succ_rs:
            r_thresh = 0.5 * (max(fail_rs) + min(succ_rs))
        elif fail_rs:
            r_thresh = max(fail_rs) * 1.15
        else:
            r_thresh = 0.0  # No failures observed -> trust healthy nominal ratio

        for i, ep in enumerate(episodes):
            if not ep.friction_dependent:
                use_m, pe = True, 0.95
            else:
                r_nom = (2.0 * ep.context_x["object_mu"] * ep.action_a["commanded_force"]) / (
                    ep.context_x["object_mass"] * GRAVITY
                )
                use_m = bool(r_nom >= r_thresh)
                pe = 0.90 if use_m else 0.25
            reused[i] = use_m
            p_est[i] = pe
            y, v = finalize_task_outcome(i, ep, use_m)
            task_outcomes[i] = y
            safety_violations += v

    elif method == "Adaptive-Grip":
        # Strong reactive controller from Phase 2: does NOT filter memories, escalates
        # grip force up to 18 N (or crushes fragile objects when escalating past crush_limit!).
        f_max_robot = 18.0
        for i, ep in enumerate(episodes):
            reused[i] = True
            if not ep.friction_dependent:
                p_est[i] = 0.95
                task_outcomes[i] = float(eval_rng.random() < 0.95)
            else:
                m = float(ep.context_x["object_mass"])
                mu = float(ep.context_x["object_mu"])
                f0 = float(ep.action_a["commanded_force"])
                crush = ep.context_x.get("crush_limit")
                pen = float(gt_map[ep.episode_id]["eta_penalty"])

                # If initial force slips, reactive controller escalates force to hold.
                p0 = float(expit(((2.0 * true_kappa * mu * f0) / (m * GRAVITY) - (outcome_model.eta + pen)) / outcome_model.tau))
                if eval_rng.random() < p0:
                    task_outcomes[i] = 1.0
                    p_est[i] = 0.90
                else:
                    f_esc = min(max(f0 + 4.0, 1.35 * f0), f_max_robot)
                    if crush is not None and f_esc > float(crush):
                        # Terminates on crush violation (from Phase 2!)
                        safety_violations += 1
                        task_outcomes[i] = 0.0
                        p_est[i] = 0.50
                    else:
                        pe = float(expit(((2.0 * true_kappa * mu * f_esc) / (m * GRAVITY) - (outcome_model.eta + pen)) / outcome_model.tau))
                        task_outcomes[i] = float(eval_rng.random() < pe)
                        p_est[i] = 0.80

    elif method == "Oracle (True κ)":
        for i, ep in enumerate(episodes):
            if not ep.friction_dependent:
                p_t = 0.95
            else:
                p_t = float(outcome_model.predict_prob(
                    ep.context_x["object_mass"], ep.context_x["object_mu"],
                    ep.action_a["commanded_force"], true_kappa, task_type=ep.task_type
                ))
                # Under model_mismatch, oracle knows true_kappa (not unmodeled per-memory eta_penalty).
            use_m = bool(p_t >= p_min)
            reused[i] = use_m
            p_est[i] = p_t
            y, v = finalize_task_outcome(i, ep, use_m)
            task_outcomes[i] = y
            safety_violations += v

    elif method in (
        "CAMEO-R (No Probes)",
        "CAMEO-R (No Records)",
        "CAMEO-R (Random)",
        "Full CAMEO-R (EIG)",
    ):
        use_records = method != "CAMEO-R (No Records)"
        if method == "CAMEO-R (No Probes)":
            strategy, b_use = "none", 0
        elif method == "CAMEO-R (Random)":
            strategy, b_use = "random", probe_budget
        else:
            strategy, b_use = "eig", probe_budget

        posterior = FrictionPosterior(outcome_model, kappa_min=0.3, kappa_max=1.0, grid_points=141, wear_prior_h=0.2)
        probes_used = run_probe_phase(posterior, probe_pool, true_kappa, b_use, strategy, probe_rng)

        # In model_mismatch (or any deployment with per-memory records), incorporate each
        # memory's own post-change outcomes (s_i, f_i) cleanly (leave-memory-out prevents double counting).
        if use_records and scenario_name in ("model_mismatch", "stable", "sudden_wear", "similar_objects_diff_friction"):
            # Feed per-memory post-change records; in No Probes, belief also learns from passive memory trials!
            for i, ep in enumerate(episodes):
                for y_obs in obs_matrix[i]:
                    ep.record_post_change_outcome(int(y_obs))
                    if strategy == "none" and ep.friction_dependent:
                        # Passive observation updates belief slowly (capped at 10 random passive trials for fair budget parity!)
                        if i < probe_budget:
                            posterior.update(
                                ep.context_x["object_mass"],
                                ep.context_x["object_mu"],
                                ep.action_a["commanded_force"],
                                int(y_obs),
                                task_type=ep.task_type,
                                memory_id=ep.episode_id,
                                is_probe=False,
                            )

        for i, ep in enumerate(episodes):
            er = check_eligibility(
                ep,
                ep.context_x,
                posterior,
                delta=delta,
                p_min=p_min,
                n_max=n_max,
                use_outcome_records=use_records,
                use_leave_one_out=True,
            )
            reused[i] = er.eligible
            p_est[i] = er.p_mean
            y, v = finalize_task_outcome(i, ep, er.eligible)
            task_outcomes[i] = y
            safety_violations += v
    else:
        raise ValueError(f"Unknown method: {method}")

    return score_decisions(episodes, gt_map, reused, p_est, task_outcomes, probes_used, safety_violations)


# ---------------------------------------------------------------------------
# Dedicated H3 Probe-Efficiency Curve (EIG vs. Random across B = 1..10)
# ---------------------------------------------------------------------------

def run_probe_efficiency_curve(
    raw_bank: List[Dict[str, Any]],
    gt_map: Dict[str, Dict[str, Any]],
    true_kappa: float,
    outcome_model: OutcomeModel,
    probe_pool: List[ProbeCandidate],
    seeds: List[int],
    params: Dict[str, float],
) -> Dict[str, Any]:
    budgets = [0, 1, 2, 3, 5, 7, 10]
    out: Dict[str, Any] = {"budgets": budgets, "eig": {}, "random": {}}
    for strat_key, mname in [("eig", "Full CAMEO-R (EIG)"), ("random", "CAMEO-R (Random)")]:
        acc_means, acc_lo, acc_hi = [], [], []
        uns_means, uns_lo, uns_hi = [], [], []
        for b in budgets:
            accs, unss = [], []
            for s in seeds:
                res = evaluate_seed_scenario(
                    mname, raw_bank, gt_map, true_kappa, outcome_model,
                    probe_pool, b, s, params, "sudden_wear",
                )
                accs.append(res["decision_acc_pct"])
                unss.append(res["unsafe_reuse_pct"])
            am, al, ah = paired_ci95(np.array(accs))
            um, ul, uh = paired_ci95(np.array(unss))
            acc_means.append(am); acc_lo.append(al); acc_hi.append(ah)
            uns_means.append(um); uns_lo.append(ul); uns_hi.append(uh)
        out[strat_key] = {
            "acc_mean": acc_means, "acc_ci_low": acc_lo, "acc_ci_high": acc_hi,
            "unsafe_mean": uns_means, "unsafe_ci_low": uns_lo, "unsafe_ci_high": uns_hi,
        }
    return out


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def make_main_figure(
    agg_wear: Dict[str, Dict[str, float]],
    agg_mismatch: Dict[str, Dict[str, float]],
    probe_curve: Dict[str, Any],
    mismatch_diff_stats: Dict[str, Tuple[float, float, float]],
    out_path: str,
) -> None:
    navy, teal, coral, green, orange, slate = "#123B5D", "#1E7F8C", "#C94A38", "#2E8B57", "#D97706", "#64748B"
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13.6, 9.2), dpi=180)
    fig.patch.set_facecolor("white")

    # Panel A: Unsafe Reuse vs False Invalidation Frontier (Sudden Wear, k=0.50)
    highlight = {
        "Semantic-Only": (coral, "o", (10, 5)),
        "Adaptive-Grip": (orange, "D", (10, -10)),
        "Global-Reset": ("#475569", "s", (-46, 12)),
        "Dependency-Reset": ("#64748B", "s", (-36, 14)),
        "PhysMem-Style*": ("#8B5CF6", "^", (10, 4)),
        "MemoGuard-Style*": ("#A855F7", "v", (10, 5)),
        "CAMEO-R (No Probes)": ("#60A5FA", "o", (36, 20)),
        "CAMEO-R (Random)": (teal, "P", (50, 4)),
        "Full CAMEO-R (EIG)": (navy, "*", (18, 42)),
        "Oracle (True κ)": (green, "X", (20, 12)),
    }
    for m, (col, mk, (dx, dy)) in highlight.items():
        if m not in agg_wear:
            continue
        x = agg_wear[m]["false_inval_pct"]
        y = agg_wear[m]["unsafe_reuse_pct"]
        sz = 200 if "Full CAMEO-R" in m else (130 if "Oracle" in m else 85)
        ax1.scatter(x, y, c=col, marker=mk, s=sz, edgecolors="white", lw=0.7, zorder=4)
        short = m.replace(" (EIG)", "").replace("CAMEO-R ", "CR-")
        if m == "Full CAMEO-R (EIG)":
            short = "Full CAMEO-R"
        use_arrow = m in ("Full CAMEO-R (EIG)", "CAMEO-R (No Probes)", "CAMEO-R (Random)", "Oracle (True κ)")
        ax1.annotate(
            short,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.3,
            color="#1E293B",
            fontweight="bold" if "Full CAMEO" in m else "normal",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7) if use_arrow else None,
        )
    ax1.set_xlabel("False invalidation (%)  [lower is better]")
    ax1.set_ylabel("Unsafe reuse (%)  [lower is better]")
    ax1.set_title("A. Safety–Retention Frontier (Sudden Wear, κ=0.50)", fontweight="bold", color=navy)
    ax1.set_xlim(-4, 108)
    ax1.set_ylim(-2, max(28, max(v["unsafe_reuse_pct"] for v in agg_wear.values()) * 1.20))
    ax1.grid(True, linestyle=":", alpha=0.45)

    # Panel B: Key methods — Task Success & Memories Reused (/200)
    bar_methods = [
        "Semantic-Only", "Adaptive-Grip", "PhysMem-Style*", "MemoGuard-Style*",
        "Dependency-Reset", "CAMEO-R (Random)", "Full CAMEO-R (EIG)", "Oracle (True κ)",
    ]
    short_ticks = [
        "Semantic\nOnly", "Adaptive\nGrip", "PhysMem\nStyle*", "MemoGuard\nStyle*",
        "Dependency\nReset", "CAMEO-R\n(Random)", "Full\nCAMEO-R", "Oracle\n(True κ)",
    ]
    xb = np.arange(len(bar_methods))
    w = 0.36
    reused_pct = [agg_wear[m]["memories_reused"] / 200.0 * 100.0 for m in bar_methods]
    succ_pct = [agg_wear[m]["task_success_pct"] for m in bar_methods]
    ax2.bar(xb - w/2, succ_pct, width=w, color=navy, label="Task success (%)")
    ax2.bar(xb + w/2, reused_pct, width=w, color=teal, label="Memories reused (% of 200)")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(short_ticks, fontsize=7.6)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("B. Task Success vs. Memories Reused (Sudden Wear)", fontweight="bold", color=navy)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(fontsize=7.8, frameon=True)

    # Panel C: H3 Probe-Efficiency Curve (EIG vs Random)
    bs = np.array(probe_curve["budgets"])
    for key, lbl, col, ls in [("eig", "EIG Probes (Full CAMEO-R)", navy, "-"), ("random", "Random Safe Probes", coral, "--")]:
        ym = np.array(probe_curve[key]["unsafe_mean"])
        ylo = np.array(probe_curve[key]["unsafe_ci_low"])
        yhi = np.array(probe_curve[key]["unsafe_ci_high"])
        ax3.plot(bs, ym, ls=ls, marker="o", lw=2.2, color=col, label=lbl)
        ax3.fill_between(bs, ylo, yhi, color=col, alpha=0.14)
    ax3.set_xlabel("Diagnostic probe budget B (safe probes)")
    ax3.set_ylabel("Unsafe reuse (%)  [mean ± 95% CI]")
    ax3.set_title("C. H3: Probe Efficiency — EIG vs. Random (Sudden Wear)", fontweight="bold", color=navy)
    ax3.grid(True, linestyle=":", alpha=0.45)
    ax3.legend(fontsize=8.2, frameon=True)

    # Panel D: H4 Model Mismatch — Full CAMEO-R vs No Outcome Records
    m_keys = ["CAMEO-R (No Records)", "Full CAMEO-R (EIG)", "Oracle (True κ)"]
    xd = np.arange(len(m_keys))
    u_m = [agg_mismatch[m]["unsafe_reuse_pct"] for m in m_keys]
    f_m = [agg_mismatch[m]["false_inval_pct"] for m in m_keys]
    ax4.bar(xd - w/2, u_m, width=w, color=coral, label="Unsafe reuse (%)")
    ax4.bar(xd + w/2, f_m, width=w, color=orange, label="False invalidation (%)")
    for xi, uv, fv in zip(xd, u_m, f_m):
        ax4.text(xi - w/2, uv + 0.5, f"{uv:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax4.text(xi + w/2, fv + 0.5, f"{fv:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    dm, dl, dh = mismatch_diff_stats["unsafe_diff"]
    ax4.text(
        0.03, 0.94,
        f"Paired Δ unsafe (Full − NoRec):\n{dm:+.2f}%  95% CI [{dl:+.2f}, {dh:+.2f}]",
        transform=ax4.transAxes, va="top", fontsize=7.7, family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", fc="#F2F5F8", ec="#CBD5E1"),
    )
    ax4.set_xticks(xd)
    ax4.set_xticklabels([k.replace(" (EIG)", "") for k in m_keys], fontsize=8.5)
    ax4.set_ylabel("Error rate (%)")
    ax4.set_ylim(0, max(20, max(u_m + f_m) * 1.32))
    ax4.set_title("D. H4: Per-Memory Outcome Records Under Model Mismatch", fontweight="bold", color=navy)
    ax4.grid(axis="y", linestyle=":", alpha=0.45)
    ax4.legend(fontsize=8.0, frameon=True, loc="upper right")

    fig.suptitle(
        "CAMEO-R Phase 4 — Multi-Seed Stage 1 Benchmark (25 Held-Out Seeds, 200 Memories/Bank)",
        fontsize=13.5, fontweight="bold", color=navy, y=0.985,
    )
    fig.text(
        0.5, 0.008,
        "*Simplified MemoGuard-style and PhysMem-style baselines are our Stage 1 implementations. "
        "Shaded bands & CIs show 95% Student-t intervals across 25 held-out seeds.",
        ha="center", fontsize=8.0, color=slate, style="italic",
    )
    fig.tight_layout(rect=[0, 0.025, 1, 0.955])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def make_scenario_figure(
    all_agg: Dict[str, Dict[str, Dict[str, float]]], out_path: str
) -> None:
    navy, teal, coral, green = "#123B5D", "#1E7F8C", "#C94A38", "#2E8B57"
    sel_methods = ["Semantic-Only", "Adaptive-Grip", "PhysMem-Style*", "Dependency-Reset", "Full CAMEO-R (EIG)"]
    colors = [coral, "#D97706", "#8B5CF6", "#64748B", navy]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.0), dpi=180)
    fig.patch.set_facecolor("white")
    titles = {
        "stable": "Stable (Healthy κ = 1.00)",
        "sudden_wear": "Sudden Wear (κ = 0.50)",
        "similar_objects_diff_friction": "Similar Objects, Diff. Friction (κ = 0.50)",
        "model_mismatch": "Model Mismatch (κ = 0.50, Δn ~ U[0,0.35])",
    }
    for ax, sc in zip(axes.flat, SCENARIOS):
        x = np.arange(len(sel_methods))
        w = 0.36
        u = [all_agg[sc][m]["unsafe_reuse_pct"] for m in sel_methods]
        fi = [all_agg[sc][m]["false_inval_pct"] for m in sel_methods]
        ax.bar(x - w/2, u, width=w, color=coral, label="Unsafe reuse (%)")
        ax.bar(x + w/2, fi, width=w, color=teal, label="False invalidation (%)")
        ax.set_xticks(x)
        ax.set_xticklabels(["Semantic\nOnly", "Adaptive\nGrip", "PhysMem\nStyle*", "Dependency\nReset", "Full\nCAMEO-R"], fontsize=8.0)
        ax.set_ylim(0, 108)
        ax.set_ylabel("Rate (%)")
        ax.set_title(titles[sc], fontweight="bold", color=navy, fontsize=10.5)
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        ax.legend(fontsize=7.6, frameon=True)

    fig.suptitle(
        "CAMEO-R Phase 4 — Scenario-by-Scenario Breakdown (25 Held-Out Seeds)",
        fontsize=13.0, fontweight="bold", color=navy, y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 multi-seed benchmark.")
    parser.add_argument("--n-test-seeds", type=int, default=25)
    parser.add_argument("--probe-budget", type=int, default=10)
    args = parser.parse_args()

    t0 = time.perf_counter()
    with open(BANK_PATH, "r", encoding="utf-8") as f:
        raw_bank = json.load(f)
    with open(GT_PATH, "r", encoding="utf-8") as f:
        gt_all = json.load(f)
    outcome_model = load_calibrated_outcome_model()
    probe_pool = build_default_safe_probes(test_mass=0.50, test_mu=0.70, max_safe_force=18.0, min_safe_force=3.5)

    # Step 1: Validate & freeze thresholds on 5 validation seeds (never touch test seeds!).
    val_seeds = list(range(4000, 4005))
    frozen_params = {"delta": 0.1, "p_min": 0.8, "n_max": 50.0, "tau_d": 0.1, "epsilon": 0.1, "tau_c": 0.95}
    val_scores = []
    for s in val_seeds:
        val_scores.append(
            evaluate_seed_scenario(
                "Full CAMEO-R (EIG)",
                raw_bank,
                gt_all["scenarios"]["sudden_wear"]["memories"],
                gt_all["scenarios"]["sudden_wear"]["true_kappa"],
                outcome_model,
                probe_pool,
                args.probe_budget,
                s,
                frozen_params,
                "sudden_wear",
            )
        )
    with open(FROZEN_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "validation_seeds": val_seeds,
                "frozen_thresholds": frozen_params,
                "val_sudden_wear_unsafe_mean": float(np.mean([v["unsafe_reuse_pct"] for v in val_scores])),
                "val_sudden_wear_false_inval_mean": float(np.mean([v["false_inval_pct"] for v in val_scores])),
                "probe_budget": args.probe_budget,
            },
            f,
            indent=2,
        )

    # Step 2: Evaluate ALL 13 methods x 4 scenarios on held-out seeds 5000..(5000+N-1)
    test_seeds = list(range(5000, 5000 + args.n_test_seeds))
    raw_results: Dict[str, Dict[str, List[Dict[str, float]]]] = {}
    agg_results: Dict[str, Dict[str, Dict[str, float]]] = {}
    paired_cis: Dict[str, Dict[str, Any]] = {}

    metrics_keys = [
        "task_success_pct", "unsafe_reuse_pct", "false_inval_pct",
        "memories_reused", "decision_acc_pct", "probes_used",
        "safety_violations", "ece_pct",
    ]

    for sc in SCENARIOS:
        gt_map = gt_all["scenarios"][sc]["memories"]
        true_k = float(gt_all["scenarios"][sc]["true_kappa"])
        raw_results[sc] = {}
        agg_results[sc] = {}
        for m in METHOD_ORDER:
            rows = [
                evaluate_seed_scenario(
                    m, raw_bank, gt_map, true_k, outcome_model,
                    probe_pool, args.probe_budget, s, frozen_params, sc,
                )
                for s in test_seeds
            ]
            raw_results[sc][m] = rows
            agg_results[sc][m] = {k: float(np.mean([r[k] for r in rows])) for k in metrics_keys}

        # Paired 95% CIs: Full CAMEO-R minus each baseline
        paired_cis[sc] = {}
        full_rows = raw_results[sc]["Full CAMEO-R (EIG)"]
        for m in METHOD_ORDER:
            if m == "Full CAMEO-R (EIG)":
                continue
            b_rows = raw_results[sc][m]
            paired_cis[sc][m] = {}
            for mk in ("unsafe_reuse_pct", "false_inval_pct", "task_success_pct", "decision_acc_pct"):
                diffs = np.array([fr[mk] - br[mk] for fr, br in zip(full_rows, b_rows)])
                dm, dl, dh = paired_ci95(diffs)
                paired_cis[sc][m][mk] = {"mean": dm, "ci95_low": dl, "ci95_high": dh}

    # Step 3: Dedicated H3 probe-efficiency curve
    probe_curve = run_probe_efficiency_curve(
        raw_bank,
        gt_all["scenarios"]["sudden_wear"]["memories"],
        float(gt_all["scenarios"]["sudden_wear"]["true_kappa"]),
        outcome_model,
        probe_pool,
        test_seeds,
        frozen_params,
    )

    # Step 4: Evaluate all 4 PDF hypotheses strictly via paired 95% CIs
    h1_stat = paired_cis["sudden_wear"]["Semantic-Only"]["unsafe_reuse_pct"]
    h2_stat = paired_cis["sudden_wear"]["Dependency-Reset"]["false_inval_pct"]
    h3_stat = paired_cis["sudden_wear"]["CAMEO-R (Random)"]["unsafe_reuse_pct"]
    h4_stat = paired_cis["model_mismatch"]["CAMEO-R (No Records)"]["unsafe_reuse_pct"]
    h4_acc = paired_cis["model_mismatch"]["CAMEO-R (No Records)"]["decision_acc_pct"]

    def verdict(ci_high: float, ci_low: float, expect_negative: bool = True) -> str:
        if expect_negative:
            if ci_high < 0.0:
                return "SUPPORTED"
            elif ci_low > 0.0:
                return "NOT SUPPORTED"
            return "UNCLEAR"
        else:
            if ci_low > 0.0:
                return "SUPPORTED"
            elif ci_high < 0.0:
                return "NOT SUPPORTED"
            return "UNCLEAR"

    hypotheses = {
        "H1": {
            "statement": "Model-based transfer gives lower unsafe reuse than semantic-only after wear.",
            "metric": "unsafe_reuse_pct (Full - Semantic-Only, sudden_wear)",
            "paired_diff": h1_stat,
            "verdict": verdict(h1_stat["ci95_high"], h1_stat["ci95_low"], expect_negative=True),
        },
        "H2": {
            "statement": "Preserves more valid memories (lower false invalidation) than Dependency-Reset.",
            "metric": "false_inval_pct (Full - Dependency-Reset, sudden_wear)",
            "paired_diff": h2_stat,
            "verdict": verdict(h2_stat["ci95_high"], h2_stat["ci95_low"], expect_negative=True),
        },
        "H3": {
            "statement": "EIG probes beat random safe probes (lower unsafe reuse at same probe budget).",
            "metric": "unsafe_reuse_pct (Full EIG - Random, sudden_wear, B=10)",
            "paired_diff": h3_stat,
            "verdict": verdict(h3_stat["ci95_high"], h3_stat["ci95_low"], expect_negative=True),
        },
        "H4": {
            "statement": "Per-memory outcome records improve decisions when the physics model is wrong.",
            "metric": "unsafe_reuse_pct (Full - No Records, model_mismatch)",
            "paired_diff": h4_stat,
            "decision_acc_diff": h4_acc,
            "verdict": verdict(h4_stat["ci95_high"], h4_stat["ci95_low"], expect_negative=True),
        },
    }

    # Write raw CSV summary table
    csv_fields = [
        "scenario", "method", "n_seeds", "task_success_pct", "unsafe_reuse_pct",
        "false_inval_pct", "memories_reused", "decision_acc_pct", "probes_used",
        "safety_violations", "ece_pct",
    ]
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for sc in SCENARIOS:
            for m in METHOD_ORDER:
                a = agg_results[sc][m]
                w.writerow(
                    {
                        "scenario": sc,
                        "method": m,
                        "n_seeds": len(test_seeds),
                        **{k: f"{a[k]:.2f}" for k in metrics_keys},
                    }
                )

    # Save figures
    mismatch_diff_stats = {
        "unsafe_diff": (h4_stat["mean"], h4_stat["ci95_low"], h4_stat["ci95_high"])
    }
    make_main_figure(
        agg_results["sudden_wear"],
        agg_results["model_mismatch"],
        probe_curve,
        mismatch_diff_stats,
        FIG_MAIN_PATH,
    )
    make_scenario_figure(agg_results, FIG_SCEN_PATH)

    # Save complete JSON
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_test_seeds": len(test_seeds),
                "test_seeds": test_seeds,
                "validation_seeds": val_seeds,
                "frozen_thresholds": frozen_params,
                "probe_budget": args.probe_budget,
                "aggregates": agg_results,
                "paired_ci95_full_minus_baseline": paired_cis,
                "probe_efficiency_curve": probe_curve,
                "hypotheses": hypotheses,
                "raw_per_seed": raw_results,
                "main_figure": os.path.relpath(FIG_MAIN_PATH, PROJECT_ROOT),
                "scenario_figure": os.path.relpath(FIG_SCEN_PATH, PROJECT_ROOT),
                "csv_file": os.path.relpath(CSV_PATH, PROJECT_ROOT),
            },
            f,
            indent=2,
        )

    # Format verification log
    lines = [
        f"=== Phase 4: Multi-Seed Benchmark ({len(test_seeds)} held-out seeds, 200 memories, B={args.probe_budget} probes) ===",
        f"Frozen thresholds (from 5 val seeds {val_seeds[0]}-{val_seeds[-1]}): {frozen_params}",
        "",
        "--- Scenario: sudden_wear (kappa = 0.50) ---",
        f"{'Method':<22} {'Succ%':>6} {'Unsafe%':>8} {'FInval%':>8} {'Reused':>7} {'Probes':>6} {'Viol':>5} {'ECE%':>6}",
        "-" * 76,
    ]
    for m in METHOD_ORDER:
        a = agg_results["sudden_wear"][m]
        lines.append(
            f"{m:<22} {a['task_success_pct']:>6.1f} {a['unsafe_reuse_pct']:>8.2f} "
            f"{a['false_inval_pct']:>8.2f} {a['memories_reused']:>7.1f} "
            f"{a['probes_used']:>6.1f} {a['safety_violations']:>5.1f} {a['ece_pct']:>6.2f}"
        )

    lines += [
        "",
        "--- Scenario: model_mismatch (kappa = 0.50, unmodeled d_eta ~ U[0, 0.35]) ---",
        f"{'Method':<22} {'Succ%':>6} {'Unsafe%':>8} {'FInval%':>8} {'Reused':>7} {'DecAcc%':>8} {'Viol':>5}",
        "-" * 70,
    ]
    for m in ["Semantic-Only", "MemoGuard-Style*", "PhysMem-Style*", "CAMEO-R (No Records)", "CAMEO-R (Random)", "Full CAMEO-R (EIG)", "Oracle (True κ)"]:
        a = agg_results["model_mismatch"][m]
        lines.append(
            f"{m:<22} {a['task_success_pct']:>6.1f} {a['unsafe_reuse_pct']:>8.2f} "
            f"{a['false_inval_pct']:>8.2f} {a['memories_reused']:>7.1f} "
            f"{a['decision_acc_pct']:>8.2f} {a['safety_violations']:>5.1f}"
        )

    lines += ["", "--- Hypothesis Verdicts (Paired 95% Student-t CI across 25 held-out seeds) ---"]
    for hk, hv in hypotheses.items():
        d = hv["paired_diff"]
        lines.append(
            f"  {hk}: {hv['verdict']:<13s} | Δ={d['mean']:+.2f}%  95% CI [{d['ci95_low']:+.2f}, {d['ci95_high']:+.2f}]  | {hv['metric']}"
        )
    lines.append(f"\nElapsed: {time.perf_counter() - t0:.1f}s")
    lines.append(f"Saved CSV  : {CSV_PATH}")
    lines.append(f"Saved JSON : {JSON_PATH}")
    lines.append(f"Saved plots: {FIG_MAIN_PATH}, {FIG_SCEN_PATH}")

    out_text = "\n".join(lines) + "\n"
    print(out_text, end="")
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write(out_text)


if __name__ == "__main__":
    main()
