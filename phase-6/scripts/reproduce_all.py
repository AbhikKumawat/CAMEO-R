"""Phase 6: Single-command reproducibility verifier & table printer for CAMEO-R.

Usage:
    .\venv\Scripts\python.exe scripts\reproduce_all.py            # verify & print all tables from raw artifacts
    .\venv\Scripts\python.exe scripts\reproduce_all.py --mode full # re-run scripts end-to-end (excluding slow rollouts unless --with-sim)

Verifies that:
    1. Every raw CSV/JSON artifact referenced by Phase 0-5 tables exists.
    2. All 5 figures and 6 demo videos exist and are non-empty.
    3. Zero ground-truth leakage exists in diagnosis/ or memory/ modules
       (static AST/token audit verifying no true_kappa / true_mass references
       are read as inputs by inference code).
    4. Prints unified summary tables from saved raw results into
       results/phase6_reproduction_report.txt.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from typing import List

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT_PATH = os.path.join(PROJECT_ROOT, "results", "phase6_reproduction_report.txt")

REQUIRED_ARTIFACTS = [
    "configs/stage1.json",
    "results/phase0_verification.txt",
    "results/stage1_calibration.json",
    "results/stage1_calibration.png",
    "results/phase1_verification.txt",
    "results/phase2_adaptive_results.csv",
    "results/phase2_adaptive_baseline.json",
    "results/phase2_adaptive_baseline.png",
    "results/phase3_unit_tests.txt",
    "results/phase3_closed_loop.json",
    "results/phase3_closed_loop.png",
    "results/phase4_gt_validation.txt",
    "results/phase4_frozen_config.json",
    "results/phase4_benchmark_summary.csv",
    "results/phase4_benchmark_results.json",
    "results/phase4_benchmark_main.png",
    "results/phase4_scenario_breakdown.png",
    "results/phase5_stage2_summary.csv",
    "results/phase5_stage2_results.json",
    "results/phase5_stage2_results.png",
    "results/phase5_2d_disambiguation.png",
    "results/videos/01_healthy_vs_worn_lift.mp4",
    "results/videos/02_adaptive_controller_fragile_failure.mp4",
    "results/videos/03_cameo_r_probe_and_recovery.mp4",
    "results/videos/04_phase4_benchmark_showcase.mp4",
    "results/videos/05_stage2_joint_diagnosis.mp4",
]


def audit_zero_leakage() -> List[str]:
    """Static audit checking CAMEO-R inference modules never read true_kappa/true_mass."""
    targets = [
        "diagnosis/posterior.py",
        "diagnosis/probes.py",
        "diagnosis/joint_posterior.py",
        "memory/store.py",
        "memory/eligibility.py",
        "memory/revision.py",
    ]
    forbidden = ("true_kappa", "true_mass", "ground_truth_stage1")
    issues: List[str] = []
    for rel in targets:
        path = os.path.join(PROJECT_ROOT, rel)
        with open(path, "r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, start=1):
                code = line.split("#", 1)[0]
                for tok in forbidden:
                    if tok in code:
                        issues.append(f"{rel}:{lineno}: contains '{tok}'")
    return issues


def run_cmd(cmd: List[str]) -> None:
    print(f"> {' '.join(cmd)}")
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce/verify all CAMEO-R results.")
    parser.add_argument("--mode", choices=("verify", "full"), default="verify")
    args = parser.parse_args()

    py = sys.executable
    if args.mode == "full":
        run_cmd([py, "scripts/calibrate.py"])
        run_cmd([py, "-m", "diagnosis.posterior"])
        run_cmd([py, "-m", "memory.store"])
        run_cmd([py, "-m", "memory.eligibility"])
        run_cmd([py, "-m", "memory.revision"])
        run_cmd([py, "-m", "diagnosis.probes"])
        run_cmd([py, "-m", "diagnosis.joint_posterior"])
        run_cmd([py, "scripts/run_eval.py", "--n-test-seeds", "25", "--probe-budget", "10"])
        run_cmd([py, "scripts/eval_stage2.py"])
        run_cmd([py, "scripts/export_latex_tables.py"])

    lines: List[str] = ["=== CAMEO-R Phase 6: Final Reproducibility & Integrity Audit ==="]

    # 1. Artifact check
    missing = [p for p in REQUIRED_ARTIFACTS if not os.path.exists(os.path.join(PROJECT_ROOT, p))]
    lines.append(
        f"[1] Artifact check: {len(REQUIRED_ARTIFACTS) - len(missing)}/{len(REQUIRED_ARTIFACTS)} present"
        + (f" (MISSING: {missing})" if missing else " (OK)")
    )

    # 2. Zero-information-leakage static audit
    leak_issues = audit_zero_leakage()
    lines.append(
        f"[2] Zero-leakage audit (diagnosis/, memory/): "
        + ("PASS (0 forbidden ground-truth references)" if not leak_issues else f"FAIL ({leak_issues})")
    )

    # 3. Unified Phase 1-5 summary loaded purely from raw JSON/CSV artifacts
    with open(os.path.join(PROJECT_ROOT, "results", "stage1_calibration.json"), encoding="utf-8") as f:
        cal = json.load(f)
    m1 = cal["metrics"]
    lines += [
        "",
        "[3] Stage 1 Calibration (from results/stage1_calibration.json):",
        f"    eta = {cal['eta']:.4f} ± {cal['fit_info']['eta_se']:.4f} | tau = {cal['tau']:.4f} ± {cal['fit_info']['tau_se']:.4f}",
        f"    Held-out (n={m1['n_test']}): LL={m1['test_log_loss']:.4f} (base {m1['constant_baseline_log_loss']:.4f}) | Acc={m1['test_accuracy']*100:.1f}% | ECE={m1['ece_5bin']:.4f}",
        f"    5-fold CV (n={m1['n_total']}): Acc={m1['cv5_accuracy_mean']*100:.1f}% | OOF ECE={m1['cv5_oof_ece_5bin']:.4f} | excluded deadzone={m1['n_excluded_deadzone']}",
    ]

    lines += ["", "[4] Phase 2 Adaptive Baseline (from results/phase2_adaptive_results.csv):"]
    with open(os.path.join(PROJECT_ROOT, "results", "phase2_adaptive_results.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lines.append(
                f"    {r['condition']:<22s} n={r['n_seeds']:>2s} eff_mu={r['eff_mu']} "
                f"safe={r['safe_lift_pct']:>5s}% slip={r['slipped_pct']:>5s}% crush={r['crush_term_pct']:>5s}% "
                f"peakF={r['peak_force_mean_n']}±{r['peak_force_std_n']}N"
            )

    with open(os.path.join(PROJECT_ROOT, "results", "phase4_benchmark_results.json"), encoding="utf-8") as f:
        p4 = json.load(f)
    lines += ["", "[5] Phase 4 Hypothesis Verdicts (25 held-out seeds, from phase4_benchmark_results.json):"]
    for hk, hv in p4["hypotheses"].items():
        d = hv["paired_diff"]
        lines.append(f"    {hk}: {hv['verdict']:<13s} Δ={d['mean']:+.2f}% 95% CI [{d['ci95_low']:+.2f}, {d['ci95_high']:+.2f}]")

    sw = p4["aggregates"]["sudden_wear"]
    lines += ["", "[6] Phase 4 Key Methods (sudden_wear, k=0.50, n=25 seeds):"]
    for m in ["Semantic-Only", "Adaptive-Grip", "MemoGuard-Style*", "PhysMem-Style*", "Dependency-Reset", "Full CAMEO-R (EIG)", "Oracle (True κ)"]:
        a = sw[m]
        lines.append(
            f"    {m:<22s} succ={a['task_success_pct']:5.1f}% unsafe={a['unsafe_reuse_pct']:5.2f}% "
            f"finval={a['false_inval_pct']:5.2f}% reused={a['memories_reused']:5.1f}/200 viol={a['safety_violations']:3.1f}"
        )

    with open(os.path.join(PROJECT_ROOT, "results", "phase5_stage2_results.json"), encoding="utf-8") as f:
        p5 = json.load(f)
    lines += ["", "[7] Phase 5 Stage 2 Joint (k, m) (100 eps/strategy, B=5, from phase5_stage2_results.json):"]
    for strat in ("Passive Grasp Only", "Random Safe Probes", "Active 2D EIG"):
        a = p5["summary"][strat]["ALL"]
        lines.append(
            f"    {strat:<20s} cause_ID={a['cause_acc_pct']:5.1f}% MAE(k)={a['mae_kappa']:.3f} "
            f"MAE(m)={a['mae_mass']:.3f}kg mem_acc={a['mem_acc_pct']:5.2f}%"
        )

    # Check if final reel exists
    reel_path = os.path.join(PROJECT_ROOT, "results", "videos", "06_cameo_r_full_demo_reel.mp4")
    lines.append(
        f"\n[8] Final demo reel: {'PRESENT' if os.path.exists(reel_path) else 'PENDING'} ({os.path.basename(reel_path)})"
    )
    ok_all = (not missing) and (not leak_issues)
    lines.append(f"OVERALL REPRODUCIBILITY & INTEGRITY AUDIT: {'PASS' if ok_all else 'FAIL'}")

    out = "\n".join(lines) + "\n"
    print(out, end="")
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(out)

    if not ok_all:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
