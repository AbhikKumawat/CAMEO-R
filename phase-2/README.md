# Phase 2 — Adaptive Grip Controller Baseline (Why Memory Is Necessary)

Implements a reactive slip-detecting adaptive grip controller (no episodic memory) that increases commanded grip force by $\Delta F$ whenever vertical slip is detected (`eef_z - cube_z` increases beyond `4 mm`). Demonstrates clear, reproducible failure regimes under gripper pad wear ($\kappa = 0.4$) where reactive adaptation cannot replace causal episodic memory.

## Contents

- `scripts/adaptive_baseline.py` — Runs 7 conditions × 10 noisy seeds (`70` MuJoCo trials), renders `results/videos/02_adaptive_controller_fragile_failure.mp4` (`656` frames, git-ignored), plots summary bars, and writes JSON + verification log.
- `results/phase2_verification.txt` — Terminal results table and gate verdict.
- `results/phase2_adaptive_baseline.json` — Raw per-trial telemetry and condition summaries.
- `results/phase2_adaptive_baseline.png` — Outcomes & escalated force comparison figure.
- `docs/CAMEO-R_Code_Documentation.docx` — Updated living technical documentation through Phase 2.

## Results (10 Noisy Seeds per Condition)

| Condition | N | Safe Lift | Slip Fail | Crushed | Peak F | Ramps |
|---|---:|---:|---:|---:|---:|---:|
| `healthy_adaptive` | 10 | 100% | 0% | 0% | 6.50 N | 0.00 |
| `worn_force_limit` | 10 | 0% | 100% | 0% | 18.00 N | 3.00 |
| `worn_fragile_crush` | 10 | 0% | 100% | 100% | 22.00 N | 6.00 |
| `worn_fragile_clamped` | 10 | 0% | 100% | 0% | 10.00 N | 2.00 |
| `worn_alt_grasp_safe` | 10 | 100% | 0% | 0% | 8.50 N | 0.00 |
| `worn_offset_pose` | 10 | 100% | 0% | 0% | 12.80 N | 1.20 |
| `worn_centered_pose` | 10 | 100% | 0% | 0% | 11.00 N | 0.00 |

**Phase 2 Gate: PASS.** Under pad wear ($\kappa = 0.4$), reactive force escalation fails on 100% of trials under a fixed `18 N` force limit and crushes fragile objects (`10 N` limit) on 100% of trials (clamping to `10 N` causes 100% slip failure), while selecting an alternative high-margin grasp choice from memory lifts safely on 100% of trials at `8.5 N < 10 N`. In addition, the pure pose test (`+14 mm` off-center vs. centered at identical friction and mass) shows off-center grasping slips and requires `1.20` force escalations (`12.8 N` peak) vs. `0` escalations (`11.0 N`) when centered.

![Phase 2 Adaptive Baseline](results/phase2_adaptive_baseline.png)

*Caveat:* In `worn_fragile_crush`, because the required hold force (`~13.4 N`) already exceeds `F_crush = 10 N`, the reactive controller crosses the crushing threshold during escalation and continues ramping to `22 N` after losing contact.
