# Phase 1 — Simulator & Stage 1 Causal Outcome Calibration

Implements the reusable Franka Panda grasp simulator (`PandaGraspEnv`), collects 300 noisy MuJoCo rollouts across the slip/lift boundary, calibrates the logistic outcome model $(\eta, \tau)$ from the CAMEO-R proposal PDF (Eqs. 4–5), and generates the living technical Word documentation.

## Contents

- `configs/stage1.json` — Starting hyperparameters (tune on validation seeds only, then freeze).
- `envs/__init__.py`, `envs/panda_env.py` — Reusable MuJoCo/robosuite Panda wrapper with pad priority override, proportional inertia scaling, actuator force clamping, `mj_contactForce` telemetry, fixed cube yaw, 3 mm XY grasp offset noise, and 10% grip-force noise.
- `scripts/collect_rollouts.py` — Multiprocess noisy rollout collector (300 rollouts → `data/rollouts_stage1.csv`, git-ignored).
- `scripts/calibrate.py` — Stratified 75/25 log-loss MLE fit of $(\eta, \tau)$ plus 5-fold CV stability check and reliability diagram.
- `scripts/update_doc.py` — Living Word documentation generator.
- `results/phase1_verification.txt` — Terminal calibration summary and bin tables.
- `results/stage1_calibration.json` — Frozen fitted parameters, metrics, bin stats, and $\mathcal{X}_{\text{cal}}$ bounds.
- `results/stage1_calibration.png` — Causal outcome curve and held-out reliability diagram.
- `docs/CAMEO-R_Code_Documentation.docx` — Formatted technical documentation including verified Phase 0 & 1 code and figures.

## Fitted Parameters (`commanded_force`, `n = 272` valid rollouts)

*Excluded 28 raw trials below `3.5 N` where internal Panda gripper joint friction prevented finger closure (`Fn = 0.00 N`).*

| Metric | Held-Out 25% (`n=68`) | 5-Fold CV (`n=272`) |
|---|---:|---:|
| $\eta$ (location) | `1.0917 ± 0.0242` | `1.0928 ± 0.0074` |
| $\tau$ (scale) | `0.0989 ± 0.0149` | `0.0982 ± 0.0157` |
| Log-loss | `0.2284` (baseline `0.6492`) | `0.2894 ± 0.1738` |
| Accuracy | `91.18%` (`62/68`) | `90.81%` |
| Brier score | `0.0687` | `0.0725` |
| ECE (5-bin) | `0.0352` | `0.0297` |

![Stage 1 Calibration](results/stage1_calibration.png)
