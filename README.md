# CAMEO-R: Causal-Aware Memory Evolution for Robotic Manipulation

Mechanism-specific transferability assessment, selective memory revision, and active diagnosis for robotic manipulation under changing physical conditions (MuJoCo / robosuite, Franka Panda).

## Core Question

When a robot's physical operating conditions change (Stage 1: gripper pad friction wear $\kappa$; Stage 2: object mass $m$), how can it selectively determine which stored manipulation episodes remain physically safe to reuse—without suffering unsafe failures from blind semantic retrieval or wasting valid experience via a global memory reset?

## Phase-Wise Repository Structure

Each completed phase is stored in its own folder with its code, configs, verification logs, figures, and documentation:

| Folder | Tag | Status | Contents |
|---|---|---|---|
| [`phase-0/`](./phase-0/) | `phase-0` | Complete | Workspace bootstrap, `test_grasp.py` pad-priority physics check, `phase0_verification.txt` |
| [`phase-1/`](./phase-1/) | `phase-1` | Complete | `PandaGraspEnv`, `collect_rollouts.py`, `calibrate.py`, `stage1.json`, calibration plot/JSON, `CAMEO-R_Code_Documentation.docx` |
| [`phase-2/`](./phase-2/) | `phase-2` | Complete | `adaptive_baseline.py` (8 conditions × 10 noisy seeds), `phase2_adaptive_results.csv`, plot/JSON, `videos/02_adaptive_controller_fragile_failure.mp4`, updated Word docs |
| [`phase-3/`](./phase-3/) | `phase-3` | Complete | Core CAMEO-R (`posterior`, `store`, `eligibility`, `revision`, `probes`, `run_loop`), unit tests, `videos/03_cameo_r_probe_and_recovery.mp4`, diagnostic figure, updated Word docs |
| [`phase-4/`](./phase-4/) | `phase-4` | Complete | Fair 25-seed × 13-method × 4-scenario benchmark, 240-trial live MuJoCo GT spot-check, H1–H4 verdicts, `videos/04_phase4_benchmark_showcase.mp4`, plots/CSV/JSON, updated Word docs |
| [`phase-5/`](./phase-5/) | `phase-5` | Complete | Stage 2 joint 2D $(\kappa, m)$ posterior & EIG (`96.0%` Cause-ID vs `66.0%` passive, `MAE(m)=12g`), `videos/05_stage2_joint_diagnosis.mp4`, plots/CSV/JSON, final living Word docs |

*(Large local-only directories such as `venv/` and `data/` remain git-ignored; rendered simulation videos are committed phase-wise under `phase-*/videos/*.mp4`.)*

## Stage 1 Calibration Summary

$$r(x, a, \kappa) = \frac{2\kappa\mu F}{mg}, \qquad p(x, a, \kappa) = \sigma\!\left(\frac{r(x, a, \kappa) - \eta}{\tau}\right)$$

| Metric | Held-Out 25% (`n=68`) | 5-Fold CV (`n=272`) |
|---|---:|---:|
| $\eta$ (location) | `1.0917 ± 0.0242` | `1.0928 ± 0.0074` |
| $\tau$ (scale) | `0.0989 ± 0.0149` | `0.0982 ± 0.0157` |
| Log-loss | `0.2284` (baseline `0.6492`) | `0.2894 ± 0.1738` |
| Accuracy | `91.18%` | `90.81%` |
| ECE (5-bin) | `0.0352` | `0.0297` |

## Non-Negotiable Physics & Integrity Rules

1. **Pad Contact Priority:** `gripper0_right_finger1_pad_collision` and `gripper0_right_finger2_pad_collision` must set `geom_priority = 1` and `geom_friction[pad_id, 0] = kappa * object_mu`.
2. **Grip Force Clamping:** Clamp actuators via `actuator_forcelimited = 1` and `actuator_forcerange = [-actual_force, actual_force]`; measure normal forces with `mujoco.mj_contactForce`.
3. **Zero Information Leakage:** Ground-truth $\kappa$ (and $m$ in Stage 2) is written solely to calibration/evaluation logs and never exposed to CAMEO-R modules.
