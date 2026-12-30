# CAMEO-R: Causal-Aware Memory Evolution for Robotic Manipulation

Mechanism-specific transferability assessment, selective memory revision, and active causal diagnosis for robotic manipulation under changing physical conditions (**MuJoCo 3.9.0 / robosuite 1.5.2, Franka Panda**).

## Core Research Question

When a robot's physical operating conditions change (Stage 1: gripper pad friction wear $\kappa$; Stage 2: object mass $m$), how can it selectively determine which stored manipulation episodes remain physically safe to reuse—without suffering unsafe failures from blind semantic retrieval or wasting valid experience via a global memory reset?

## Complete Phase-Wise Archive (`phase-0/` – `phase-6/`)

Every phase is organized in its own folder with verified source code, configs, raw CSV/JSON results, publication figures, living Word documentation, and rendered MuJoCo simulation videos:

| Folder / Tag | Status | Highlights | Simulation Video |
|---|---|---|---|
| [`phase-0/`](./phase-0/) | Complete | Windows Python 3.11 `.\venv`, MuJoCo 3.9.0 / robosuite 1.5.2, pad-priority physics check | [`01_healthy_vs_worn_lift.mp4`](./phase-0/videos/01_healthy_vs_worn_lift.mp4) |
| [`phase-1/`](./phase-1/) | Complete | `PandaGraspEnv`, 300 noisy rollouts (`272` valid), calibrated $\eta=1.0917, \tau=0.0989$ (OOF ECE `0.0297`) | — |
| [`phase-2/`](./phase-2/) | Complete | Fair reactive adaptive grip baseline (`100%` rigid win; `100%` crush/limit fails; `100%` alt. grasp safe lift), Wilson CIs | [`02_adaptive_controller_fragile_failure.mp4`](./phase-2/videos/02_adaptive_controller_fragile_failure.mp4) |
| [`phase-3/`](./phase-3/) | Complete | Core CAMEO-R modules (`posterior`, `store`, `eligibility`, `revision`, `probes`, `run_loop`), unit tests, live recovery | [`03_cameo_r_probe_and_recovery.mp4`](./phase-3/videos/03_cameo_r_probe_and_recovery.mp4) |
| [`phase-4/`](./phase-4/) | Complete | Fair 25-seed × 13-method × 4-scenario benchmark (`H1, H2, H4 SUPPORTED; H3 UNCLEAR at B=10`), 240-trial MuJoCo GT check | [`04_phase4_benchmark_showcase.mp4`](./phase-4/videos/04_phase4_benchmark_showcase.mp4) |
| [`phase-5/`](./phase-5/) | Complete | Stage 2 joint 2D $(\kappa, m)$ posterior & unified EIG (`96.0%` Cause-ID vs. `66.0%` passive, `MAE(m)=12 g`) | [`05_stage2_joint_diagnosis.mp4`](./phase-5/videos/05_stage2_joint_diagnosis.mp4) |
| [`phase-6/`](./phase-6/) | Complete | Single-command reproducer, 5 auto-generated LaTeX `booktabs` tables, negative results & zero-leakage audit, final Word docs | [`06_cameo_r_full_demo_reel.mp4`](./phase-6/videos/06_cameo_r_full_demo_reel.mp4) |

## Key Headline Results

* **Stage 1 Calibration (`n = 272` valid noisy MuJoCo trials):** $\eta = 1.0917 \pm 0.0242$, $\tau = 0.0989 \pm 0.0149$, held-out accuracy `91.2%`, 5-bin ECE `0.0352` (`5-fold OOF ECE = 0.0297`).
* **Stage 1 Multi-Seed Benchmark (`sudden_wear`, $\kappa = 0.50$, 25 held-out seeds, 200 memories/bank):**
  * **H1 SUPPORTED:** Unsafe reuse drops from `23.50%` (`Semantic-Only`) to **`0.33%`** (`Full CAMEO-R`), $\Delta = -23.17\%$ `[-23.63, -22.72]`.
  * **H2 SUPPORTED:** False invalidation drops from `47.71%` (`Dependency-Reset`) to **`3.95%`** (reuses `147.5` vs `80.0` of 200), $\Delta = -43.76\%$ `[-44.47, -43.06]`.
  * **H3 UNCLEAR (at `B=10`):** EIG (`0.33%`) and Random (`0.31%`) both saturate by 10 probes; at **`B=1`**, EIG beats Random strongly (`0.05%` vs `1.79%`).
  * **H4 SUPPORTED (`model_mismatch`):** Full CAMEO-R (`0.78%` unsafe) beats `No Records` (`1.44%`, $\Delta = -0.66\%$ `[-1.08, -0.25]`) and even `Oracle (True κ)` (`3.31%`).
* **Stage 2 Joint $(\kappa, m)$ Diagnosis (100 episodes/strategy, `B = 5` probes):**
  * Cause-ID accuracy: **`96.0%`** (`Active 2D EIG`) vs. `66.0%` (`Passive`, `+30.0% [+19.6, +40.4]`) and `74.0%` (`Random`, `+22.0% [+12.4, +31.6]`).
  * Parameter error: `MAE(κ) = 0.050`, **`MAE(m) = 0.012 kg`** (`12 g`).

## Non-Negotiable Physics & Integrity Rules

1. **Pad Contact Priority:** `gripper0_right_finger1_pad_collision` and `gripper0_right_finger2_pad_collision` set `geom_priority = 1` and `geom_friction[pad_id, 0] = kappa * object_mu`.
2. **Grip Force Clamping:** `actuator_forcelimited = 1`, `actuator_forcerange = [-actual_force, actual_force]`; normal forces measured via `mujoco.mj_contactForce`.
3. **Zero Information Leakage:** Confirmed via static audit in [`phase-6/scripts/reproduce_all.py`](./phase-6/scripts/reproduce_all.py) (`0` ground-truth parameter reads inside `diagnosis/` or `memory/`).
