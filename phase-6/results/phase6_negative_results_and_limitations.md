# Negative Results, Scientific Limitations & Integrity Audit

This document transparently reports negative/inconclusive findings, baseline wins, simulator caveats, and modeling assumptions across CAMEO-R Stages 1 and 2 (`phase-0` through `phase-6`).

## 1. Negative & Inconclusive Results

1. **H3 (`UNCLEAR` at probe budget `B = 10`):**
   - At the pre-specified Stage 1 budget `B = 10`, `Full CAMEO-R (EIG)` achieved `0.33%` unsafe reuse vs. `0.31%` for `CAMEO-R (Random)` (paired `Δ = +0.01%`, 95% CI `[-0.56, +0.59]`). Both strategies saturate near the Bayes floor once 10 safe probes are executed.
   - **Important nuance:** On the same probe-efficiency curve at **`B = 1` probe**, EIG reduces unsafe reuse from `2.34%` to **`0.05%`** (`97.92%` decision accuracy) compared to `1.79%` (`95.58%` accuracy) for Random probes — demonstrating strong early-probe efficiency rather than an asymptotic gain at large budgets.
2. **Where `CAMEO-R (No Probes)` matches `Full CAMEO-R`:**
   - In the Phase 4 `sudden_wear` bank evaluation, `CAMEO-R (No Probes)` achieved `0.03%` unsafe reuse (`91.5%` task success) because passive deployment provided 10 grasp observations plus 3 per-memory post-change records. Active probing is most critical **before** executing risky deployments on fragile objects or under tight trial budgets (`B = 1–3`).
3. **Strong Baseline Win — Reactive Adaptive Grip Control (`Adaptive-Grip`):**
   - On rigid worn objects with sufficient force headroom (`Phase 2: worn_rigid_high_limit`), a reactive slip-detecting controller achieves **`100%` safe lift (`13.75 ± 0.79 N`, `3.9` attempts) without any episodic memory**.
   - In Phase 4 `sudden_wear`, `Adaptive-Grip` reaches **`90.7%` task success** — nearly matching `Full CAMEO-R` (`91.3%`) — though it incurs **`5.8` fragile crushing safety violations per 200-episode bank** (`0.0` for CAMEO-R).

## 2. Simulator & Modeling Limitations

1. **Low-Force Gripper Actuator Deadzone (`F_cmd < 3.5 N`):**
   - Internal Panda finger-joint resistance caused `8/11` trials with realized force `F_act < 2.5 N` to record `measured_pad_fn = 0.00 N`. We excluded `28/300` raw calibration trials below `3.5 N` and explicitly bounded $\mathcal{X}_{\text{cal}}$.
2. **Single-Cube Friction Patch Modeling (`robosuite` `Lift`):**
   - High-friction grasp patch alternatives (`μ = 0.85` vs. slippery face `μ = 0.45`) are modeled via contact friction properties on the `Lift` cube rather than separate multi-material meshes. Pure geometric offset sensitivity (`+14 mm X` vs. `0 mm` at identical `eff_μ = 0.260`) was verified separately in Phase 2 (`17.00 ± 1.70 N` vs. `11.00 ± 0.00 N`).
3. **Cross-Process `cube_size` Variation:**
   - `robosuite`'s `Lift` environment slightly randomizes cube dimensions per `suite.make()` call, which can cause rare borderline replay differences across worker processes (`seed=1292` in Phase 1).
4. **Fast Precomputed Ground Truth in Phase 4:**
   - The 200-memory × 4-scenario ground truth (`50` repeats/memory) uses the MuJoCo-calibrated stochastic kernel rather than `40,000` live MuJoCo episodes (~5 hours on laptop CPU). Validity was cross-checked directly against **240 live noisy MuJoCo Panda trials** (`MAE = 0.035`, `91.7% [11/12]` agreement at `p ≥ 0.80`).
5. **Static-Parameter Assumption & Unmodeled Extensions:**
   - Stage 1 assumes static sudden pad wear ($\kappa$) and Stage 2 adds object mass ($m$). Gradual continuous wear, surface-friction shifts ($\mu$) decoupled from $\kappa$ (Stages 3–4), non-cube geometries, continuous slip counterfactuals, and real Franka Panda hardware validation remain future work.
6. **Simplified Literature Baselines:**
   - `MemoGuard-Style*` and `PhysMem-Style*` are transparent, simplified Stage 1 rule implementations inspired by the cited papers — not full reproductions of the original navigation/VLM systems.

## 3. Zero-Leakage Integrity Audit

Static audit (`scripts/reproduce_all.py`) confirms `0` references to ground-truth `true_kappa`, `true_mass`, or `ground_truth_stage1` anywhere inside `diagnosis/` or `memory/`. All beliefs, eligibility checks, selective revisions, and EIG probe selections receive strictly observable task contexts, commanded actions, binary grasp outcomes, and noisy wrist load measurements.
