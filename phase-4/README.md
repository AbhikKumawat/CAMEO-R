# Phase 4 — Fair Multi-Seed Stage 1 Benchmark (25 Held-Out Seeds, H1–H4)

Evaluates 13 methods (including simplified MemoGuard-style\* and PhysMem-style\* rules, Phase 2's reactive `Adaptive-Grip` baseline, Global/Dependency resets, 3 CAMEO-R ablations, and `Oracle`) on a 200-memory healthy bank (`120` friction-dependent grasps, `80` friction-independent flat pushes) across 4 scenarios (`stable`, `sudden_wear`, `similar_objects_diff_friction`, `model_mismatch`) using **25 held-out seeds (`5000–5024`)**, frozen validation thresholds (`4000–4004`), and identical probe budgets (`B = 10`).

## Contents

- `scripts/precompute_gt.py` — Builds the 200-memory bank, precomputes 50-repeat GT validity per scenario via `multiprocessing` (`data/` git-ignored), and runs a **240-trial live MuJoCo spot-check validation**.
- `scripts/run_eval.py` — Single-command reproducible benchmark across all 13 methods × 4 scenarios × 25 held-out seeds + H3 probe-efficiency curve (`B = 0..10`) + paired 95% Student-$t$ CIs + H1–H4 verdicts.
- `scripts/record_phase4_video.py` — Renders the 4-clip Phase 4 showcase video comparing `Semantic-Only`, `Adaptive-Grip`, `Dependency-Reset`, and `Full CAMEO-R (EIG)` in live MuJoCo with 25-seed metrics overlaid.
- `videos/04_phase4_benchmark_showcase.mp4` — 4-clip benchmark showcase demo (`594` frames, `2.89 MB`).
- `results/phase4_gt_validation.txt` — Live MuJoCo validation table (`MAE = 0.035`, **`91.7% [11/12]`** agreement at `p ≥ 0.80`).
- `results/phase4_frozen_config.json` — Frozen validation hyperparameters.
- `results/phase4_benchmark_summary.csv` — Raw summary metrics across all 52 `(scenario, method)` pairs.
- `results/phase4_benchmark_results.json` — Complete per-seed metrics, paired 95% CIs, H1–H4 verdicts, and H3 probe curve.
- `results/phase4_verification.txt` — Terminal benchmark summary and hypothesis verdicts.
- `results/phase4_benchmark_main.png` — 2×2 publication figure (frontier, task success vs. reused, H3 curve, H4 mismatch).
- `results/phase4_scenario_breakdown.png` — Scenario-by-scenario breakdown across all 4 scenarios.
- `docs/CAMEO-R_Code_Documentation.docx` — Living technical documentation updated through Phase 4 (`1.12 MB`).

## Hypothesis Verdicts (Paired 95% Student-$t$ CI, `n = 25` Held-Out Seeds)

| Hyp. | Verdict | Paired $\Delta$ `[95% CI]` | Evidence |
|---|---|---|---|
| **H1** | **SUPPORTED** | `-23.17%` `[-23.63, -22.72]` | Unsafe reuse vs. `Semantic-Only` (`sudden_wear`: `0.33%` vs. `23.50%`) |
| **H2** | **SUPPORTED** | `-43.76%` `[-44.47, -43.06]` | False invalidation vs. `Dependency-Reset` (`3.95%` vs. `47.71%`; reuses `147.5` vs. `80.0` of 200) |
| **H3** | **UNCLEAR** | `+0.01%` `[-0.56, +0.59]` | At `B = 10` both EIG (`0.33%`) and Random (`0.31%`) saturate near zero; at `B = 1`, EIG strongly beats Random (`0.05%` vs. `1.79%`) |
| **H4** | **SUPPORTED** | `-0.66%` `[-1.08, -0.25]` | Unsafe reuse vs. `No Records` (`model_mismatch`: `0.78%` vs. `1.44%`; even beats `Oracle` `3.31%`) |

## Key Method Results — `sudden_wear` ($\kappa = 0.50$)

| Method | Succ% | Unsafe% | FInval% | Reused (`/200`) | Probes | Violations | ECE% |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Semantic-Only` | 80.2 | 23.50 | 0.00 | 200.0 | 0.0 | 0.0 | 18.50 |
| `Adaptive-Grip` | 90.7 | 23.50 | 0.00 | 200.0 | 0.0 | **5.8** | 12.84 |
| `MemoGuard-Style*` | 90.1 | 2.53 | 10.20 | 141.0 | 0.0 | 0.0 | 6.53 |
| `PhysMem-Style*` | 90.4 | 7.12 | 0.76 | 164.2 | 10.0 | 0.0 | 7.43 |
| `Global-Reset` | 73.6 | 0.00 | 100.00 | 0.0 | 0.0 | 0.0 | 76.50 |
| `Dependency-Reset` | 82.2 | 0.00 | 47.71 | 80.0 | 0.0 | 0.0 | 38.50 |
| `CAMEO-R (No Probes)` | 91.5 | 0.03 | 3.48 | 147.7 | 0.0 | 0.0 | 6.80 |
| `CAMEO-R (No Records)` | 91.3 | 0.27 | 4.18 | 147.0 | 10.0 | 0.0 | 6.91 |
| `CAMEO-R (Random)` | 91.2 | 0.31 | 4.42 | 146.7 | 10.0 | 0.0 | 7.76 |
| **`Full CAMEO-R (EIG)`** | **91.3** | **0.33** | **3.95** | **147.5** | **10.0** | **0.0** | **6.91** |
| `Oracle (True κ)` | 91.6 | 0.00 | 1.31 | 151.0 | 0.0 | 0.0 | 8.04 |

*\*Simplified MemoGuard-style and PhysMem-style baselines are our Stage 1 implementations. Ground-truth evaluation uses the MuJoCo-calibrated stochastic kernel validated against 240 live MuJoCo noisy Panda trials (`MAE = 0.035`, `91.7%` agreement).*

![Phase 4 Main Benchmark](results/phase4_benchmark_main.png)
![Phase 4 Scenario Breakdown](results/phase4_scenario_breakdown.png)
