# Phase 5 (Stage 2) — Joint 2D Belief over $\theta = (\kappa, m)$

Extends CAMEO-R from 1D gripper friction wear ($\kappa$) to **joint 2D Bayesian inference** over $\theta = (\kappa, m)$ (`71 × 61 = 4,331` states) with a factorized spike-and-slab prior and exact unified mutual-information EIG (in bits) comparing:

1. **Gentle wrist-force lift probe** ($w_z = m g + \mathcal{N}(0, 0.45^2)$) — isolates object mass $m$.
2. **Known reference-object grasp probe** ($m_{\text{ref}}=0.50\text{ kg}, \mu_{\text{ref}}=0.70$) — isolates gripper wear $\kappa$.
3. **Target-object grasp outcome** — ambiguous ridge over $\kappa / m$.

## Contents

- `diagnosis/joint_posterior.py` — 2D discrete grid posterior, factorized spike-and-slab prior, unified binary + continuous differential MI EIG selector, and 4-regime classifier (`healthy`, `wear_only`, `mass_only`, `simultaneous`).
- `scripts/eval_stage2.py` — 25 held-out seeds × 4 regimes (`100` episodes/strategy, `B = 5` probes) comparing `Passive Grasp Only`, `Random Safe Probes`, and `Active 2D EIG`.
- `scripts/record_phase5_video.py` — Live MuJoCo demo recorder with real-time 2D $P(\kappa, m)$ heatmap inset.
- `videos/05_stage2_joint_diagnosis.mp4` — Simultaneous change disambiguation & safe recovery demo (`839` frames, `4.01 MB`).
- `results/phase5_stage2_summary.csv` — Summary metrics per strategy and regime.
- `results/phase5_stage2_results.json` — Raw benchmark summaries and paired 95% CIs.
- `results/phase5_verification.txt` — Terminal benchmark log and gate verdict.
- `results/phase5_2d_disambiguation.png` — 3-panel posterior contour progression.
- `results/phase5_stage2_results.png` — 2×2 cause-ID, parameter MAE, and memory decision benchmark figure.
- `docs/CAMEO-R_Code_Documentation.docx` — Complete living technical documentation through Phase 5.

## Benchmark Summary (`25 seeds × 4 regimes = 100 episodes/strategy, B = 5 probes`)

| Strategy | Cause-ID% | MAE($\kappa$) | MAE($m$) | MemAcc% | Unsafe% | FInval% |
|---|---:|---:|---:|---:|---:|---:|
| `Passive Grasp Only` | 66.0% | 0.143 | 0.142 kg | 83.09% | 1.72% | 23.65% |
| `Random Safe Probes` | 74.0% | 0.100 | 0.102 kg | 87.47% | 2.58% | 17.18% |
| **`Active 2D EIG`** | **96.0%** | **0.050** | **0.012 kg** | **90.51%** | **2.11%** | **14.46%** |

* **Paired 95% CI (Active 2D EIG − Passive Grasp Only):** **`+30.0%` `[+19.6, +40.4]`**
* **Paired 95% CI (Active 2D EIG − Random Safe Probes):** **`+22.0%` `[+12.4, +31.6]`**
* **Phase 5 Gate: PASS.**

![Stage 2 Posterior Disambiguation](results/phase5_2d_disambiguation.png)
![Stage 2 Multi-Seed Results](results/phase5_stage2_results.png)
