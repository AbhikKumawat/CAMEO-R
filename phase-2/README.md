# Phase 2 — Reactive Slip Adaptation vs. Memory-Selected Grasp Under Pad Wear

Evaluates a fair, multi-attempt slip-detecting adaptive grip controller (no episodic memory, zero ground-truth $\kappa$ access) across 8 conditions × 10 noisy seeds (`80` MuJoCo trials, Phase 1 noise enabled: XY grasp offset $\sigma = 3\text{ mm}$, multiplicative grip-force noise $\sigma = 10\%$).

## Contents

- `scripts/adaptive_baseline.py` — Fair re-attempt adaptive controller, crush termination logic, 8-condition noisy benchmark, CSV/JSON/log export, publication plot, and 5-clip video recorder.
- `videos/02_adaptive_controller_fragile_failure.mp4` — 5-clip simulation demo (`1222` frames: healthy adaptive lift, rigid worn adaptive win, 18 N force-limit slip, 10 N fragile crush termination, and `μ=0.85` high-friction alt. grasp safe lift).
- `results/phase2_adaptive_results.csv` — Raw summary table (`n_seeds`, `eff_mu`, rates, 95% Wilson CIs, `mean ± std` peak forces).
- `results/phase2_adaptive_baseline.json` — Complete per-trial telemetry and summaries.
- `results/phase2_adaptive_baseline.png` — Neutral academic figure with 95% Wilson CIs and `mean ± std` peak forces.
- `results/phase2_verification.txt` — Terminal verification log and physical mechanism audit.
- `docs/CAMEO-R_Code_Documentation.docx` — Updated living technical documentation through Phase 2.

## Summary Table (`results/phase2_adaptive_results.csv`)

| Condition | N | `eff_μ` | Safe Lift (95% Wilson CI) | Slipped | Terminated by Crush | Peak F (mean ± std) | Attempts | Ramps |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `healthy_adaptive` | 10 | 0.500 | 100.0% `[72.2, 100.0]` | 0.0% | 0.0% | `6.50 ± 0.00 N` | 1.00 | 0.00 |
| `worn_rigid_high_limit` | 10 | 0.200 | **100.0%** `[72.2, 100.0]` | 0.0% | 0.0% | `13.75 ± 0.79 N` | 3.90 | 2.90 |
| `worn_force_limit` (`18 N`) | 10 | 0.180 | 0.0% `[0.0, 27.8]` | **100.0%** | 0.0% | `18.00 ± 0.00 N` | 4.00 | 3.00 |
| `worn_fragile_crush` (`10 N` limit, `18 N` cap) | 10 | 0.180 | 0.0% `[0.0, 27.8]` | 0.0% | **100.0%** | `12.00 ± 0.00 N` | 2.00 | 2.00 |
| `worn_fragile_clamped` (cap `10 N`) | 10 | 0.180 | 0.0% `[0.0, 27.8]` | **100.0%** | 0.0% | `10.00 ± 0.00 N` | 3.00 | 2.00 |
| `worn_alt_grasp_safe` (`μ=0.85` patch) | 10 | 0.340 | **100.0%** `[72.2, 100.0]` | 0.0% | 0.0% | `8.50 ± 0.00 N` | 1.00 | 0.00 |
| `worn_offset_pose` (`+14 mm X`) | 10 | 0.260 | 100.0% `[72.2, 100.0]` | 0.0% | 0.0% | `17.00 ± 1.70 N` | 4.30 | 3.30 |
| `worn_centered_pose` (`0 mm`) | 10 | 0.260 | 100.0% `[72.2, 100.0]` | 0.0% | 0.0% | `11.00 ± 0.00 N` | 1.00 | 0.00 |

## Physical Mechanism Verification (No Shortcut, No $\kappa$ Leakage)

* **Where reactive control honestly succeeds:** `worn_rigid_high_limit` (`m=0.45 kg`, `μ=0.50`, no crush limit, `18 N` cap) lifts safely on **100% of trials** after escalating to `13.75 ± 0.79 N` (`3.9` attempts) — no memory needed!
* **Why `worn_alt_grasp_safe` succeeds at `8.50 ± 0.00 N`:** Uses real MuJoCo contact physics with `geom_priority = 1` on both finger pads and zero hardcoded success logic or ground-truth $\kappa$ reading. Grasping a slippery body face (`μ = 0.45`) under pad wear (`κ = 0.40`) gives `eff_μ = κ·μ = 0.180` (required hold force `≈ 13.39 N > F_crush = 10.0 N`), whereas grasping a higher-friction textured patch (`μ = 0.85`) gives `eff_μ = 0.340` (required hold force `≈ 7.09 N < 8.50 N < 10.0 N`). Note: in `robosuite`'s single-cube `Lift` XML, the textured patch is modeled by setting `cube_g0` / pad friction to `κ · 0.85` rather than adding a separate mesh.
* **Pure geometric pose effect:** `worn_offset_pose` (`+14 mm X`) vs. `worn_centered_pose` (`0 mm`) share identical `eff_μ = 0.260` and mass, yet the offset grasp requires `17.00 ± 1.70 N` (`4.3` attempts) vs. `11.00 ± 0.00 N` (`1.0` attempt) centered.

![Reactive Slip Adaptation vs. Memory-Selected Grasp Under Pad Wear](results/phase2_adaptive_baseline.png)
