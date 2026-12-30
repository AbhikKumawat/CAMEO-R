# Phase 0 — Workspace Bootstrap & Physics Verification

Bootstraps the native Windows Python 3.11 environment (`mujoco==3.9.0`, `robosuite==1.5.2`, `numpy==1.26.4`, `scipy`, `matplotlib`, `faiss-cpu`, `opencv-python`, `python-docx`) and verifies the mandatory MuJoCo pad-friction priority constraint on the Franka Panda gripper.

## Contents

- `scripts/test_grasp.py` — Runs healthy ($\kappa = 1.0$) vs. worn ($\kappa = 0.4$) fixed-yaw lift checks (`0.5 kg`, $\mu = 0.50$, $F = 10.0\text{ N}$, `geom_priority = 1`) and renders `videos/01_healthy_vs_worn_lift.mp4`.
- `videos/01_healthy_vs_worn_lift.mp4` — Side-by-side simulation demo (`kappa=1.0` lifts vs. `kappa=0.4` slips).
- `results/phase0_verification.txt` — Recorded terminal verification output.

## Verification Result

```text
kappa=1.00 | r=2.04 | success=True  | lift_dz=+0.168 m | peak_pad_Fn=20.01 N
kappa=0.40 | r=0.82 | success=False | lift_dz=-0.010 m | peak_pad_Fn=21.74 N
Phase 0 Gate: PASS (kappa=1.0 lifts=True, kappa=0.4 slips=True)
```
