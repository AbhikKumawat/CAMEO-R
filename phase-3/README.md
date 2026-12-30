# Phase 3 — Core CAMEO-R Modules & Closed-Loop MuJoCo Recovery

Implements all Stage 1 CAMEO-R modules strictly following the attached Research Proposal PDF (Eqs. 1–11 and Algorithm 1), with individual unit tests passing for every module and an end-to-end closed-loop recovery run in MuJoCo (`Franka Panda`) with **zero ground-truth $\kappa$ leakage**.

## Contents

- `diagnosis/__init__.py`, `diagnosis/posterior.py` — 141-point spike-and-slab prior ($h=0.2, \kappa_{\min}=0.3$), calibrated logistic outcome model ($\eta=1.0917, \tau=0.0989$), exact recursive Bayesian update, and leave-memory-out $\mathcal{D}_{-i}$ computation (PDF Eqs. 2–5).
- `diagnosis/probes.py` — Binary-entropy Expected Information Gain (EIG) probe selector strictly over $\mathcal{U}_{\text{safe}}$ and unified probe trigger rule (PDF Eqs. 10–11).
- `memory/__init__.py`, `memory/store.py` — Versioned episode repository (`Episode`, `EpisodeStore`), deterministic local embeddings, FAISS `IndexFlatIP` cosine retrieval, and history-preserving version forking (PDF Eq. 1).
- `memory/eligibility.py` — Beta moment-matching lower $\delta$-quantile reuse check ($n_{\max}=50, \delta=0.1, p_{\min}=0.8$), calibrated range $\mathcal{X}_{\text{cal}}$ check, and fragile crush-limit guard (PDF Eqs. 6–8).
- `memory/revision.py` — Expected success loss $d_i$, non-destructive review flagging ($\tau_d=0.1$; flat push $= 0.0000$), and confirmed-wear version forking ($P(\kappa < 0.9) \ge 0.95$) (PDF Eq. 9).
- `scripts/run_loop.py` — Full closed-loop MuJoCo execution (PDF Algorithm 1), live posterior-inset video recorder, and 3-panel diagnostic figure generator.
- `videos/03_cameo_r_probe_and_recovery.mp4` — End-to-end recovery demo (`652` frames, `3.23 MB`, live `P(κ|D)` histogram inset).
- `results/phase3_unit_tests.txt` — All 5 module unit-test outputs.
- `results/phase3_verification.txt` — Closed-loop terminal log.
- `results/phase3_closed_loop.json` — Raw trace of probes, posterior updates, eligibilities, and losses.
- `results/phase3_closed_loop.png` — 3-panel diagnostic figure (belief convergence, Beta eligibility, selective revision).
- `docs/CAMEO-R_Code_Documentation.docx` — Living technical documentation updated through Phase 3 (`626.5 KB`).

## Closed-Loop Run Summary (Hidden Simulator $\kappa = 0.40$, Eval Only)

| Step | Event | Key Numbers |
|---|---|---|
| 1 | Top FAISS hit reused (`mem_fragile_slip`, `F=7.0 N`, `μ=0.45`) | `success=0`, `dz=-0.010 m` → `E[κ]=0.620`, `P(wear)=0.824` |
| 2 | Active EIG Probe #1 (`probe_F6.5`, `EIG=0.612 bits`) | `y=0` (slip) → `E[κ]=0.452 ± 0.101`, `P(wear)=1.000` |
| 3 | Active EIG Probe #2 (`probe_F8.5`, `EIG=0.440 bits`) | `y=1` (noisy borderline lift) → `E[κ]=0.524 ± 0.086`, `P(wear)=1.000` |
| 4 | Selective Revision & Fork (`P(κ<0.9)=1.000`) | Flagged/forked: `mem_fragile_slip` (`d=0.912, v2`), `mem_low_force_box` (`d=0.855, v2`). Unflagged (`v1`): `mem_fragile_patch` (`d=0.027`), `mem_high_force_block` (`d=0.000`), `mem_flat_push` (`d=0.000`) |
| 5 | Safe Recovery (`mem_fragile_patch`, `F=8.5 N`, `μ=0.85`) | `q_0.1=0.925 ≥ 0.80` → **`success=1`, `dz=+0.170 m`, `pad_Fn=20.90 N`** |

![Phase 3 Closed-Loop Diagnostic](results/phase3_closed_loop.png)
