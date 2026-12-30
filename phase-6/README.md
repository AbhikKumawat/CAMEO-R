# Phase 6 — Reproducibility, Integrity Audit, LaTeX Tables & Final Demo Reel

Completes the **"Done Means"** checklist from the CAMEO-R research roadmap:

- [x] One command reproduces/verifies every results table (`scripts/reproduce_all.py`).
- [x] All baselines run on identical held-out trials and probe budgets (`phase-4/scripts/run_eval.py`).
- [x] Every figure and LaTeX table (`results/paper_tables.tex`) is auto-generated from saved raw JSON/CSV artifacts.
- [x] Negative results, inconclusive hypotheses (`H3` at `B = 10`), baseline wins (`Adaptive-Grip` on rigid worn objects), and simulator limits are transparently documented (`results/phase6_negative_results_and_limitations.md`).
- [x] Zero-leakage static audit confirms `0` ground-truth parameter reads inside `diagnosis/` or `memory/`.
- [x] Short demo reel shows healthy grasp → sudden wear failure → active EIG diagnosis & safe recovery (`videos/06_cameo_r_full_demo_reel.mp4`).

## Contents

- `scripts/reproduce_all.py` — Single-command verifier (`--mode verify`) and full re-runner (`--mode full`).
- `scripts/export_latex_tables.py` — Exports 5 publication-ready `booktabs` LaTeX tables from raw CSV/JSON.
- `scripts/record_phase6_reel.py` — Renders the final 3-act summary demo reel.
- `results/phase6_reproduction_report.txt` — Unified audit report (`26/26` artifacts OK, zero-leakage PASS).
- `results/paper_tables.tex` — Auto-generated LaTeX tables for workshop/conference manuscript.
- `results/phase6_negative_results_and_limitations.md` — Candid negative results, baseline wins, and limitations.
- `videos/06_cameo_r_full_demo_reel.mp4` — Final compact summary reel (`844` frames, `42.2 s`, `3.49 MB`).
- `docs/CAMEO-R_Code_Documentation.docx` — Complete final living Word documentation covering Phases 0–6.

## Quick Verification Command

```powershell
.\venv\Scripts\python.exe scripts\reproduce_all.py          # instant audit + print all tables
.\venv\Scripts\python.exe scripts\reproduce_all.py --mode full  # re-run unit tests, evals & LaTeX export
```
