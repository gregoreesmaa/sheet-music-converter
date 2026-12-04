# PLAN — EXP-U08: Sub-Millisecond Staff-Relative Semantic Rasterizer + 1D-DTW Analysis-by-Synthesis RLVR (SA-AbS) (`2026-12-04T03-45-exp-u08-sa-abs-rasterizer-dtw-rlvr`)

- **Experiment ID:** `EXP-U08` (`2026-12-04T03-45-exp-u08-sa-abs-rasterizer-dtw-rlvr`)
- **Tier:** Tier 3 — Next-Gen Label-Free RLVR / ReST^EM Beyond Syntax (**10-min diagnostic gate READY NOW**)
- **Status:** `PLANNED (READY — 10-min Gate)`
- **Baseline Commit:** `ad24f75`
- **Dependencies:** Phase 0 (10-min Spearman `ρ >= 0.70` gate): `suite31_hw` + `EXP-L1 400` predictions (READY NOW); Phase 1 (RLVR training): `iter23_s2 2k` EMA / `EXP-L3`

## 1. Hypothesis & Mechanism

Current unlabeled RLVR (`EXP-L1`/`EXP-L2`/`EXP-L3`) can only verify **syntax** (`mscz-rs` bar-math, token grammar, system completeness) on unlabeled pages — it cannot tell whether a syntactically valid measure actually matches the **pitches, notehead density, stems, and barlines** drawn on the manuscript! Full Verovio/MuseScore rendering is too slow (`~500 ms/rollout`) and misses handwritten x-spacing jitter. **EXP-U08 (`SA-AbS`)** breaks this barrier:
1. **Sub-Millisecond Staff-Relative Semantic Rasterizer (`< 1 ms/rollout`):** In-process NumPy/PyTorch/Cython rasterizer that converts predicted `bekern` tokens into a canonical **staff-relative semantic feature strip** (per-staff vertical pitch-line occupancy, notehead/stem/barline density, ink-mass profile) in `< 1 ms` per rollout.
2. **1D-DTW Alignment + Ink-Mass Conservation:** Extract the corresponding staff-relative ink profile from the **Sauvola-binarized unlabeled HW image** (using detected staff lines), align predicted vs observed x-profiles via **1D Dynamic Time Warping (`1D-DTW`)** (handling arbitrary handwritten horizontal spacing stretch!), and compute a continuous visual-fidelity reward combining DTW pitch-band correlation + **ink-mass conservation** (penalizing hallucinated or dropped notes).
3. **Plug Into `EXP-L4` Dr. GRPO & `N=8` MBR:** Use `r_sa_abs` both as a label-free dense reward inside Dr. GRPO on unlabeled HW pages AND as a zero-train reranker for `N=8` Minimum Bayes Risk (`MBR`) decoding. *(Optional Phase 2: `SimCycle` & `Neural-AbS` frozen inverse renderer if `SA-AbS` clears the gate.)*

**Expected Impact:** Upgrades unlabeled RLVR from syntax-only to **pixel-grounded pitch & rhythm verification**, projecting **`+8–14 pp` HW F1** and **`CFR_HWM < 12%`**.

## 2. Platform Chosen & Rationale

- **Phase 0 (Mandatory 10-Min Diagnostic Gate):** **Local CPU / RTX 4080 SUPER** (`~10 min`, `$0`) — compute Spearman rank correlation $\rho$ between `r_sa_abs` and ground-truth `Note F1` across `N=8` candidate rollouts per page on `suite31_hw` HW pages.
- **Phase 1 (Full Dr. GRPO RLVR):** **Colab H100 -> A100** (`~5–9 h`, `~80–90 CU`, strictly zero L4 fallback).

## 3. Identifiers for Follow-Up Queries

- **Local Phase-0 Gate Dir:** `D:\tmp\exp-u08-sa-abs-gate\`
- **Colab Session (Phase 1):** `exp-u08-sa-abs-rlvr`
- **Hugging Face Repo (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-04T03-45-exp-u08-sa-abs-rasterizer-dtw-rlvr.json`
  - Phase-0 correlation JSON: `evals/2026-12-04T03-45-exp-u08-sa-abs_phase0_spearman.json`
  - Checkpoints: `checkpoints/exp_u08_sa_abs_rlvr/`
  - Eval JSON: `evals/2026-12-04T03-45-exp-u08-sa-abs-rasterizer-dtw-rlvr_eval.json`

## 4. Required Training & Eval Data

- **Phase 0 Gate Data:** `suite31_hw` `HW11_valid` pages (`clean` + `photo`) + `N=8` sampled rollouts from `EXP-L1 400` / `iter23_s2 2k`.
- **Phase 1 RLVR Data:** `datasets/exp_l2b/exp_l2b_labeled_curriculum.tar` + `datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar` (and expanded commercial-allowlist RISM HW shards).

## 5. Exact Launch Command & Hyperparameters

```powershell
# Phase 0 (10-min MANDATORY gate): Spearman rho(r_sa_abs, GT Note F1) >= 0.70 + <1 ms/rollout
.\.venv\Scripts\python.exe -u tmp-train/mvd/exp_u08_sa_abs_gate.py `
  --ckpt D:\tmp\exp-l1-400\step_000400.pt `
  --manifest data-gen/score-corpus/suite31/suite31_hw_manifest.json `
  --num-rollouts 8 --sauvola-window 25 --dtw-band-frac 0.15 `
  --out-dir D:\tmp\exp-u08-sa-abs-gate

# Phase 1 (ONLY if Phase 0 passes rho >= 0.70): Dr. GRPO with SA-AbS reward on Colab H100/A100
.\.venv\Scripts\python.exe -u tmp-train/mvd/train_grpo_rlvr.py `
  --init-from D:\tmp\iter23_s2\step_002000_ema.pt `
  --dr-grpo --sa-abs-reward-weight 0.45 --sa-abs-ink-mass-weight 0.15 `
  --steps 800 --milestones 200,400,600,800 `
  --bf16 --save-every-minutes 5.0 `
  --out-dir D:\tmp\mvd-runs\exp-u08-sa-abs-rlvr
```

## 6. 5-Minute Checkpointing & Resume Plan

- Phase 1 saves rolling checkpoints every `5.0 min` (`--save-every-minutes 5.0`) atomically and pushes every milestone (`200/400/600/800`) + rolling `latest.pt` to HF `checkpoints/exp_u08_sa_abs_rlvr/` with automatic HF resume on Colab VM restart.

## 7. Evaluation Gate & Decision Tree

- **Phase 0 Kill Gate (HARD, 10 min):** Within-page Spearman rank correlation $\rho(r_{\text{SA-AbS}}, \text{GT Note F1}) \ge 0.70$ on `HW11_valid` AND runtime `< 1.5 ms/rollout` AND `N=8` MBR reranking beats greedy by `>= +1.5 pp` HW F1. **If Phase 0 fails (`ρ < 0.70`), DO NOT launch Phase 1 GPU RLVR!**
- **PROMOTE (Phase 1):** Beats champion `NS 54.86` with `HWM >= +4.0 Q`, `CFR_HWM < 12%`, `4/4` v0.2 & `24/24` v0.3 NC PASS → promote to champion & WebUI, and queue Phase 2 (`SimCycle` / `Neural-AbS`).
- **ITERATE:** Phase 0 lands `ρ ∈ [0.55, 0.69]` → refine Sauvola staff-line removal + vertical pitch-band Gaussian kernel width before re-running Phase 0.
- **DISCARD:** Phase 0 `ρ < 0.55` (insufficient visual discrimination on real HW) OR Phase 1 exhibits reward hacking (SA-AbS score rises while `HW11_valid` F1 drops) → discard and prioritize `EXP-U09`.
