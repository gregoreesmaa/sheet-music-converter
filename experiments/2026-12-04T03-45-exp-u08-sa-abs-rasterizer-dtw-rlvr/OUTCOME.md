# OUTCOME — EXP-U08: Sub-Millisecond Staff-Relative Semantic Rasterizer + 1D-DTW Analysis-by-Synthesis RLVR (SA-AbS) (`2026-12-04T03-45-exp-u08-sa-abs-rasterizer-dtw-rlvr`)

- **Verdict:** **`DISCARD`** (Phase-0 Hard Kill Gate failed on CPU — **saved ~80–90 Colab A100/H100 CU / 5–9 GPU hours**)
- **Date:** 2026-12-04
- **Implementation Commit:** `a1c28d6` (`tmp-train/mvd/sa_abs_verifier.py` + `tmp-train/mvd/test_sa_abs_verifier.py`, `4/4` pytest green in `0.33s`)
- **Correlation Artifact:** `D:\tmp\exp-u08-sa-abs-gate\phase0_spearman.json`

## 1. Phase-0 Gate Results (200 Real Historical HW Page-Candidate Pairs)

Evaluated `20` NorthStar v0.2 `HWM` pages (`10` clean + `10` photo) × `10` cached model predictions (`iter22_s2_2k`, `iter21_s2_2k`, `exp_l2b_200/400/600/800`, `exp_l2_800_no_overrun`, `iter19_s2_4k`, `exp_ssl01_step2000`, `exp_l2b_600_mbr_hires`):

| Metric | Measured | Gate Requirement | Pass? |
|---|---:|---:|:---:|
| **Within-page Spearman `ρ(R_SA_AbS, Strict Note F1)` (mean)** | **`+0.1636`** | `>= +0.70` (`ITERATE >= 0.55`) | **FAIL** |
| **Within-page Spearman `ρ(R_SA_AbS, Strict Note F1)` (median)** | **`+0.1030`** | `>= +0.70` | **FAIL** |
| **Within-page Spearman `ρ(R_SA_AbS, Q-score)` (mean)** | **`+0.1812`** | `>= +0.70` | **FAIL** |
| **Global Spearman `ρ(score, Strict Note F1)` (`n=200`)** | `+0.3495` | — | — |
| **Component `dtw_sim` vs `Strict Note F1`** | **`-0.0061`** | — | **ZERO SIGNAL** |
| **Component `bar_cons` vs `Strict Note F1`** | `-0.1497` | — | **NEGATIVE** |
| **Component `mass_cons` vs `Strict Note F1`** | `+0.1854` | — | Weak |
| **Component `sys_parity` vs `Strict Note F1`** | `+0.4039` | — | Only real signal |
| **10-Candidate SA-AbS Top-1 Rerank (`s_note`)** | **`0.3065`** (`-6.14 pp` vs `exp_l2b_600` `0.3679`; `iter22_s2_2k` `0.3225`; Oracle `0.4162`) | `>= +1.5 pp` vs greedy | **FAIL** |
| **CPU Rollout Latency (median)** | `4.14 ms` (`raster 3.42 ms` + `dtw 0.67 ms`; `extract 96.3 ms` once/page) | `< 1.5 ms` | Secondary |

## 2. Root-Cause Diagnosis

1. **Coarse 9-bin vertical projections cannot resolve pitch errors on real historical HW manuscripts:** After fixing initial dark-desk border masking, valley-splitting, and multi-staff vertical stacking (`<staff>` stacked vertically instead of concatenated horizontally), `sys_parity` rose from `-0.0298 -> +0.4039` and global `ρ` jumped `10×` (`+0.0339 -> +0.3495`), yet **`dtw_sim` remained `-0.0061`**. On real archival manuscripts (Beethoven Op.135, Mozart K.387/421/464, Schubert D.810, Schumann, Debussy), verso ink bleed-through, cursive slurs, cross-outs, handwritten annotations, curved/skewed staff lines, and 4-staff vertical crowding overwhelm any 9-bin staff-relative projection; it cannot resolve `±4 px` (`1/2`-staff-space) pitch shifts that dominate `Strict Note F1`.
2. **Only surviving signal (`sys_parity`) is redundant:** System-count consistency is already captured far more accurately by our neural `sys_count_head` + `struct_mbr.py`.

## 3. Verdict-Driven Action

- **DISCARD `EXP-U08` Phase 1 GPU RLVR** per `PLAN.md` §7 (`ρ < 0.55`). Do NOT launch Colab H100/A100 RLVR with `SA-AbS` reward (high risk of reward hacking against a `ρ ≈ 0` DTW signal).
- Reallocate GPU budget to higher-ROI verified paths: `EXP-U01` (interior GOLD Book-Propagate), `EXP-U02` (real-archival Beer–Lambert substrates), `EXP-U05` (M-PLM + Reverse-KL syntax lock), `EXP-L3` (Verifier-v23 structural Dr. GRPO), and `EXP-U09`.
