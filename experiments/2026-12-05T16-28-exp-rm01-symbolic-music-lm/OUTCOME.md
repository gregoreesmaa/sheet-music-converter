# Experiment Outcome: `EXP-RM-01` — Unified Bidirectional Symbolic `bekern-full` Music-LM ("Musical Plausibility" Reward Model)

- **Verdict:** **`DISCARD` FOR RLVR REWARD (`0 CU` Phase-0 Kill-Gate Stopped Before Any Colab RLVR Spend!)**
- **Checkpoint Trained & Audited:** `D:\tmp\exp-rm01-music-lm\best.pt` (`14.3M` params, `6,000/6,000` steps on Local RTX 4080S, `val_ppl = 1.499`, calibrated `20c_21c` `tau_floor = 1.6309`)
- **Measured Artifacts:** `D:\tmp\exp-rm01-music-lm\phase0_tier1_omr60_cpu.json`, `D:\tmp\exp-rm01-music-lm\phase0_tier23_cpu.json`

## Executive Summary
The `0 CU` 3-Tier Phase-0 kill-gate worked exactly as designed and **saved ~40+ Colab CU** by catching **LM simplicity bias** before any RLVR training:
- On real handwritten v0.3 HWM candidates (`413` pairs across `20` pages), **within-page raw Spearman `ρ` is NEGATIVE across all 3 aggregations (`-0.0584` to `-0.1607`)** — simpler, repetitive, diatonic OMR predictions score *lower* NLL than dense chromatic handwritten scores!
- **Partial Spearman `ρ(neg_nll, s_note | s_struct, parseable, bsvr)`** missed the `>= +0.20` gate on all 3 aggregations (`+0.1305` to `+0.1748`; clipped `r_lm` only `+0.0845` to `+0.0888`, non-significant `p > 0.07`).
- **Narrow Zero-CU Utility:** Only `max_bar_nll` passed Tier-3 LOPO-CV Top-1 reranking (`+1.68 pp` vs `S_struct`-only `0.4711 -> 0.4879`, `0/552` NC FP) as a single-bar extreme gibberish detector (already wired opt-in, default OFF, in `run_exp_inf04.py`).

## Complete 3-Tier Measured Results

### Tier 1 — Held-Out Synthetic OMR Perturbations (`val_pages.jsonl`, Stratified `<=18c` / `19c` / `20c_21c`)
| Perturbation | Full `n=240` GPU (`s_p95`, legacy 1-tok) | Realistic OMR-Physics `n=60` CPU (`s_p95`) | Realistic OMR-Physics `n=60` CPU (`mean_nll`) | Gate |
|---|---|---|---|---|
| **`wrong_accidental`** | `0.8369` | `0.8486` | **`0.9211`** | `>= 0.85` |
| **`diatonic_shift`** | `0.8357` | `0.7168` | `0.7418` | `>= 0.85` |
| **`wrong_clef_omr`** (clef + ±2 step shift) | — (`1-tok: 0.5666`) | `0.7100` (`1-tok: 0.5758`) | `0.7331` (`1-tok: 0.5419`) | `>= 0.85` |
| **`wrong_key_omr`** (key + scale-deg accids) | — (`1-tok: 0.5779`) | `0.6764` (`1-tok: 0.6125`) | `0.6564` (`1-tok: 0.5639`) | `>= 0.85` |
| **Overall AUROC (4 OMR classes)** | `0.7043` | `0.7380` | `0.7631` | **`>= 0.90` (FAIL)** |
| **`20c_21c` Era Gap (`σ`)** | `0.4036` | **`0.1459`** | **`0.1459`** | **`< 0.50` (PASS)** |

### Tier 2 & Tier 3 — Real v0.3 HWM Candidates (`413` Pairs / `20` Pages / `552` NC Checked = `0` FP)
| Aggregation | Within-Page Spearman `ρ` (`>= +0.40`) | Partial Spearman `ρ` (`>= +0.20, p<0.01`) | Clipped `r_lm` Partial `ρ` | Tier-2 | LOPO-CV Top-1 `s_note` vs `S_struct` (`0.4711`) | vs `exp_l3_400` (`0.4322`) | Tier-3 |
|---|---|---|---|---|---|---|---|
| **`s_p95`** | **`-0.0584`** (`r_lm: -0.0647`) | `+0.1748` (`p=3.6e-4`) | `+0.0845` (`p=0.086`) | **FAIL** | `0.4707` (**`-0.04 pp`**) | `+3.85 pp` | **FAIL** |
| **`mean_nll`** | **`-0.1607`** (`r_lm: 0.0000`) | `+0.1305` (`p=7.9e-3`) | `0.0000` (`p=1.000`) | **FAIL** | `0.4711` (**`0.00 pp`**) | `+3.89 pp` | **FAIL** |
| **`max_bar_nll`** | **`-0.0749`** (`r_lm: +0.0039`) | `+0.1590` (`p=1.2e-3`) | `+0.0888` (`p=0.072`) | **FAIL** | **`0.4879` (`+1.68 pp`)** | **`+5.57 pp`** | **PASS** (`0/552` NC FP) |

## Disposition
- **DISCARD for RLVR training** (keep `--music-lm-weight 0.0` default OFF in `train_grpo_rlvr.py`; do not spend Colab CU on LM-shaped RLVR rewards).
- **Retain `max_bar_nll` opt-in hook** in `run_exp_inf04.py` (`0 CU`) strictly as an optional extreme single-bar gibberish tie-breaker for offline BoN-4 reranking.
