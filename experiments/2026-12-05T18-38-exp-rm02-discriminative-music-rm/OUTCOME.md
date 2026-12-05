# OUTCOME — `EXP-RM-02` (`DiscriminativeMusicRM` Bidirectional Contrastive OMR-Error Reward Model)

- **Date:** 2026-12-05
- **Checkpoint:** `D:\tmp\exp-rm02-music-rm\best.pt` (`14.74M` params, warm-started from `EXP-RM-01` `val_ppl = 1.499`, best val at step `800 / 2,000`: **`val_pair_acc = 96.81%`** on `0`-leak `54,479`-doc train / `2,012`-page val split)
- **Evaluator Artifact:** `D:\tmp\exp-rm02-music-rm\phase0_gate_results.json` (`0 CU` local RTX 4080S)
- **Verdict:** **`DISCARD` (`PERMANENT RETIREMENT OF VISION-FREE SYMBOLIC RMs FOR RLVR`, `0 CU`)** — Do **NOT** wire `--music-rm-weight` into `train_grpo_rlvr.py`.

---

## 1. Executive Summary & Scientific Conclusion

`EXP-RM-02` cleanly proved **two** decisive scientific facts at `0` Colab CU:
1. **The discriminative anti-simplification formulation completely eliminated `EXP-RM-01`'s generative LM simplicity bias:**
   - Synthetic pairwise accuracy reached **`96.81%`** (`wrong_accidental` AUROC `0.9871`, `wrong_clef_omr` `0.9871`, `simplify_drop` `0.9821`), `era_gap_sigma = 0.356` (`<= 0.50` PASS), `neg_control_fp = 0 / 576`.
   - On `432` real NorthStar v0.3 HWM predictions (`20` pages), within-page Spearman `ρ` flipped from **negative (`-0.058` to `-0.161`)** in `EXP-RM-01` to **positive (`+0.1635`)**, and partial Spearman `ρ(s_rm, s_note | s_struct, parseable, bsvr)` reached **`+0.2221` (`p = 3.13e-6`)**!
2. **Yet even a `96.8%`-accurate discriminative symbolic RM STILL FAILS real HWM reranking (`-6.77 pp` vs `S_struct`):**
   - `within_page_spearman_rho = +0.1635` (`< 0.40` FAIL).
   - **Tier-3 LOPO-CV Top-1 Rerank:** `s_rm` scored **`0.4043` vs `struct_only = 0.4720` (`-6.77 pp`)** and vs `exp_l3_400 = 0.4322` (`-2.80 pp`). `min_bar_logit` was flat (`0.4724`, `+0.05 pp`) and `mean_bar_logit` regressed (`0.4664`, `-0.55 pp`).
3. **Why Vision-Free Symbolic RMs Are Permanently Retired for RLVR:**
   Real handwritten OMR errors on historical manuscripts are **musically plausible misreads of the ink** (e.g., reading a blurred chord, clef, or accidental as a different *musically valid* pitch/rhythm). A reward model that never sees the manuscript image cannot tell which of two musically valid rollouts actually matches the ink — rewarding symbolic canonicality actively *hurts* visual fidelity (`-6.77 pp`). All future RLVR/rerank signal must come from **deterministic Rust structural verification (`v23`/`DensePRM`) + visual consistency (`MVSC`) + real-HW supervision (`Wave 14` multi-teacher consensus & GOLD harvests)**.

---

## 2. Apples-to-Apples Phase-0 Gate: `EXP-RM-01` (Generative) vs `EXP-RM-02` (Discriminative)

| Gate / Metric | Kill-Gate | `EXP-RM-01` (Generative NLL, `mean_nll` / `max_bar_nll`) | `EXP-RM-02` (`DiscriminativeMusicRM`, `s_rm`) | `EXP-RM-02` (`min_bar_logit`) |
|---|---|---:|---:|---:|
| **Val Training Metric** | — | `val_ppl = 1.499` | **`val_pair_acc = 96.81%`** | **`val_pair_acc = 96.81%`** |
| **Tier-1 Overall AUROC (`n=240`)** | `>= 0.90` | `0.7631` (FAIL) | `0.8762` (FAIL) | — |
| ↳ `wrong_accidental` AUROC | — | `0.8369` | **`0.9871`** (`pair_acc 99.2%`) | — |
| ↳ `wrong_clef_omr` AUROC | — | `0.5871` | **`0.9871`** (`pair_acc 99.6%`) | — |
| ↳ `simplify_drop` AUROC | — | — | **`0.9821`** (`pair_acc 97.5%`) | — |
| ↳ `wrong_key_omr` AUROC | — | `0.5794` | `0.8941` (`pair_acc 95.0%`) | — |
| ↳ `local_diatonic_drift` AUROC | — | `0.8357` | `0.8226` (`pair_acc 90.0%`) | — |
| ↳ `bar_loop_or_trunc` AUROC | — | — | `0.5844` (`pair_acc 78.3%`) | — |
| **Tier-1 `era_gap_sigma`** | `<= 0.50` | `0.4036` (PASS) | **`0.3560` (PASS)** | — |
| **Tier-2 Within-Page Spearman `ρ`** | `>= +0.40` | `-0.1607` / `-0.0584` (FAIL) | `+0.1635` (FAIL) | `+0.1185` (FAIL) |
| **Tier-2 Partial `ρ` (`| struct, parse, bsvr`)** | `>= +0.20, p<0.01` | `+0.1305` / `+0.1748` (FAIL) | **`+0.2221 (p=3.13e-6)`** | `-0.0854` (FAIL) |
| **Tier-3 LOPO Top-1 `S_note` (`n=432` HWM)** | `>= +0.5 pp` vs `struct` | `0.4706` (`-0.25 pp`) / `0.4900` (`+1.68 pp`) | `0.4043` (**`-6.77 pp`** vs `0.4720`) | `0.4724` (`+0.05 pp` flat) |
| **Tier-3 Neg-Control FP** | `0 / 576` | `0 / 552` (PASS) | **`0 / 576` (PASS)** | **`0 / 576` (PASS)** |
| **Overall Phase-0 Verdict** | ALL 3 PASS | **`DISCARD`** | **`DISCARD`** | **`DISCARD`** |

---

## 3. Standing Rule

- **Permanently retired `TRUE DEAD END`:** Vision-free symbolic Music-LMs and Discriminative Symbolic RMs (`EXP-RM-01`, `EXP-RM-02`) for RLVR reward shaping. Saved `~40–80` Colab A100 CU via `0 CU` Phase-0 gating.
- Keep `EXP-L6-Unified` (`DAPO + DensePRM + MVSC + --expr-preserve-weight 0.25`) + `iter26_s2 -PureCE` + `Wave 14` Multi-Teacher Consensus `real_hw_pseudo` as the active high-ROI levers.
