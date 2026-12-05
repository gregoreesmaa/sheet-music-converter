# OUTCOME — `EXP-U08b`: Frozen UniOMR Encoder Column-Wise Banded 1D-DTW Phase-0 Gate (`2026-12-05T10-10-exp-u08b-neural-abs-enc-dtw-phase0`)

- **Verdict:** **`DISCARD` (`TRUE DEAD END` — Permanently Close ALL Render-and-Compare `AbS` RLVR Tracks)**
- **Date Closed:** `2026-12-05`
- **Platform & Cost:** Local CPU only (Ryzen 7 7800X3D, `CUDA_VISIBLE_DEVICES=""`, `0 CU` / `$0`, `~18 min` wall-clock, `~4.9 s/pair`)
- **Frozen Encoder:** `D:\tmp\iter25-milestones\step_004000_ema.pt` (`uni_omr_v2`, `max_dim=1024`, `keep_ratio_override=1.0`, `n_vertical_bands=4`, `dtw_band_frac=0.15`)
- **Dataset:** Exact 200 cached `EXP-U08` NorthStar v0.2 HWM pairs (`20` real HWM pages × `10` cached models)
- **Verified Results JSON:** `D:\tmp\exp-u08b-neural-abs-phase0\phase0_neural_abs_results.json`

---

## 1. Hard Kill-Gate Results (`0 / 3` Passed)

| Gate Metric | `EXP-U08` (Sauvola Pixel DTW) | **`EXP-U08b` (Frozen Encoder DTW)** | Hard Kill-Gate | Status |
|---|---:|---:|---:|---|
| **Within-page Spearman `ρ(enc_dtw_sim, s_note)` (mean)** | `+0.1636` (composite) | **`+0.3151`** (median `+0.3495`; vs `q_score`: `+0.3657`) | `>= +0.60` | **FAIL (`-0.2849`)** |
| **Global Spearman `ρ(enc_dtw_sim, s_note)` (`n=200`)** | `-0.0061` (`dtw_sim`) | **`+0.2270`** (vs `q_score`: `+0.2046`) | `>= +0.45` | **FAIL (`-0.2230`)** |
| **10-Candidate Top-1 Rerank `s_note` vs `exp_l2b_600` (`0.3679`)** | `0.3065` (`-6.14 pp`) | **`0.3249` (`-4.30 pp`)** (oracle `0.4162`) | `>= +1.0 pp` (`>= 0.3779`) | **FAIL (`-5.30 pp` short)** |

---

## 2. Root-Cause Conclusion & Permanent Action

1. **Neural features beat pixel DTW, yet still fail catastrophically as a ranker:** Replacing Sauvola pixel projections with frozen `iter25_s2 4k` UniOMR encoder features lifted global Spearman `ρ` from `-0.0061 -> +0.2270` and within-page `ρ` from `+0.1636 -> +0.3151`, confirming the encoder representation is genuinely cleaner than raw pixels. However, **10-candidate Top-1 reranking still regressed `-4.30 pp`** (`0.3679 -> 0.3249`) below greedy `exp_l2b_600`.
2. **Fundamental layout-geometry mismatch:** Verovio-rendered candidate engravings reflow system breaks, measure widths, and vertical staff spacing differently from historical handwritten manuscripts. Column-wise 1D-DTW over rendered candidate images cannot distinguish pitch/rhythm accuracy from layout reflow artifacts.
3. **Permanent Verdict (`0 CU` saved):** **Permanently retire ALL render-and-compare (`SA-AbS` / `Neural-AbS`) RLVR tracks as `TRUE DEAD END`.** Keep 100% of RLVR compute on symbolic/compiler/self-consistency verifiers (`EXP-L5/L5b`, `EXP-L6-DAPO`, `EXP-L6-DensePRM`, `EXP-L6-MVSC` on `rlvr_megacorp_unlabeled_10k.tar`).
