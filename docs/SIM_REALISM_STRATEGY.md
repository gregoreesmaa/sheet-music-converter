# Co-Evolutionary Simulator ↔ Classifier Realism Strategy

**Status:** Active Grand Strategy (Iter 16+; `VARIANCE.md v5` / `hw-score-sim v0.10.19+` `EXP-D25..D30` active 2026-12-13)  
**Simulator:** `hw-score-sim@a66d471` + `photo-degrade` (`doc-photo-degrade@d49019e`)  
**Benchmark Harness:** `hw_score_sim.realism_bench` (`python -m hw_score_sim.realism_bench`)  
**Reference Real Corpus:** `D:\tmp\unlabeled-10k-real\rism_hw` (5,707 historical manuscripts) + internal eval-only archival Debussy/NIFC/PDM pages

---

## 1. Core Principle: Never Freeze the Adversary

Optimizing a procedural handwriting simulator (`hw-score-sim` → `photo-degrade`) against a **fixed** discriminator inevitably hits **Goodhart's Law**: the simulator learns to fool that specific small CNN while stronger visual encoders (like UniOMR's own ConvNeXt + ViT backbone) still see a wide sim-to-real domain gap.

Therefore, closing the handwritten OMR sim-to-real gap is a **two-sided co-evolutionary loop**:

```text
  [1. Benchmark]  Run realism_bench (hw-score-sim -> photo-degrade vs real rism_hw)
        │           └─ Must pass Real-vs-Real Null Control (~0.50 AUC)
        ▼
  [2. Diagnose]   Read orthogonal 6-view AUCs, Probe C spectral/feature shifts,
        │         bilateral HiResCAM overlays (+fake / -real), & top_uncovered_real
        ▼
  [3. Upgrade     Fix top ranked subsystem_scorecard gaps (nib/stroke, scale/density,
      Simulator]  layout/margins, illumination/bleed, scribe/paper coverage)
        │           └─ Guard against destructive realism (Legibility SNR + OMR eval)
        ▼
  [4. Escalate    Whenever current adversary drops below ~0.75 AUC (or saturates),
      Classifier] upgrade realism_bench to the next Adversarial Tier -> repeat [1]
```

---

## 2. Adversarial Classifier Escalation Ladder

Every classifier tier MUST pass the **5-repeat Real-vs-Real Null Control** (`|mean_null_auc - 0.50| <= 0.12`, symmetric 95% CI covering `0.50`) and **manuscript-level group CV** before its gap attributions are trusted.

| Tier | Adversary Architecture | What It Catches | Escalation Trigger |
| :---: | :--- | :--- | :--- |
| **Tier 1 (Live)** | Dilated 4-block `PatchForensicCNN` (6 orthogonal views: `rgb`, `gray`, `gray_norm`, `lowfreq_gray`, `highfreq_gray`, `binary`) + CoordConv `FullPageForensicCNN` (`gray_norm`) + 55-dim spectral/Gabor/color Probe C + k-NN PRDC Coverage | Paper/ink color, exposure, mottling/bleed, nib gradient sharpness, binary stroke morphology, macro margins/density, mode collapse | Active baseline (`v0.7` → `v0.8`). Escalate once `patch_binary < 0.75` and `knn_coverage >= 0.50`. |
| **Tier 2 (Next)** | **Frozen OMR & Foundation Vision Backbones** plugged into Probe C `embed_fn`: **(a) Frozen UniOMR visual encoder** (ConvNeXt + ViT features) and **(b) Frozen `DINOv2` / `ConvNeXt`** | Domain shift inside the **exact representation space that drives OMR Strict Note F1**, plus high-level semantic glyph/layout realism invisible to hand-crafted Gabor/FFT features | Wire immediately after `v0.8` baseline so every simulator iteration directly tracks **UniOMR-space FD & Coverage**. |
| **Tier 3 (Hardest)** | **System-Strip (`512×128`) Multi-Bar Discriminator** + **Cross-Archive Held-Out CV** (train discriminator on Archive A e.g. `D-B`, test on Archive B e.g. `PL-Wn`/`CH-Bu`) | Multi-bar rhythmic spacing, clef/key/time-to-notehead cadence, beam slants, inter-staff lyric/chord clutter, and archive-invariant handwriting realism (prevents classifier from cheating on library-specific scanner beds) | Escalate once Tier 2 UniOMR-encoder linear probe AUC drops `< 0.70`. |

---

## 3. Non-Negotiable Guardrails (Preventing Shortcut & Collapse Traps)

1. **Mode-Collapse / Diversity Gate (Precision + Recall/Coverage):**
   - Never optimize AUC alone. A simulator that clones 1–2 neat real styles can drive AUC down while destroying OMR generalization.
   - Track **k-NN Precision, Recall, Density, Coverage, `variance_ratio`**, and **`top_uncovered_real` pages** on every run. `INDISTINGUISHABLE` requires **both** low AUC **and** `knn_coverage >= 0.70`.
2. **Anti-Shortcut Canonicalization:**
   - Identical optical pre-blur + JPEG Q75 round-trip before AND after staff-scale normalization (`sample_ink_patches`), `border_margin_frac = 0.10`, edge-gated ink sampling `[0.04, 0.35]`, `pad_mode="reflect"` + `gray_norm` on Probe B, and manuscript-level CV grouping (`infer_manuscript_groups`).
3. **Anti-Destructive-Realism Gate (Legibility SNR & OMR F1):**
   - Cranking up ink dropout, bleed, or blur can fool a discriminator while destroying ground-truth notation legibility.
   - Monitor `michelson_contrast_mean` and `staff_peak_prominence_mean` in `domain_stats` AND validate every major simulator release (`v0.8`, `v0.9`, ...) on **actual `suite31_hw` HW Strict Note F1** in Iter 16+.

---

## 4. Measured Progress Ledger (`hw-score-sim → photo-degrade` vs real `rism_hw`, 400 pages / 2,400 patches)

| Version | Tier | Null AUC | `patch_rgb` | `patch_highfreq` | `patch_binary` | `fullpage` | `stdFD` | `Coverage` (`null`) | `sp_px` Real / Sim | `Ink%` Real / Sim |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v0.7` baseline** (`5e7e4fe`) | T1 | `0.535` (PASS) | `0.9940` | `0.9869` | `0.9722` | `0.9987` | `69.69` (`5.63`) | `0.165` (`0.966`) | `7.0` / `11.5` (`1.64×`) | `19.3%` / `10.9%` |
| **`v0.8`** (`4db6038`) | T1 | `0.535` (PASS) | — | `0.9980` | `0.9810` | `0.9993` | `62.20` (`5.63`) | `0.180` (`0.966`) | `7.0` / `12.0` (`1.71×`) | `19.3%` / `13.3%` |
| **`v0.9`** (`5064b99`) | T1 | `0.535` (PASS) | `0.9930` | `0.9787` | **`0.9464`** | `0.9990` | **`23.08`** (`5.63`) | **`0.275`** (`0.966`) | `7.0` / `13.0`* (`7.0` clean) | `19.3%` / **`22.4%`** |

## v0.9 benchmark result (measured 2026-11-30, same protocol as v0.7/v0.8; `hw-score-sim@5064b99`, report `D:\tmp\hwsim-realism-bench-v09\report.json`)

| Metric | v0.7 | v0.8 | v0.9 |
|---|---:|---:|---:|
| Probe C AUC | 0.9967 | 0.9922 | 0.9921 |
| Probe C stdFD | 69.7 | 62.2 | **23.08** (-62.9%) |
| recall / coverage | 0.185 / 0.165 | 0.260 / 0.180 | **0.360 / 0.275** |
| variance_ratio | 0.354 | 0.432 | **0.569** |
| patch_binary AUC | 0.9722 | 0.9810 | **0.9464** (-0.035) |
| patch_highfreq AUC | 0.9869 | 0.9980 | **0.9787** (-0.019) |
| patch_lowfreq / gray AUC | — | — | 0.9757 / 0.9857 |
| fullpage AUC | 0.9987 | 0.9993 | 0.9990 |
| staff spacing p50 (real 7.0) | 11.5 | 12.0 | 13.0* (`7.0` clean, `p90=7.1`) |
| ink fraction (real 19.3%) | 10.9% | 13.3% | **22.4%** |
| patch fallback (real 4.1%) | 46.3% | 36.0% | **0.5%** |

*Root-cause note on `sp_px_p50 = 13.0` & `michelson = 0.159` after `photo-degrade`:* Replacing default `alternating_worn_rastrum` (`(1.14, 0.82, 1.22, 0.88, 1.18)` built-in `2×sp` modulation) with `uniform` staff line weights + `compact_12..18` layouts + bold `scan_ink` eliminated all clean-render harmonics (`clean sp_p50 = 7.0px`, `p10 = 6.0`, `p90 = 7.1`, `michelson = 0.250`, `prom = 0.523`). The residual `13.0px` (`2×sp`) & `0.159` contrast after `photo-degrade` are caused by `photo-degrade`'s default phone-photo preset (`scale ≈ 0.63×`, `blur_sigma ≈ 1.1`, `tilt_sigma ≈ 1.4`, `curl_px ≈ 21`, `rot = ±5°`, glare/shadow) attenuating the `7px` fundamental below the `0.70×` harmonic guard vs flatbed `rism_hw` scans. Tier-2/3 harness (`realism_bench_t2.py`) is also shipped in `5064b99` (with leak-free disjoint-group positive control, permuted null KID, and fixed `null_auc` reporting).

Next priorities (v0.10+): flatbed/archival-scan degradation preset (matching `rism_hw` scanner MTF instead of phone-photo tilt-blur/desk-pad), full-page framing/margin diversity (`fullpage=0.999`), and running full 200-page Tier-2 (`dinov2`) + Tier-3 (`512×128` strip) baseline once GPU training lock clears.

> **2026-12-13 Sync Note:** Updated to `hw-score-sim@a66d471` (`v0.10.19+`, driving certified `EXP-D25..D30` waves) and `doc-photo-degrade@d49019e` (`--profile-mix variance_v4`, `65% SheetMusic` / `15% PhonePhoto` / `10%` flat-geometry `PhotocopyXerox` / `10%` edge-gutter `BookGutterBend`). Historical `2026-12-05` milestone (`461f8b5` / `435b102`) landed `VARIANCE.md v4` compliance (`non_periodic_tile=True`, `scratch_out_prob <= 0.06`, `max_parts=24`, 6-line TAB, chord-box `<frame>`, `clef-p-2`, 12-key `hw_meta`, SIL-OFL-1.1 multilingual fonts).
