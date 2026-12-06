# `2026-12-06T13-34-exp-v3-10-photometric-2d-dewarp-router` — EXP-V3-10: Landscape HW Photo & Real-World Capture Rescue (2D Dewarp + Auto `bg_flat` + Clean-Recto `InkTokenRouterV2`)

- **Experiment ID:** `2026-12-06T13-34-exp-v3-10-photometric-2d-dewarp-router` (`EXP-V3-10`)
- **Status:** `PLANNED (QUEUED)`
- **DAG Dependencies:** `depends_on: []` *(Phase A is **0-CU** and eligible immediately on Agent 2's Local RTX 4080 SUPER; Phase B depends on Phase A gate or runs independently on Colab A100)*
- **Baseline Git SHA:** `5607901` (`master`)
- **Primary Baselines (Frozen Controls):**
  - **SFT Baseline:** `iter26b_s2 step_004000_ema.pt` (`checkpoints/iter26b_s2/milestones/step_004000_ema.pt`) — `NS v0.3 = 54.17`, `M_geom = 70.58`, `CDR = 80.12`, `RWP = 80.07`, `HWM = 43.16`, `suite31_hw` `PR = 0.9422 / 0.9422`, `HW11_valid = 0.5504 / 0.4917`, `HW14_photo = 0.4053`, `24/24 NC PASS`.
  - **RLVR Champion Baseline:** `EXP-L6-Unified step_000400_ema.pt` (`checkpoints/exp_l6_unified_10k/milestones/step_000400_ema.pt`) — `NS v0.3 = 55.75`, `Tier-W = 65.58`, `M_geom = 69.00`, `RWP = 79.23 (10.13% CFR)`, `CFR_HWM = 20.00%`, `suite31_hw` `PR = 0.9342 / 0.9360`, `HW11_valid = 0.5357 / 0.4493`, `24/24 NC PASS`.

---

## Summary & Hypothesis

**Single Variable Tested (Two-Phase Photometric & Geometric Rescue):** Directly attacks our two sharpest remaining real-world capture failure modes — the **`-14.8` to `-19.4 pp` landscape HW photo collapse** (`hw-mozart-k464 -0.380`, `hw-mozart-k387 -0.337`, `hw-schubert-d810 -0.185`) and the **`-20.3 pt` RWP shadow/glare drop** — via coordinated capture-normalization and router supervision:

1. **Phase A — 0-CU Inference Gate (Local RTX 4080 SUPER):** Wire four deterministic, flat-page-safe front-end & router upgrades onto frozen `iter26b_s2 4k` and `EXP-L6-Unified 400`:
   - Wire `crop_dark_borders` (`tmp-train/mvd/preprocess_dewarp.py:81`) into the primary inference preprocessing path (currently only invoked inside `estimate_unitsize_max_dim`).
   - Auto-trigger `apply_bg_flat_rgb` (`tmp-train/mvd/struct_mbr.py:282`) on Pass 1 whenever background nonuniformity `bgR > 0.25` OR dynamic range `(p95 - p5) < 0.55` (auto-skips clean flat pages).
   - Upgrade `oemer_staffline_vertical_dewarp` (`tmp-train/mvd/preprocess_dewarp.py:308`, currently 1D column-only `y(x)`) to a **3-band 2D bilinear staff-grid dewarp** to correct top-vs-bottom differential curvature and landscape keystone while preserving bit-identical auto-skip (`< 1.5 px`) on flat pages.
   - Replace fixed border thresholds (`0.30 / 0.45` and hard `0.22 / 0.35` caps in `InkTokenRouterV2._compute_ink_and_paper_gate`, `tmp-train/mvd/uni_omr_v2.py:1669`) with a **percentile-relative border threshold (`0.35 * p75_interior`)** so shadowed landscape margins neither leak dark desk tokens nor clip dim parchment ink.
2. **Phase B — 3k-Step Colab A100 Warm-Start SFT (`iter26b_s2` Control):** Teach the model and router to be natively invariant to real phone-photo degradations by:
   - Supervising `InkTokenRouterV2` `saliency_logits` against **pre-degradation clean recto ink masks** (instead of degraded-image `local_ink_grid`) + **train-time `k` sampling**.
   - Enabling `--profile-mix variance_v4` (`variance_v3` defaults ON) per `VARIANCE.md`.
   - Adding **staff-anchored musician pencil overlays** + **real-HW glare / cast-shadow / bleed-through / USM sharpening augmentations** to `apply_real_hw_phone_photo_augment` (`tmp-train/mvd/uni_omr.py:4931`).

**Why We Expect It to Help:** Forensic eyeball audits show that landscape HW photos fail because (a) 1D vertical dewarp cannot undo 2D perspective trapezoid/bend across wide 16:9 landscape staves, (b) unflattened shadow/glare gradients break local ink contrast and RWP score stability, and (c) fixed border thresholds + degraded-image router targets cause `InkTokenRouterV2` to drop faint notation under shadows or waste token budget on desk/bleed artifacts. Phase A isolates the pure zero-CU inference lift first; Phase B closes the remaining train/test distribution gap cleanly.

---

## Quick Links

- **Execution Plan, Commands & Decision Tree:** [`PLAN.md`](PLAN.md)
- **Outcome Report:** `OUTCOME.md` *(to be written immediately upon completion via `.agents/skills/experiment-finished/SKILL.md`)*
- **Target Code Modules:**
  - `tmp-train/mvd/preprocess_dewarp.py` (`crop_dark_borders`, `oemer_staffline_vertical_dewarp` -> 3-band 2D bilinear staff-grid dewarp)
  - `tmp-train/mvd/struct_mbr.py` (`apply_bg_flat_rgb` + auto-trigger gate `bgR > 0.25` / `(p95 - p5) < 0.55`)
  - `tmp-train/mvd/uni_omr_v2.py` (`InkTokenRouterV2._compute_ink_and_paper_gate` percentile-relative `0.35 * p75_interior`, clean-recto `saliency_logits` supervision, train-time `k` sampling)
  - `tmp-train/mvd/uni_omr.py` (`apply_real_hw_phone_photo_augment` glare/shadow/bleed/USM + staff-anchored pencil overlays)
- **Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-06T13-34-exp-v3-10-photometric-2d-dewarp-router.json`
  - Phase B checkpoints: `checkpoints/exp_v3_10_photometric_2d_dewarp_router/`
  - Phase A & B evals:
    - `evals/exp_v3_10_phaseA_iter26b_4k_suite31_hw.json` & `evals/exp_v3_10_phaseA_iter26b_4k_northstar_v03.json`
    - `evals/exp_v3_10_phaseA_expl6_400_suite31_hw.json` & `evals/exp_v3_10_phaseA_expl6_400_northstar_v03.json`
    - `evals/exp_v3_10_phaseB_3k_suite31_hw.json` & `evals/exp_v3_10_phaseB_3k_northstar_v03.json`
