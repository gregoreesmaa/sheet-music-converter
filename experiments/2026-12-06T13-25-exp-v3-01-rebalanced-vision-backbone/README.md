# `2026-12-06T13-25-exp-v3-01-rebalanced-vision-backbone` — EXP-V3-01: Rebalanced Vision Backbone & Slim Decoder (`UniOMRv3` Architecture Validation)

- **Experiment ID:** `2026-12-06T13-25-exp-v3-01-rebalanced-vision-backbone` (`EXP-V3-01`)
- **Status:** `CLOSED — PROMOTE (2026-12-07; see OUTCOME.md)`
- **Created:** `2026-12-06 13:25` local
- **Baseline Commit SHA:** `5607901` (`origin/master`)
- **DAG Dependencies:** `depends_on: []` (eligible to launch on the next free Google Colab A100 slot once `EXP-L5c` / `EXP-L6b` complete)
- **Control Arm:** Matched from-scratch 4,000-step `iter16_pro200m` (`aniso_patch_merger=True`, `197.64M` infer params) on the identical `iter26` manifest, seed, and optimizer schedule.

## Summary & Hypothesis

**Single Variable Tested:** Parameter reallocation inside a `~100–145M` inference budget (`<= 145 MB` INT8 / `~200–290 MB` FP16) for the from-scratch `UniOMRv3` architecture: slim the `UniOMRv2` decoder FFNs and depth (`dec_ffn_mult: 3.5 -> 2.0`, `n_dec_layers: 12 -> 8`, freeing `~53.6–57.2M` parameters from `dec_layers`) and reinvest `+10–12M` into visual perception and vision-to-decoder bandwidth via:
1. A wider `P2/P3/P4` `AnisotropicMusicBackbone` (`backbone_channels=(96, 192, 320, 512)` vs baseline `(64, 128, 240, 448)`),
2. `6` YOCO cross-attention KV banks across the 8 decoder layers (`yoco_cross_banks=(0, 1, 2, 4, 6, 7)` vs `3` banks `(0, 3, 7)` in baseline), and
3. `2×1` vertical `P2` (`/4`) sub-patch channel packing directly into `PatchMerger1x2` (`0` extra memory tokens).

**Why we expect it to help:** In the current `iter16_pro200m` flagship (`tmp-train/mvd/uni_omr_v2.py`), `dec_layers` consumes `111.79M` (`56.6%` of the `197.64M` inference model) while `AnisotropicMusicBackbone` consumes only `5.29M` (`2.7%`), and all 12 decoder layers share just `3` YOCO cross-attention KV banks. Forensic audits on `suite31_hw` and `OMR-NorthStar v0.3` show that handwritten manuscript (`HWM`) and dense accidental/ledger-line errors are primarily visual-acuity and vision-readout bottlenecks rather than autoregressive language-modeling capacity limits. Shifting capacity from over-parameterized decoder FFNs into a wider `P2/P3` anisotropic backbone, finer vertical `P2` sub-patch packing (at `0` extra memory tokens), and `2×` denser YOCO cross-KV banks should improve `HW11_valid` and `HWM` while simultaneously cutting inference parameter count (`<= 145M`) and preserving or improving step time.

## Quick Links

- **Execution Plan & Decision Tree:** [`PLAN.md`](PLAN.md)
- **Outcome Report:** `OUTCOME.md` *(to be written immediately on completion per `.agents/skills/experiment-finished/SKILL.md`)*
- **Primary Architecture File:** [`tmp-train/mvd/uni_omr_v2.py`](../../tmp-train/mvd/uni_omr_v2.py)
- **Training Entrypoint:** [`tmp-train/mvd/train_uni_v2.py`](../../tmp-train/mvd/train_uni_v2.py)
- **Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-06T13-25-exp-v3-01-rebalanced-vision-backbone.json`
  - Treatment checkpoints: `checkpoints/2026-12-06T13-25-exp-v3-01-rebalanced-vision-backbone/`
  - Control checkpoints: `checkpoints/2026-12-06T13-25-exp-v3-01-rebalanced-vision-backbone_ctrl_pro200m/`
  - `suite31_hw` (90p) eval JSONs:
    - `evals/2026-12-06T13-25-exp-v3-01-rebalanced-vision-backbone_suite31_hw.json`
    - `evals/2026-12-06T13-25-exp-v3-01-rebalanced-vision-backbone_ctrl_pro200m_suite31_hw.json`
  - `OMR-NorthStar v0.3` (261p, 24 NC) eval JSONs:
    - `evals/2026-12-06T13-25-exp-v3-01-rebalanced-vision-backbone_northstar_v03.json`
    - `evals/2026-12-06T13-25-exp-v3-01-rebalanced-vision-backbone_ctrl_pro200m_northstar_v03.json`
