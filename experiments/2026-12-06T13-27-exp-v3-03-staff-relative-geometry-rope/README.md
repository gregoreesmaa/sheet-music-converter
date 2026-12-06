# `2026-12-06T13-27-exp-v3-03-staff-relative-geometry-rope` — EXP-V3-03: Human Gestalt Ruler (Staff-Relative Coordinates & Visual-Gauge Aux)

- **Experiment ID:** `2026-12-06T13-27-exp-v3-03-staff-relative-geometry-rope` (`EXP-V3-03`)
- **Status:** `PLANNED (QUEUED)`
- **DAG Dependencies:** `depends_on: []` (eligible immediately for Colab A100 from-scratch proxy track)
- **Baseline Commit SHA:** `5607901` (`origin/master`)
- **Control Arm:** Matched from-scratch 4,000-step A100 proxy on `iter26` manifest using standard page-normalized `AspectNormalizedRoPE2D` (`rope_coord_scale = 128.0`) with training-only 1-ch `StaffSegHead` (stripped at inference) and no `V-bekern` visual-gauge auxiliary head.

---

## Summary & Hypothesis

**Single Variable Tested:** Replace pure page-normalized vertical coordinates in `UniOMRv2` with a **Staff-Relative Geometry Field + Visual-Gauge Auxiliary Supervision** ("Human Gestalt Ruler"):
1. **Inference-Active `~0.5M` Staff Geometry Field (`StaffSegHead` upgrade in `tmp-train/mvd/uni_omr_v2.py`):** Keep `StaffSegHead` active at inference (not stripped by `strip_aux_heads()`) and expand it from a 1-channel staff mask to a dense per-patch geometry field predicting `(sin(2π·Δy/s), cos(2π·Δy/s), signed_diatonic_pos, log_s)` alongside staff-band logits from `P2 (/4) + P3 (/8)`.
2. **`StaffRelativeRoPE` / FiLM + Anisotropic Vertical Scale (`HybridAxialMergerEncoder` & `AspectNormalizedRoPE2D`):** Inject the predicted staff-relative phase & scale field into `HybridAxialMergerEncoder` via `StaffRelativeRoPE` / zero-init FiLM modulation, and increase vertical rotary resolution anisotropically (`coord_scale_y = 256.0` vs `coord_scale_x = 128.0`) so fine inter-line/inter-space notehead offsets remain sharply resolved across portrait, dense, and wide landscape pages.
3. **Training-Only `V-bekern` Visual-Gauge & Diatonic-Interval Auxiliary Head (`0%` inference cost):** Supervise decoder hidden states during training using the bijective `bekern -> V-bekern` compiler in `tmp-train/mvd/vbkern.py` (`sp-36..sp+36` staff-relative positions + `acc-2..acc+2` visually drawn accidentals + consecutive diatonic-interval delta `Δsp`), cleanly stripped before inference.

**Hypothesis:** Standard page-normalized `AspectNormalizedRoPE2D` (`y_norm ∈ [0, 1] * 128`) forces the encoder and cross-attention (`FourierCoordMLP`) to infer pitch from global page height, which varies wildly across staff spacings, curved/warped handwritten staves, and wide landscape string quartets (`beethoven-op135`, `mozart-k421`, `schubert-d810`). Giving every patch an explicit staff-relative ruler `(sin/cos 2π·Δy/s, signed_diatonic_pos, log_s)` plus anisotropic vertical frequency resolution and training-only `V-bekern` visual-gauge supervision directly aligns the visual representation with how human musicians read noteheads relative to the 5-line staff—cutting both visual staff-position errors (`visual_sp_errors`) and accidental/gauge-transport errors at `<= +2%` inference latency overhead.

---

## Quick Links

- **Execution Plan & Decision Tree:** [`PLAN.md`](PLAN.md)
- **Outcome Report:** `OUTCOME.md` *(to be written immediately on completion via `.agents/skills/experiment-finished/SKILL.md`)*
- **Target Code Modules:**
  - `tmp-train/mvd/uni_omr_v2.py` (`StaffSegHead`, `AspectNormalizedRoPE2D`, `HybridAxialMergerEncoder`, `FourierCoordMLP`)
  - `tmp-train/mvd/vbkern.py` (`bekern_to_vbkern`, `vbkern_to_bekern`, `extract_notes_with_gauge`, `gauge_error_decomposition`, `VB_VOCAB_SIZE`)
  - `tmp-train/mvd/train_uni_v2.py` (training loop, aux loss wiring, CLI flags)
- **Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-06T13-27-exp-v3-03-staff-relative-geometry-rope.json`
  - Treatment checkpoints: `checkpoints/exp_v3_03_staff_rel_rope/`
  - Matched control checkpoints: `checkpoints/exp_v3_03_ctrl_page_rope/`
  - Eval outputs:
    - `evals/exp_v3_03_staff_rel_rope_suite31_hw.json`
    - `evals/exp_v3_03_staff_rel_rope_northstar_v03.json`
    - `evals/exp_v3_03_ctrl_page_rope_suite31_hw.json`
    - `evals/exp_v3_03_ctrl_page_rope_northstar_v03.json`
