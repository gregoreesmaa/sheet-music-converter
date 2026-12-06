# `2026-12-06T13-36-exp-arch-v3-3-multipage-prev-state` — Arch-V3-3: Multi-Page `<prev_state>` Consistency Training + Deterministic Multi-Part `logicalMeasures` Alignment

- **Experiment ID:** `2026-12-06T13-36-exp-arch-v3-3-multipage-prev-state` (`Arch-V3-3`)
- **Status:** `PLANNED (QUEUED)`
- **DAG Dependencies:** `depends_on: []` *(Deterministic `web/score_combiner.js` `logicalMeasures` fix already verified 6/6 PASS; 3k-step Colab A100 warm-start proxy eligible on next free A100 slot after CPU unit tests pass)*
- **Baseline Git SHA:** `5f5ba4d` (`master`)
- **Primary Baselines (Frozen Controls):**
  - **Live WebUI Champion (`iter26b_s2 6k` EMA):** `checkpoints/iter26b_s2/milestones/step_006000_ema.pt` — `NS v0.3 = 55.17`, `HWM = 43.13 / 25.0% CFR`, `delta_hwm_photo = +1.14`, `0/0` trunc, `24/24 NC PASS`.
  - **SFT Reference (`iter26b_s2 4k` EMA):** `checkpoints/iter26b_s2/milestones/step_004000_ema.pt` — `NS v0.3 = 54.17`, `M_geom = 70.58`, `CDR = 80.12`, `RWP = 80.07`, `HWM = 43.16`, `suite31_hw` `PR = 0.9422 / 0.9422`, `HW11_valid = 0.5504 / 0.4917`, `24/24 NC PASS`.
  - **Multi-Page Work Continuity Baseline:** Current page-independent inference on the 9-page conductor score `Partituur.pdf` drifts in part count across pages `2..9` (`15 -> 25` parts) and loses clef/key/transpose/spanner continuity across page breaks.

---

## Summary & Hypothesis

**Single Variable Tested (Multi-Page Symbolic State Carryover in `<schema:full>`):** Today, UniOMR decodes each page of a multi-page score independently, causing conductor and ensemble scores to drift in instrumentation and part count on pages `2..N` (e.g., 9-page `Partituur.pdf` drifting from `15` parts on Page 1 to `25` parts on later pages) whenever abbreviated staves, tacet omissions, or mid-score key/clef/transpose carryovers appear. Meanwhile, `format_prev_state_prefix()` in `tmp-train/mvd/data.py:663-709` already defines the `<prev_state> ... </prev_state>` token wrapper and 3-way anti-exposure-bias corruption schedule (**25% empty / 20% corrupt / 55% clean**), but only covers legacy single-stream tail tokens and is not yet extended to `<schema:full>` multi-part headers or wired into full-page SFT training.

This experiment delivers two cleanly separated pieces:
1. **Deterministic Multi-Part Alignment Prerequisite (Completed):** Fixed `combineMusicXmlParts()` in `web/score_combiner.js` to compute `maxMeasures`, trailing rest padding, and sequential logical bar numbering from `tail.logicalMeasures` instead of raw `p.measures.length` so parts containing `<multiple-rest>` bars never over-pad or misalign (verified `6/6` PASS in `web/test_score_combiner.mjs` including real `mscz_wasm.wasm` packing).
2. **3k-Step Colab A100 Warm-Start SFT Proxy (`Arch-V3-3`):** Extend `format_prev_state_prefix` (`tmp-train/mvd/data.py:663-709`) and tail-state extraction to **`<schema:full>`** with a compact prefix containing:
   - **Page-1 canonical part-list header** (ordered part slots, staff counts, and transpositions),
   - **Active per-part / per-staff `(clef, key, time, transpose)`** state at the tail of page `p - 1`, and
   - **Open cross-page spanners** (`tie-start`, `slur-start`, `hairpin-cresc-start` / `hairpin-dim-start`, `bar-repeat-left`, `<partial_bar>`),
   trained under the exact **25% empty / 20% corrupt / 55% clean** anti-exposure-bias schedule so single-page inference (`<prev_state> </prev_state>`) suffers zero regression while multi-page inference (`p >= 2`) locks part count, instrumentation, and cross-page continuity.

**Why We Expect It to Help:** Conditioning the decoder on a compact, corruption-hardened Page-1 part-list + previous-page tail state gives the autoregressive decoder an explicit structural anchor for pages `2..N` without altering encoder capacity or blowing up sequence length (`<= ~96–160` prefix tokens even for 15-part conductor scores). The 25% empty dropout guarantees single-page parity, while the 20% field-level corruption prevents exposure bias when page `p - 1` has a noisy prediction.

---

## Quick Links

- **Execution Plan, Commands & Decision Tree:** [`PLAN.md`](PLAN.md)
- **Outcome Report:** `OUTCOME.md` *(to be written immediately upon completion via `.agents/skills/experiment-finished/SKILL.md`)*
- **Completed Prerequisite Code & Tests:**
  - `web/score_combiner.js` (`combineMusicXmlParts` aligned on `tail.logicalMeasures`)
  - `web/test_score_combiner.mjs` (`6/6` PASS via `node --test web/test_score_combiner.mjs`)
- **Target Training & Inference Code Modules:**
  - `tmp-train/mvd/data.py` (`extract_tail_state`, `_split_state_fields`, `_perturb_field`, `format_prev_state_prefix` lines `570-709`)
  - `tmp-train/mvd/train_uni_v2.py` (multi-page work grouping, `<schema:full>` `<prev_state>` prefix injection, loss masking on prefix tokens)
  - `tmp-train/mvd/eval_multipage_continuity.py` *(new work-level stitched continuity evaluator)*
- **Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-06T13-36-exp-arch-v3-3-multipage-prev-state.json`
  - Checkpoints: `checkpoints/exp_arch_v3_3_multipage_prev_state/`
  - Evals:
    - `evals/exp_arch_v3_3_3k_multipage_continuity.json`
    - `evals/exp_arch_v3_3_3k_suite31_hw.json`
    - `evals/exp_arch_v3_3_3k_northstar_v03.json`
