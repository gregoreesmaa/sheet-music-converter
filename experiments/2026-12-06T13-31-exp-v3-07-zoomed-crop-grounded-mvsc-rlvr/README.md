# `2026-12-06T13-31-exp-v3-07-zoomed-crop-grounded-mvsc-rlvr` (`EXP-V3-07`)

**Title:** Vision-Grounded RLVR: Asymmetric 2–3× Zoomed Per-System Crop MVSC + Fixed `BekernFull` DensePRM

- **Status:** `PLANNED (QUEUED)`
- **DAG Dependencies:** `depends_on: ["EXP-L6b"]` (direct apples-to-apples challenger to `EXP-L6b` on the identical `iter26b_s2 4k` EMA base checkpoint; eligible immediately once `EXP-L6b` finishes `step 200`/`400` evals)
- **Baseline Commit SHA:** `5607901` (`master`)
- **Base Checkpoint (`--init-from`):** `checkpoints/iter26b_s2/milestones/step_004000_ema.pt` (`-PureCEKeepSysStruct`, `fullpage_hw_val SER = 0.4983`, `fullpage_val SER = 0.2631`)
- **Direct Comparator:** `EXP-L6b` (`experiments/2026-12-06T06-50-exp-l6b-unified-iter26b-4k/` — standard global-jitter MVSC `RLVR-Next` on the exact same base, data, and `400`-step budget)
- **Reference Provenance:** `EXP-L6-Unified` (`experiments/2026-12-05T16-45-exp-l6-rlvr-next-10k/OUTCOME.md` — `NS v0.3 = 55.75`, `CFR_HWM = 20.00%`, `dropped_sys = 5.06%`, `24/24 NC PASS` on `iter25_s2 4k` EMA)

## Summary & Hypothesis

Current `RLVR-Next` (`EXP-L6-Unified` / `EXP-L6b`, `tmp-train/mvd/train_grpo_rlvr.py`) achieves major structural and CFR gains on unlabeled real handwritten scores (`10,000` pure-HW pages in `rlvr_megacorp_unlabeled_10k.tar`), but its Multi-View Symbolic Self-Consistency (`MVSC`, `make_multiview_image_batch` `L1416–1456`) only contrasts symmetric full-page views (`±3%` photometric jitter vs online photo aug + `±1.5°` global rotation). Because all views share the same coarse full-page resolution, MVSC primarily rewards **syntax, meter, and structural consensus** rather than **visual pitch, accidental, clef, and ledger-line fidelity** — if the policy consistently misreads a faint sharp or ledger line at full-page scale, symmetric global jitter reinforces that hallucination.

**Single Variable Tested:** Upgrade `RLVR-Next` (`train_grpo_rlvr.py`) to **vision-grounded asymmetric MVSC + full-grammar DensePRM**:
1. Replace symmetric `±1.5°` global jitter in MVSC with **asymmetric 2–3× zoomed per-system crop consensus** as the high-weight anchor view, making faint handwritten accidentals, clefs, key signatures, and ledger lines visually resolvable so full-page misreadings receive negative GRPO advantage against the zoomed anchor.
2. Pair with fixed **`BekernFullGrammarState` `DensePRM`** (removing remaining `_LEGACY_FSA_VOCAB` tuplet/chord stripping in `compute_unlabeled_rlvr_reward` `L846` and `_compute_r_meter` `L209`) + verified `_EXPR_L23_TOKENS` preservation (`count_expr_text_tokens` `L2115`) + optional lightweight left-margin clef/key visual consistency check.

If zoomed per-system crops provide a true visual pitch/accidental gradient on unlabeled real manuscripts, `EXP-V3-07` should lift raw `HWM` by `>= +2.0` and `HW11_valid` by `>= +1.5 pp` over `EXP-L6b` at matched `200`/`400` steps while preserving `24/24 NC PASS` and `S_expr_text >= 0.31`.

## Quick Links

- **Execution Plan & Decision Tree:** [`PLAN.md`](PLAN.md)
- **Outcome (written on completion):** `OUTCOME.md` *(pending)*
- **Direct Comparator (`EXP-L6b`):** [`../2026-12-06T06-50-exp-l6b-unified-iter26b-4k/PLAN.md`](../2026-12-06T06-50-exp-l6b-unified-iter26b-4k/PLAN.md)
- **Preceding Engine Validation (`EXP-L6-Unified`):** [`../2026-12-05T16-45-exp-l6-rlvr-next-10k/OUTCOME.md`](../2026-12-05T16-45-exp-l6-rlvr-next-10k/OUTCOME.md)
- **HF Private Dataset Repo (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/exp_v3_07_zoomed_mvsc_rlvr.json`
  - Checkpoints: `checkpoints/exp_v3_07_zoomed_mvsc_rlvr/` (`latest/`, `milestones/step_000{200,400}_ema.pt`)
  - Evals: `evals/exp_v3_07_zoomed_mvsc_rlvr_step{200,400}_northstar_v03.json`, `evals/exp_v3_07_zoomed_mvsc_rlvr_step{200,400}_suite31_hw.json`
