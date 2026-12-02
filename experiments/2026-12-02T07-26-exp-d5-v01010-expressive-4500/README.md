# `2026-12-02T07-26-exp-d5-v01010-expressive-4500` — `hw-score-sim` `v0.10.10` Expressive + De-Collapsed Full-Page Synthesis (`EXP-D5`)

- **Experiment ID:** `2026-12-02T07-26-exp-d5-v01010-expressive-4500` (`EXP-D5`, Wave 23)
- **Status:** `CLOSED (PROMOTE)` — `3,887 / 4,500` verified pages (`92.77%` expressive, `352,569` expressive tokens, `161` 7–10 staff pages, `0` OOV, `0` eval overlap, `2,336.22 MB` across `shard_00..05.tar`, `5.95 h` Kaggle CPU, `0` GPU burn). See [OUTCOME.md](OUTCOME.md).
- **Priority:** `P0`
- **Primary Platform:** **Kaggle CPU** (`0` GPU quota burn, `<= 11 h` soft time budget)
- **Predecessor:** `EXP-D4` (`4,500` `hw-score-sim` `v0.10.6`+ pages, `PROMOTE`)

## Hypothesis
`hw-score-sim` `v0.10.10` (`75baf97`) introduces **100% expressive MusicXML export** (27 expressive tokens: dynamics, hairpins, slurs, ties, articulations, ornaments, fermatas, repeats, tremolos), **`C-1`/`C-2`/`F-3` clefs**, **de-collapsed variance & all 3 neuron-tell breakers** (archival scale/macro-layout diversity, multi-scanner paper spectrum, capillary smoothing, 4-mode modern stationery + archetypes), and **`MAX_POLYLINE_PTS = 8192` OOM guard**.

Synthesizing **`4,500` fresh, disjoint `v0.10.10` full-page handwritten scores** with:
1. Explicit **`assembly-serialize bekern --v2`** label generation (verified at startup to preserve `dyn-*`, `slur-*`, `stacc`, `hairpin-*`, and `<staff>`),
2. **`max_parts = 10`** in dense choir/orchestral/chamber clusters (fixing Variance Scout 4's `0%` 7+ staff gap from `EXP-D4`),
3. **Rebalanced staves/system** (`1-staff < 10%`, `2-staff piano >= 20%`, `4-staff SQ/chamber >= 30%`, `3-staff <= 25%`, plus `7–10` staff choir/orchestral), and
4. **All-Centuries Mix** (`35%` archival continuation-clef omission, `35%` de-collapsed 20c–21c modern presets, `30%` 18c–19c dense multi-staff polyphony / piano / 6–10 staff choir)

will simultaneously boost `iter19` `S_expr`, HWM accuracy, and dense multi-staff generalization.

## Quick Links
- [PLAN.md](PLAN.md)
- Kaggle Kernel: `gregoreesmaa/omr-exp-d5-hwsim-v01010` ([kaggle_kernel/run_exp_d5.py](kaggle_kernel/run_exp_d5.py))
- HF Dataset Target: `datasets/iter19/exp_d5_hwsim_v01010/` (`exp_d5_hwsim_v01010_shard_00..05.tar` + `manifest_shard_00..05.jsonl` + `manifest_exp_d5.jsonl` + `summary_exp_d5.json`)
- HF Run Ledger: `runs/2026-12-02T07-26-exp-d5-v01010-expressive-4500.json`
