# Experiment Outcome — Noisy-Student v4 Wave 5 (`EXP-L1 step_000400`, Kaggle 2× T4 FP16)

- **Experiment ID:** `2026-12-03T07-00-ns-v4-wave5-exp-l1-400-t4`
- **Status:** `COMPLETED` (`10/10` chunks, `5.10 h` wall clock on free Kaggle `2× Tesla T4`, strict `--fp16 --no-bf16`)
- **Teacher Checkpoint:** `checkpoints/exp_l1_grpo_rlvr/step_000400.pt` (`v2a`, `NS 54.86`, `HWM 37.24`, `CFR_HWM 25.0%`)
- **HF Output Prefix:** `datasets/iter20/real_hw_pseudo_v4_wave5_t4/`
- **Local Paths:**
  - Raw unpacked Wave 5: `D:\tmp\real-hw-pseudolabels-v4-wave5\manifest_wave5_local.jsonl` (`459` rows, `v2a`)
  - Pruned (`prune_bad_real_hw.py`): `D:\tmp\real-hw-pseudolabels-v4-wave5\manifest_wave5_pruned.jsonl` (`398` rows kept, `61` rejected = `13.29%`)
  - Eyeball-verified `bekern-full` GOLD (`align_gold_via_bekern.py` `460c6df` + Stage 4 visual QA): **`D:\tmp\hw_gold_wave5_aligned\manifest_gold_dp_eyeball_verified.jsonl`** (`8` rows = `3` genuine HW works × clean+photo variants)
- **Verdict:** **`PROMOTE` (eyeball-verified `bekern-full` GOLD -> `iter20`; `398` pruned `v2a` pseudolabels archived; superseded by `bekern-full` `Wave 6` already pushed to Kaggle 2× T4)**

## Measured Harvest Summary

| Stage | Count | Rate / Notes |
|---|---|---|
| Wave 5 input pages | `5,000` | `0` overlap with Waves 1–4 & eval, `100%` commercial-clean |
| Decoded (`10/10` chunks, `2× T4 FP16`) | `3,072` | `306.04 min` (`5.10 h`) |
| Accepted pseudolabels (`v2a`) | **`459`** | **`14.94%` accept rate** (~3× Wave 1/3 `iter18` teacher!) |
| `prune_bad_real_hw.py` (`827a8e1`) | **`398` kept / `61` rejected** | `13.29%` pruned (`39` monophonic-as-multistaff, `14` grouping mismatch, `4` total-staves mismatch, `4` double-spread/colorchecker) |
| `align_gold_via_bekern.py` (`460c6df`, Wave 4+5 pool) | `8` auto-promoted (`23` rows w/ photo) | `155` overlap pages; `68` blocked archive, `47` low sys score, `21` staff mismatch, `2` eval blocklist |
| **Stage 4 Visual Eyeball QA (`eyeball_contact_sheet.jpg`)** | **`3` verified HW works (`8` rows w/ photo)** | **REJECTED 5/8 auto-promoted:** `4` `polona_pl` printed editions mislabeled as HW + `1` `pl-wtm--r-1002` unsplit double-page spread! **KEPT 3/8:** `cornelius/page_014` (`T5` vocal+piano, `min=0.990`), `paderewski/tobie_p001` (`T3` piano, `min=0.918`), `cwiklicz/to-sen-byl-tylko_p003` (`T5` vocal+piano, `min=0.999`) |

## Scrutiny & Anomaly Check
1. **Stage 4 Eyeball QA Caught 62.5% False-HW Leakage in `polona_pl` GOLD Hits:** 4/4 `polona_pl` Chopin GOLD hits (`OTMyNjcxNDE_c0014`, `ODI1NDAxMDA_c0002`, `OTc1NDU5MTM_c0063`, `OTA4MzcxNDI_c0070`) were cleanly engraved **printed** editions, and `krogulski_p007` was an **unsplit double-page spread**. All 5 were stripped before handing off `manifest_gold_dp_eyeball_verified.jsonl` to `iter20`.
2. **`prune_bad_real_hw.py` `NoneType.__format__` Bug Fixed (`8ceb1f8`):** Running without `--scores` crashed on final summary print after writing outputs; fixed & verified `15/15` CPU tests pass.
3. **`v2a` vs `bekern-full` Schema Split:** Wave 5's teacher (`EXP-L1 400`) was `v2a`, so its `398` pruned pseudolabels are `v2a` (not `bekern-full`), whereas the `8` eyeball-verified GOLD rows are native `bekern-full` sliced from ground-truth MusicXML/KRN.

## Follow-Up Action / Successor Experiment
- **Successor launched immediately (`QUEUED/RUNNING` on Kaggle 2× T4 FP16):** `2026-12-03T12-00-ns-v4-wave6-20c21c-full-t4` (`gregoreesmaa/omr-ns-v4-wave6-20c21c-full-t4`) targeting `2,162` brand-new `20c_21c` `PDM 1.0` real-HW pages (`gregoreesmaa/omr-ns-v4-wave6-input`) using our **`bekern-full` `746`-vocab teacher** (`checkpoints/exp_l2_grpo_iter19_full/step_000400.pt`) + our upgraded `harvest_real_hw_pseudolabels.py` (`4cd3d7c`).
