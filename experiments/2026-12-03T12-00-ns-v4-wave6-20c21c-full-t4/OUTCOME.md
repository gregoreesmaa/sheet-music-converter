# Experiment Outcome — Noisy-Student v4 Wave 6 (`EXP-L2b step_000400.pt` `bekern-full`, 20c–21c `PDM 1.0`, Kaggle 2× T4 FP16)

- **Experiment ID:** `2026-12-03T12-00-ns-v4-wave6-20c21c-full-t4`
- **Status:** `COMPLETED` (`6/6` chunks, `86.5 min` = `1.44 h` wall clock on free Kaggle `2× Tesla T4`, strict `--fp16 --no-bf16`)
- **Teacher Checkpoint:** `checkpoints/exp_l2b_grpo_v2_drgrpo_unlabeled/step_000400.pt` (`bekern-full` `746`-vocab, `NS 53.45`, `CDR 91.55`, `RWP 91.57`, `S_expr 0.6023`, `4/4 NC PASS`)
- **HF Output Prefix:** `datasets/iter20/real_hw_pseudo_v4_wave6_20c21c_full_t4/`
- **Local Pruned & Verified Path:** **`D:\tmp\real-hw-pseudolabels-v4-wave6\manifest_wave6_pruned.jsonl`** (`138` rows, `100%` `bekern_version="full"`, `layer_mask=15`, `era="20c_21c"`, `license="PDM 1.0"`, `0` missing images/bekerns)
- **Verdict:** **`PROMOTE` -> `iter22` (`D:\tmp\uni_fullpage_iter22.jsonl`); next wave (`Wave 7`) targets `unlabelled_priority_queue.jsonl` (`2,671` XML-backed GOLD candidates) with `EXP-L2b step_000600+`**

## Measured Harvest Summary

| Stage | Count | Rate / Notes |
|---|---|---|
| Input pages (`omr-ns-v4-wave6-input`) | `2,162` | `100%` `20c_21c`, `100%` `PDM 1.0`, `0` eval overlap, `0` duplicates |
| Decoded (`6/6` chunks, `2× T4 FP16`) | `711` | `86.5 min` (`1.44 h` wall clock) |
| Accepted (`bekern-full`, `layer_mask=15`) | **`141`** | **`19.83%` accept rate (NEW ALL-TIME RECORD — ~4× Wave 1/3!)** |
| **`prune_bad_real_hw.py` (`8ceb1f8`)** | **`138` kept / `3` rejected** | **`97.87%` clean retention!** (`2` `blank_staves`, `1` `monophonic_labeled_multistaff`) |
| **Visual Eyeball QA (`wave6_contact_sheet.jpg`)** | **`6/6` genuine 20c–21c HW (`100%`)** | Dense 20c `T3` piano, `T5` Hugo Wolf & German Lieder vocal+piano, multi-staff opera/chamber vocal+piano; `0` printed, `0` double-spreads |

## Scrutiny & Anomaly Check
1. **Pre-launch `bekern-full` Harvester Fix (`4cd3d7c`) Validated Live:** Upgrading `harvest_real_hw_pseudolabels.py` to auto-detect `bekern-full` (`746`/`747`-vocab) + allow Layer-3 free-text spans + emit `bekern_version="full", layer_mask=15` worked cleanly on the first live run with `0` OOV failures and `19.83%` accept rate.
2. **v1/v2 `404` & `QUEUED` Gotcha Resolved (`60b3b8c`, `ad7cfc2`):** v1/v2 failed on `404` for pruned `exp_l2` checkpoint; upgraded to live HF champion `EXP-L2b step_000400.pt` in v3, which immediately ran cleanly to `6/6` chunks in `86.5 min`.

## Follow-Up Action / Successor Experiment
- **Handed off to Agent 3 (`iter22`):** `D:\tmp\real-hw-pseudolabels-v4-wave6\manifest_wave6_pruned.jsonl` (`138` pure `bekern-full` `20c_21c` `PDM 1.0` real-HW pages).
- **Successor (`Wave 7`):** Target the `2,671` XML-backed GOLD candidates in `D:\tmp\hw_gold_wave5_aligned\unlabelled_priority_queue.jsonl` (`T4` SQ + `T5` vocal+piano + `T3` piano) using `EXP-L2b step_000600.pt` (or `step_000800.pt`) on Kaggle 2× T4 FP16!
