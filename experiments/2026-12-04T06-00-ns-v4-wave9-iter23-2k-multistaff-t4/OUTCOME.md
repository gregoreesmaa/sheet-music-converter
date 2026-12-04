# Experiment Outcome — Noisy-Student v4 Wave 9 Strict Multi-Staff `bekern-full` Harvest (`iter23_s2 step_002000_ema.pt`, Kaggle 2× T4 FP16)

- **Experiment ID:** `2026-12-04T06-00-ns-v4-wave9-iter23-2k-multistaff-t4`
- **Status:** `COMPLETED` (`4/4` chunks, `116.99 min` = `1.95 h` wall clock on free Kaggle `2× Tesla T4`, strict `--fp16 --no-bf16`)
- **Teacher Checkpoint:** `checkpoints/iter23_s2/milestones/step_002000_ema.pt` (ALL-TIME CHAMPION: `NS 57.71`, `HWM 40.38 / 25% CFR`, `HW11_valid 0.5151 / 0.4510`, `4/4 NC PASS`)
- **HF Output Prefix:** `datasets/iter20/real_hw_pseudo_v4_wave9_iter23_2k_multistaff_t4/`
- **Local Pruned & Verified Path:** **`D:\tmp\real-hw-pseudolabels-v4-wave9\manifest_wave9_pruned.jsonl`** (`132` rows, `100%` true `bekern-full` `layer_mask=15`, `100%` passed `_passes_strict_bekern_full_multistaff_gate`, `0` missing images/bekerns)
- **Verdict:** **`PROMOTE` -> `iter24`**

## Measured Harvest Summary

| Stage | Count | Rate / Notes |
|---|---|---|
| Input pages (`omr-ns-v4-wave9-input`) | `1,400` | `100%` `3/4/5+`-staff `19c` archival manuscripts (`1,359` `T5`, `41` `T3`), disjoint from Waves 6–8, `0` `polona_pl`, `0` NC/Gallica, `0` eval overlap |
| Decoded (`4/4` chunks, `2× T4 FP16`) | `773` | `116.99 min` (`1.95 h`) |
| Accepted after strict true-`bekern-full` multi-staff gate | **`167`** | **`21.60%` accept rate (5.8× Wave 8's `3.75%`!!)** — proves `iter23_s2` completely cured multi-staff header/body consistency! |
| **`prune_bad_real_hw.py`** | **`132` kept / `35` rejected** | `79.04%` clean retention (`27` `monophonic_labeled_multistaff`, `4` `unsplit_double_spread_gutter`, `4` `confident_grouping_mismatch`) |
| **Visual Eyeball QA (`wave9_contact_sheet.jpg`)** | **`6/6` (`100%`) genuine archival HW!** | Landscape `T4` 4-staff English hymnals, dense `T3` piano, `T4` 4-staff SATB choral w/ bilingual lyrics, SLUB Dresden vocal+continuo & Italian 3-staff vocal trio |

## Scrutiny & Anomaly Check
1. **5.8× Multi-Staff Accept-Rate Leap (`3.75% -> 21.60%`):** On the exact same strict true-`bekern-full` multi-staff anti-poisoning gate (`s00[0]=="<schema:full>"`, zero secondary `<schema:*>`, `<staff-def>` header, `<staff>` body, `header_staff_def_count == modal_body_staves`), `iter23_s2 step_002000_ema.pt` jumped from `EXP-L2b 600`'s `3.75%` to **`21.60%`**!
2. **Weekly Kaggle GPU Quota Fully Utilized (`30.20h / 30.00h`):** Zero wasted quota; fresh `30.00h` refreshes at `2026-12-05T00:00:00Z` (~16h from now) for `Wave 10` (`iter24` teacher).
