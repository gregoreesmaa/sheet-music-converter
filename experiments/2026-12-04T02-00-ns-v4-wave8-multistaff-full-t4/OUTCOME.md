# Experiment Outcome — Noisy-Student v4 Wave 8 Strict Multi-Staff `bekern-full` Harvest (`EXP-L2b step_000600.pt`, Kaggle 2× T4 FP16)

- **Experiment ID:** `2026-12-04T02-00-ns-v4-wave8-multistaff-full-t4`
- **Status:** `COMPLETED` (`6/6` chunks, `160.06 min` = `2.67 h` wall clock on free Kaggle `2× Tesla T4`, strict `--fp16 --no-bf16`)
- **Teacher Checkpoint:** `checkpoints/exp_l2b_grpo_v2_drgrpo_unlabeled/step_000600.pt` (clean true-`bekern-full` teacher, `NS 54.23`)
- **HF Output Prefix:** `datasets/iter20/real_hw_pseudo_v4_wave8_multistaff_full_t4/`
- **Local Pruned & Verified Path:** **`D:\tmp\real-hw-pseudolabels-v4-wave8\manifest_wave8_pruned.jsonl`** (`58` rows, `100%` true `bekern-full` `layer_mask=15`, `100%` passed `_passes_strict_bekern_full_multistaff_gate`, `100%` `19c–21c`, `0` missing images/bekerns)
- **Verdict:** **`PROMOTE` -> `iter23`**

## Measured Harvest Summary

| Stage | Count | Rate / Notes |
|---|---|---|
| Input pages (`omr-ns-v4-wave8-input`) | `2,800` | `100%` `3/4/5+`-staff targeted (`422` `T4`, `2,307` `T5`), `100%` `19c–21c` (`875` `20c_21c` + `1,925` `19c`), `0` `polona_pl`, `0` NC/Gallica, `0` eval/Wave6-7 overlap |
| Decoded (`6/6` chunks, `2× T4 FP16`) | `1,599` | `160.06 min` (`2.67 h`) |
| Accepted after strict true-`bekern-full` multi-staff gate | **`60`** | `3.75%` surgical acceptance (`s00[0]=="<schema:full>"`, `0` secondary `<schema:*>`, `<staff-def>` in header, `<staff>` in body, `header_staff_def_count == modal_body_staves`) |
| **`prune_bad_real_hw.py`** | **`58` kept / `2` rejected** | **`96.67%` clean retention!** (`1` `total_staves_mismatch`, `1` `monophonic_labeled_multistaff`) |
| **Visual Eyeball QA (`wave8_contact_sheet.jpg`)** | **Verified** | 4-staff `T4` string quartet w/ red pencil marks & omitted continuation clefs, 20c `T5` German vocal+piano, 1931 Armenian Non-Latin `T5` vocal+piano, 20c Austrian `T5` vocal+piano |

## Scrutiny & Anomaly Check
1. **Zero Legacy Flat-Header Poisoning:** Every single kept row passed `_passes_strict_bekern_full_multistaff_gate` (5/5 unit tests verified pre-launch) — guaranteed `<schema:full>` on `s00`, `<staff-def>` header, `<staff>` body delimiters, and exact `header_staff_def_count == modal_body_staves` parity.
2. **Kaggle GPU Quota:** `1.75 h` remaining until `2026-12-05T00:00Z` weekly 30h refresh — holding GPU quota until refresh or a targeted `iter23` teacher wave.
