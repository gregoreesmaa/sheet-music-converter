# Experiment Outcome — Noisy-Student v4 Wave 7 XML-Backed GOLD `bekern-full` Harvest (`EXP-L2b step_000600.pt`, Kaggle 2× T4 FP16)

- **Experiment ID:** `2026-12-03T19-00-ns-v4-wave7-gold-l2b600-t4`
- **Status:** `COMPLETED` (`7/7` chunks, `101.1 min` = `1.68 h` wall clock on free Kaggle `2× Tesla T4`, strict `--fp16 --no-bf16`)
- **Teacher Checkpoint:** `checkpoints/exp_l2b_grpo_v2_drgrpo_unlabeled/step_000600.pt` (`bekern-full` `746`-vocab, `NS 54.23`, `CDR 92.38`, `RWP 91.78`, `S_expr 0.6094`, `HW11_valid 0.4830`, `4/4 NC PASS`)
- **HF Output Prefix:** `datasets/iter20/real_hw_pseudo_v4_wave7_gold_l2b600_t4/`
- **Local Verified Paths:**
  - Pruned pure `bekern-full` (`layer_mask=15`) real-HW pseudolabels: **`D:\tmp\real-hw-pseudolabels-v4-wave7\manifest_wave7_pruned.jsonl`** (`72` rows)
  - Eyeball-verified `8/8` (`100%`) autograph `bekern-full` GOLD (`align_gold_via_bekern.py` `460c6df` + Stage 4 visual QA): **`D:\tmp\hw_gold_wave7_aligned\manifest_gold_dp.jsonl`** (`23` rows = `8` autograph pages × clean+`*_photo.jpg` variants, `65.2%` photo)
- **Verdict:** **`PROMOTE` -> `iter22` / `iter23` (both `23` eyeball-verified autograph `bekern-full` GOLD rows AND `72` pruned `layer_mask=15` real-HW rows)**

## Measured Harvest Summary

| Stage | Count | Rate / Notes |
|---|---|---|
| Input pages (`omr-ns-v4-wave7-input`) | `2,242` | `100%` XML-backed PD/PDM 1.0 GOLD candidates, `0` `polona_pl` printed editions, `0` NC/Gallica, `0` eval overlap |
| Decoded (`7/7` chunks, `2× T4 FP16`) | `1,077` | `101.1 min` (`1.68 h`) |
| Accepted (`bekern-full`, `layer_mask=15`) | **`90`** | `8.36%` accept rate on hard 18c–19c multi-staff archival manuscripts |
| `prune_bad_real_hw.py` (`8ceb1f8`) | **`72` kept / `18` rejected** | `80.0%` clean retention (`11` colorchecker, `7` double-spread gutter, `5` monophonic-as-multistaff) |
| `align_gold_via_bekern.py` (`460c6df`) | **`8` GOLD pages (`23` rows w/ photo)** | `min=0.925..0.994`, `pitch=0.899..0.998`, `mean=0.974..0.998`; `14` eval-blocklist hits safely caught & rejected |
| **Stage 4 Visual Eyeball QA (`eyeball_contact_sheet.jpg`)** | **`8/8` (`100%`) genuine autograph HW!** | **Brahms** (`An ein Veilchen` Op. 49 × 2p, SLUB), **Clara Schumann** (`Auf einem grünen Hügel`, `O Lust, o Lust`, `Was weinst du, Blümlein` × 2p), **Peter Cornelius** (`Möcht' im Walde mit dir geh'n` × 2p); `0` printed, `0` double-spreads! |

## Scrutiny & Anomaly Check
1. **Filtering `polona_pl` Pre-Harvest Eliminated Printed-as-HW False Positives (`100%` Stage 4 Eyeball Pass!):** Unlike Wave 5 (where 4/8 auto-promoted GOLD hits were printed `polona_pl` editions), excluding `polona_pl` in `Wave 7` yielded **`8/8` (`100%`) authentic 19c autograph manuscripts** with near-perfect alignment (`mean=0.974..0.998`)!
2. **Remaining Kaggle GPU Quota:** `4.42 h` remaining until `2026-12-05T00:00Z` (30h weekly refresh) — reserved for `Wave 8` once `iter20`/`iter21` produces an even stronger teacher!
