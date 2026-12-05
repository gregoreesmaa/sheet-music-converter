# Experiment Outcome: `2026-12-05T12-00-ns-v4-wave11b-hw-gold-t4` (`Wave 11b`)

- **Verdict:** **PROMOTE** — Ultra-fast (`54.94 min` / `0.92h`, `~20.1h` weekly Kaggle T4 quota remaining!) pure-HW XML-twin GOLD harvest using **`checkpoints/iter25_s2/milestones/step_004000_ema.pt`** (`HW11v_clean 0.5425`, `ALS 0.00% CFR`) across `4/4` chunks on Kaggle 2× T4 FP16. Decoded `315` pure-HW XML-twin pages → **`77` strict true-`bekern-full` multi-staff accepted (`24.44%`)** → **`71 / 77` (`92.21%`) KEPT** by `prune_bad_real_hw.py` (**`100.0%` multi-staff**, **`69.0%` `3–6` staves**, **`71/71` joined with verified XML twins**, **`9/9` museum-grade genuine handwritten visual eyeball PASS**!).

## Key Metrics (Measured)

| Metric | Value |
|---|---|
| Teacher checkpoint | `checkpoints/iter25_s2/milestones/step_004000_ema.pt` (`bekern-full`, FP16 `--no-bf16`) |
| Input pool | `965` verified pure-HW XML-twin pages (`gregoreesmaa/omr-ns-v4-wave11-gold-input`) |
| Runtime / GPU burn | `54.94 min` (`0.92h`) across `4/4` chunks (`2× T4`, `~20.1h` remaining) |
| Decoded / Accepted (strict gate) | **`315` decoded → `77` accepted (`24.44%`)** |
| Post-`prune_bad_real_hw.py` | **`71 / 77` KEPT (`92.21%`)**, `6` rejected (`3` monophonic_labeled_multistaff, `2` total_staves_mismatch, `1` confident_grouping_mismatch) |
| Local integrity & XML twins | `0` missing images, `0` missing bekerns, **`71 / 71` (`100%`)** joined with `xml_twin_path` / `digital_path` / `digital_work_id` / `match_tier` |
| Era mix (`71`) | **`19c: 34 (47.9%)`, `20c_21c: 6 (8.5%)` (`56.3%` `19c–21c`)**, `<=18c: 31 (43.7%)` |
| Multi-staff mix (`71`) | **`100.0%` multi-staff (`0` 1-staff!)**: `2-staff: 22`, `3-staff: 8`, `4-staff: 21`, `5-staff: 11`, `6-staff: 9` (**`69.0%` `3–6` staves!**) |
| Top composers | Beethoven (`26`), Rheinberger (`19`), Handel (`14`), Bach (`7`), Gluck (`2`), Mozart (`1`), Bruckner (`1`), Radziwiłł (`1`) |
| Visual eyeball QA | **`9/9 PASS`** (`D:\tmp\real-hw-pseudolabels-v4-wave11b\wave11b_eyeball_contact_sheet.jpg`: 9/9 museum-grade genuine handwritten manuscripts — Bach BWV 701/525/695, Rheinberger autograph, Beethoven 3 Trios & Trinklied 5-staff, Handel Semele 5-staff; `0` prints, `0` spreads) |

## Artifacts & Handoff

- **HF Prefix:** `gregoreesmaa/sheet-music-converter-omr` → `datasets/iter20/real_hw_pseudo_v4_wave11b_hw_gold_t4/` (`4` chunks + merged manifest + summary)
- **Local Pruned Manifest (ready for Agent 5 `align_gold_via_bekern.py` & Agent 3):** `D:\tmp\real-hw-pseudolabels-v4-wave11b\manifest_wave11b_pruned.jsonl` (`71` rows, `0` missing images/bekerns, absolute local paths + XML-twin metadata attached)
