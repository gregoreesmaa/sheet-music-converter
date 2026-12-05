# Experiment Outcome: `2026-12-05T08-00-ns-v4-wave12-pre-engraved-gold-t4` (`Wave 12`)

- **Verdict:** **PROMOTE** — Biggest single strict `bekern-full` harvest to date! Decoded `988` vintage engraved archival prints with verified digital XML twins in **`215.99 min` (`3.60h`)** on Kaggle 2× T4 FP16 using **`checkpoints/iter25_s2/milestones/step_004000_ema.pt`** (`ALS 89.53, 0.00% CFR`) with our new `--no-exclude-printed-suspects --no-printed-visual-gate --max-pure-white-frac 0.99` flags (`2bf874c`), accepting **`526 / 988` (`53.24%` strict multi-staff accept rate!)** — **`526 / 526` (`100.0%`) retained by `prune_bad_real_hw.py` (`0` rejected)**, **`526 / 526` matched to verified XML twins**, **`9/9` visual eyeball PASS**!

## Key Metrics (Measured)

| Metric | Value |
|---|---|
| Teacher checkpoint | `checkpoints/iter25_s2/milestones/step_004000_ema.pt` (`bekern-full`, FP16 `--no-bf16`) |
| Input pool | `2,030` `pre_engraved` archival pages across `258` works & `183` verified XML twins (`gregoreesmaa/omr-ns-v4-wave12-pre-engraved-gold-input`) |
| Runtime / GPU burn | `215.99 min` (`3.60h`) across `6/6` chunks (`2× T4`, `~21.0h` weekly quota remaining) |
| Decoded / Accepted (strict gate) | **`988` decoded → `526` accepted (`53.24%`)** |
| Post-`prune_bad_real_hw.py` | **`526 / 526` KEPT (`100.0%`, `0` rejected)** |
| Local integrity & XML twins | `0` missing images, `0` missing bekerns, **`526 / 526` (`100%`)** joined with `xml_twin_path` / `digital_path` / `digital_work_id` / `match_tier` |
| Era mix (`526`) | **`19c: 326 (62.0%)`, `20c_21c: 118 (22.4%)` (`84.4%` `19c–21c`)**, `<=18c: 82 (15.6%)` |
| Multi-staff mix (`526`) | `2-staff: 292 (55.5%)`, `3-staff: 96 (18.3%)`, `6-staff: 37 (7.0%)`, `4-staff: 22 (4.2%)`, `5-staff: 1`, `1-staff: 78` (**`85.2%` multi-staff**, **`29.7%` `3+` staves**) |
| Visual eyeball QA | **`9/9 PASS`** (`D:\tmp\pre-engraved-pseudolabels-v4-wave12\wave12_eyeball_contact_sheet.jpg`: exact visual staff-count match on all 9 tiles including 6-staff Palestrina, 3-staff Mendelssohn/Żeleński, vintage Chopin/Czerny/Mozart; `0` blanks/covers/double-spreads) |

## Artifacts & Handoff

- **HF Prefix:** `gregoreesmaa/sheet-music-converter-omr` → `datasets/iter20/pre_engraved_pseudo_v4_wave12_gold_t4/` (`6` chunks + merged manifest + summary)
- **Local Pruned Manifest (ready for `align_gold_via_bekern.py` & Agent 3):** `D:\tmp\pre-engraved-pseudolabels-v4-wave12\manifest_wave12_pruned.jsonl` (`526` rows, `0` missing images/bekerns, absolute local paths + `xml_twin_path` / `digital_path` attached)
- **Next GPU run ALREADY `RUNNING`:** `Wave 11b` (`gregoreesmaa/omr-ns-v4-wave11b-hw-gold-t4`, `78ed6ff`, `965` pure-HW XML-twin GOLD pages + `iter25_s2 4k`, 4 chunks) jumped straight to **`RUNNING`** in 3 seconds!
