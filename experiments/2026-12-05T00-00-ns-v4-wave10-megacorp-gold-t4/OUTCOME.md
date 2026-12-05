# Experiment Outcome: `2026-12-05T00-00-ns-v4-wave10-megacorp-gold-t4` (`Wave 10`)

- **Verdict:** **PROMOTE (with Eyeball QA Note)** — First full 10-chunk Kaggle 2× T4 FP16 harvest after the `2026-12-05T00:00Z` weekly quota reset (`323.31 min` / `5.39h`, `~24.6h` remaining). Decoded `1,384` unseen `19c–21c` non-polona Mega-Corpus GOLD priority pages using **`EXP-L3 step_000400.pt`** (`NS v0.3 55.77`, `HWM 42.27`, `15.0% CFR_HWM`) under `_passes_strict_bekern_full_multistaff_gate`, accepting **`335` (`24.21%` — all-time record volume, 2.0× Wave 9's `167`, 5.6× Wave 8's `60`)**, with **`317 / 335` (`94.63%`)** retained by `prune_bad_real_hw.py`.

## Key Metrics (Measured)

| Metric | Value |
|---|---|
| Teacher checkpoint | `checkpoints/exp_l3_grpo_v23_iter23/step_000400.pt` (`bekern-full`, FP16 `--no-bf16`) |
| Input pool | `4,215` non-polona `19c–21c` Mega-Corpus GOLD priority pages (`gregoreesmaa/omr-ns-v4-wave10-input`) |
| Runtime / GPU burn | `323.31 min` (`5.39h`) across `10/10` chunks (`2× T4`) |
| Decoded / Accepted (strict gate) | **`1,384` decoded → `335` accepted (`24.21%`)** |
| Post-`prune_bad_real_hw.py` | **`317 / 335` KEPT (`94.63%`)**, `18` rejected (`10` grouping mismatch, `4` monophonic labeled multistaff, `3` total staves mismatch, `2` unsplit double-spreads) |
| Local integrity | `0` missing images, `0` missing bekern files (`manifest_wave10_pruned.jsonl`) |
| Era mix (pruned `317`) | **`19c: 186 (58.68%)`, `20c_21c: 131 (41.32%)`** (`100%` `19c–21c`, `0` `polona_pl`) |
| Multi-staff mix (pruned `317`) | `2-staff: 152 (47.9%)`, `3-staff: 101 (31.9%)`, `4-staff: 10 (3.2%)`, `6-staff: 6 (1.9%)`, `1-staff: 48 (15.1%)` (**`84.9%` multi-staff**, **`36.9%` `3+` staves**) |
| Top archives | BSB Munich (`93`), ÖNB Vienna (`61`), Wikimedia (`42`), SLUB Dresden (`34`), ULB Darmstadt (`27`), Internet Archive (`16`) |

## Visual Eyeball QA (`D:\tmp\real-hw-pseudolabels-v4-wave10\wave10_eyeball_contact_sheet.jpg`)

- **Layout & Multi-Staff Accuracy:** **`9/9 PASS`** — every tile is a clean single-page score with exact visual staff-count match (`hdr_sd == modal_body` matches visual staves `1/2/3` on all 9 pages, `0` double-spreads, `0` non-music).
- **Important Source Finding (`5/9` genuine HW, `4/9` vintage 19c engraved prints):** The upstream `wave10_gold_priority_queue.jsonl` (from Mega-Corpus `unlabeled_hw`) contains ~40–45% vintage 19c engraved prints (e.g., Wikimedia hymnal, ULB Darmstadt engraved vocal score, BSB/ÖNB 19c piano prints) alongside crisp genuine 19c/20c handwritten manuscripts.
  - **Actionable recommendation:** All `317` pages are valid `EXP-U01` interior-shingle GOLD retrieval candidates (and valid `bekern-full` archival scores), but before mixing into a pure `real_hw` training bucket, Agent 3 should run a printed-vs-HW filter (or tag engraved prints as `archival_print` rather than `real_hw_pseudo`).

## Artifacts & Handoff

- **HF Prefix:** `gregoreesmaa/sheet-music-converter-omr` → `datasets/iter20/real_hw_pseudo_v4_wave10_megacorp_gold_t4/` (`10` chunks + merged manifest + summary)
- **Local Pruned Manifest:** `D:\tmp\real-hw-pseudolabels-v4-wave10\manifest_wave10_pruned.jsonl` (`317` rows, `0` missing images/bekerns, absolute local paths)
- **Prune Report / Blocklist:** `D:\tmp\real-hw-pseudolabels-v4-wave10\prune_report_wave10.json`, `blocklist_wave10.json`
- **Eyeball Contact Sheet:** `D:\tmp\real-hw-pseudolabels-v4-wave10\wave10_eyeball_contact_sheet.jpg`
