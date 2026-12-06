# Experiment Outcome: `2026-12-05T13-30-ns-v4-wave13-pure-hw-19c21c-t4` (`Wave 13`)

- **Verdict:** **PROMOTE** — **ALL-TIME RECORD PURE-HW HARVEST!** Decoded `1,802` strictly HW-tagged `19c–21c` archival manuscripts (`0` prints, `0` `polona_pl`, `0` `wikimedia`, `0` `archive.org`) in **`265.16 min` (`4.42h`, `~15.7h` weekly Kaggle T4 quota still remaining!)** on Kaggle 2× T4 FP16 using **`checkpoints/iter25_s2/milestones/step_004000_ema.pt`**, accepting **`530 / 1,802` (`29.41%` — all-time record pure-HW strict accept rate!)** → **`480 / 530` (`90.57%`) KEPT** by `prune_bad_real_hw.py`, **`0` missing images/bekerns**, **`9/9` (`100%`) genuine handwritten visual eyeball PASS**!

## Key Metrics (Measured)

| Metric | Value |
|---|---|
| Teacher checkpoint | `checkpoints/iter25_s2/milestones/step_004000_ema.pt` (`bekern-full`, FP16 `--no-bf16`) |
| Input pool | `4,300` strictly HW-tagged `19c–21c` manuscripts (`gregoreesmaa/omr-ns-v4-wave11-input`, `0` prints) |
| Runtime / GPU burn | `265.16 min` (`4.42h`) across `10/10` chunks (`2× T4`, `~15.7h` remaining) |
| Decoded / Accepted (strict gate) | **`1,802` decoded → `530` accepted (`29.41%`)** |
| Post-`prune_bad_real_hw.py` | **`480 / 530` KEPT (`90.57%`)**, `50` rejected (`36` monophonic_labeled_multistaff, `9` confident_grouping_mismatch, `6` total_staves_mismatch, `2` blank_staves) |
| Local integrity | `0` missing images, `0` missing bekerns (all `image` & `bekerns` rewritten to absolute local paths) |
| Era mix (`480`) | **`19c: 324 (67.5%)`, `20c_21c: 156 (32.5%)`** (**`100.0%` `19c–21c`**) |
| Multi-staff mix (`480`) | `2-staff: 166`, **`3-staff: 152`**, **`4-staff: 75`**, **`5-staff: 12`**, **`6-staff: 8`**, `1-staff: 67` (**`86.0%` multi-staff**, **`51.5%` `3–6` staves!**) |
| Top archives | BSB Munich (`211`), SLUB Dresden (`149`), BLB Karlsruhe (`118`), ULB Darmstadt (`22`), SBB Berlin (`18`), ÖNB Vienna (`8`) |
| Visual eyeball QA | **`9/9 PASS — 100% genuine handwritten manuscripts, 0 prints!`** (`D:\tmp\real-hw-pseudolabels-v4-wave13\wave13_eyeball_contact_sheet.jpg`: exact visual staff-count match on all 9 tiles, including 20c–21c light pencil ÖNB 3-staff, SLUB 4-staff, BLB/BSB 3-staff Lieder) |

## Artifacts & Handoff

- **HF Prefix:** `gregoreesmaa/sheet-music-converter-omr` → `datasets/iter20/real_hw_pseudo_v4_wave13_pure_hw_19c21c_t4/` (`10` chunks + merged manifest + summary)
- **Local Pruned Manifest (ready for Agent 3):** `D:\tmp\real-hw-pseudolabels-v4-wave13\manifest_wave13_pruned.jsonl` (`480` rows, `0` missing images/bekerns, absolute local paths)
- **Next GPU run queued behind Wave 13:** `Wave 14a` v2 (`593834b`, Dual-Teacher Consensus: `iter25_s2 4k` + `EXP-L5b 200`, `1,500` `20c_21c` pages).
