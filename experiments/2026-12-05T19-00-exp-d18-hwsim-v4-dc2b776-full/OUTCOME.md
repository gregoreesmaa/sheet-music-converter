# Experiment Outcome: `2026-12-05T19-00-exp-d18-hwsim-v4-dc2b776-full` (`EXP-D18`)

- **Verdict:** **PROMOTE** — First **full `4,500 / 4,500` (`100%` COMPLETED!)** strict **`VARIANCE.md v4`** wave on **`hw-score-sim@7f25422f`** + **`mscz-rs@066f0990`** + **`doc-photo-degrade@14096252`** with **ALL 6 modern presets** (including **`412` `modern_tablet_stylus`**!), 6-line guitar TAB + fret numbers, `2,929 / 2,929` (`100%`) `*_photo.jpg` suffix, `--profile-mix variance_v4`, all 4 DPI buckets up to `2480 px`, and `4,500 / 4,500` 17-key `hw_meta`! Completed in **`7.48h` (`26,920.8s`)** on Kaggle CPU (`0` GPU burn, `0` pool restarts), **6/6 shards intact**, `0` missing images, **`13,801 / 13,801` absolute `bekerns` paths verified**, **`9/9` visual eyeball PASS**!

## Key Metrics (Measured)

| Metric | Value |
|---|---|
| Target / Produced | **`4,500 / 4,500` (`100.0%` COMPLETED)** |
| Wall-clock / Restarts | `26,920.8s` (`7.48h`), `0` pool restarts, `0` GPU burn |
| Base seed | `198000` (disjoint from `EXP-D11..D17`) |
| Commits | `hw-score-sim@7f25422f`, `mscz-rs@066f0990`, `doc-photo-degrade@14096252` |
| Capture parity & `*_photo.jpg` | `photo: 2,929 (65.09%)` (**`2,929 / 2,929` `100%` `*_photo.jpg`!**), `clean: 1,571 (34.91%)` |
| 4 DPI buckets (long edge) | `<1200: 832 (18.5%)`, `1200–1549: 1,964 (43.6%)`, `1550–1999: 1,175 (26.1%)`, `>=2000: 529 (11.8%)` |
| Modern 20c–21c presets (`2,475`) | `pencil_hb: 413`, `ballpoint_blue: 413`, `ballpoint_black: 413`, `fineliner_jazz: 412`, `rehearsal_annotated: 412`, **`tablet_stylus: 412`** |
| Era mix | `20c_21c: 3,155 (70.11%)`, `19c: 553 (12.29%)`, `<=18c: 792 (17.60%)` |
| Multi-staff (`>= 3` staves) | `3,409 / 4,500 (75.76%)` (`3-staff: 1,125`, `4-staff: 1,617`, `5+ staves: 667`) |
| Schema & Layer-3 & `hw_meta` | `bekern_version="full": 4,500 (100%)`, `layer_mask=15: 3,262 (72.49%)`, `100.0%` Layer-3, **`4,500 / 4,500` 17-key `hw_meta`** |
| Visual eyeball QA | **`9/9 PASS`** (`D:\tmp\exp_d18_unpacked\exp_d18_contact_sheet.jpg`: crisp `modern_tablet_stylus` clean & photo, 6-line handwritten guitar `TAB` + standard notation, spiral bright-white, `2012px` high-DPI dense piano, zero clipped notation) |

## Artifacts & Handoff

- **HF Prefix:** `gregoreesmaa/sheet-music-converter-omr` → `datasets/iter20/exp_d18_hwsim_v4_dc2b776_full/` (`shard_00..05.tar` + `manifest_exp_d18.jsonl` + `summary_exp_d18.json`)
- **Local Unpacked Manifest (ready for Agent 3):** `D:\tmp\exp_d18_unpacked\manifest_exp_d18_local.jsonl` (`4,500` rows, `0` missing images, `13,801 / 13,801` absolute `bekerns` paths verified)
- **Combined pure `v0.10.19+` / `v4` `synth_hw` pool on `D:\tmp\` (`EXP-D11..D18`):** **`35,588` pages (`25,709` `layer_mask=15`)**
- **Next queued run ALREADY `RUNNING`:** `EXP-D19` (`gregoreesmaa/omr-exp-d19-hwsim-v4-dc2b776-full`, `a2d8c2d`, `base_seed=209000`).
