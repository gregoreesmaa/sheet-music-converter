# Experiment Outcome: `2026-12-06T02-00-exp-d19-hwsim-v4-dc2b776-full` (`EXP-D19`)

- **Verdict:** **PROMOTE** — Second **full `4,500 / 4,500` (`100%` COMPLETED!)** strict **`VARIANCE.md v4`** wave on **`hw-score-sim@7f25422f`** + **`mscz-rs@6ed929e6`** + **`doc-photo-degrade@14096252`** with **ALL 6 modern presets** (including **`412` `modern_tablet_stylus`**), **`2,990 / 2,990` (`100%`) `*_photo.jpg`**, `--profile-mix variance_v4`, all 4 DPI buckets up to `2480 px`, and `4,500 / 4,500` 17-key `hw_meta`! Completed in **`7.36h` (`26,512.4s`)** on Kaggle CPU (`0` GPU burn, `0` pool restarts), **6/6 shards intact**, `0` missing images, **`13,725 / 13,725` absolute `bekerns` paths verified**, **`9/9` visual eyeball PASS**!

## Key Metrics (Measured)

| Metric | Value |
|---|---|
| Target / Produced | **`4,500 / 4,500` (`100.0%` COMPLETED)** |
| Wall-clock / Restarts | `26,512.4s` (`7.36h`), `0` pool restarts, `0` GPU burn |
| Base seed | `209000` (disjoint from `EXP-D11..D18`) |
| Commits | `hw-score-sim@7f25422f`, `mscz-rs@6ed929e6`, `doc-photo-degrade@14096252` |
| Capture parity & `*_photo.jpg` | `photo: 2,990 (66.44%)` (**`2,990 / 2,990` `100%` `*_photo.jpg`!**), `clean: 1,510 (33.56%)` |
| 4 DPI buckets (long edge) | `<1200: 832 (18.5%)`, `1200–1549: 2,008 (44.6%)`, `1550–1999: 1,141 (25.4%)`, `>=2000: 519 (11.5%)` |
| Modern 20c–21c presets (`2,475`) | `pencil_hb: 413`, `ballpoint_blue: 413`, `ballpoint_black: 413`, `fineliner_jazz: 412`, `rehearsal_annotated: 412`, **`tablet_stylus: 412`** |
| Era mix | `20c_21c: 3,138 (69.73%)`, `19c: 557 (12.38%)`, `<=18c: 805 (17.89%)` |
| Multi-staff (`>= 3` staves) | `3,404 / 4,500 (75.64%)` (`3-staff: 1,125`, `4-staff: 1,612`, `5+ staves: 667`) |
| Schema & Layer-3 & `hw_meta` | `bekern_version="full": 4,500 (100%)`, `layer_mask=15: 3,271 (72.69%)`, `100.0%` Layer-3, **`4,500 / 4,500` 17-key `hw_meta`** |
| Visual eyeball QA | **`9/9 PASS`** (`D:\tmp\exp_d19_unpacked\exp_d19_contact_sheet.jpg`: `modern_tablet_stylus`, spiral jazz fineliner, bright-white ballpoint, 10-staff choir/orch, sepia rotated SQ on desk, zero clipped notation) |

## Artifacts & Handoff

- **HF Prefix:** `gregoreesmaa/sheet-music-converter-omr` → `datasets/iter20/exp_d19_hwsim_v4_dc2b776_full/` (`shard_00..05.tar` + `manifest_exp_d19.jsonl` + `summary_exp_d19.json`)
- **Local Unpacked Manifest (ready for Agent 3):** `D:\tmp\exp_d19_unpacked\manifest_exp_d19_local.jsonl` (`4,500` rows, `0` missing images, `13,725 / 13,725` absolute `bekerns` paths verified)
- **Combined pure `v0.10.19+` / `v4` `synth_hw` pool on `D:\tmp\` (`EXP-D11..D19`):** **`40,088` pages (`28,980` `layer_mask=15`)**!
- **Next queued run ALREADY `RUNNING`:** `EXP-D20` (`gregoreesmaa/omr-exp-d20-hwsim-v4-dc2b776-full`, `ff183fd`, `base_seed=220000`).
