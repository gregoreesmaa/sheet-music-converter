# Experiment Outcome: `2026-12-05T04-00-exp-d16-hwsim-v01020-v4-full` (`EXP-D16`)

- **Verdict:** **PROMOTE** — Second full `4,500 / 4,500` wave on **`hw-score-sim@e0d1210` (`v4`)** + `mscz-rs@960dd04` + `doc-photo-degrade@99db20b`, completed in **`6.10h` (`21,976.9s`)** on Kaggle CPU (`0` GPU burn, `0` pool restarts), **6/6 shards intact**, `0` missing images, **`13,096 / 13,096` absolute `bekerns` paths verified**, **`4,500 / 4,500` `hw_meta` present**, **`9/9` visual eyeball PASS**.

## Key Metrics (Measured)

| Metric | Value |
|---|---|
| Target / Produced | `4,500 / 4,500` (`100%`) |
| Wall-clock / Restarts | `21,976.9s` (`6.10h`), `0` pool restarts, `0` GPU burn |
| Base seed | `176000` (disjoint from `EXP-D11..D15`) |
| Commits | `hw-score-sim@e0d1210`, `mscz-rs@960dd04`, `doc-photo-degrade@99db20b` |
| Capture parity | `photo: 2,974 (66.09%)`, `clean: 1,526 (33.91%)` |
| Era mix | `20c_21c: 3,157 (70.16%)`, `19c: 524 (11.64%)`, `<=18c: 819 (18.20%)` |
| Multi-staff (`>= 3` staves) | `3,467 / 4,500 (77.04%)` (`3-staff: 1,120`, `4-staff: 1,709`, `5+ staves: 638`) |
| Schema & Layer-3 | `bekern_version="full": 4,500 (100%)`, `layer_mask=15: 3,253 (72.29%)`, `layer_mask=14: 1,247 (27.71%)`, `100.0%` Layer-3, `hw_meta: 4,500 (100%)` |
| Expressive coverage | `4,057 / 4,500 (90.16%)`, `291,474` tokens |
| Visual eyeball QA | **`9/9 PASS`** (`D:\tmp\exp_d16_unpacked\exp_d16_contact_sheet.jpg`: spiral-bound bright-white & kraft notebooks, fineliner/ballpoint/pencil/archival sepia, highlighter & stain realism, zero clipped notation) |

## Artifacts & Handoff

- **HF Prefix:** `gregoreesmaa/sheet-music-converter-omr` → `datasets/iter20/exp_d16_hwsim_v01020_v4_full/` (`shard_00..05.tar` + `manifest_exp_d16.jsonl` + `summary_exp_d16.json`)
- **Local Unpacked Manifest (ready for Agent 3 / Agent 5):** `D:\tmp\exp_d16_unpacked\manifest_exp_d16_local.jsonl` (`4,500` rows, `0` missing images, `13,096 / 13,096` absolute `bekerns` paths verified)
- **Combined pure `v0.10.19+` `synth_hw` pool on `D:\tmp\` (`EXP-D11..D16`):** **`27,000` pages (`19,548` `layer_mask=15`)**
- **Next queued run ALREADY `RUNNING`:** `EXP-D17` (`gregoreesmaa/omr-exp-d17-hwsim-v4-dc2b776-full`, `79e646e`, `base_seed=187000`, first `VARIANCE.md v4` strict runner with `hw-score-sim@dc2b776+`, `*_photo.jpg`, `--profile-mix variance_v4`, `modern_tablet_stylus`, 4 DPI buckets, `style_dict=style_arg`).
