# Experiment Outcome: `2026-12-05T02-00-exp-d15-hwsim-v01020-v4-full` (`EXP-D15`)

- **Verdict:** **PROMOTE** — First full `4,500 / 4,500` wave on **`hw-score-sim@e0d1210` (`v4`: bright-white paper, spiral-bound notebooks, `clef-p-2`/`lines-1..4`/`nh-x`/`mrep-1/2`, `hw_meta`)** + `mscz-rs@960dd04` + `doc-photo-degrade@99db20b`, completed in **`6.15h` (`22,123.3s`)** on Kaggle CPU (`0` GPU burn, `0` pool restarts), **6/6 shards intact**, `0` missing images, **`12,997 / 12,997` absolute `bekerns` paths verified**, **`4,500 / 4,500` `hw_meta` present**, **`9/9` visual eyeball PASS**.

## Key Metrics (Measured)

| Metric | Value |
|---|---|
| Target / Produced | `4,500 / 4,500` (`100%`) |
| Wall-clock / Restarts | `22,123.3s` (`6.15h`), `0` pool restarts, `0` GPU burn |
| Base seed | `165000` (disjoint from `EXP-D11..D14`) |
| Commits | `hw-score-sim@e0d1210`, `mscz-rs@960dd04`, `doc-photo-degrade@99db20b` |
| Capture parity | `photo: 2,884 (64.09%)`, `clean: 1,616 (35.91%)` |
| Era mix | `20c_21c: 3,183 (70.73%)`, `19c: 524 (11.64%)`, `<=18c: 793 (17.62%)` |
| Multi-staff (`>= 3` staves) | `3,464 / 4,500 (76.98%)` (`3-staff: 1,118`, `4-staff: 1,706`, `5+ staves: 640`) |
| Schema & Layer-3 | `bekern_version="full": 4,500 (100%)`, `layer_mask=15: 3,274 (72.76%)`, `layer_mask=14: 1,226 (27.24%)`, `100.0%` Layer-3, `hw_meta: 4,500 (100%)` |
| Expressive coverage | `4,065 / 4,500 (90.33%)`, `289,515` tokens |
| Visual eyeball QA | **`9/9 PASS`** (`D:\tmp\exp_d15_unpacked\exp_d15_contact_sheet.jpg`: spiral-bound left/top bright-white notebooks, ballpoint/pencil/archival sepia, fold creases, zero clipped notation) |

## Artifacts & Handoff

- **HF Prefix:** `gregoreesmaa/sheet-music-converter-omr` → `datasets/iter20/exp_d15_hwsim_v01020_v4_full/` (`shard_00..05.tar` + `manifest_exp_d15.jsonl` + `summary_exp_d15.json`)
- **Local Unpacked Manifest (ready for Agent 3):** `D:\tmp\exp_d15_unpacked\manifest_exp_d15_local.jsonl` (`4,500` rows, `0` missing images, `12,997 / 12,997` absolute `bekerns` paths verified)
- **Combined pure `v0.10.19+` `synth_hw` pool on `D:\tmp\` (`EXP-D11..D15`):** **`22,500` pages (`16,295` `layer_mask=15`)**
- **Next queued run:** `EXP-D16` (`gregoreesmaa/omr-exp-d16-hwsim-v01020-v4-full`, `base_seed=176000`) already pushed & **`RUNNING`** on Kaggle CPU.
