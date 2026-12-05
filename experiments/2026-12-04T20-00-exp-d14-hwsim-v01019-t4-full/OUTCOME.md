# Experiment Outcome: `2026-12-04T20-00-exp-d14-hwsim-v01019-t4-full` (`EXP-D14`)

- **Verdict:** **PROMOTE** — `4,500 / 4,500` pure `hw-score-sim@5e9be3a8` (`v0.10.19+`) + `doc-photo-degrade@bcd03ada` + `mscz-rs@2f07c321` full-page `bekern --full` handwritten pages generated in **`5.88h` (`21,152.3s`)** on Kaggle CPU (`0` GPU burn, `0` pool restarts), **6/6 shards intact** on HF and unpacked locally (`0` missing images), **`9/9` visual eyeball PASS**.

## Key Metrics (Measured)

| Metric | Value |
|---|---|
| Target / Produced | `4,500 / 4,500` (`100%`) |
| Wall-clock / Restarts | `21,152.3s` (`5.88h`), `0` pool restarts, `0` GPU burn |
| Base seed | `154000` (disjoint from `EXP-D11..D13`) |
| Commits | `hw-score-sim@5e9be3a8`, `mscz-rs@2f07c321`, `doc-photo-degrade@bcd03ada` |
| Capture parity | `photo: 2,908 (64.62%)`, `clean: 1,592 (35.38%)` |
| Era mix | `20c_21c: 3,171 (70.47%)`, `19c: 531 (11.80%)`, `<=18c: 798 (17.73%)` |
| Clusters | `modern_presets_20c21c: 2,475 (55.0%)`, `archival_cont_clef: 1,350 (30.0%)`, `archival_dense_polyphony: 675 (15.0%)` |
| Multi-staff (`>= 3` staves) | `3,464 / 4,500 (76.98%)` (`3-staff: 1,115`, `4-staff: 1,691`, `5+ staves: 658`) |
| Schema & Layer-3 | `bekern_version="full": 4,500 (100%)`, `layer_mask=15: 3,255 (72.33%)`, `layer_mask=14: 1,245 (27.67%)`, `100.0%` Layer-3 (`4,500/4,500`) |
| Expressive coverage | `4,069 / 4,500 (90.42%)`, `289,263` tokens |
| Visual eyeball QA | **`9/9 PASS`** (`D:\tmp\exp_d14_unpacked\exp_d14_contact_sheet.jpg`: clean & photo modern ballpoint/pencil/fineliner + archival 19c/18c SQ, zero clipped notation or broken glyphs) |

## Artifacts & Handoff

- **HF Prefix:** `gregoreesmaa/sheet-music-converter-omr` → `datasets/iter20/exp_d14_hwsim_v01019_t4_full/` (`shard_00..05.tar` + `manifest_exp_d14.jsonl` + `summary_exp_d14.json`)
- **Local Unpacked Manifest (ready for Agent 3):** `D:\tmp\exp_d14_unpacked\manifest_exp_d14_local.jsonl` (`4,500` rows, `0` missing images)
- **Combined pure `v0.10.19+` `synth_hw` pool on `D:\tmp\` (`EXP-D11..D14`):** **`18,000` pages (`13,021` `layer_mask=15`)**
- **Next queued run:** `EXP-D15` (`gregoreesmaa/omr-exp-d15-hwsim-v01020-v4-full`, `base_seed=165000`, `hw-score-sim` v4 `6b6a4cd`/`e0d1210`) already pushed & `RUNNING` on Kaggle CPU.
