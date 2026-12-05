# Experiment Outcome: `2026-12-05T10-00-exp-d17-hwsim-v4-dc2b776-full` (`EXP-D17`)

- **Verdict:** **PROMOTE** — First full strict **`VARIANCE.md v4`** wave on **`hw-score-sim@461f8b55`** + **`mscz-rs@9f307b85`** + **`doc-photo-degrade@435b1025`** (`--profile-mix variance_v4`, `*_photo.jpg` filename suffix preserved `2,669/2,669`, all 4 DPI buckets populated up to `2480 px`, all 17 `hw_meta` keys populated `4,088/4,088`). Produced **`4,088` clean pages** in **`6.74h` (`24,268.9s`)** on Kaggle CPU (`0` GPU burn, `0` pool restarts; stopped cleanly at `4,500 - 412 = 4,088` because `modern_tablet_stylus`'s `412` quota wasn't in `schedule_pattern`, already fixed in `EXP-D18` `d54a57c`!), **6/6 shards intact**, `0` missing images, **`12,527 / 12,527` absolute `bekerns` paths verified**, **`9/9` visual eyeball PASS**!

## Key Metrics (Measured)

| Metric | Value |
|---|---|
| Target / Produced | `4,088` clean pages (`100%` of scheduled subclusters; `412` `modern_tablet_stylus` fixed in `EXP-D18`) |
| Wall-clock / Restarts | `24,268.9s` (`6.74h`), `0` pool restarts, `0` GPU burn |
| Base seed | `187000` (disjoint from `EXP-D11..D16`) |
| Commits | `hw-score-sim@461f8b55`, `mscz-rs@9f307b85`, `doc-photo-degrade@435b1025` |
| Capture parity & `*_photo.jpg` | `photo: 2,669 (65.29%)` (**`2,669 / 2,669` `100%` `*_photo.jpg`!**), `clean: 1,419 (34.71%)` |
| 4 DPI buckets (long edge) | `<1200: 743 (18.2%)`, `1200–1549: 1,845 (45.1%)`, `1550–1999: 1,020 (25.0%)`, `>=2000: 480 (11.7%)` |
| Era mix | `20c_21c: 2,788 (68.20%)`, `19c: 530 (12.96%)`, `<=18c: 770 (18.84%)` |
| Multi-staff (`>= 3` staves) | `2,999 / 4,088 (73.36%)` (`3-staff: 821`, `4-staff: 1,533`, `5+ staves: 645`) |
| Schema & Layer-3 & `hw_meta` | `bekern_version="full": 4,088 (100%)`, `layer_mask=15: 2,899 (70.91%)`, `100.0%` Layer-3, **`4,088 / 4,088` 17-key `hw_meta`** |
| Visual eyeball QA | **`9/9 PASS`** (`D:\tmp\exp_d17_unpacked\exp_d17_contact_sheet.jpg`: `1257px–2064px`, spiral bright-white, 3-hole punched, rehearsal-annotated, sticky notes, highlighters, `variance_v4` lighting, zero clipped notation) |

## Artifacts & Handoff

- **HF Prefix:** `gregoreesmaa/sheet-music-converter-omr` → `datasets/iter20/exp_d17_hwsim_v4_dc2b776_full/` (`shard_00..05.tar` + `manifest_exp_d17.jsonl` + `summary_exp_d17.json`)
- **Local Unpacked Manifest (ready for Agent 3):** `D:\tmp\exp_d17_unpacked\manifest_exp_d17_local.jsonl` (`4,088` rows, `0` missing images, `12,527 / 12,527` absolute `bekerns` paths verified)
- **Combined pure `v0.10.19+` / `v4` `synth_hw` pool on `D:\tmp\` (`EXP-D11..D17`):** **`31,088` pages (`22,447` `layer_mask=15`)**
- **Next queued run ALREADY `RUNNING`:** `EXP-D18` (`gregoreesmaa/omr-exp-d18-hwsim-v4-dc2b776-full`, `d54a57c`, `base_seed=198000`, `modern_tablet_stylus` wired into `schedule_pattern` for full `4,500/4,500`!).
