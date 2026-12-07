# EXP-D22b Outcome — First Strict `VARIANCE.md v5` Round 9 (`hw-score-sim@286d532`) Full-Page `bekern --full` Wave (`3,750` Verified Pages, `9/9` Eyeball PASS)

- **Experiment ID:** `2026-12-06T22-40-exp-d22b-hwsim-v5-r9-full`
- **Kaggle Kernel:** `gregoreesmaa/omr-exp-d22b-hwsim-v5-r9-full` (`0` GPU burn — pure Kaggle CPU)
- **Launcher Commit:** `99adb56` (`base_seed=242000`, replacing quarantined `EXP-D22` `ee34a46`)
- **Pinned Engine Commits:**
  - `hw-score-sim`: `286d5328541910c9ad3a654e0470e12a70d3bf6f` (**Round 9 strict `VARIANCE.md v5`** era & implement conditioning + 234-style anti-mode-collapse CI gate!)
  - `mscz-rs`: `775a01523842117e7a5753ce4bc2a51614c4476d` (`bekern --full` + Layer-3)
  - `doc-photo-degrade`: `345de601ca438e81ebe45dbc4b0b013f550215bc` (`photo_prob=0.65`)
- **Status:** **`COMPLETED` & `PROMOTED`** (`3,750` verified pages from `5/6` HF shards `00, 01, 02, 04, 05` in `8.60h` / `30,968.5 s`; `shard_03` had a transient `uploaded_to_hf: False` blip and its 750 rows were cleanly excluded so `0` missing images/bekerns)
- **HF Backup:** `gregoreesmaa/sheet-music-converter-omr` → `datasets/iter20/exp_d22b_hwsim_v5_r9_full/` (`5` shards + manifests + summary = `12` files)
- **Local Unpacked Manifest:** `D:\tmp\exp_d22b_unpacked\manifest_exp_d22b_local.jsonl` (`3,750` rows; BOTH `image` and all `13,134` `bekerns` rewritten to verified absolute local paths, `0` missing; 5 duplicate `.tar` copies reclaimed = `+1.33 GB` saved on `D:`)

## Verification & Strict `VARIANCE.md v5` Audit

| Gate / Metric | Measured Value | Target / Verdict |
|---|---|---|
| Verified Unpacked Pages | **`3,750`** (`5/6` HF shards `00, 01, 02, 04, 05`) | **PASS** |
| Missing Images / Bekerns | `0 / 3,750` images, `0 / 13,134` bekerns | **PASS** |
| Capture Parity (`photo` / `clean`) | `2,401` (`64.0%`) / `1,349` (`36.0%`) | **PASS** (`65/35`) |
| `*_photo.jpg` Filename Suffix | `2,401 / 2,401` (`100.0%`) | **PASS** |
| Surgical `hw_meta` Present | `3,750 / 3,750` (`100.0%`) | **PASS** |
| Era Distribution | `20c_21c: 2,561 (68.3%)`, `<=18c: 722 (19.3%)`, `19c: 467 (12.5%)` | **PASS** (`19c–21c = 80.7%`) |
| All 6 Modern Presets | `pencil_hb: 344`, `ballpoint_blue: 336`, `ballpoint_black: 277`, `fineliner_jazz: 286`, `rehearsal_annotated: 287`, **`tablet_stylus: 398`** | **PASS** |
| 4 DPI / Width Buckets | `<1200: 1,420`, `1200-1549: 1,596`, `1550-1999: 608`, `>=2000: 126` | **PASS** |
| Layer-3 Coverage | `3,750 / 3,750` (`100.0%`; `lm=15: 2,746`, `lm=14: 1,004`) | **PASS** |
| Visual Eyeball QA (3×3 Contact Sheet) | **`9/9` PASS** (`D:\tmp\exp_d22b_unpacked\exp_d22b_contact_sheet.jpg`) | **PASS** |

## Visual Eyeball Notes (`9/9` PASS — First `VARIANCE.md v5` Round 9 Verification)
- Inspected `D:\tmp\exp_d22b_unpacked\exp_d22b_contact_sheet.jpg`: ALL 4 Round 9 `VARIANCE.md v5` fixes visually confirmed! `modern_fineliner_jazz`, `modern_ballpoint_blue`, and `modern_rehearsal_annotated` render on crisp bright-white spiral/loose paper with ZERO sepia bleed; `modern_pencil_hb` shows authentic medium-gray graphite (not crushed to dark ink); `modern_tablet_stylus` is crisp pure-white; `dense_choir_orch` (`<=18c`) and `dense_piano_2staff` (`19c`) retain authentic historical patina.

## Cumulative Pure `v0.10.19+` / `v4` / `v5` `synth_hw` Pool on `D:\tmp\`
- `EXP-D11..D21` (`49,088`) + `EXP-D22b` (`3,750`) = **`52,838` verified full-page `bekern --full` `synth_hw` pages** ready for `iter28+`!
- Parallel Kaggle CPU waves currently **`RUNNING`** (`0` GPU burn): **`EXP-D23`** (`dd61ac6`, Round 28 `fbe2926+`, `3/6` synced) and **`EXP-D24`** (`ef0d10b`, **Round 40 Wave-2 calligraphic noteheads `73e90bb+`**, just launched!).
