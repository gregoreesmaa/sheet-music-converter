# EXP-D21 Outcome — Strict `VARIANCE.md v4` `hw-score-sim@9ccd127` (Pre-R1, Unaffected) Full-Page `bekern --full` Wave (`4,500/4,500`, All 6 Modern Presets incl. `modern_tablet_stylus`)

- **Experiment ID:** `2026-12-06T16-00-exp-d21-hwsim-v4-dc2b776-full`
- **Kaggle Kernel:** `gregoreesmaa/omr-exp-d21-hwsim-v4-dc2b776-full` (`0` GPU burn — pure Kaggle CPU)
- **Launcher Commit:** `49d5ce2` (`base_seed=231000`, disjoint from `EXP-D11..D20`)
- **Pinned Engine Commits:**
  - `hw-score-sim`: `9ccd127c1a96c2d0ef16d0dc530a8c298d70a23a` (`feat(rw-17)` — **strictly pre-R1**, 100% unaffected by the R1–R8 mode-collapse regression!)
  - `mscz-rs`: `775a01523842117e7a5753ce4bc2a51614c4476d` (`bekern --full` + Layer-3)
  - `doc-photo-degrade`: `345de601ca438e81ebe45dbc4b0b013f550215bc` (`photo_prob=0.65`)
- **Status:** **`COMPLETED` & `PROMOTED`** (`4,500 / 4,500` pages in `7.58h` / `27,301.8 s`, `0` pool restarts)
- **HF Backup:** `gregoreesmaa/sheet-music-converter-omr` → `datasets/iter20/exp_d21_hwsim_v4_dc2b776_full/` (`6/6` shards + manifests + summary = `14/14` files)
- **Local Unpacked Manifest:** `D:\tmp\exp_d21_unpacked\manifest_exp_d21_local.jsonl` (`4,500` rows; BOTH `image` and all `13,921` `bekerns` rewritten to verified absolute local paths, `0` missing; 6 duplicate local `.tar` copies reclaimed = `+1.57 GB` saved on `D:`)

## Verification & Strict `VARIANCE.md v4` Audit

| Gate / Metric | Measured Value | Target / Verdict |
|---|---|---|
| Total Pages | **`4,500 / 4,500`** (`6/6` shards) | **PASS** |
| Missing Images / Bekerns | `0 / 4,500` images, `0 / 13,921` bekerns | **PASS** |
| Capture Parity (`photo` / `clean`) | `2,933` (`65.2%`) / `1,567` (`34.8%`) | **PASS** (`65/35`) |
| `*_photo.jpg` Filename Suffix | `2,933 / 2,933` (`100.0%`) | **PASS** |
| Surgical `hw_meta` Present | `4,500 / 4,500` (`100.0%`) | **PASS** |
| Era Distribution | `20c_21c: 3,193 (71.0%)`, `<=18c: 780 (17.3%)`, `19c: 527 (11.7%)` | **PASS** (`19c–21c = 82.7%`) |
| All 6 Modern Presets | `pencil_hb: 413`, `ballpoint_blue: 413`, `ballpoint_black: 413`, `fineliner_jazz: 412`, `rehearsal_annotated: 412`, **`tablet_stylus: 412`** | **PASS** |
| 4 DPI / Width Buckets | `<1200: 1,633`, `1200-1549: 1,906`, `1550-1999: 782`, `>=2000: 179` | **PASS** |
| Layer-3 Coverage | `4,500 / 4,500` (`100.0%`; `lm=15: 3,291`, `lm=14: 1,209`) | **PASS** |
| Expressive Coverage | `4,085 / 4,500` (`90.78%`, `304,828` expressive tokens) | **PASS** |
| Visual Eyeball QA (3×3 Contact Sheet) | **`9/9` PASS** (`D:\tmp\exp_d21_unpacked\exp_d21_contact_sheet.jpg`) | **PASS** |

## Visual Eyeball Notes (`9/9` PASS)
- Inspected `D:\tmp\exp_d21_unpacked\exp_d21_contact_sheet.jpg`: clean diversity across `modern_pencil_hb` (authentic graphite tone), `modern_ballpoint_black` (bright-white landscape photo), `modern_ballpoint_blue` (authentic blue ballpoint), `modern_rehearsal_annotated` (clean bright-white rehearsal full score with lyrics & dynamics), `dense_piano_2staff`, `cont_clef_sq`, and `cont_clef_chamber_vocal` (spiral-bound & landscape parchment). Zero R1–R8 sepia/hairline collapse, zero clipped notation, zero broken glyphs.

## Cumulative Pure `v0.10.19+` / `v4` `synth_hw` Pool on `D:\tmp\`
- `EXP-D11..D20` (`44,588`) + `EXP-D21` (`4,500`) = **`49,088` verified full-page `bekern --full` `synth_hw` pages** ready for `iter28+`!
- Next Kaggle CPU wave **`EXP-D22b`** (`99adb56`, `hw-score-sim@286d532` Round 9 strict `VARIANCE.md v5`, `base_seed=242000`) is already **`RUNNING`** (`1/6` shards synced locally; quarantined `EXP-D22` `ee34a46` excluded).
