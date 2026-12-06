# EXP-D20 Outcome — Strict `VARIANCE.md v4` `hw-score-sim@7f25422f` Full-Page `bekern --full` Wave (`4,500/4,500`, All 6 Modern Presets incl. `modern_tablet_stylus`)

- **Experiment ID:** `2026-12-06T10-00-exp-d20-hwsim-v4-dc2b776-full`
- **Kaggle Kernel:** `gregoreesmaa/omr-exp-d20-hwsim-v4-dc2b776-full` (`0` GPU burn — pure Kaggle CPU)
- **Launcher Commit:** `ff183fd` (`base_seed=220000`, disjoint from `EXP-D11..D19`)
- **Pinned Engine Commits:**
  - `hw-score-sim`: `7f25422fb375f4311f0e3487510271ffe2339b8c` (`variance_v4` + all 6 modern presets incl. `modern_tablet_stylus` + 6-line handwritten guitar `TAB`)
  - `mscz-rs`: `82643c0436d54ee8976752ae277517f88921f05d` (`bekern --full` + Layer-3)
  - `doc-photo-degrade`: `140962525351efac87bf7a7081384ceba76940b1` (`photo_prob=0.65`)
- **Status:** **`COMPLETED` & `PROMOTED`** (`4,500 / 4,500` pages in `4.75h` / `17,090.4 s`, `0` pool restarts)
- **HF Backup:** `gregoreesmaa/sheet-music-converter-omr` → `datasets/iter20/exp_d20_hwsim_v4_dc2b776_full/` (`6/6` shards + manifests + summary = `14/14` files)
- **Local Unpacked Manifest:** `D:\tmp\exp_d20_unpacked\manifest_exp_d20_local.jsonl` (`4,500` rows; BOTH `image` and all `13,850` `bekerns` rewritten to verified absolute local paths, `0` missing)

## Verification & Strict `VARIANCE.md v4` Audit

| Gate / Metric | Measured Value | Target / Verdict |
|---|---|---|
| Total Pages | **`4,500 / 4,500`** (`6/6` shards) | **PASS** |
| Missing Images / Bekerns | `0 / 4,500` images, `0 / 13,850` bekerns | **PASS** |
| Capture Parity (`photo` / `clean`) | `2,930` (`65.1%`) / `1,570` (`34.9%`) | **PASS** (`65/35`) |
| `*_photo.jpg` Filename Suffix | `2,930 / 2,930` (`100.0%`) | **PASS** |
| Surgical `hw_meta` Present | `4,500 / 4,500` (`100.0%`) | **PASS** |
| Era Distribution | `20c_21c: 3,175 (70.6%)`, `<=18c: 799 (17.8%)`, `19c: 526 (11.7%)` | **PASS** (19c–21c = `82.2%`) |
| All 6 Modern Presets | `pencil_hb: 413`, `ballpoint_blue: 413`, `ballpoint_black: 413`, `fineliner_jazz: 412`, `rehearsal_annotated: 412`, **`tablet_stylus: 412`** | **PASS** |
| 4 DPI / Width Buckets | `<1200: 807`, `1200-1549: 1,946`, `1550-1999: 1,206`, `>=2000: 541` | **PASS** |
| Layer-3 Coverage | `4,500 / 4,500` (`100.0%`; `lm=15: 3,281`, `lm=14: 1,219`) | **PASS** |
| Expressive Coverage | `4,037 / 4,500` (`89.71%`, `296,094` expressive tokens) | **PASS** |
| Visual Eyeball QA (3×3 Contact Sheet) | **`9/9` PASS** (`D:\tmp\exp_d20_unpacked\exp_d20_contact_sheet.jpg`) | **PASS** |

## Visual Eyeball Notes (`9/9` PASS)
- Inspected `D:\tmp\exp_d20_unpacked\exp_d20_contact_sheet.jpg`: clean diversity across `modern_tablet_stylus` (both clean bright-white `2155 px` export and dark-desk photo `1608 px`), `modern_ballpoint_black` (landscape & portrait spiral-bound notebooks), `modern_rehearsal_annotated` (spiral-bound full score photo), `cont_clef_sq` (archival landscape string quartet), and `dense_piano_2staff` (aged faint-ink photos with realistic crease/highlighter). Zero clipped notation, zero broken glyphs, zero missing margins.

## Cumulative Pure `v0.10.19+` / `v4` `synth_hw` Pool on `D:\tmp\`
- `EXP-D11..D19` (`40,088`) + `EXP-D20` (`4,500`) = **`44,588` verified full-page `bekern --full` `synth_hw` pages** ready for `iter27+`!
- Next Kaggle CPU wave **`EXP-D21`** (`49d5ce2`, `base_seed=231000`) is already **`RUNNING`** (`0` idle time).
