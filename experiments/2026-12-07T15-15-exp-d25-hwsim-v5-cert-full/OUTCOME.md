# EXP-D25 Outcome — First 5-Way Parallel Certified Zero-Bug `VARIANCE.md v5` Wave (`5,507` Pages, `hw-score-sim@a66d471` + `doc-photo-degrade@d49019e`, `9/9` Eyeball PASS)

- **Experiment ID:** `2026-12-07T15-15-exp-d25-hwsim-v5-cert-full` (`EXP-D25a`..`EXP-D25e`)
- **Kaggle Kernels (5 parallel CPU workers, `0` GPU burn):**
  - `gregoreesmaa/omr-exp-d25a-hwsim-v5-cert-full` (`seed=275000`, `1,096p`) — `COMPLETE`
  - `gregoreesmaa/omr-exp-d25b-hwsim-v5-cert-full` (`seed=286000`, `1,086p`) — `COMPLETE`
  - `gregoreesmaa/omr-exp-d25c-hwsim-v5-cert-full` (`seed=297000`, `1,097p`) — `COMPLETE`
  - `gregoreesmaa/omr-exp-d25d-hwsim-v5-cert-full` (`seed=308000`, `1,128p`) — `COMPLETE`
  - `gregoreesmaa/omr-exp-d25e-hwsim-v5-cert-full` (`seed=319000`, `1,100p`) — `COMPLETE`
- **Launcher Commit:** `beb07cf`
- **Certified Zero-Bug Engine Commits (`5/5` verified):**
  - `hw-score-sim`: `a66d471b376a23df6ebd4bf5ca4cd75450ef4d32` (`524/524` pytest PASS, `396/396 = 100%` `bekern_full` vocab coverage, Round 58 realism + all 36 `sim50` GT-fidelity fixes, ZERO Bug B missing dots, `VARIANCE.md v5 ALL_PASS = TRUE`)
  - `doc-photo-degrade`: `d49019e08ede2c8d7342105dea6ce5d0ecf337f3` (`136/136` cargo test PASS, local-mean adaptive `jbig2_1bit` + black-flood & faint-ink guards)
  - `mscz-rs`: `775a01523842117e7a5753ce4bc2a51614c4476d` (`bekern --full` + Layer-3)
- **Status:** **`COMPLETED` & `PROMOTED`** (`5,507` verified pages across `5/5` parallel workers in `~2.1h` wall-clock!)
- **HF Backup:** `gregoreesmaa/sheet-music-converter-omr` → `datasets/iter20/exp_d25{a..e}_hwsim_v5_cert_full/` (`10/10` shards intact)
- **Local Unpacked Manifest:** `D:\tmp\exp_d25_unpacked\manifest_exp_d25_local.jsonl` (`5,507` rows; BOTH `image` and all `16,881` `bekerns` rewritten to verified absolute local paths, `0` missing; `10` duplicate local `.tar` copies reclaimed = `+2.06 GB` saved on `D:`)

## Verification & Strict `VARIANCE.md v5` Audit (`N = 5,507`)

| Gate / Metric | Measured Value | Target / Verdict |
|---|---|---|
| Total Verified Pages (`5/5` workers) | **`5,507`** (`10/10` shards) | **PASS** |
| Missing Images / Bekerns | `0 / 5,507` images, `0 / 16,881` bekerns | **PASS** |
| `train_uni_v2.validate_bekern_full_gt_rows` | **`0` offending rows (`5,507/5,507` PASS)** | **PASS** |
| Capture Parity (`photo` / `clean`) | `3,611` (`65.6%`) / `1,896` (`34.4%`) | **PASS** (`65/35`) |
| `*_photo.jpg` Filename Suffix | `3,611 / 3,611` (`100.0%`) | **PASS** |
| Era Distribution | `20c_21c: 4,056 (73.7%)`, `19c: 633 (11.5%)`, `<=18c: 818 (14.9%)` | **PASS** (`19c–21c = 85.1%`) |
| All 6 Modern Presets (`3,300` = `59.9%`) | `pencil_hb: 550`, `ballpoint_blue: 550`, `ballpoint_black: 550`, `fineliner_jazz: 550`, `rehearsal_annotated: 550`, **`tablet_stylus: 550`** (`>= 500` target!) | **PASS** |
| `dense_choir_orch` & `T6_orch` (`8–16`st) | **`826` `dense_choir_orch`**, **`355` `T6_orch` (`8–16`st)** (`8:121, 9:109, 10:62, 11:16, 12:6, 13:7, 14:10, 15:12, 16:12`) | **PASS** |
| 4 DPI / Width Buckets | `<1200: 2,150`, `1200-1549: 2,108`, `1550-1999: 1,016`, `>=2000: 233` | **PASS** |
| Layer-3 Coverage | `5,507 / 5,507` (`100.0%`; `lm=15: 3,945`, `lm=14: 1,562`) | **PASS** |
| Visual Eyeball QA (3×3 Contact Sheet) | **`9/9` PASS** (`D:\tmp\exp_d25_unpacked\exp_d25_contact_sheet.jpg`) | **PASS** |

## Visual Eyeball Notes (`9/9` PASS)
- Inspected `D:\tmp\exp_d25_unpacked\exp_d25_contact_sheet.jpg`: crisp augmentation dots verified on `modern_tablet_stylus` (both pure-white export & landscape dark-desk photo), authentic `sharpie_chisel` lead sheet on folded paper, bright-white spiral `modern_rehearsal_annotated` with blue/yellow markup (zero sepia bleed), blue ballpoint with highlighter, blank unused bottom rastrum staves, and authentic 18c `dense_choir_orch` parchment.

## Next Wave Already Running (`0` Idle Gap)
- **`EXP-D26a..e`** (`c595a63`, `seeds 330000..374000`, same certified clean `a66d471` + `d49019e`) — ALL 5/5 live on Kaggle CPU (`EXP-D26a, b, c` already synced `shard_00` = `1,800` pages locally!).
