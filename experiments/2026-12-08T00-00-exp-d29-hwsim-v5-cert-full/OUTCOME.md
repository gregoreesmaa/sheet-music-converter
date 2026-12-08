# EXP-D29 Outcome — Fifth 5-Way Parallel Certified Zero-Bug `VARIANCE.md v5` Wave (`5,441` Pages -> `27,484` Cumulative Certified `a66d471+d49019e`, `9/9` Eyeball PASS)

- **Experiment ID:** `2026-12-08T00-00-exp-d29-hwsim-v5-cert-full` (`EXP-D29a`..`EXP-D29e`)
- **Kaggle Kernels (5 parallel CPU workers, `0` GPU burn):**
  - `gregoreesmaa/omr-exp-d29a-hwsim-v5-cert-full` (`seed=495000`, `1,088p`) — `COMPLETE`
  - `gregoreesmaa/omr-exp-d29b-hwsim-v5-cert-full` (`seed=506000`, `1,097p`) — `COMPLETE`
  - `gregoreesmaa/omr-exp-d29c-hwsim-v5-cert-full` (`seed=517000`, `1,085p`) — `COMPLETE`
  - `gregoreesmaa/omr-exp-d29d-hwsim-v5-cert-full` (`seed=528000`, `1,089p`) — `COMPLETE`
  - `gregoreesmaa/omr-exp-d29e-hwsim-v5-cert-full` (`seed=539000`, `1,082p`) — `COMPLETE`
- **Launcher Commit:** `b6ca94b` (boosted `60%` modern `20c–21c` + `25%` `dense_choir_orch` `T6_orch 5–16st`)
- **Certified Zero-Bug Engine Commits (`5/5` verified):**
  - `hw-score-sim`: `a66d471b376a23df6ebd4bf5ca4cd75450ef4d32`
  - `doc-photo-degrade`: `d49019e08ede2c8d7342105dea6ce5d0ecf337f3`
- **Status:** **`COMPLETED` & `PROMOTED`** (`5,441` verified pages across `5/5` parallel workers in `~2.0h` wall-clock!)
- **HF Backup:** `gregoreesmaa/sheet-music-converter-omr` → `datasets/iter20/exp_d29{a..e}_hwsim_v5_cert_full/` (`10/10` shards intact)
- **Local Unpacked Manifest:** `D:\tmp\exp_d29_unpacked\manifest_exp_d29_local.jsonl` (`5,441` rows; BOTH `image` and all `16,039` `bekerns` rewritten to verified absolute local paths, `0` missing; `10` duplicate `.tar` copies reclaimed = `+2.08 GB` saved on `D:`)

## Verification & Strict `VARIANCE.md v5` Audit (`N = 5,441`)

| Gate / Metric | Measured Value | Target / Verdict |
|---|---|---|
| Total Verified Pages (`5/5` workers) | **`5,441`** (`10/10` shards) | **PASS** |
| Missing Images / Bekerns | `0 / 5,441` images, `0 / 16,039` bekerns | **PASS** |
| `train_uni_v2.validate_bekern_full_gt_rows` | **`0` offending rows (`5,441/5,441` PASS)** | **PASS** |
| Capture Parity (`photo` / `clean`) | `3,542` (`65.1%`) / `1,899` (`34.9%`) | **PASS** (`65/35`) |
| Era Distribution | `20c_21c: 4,187 (77.0%)`, `19c: 522 (9.6%)`, `<=18c: 732 (13.5%)` | **PASS** (`19c–21c = 86.5%`) |
| All 6 Modern Presets (`3,600` = `66.2%`) | `pencil_hb: 600`, `ballpoint_blue: 600`, `ballpoint_black: 600`, `fineliner_jazz: 600`, `rehearsal_annotated: 600`, **`tablet_stylus: 600`** | **PASS** |
| `dense_choir_orch` & `T6_orch` (`8–16`st) | **`1,010` `dense_choir_orch`**, **`387` `T6_orch` (`8–16`st)** (new single-wave records!) | **PASS** |
| Layer-3 Coverage | `5,441 / 5,441` (`100.0%`; `lm=15: 3,874`, `lm=14: 1,567`) | **PASS** |
| Visual Eyeball QA (3×3 Contact Sheet) | **`9/9` PASS** (`D:\tmp\exp_d29_unpacked\exp_d29_contact_sheet.jpg`) | **PASS** |

## Cumulative Certified Zero-Bug `a66d471 + d49019e` Pool On `D:\tmp\`
- `EXP-D25` (`5,507`) + `EXP-D26` (`5,501`) + `EXP-D27` (`5,505`) + `EXP-D28` (`5,530`) + `EXP-D29` (`5,441`) = **`27,484` CERTIFIED ZERO-BUG PAGES** (`2,800` `modern_tablet_stylus`, `1,791` `T6_orch 8–16st`, `4,310` `dense_choir_orch`, `45/45` visual eyeball PASS, `0` GPU burn)!
