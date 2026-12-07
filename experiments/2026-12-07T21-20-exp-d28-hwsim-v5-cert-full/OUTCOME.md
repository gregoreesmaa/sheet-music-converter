# EXP-D28 Outcome — Fourth 5-Way Parallel Certified Zero-Bug `VARIANCE.md v5` Wave (`5,530` Pages -> `22,043` Cumulative Certified `a66d471+d49019e` = `100%` Legacy `hw_sim` Replacement for `iter29`!)

- **Experiment ID:** `2026-12-07T21-20-exp-d28-hwsim-v5-cert-full` (`EXP-D28a`..`EXP-D28e`)
- **Kaggle Kernels (5 parallel CPU workers, `0` GPU burn):**
  - `gregoreesmaa/omr-exp-d28a-hwsim-v5-cert-full` (`seed=440000`, `1,123p`) — `COMPLETE`
  - `gregoreesmaa/omr-exp-d28b-hwsim-v5-cert-full` (`seed=451000`, `1,103p`) — `COMPLETE`
  - `gregoreesmaa/omr-exp-d28c-hwsim-v5-cert-full` (`seed=462000`, `1,082p`) — `COMPLETE`
  - `gregoreesmaa/omr-exp-d28d-hwsim-v5-cert-full` (`seed=473000`, `1,109p`) — `COMPLETE`
  - `gregoreesmaa/omr-exp-d28e-hwsim-v5-cert-full` (`seed=484000`, `1,113p`) — `COMPLETE`
- **Launcher Commit:** `57ad094`
- **Certified Zero-Bug Engine Commits (`5/5` verified):**
  - `hw-score-sim`: `a66d471b376a23df6ebd4bf5ca4cd75450ef4d32`
  - `doc-photo-degrade`: `d49019e08ede2c8d7342105dea6ce5d0ecf337f3`
- **Status:** **`COMPLETED` & `PROMOTED`** (`5,530` verified pages across `5/5` parallel workers)
- **HF Backup:** `gregoreesmaa/sheet-music-converter-omr` → `datasets/iter20/exp_d28{a..e}_hwsim_v5_cert_full/` (`10/10` shards intact)
- **Local Unpacked Manifest:** `D:\tmp\exp_d28_unpacked\manifest_exp_d28_local.jsonl` (`5,530` rows; BOTH `image` and all `16,917` `bekerns` rewritten to verified absolute local paths, `0` missing; `10` duplicate `.tar` copies reclaimed = `+2.08 GB` saved on `D:`)

## Verification & Strict `VARIANCE.md v5` Audit (`N = 5,530`)

| Gate / Metric | Measured Value | Target / Verdict |
|---|---|---|
| Total Verified Pages (`5/5` workers) | **`5,530`** (`10/10` shards) | **PASS** |
| Missing Images / Bekerns | `0 / 5,530` images, `0 / 16,917` bekerns | **PASS** |
| `train_uni_v2.validate_bekern_full_gt_rows` | **`0` offending rows (`5,530/5,530` PASS)** | **PASS** |
| Capture Parity (`photo` / `clean`) | `3,634` (`65.7%`) / `1,896` (`34.3%`) | **PASS** (`65/35`) |
| Era Distribution | `20c_21c: 4,063 (73.5%)`, `19c: 621 (11.2%)`, `<=18c: 846 (15.3%)` | **PASS** (`19c–21c = 84.7%`) |
| All 6 Modern Presets (`3,300` = `59.7%`) | `pencil_hb: 550`, `ballpoint_blue: 550`, `ballpoint_black: 550`, `fineliner_jazz: 550`, `rehearsal_annotated: 550`, **`tablet_stylus: 550`** | **PASS** |
| `dense_choir_orch` & `T6_orch` (`8–16`st) | **`824` `dense_choir_orch`**, **`374` `T6_orch` (`8–16`st)** | **PASS** |
| Layer-3 Coverage | `5,530 / 5,530` (`100.0%`; `lm=15: 3,932`, `lm=14: 1,598`) | **PASS** |
| Visual Eyeball QA (3×3 Contact Sheet) | **`9/9` PASS** (`D:\tmp\exp_d28_unpacked\exp_d28_contact_sheet.jpg`) | **PASS** |

## Grand Total Certified Zero-Bug `a66d471 + d49019e` Pool On `D:\tmp\` (`100%` Legacy `hw_sim` Replacement for `iter29`)
- `EXP-D25` (`5,507`) + `EXP-D26` (`5,501`) + `EXP-D27` (`5,505`) + `EXP-D28` (`5,530`) = **`22,043` CERTIFIED ZERO-BUG PAGES** (`2,200` `modern_tablet_stylus`, `1,404` `T6_orch 8–16st`, `3,300` `dense_choir_orch`, `0` missing, `0` offending, `36/36` visual eyeball PASS, `0` GPU burn)!
