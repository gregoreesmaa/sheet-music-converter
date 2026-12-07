# EXP-D26 Outcome — Second 5-Way Parallel Certified Zero-Bug `VARIANCE.md v5` Wave (`5,501` Pages, `hw-score-sim@a66d471` + `doc-photo-degrade@d49019e`, `9/9` Eyeball PASS)

- **Experiment ID:** `2026-12-07T16-55-exp-d26-hwsim-v5-cert-full` (`EXP-D26a`..`EXP-D26e`)
- **Kaggle Kernels (5 parallel CPU workers, `0` GPU burn):**
  - `gregoreesmaa/omr-exp-d26a-hwsim-v5-cert-full` (`seed=330000`, `1,106p`) — `COMPLETE`
  - `gregoreesmaa/omr-exp-d26b-hwsim-v5-cert-full` (`seed=341000`, `1,099p`) — `COMPLETE`
  - `gregoreesmaa/omr-exp-d26c-hwsim-v5-cert-full` (`seed=352000`, `1,100p`) — `COMPLETE`
  - `gregoreesmaa/omr-exp-d26d-hwsim-v5-cert-full` (`seed=363000`, `1,114p`) — `COMPLETE`
  - `gregoreesmaa/omr-exp-d26e-hwsim-v5-cert-full` (`seed=374000`, `1,082p`) — `COMPLETE`
- **Launcher Commit:** `c595a63`
- **Certified Zero-Bug Engine Commits (`5/5` verified):**
  - `hw-score-sim`: `a66d471b376a23df6ebd4bf5ca4cd75450ef4d32`
  - `doc-photo-degrade`: `d49019e08ede2c8d7342105dea6ce5d0ecf337f3`
- **Status:** **`COMPLETED` & `PROMOTED`** (`5,501` verified pages across `5/5` parallel workers)
- **HF Backup:** `gregoreesmaa/sheet-music-converter-omr` → `datasets/iter20/exp_d26{a..e}_hwsim_v5_cert_full/` (`10/10` shards intact)
- **Local Unpacked Manifest:** `D:\tmp\exp_d26_unpacked\manifest_exp_d26_local.jsonl` (`5,501` rows; BOTH `image` and all `17,031` `bekerns` rewritten to verified absolute local paths, `0` missing; `10` duplicate `.tar` copies reclaimed = `+2.02 GB` saved on `D:`)

## Verification & Strict `VARIANCE.md v5` Audit (`N = 5,501`)

| Gate / Metric | Measured Value | Target / Verdict |
|---|---|---|
| Total Verified Pages (`5/5` workers) | **`5,501`** (`10/10` shards) | **PASS** |
| Missing Images / Bekerns | `0 / 5,501` images, `0 / 17,031` bekerns | **PASS** |
| `train_uni_v2.validate_bekern_full_gt_rows` | **`0` offending rows (`5,501/5,501` PASS)** | **PASS** |
| Capture Parity (`photo` / `clean`) | `3,613` (`65.7%`) / `1,888` (`34.3%`) | **PASS** (`65/35`) |
| Era Distribution | `20c_21c: 4,029 (73.2%)`, `19c: 629 (11.4%)`, `<=18c: 843 (15.3%)` | **PASS** (`19c–21c = 84.7%`) |
| All 6 Modern Presets (`3,300` = `60.0%`) | `pencil_hb: 550`, `ballpoint_blue: 550`, `ballpoint_black: 550`, `fineliner_jazz: 550`, `rehearsal_annotated: 550`, **`tablet_stylus: 550`** | **PASS** |
| `dense_choir_orch` & `T6_orch` (`8–16`st) | **`818` `dense_choir_orch`**, **`345` `T6_orch` (`8–16`st)** | **PASS** |
| Layer-3 Coverage | `5,501 / 5,501` (`100.0%`; `lm=15: 3,883`, `lm=14: 1,618`) | **PASS** |
| Visual Eyeball QA (3×3 Contact Sheet) | **`9/9` PASS** (`D:\tmp\exp_d26_unpacked\exp_d26_contact_sheet.jpg`) | **PASS** |

## Cumulative Certified Zero-Bug `a66d471 + d49019e` Pool on `D:\tmp\`
- `EXP-D25` (`5,507`) + `EXP-D26` (`5,501`) = **`11,008` certified zero-bug pages** (`1,100` `modern_tablet_stylus` + `700` `T6_orch 8–16st`) ready for `iter28+`!
- Next wave **`EXP-D27a..e`** (`45ea38d`, `seeds 385000..429000`, another `~5,500` certified clean pages) is ALREADY **5/5 live on Kaggle CPU** (`0` idle gap!).
