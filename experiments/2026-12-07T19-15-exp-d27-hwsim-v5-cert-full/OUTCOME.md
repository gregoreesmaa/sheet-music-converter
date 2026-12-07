# EXP-D27 Outcome — Third 5-Way Parallel Certified Zero-Bug `VARIANCE.md v5` Wave (`5,505` Pages -> `16,513` Cumulative Certified `a66d471+d49019e`, `9/9` Eyeball PASS)

- **Experiment ID:** `2026-12-07T19-15-exp-d27-hwsim-v5-cert-full` (`EXP-D27a`..`EXP-D27e`)
- **Kaggle Kernels (5 parallel CPU workers, `0` GPU burn):**
  - `gregoreesmaa/omr-exp-d27a-hwsim-v5-cert-full` (`seed=385000`, `1,117p`) — `COMPLETE`
  - `gregoreesmaa/omr-exp-d27b-hwsim-v5-cert-full` (`seed=396000`, `1,110p`) — `COMPLETE`
  - `gregoreesmaa/omr-exp-d27c-hwsim-v5-cert-full` (`seed=407000`, `1,105p`) — `COMPLETE`
  - `gregoreesmaa/omr-exp-d27d-hwsim-v5-cert-full` (`seed=418000`, `1,089p`) — `COMPLETE`
  - `gregoreesmaa/omr-exp-d27e-hwsim-v5-cert-full` (`seed=429000`, `1,084p`) — `COMPLETE`
- **Launcher Commit:** `45ea38d`
- **Certified Zero-Bug Engine Commits (`5/5` verified):**
  - `hw-score-sim`: `a66d471b376a23df6ebd4bf5ca4cd75450ef4d32`
  - `doc-photo-degrade`: `d49019e08ede2c8d7342105dea6ce5d0ecf337f3`
- **Status:** **`COMPLETED` & `PROMOTED`** (`5,505` verified pages across `5/5` parallel workers)
- **HF Backup:** `gregoreesmaa/sheet-music-converter-omr` → `datasets/iter20/exp_d27{a..e}_hwsim_v5_cert_full/` (`10/10` shards intact)
- **Local Unpacked Manifest:** `D:\tmp\exp_d27_unpacked\manifest_exp_d27_local.jsonl` (`5,505` rows; BOTH `image` and all `17,038` `bekerns` rewritten to verified absolute local paths, `0` missing; `10` duplicate `.tar` copies reclaimed = `+2.05 GB` saved on `D:`)

## Verification & Strict `VARIANCE.md v5` Audit (`N = 5,505`)

| Gate / Metric | Measured Value | Target / Verdict |
|---|---|---|
| Total Verified Pages (`5/5` workers) | **`5,505`** (`10/10` shards) | **PASS** |
| Missing Images / Bekerns | `0 / 5,505` images, `0 / 17,038` bekerns | **PASS** |
| `train_uni_v2.validate_bekern_full_gt_rows` | **`0` offending rows (`5,505/5,505` PASS)** | **PASS** |
| Capture Parity (`photo` / `clean`) | `3,576` (`65.0%`) / `1,929` (`35.0%`) | **PASS** (`65/35`) |
| Era Distribution | `20c_21c: 4,055 (73.7%)`, `19c: 633 (11.5%)`, `<=18c: 817 (14.8%)` | **PASS** (`19c–21c = 85.2%`) |
| All 6 Modern Presets (`3,300` = `59.9%`) | `pencil_hb: 550`, `ballpoint_blue: 550`, `ballpoint_black: 550`, `fineliner_jazz: 550`, `rehearsal_annotated: 550`, **`tablet_stylus: 550`** | **PASS** |
| `dense_choir_orch` & `T6_orch` (`8–16`st) | **`832` `dense_choir_orch`**, **`330` `T6_orch` (`8–16`st)** | **PASS** |
| Layer-3 Coverage | `5,505 / 5,505` (`100.0%`; `lm=15: 3,927`, `lm=14: 1,578`) | **PASS** |
| Visual Eyeball QA (3×3 Contact Sheet) | **`9/9` PASS** (`D:\tmp\exp_d27_unpacked\exp_d27_contact_sheet.jpg`) | **PASS** |

## Cumulative Certified Zero-Bug `a66d471 + d49019e` Pool on `D:\tmp\`
- `EXP-D25` (`5,507`) + `EXP-D26` (`5,501`) + `EXP-D27` (`5,505`) = **`16,513` certified zero-bug pages** (`1,650` `modern_tablet_stylus` + `1,030` `T6_orch 8–16st`)!
- Final overnight wave **`EXP-D28a..e`** (`57ad094`, `seeds 440000..484000`, another `~5,500` certified clean pages -> **`~22,000` total for `iter29`**) is ALREADY **5/5 live on Kaggle CPU** (`1,800p` from `a..c` already synced locally!).
