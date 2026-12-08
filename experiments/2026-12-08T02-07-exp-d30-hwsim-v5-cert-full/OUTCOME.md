# Experiment Outcome: EXP-D30 (`hw-score-sim@a66d471` + `doc-photo-degrade@d49019e`, Boosted `60%` Modern + `25%` `T6_orch`, Kaggle 5-Way CPU)

- **Date:** `2026-12-08`
- **Status:** `PROMOTE` (`5/5` Kaggle CPU shards `COMPLETE`, `0` GPU burn)
- **Provenance:** `hw-score-sim@a66d471` (`5/5`) + `doc-photo-degrade@d49019e` (`5/5`), strict `VARIANCE.md v5`, `seeds 550000..594000`
- **Local Unpacked Manifest:** `D:\tmp\exp_d30_unpacked\manifest_exp_d30_local.jsonl` (both `image` and all `bekerns` rewritten to absolute local paths)
- **HF Private Backup:** `gregoreesmaa/sheet-music-converter-omr` -> `exp_d30{a..e}_hwsim_v5_cert_full/` (`10/10` `.tar` shards + manifests + summaries)

## Verified Metrics

| Metric | Value | Gate |
|---|---|---|
| Shards completed | `5/5` (`D30a=1,094`, `D30b=1,093`, `D30c=1,094`, `D30d=1,087`, `D30e=1,090`) | `5/5` PASS |
| Total rows | **`5,458`** (`16,055` bekern files) | PASS |
| Missing local images / bekerns | **`0`** | `0` PASS |
| `train_uni_v2.validate_bekern_full_gt_rows` | **`PASS` (`0` offending)** | `0` PASS |
| Visual eyeball QA (`exp_d30_contact_sheet.jpg`) | **`9/9` PASS** (crisp dotted notes, `20c–21c` pens/stylus, dense choir/orch, clean photo degradations) | `9/9` PASS |
| Photo / Clean ratio | `3,528 / 5,458` (**`64.6%`** photo / `35.4%` clean) | `~65/35` PASS |
| Era distribution | `20c_21c`: `4,259` (`78.0%`), `19c`: `535` (`9.8%`), `<=18c`: `664` (`12.2%`) | `>=50%` 20c–21c PASS |
| `layer_mask` | `15`: `3,952` (`72.4%`), `14`: `1,506` (`27.6%`) (`100%` Layer-3) | PASS |
| `modern_tablet_stylus` | **`600`** | PASS |
| `dense_choir_orch` | **`995`** | PASS |
| `T6_orch` (`8–16` staves) | **`406`** | PASS |
| Duplicate local `.tar` reclaim | `10/10` `.tar`s reclaimed (`+2.07 GB` freed on `D:`) | PASS |

### Subcluster Breakdown (`5,458` rows)
- `modern_tablet_stylus`: `600`
- `modern_fineliner_jazz`: `600`
- `modern_ballpoint_blue`: `600`
- `modern_ballpoint_black`: `600`
- `modern_pencil_hb`: `600`
- `modern_rehearsal_annotated`: `600`
- `dense_choir_orch`: `995`
- `cont_clef_sq`: `365`
- `cont_clef_chamber_vocal`: `258`
- `dense_piano_2staff`: `240`

## Cumulative Certified Zero-Bug `hw_sim` Pool (`a66d471 + d49019e`)
- `EXP-D25` (`71d12ba`): `5,507`
- `EXP-D26` (`2ce8f5a`): `5,501`
- `EXP-D27` (`9a79d9d`): `5,505`
- `EXP-D28` (`e7668a7`): `5,530`
- `EXP-D29` (`c2614e6`): `5,441`
- `EXP-D30` (this commit): `5,458`
- **Cumulative Total (`30/30` Kaggle CPU shards, `0` GPU burn):** **`32,942` certified zero-bug `hw_sim` pages** (`3,400` `modern_tablet_stylus`, `2,197` `T6_orch 8–16st`, `5,305` `dense_choir_orch`, `54/54` visual eyeball PASS).
