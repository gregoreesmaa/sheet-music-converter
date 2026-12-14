# Result — `omr-northstar-eval-pack`

- **Outcome Enum:** `EXHAUSTED` *(frozen **EVAL-ONLY** benchmark pack — `0` training rows, zero-leakage quarantined; never harvest for training)*

## Measured Benchmark Inventory (`D:\tmp\northstar-eval-pack-v0.3\manifest.json`)

| Dimension | Breakdown (`261` Total Pages, `101` Unique Works, `0` Training Rows) |
|---|---|
| **Training Rows in `v5` (`58,352` total)** | **`0`** *(strictly EVAL-ONLY, hard-blocked `[P0]` `eval_leakage`)* |
| **Merge Provenance** | `v0.2` (`117`) + `staging_capture_nc` (`72`) + `staging_hwm_rep` (`72`) = **`261` pages** |
| **Domains (Music / NC)** | `CDR`: `109` (`95` music / `14` NC) · `RWP`: `89` (`79` music / `10` NC) · `ALS`: `43` (`43` / `0`) · `HWM`: `20` (`20` / `0`) |
| **Negative Controls (`T0`)** | **`24`** (`14` CDR clean + `10` RWP photo); Music pages: **`237`** (`100%` paired via `paired_anchor_id`) |
| **Paired Protocols** | Protocol `B`: `174` · Protocol `D1`: `43` · Protocol `C`: `20` · `None` (NC): `24` |
| **Complexity Tiers** | `T1`: `63` · `T4`: `63` · `T3`: `55` · `T5`: `53` · `T0` (NC): `24` · `T2`: `3` |
| **Visual Tiers / Severity** | `E`/`V1`: `109` · `H`/`V3`: `98`/`97` · `M`/`V2`: `39` · `B`/`V4`: `15`/`16` |
| **Repertoire Strata** | `T1.1`: `75` · `T2.3`: `45` · `T3.2`: `33` · `T2.1`: `30` · `T3.7`: `20` · `T2.2`: `19` · `T3.3`: `18` · `T1.3`: `15` · `T3.1`: `6` |
| **Eval-Only Canary** | `omr-northstar:local-eval-pack-v0.3-merged-staging:2026-12-03:DO-NOT-TRAIN` |

## Why `EXHAUSTED`
`OMR-NorthStar v0.3` is a **frozen, strictly eval-only** `261`-page benchmark pack (`eval_only: true`, `0` training rows, zero-leakage quarantined). No training data may ever be harvested from it; any future benchmark expansion occurs upstream in the companion `omr-northstar` repository.
