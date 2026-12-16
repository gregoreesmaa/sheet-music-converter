# RESULT — `nifc-polish-hw`

**Outcome Enum:** `PARTIAL_ACTIVE`

## Exact Funnel
| Stage | Works | Pages / Rows | Notes |
|---|---:|---:|---|
| Upstream `.krn` repos (`humdrum-polish-scores` + `chopin-first-editions`) | `8,918` + `512` | — | `8,911` + `512` `CC-BY-4.0`; `5,104` manuscripts (`3,465` `death <= 1950`), `2,621` prints; `37` Gallica & `1,007` Sandomierz DjVu excluded |
| Stage-1 unlabeled `/rekopisy/` harvest (`D:\tmp\nifc-polish-hw`) | `150` (`4,869` cands) | `943` (`985` files) | `202/212` symbolic passed (`95.28%`); hardlinked to `D:\tmp\unlabeled-10k-real\nifc_hw` |
| Diplomatic full-score GOLD waves 1–4 + anon 19c (`nifc_all_503_gold_65_35.jsonl`) | `463` | `501` | `221` W1 + `226` W2 + `63` W3 + `3` W4 + `9` anon 19c (deduped to `501`, `65.1%` photo) |
| **Eyeball-verified full-score GOLD (`nifc_all_clean_gold_65_35.jsonl`)** | **`319`** | **`347`** | `291` `19c`, `56` `20c_21c`; `227` photo (`65.4%`); `100%` `CC-BY-4.0` |
| **Historic engraved prints (`nifc_engraved_wave1` + `wave2`)** | — | **`331`** + `2` | `271` `20c_21c`, `60` `19c`; `65/35` photo/clean; `100%` `CC-BY-4.0` |
| Staged standalone partbooks (`D:\tmp\nifc_partbooks_staged`) | `1,158` | `25,970` | `13,891` part XMLs staged on disk for GPU alignment |
| Kaggle `2×T4` partbook alignment (`omr-hw-gold-align-nifc-pb-t4`, `75`-work batch) | `75` | **`+55`** | Promoted GOLD pages (`246` bekern files) uploaded to HF `datasets/iter28/hw_gold_align_nifc_pb_t4/` |
| **2026-12-16 CPU Model-Free Multi-Staff Pass (`rism-gold-aligned-imslp-nifc-v2`)** | `15` (`103` already active) | **`0`** (`161` pages) | `107` `rej_staff_count_mismatch`, `23` `rej_part_measure_mismatch` (Paderewski Humdrum XML), `31` DP tier/path rejections |
| **Active real scans in `uni_fullpage_v3_140m_v5.jsonl` (`58,352` rows)** | — | **`712`** | **`350` `real_hw_gold`** (`287` `19c`, `63` `20c_21c`) + **`362` `pre_engraved`** (`276` `20c_21c`, `86` `19c`); `711` in `iter29` |
| **Active synthetic HW from NIFC XML in `v5`** | — | **`3,223`** | `2,757` `hw_sim` + `466` `synth_hw` (`1,891` `20c_21c`, `924` `19c`, `408` `<=18c`) |

## Summary
- Diplomatic full-score manuscripts and engraved prints are fully harvested, eyeball-verified, and active in `uni_fullpage_v3_140m_v5.jsonl` (`712` real scans + `3,223` synthetic HW). Standalone partbooks (`1,158` works / `25,970` pages staged) are actively being aligned on free Kaggle `2×T4` (`+55` GOLD pages from the first `75`-work batch).
