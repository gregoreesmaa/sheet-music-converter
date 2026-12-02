# Outcome: Phase-1 `rerender_full_v1` Native `bekern-full` Printed + Negative-Control Churn

**Date:** 2026-12-02  
**Plan:** [PLAN.md](PLAN.md)  
**Verdict:** **`PROMOTE -> iter19 Stage 2`**

---

## 1. Executive Summary

Phase-1 `build_full_rerender_v1.py` completed cleanly (`rc=0`, elapsed `21,180.8 s` / `5.88 h` CPU-only, `0` GPU burn, `0` bytes written to `C:`), producing **`6,385` verified native `bekern-full` (`746`-vocab + Layer-3 text) pages** across 3 printed engravers + negative controls, packed into **7 shards** (`rerender_full_v1_000..006.tar`) + `manifest.jsonl` + `rerender_scorecard.json` (`1.7261 GiB` / `1.8534 GB` total). All **9/9** files are uploaded and byte-verified on Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`, `datasets/iter19/rerender_full_v1/`), bringing HF HEAD to **`67.4064 GiB` (`72.3770 GB`)** across `453` files (well below the `< 80 GB` cap).

---

## 2. Verified Scorecard & Dataset Composition

Source: `D:\tmp\rerender_full\phase1_printed_10k\rerender_scorecard.json` (`mscz-rs@944aee5d5e2cc82abc91f3b782c4643cc050cba5`).

| Metric | Measured Value | Target / Gate | Status |
|---|---:|---|:---:|
| **Total Verified Pages** | **`6,385`** | High-diversity Phase-1 printed + NC | PASS |
| **By Engraver — MuseScore 4** | **`3,000`** (`47.0%`) | Multi-renderer coverage | PASS |
| **By Engraver — Verovio** | **`2,123`** (`33.2%`) | Multi-renderer coverage | PASS |
| **By Engraver — OSMD** | **`862`** (`13.5%`) | Multi-renderer coverage | PASS |
| **By Engraver — `neg_control`** | **`400`** (`6.3%`) | Exact `400` NC pages | PASS |
| **By Domain — `multi_renderer_printed`** | **`3,877`** | `v7_hw85_full` bucket | PASS |
| **By Domain — `rare_printed`** | **`2,108`** | `v7_hw85_full` bucket | PASS |
| **By Domain — `neg_control`** | **`400`** | `v7_hw85_full` bucket (`2.0%` anti-drift) | PASS |
| **Photo vs Clean (`*_photo.jpg`)** | **`4,136` photo (`64.78%`) / `2,249` clean (`35.22%`)** | CPU `photo-degrade --cpu` | PASS |
| **`<harmony>` Lead-Sheet Quota** | **`409` pages (`6.83%` of printed)** | `>= 6.0%` (`harmony_page_rate >= 0.06`) | PASS |
| **Eval Leakage (`Global EvalBlocklist`)** | `383` meta tokens, `86` eval GTs (`7,515` `n=12` / `7,388` `n=10` n-grams); `2` meta + `6` `n=12` rejected (`0.118%` FP rate) | `0` eval overlap | PASS |
| **`C:` Drive Hygiene** | Start `10.322 GB` -> End `11.438 GB` (`-1,142.96 MB` delta; `0` bytes written to `C:`) | `>= 500 MB` free, zero `C:` writes | PASS |

### Layer-3 Token Totals (All 6 Native `bekern-full` Tags)

| Tag | Count |
|---|---:|
| `<sys_lyr>` | `8,926` |
| `<harm>` | `8,949` |
| `<tempo>` | `4,623` |
| `<dir>` | `11,222` |
| `<reh>` | `472` |
| `<fb>` | `216` |

### Rejection & Gate Accounting

| Stage / Gate | Count |
|---|---:|
| `ms_fin:gate53` / `vrv_fin:gate53` / `osmd_fin:gate53` | `166` / `179` / `70` (`415` total caught cleanly by Gate 5.3) |
| `ms_fin:aser_bekern_err` / `vrv_fin:aser_bekern_err` / `osmd_fin:aser_bekern_err` | `54` / `42` / `10` |
| `ms:ms_missing_xml` / `ms:ms_page_parity` / `ms:ms_batch_rc` | `166` / `4` / `3` |
| `osmd:osmd_err` / `vrv:verovio_measure_mismatch` | `66` / `23` |

---

## 3. Hugging Face Upload & Byte-Exact Verification

Uploaded to `gregoreesmaa/sheet-music-converter-omr` (`repo_type="dataset"`) under `datasets/iter19/rerender_full_v1/` with `HF_HOME` / `HF_HUB_CACHE` / `HF_XET_CACHE` / `TEMP` / `TMP` strictly isolated to `D:\tmp\rerender_full\...`:

| File | Exact Bytes | Size (MiB) | Remote Verified |
|---|---:|---:|:---:|
| `rerender_full_v1_000.tar` | `252,477,440` | `240.78` | `match=True` |
| `rerender_full_v1_001.tar` | `319,139,840` | `304.36` | `match=True` |
| `rerender_full_v1_002.tar` | `270,807,040` | `258.26` | `match=True` |
| `rerender_full_v1_003.tar` | `373,391,360` | `356.09` | `match=True` |
| `rerender_full_v1_004.tar` | `264,335,360` | `252.09` | `match=True` |
| `rerender_full_v1_005.tar` | `263,249,920` | `251.05` | `match=True` |
| `rerender_full_v1_006.tar` | `99,266,560` | `94.67` | `match=True` |
| `manifest.jsonl` | `10,744,798` | `10.25` | `match=True` |
| `rerender_scorecard.json` | `2,188` | `0.00` | `match=True` |
| **Total Uploaded (9 files)** | **`1,853,414,506`** | **`1,767.55` (`1.7261 GiB` / `1.8534 GB`)** | **`9/9` PASS** |

- **HF HEAD Before Upload:** `65.6802 GiB` (`70.5236 GB`) across `444` files.
- **HF HEAD After Upload:** **`67.4064 GiB` (`72.3770 GB`)** across `453` files (`< 80 GB` cap PASS).

---

## 4. Next Action (`PROMOTE -> iter19 Stage 2`)

- Wire `datasets/iter19/rerender_full_v1/` (`6,385` native `bekern-full` printed + `400` `neg_control` pages) directly into the `iter19` Stage-2 (`iter19_s2`, `v7_hw85_full`) unified training manifest alongside `EXP-D6` (`hw-score-sim@c6d7f06` native `--full` HW) and `real_hw_pseudo` (`6.0%`).
- Phase-2 printed expansion remains **gated** on `HW >= 0.70` OR Layer-3 printed saturation per [PLAN.md](PLAN.md).
