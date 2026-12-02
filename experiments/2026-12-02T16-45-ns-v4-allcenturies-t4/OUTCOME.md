# Outcome: Noisy-Student v4 Wave-2 All-Centuries Pure-HW Harvester on Kaggle 2× T4 (`omr-ns-v4-allcenturies-t4`)

**Date:** 2026-12-02  
**Kernel:** `gregoreesmaa/omr-ns-v4-allcenturies-t4` (`KernelWorkerStatus.COMPLETE`)  
**Script:** [run_ns_v4_allc_t4.py](kaggle_kernel/run_ns_v4_allc_t4.py)  
**Verdict:** **`PROMOTE -> iter20 / iter19 refresh`**

---

## 1. Executive Summary

Wave-2 Noisy-Student v4 harvesting on Kaggle's free **2× Tesla T4** GPU tier (`--fp16 --no-bf16`, `0` Colab CU, `$0` cost) completed **8 / 8 chunks** (`0` errors) in **`191.75` minutes (`3.20 h`)** over **`3,601`** fresh all-centuries pure-HW manuscript pages from `datasets/iter18/rism_all_centuries_style_4096.tar` (deduplicated against Wave 1 via `18c19c_rism_hw` bucket exclusion, stem match, and 64-bit perceptual dHash `Hamming <= 4`) using our record **`iter18_s2` `4k` EMA** teacher (`checkpoints/iter18_s2/milestones/step_004000_ema.pt`, `NS=47.32`, `HWM=31.31`, `HW=0.3317`).

Strict grammar-constrained MTP self-speculative decoding + `assembly-serialize bekern-decode` verification (`MIN_MTP_ACC=0.93`, `MIN_MEAN_LOGPROB=-0.09`, `MAX_STAVES=12`, `MAX_DIM=1536`, `MAX_LEN=3584`) yielded **`85` verified Gold real-HW pages** (`19,849` notes, `1,425` measures, `85` unique stems, mean `mtp_acc=0.9701`, mean `token_logprob=-0.0623`, `100%` `bekern_canon=True`, `0` eval overlap, `PDM 1.0`) — including **`32` modern 20c–21c real-HW pages (`37.6%`)** and **`53` 18c–19c non-RISM-HW real-HW pages (`62.4%`)** — uploaded to HF Private Hub under `datasets/iter19/real_hw_pseudo_v4_allc_t4/`.

---

## 2. Verified Harvest Scorecard

Source: `D:\tmp\ns_v4_allc_t4_summary\datasets\iter19\real_hw_pseudo_v4_allc_t4\{summary_v4_allc_t4.json,summary_chunk_00..07.json,manifest_real_hw_pseudo_v4_allc_t4.jsonl}` + `runs/2026-12-02T16-45-ns-v4-allcenturies-t4.json`.

| Metric | Measured Value |
|---|---:|
| **Chunks Completed** | **`8 / 8`** (`00..07`) |
| **Total Candidate Pages (post-Wave-1 dedup)** | **`3,601`** |
| **Pre-Rejected (visual / staff / double-spread / low-res)** | `1,701` |
| **Total Decoded Pages** | **`1,900`** |
| **Total Accepted Gold Real-HW Pages** | **`85`** (`4.47%` of decoded / `2.36%` of candidates) |
| **Unique Accepted Stems** | **`85`** |
| **Errors** | **`0`** |
| **Mean `mtp_acc` (accepted)** | **`0.9701`** (min `0.9306`, max `1.0000`, gate `>= 0.93`) |
| **Mean `mean_token_logprob` (accepted)** | **`-0.0623`** (min `-0.0889`, max `-0.0441`, gate `>= -0.09`) |
| **Total Notes / Measures (accepted)** | **`19,849`** notes (med `222`/page) / **`1,425`** measures (med `15`/page) |
| **Median Systems / Visual Staves (accepted)** | `3` systems / `10` staves |
| **Wall Time (2× T4 FP16)** | **`191.75` min (`3.20 h`)** |
| **Cost** | **`$0` (free Kaggle 2× T4 quota)** |

### Era & Style-Bucket Breakdown

| Era | Style Bucket / Archive | Accepted Pages | Share | Notes | Measures | Mean `mtp_acc` | Mean `logprob` |
|---|---|---:|---:|---:|---:|---:|---:|
| **18c–19c** | `18c19c_pdm-openscore-hw` | `34` | `40.0%` | — | — | — | — |
| **18c–19c** | `18c19c_rism_iiif` | `9` | `10.6%` | — | — | — | — |
| **18c–19c** | `18c19c_rism-pdm-hw` | `5` | `5.9%` | — | — | — | — |
| **18c–19c** | `18c19c_slub_dresden` | `3` | `3.5%` | — | — | — | — |
| **18c–19c** | `18c19c_rism-gold-multicanvas` | `2` | `2.4%` | — | — | — | — |
| **18c–19c Subtotal** | | **`53`** | **`62.4%`** | **`11,548`** | **`811`** | **`0.9764`** | **`-0.0567`** |
| **20c–21c Modern** | `20c21c_polona_early20c` | `15` | `17.6%` | — | — | — | — |
| **20c–21c Modern** | `20c21c_contemporary_21c` | `10` | `11.8%` | — | — | — | — |
| **20c–21c Modern** | `20c21c_onb_vienna` | `7` | `8.2%` | — | — | — | — |
| **20c–21c Subtotal** | | **`32`** | **`37.6%`** | **`8,301`** | **`614`** | **`0.9598`** | **`-0.0717`** |
| **Total** | | **`85`** | **`100.0%`** | **`19,849`** | **`1,425`** | **`0.9701`** | **`-0.0623`** |

### Per-Chunk Breakdown

| Chunk | Candidates | Pre-Rejected | Decoded | Accepted | Accept % (of decoded) | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| `00` | `500` | `264` | `236` | `36` | `15.3%` | `0` |
| `01` | `500` | `235` | `265` | `5` | `1.9%` | `0` |
| `02` | `500` | `211` | `289` | `8` | `2.8%` | `0` |
| `03` | `500` | `316` | `184` | `3` | `1.6%` | `0` |
| `04` | `500` | `236` | `264` | `15` | `5.7%` | `0` |
| `05` | `500` | `217` | `283` | `11` | `3.9%` | `0` |
| `06` | `500` | `182` | `318` | `6` | `1.9%` | `0` |
| `07` | `101` | `40` | `61` | `1` | `1.6%` | `0` |
| **Total** | **`3,601`** | **`1,701`** | **`1,900`** | **`85`** | **`4.47%`** | **`0`** |

---

## 3. Hugging Face Artifacts Verified

All **26** artifacts under `gregoreesmaa/sheet-music-converter-omr` (`datasets/iter19/real_hw_pseudo_v4_allc_t4/`):
- `manifest_chunk_00..07.jsonl` (`8` files)
- `bekerns_chunk_00..07.tar.gz` (`8` files)
- `summary_chunk_00..07.json` (`8` files)
- `manifest_real_hw_pseudo_v4_allc_t4.jsonl` (`85` lines, `85` unique stems)
- `summary_v4_allc_t4.json`
- Run ledger: `runs/2026-12-02T16-45-ns-v4-allcenturies-t4.json` (`status: "completed"`)

---

## 4. Next Action (`PROMOTE -> iter20 / iter19 refresh` + Launch Wave 3)

1. **Promote** all **`85`** verified Gold real-HW pages (`53` 18c–19c + `32` 20c–21c modern; `datasets/iter19/real_hw_pseudo_v4_allc_t4/`) into the `iter20 / iter19 refresh` training manifest alongside Wave-1 (`161`) and local Gold real-HW pages.
2. **Saturate Kaggle 2× T4 immediately** with **Wave 3** (`gregoreesmaa/omr-ns-v4-wave3-modern-t4`, `experiments/2026-12-02T22-50-ns-v4-wave3-t4/`) targeting a fresh **`5,000`-page** deduplicated real-HW pack (`datasets/iter19/unlabeled_wave3_5000.tar`, prioritizing 20c–21c modern real-HW from `D:\tmp\hw-corpus-20c21c\verified_20c21c_index.jsonl` + unharvested `D:\tmp\hw-corpus-50k\verified_hw_index.jsonl`, zero overlap with Wave 1 / Wave 2 / local `v3.2` / `v4` batch1 / `v4` batch2 / evals) -> `datasets/iter19/real_hw_pseudo_v4_wave3_t4/`.
