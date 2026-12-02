# Outcome: Noisy-Student v4 Real-HW Harvester on Kaggle 2× T4 (`omr-ns-v4-real-hw-t4`)

**Date:** 2026-12-02  
**Kernel:** `gregoreesmaa/omr-ns-v4-real-hw-t4` (`KernelWorkerStatus.COMPLETE`)  
**Script:** [run_ns_v4_t4.py](kaggle_kernel/run_ns_v4_t4.py)  
**Verdict:** **`PROMOTE -> iter19 Stage 2`**

---

## 1. Executive Summary

Wave-1 Noisy-Student v4 harvesting on Kaggle's free **2× Tesla T4** GPU tier (`--fp16 --no-bf16`, `0` Colab CU, `$0` cost) completed **12 / 12 chunks** (`0` errors) in **`291.04` minutes (`4.85 h`)** over the full `datasets/rism_hw_5707.tar` archive (`5,707` real historical RISM handwritten manuscript pages) using our record **`iter18_s2` `4k` EMA** teacher (`checkpoints/iter18_s2/milestones/step_004000_ema.pt`, `NS=47.32`, `HWM=31.31`, `HW=0.3317`).

Strict grammar-constrained MTP self-speculative decoding + `assembly-serialize bekern-decode` verification (`MIN_MTP_ACC=0.93`, `MIN_MEAN_LOGPROB=-0.09`, `MAX_STAVES=12`, `MAX_DIM=1536`, `MAX_LEN=3584`) yielded **`161` verified Gold real-HW pages** (`42,794` notes, `3,139` measures, `161` unique stems, mean `mtp_acc=0.9586`, mean `token_logprob=-0.0657`, `100%` `bekern_canon=True`, `0` eval overlap, `PDM 1.0`), uploaded to HF Private Hub under `datasets/iter19/real_hw_pseudo_v4_t4/`.

---

## 2. Verified Harvest Scorecard

Source: `D:\tmp\ns_v4_t4_summary\datasets\iter19\real_hw_pseudo_v4_t4\{summary_v4_t4.json,summary_chunk_00..11.json,manifest_real_hw_pseudo_v4_t4.jsonl}` + `runs/2026-12-02T08-25-ns-v4-real-hw-t4.json`.

| Metric | Measured Value |
|---|---:|
| **Chunks Completed** | **`12 / 12`** (`00..11`) |
| **Total Candidate Pages** | **`5,707`** |
| **Pre-Rejected (visual / staff / double-spread / low-res)** | `2,384` |
| **Total Decoded Pages** | **`3,323`** |
| **Total Accepted Gold Real-HW Pages** | **`161`** (`4.85%` of decoded / `2.82%` of total) |
| **Unique Accepted Stems** | **`161`** |
| **Errors** | **`0`** |
| **Mean `mtp_acc` (accepted)** | **`0.9586`** (gate `>= 0.93`) |
| **Mean `mean_token_logprob` (accepted)** | **`-0.0657`** (gate `>= -0.09`) |
| **Total Notes / Measures (accepted)** | **`42,794`** notes (med `252`/page) / **`3,139`** measures (med `17`/page) |
| **Median Systems / Visual Staves (accepted)** | `4` systems / `10` staves |
| **Wall Time (2× T4 FP16)** | **`291.04` min (`4.85 h`)** |
| **Cost** | **`$0` (free Kaggle 2× T4 quota)** |

### Per-Chunk Breakdown

| Chunk | Candidates | Pre-Rejected | Decoded | Accepted | Accept % (of decoded) | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| `00` | `500` | `88` | `412` | `4` | `1.0%` | `0` |
| `01` | `500` | `191` | `309` | `25` | `8.1%` | `0` |
| `02` | `500` | `279` | `221` | `27` | `12.2%` | `0` |
| `03` | `500` | `247` | `253` | `5` | `2.0%` | `0` |
| `04` | `500` | `239` | `261` | `6` | `2.3%` | `0` |
| `05` | `500` | `194` | `306` | `7` | `2.3%` | `0` |
| `06` | `500` | `124` | `376` | `13` | `3.5%` | `0` |
| `07` | `500` | `232` | `268` | `18` | `6.7%` | `0` |
| `08` | `500` | `248` | `252` | `15` | `6.0%` | `0` |
| `09` | `500` | `166` | `334` | `7` | `2.1%` | `0` |
| `10` | `500` | `240` | `260` | `31` | `11.9%` | `0` |
| `11` | `207` | `136` | `71` | `3` | `4.2%` | `0` |
| **Total** | **`5,707`** | **`2,384`** | **`3,323`** | **`161`** | **`4.85%`** | **`0`** |

---

## 3. Hugging Face Artifacts Verified

All **38** artifacts under `gregoreesmaa/sheet-music-converter-omr` (`datasets/iter19/real_hw_pseudo_v4_t4/`):
- `manifest_chunk_00..11.jsonl` (`12` files)
- `bekerns_chunk_00..11.tar.gz` (`12` files)
- `summary_chunk_00..11.json` (`12` files)
- `manifest_real_hw_pseudo_v4_t4.jsonl` (`161` lines, `161` unique stems)
- `summary_v4_t4.json`
- Run ledger: `runs/2026-12-02T08-25-ns-v4-real-hw-t4.json` (`status: "completed"`)

---

## 4. Next Action (`PROMOTE -> iter19 Stage 2` + Launch Wave 2)

1. **Promote** all `161` verified Gold real-HW pages (`datasets/iter19/real_hw_pseudo_v4_t4/`) into the `iter19` Stage-2 (`v7_hw85_full`, `real_hw_pseudo` `6.0%`) training manifest alongside local Gold pages.
2. **Saturate Kaggle 2× T4 immediately** with **Wave 2** (`gregoreesmaa/omr-ns-v4-allcenturies-t4`, `experiments/2026-12-02T16-45-ns-v4-allcenturies-t4/`) targeting the `4,096`-page All-Centuries Pure-HW archive (`datasets/iter18/rism_all_centuries_style_4096.tar`, skipping the `18c19c_rism_hw` overlap bucket and deduplicating by stem + perceptual dHash against Wave 1) to harvest fresh 18c–19c non-RISM + 20c–21c real-HW pages (`datasets/iter19/real_hw_pseudo_v4_allc_t4/`).
