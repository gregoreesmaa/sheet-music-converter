# Outcome — Noisy-Student v4 Wave 4 GOLD + Modern 11k Harvest (`2026-12-03T01-55-ns-v4-wave4-gold-11k-t4`)

- **Status:** `COMPLETED` (`10/10` chunks uploaded to HF, `0` errors)
- **Completed At:** `2026-12-03T04:32:03Z`
- **Platform / GPU:** Kaggle free `2× Tesla T4` (`cc=7.5`, `14.56 GiB` each, strict `--fp16 --no-bf16`)
- **Kernel:** `gregoreesmaa/omr-ns-v4-wave4-gold-11k-t4`
- **Elapsed Wall Time:** `272.9 min` (`4.55 h`) | Sum per-GPU decode time: `508.0 GPU-min` (`30,481.2 s`)
- **Teacher Checkpoint:** `checkpoints/iter18_s2/milestones/step_004000_ema.pt` (`NS=47.32`, `HWM=31.31`, `HW=0.3317`)
- **Input Archive:** `datasets/iter20/ns_v4_wave4_input.tar` (`5,000` fresh deduplicated pure-HW pages)
- **HF Output Artifacts (`gregoreesmaa/sheet-music-converter-omr`):**
  - Merged manifest: `datasets/iter20/real_hw_pseudo_v4_wave4_t4/manifest_real_hw_pseudo_v4_wave4_t4.jsonl` (`207` rows)
  - Chunk manifests & bekerns: `manifest_chunk_00..09.jsonl`, `bekerns_chunk_00..09.tar.gz`, `summary_chunk_00..09.json`
  - Summary & ledger: `datasets/iter20/real_hw_pseudo_v4_wave4_t4/summary_v4_wave4_t4.json`, `runs/2026-12-03T01-55-ns-v4-wave4-gold-11k-t4.json`
- **Local Output Dump:** `D:\tmp\kaggle-ns-v4-wave4-out\` (local-path manifest: `manifest_wave4_local.jsonl`, extracted bekerns: `bekerns/`)

---

## Measured Yield & Quality

| Metric | Measured Value |
|---|---|
| Input pages packed in tar | `5,000` (`10 × 500` chunks) |
| Candidates surviving pre-decode archive filter (`--include-noisy-archives`) | **`5,000` (`100.0%`)** (fixed Wave 3's `30.0%` drop!) |
| Pre-rejected (visual/white/staves/dhash gate) | `2,171` |
| Decoded pages | `2,829` |
| **Accepted Gold Real-HW pages** | **`207`** (`7.32%` of decoded — **`3.0×` Wave 3's `69`**) |
| Decode / runtime errors | **`0`** |
| Total accepted notes / measures / systems | `57,460` notes / `4,393` measures / `909` systems |
| Total tokens verified against `bekern_full.py` (`FULL_VOCAB`) | `249,915` (**`0` OOV**) |
| Eval overlap (`EvalLeakageGuard`: `suite31_hw` + `NorthStar v0.2` + `gate20`) | **`0`** |
| Commercial purity (`check_commercial_purity`) | **`100%` clean** (`207/207`) |
| Missing `.txt` bekern files / missing local `orig_path` images | **`0`** (`909/909` bekerns, `207/207` images verified) |
| Mean `mtp_acc` (range) | `0.9695` (`[0.9307, 1.0000]`) |
| Mean `mean_token_logprob` (range) | `-0.0708` (`[-0.0897, -0.0431]`) |
| Era distribution (accepted) | **`20c_21c`: `57` (`27.5%`)**, **`19c`: `132` (`63.8%`)**, `18c19c`: `18` (`8.7%`) → **`91.3%` 19c–21c** |
| Priority group breakdown (accepted) | `P1_gold_xml`: `71` (`34.3%`), `P2_new11k_19c`: `83` (`40.1%`), `P2_new11k_20c_21c`: `53` (`25.6%`) |
| Priority tier breakdown (accepted) | `T5`/`T5_vocal_piano_lieder`: `90`, `T3`/`T3_keyboard_piano`: `80`, `T_other_multistaff`: `15`, `T4`: `13`, `single_or_unknown`: `9` |
| Archive breakdown (accepted) | `archive_intl_pdm`: `51`, `archives_pd:polona_pl`: `44`, `archive_modern_20c21c`: `26`, `archive_onb_loc_bach`: `24`, `archive_bsb_sbb` (+BSB/SBB): `22`, `nifc_polish_hw`: `15`, `real_hw_expanded`: `13`, `rism_iiif:D-B`: `4`, `rism_pdm_hw`: `3`, `archive_slub`: `3`, `pdm_openscore_hw`: `1`, `rism_pdm_extra`: `1` |
| Throughput | `10.77 s/page` per T4 (`5.79 s/page` wall across `2× T4`, `16.3%` faster wall-time than Wave 3) |

### Per-Chunk Breakdown

| Chunk | Candidates | Pre-Rejected | Decoded | Accepted | Accept % | Errors | GPU Secs |
|---|---:|---:|---:|---:|---:|---:|---:|
| `00` | `500` | `194` | `306` | `18` | `5.9%` | `0` | `3,385.7` |
| `01` | `500` | `192` | `308` | `28` | `9.1%` | `0` | `3,120.3` |
| `02` | `500` | `311` | `189` | `13` | `6.9%` | `0` | `1,973.5` |
| `03` | `500` | `231` | `269` | `35` | `13.0%` | `0` | `3,548.1` |
| `04` | `500` | `195` | `305` | `28` | `9.2%` | `0` | `4,274.3` |
| `05` | `500` | `194` | `306` | `17` | `5.6%` | `0` | `2,897.9` |
| `06` | `500` | `175` | `325` | `17` | `5.2%` | `0` | `3,504.6` |
| `07` | `500` | `242` | `258` | `15` | `5.8%` | `0` | `2,366.2` |
| `08` | `500` | `273` | `227` | `14` | `6.2%` | `0` | `2,091.1` |
| `09` | `500` | `164` | `336` | `22` | `6.5%` | `0` | `3,319.6` |
| **Total** | **`5,000`** | **`2,171`** | **`2,829`** | **`207`** | **`7.32%`** | **`0`** | **`30,481.2`** |

---

## Scrutiny & Anomaly Check

1. **Wave 3 Archive-Filter Fix Verified:** Passing `--include-noisy-archives` lifted candidate survival from `30.0%` (Wave 3) to `100.0%` (`5,000/5,000`) and increased `20c_21c` accepted pages from **`0` (`0.0%`) → `57` (`27.5%`)**, with **`91.3%` (`189/207`) in `19c–21c`** — completely eliminating Wave 3's modern-era starvation while maintaining `0` OOV, `0` eval leaks, and `100%` commercial purity.
2. **GOLD XML Priority Yield:** `71` of the `207` accepted pages (`34.3%`) come from `P1_gold_xml` with full `matched_digital_score_path` / `priority_tier` / `orig_path` provenance, feeding directly into `align_gold_via_bekern.py` (bitmask-LCS DP GOLD slicer).
3. **Zero Errors & Clean Wall-Time Margin:** Finished all `10/10` chunks in `4.55 h` (`< 45%` of Kaggle's `10.5 h` soft cap), with `0` decode errors and `0` missing bekern files.
4. **High-Leverage Upgrade for Wave 5:** Local Batch 2 proved that upgrading the teacher from `iter18_s2/step_004000_ema.pt` (`NS=47.32`, `HWM=31.31`) to `exp_l1_grpo_rlvr/step_000400.pt` (`NS=54.86`, `HWM=37.24`, `CFR 25%`, `4/4 NC PASS`) nearly doubles acceptance rate (`9.4%` vs `5.1%`). Wave 5 immediately upgrades to `exp_l1_grpo_rlvr/step_000400.pt`!

---

## Verdict & Follow-Up Action

- **Verdict:** **`PROMOTE`** — Bank all `207` verified Gold real-HW pages (`249,915` tokens, `0` OOV, `0` eval leaks, `100%` commercial-clean, `91.3%` 19c–21c) into the `iter20` `real_hw_pseudo` pool and feed `P1_gold_xml` + Batch 2 into `align_gold_via_bekern.py` (`D:\tmp\hw_scale_100x\gold_dp_wave4\`).
- **Follow-Up / Successor Experiment:** [`experiments/2026-12-03T07-00-ns-v4-wave5-exp-l1-400-t4/`](../2026-12-03T07-00-ns-v4-wave5-exp-l1-400-t4/) (`gregoreesmaa/omr-ns-v4-wave5-exp-l1-400-t4`, upgraded teacher `checkpoints/exp_l1_grpo_rlvr/step_000400.pt`, `5,000` fresh deduplicated real-HW + remaining GOLD XML pages, strict Kaggle T4 `--fp16 --no-bf16`).
