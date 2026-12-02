# Outcome — Noisy-Student v4 Wave 3 Modern-Priority Pure-HW Harvest (`2026-12-02T22-50-ns-v4-wave3-t4`)

- **Status:** `COMPLETED` (`10/10` chunks uploaded to HF)
- **Completed At:** `2026-12-02T23:32:33Z`
- **Platform / GPU:** Kaggle free `2× Tesla T4` (`cc=7.5`, `14.56 GiB` each, strict `--fp16 --no-bf16`)
- **Kernel:** `gregoreesmaa/omr-ns-v4-wave3-modern-t4`
- **Elapsed Wall Time:** `154.5 min` (`2.57 h`) | Sum per-GPU decode time: `245.5 GPU-min` (`14,727.9 s`)
- **Teacher Checkpoint:** `checkpoints/iter18_s2/milestones/step_004000_ema.pt` (`NS=47.32`, `HWM=31.31`, `HW=0.3317`)
- **Input Archive:** `datasets/iter19/unlabeled_wave3_5000.tar` (`5,000` pages)
- **HF Output Artifacts (`gregoreesmaa/sheet-music-converter-omr`):**
  - Merged manifest: `datasets/iter19/real_hw_pseudo_v4_wave3_t4/manifest_real_hw_pseudo_v4_wave3_t4.jsonl` (`69` rows)
  - Chunk manifests & bekerns: `manifest_chunk_00..09.jsonl`, `bekerns_chunk_00..09.tar.gz`, `summary_chunk_00..09.json`
  - Summary & ledger: `datasets/iter19/real_hw_pseudo_v4_wave3_t4/summary_v4_wave3_t4.json`, `runs/2026-12-02T22-50-ns-v4-wave3-t4.json`
- **Local Output Dump:** `D:\tmp\kaggle-ns-v4-wave3-out\`

---

## Measured Yield & Quality

| Metric | Measured Value |
|---|---|
| Input pages packed in tar | `5,000` (`10 × 500` chunks) |
| Candidates surviving `check_noisy_archive()` | `1,501` (`30.0%` — see Scrutiny below) |
| Pre-rejected (visual/white/staves gate) | `161` |
| Decoded pages | `1,340` |
| **Accepted Gold Real-HW pages** | **`69`** (`5.15%` of decoded) |
| Decode / runtime errors | **`0`** |
| Total accepted notes / measures / systems | `16,330` notes / `1,371` measures / `283` systems |
| Total tokens verified against `vocab.json` | `69,340` (**`0` OOV**) |
| Eval overlap (`EvalLeakageGuard`) | **`0`** |
| Commercial purity (`check_commercial_purity`) | **`100%` clean** (`69/69` `PDM 1.0`) |
| Missing `.txt` bekern files in chunk tars | **`0`** (`283/283` present) |
| Mean `mtp_acc` (range) | `0.9675` (`[0.9313, 0.9975]`) |
| Mean `mean_token_logprob` (range) | `-0.0706` (`[-0.0896, -0.0435]`) |
| Era distribution (accepted) | `18c19c`: `69` (`100.0%`), `20c21c`: `0` (`0.0%`) |
| Archive breakdown (accepted) | `archives_pd`: `36`, `rism_iiif`: `18`, `rism-pdm-hw`: `15` |
| Throughput | `10.99 s/page` per T4 (`6.92 s/page` wall across `2× T4`) |

### Per-Chunk Breakdown

| Chunk | Surviving Candidates | Pre-Rejected | Decoded | Accepted | Accept % | Errors |
|---|---:|---:|---:|---:|---:|---:|
| `00` | `2` | `2` | `0` | `0` | `0.0%` | `0` |
| `01` | `1` | `1` | `0` | `0` | `0.0%` | `0` |
| `02` | `1` | `0` | `1` | `0` | `0.0%` | `0` |
| `03` | `2` | `1` | `1` | `0` | `0.0%` | `0` |
| `04` | `2` | `2` | `0` | `0` | `0.0%` | `0` |
| `05` | `2` | `1` | `1` | `0` | `0.0%` | `0` |
| `06` | `226` | `21` | `205` | `11` | `5.4%` | `0` |
| `07` | `375` | `45` | `330` | `14` | `4.2%` | `0` |
| `08` | `391` | `41` | `350` | `20` | `5.7%` | `0` |
| `09` | `500` | `47` | `453` | `24` | `5.3%` | `0` |
| **Total** | **`1,501`** | **`161`** | **`1,340`** | **`69`** | **`5.15%`** | **`0`** |

---

## Scrutiny & Anomaly Check

1. **CRITICAL FINDING — `check_noisy_archive()` silently dropped `3,499 / 5,000` (`70.0%`) packed pages before decoding (including `2,990 / 3,000` `20c21c` pages in chunks `00..05`):**
   - `harvest_real_hw_pseudolabels.py` defaults to `--include-noisy-archives=False`, which invokes `check_noisy_archive()`:
     - Hard-bans `internet_archive`, `e_manuscripta`, `nifc-polish-hw`, `commons_wikimedia`, `wikimedia_commons`.
     - Rejects `polona_pl` UNLESS `style_bucket == "early20c_modernist"` AND filename starts with `"polona20c_"`.
   - Because Wave 3 prefixed filenames with `00000_...` and set `style_bucket = "20c21c_polona_pl"` (plus included `internet_archive` / `e_manuscripta` modern manuscripts), `chunks 00..05` retained only `10 / 3,000` pages (`0` accepted), leaving `20c21c` accepted share at `0.0%`.
   - **Fix for Wave 4:** Validate candidate retention against `harvest_real_hw_pseudolabels.check_noisy_archive()` BEFORE packing the tar, and for pre-verified modern-HW archives (`archive_modern_20c21c`, `internet_archive`, `polona_pl`, etc.) pass `--include-noisy-archives` (relying on the strict visual HW + digital-typeset + confidence + `bekern-decode` gates) AND assert `>= 90%` candidate retention in-kernel.
2. **Purity & Integrity of Banked Pages:** All `69` accepted pages pass `0` OOV (`69,340` tokens), `0` eval leakage, `100%` `PDM 1.0`, `0` missing bekern files, and strong teacher confidence (`mtp_acc=0.9675`, `logprob=-0.0706`).
3. **Resume Merge Hygiene:** Noted that `run_ns_v4_wave3_t4.py` only appends current-session chunk manifests to `all_manifests`; Wave 3 ran all 10 chunks in a single session so its merged manifest is complete (`69/69`), and Wave 4 will fix resume-merging so partial resumes also preserve prior HF chunks.

---

## Verdict & Follow-Up Action

- **Verdict:** **`PROMOTE`** (bank the `69` verified Gold real-HW pages into the `real_hw_pseudo` pool for `iter19` Stage 2 / `iter20`, and immediately launch Wave 4 with the archive-filter fix + `d2a3b5c` faster T4 decode).
- **Follow-Up / Successor Experiment:** [`experiments/2026-12-03T01-55-ns-v4-wave4-gold-11k-t4/`](../2026-12-03T01-55-ns-v4-wave4-gold-11k-t4/) (`gregoreesmaa/omr-ns-v4-wave4-gold-11k-t4`, `5,000` pages: `~2,000` XML-backed GOLD priority + `~3,000` fresh `19c` & `20c_21c` real-HW from `unified_real_hw_new_11k.jsonl`, `--include-noisy-archives` + pre-flight retention check + `d2a3b5c` single-transfer CPU `v_logits` speedup).
