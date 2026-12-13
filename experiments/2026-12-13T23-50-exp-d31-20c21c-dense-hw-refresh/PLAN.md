# PLAN — `EXP-D31-20c21c-Dense-HW-Refresh` (Zero-CU Real-HW GOLD + `EXP-D21` Consensus + Dense/Percussion/TAB/Jazz `VARIANCE.md v5` Refresh)

- **Experiment ID:** `2026-12-13T23-50-exp-d31-20c21c-dense-hw-refresh`
- **Status:** `PLANNED (READY — PART A IMMEDIATE PRE-ITER31 CHANGE, PART B MULTI-SHARD EXPERIMENT)`
- **DAG Dependencies:**
  - **Part A (Immediate Pre-`iter31` Refresh — `GOAHEAD -> CHANGE`):** **UNBLOCKED NOW** (`omr-hw-gold-align-nifc-pb-t4` `+55` GOLD & `omr-hw-gold-align-onb-t4` `+52` GOLD are **COMPLETE** on HF Private Hub; optional net-growth unlock once live Kaggle `omr-exp-d21-preeng-s0` completes).
  - **Part B (`EXP-D31` Dense/Percussion/TAB/Jazz + `20c_21c` Refresh — `GOAHEAD -> EXPERIMENT`):** `depends_on: ["iter30_s2-eval", "omr-exp-d21-preeng-s0"]` (can generate shards immediately on Kaggle 5-way CPU `$0 / 0 CU` in parallel with `iter30_s2` on RTX 4080 SUPER, then certify & merge into `iter31` / `iter32`).
- **Baseline Git Commit SHA:** `73a5e5f` (`master`)
- **Governance & Standards:** `VARIANCE.md v5` (`10D` Hypercube + §3.1 Era Floors + §4.2 65/35 Parity + §6.1 Commercial Allowlist + §6.2 14-Field Canonical Schema), `.agents/skills/hw-gold-harvest/SKILL.md`, `.agents/skills/running-an-experiment/SKILL.md`, `.agents/skills/cloud-kaggle/SKILL.md`, `.agents/skills/cloud-huggingface/SKILL.md`.
- **December 2026 Compute Rule:** **`0.00` Colab CU burn** (preserve all `301.79 CU` untouched until Jan 2027). 100% executed on **Local Ryzen 7 7800X3D CPU**, **Local RTX 4080 SUPER** (eval/training only), and **free Kaggle (`2×T4` FP16 + 5-way CPU shards, `$0 / 0 CU`)**.

---

## 0. Exact Era-Floor & Saturation Math (`D:\tmp\uni_fullpage_v3_140m_v5.jsonl`)

Measured on disk (`58,352` certified rows, `audit_hw_variance.py --strict --v5-10d` `EXIT 0`):

| Slice | Current Count | Share | `VARIANCE.md v5` Gate | Headroom / Bottleneck |
|---|---:|---:|---|---|
| **`real_hw_*` total (known)** | **`1,569`** (`567` GOLD + `1,002` pseudo, `0` unknown) | `2.69%` corpus | `unknown <= 5%` | `0` unknown |
| `real_hw <=18c` | `40` (`9` GOLD + `31` pseudo) | `2.55%` | `<= 45.0%` `[P0]` | Huge headroom (`+666` rows) |
| `real_hw 19c` | `972` (`455` GOLD + `517` pseudo) | `61.95%` | `>= 20.0%` `[P0]` | Huge headroom |
| **`real_hw 20c_21c`** | **`557`** (`103` GOLD + `454` pseudo) | **`35.50%`** | **`>= 35.0%` `[P0]`** | **CRITICAL: only `+7.85` rows above `35.0%`!** |
| **`hw_sim` total (known)** | **`28,670`** (`18,406` `20c_21c`, `4,608` `19c`, `5,656` `<=18c`) | `49.13%` corpus | `20c_21c ∈ [50%, 65%]` `[P0]` | **CRITICAL: `64.20%` — AT builder cap (`64.2%`)!** |
| `printed` | `23,951` | `41.05%` corpus | `<harm> ∈ [8.0%, 16.0%]` `[P0]` | **NO `20c_21c` era cap** |
| `pre_engraved` | `2,453` | `4.20%` corpus | `0` mislabels `[P0]` | Clean |
| `neg_control` | `1,709` | `2.93%` corpus | `∈ [2.0%, 3.5%]` `[P0]` | Clean |

### Pairing Math for Today's `+107` Completed Kaggle `hw-gold` (`+55` `nifc_partbooks` + `+52` `onb_gold1`)
Both `onb_gold1` (`<=18c/19c` Austrian National Library) and `nifc_partbooks` (`19c` NIFC Polish partbooks) add **`0` `20c_21c` rows**:

1. **Naive Append Fails P0 (`EXIT 2`):**
   - Raw `+107` clean GOLD (online photo aug `p >= 0.60`): `557 / (1,569 + 107) = 557 / 1,676 = 33.23% < 35.0%` (**FAIL**).
   - 65/35 offline photo-paired GOLD (`+107` clean + `+200` `_photo.jpg` = `+307` rows): `557 / (1,569 + 307) = 557 / 1,876 = 29.69% < 35.0%` (**FAIL**).
2. **Exact Compensating `20c_21c` `EXP-D21` Consensus Rows Needed (Zero Pseudo Trimming):**
   $$x \ge \frac{p_{\text{target}}(1569 + g) - 557}{1 - p_{\text{target}}}$$
   - For $g = 107$ clean GOLD: **`x >= 46`** rows (`35.0%` floor) / **`x >= 59`** rows (`35.5%` builder safety margin).
   - For $g = 307$ (65/35 paired GOLD): **`x >= 154`** rows (`35.0%` floor) / **`x >= 169`** rows (`35.5%` builder safety margin).
   - **Rule of thumb:** Every `+100` `20c_21c` `real_hw_pseudo` consensus rows from `EXP-D21` unlocks **`+185` (`+181` @ `35.5%`)** non-`20c_21c` `real_hw_gold` rows with zero trimming.
3. **Zero-Wait Immediate Swap Path (Available Right Now Before `iter31`):**
   - `build_v3_140m_v5_manifest.py` (`L547–567`) already trims the lowest-`min_mtp_acc` `19c`/`<=18c` `real_hw_pseudo` rows (`548` available: `517` `19c` + `31` `<=18c`) while preserving **100% of `real_hw_gold`**.
   - Swapping `107` (or `307`) lowest-confidence `19c`/`<=18c` `real_hw_pseudo` rows 1-for-1 for verified `real_hw_gold` holds `20c_21c = 557 / 1,569 = 35.50%` (`EXIT 0`) while upgrading `real_hw_gold` from **`567 -> 674 (+18.9%)`** (clean) or **`567 -> 874 (+54.1%)`** (65/35 paired), strictly honoring `real_hw_gold > real_hw_pseudo` (`VARIANCE.md §5.2`).
4. **`EXP-D31` Saturation Guard (`hw_sim` `64.20%` & `pdmx` `<= 14.4%`):**
   - Because `hw_sim` `20c_21c` is already at `64.20%` (`<= 65.0%` P0 cap), `EXP-D31` MUST route **`>= 50%` of dense/percussion/TAB/jazz volume into `printed`** (no `20c_21c` cap; monitor `printed <harm> ∈ [8.0%, 16.0%]`) and keep `EXP-D31` `hw_sim` either balanced (`<= 60%` `20c_21c` paired with `>= 40%` non-PDMX `19c`/`<=18c` dense orchestral/choral) or explicitly displacing lower-value `iter29` `pdmx` `hw_sim 20c_21c` rows.

---

## 1. Platform Chosen & Rationale

| Track | Platform | Precision / Cost | Est. Wall-Clock | Role |
|---|---|---|---|---|
| **Part A (Immediate Pre-`iter31`)** | Local Ryzen 7 7800X3D (CPU) | CPU / `$0.00 / 0 CU` | `~45 min` | Pull `+107` GOLD from HF, Stage 4 eyeball + Rust compile + 65/35 `photo-degrade`, merge `EXP-D21` consensus if ready, rebuild & certify `uni_fullpage_v3_140m_v5_r2.jsonl` |
| **Part B.1 (`EXP-D21` Consensus)** | Kaggle Free `2× Tesla T4` (**LIVE**) | **FP16 ONLY** (`cc=7.5`) / `$0.00 / 0 CU` | Running (`<= 11h`) | Dual-teacher decoding on `rlvr_megacorp_unlabeled_10k` -> `20c_21c` real-HW consensus filter on local CPU |
| **Part B.2 (`EXP-D31` Shards)** | Kaggle Free 5-Way CPU (`d31a..e`) + Local CPU (`score-render` / `photo-degrade`) | CPU / `$0.00 / 0 CU` | `~3–5h` parallel | `~6,000–7,500` rows: dense `T6` `8–24`st landscape jazz/big-band, 2-voice `clef-p-2` drums, dual Standard+TAB (`>= 95%` `fret-*` + `hopo`/`bend`), `nh-slash` (`0` pitch leak), `tacet_squiggle`, `11-class ProseLayoutHead` GT |
| **Downstream Validation** | Local RTX 4080 SUPER (`16 GB` WDDM) | BF16 (`--no-cudnn`, `<= 13.5 GiB`) / `$0.00 / 0 CU` | `~8h` (`iter31`) | Train `iter31_s2` on refreshed `v5_r2` / `v5_r3` manifest & evaluate on **`OMR-NorthStar v0.3` (`261p`, `24/24` NC) ONLY** |

---

## 2. Identifiers for Follow-Up Queries

- **Completed Kaggle `hw-gold` Artifacts on HF Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - `datasets/iter28/hw_gold_align_nifc_pb_t4/{gold_pages_nifc_pb_t4.jsonl, bekerns_nifc_pb_t4.tar.gz, summary_nifc_pb_t4.json}` (`+55` GOLD, `246` bekern files)
  - `datasets/iter28/hw_gold_align_onb_t4/{gold_pages_onb_t4.jsonl, bekerns_onb_t4.tar.gz, summary_onb_t4.json}` (`+52` GOLD, `102` bekern files)
- **Live Kaggle `EXP-D21` Kernel:**
  - Slug: `gregoreesmaa/omr-exp-d21-preeng-s0` (`https://www.kaggle.com/code/gregoreesmaa/omr-exp-d21-preeng-s0`)
  - Status check: `.\.venv\Scripts\kaggle.exe kernels status gregoreesmaa/omr-exp-d21-preeng-s0`
  - HF output path: `datasets/exp_d21_pre_engraved_consensus/preds/`
- **Planned Kaggle `EXP-D31` 5-Way CPU Kernels (Part B):**
  - Slugs (`title == slug` 1:1): `gregoreesmaa/omr-exp-d31a-dense-v5` .. `gregoreesmaa/omr-exp-d31e-dense-v5`
  - HF backup: `datasets/exp_d31_dense_hw_refresh/exp_d31{a..e}/`
  - Run ledger: `runs/2026-12-13T23-50-exp-d31-20c21c-dense-hw-refresh.json`
- **Local Staging & Certified Output Paths (`D:\tmp\` — zero scratch on `C:`):**
  - Part A `+107` GOLD staging: `D:\tmp\hw_gold_20261213_promoted\` (`manifest_gold_107_65_35.jsonl`)
  - Part B `EXP-D21` consensus: `D:\tmp\exp_d21_pre_engraved\consensus\manifest_consensus_20c21c.jsonl`
  - Part B `EXP-D31` printed + `hw_sim`: `D:\tmp\exp_d31_dense_refresh\` (`manifest_exp_d31_printed.jsonl`, `manifest_exp_d31_hwsim.jsonl`)
  - Refreshed certified manifests:
    - Pre-`iter31` (Part A): `D:\tmp\uni_fullpage_v3_140m_v5_r2.jsonl` + `D:\tmp\v3_140m_v5_r2_audit.json`
    - Full `EXP-D31` (Part B): `D:\tmp\uni_fullpage_v3_140m_v5_r3.jsonl` + `D:\tmp\v3_140m_v5_r3_audit.json`

---

## 3. Required Data, Provenance & Hygiene Gates

- **Base Certified Manifest (read-only):** `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`58,352` rows, `21,332` works, `277` composers).
- **Commercial Allowlist Only (`VARIANCE.md §6.1`):** Strictly `CC0 1.0`, `PDM 1.0`, `CC-BY 4.0`, `MIT`, `Apache-2.0`. Hard-exclude `cvc-muscima`, `debussy-omr`/BnF Gallica, unvetted `openewld`, `DoReMi`, and any `©`/`CC-BY-NC` works.
- **Zero Eval Leakage:** Strict `Global EvalBlocklist` + `Vault-60` + `OMR-NorthStar v0.3` (`261p`) + `gate20` + `mozart-k458` + perceptual `pHash/dHash` dedup.
- **Zero Double-Degradation (`VARIANCE.md §4.2`):** All offline `photo-degrade.exe --cpu` outputs end in `*_photo.jpg`, with `do_archival = 0` on real historical manuscripts and aged `hw-score-sim` pages.
- **Native `bekern-full` Hygiene:** `train_uni_v2.validate_bekern_full_gt_rows` MUST report **`0` offending rows** (`0` OOV, `0` `U+26A0`/`U+FFFD`, `<schema:full>` on `s00` only, `<= 3,950` tokens/head, `nh_slash_pitched_leak == 0`, `>= 95%` non-empty `fret-*` on TAB staves, `0` `<multirest> 1`).

---

## 4. Concrete Execution Commands

### Part A — Immediate Pre-`iter31` Refresh (`GOAHEAD -> CHANGE`, `0.00` CU, Local CPU)

#### Step A1: Pull `+107` Completed Kaggle `hw-gold` Artifacts from HF Private Hub
```powershell
$env:CUDA_VISIBLE_DEVICES = ""
$env:TEMP = "D:\tmp\hw_gold_20261213_promoted\tmp"
$env:TMP  = "D:\tmp\hw_gold_20261213_promoted\tmp"
New-Item -ItemType Directory -Force -Path D:\tmp\hw_gold_20261213_promoted\raw_hf, D:\tmp\hw_gold_20261213_promoted\tmp | Out-Null

.\.venv\Scripts\python.exe -u -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='gregoreesmaa/sheet-music-converter-omr',
    repo_type='dataset',
    allow_patterns=['datasets/iter28/hw_gold_align_nifc_pb_t4/*', 'datasets/iter28/hw_gold_align_onb_t4/*'],
    local_dir=r'D:\tmp\hw_gold_20261213_promoted\raw_hf',
)
"
```

#### Step A2: `hw-gold-harvest` Stage 4 Gate (Strict Rust Compile + 3-Way Visual Eyeball QA + 65/35 `photo-degrade`)
1. Unpack `bekerns_nifc_pb_t4.tar.gz` and `bekerns_onb_t4.tar.gz`, remap paths to local `D:\tmp\hw_gold_20261213_promoted\`, verify `0` eval leakage and `0` `assembly-serialize.exe bekern2musicxml` compile errors, and render side-by-side Verovio contact sheets for 3-way visual eyeball QA (`PROMOTE-AS-IS` / `SURGICAL-FIX` / `REJECT` per `.agents/skills/hw-gold-harvest/SKILL.md` Stage 4).
2. Pair accepted clean GOLD pages with phone-photo variants (`--profile-mix variance_v4`, `do_archival=0`, `*_photo.jpg` suffix, targeting 65/35 photo/clean):
```powershell
.\data-gen\photo-degrade\target\release\photo-degrade.exe --cpu `
  --input D:\tmp\hw_gold_20261213_promoted\clean_pages `
  --out-dir D:\tmp\hw_gold_20261213_promoted\photo_pages `
  --format jpeg --max-width 2480 --profile-mix variance_v4 --suffix _photo
```
3. Audit the standalone GOLD wave before merging:
```powershell
.\.venv\Scripts\python.exe -u tmp-train/mvd/audit_hw_variance.py `
  D:\tmp\hw_gold_20261213_promoted\manifest_gold_107_65_35.jsonl `
  --out D:\tmp\hw_gold_20261213_promoted\audit_gold_107.json
```

#### Step A3: Rebuild & Strictly Certify `D:\tmp\uni_fullpage_v3_140m_v5_r2.jsonl`
Add `--extra-real-hw-gold` / `--extra-real-hw-pseudo` support to `tmp-train/mvd/build_v3_140m_v5_manifest.py` (preserving existing 1-for-1 lowest-`min_mtp_acc` non-`20c_21c` `real_hw_pseudo` balancing at `L547–567` when `EXP-D21` `20c_21c` rows are not yet merged), then build and strictly certify:
```powershell
.\.venv\Scripts\python.exe -u tmp-train/mvd/build_v3_140m_v5_manifest.py `
  --base D:\tmp\uni_fullpage_iter29.jsonl `
  --extra-real-hw-gold D:\tmp\hw_gold_20261213_promoted\manifest_gold_107_65_35.jsonl `
  --out D:\tmp\uni_fullpage_v3_140m_v5_r2.jsonl `
  --sidecar D:\tmp\v3_140m_v5_r2_sidecar `
  --workers 12

.\.venv\Scripts\python.exe -u tmp-train/mvd/audit_hw_variance.py `
  D:\tmp\uni_fullpage_v3_140m_v5_r2.jsonl `
  --strict --v5-10d `
  --emit-deficits D:\tmp\v3_140m_v5_r2_deficits.json `
  --out D:\tmp\v3_140m_v5_r2_audit.json
```
*(Hard Gate: MUST return **`EXIT 0`**, `real_hw 20c_21c >= 35.0%`, `19c >= 20.0%`, `<=18c <= 45.0%`, `unknown <= 5.0%`, `0` P0 blockers, `0` eval leaks.)*

---

### Part B — `EXP-D31` Full `20c_21c` + Dense/Percussion/TAB/Jazz Refresh (`GOAHEAD -> EXPERIMENT`, `0.00` CU)

#### Step B1: Harvest `20c_21c` Real-HW Consensus from Live `EXP-D21` (`omr-exp-d21-preeng-s0`)
Once `gregoreesmaa/omr-exp-d21-preeng-s0` completes on Kaggle `2×T4`, pull predictions from HF and run strict 5-gate consensus (`note_f1 >= 0.95`, `tok_lcs >= 0.93`, `r_meter >= 0.95`, `min_mtp_acc >= 0.93`, `min_logprob >= -0.09`, Rust compile PASS):
```powershell
.\.venv\Scripts\python.exe -u tmp-train/mvd/pseudo_consensus_filter.py `
  --pred-a D:\tmp\exp_d21_pre_engraved\preds\pred_a.jsonl `
  --pred-b D:\tmp\exp_d21_pre_engraved\preds\pred_b.jsonl `
  --out-manifest D:\tmp\exp_d21_pre_engraved\consensus\manifest_consensus.jsonl `
  --bekern-out-dir D:\tmp\exp_d21_pre_engraved\consensus\bekerns `
  --summary-out D:\tmp\exp_d21_pre_engraved\consensus\consensus_summary.json `
  --min-note-f1 0.95 --min-tok-lcs 0.93 --min-r-meter 0.95 `
  --min-staves 1 --max-tokens 3950 `
  --rust-bin converter/assembly-serialize/target/release/assembly-serialize.exe `
  --source-id exp_d21_megacorp_consensus
```
Filter verified `20c_21c` rows (target **`>= 250–600`** `20c_21c` `real_hw_pseudo` rows, `25/25` visual eyeball QA `>= 95%` pass), unlocking **`+460` to `+1,100`** non-`20c_21c` `real_hw_gold` capacity with zero pseudo trimming.

#### Step B2: Generate `EXP-D31` Dense / Percussion / Dual Standard+TAB / Jazz Big Band (`~6,000–7,500` rows, `$0 / 0 CU`)
1. **Printed Wave (`~3,500` rows, Local CPU `score-render` + `photo-degrade --profile-mix variance_v4`):**
   - Run `tmp-train/mvd/build_v5wave_jazz_bigband.py --out-dir D:\tmp\exp_d31_dense_refresh\printed_plan` plus targeted percussion (`clef-p-2`, 2-voice drum kits, `nh-x`/`nh-circle-x`, `lines-1..4`), Dual Standard+TAB (`clef-T-4/5/6`, `>= 95%` non-empty `fret-*`, `hopo`/`bend`), `T6_large_band_orch` (`8–24`st landscape, `MuseJazz`/`Petaluma`, `nh-slash` + `<harm>` with `0` pitched leaks, `mrep-1/2/4`, `tacet_squiggle`), and `11-class ProseLayoutHead` GT boxes (`VARIANCE.md §4.5`).
   - Monitor `printed <harm>` rate strictly within `[8.0%, 16.0%]` (`VARIANCE.md §1.4`).
2. **Balanced `hw_sim` Wave (`~3,000–4,000` rows across 5 Kaggle CPU Shards `omr-exp-d31{a..e}-dense-v5`, `hw-score-sim@a66d471` + `doc-photo-degrade@d49019e`, `seeds 600000..649999`):**
   - Mirror the proven `EXP-D30` 5-way Kaggle CPU harness (`experiments/2026-12-08T02-07-exp-d30-hwsim-v5-cert-full/kaggle_kernel_{a..e}/`), with **strict era balance `<= 60%` `20c_21c` / `>= 40%` non-PDMX `19c`/`<=18c` dense orchestral & choral** (so `hw_sim 20c_21c` never breaches `65.0%` and `pdmx` never breaches `15.0%`):
     - `30%` `20c_21c` percussion (`clef-p-2` true percussion, NEVER `clef-G-2` fallback) + Dual Standard+TAB (`>= 95%` `fret-*`)
     - `30%` `20c_21c` jazz/big-band (`T6` `8–24`st landscape, `nh-slash`, `mrep-1/2/4`, `<harm>`, spiral/tablet substrates)
     - `40%` `19c`/`<=18c` dense `T5`/`T6` orchestral/choral/2-piano (`xstaff-1..16`, `clef-C-3/4`, cutaway `min_st < max_st`, non-PDMX sources)

#### Step B3: Merge, Certify (`--strict --v5-10d`), and Validate
```powershell
.\.venv\Scripts\python.exe -u tmp-train/mvd/build_v3_140m_v5_manifest.py `
  --base D:\tmp\uni_fullpage_iter29.jsonl `
  --extra-real-hw-gold D:\tmp\hw_gold_20261213_promoted\manifest_gold_107_65_35.jsonl `
  --extra-real-hw-pseudo D:\tmp\exp_d21_pre_engraved\consensus\manifest_consensus_20c21c.jsonl `
  --extra-printed D:\tmp\exp_d31_dense_refresh\manifest_exp_d31_printed.jsonl `
  --extra-hwsim D:\tmp\exp_d31_dense_refresh\manifest_exp_d31_hwsim.jsonl `
  --out D:\tmp\uni_fullpage_v3_140m_v5_r3.jsonl `
  --sidecar D:\tmp\v3_140m_v5_r3_sidecar `
  --workers 12

.\.venv\Scripts\python.exe -u tmp-train/mvd/audit_hw_variance.py `
  D:\tmp\uni_fullpage_v3_140m_v5_r3.jsonl `
  --strict --v5-10d `
  --emit-deficits D:\tmp\v3_140m_v5_r3_deficits.json `
  --out D:\tmp\v3_140m_v5_r3_audit.json
```

---

## 5. Checkpointing & Ephemeral-VM HF Auto-Resume Plan

- **Kaggle `2×T4` (`EXP-D21`) & 5-Way CPU (`EXP-D31a..e`):**
  - Store temporary `.tar` archives in `/tmp/` (NOT `/kaggle/working/`, respecting the 20 GB disk ceiling) and delete immediately after extraction.
  - Check HF Private Hub (`datasets/exp_d31_dense_hw_refresh/exp_d31{a..e}/`) on startup to skip completed seeds/pages automatically.
  - Flush atomic `*.tmp -> os.replace` checkpoints + push shard `.tar` + manifest + `runs/2026-12-13T23-50-exp-d31-20c21c-dense-hw-refresh.json` to HF Private Hub every **5–10 minutes** and on `SIGTERM` / clean exit.
- **Local `build_v3_140m_v5_manifest.py`:** Writes atomically via `*.tmp -> os.replace` and never mutates source manifests, images, or bekern files in place.

---

## 6. Promotion Gates & Decision Tree

### Data Certification Gates (Mandatory Before Any Training Run)
1. **`audit_hw_variance.py --strict --v5-10d`:** **`EXIT 0`** (`0` P0 blockers, `0` license violations, `0` eval leaks, `0` zero-cell blind spots across all 45 `t=2` pairs, 12 `t=3` slices, and 14 primitives).
2. **Era-Floor & Saturation Invariants:**
   - `real_hw`: `<=18c <= 45.0%`, `19c >= 20.0%`, **`20c_21c >= 35.0%`** (target `>= 35.5%`), `unknown <= 5.0%`.
   - `hw_sim`: `20c_21c ∈ [50.0%, 65.0%]` (target `<= 64.2%`).
   - `printed`: `<harm> ∈ [8.0%, 16.0%]`, `nh_slash_pitched_leak == 0`, `>= 95%` non-empty `fret-*` on TAB staves.
   - Concentration: top composer (`pdmx`) `<= 15.0%` (target `<= 14.4%`), per-work `<= 5.0%`.
3. **GT & Visual QA Gates:**
   - `train_uni_v2.validate_bekern_full_gt_rows`: **`0` offending rows**.
   - Visual eyeball QA (`read_file` side-by-side Verovio contact sheets): **`100%`** pass on promoted `hw-gold` (`+107` pool), **`>= 95%` (`>= 24/25`)** on `EXP-D21` consensus, and **`>= 9/9`** per `EXP-D31` shard.

### Downstream Model Decision Tree (Evaluated on `OMR-NorthStar v0.3` `261p`, `24/24` NC ONLY)
- **`PROMOTE`:** `iter31_s2` trained on `v5_r2`/`v5_r3` beats `iter30_s2` (and `iter29_s2_4k_reval_v2` `NS = 62.46`) on **`NS`** (`>= +1.0 NS`) AND improves `HWM Q` (`> 51.60`) or `20c_21c` / `CDR` CFR while holding **`24/24` NC PASS (`0.0% NMHR`)** and `0` trunc / `0` py-fallback -> lock `v5_r3` as the canonical Phase-4 manifest for Jan-2027 Colab A100/H100 bursts.
- **`ITERATE`:** `v5_r2`/`v5_r3` passes all data gates (`EXIT 0`) and lifts `HWM` or `20c_21c`, but another category (e.g., `CDR` or `RWP`) regresses `> 1.0` point -> run `learn-from-northstar` 6-scout loop, inspect `--emit-deficits` + per-domain sampler weights, adjust domain ratios (e.g., `real_hw_pseudo` cap `<= 12%` or `printed` mix), and spawn follow-up manifest `v5_r4`.
- **`DISCARD`:** Either (a) `EXP-D21` consensus fails `< 95%` visual eyeball QA (correlated teacher drift) — discard `EXP-D21` rows while keeping verified `+107` `real_hw_gold` via 1-for-1 pseudo swap; or (b) `EXP-D31` causes `NS` regression `> 0.5` or breaks `24/24` NC PASS -> revert to `v5_r2` (verified GOLD refresh only) and audit `EXP-D31` GT hygiene.
