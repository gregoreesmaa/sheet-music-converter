# PLAN — `EXP-D21-Pre-Engraved-Consensus-Pseudo` (Dual-Teacher Consensus + Forced Alignment on House-Balanced `pre_engraved` Plates)

- **Experiment ID:** `2026-12-06T15-40-exp-d21-pre-engraved-consensus-pseudo`
- **Status:** `PLANNED (QUEUED)`
- **DAG Dependencies:** `depends_on: ["EXP-L6b", "EXP-L8-pool-build"]`
  - Eligible to launch as soon as (a) `EXP-L6b` finishes and selects the winning `step_000200_ema.pt` or `step_000400_ema.pt` Teacher B checkpoint, and (b) `D:\tmp\exp_l8_pre_engraved_house_balanced.jsonl` is built and uploaded as `.tar` shards to HF Private Hub.
- **Git Commit at Plan Creation:** `770cfb4` (`master`)
- **Governance & Standards:** `VARIANCE.md` v5 (`10D` Hypercube + §6.1 commercial allowlist + §6.2 14-field canonical schema + `Global EvalBlocklist`), `.agents/skills/running-an-experiment/SKILL.md`, `.agents/skills/cloud-kaggle/SKILL.md`, `.agents/skills/cloud-huggingface/SKILL.md`, `.agents/skills/hw-gold-harvest/SKILL.md`.

---

## 1. Platform Chosen & Rationale

- **Teacher Inference Platform:** **Kaggle Free `2× Tesla T4` (16 GB + 16 GB = 32 GB VRAM, `cc=7.5`, **FP16 ONLY**)** — up to 2 concurrent batch GPU slots (`30 hrs/wk` rolling quota, `$0` cost), offloading bulk decoding off Colab A100 (reserved for `RLVR-Next` / `iter27` SFT) and local RTX 4080 SUPER (reserved for `NorthStar v0.3` / `suite31_hw` evals).
  - **CRITICAL Turing T4 Precision Guard (`cloud-kaggle/SKILL.md`):** NVIDIA T4 (`SM 7.5`) has **NO native BF16 tensor cores**, and `torch.cuda.is_bf16_supported()` falsely returns `True` via slow software emulation on Kaggle PyTorch `2.11+cu130`. Every Kaggle inference script MUST gate on `torch.cuda.get_device_capability()[0] >= 8` and force **`torch.float16`** (NEVER `--bf16` and NEVER silent FP32 fallback).
  - **Parallel Dual-Teacher GPU Mapping:** On each `2× T4` session, pin **Teacher A (`EXP-L5c 200`) to `cuda:0`** and **Teacher B (`EXP-L6b 200/400`) to `cuda:1`** (two worker processes reading the same locally extracted shard in `/tmp/d21_shard/`), avoiding redundant shard downloads and keeping per-GPU peak VRAM `<= 10 GB` (well inside 14.56 GiB T4 limit).
  - **Throughput & Quota Budget:** At `~1.8–2.5 s/page` per T4 in FP16 with `--use-mtp-spec --use-grammar --max-dim 1536 --max-len 4096`, each `2× T4` session decodes **`~14k–18k` pages per 11h soft-capped run** (`--max-minutes 660`) across both teachers simultaneously. Processing a `30k–40k` house-balanced `pre_engraved` pool requires `2–3` Kaggle sessions (`~22–30` GPU-hours total, `$0`).
- **Consensus Filtering, Forced Alignment, Validation & Photo Pairing Platform:** **Local Ryzen 7 7800X3D (100% CPU, zero bytes on `C:`, all scratch in `D:\tmp\exp_d21_pre_engraved\`)** — native Rust `assembly-serialize.exe`, `photo-degrade.exe --cpu`, `pseudo_consensus_filter.py`, `align_gold_via_bekern.py`, `validate_bekern_full_gt_rows`, and `audit_hw_variance.py`.
- **Optional Local GPU Overflow:** If Kaggle weekly quota is temporarily saturated, individual shards can run identically on local RTX 4080 SUPER (`--bf16 --no-cudnn`, `VRAM <= 13.8 GB`) using the exact same shard-keyed JSONL prediction format.

---

## 2. Identifiers for Follow-Up Queries

*(Populate live Kaggle kernel URLs and shard ranges upon launch; keep zero secrets in git.)*

- **Kaggle (`.\.venv\Scripts\kaggle.exe`, private kernels attaching `gregoreesmaa/omr-hf-auth`):**
  - Kernel directory: `experiments/2026-12-06T15-40-exp-d21-pre-engraved-consensus-pseudo/kaggle_kernel/`
  - Kernel slugs (exact 1:1 `"title": slug` match to prevent Kaggle title-to-id drift):
    - Shard batch 0: `gregoreesmaa/omr-exp-d21-preeng-s0` (`https://www.kaggle.com/code/gregoreesmaa/omr-exp-d21-preeng-s0`)
    - Shard batch 1: `gregoreesmaa/omr-exp-d21-preeng-s1` (`https://www.kaggle.com/code/gregoreesmaa/omr-exp-d21-preeng-s1`)
  - Status & log commands:
    ```powershell
    .\.venv\Scripts\kaggle.exe kernels status gregoreesmaa/omr-exp-d21-preeng-s0
    .\.venv\Scripts\kaggle.exe kernels output gregoreesmaa/omr-exp-d21-preeng-s0 -p D:\tmp\exp_d21_pre_engraved\kaggle_logs\s0
    ```
- **Local Staging, Filtering & QA Dirs (`D:\tmp\` — zero bytes on `C:`):**
  - Input house-balanced pool: `D:\tmp\exp_l8_pre_engraved_house_balanced.jsonl`
  - Workdir & raw teacher preds: `D:\tmp\exp_d21_pre_engraved\preds\` (`pred_a_l5c200.jsonl`, `pred_b_l6b.jsonl`)
  - Consensus output: `D:\tmp\exp_d21_pre_engraved\consensus\` (`manifest_consensus.jsonl`, `bekerns\`, `consensus_summary.json`)
  - Forced-aligned GOLD upgrades: `D:\tmp\exp_d21_pre_engraved\gold_aligned\` (`manifest_gold_aligned.jsonl`)
  - Merged final manifest + 65/35 photo-degraded pairs: `D:\tmp\exp_d21_pre_engraved\final\` (`manifest_exp_d21_pre_engraved.jsonl`, `photo\`, `audit_variance.json`, `eyeball_25p\`)
- **Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`, dataset repo):**
  - Run ledger: `runs/2026-12-06T15-40-exp-d21-pre-engraved-consensus-pseudo.json`
  - Input shards (shared with `EXP-L8`): `datasets/rlvr/rlvr_engraving_100k/`
  - Resumable per-shard teacher predictions: `datasets/exp_d21_pre_engraved_consensus/preds/shard_XX_{teacher_a,teacher_b}.jsonl`
  - Final promoted SFT shards + manifest: `datasets/exp_d21_pre_engraved_consensus/shards/` (`exp_d21_pre_engraved_shard_00..NN.tar`, `manifest_exp_d21_pre_engraved.jsonl`)
  - Audit & eyeball report: `evals/2026-12-06T15-40-exp-d21-pre-engraved-consensus-pseudo_audit.json`

---

## 3. Required Data, Teachers & Hygiene Gates

### 3.1 Input Source Pool (`pre_engraved`, Commercial-Clean PD, House-Balanced)
- **Primary Manifest:** `D:\tmp\exp_l8_pre_engraved_house_balanced.jsonl` (drawn from `D:\tmp\mega_corpus_200gb\unlabeled_hw\megacorp_archival_prints_music_only.jsonl`, `44,496` pruned music-only `pre_engraved` plates, balanced across commercial-clean PD engraving houses).
- **Target Publisher / Engraving Houses:** Breitkopf & Härtel, Edition Peters, Durand & Cie, G. Ricordi, B. Schott's Söhne, Boosey & Hawkes, Polona (Gebethner & Wolff / PWM-PD), G. Schirmer, Novello, Belaieff/Jurgenson (each capped at `~3k–6k` pages / `<= 10%` share; per-composer `<= 15%`; per-work `<= 5%` / `<= 25` pages).
- **License Allowlist (`VARIANCE.md §6.1`):** Strictly `PDM-1.0`, `CC0-1.0`, `CC-BY-4.0`, `MIT`, `Apache-2.0`. Hard-exclude `unk`-license rows (`358` rows in raw pool), `gallica`/`debussy-omr`, `cvc-muscima`, `openewld` (unless death `<= 1950`), `DoReMi`, and any `©` / `CC-BY-NC` works.
- **Zero Eval Overlap (`Global EvalBlocklist` + Perceptual Dedup):** Assert `0` overlap against `OMR-NorthStar v0.3` (`261p`), `suite31_hw` (`45p`), `Vault-60`, `gate20`, and `mozart-k458` via normalized `(composer, title)` blocklist AND `dHash`/`pHash` Hamming distance `<= 6`.

### 3.2 Dual Teachers (Independent Trajectories)
- **Teacher A:** `checkpoints/exp_l5c_grpo_v23_iter26b_4k/step_000200.pt` (`NS v0.3 = 57.11`, `ALS = 89.94`, `v23` Dr. GRPO on `iter26b_s2 4k`).
- **Teacher B:** `checkpoints/exp_l6b_unified_10k_iter26b_4k/step_000{200,400}_ema.pt` (winning `EXP-L6b` RLVR-Next `DAPO + DensePRM + MVSC + PolicyEMA + expr-preserve` checkpoint on `iter26b_s2 4k`).
- **Mandatory Checkpoint Integrity Gate (`cloud-kaggle/SKILL.md`):** Both teachers MUST load via canonical `eval_uni_suite31.load_uni_checkpoint(...)`, hard-assert `len(meta["missing_keys"]) == 0`, use canonical `uni_omr._pil_to_chw_tensor` (`[0, 1]`), and pass a **2-page fail-fast sanity check** (`dec_ok == 2` and non-empty valid `bekern-full` output) before decoding the shard.

---

## 4. Exact End-to-End Pipeline Steps (Kaggle `2× T4` FP16 + Local CPU)

### Step 1 — Kaggle `2× T4` (FP16) Dual-Teacher Decoding (`kaggle_kernel/run_d21_teachers_t4.py`)
1. Read `HF_TOKEN` privately from `/kaggle/input/**/hf_token.txt` (`gregoreesmaa/omr-hf-auth`; never print).
2. Download Teacher A (`EXP-L5c 200`) and Teacher B (`EXP-L6b 200/400`) checkpoints into `/tmp/ckpts/` (NOT `/kaggle/working`, respecting the 20 GB working-disk ceiling).
3. Pull one input `.tar` shard at a time into `/tmp/shard_in/`, extract to `/tmp/pages/`, and **immediately delete the `.tar` archive**.
4. Check HF Private Hub (`datasets/exp_d21_pre_engraved_consensus/preds/shard_XX_{teacher_a,teacher_b}.jsonl`) on startup; load already-decoded `page_key`s to **auto-resume** seamlessly after any timeout or preemption.
5. Spawn 2 parallel processes (`CUDA_VISIBLE_DEVICES=0` for Teacher A, `CUDA_VISIBLE_DEVICES=1` for Teacher B) running deterministic greedy/grammar-constrained inference (`--fp16`, `--max-dim 1536`, `--max-len 4096`, `--use-grammar`, `--use-mtp-spec`, `--oemer-dewarp`, `--suppress-early-eos`, `--max-minutes 660`).
6. Every **5 minutes (or 250 pages)** and on `SIGTERM` / clean exit, atomically flush (`*.tmp` → `os.replace`) and upload `shard_XX_{teacher_a,teacher_b}.jsonl` + updated `runs/2026-12-06T15-40-exp-d21-pre-engraved-consensus-pseudo.json` to HF Private Hub.

```bash
# Inside Kaggle 2x T4 kernel (launched in parallel on GPU 0 and GPU 1):
CUDA_VISIBLE_DEVICES=0 python3 -u run_d21_teacher_worker.py \
  --ckpt /tmp/ckpts/exp_l5c_200.pt \
  --teacher-id exp_l5c_200 \
  --input-manifest /tmp/pages/shard_manifest.jsonl \
  --out-jsonl /tmp/preds/shard_00_teacher_a.jsonl \
  --hf-sync-path datasets/exp_d21_pre_engraved_consensus/preds/shard_00_teacher_a.jsonl \
  --dtype fp16 --max-dim 1536 --max-len 4096 \
  --use-grammar --use-mtp-spec --oemer-dewarp --suppress-early-eos \
  --sync-every-minutes 5.0 --max-minutes 660 &

CUDA_VISIBLE_DEVICES=1 python3 -u run_d21_teacher_worker.py \
  --ckpt /tmp/ckpts/exp_l6b_win_ema.pt \
  --teacher-id exp_l6b_win \
  --input-manifest /tmp/pages/shard_manifest.jsonl \
  --out-jsonl /tmp/preds/shard_00_teacher_b.jsonl \
  --hf-sync-path datasets/exp_d21_pre_engraved_consensus/preds/shard_00_teacher_b.jsonl \
  --dtype fp16 --max-dim 1536 --max-len 4096 \
  --use-grammar --use-mtp-spec --oemer-dewarp --suppress-early-eos \
  --sync-every-minutes 5.0 --max-minutes 660 &
wait
```

### Step 2 — Local CPU Dual-Teacher Consensus Filtering (`pseudo_consensus_filter.py`)
Pull all `shard_XX_{teacher_a,teacher_b}.jsonl` files from HF to `D:\tmp\exp_d21_pre_engraved\preds\`, merge into `pred_a_l5c200.jsonl` & `pred_b_l6b.jsonl`, and run strict 5-gate consensus (`note_f1 >= 0.95`, `tok_lcs >= 0.93`, `r_meter >= 0.95`, Rust compile gate ON, `layer_mask=14`, `domain="pre_engraved"`):

```powershell
$env:CUDA_VISIBLE_DEVICES = ""
$env:TEMP = "D:\tmp\exp_d21_pre_engraved\tmp"
$env:TMP  = "D:\tmp\exp_d21_pre_engraved\tmp"
.\.venv\Scripts\python.exe -u tmp-train/mvd/pseudo_consensus_filter.py `
  --pred-a D:\tmp\exp_d21_pre_engraved\preds\pred_a_l5c200.jsonl `
  --pred-b D:\tmp\exp_d21_pre_engraved\preds\pred_b_l6b.jsonl `
  --out-manifest D:\tmp\exp_d21_pre_engraved\consensus\manifest_consensus.jsonl `
  --bekern-out-dir D:\tmp\exp_d21_pre_engraved\consensus\bekerns `
  --summary-out D:\tmp\exp_d21_pre_engraved\consensus\consensus_summary.json `
  --min-note-f1 0.95 `
  --min-tok-lcs 0.93 `
  --min-r-meter 0.95 `
  --min-staves 1 `
  --max-tokens 3950 `
  --rust-bin converter/assembly-serialize/target/release/assembly-serialize.exe `
  --source-id exp_d21_pre_engraved_consensus
```
*(Enforce `domain = "pre_engraved"` and `layer_mask = 14` [L0+L1+L2 supervised; Layer-3 masked for archival print safety] on every emitted consensus row.)*

### Step 3 — Local CPU `hw-gold-harvest` Forced-Alignment GOLD Upgrade (`align_gold_via_bekern.py`)
For consensus pages that match a commercial-clean digital PD `.mxl` work in our `100k` opening index (`D:\tmp\hw-align\digital_opening_100k_index.pkl.gz`), run the full `.agents/skills/hw-gold-harvest/SKILL.md` pipeline (`align_gold_via_bekern.py --allow-vetted-pd-archives`):
- Visual canvas & physical `visual_n_staves == work.n_staves` parity gate.
- Monotonic DP single-page `[m_start, m_end]` alignment (`n_systems >= 2`, `min_sys_score >= 0.72`, `min_pitch_score >= 0.72`, strictly contiguous 1-based XML ordinals) sliced via native `assembly-serialize.exe bekern --full --measures START..END`.
- Upgraded pages replace their consensus pseudo-label with exact single-page `pre_engraved` GOLD (`source_id="exp_d21_pre_engraved_gold_aligned"`, `layer_mask=14`), strictly eliminating even tiny correlated teacher errors on matched works.

### Step 4 — Mandatory Schema, Grammar & Variance Verification Gates (Local CPU)
1. **`validate_bekern_full_gt_rows` Hard Gate (`0` Offending Rows Required):**
   Run `validate_bekern_full_gt_rows` (from `tmp-train/mvd/train_uni_v2.py`) across 100% of `manifest_exp_d21_pre_engraved.jsonl` verifying:
   - **`0` offending rows** (`0` OOV against 746-vocab `bekern_full.py`, `0` `<unk>` / `U+26A0`, `<schema:full>` present on `s00` and stripped on `s01+`, dual-head token budget `<= 3950`, `BekernFullGrammarState(strict=False)` pass, `layer_mask == 14`).
2. **`VARIANCE.md` v5 Variance & Commercial-Purity Audit (`audit_hw_variance.py`):**
   ```powershell
   .\.venv\Scripts\python.exe -u tmp-train/mvd/audit_hw_variance.py `
     D:\tmp\exp_d21_pre_engraved\final\manifest_exp_d21_pre_engraved.jsonl `
     --out D:\tmp\exp_d21_pre_engraved\final\audit_variance.json
   ```
   Verify: `0` commercial-allowlist license violations, `0` eval overlap (`Global EvalBlocklist` + `Vault-60` + `v03_eval_blocklist.json`), per-house `<= 15%`, per-composer `<= 15%`, per-work `<= 5%`, and all 14 canonical `VARIANCE.md §6.2` fields populated (`image`, `bekerns`, `layer_mask`, `domain`, `license`, `source_id`, `xml_ref`, `generator`, `capture`, `era`, `style`, `purpose`, `tier`, `orientation`).
3. **65/35 Phone-Photo Parity (`photo-degrade.exe`):**
   Pair accepted clean archival plates with phone-photo variants via:
   ```powershell
   .\data-gen\photo-degrade\target\release\photo-degrade.exe --cpu --input D:\tmp\exp_d21_pre_engraved\final\clean_pages --out-dir D:\tmp\exp_d21_pre_engraved\final\photo --format jpeg --max-width 2480 --suffix _photo
   ```
   (never applying `do_archival` double-degradation; verify `variance_ratio ∈ [0.85, 1.25]` and `within_page_std_ratio >= 0.85`).
4. **25-Page Stratified Visual Eyeball QA Gate (`>= 95%` Pass Required):**
   Render 25 stratified random accepted pages (covering every major engraving house: Breitkopf, Peters, Durand, Ricordi, Schott, Boosey, Polona, plus both consensus-pseudo and forced-aligned GOLD subsets) side-by-side via offline `verovio` + `resvg_py` against the original archival scan into `D:\tmp\exp_d21_pre_engraved\final\eyeball_25p\`. Inspect all 25 pairs (`read_file`) and score exact pitch/rhythm/key/clef/time/system parity: **require `>= 24 / 25` (`>= 96%`, strictly `>= 95%`) spotless pass**.

---

## 5. 5-Minute Checkpointing & Ephemeral-VM HF Auto-Resume Plan (MANDATORY)

1. **Kaggle Ephemeral Disk & Timeout Protection:**
   - All shards and checkpoints live in `/tmp/` (never filling the 20 GB `/kaggle/working` quota); extracted `.tar` archives are deleted immediately after unpacking.
   - Hard soft-budget `--max-minutes 660` (11 hours vs. 12h Kaggle hard kill) with a `SIGTERM` handler that flushes pending JSONL lines and syncs to HF before exit.
2. **5-Minute Incremental HF Private Hub Sync & Auto-Resume:**
   - Every `5.0` minutes (or every `250` decoded pages), both GPU workers atomically flush `shard_XX_{teacher_a,teacher_b}.jsonl` (`*.tmp` → `os.replace`) and push to `gregoreesmaa/sheet-music-converter-omr` under `datasets/exp_d21_pre_engraved_consensus/preds/`.
   - On restart/re-push after any preemption, the kernel downloads existing `shard_XX_{teacher_a,teacher_b}.jsonl` from HF, indexes completed `page_key`s, and resumes strictly from the remaining pages with zero lost GPU work.
3. **Mandatory Early Health Check-In (Minute 3–5):**
   - Inspect Kaggle kernel status + initial HF log/sanity output at minute 3–5 to confirm: (a) `2× T4` active in **FP16** (`cc=7.5`, zero BF16 emulation / zero FP32 fallback), (b) `missing_keys == 0` on both `EXP-L5c 200` and `EXP-L6b`, (c) 2-page fail-fast sanity gate passed, and (d) first incremental JSONL sync visible on HF.

---

## 6. Evaluation Gate & Hard Decision Tree (`PROMOTE` / `ITERATE` / `DISCARD`)

### 6.1 Data-Generation Quality Gates (Checked Immediately Upon Harvesting)
1. **Yield:** Number of accepted near-GOLD `pre_engraved` pages (target **`15,000–25,000`** unique pages before 65/35 photo pairing).
2. **Eyeball QA Purity:** **`>= 95%` pass (`>= 24 / 25` spotless 1-to-1 pages)** on the 25-page house-stratified side-by-side Verovio eyeball sample.
3. **Strict Schema & Grammar Integrity:** **`validate_bekern_full_gt_rows` = `0` offending rows**, `100%` Rust `assembly-serialize` compile pass, `layer_mask == 14`, `0` commercial-allowlist violations, and **`0` eval overlap**.
4. **Engraving-House Diversity:** At least `5` distinct publisher/archive houses contributing `>= 1,000` accepted pages each (no single house `> 25%` of final manifest).

### 6.2 Hard Decision Tree

- **`PROMOTE` (All 4 Hard Gates MUST Pass):**
  1. Accepted yield **`>= 15,000` unique `pre_engraved` pages** (combined consensus + forced-aligned GOLD).
  2. Visual eyeball QA **`>= 95%` pass (`>= 24 / 25`)** with zero systematic clef/key/accidental/beam hallucination modes.
  3. **`validate_bekern_full_gt_rows` = `0` offending**, `100%` Rust compile pass, `0` license violations, **`0` eval overlap**.
  4. House diversity gate passed (`>= 5` distinct houses, balanced per `VARIANCE.md`).
  - *Action on `PROMOTE`:* Pack `exp_d21_pre_engraved_shard_00..NN.tar` (with 65/35 photo pairs) to HF Private Hub (`datasets/exp_d21_pre_engraved_consensus/shards/`), promote directly into the **`iter27` SFT training manifest** (targeting `delta_engraver` drop `>= 5.0` pts from `32.02` on `OMR-NorthStar v0.3` with `24/24 NC PASS` and zero `HWM` regression), and record full stats in `OUTCOME.md`.

- **`ITERATE` (Partial Signal — Automatically Queue Follow-Up `EXP-D21b` in DAG):**
  - **Case A (High Purity, Low Yield):** Eyeball QA `>= 95%` and `0` validator errors, **but** yield is `5,000–14,999` pages because `--min-note-f1 0.95` / `--min-tok-lcs 0.93` over-rejects dense orchestral/piano plates or `EXP-L6b` diverges systematically on a specific token class (e.g., Layer-2 slurs/dynamics).
    - *Action:* Inspect `consensus_summary.json` reject reasons, queue `EXP-D21b` (`depends_on: ["EXP-D21"]`) either relaxing Layer-2 token LCS while keeping strict pitch/rhythm `note_f1 >= 0.95` + Rust compile gate, or expanding the input pool from `44k` → `80k` commercial-clean PD plates.
  - **Case B (High Yield, Localized Eyeball Defect `88%–94%`):** Yield `>= 15k`, **but** 2–3 / 25 eyeball pages fail due to a diagnosable, filterable failure mode (e.g., 1-staff vocal incipits, dense ornamentation, or missing repeat bars).
    - *Action:* Add the exact deterministic rejection predicate to `pseudo_consensus_filter.py` (unit-tested on CPU), re-filter existing cached teacher predictions in `< 15 min` (zero extra GPU cost), and re-run the 25-page eyeball QA gate.

- **`DISCARD` (Hard Kill — Stop & Log Cleanly):**
  - Eyeball QA **`< 88%` (`<= 21 / 25`)** due to correlated dual-teacher hallucinations that cannot be filtered deterministically; **OR** yield **`< 5,000` pages** across the full pool; **OR** any unfixable commercial-license / eval-leakage contamination; **OR** downstream `iter27` SFT ablation shows `delta_engraver` fails to improve (`< 1.0` pt) or `ALS`/`CDR`/`RWP` regresses.
  - *Action on `DISCARD`:* Close `OUTCOME.md` as `DISCARD`, quarantine the pseudo-labeled shards (never merge into SFT), retain only the `hw-gold-harvest` forced-aligned GOLD subset (if `>= 95%` eyeball pass), and rely on `EXP-L8-Engraving-RLVR-100k` unlabeled RLVR + expanded `hw-gold-harvest` GOLD alignment to close `delta_engraver`.
