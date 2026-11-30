# PLAN — Iter 16b v0.9/v0.91 HW Expansion + Struct-Token Fix 24k (`iter16b_s2`)

## 1. Hypothesis & Motivation

`iter16a_s2` (Colab A100) + `iter16a_kdhw` A/B (Local RTX 4080 SUPER) established two key results:
1. **KD HW scale:** `--kd-hw-scale 0.0` outperformed `--kd-hw-scale 0.5` by `+1.05 / +1.37 pp` on HW Strict Note F1 (`iter16a_kdhw` A/B).
2. **Structural ordering & data gaps:**
   - Commit `76f5023` fixed `--struct-token-loss-weight 2.0` so `bar-rest` is excluded (preventing rest inflation) while `<staff>` and `voice-*` anchors are properly weighted alongside `<sys>` and `bar*`.
   - `hw-score-sim` v0.9 + v0.91 closed the compact-scale, string-quartet (`sq`), and archival layout sim-to-real gap (`+4,599` new verified synthetic HW pages), complemented by `+12` newly aligned real-HW archival pages (`8` RISM GOLD model-free v2.4 + `4` Debussy 7-system pages).
   - Earlier scheduled sampling (`--cass-start-frac 0.05` vs `0.20`), canonicalized strip targets (`--canonicalize-strips`), explicit system-count aux (`--use-sys-count-aux`), and `--max-seq-len 4096` (up from `3840`) directly target multi-system HW ordering collapse and long-page truncation.

Therefore, `iter16b_s2` warm-starts from `iter16a_s2` `step_008000_ema.pt` (staged on HF at `checkpoints/iter16a_s2/milestones/step_008000_ema.pt`), trains for `24,000` steps on `uni_fullpage_iter16b_ready.jsonl` (`59,715` rows, `0` missing, `0` OOV, `0` eval overlap) with `v5_iter16b_24k` (`65.0%` clean HW / `34.5%` printed / `0.5%` neg).

## 2. Training Configuration (`recipe_iter16b` / `s2_full`)

- **Init:** `--init-from checkpoints/iter16a_s2/milestones/step_008000_ema.pt` (HF direct download on Colab; local `D:\tmp\iter16a_s2\milestones\step_008000_ema.pt`)
- **Frozen Teacher:** `checkpoints/iter14_v2a_stage2_16k/uni_omr_v2_ema_latest.pt` (`--kd-hw-scale 0.0`, `--kd-prob 0.5`, `--kd-stop-frac 0.65`, `--kd-temp 1.5`, `--kd-teacher-ce-cap 1.5`)
- **Data:**
  - Full-page (`85%`): `D:\tmp\uni_fullpage_iter16b_ready.jsonl` (Colab: `/content/data/iter16b_data/uni_fullpage_iter16b_colab.jsonl`, `59,715` rows):
    - Base Iter 16a (`55,104` rows) + `hwsim_v09` (`2,798`) + `hwsim_v091_sq` (`1,200`) + `hwsim_v091_archival` (`601`) + `rism_gold_modelfree_v2.4` (`8`) + `debussy_train_pages_7sys` (`4`)
    - Stratified preset: `--stratified-fullpage --stratified-preset v5_iter16b_24k` (`real_hw_archival 0.090`, `real_hw_stitched 0.140`, `synth_hw 0.420` = `65.0%` HW; `legacy_printed 0.155`, `multi_renderer_printed 0.155`, `rare_printed 0.035` = `34.5%` Printed; `neg_control 0.005`; `real_hw_pseudo 0.000`)
  - Strips (`15%`): `D:\tmp\real-hw-strips-iter7\` (`6,213` bar-clean strips, `--hw-frac 0.30`, `--canonicalize-strips`, `--strip-batch-size 4` local / `8` A100 / `12` H100)
- **Resolution & Sequence:** `--fullpage-max-dim 1536` (`1280` local) `--multi-scale --fixed-hw-buckets --max-seq-len 4096 --max-systems-per-page 16 --adaptive-ink-target --use-sys-count-aux`
- **Optimizer & Schedule:** `muon+adamw`, `muon_lr=2.5e-4`, `lr=2.0e-4`, `steps=24000`, `warmup=500`, `wsd_decay_frac=0.20`, `--bf16 --grad-checkpoint`, GPU EMA `decay=0.9985` every `5` steps.
- **Ordering & Aug:** `--struct-token-loss-weight 2.0` (`76f5023` fix), `--cass-batch-prob 0.5 --cass-prob 0.30 --cass-start-frac 0.05`, `--augment --aug-prob 0.75 --rism-fda-prob 0.25 --rism-adain-prob 0.20 --rism-fda-beta 0.02`.

## 3. Pre-Launch 20-Step Perf Gate (`.agents/skills/optimize-training-perf/SKILL.md`)

> **Status:** **PASS (Local RTX 4080 SUPER 20-step gate verified `2026-12-01`):** `20/20` steps clean (`loaded=594, missing=0`, startup eval leakage check PASSED on `59,621` rows), `~2.2–2.5 s/step` (`0.40–0.45 steps/s` @ `eff_bs=8`, `max_seq_len=4096`), peak VRAM **`7.15 GB <= 13.8 GB`** (`~5.8 GB` lower than pre-fused-CE baseline!), positive MTP (`+0.49..+0.56`), `0` NaNs, `fullpage_hw_val @ 20 EMA F1=0.8106 / sys_exact=0.688`. CPU parity suites green (`50/50` `test_iter_infra` + `test_iter15_speed_pack`; `94/94` fused CE/MTP parity). Colab A100/H100 metrics to be logged from first 20 steps on boot.

| Hardware Tier | Batch / Accum | `fullpage_max_dim` | `num_workers` / `prefetch` | `sec/step` (20-step) | `GPU Util %` (target `>=85%`) | `Data Wait %` (target `<=15%`) | Peak VRAM (target `<=13.8 GB` local / `<=36 GB` A100 / `<=72 GB` H100) | Parity Gate (NaN/grad/loss) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Colab A100 40 GB** | `4 / 4` (`strip=8`) | `1536` | `6 / 0` | _log @ step 20_ | _log @ step 20_ | _log @ step 20_ | _log @ step 20_ | CPU `94/94` PASS | **READY** |
| **Colab H100 80 GB** | `8 / 2` (`strip=12`) | `1536` | `8 / 0` | _log @ step 20_ | _log @ step 20_ | _log @ step 20_ | _log @ step 20_ | CPU `94/94` PASS | **READY** |
| **Local 4080 SUPER** | `1 / 8` (`strip=4`) | `1280` | `0 / 4` (`--no-cudnn`) | **`2.2–2.5 s/step`** | `>=85%` (AsyncPrefetch) | `<=10%` | **`7.15 GB`** (`<=13.8`) | **`0` NaN, MTP `+0.555`, `50/50` PASS** | **PASS** |

## 4. HF Dataset Delta Layout (`datasets/iter16b/`)

Incremental delta layered on top of `datasets/iter15_v2a/shards/iter15_shard_00..13.tar` + `datasets/iter16a/*`:
- `datasets/iter16b/hwsim_v09_train_{00,01,02}.tar` -> `/content/data/hwsim-v09-train`
- `datasets/iter16b/hwsim_v091_sq_train_{00,01}.tar` -> `/content/data/hwsim-v091-sq-train`
- `datasets/iter16b/hwsim_v091_archival_train.tar` -> `/content/data/hwsim-v091-archival-train`
- `datasets/iter16b/iter16b_real_hw_and_manifest.tar.gz` -> `/content/data/.` (populates `real-hw-gold-modelfree-iter16b-v2.4/`, `iter16b_ready_data/`, `real-hw-train-debussy/`, and `iter16b_data/uni_fullpage_iter16b_colab.jsonl`)
- `datasets/iter16b/uni_fullpage_iter16b_colab.jsonl` (standalone copy for inspection)

## 5. Milestone Evaluation & Stop Gates (`tmp-train/mvd/iter_gates.py`, `--gates iter16b`)

Milestones saved at `2k, 4k, 8k, 12k, 16k, 24k`. Formal `suite31_hw` + NorthStar v0.2 evaluations (honest Rust `bekern2musicxml` export + `decode_flags.py` + `NC` INCONCLUSIVE guard) run at `8k`, `16k`, and `24k` on idle GPU only.

| Step | Gate Metric | Threshold | Severity | Rationale |
| ---: | :--- | :--- | :---: | :--- |
| **8,000** | `printed_clean.decode_ok_rate` | `>= 0.99` | **STOP** | Decode health |
| **8,000** | `printed_clean.note_f1_mean` | `>= 0.92` | **STOP** | Must not regress printed |
| **8,000** | `hw_clean.note_f1_mean` | `>= 0.20` | **STOP** | Floor vs Iter 15 64k (`0.209`) |
| **8,000** | `hw_clean.tok_lcs_mean` | `>= 0.30` | WARN | Ordering signal moving |
| **8,000** | `hw_clean.note_hr_ratio_mean` | `[0.70, 1.30]` | WARN | Truncation / hallucination balance |
| **8,000** | `train.no_divergence` | `>= 1.0` | **STOP** | Loss sign / NaN tripwire |
| **16,000** | `printed_clean.note_f1_mean` | `>= 0.935` | **STOP** | Printed ceiling held |
| **16,000** | `hw_clean.note_f1_mean` | `>= 0.26` | **STOP** | Must reach Iter 14 @ 16k HW (`0.265`) |
| **16,000** | `hw_clean.tok_lcs_mean` | `>= 0.38` | **STOP** | Ordering collapse closing |
| **16,000** | `hw_clean.tok_f1 - tok_lcs` | `<= 0.40` | WARN | TokF1-LCS gap |
| **16,000** | `all45_clean.note_f1_mean` | `>= 0.74` | WARN | All-45 progress |
| **16,000** | `hw_photo.note_f1_mean` | `>= 0.24` | WARN | Photo HW |
| **16,000** | `train.no_divergence` | `>= 1.0` | **STOP** | Loss sign / NaN tripwire |
| **24,000** | `printed_clean.note_f1_mean` | `>= 0.94` | WARN | Printed parity/gain |
| **24,000** | `hw_clean.note_f1_mean` | `>= 0.32` | **STOP** | Target HW milestone |
| **24,000** | `all45_clean.note_f1_mean` | `>= 0.78` | WARN | All-45 target |
| **24,000** | `train.no_divergence` | `>= 1.0` | **STOP** | Loss sign / NaN tripwire |

## 6. Decision Policy

- **STOP trip at 8k or 16k:** Halt run immediately, run `learn-from-suite31` + `learn-from-northstar` forensic loops, diagnose root cause, and iterate.
- **PASS through 24k:** Score `suite31_hw` + NorthStar v0.2 apples-to-apples vs `iter16a_s2` and Iter 14/15 baselines, write `OUTCOME.md`, and promote if beating both Printed and HW gates.
