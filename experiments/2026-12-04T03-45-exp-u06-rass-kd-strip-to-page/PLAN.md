# PLAN — EXP-U06: Resolution-Asymmetric System-Strip Teacher -> Full-Page Student Distillation (RASS-KD) (`2026-12-04T03-45-exp-u06-rass-kd-strip-to-page`)

- **Experiment ID:** `EXP-U06` (`2026-12-04T03-45-exp-u06-rass-kd-strip-to-page`)
- **Tier:** Tier 2 — Bulletproofed Unlabeled Pseudo-Labeling & Distillation
- **Status:** `PLANNED (QUEUED)`
- **Baseline Commit:** `ad24f75`
- **Dependencies:** `iter23_s2` SFT checkpoint (`step_002000_ema.pt` or `4k` EMA); commercial-allowlist unlabeled HW pool

## 1. Hypothesis & Mechanism

On dense 4–6 system archival manuscripts, full-page decoding at `640–1536px` loses fine ledger-line, accidental, and beamed-flag resolution — whereas cropping each individual system strip and decoding it at **native `1280px` width** gives the teacher `~3–5×` higher effective spatial resolution (`px/staff-space`). **EXP-U06 (`RASS-KD`)** turns this resolution asymmetry into a free unlabeled teacher:
1. **High-Res System-Strip Teacher + `TopKTeacherCache`:** Detect system bounding boxes on unlabeled archival HW pages, crop each system strip at native `1280px` width, and decode under **`±3%` vertical/horizontal crop jitter**. Retain only strips passing **jitter stability** (identical or `>= 0.95` Dice agreement across jittered crops) AND **`mscz-rs` bar-math validity**; cache top-$K$ (`K=8`) teacher logits per token in `TopKTeacherCache` (`int8` quantized + zlib, `< 5 KB/page`).
2. **Full-Page Student Distillation + System Re-Stacking Equivariance:** Train the full-page student (`640–1536px`) on the stitched full-page image using sparse top-$K$ KD loss against the high-res strip teacher + explicit **`sys_y` band-localization loss** + **system re-stacking equivariance** (synthesizing re-ordered/subsetted multi-system pages from verified real-HW strips so the student learns system-order invariance without label noise).

**Expected Impact:** Transfers native high-res strip reading accuracy directly into single-pass full-page decoding, projecting **`+5–10 pp` HW F1**.

## 2. Platform Chosen & Rationale

- **Platform:** **Kaggle `2× T4` (FP16-only, free `30h/wk` quota)** for parallel offline `1280px` strip teacher mining (`TopKTeacherCache`) + **Colab A100 (BF16)** for `4k`-step full-page student distillation.
- **Estimated Wall-Clock & Cost:** `~6 h` Kaggle `2× T4` (`$0`) for strip teacher mining + `~3 h` Colab A100 (`~29 CU`) for student distillation.

## 3. Identifiers for Follow-Up Queries

- **Kaggle Kernel Slug (Mining):** `gregoreesmaa/exp-u06-rass-kd-strip-mine` (FP16-only, `20 GB` disk cap, HF flush every `15 min`)
- **Colab Session (Distill):** `exp-u06-rass-kd-a100`
- **Hugging Face Repo (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-04T03-45-exp-u06-rass-kd-strip-to-page.json`
  - Teacher cache shards: `datasets/exp_u06/rass_kd_topk_cache_*.tar`
  - Checkpoints: `checkpoints/exp_u06_rass_kd/`
  - Eval JSON: `evals/2026-12-04T03-45-exp-u06-rass-kd-strip-to-page_eval.json`

## 4. Required Training & Eval Data

- **Unlabeled HW Pool:** `5,000+` commercial-allowlist archival HW pages (zero `CC-BY-NC`, zero BnF Gallica, zero eval overlap).
- **Labeled Anchor Mix:** `iter23` labeled full-page manifest (`85%` labeled + `15%` RASS-KD distilled pages, preserving `neg_control >= 2.0%`).
- **Teacher & Student Init:** `checkpoints/iter23_s2/milestones/step_002000_ema.pt` (Note: `--kd-hw-scale` applies ONLY to high-res strip-teacher logits, never to same-resolution full-page KD which regressed in `iter16a`).

## 5. Exact Launch Command & Hyperparameters

```powershell
# Step 1: Mine 1280px native system strips with +/-3% jitter stability + bar-math filter
.\.venv\Scripts\python.exe -u tmp-train/mvd/exp_u06_mine_strip_teacher.py `
  --teacher-ckpt D:\tmp\iter23_s2\step_002000_ema.pt `
  --unlabeled-dir D:\tmp\unlabeled-10k-real\rism_hw `
  --strip-width 1280 --jitter-frac 0.03 --min-jitter-dice 0.95 `
  --topk 8 --require-bar-math-valid `
  --save-every-minutes 5.0 `
  --out-dir D:\tmp\exp-u06-rass-kd\cache

# Step 2: Distill into 640-1536px full-page student + sys_y + system re-stacking equivariance
.\.venv\Scripts\python.exe -u tmp-train/mvd/uni_omr.py `
  --init-from D:\tmp\iter23_s2\step_002000_ema.pt `
  --manifest D:\tmp\uni_fullpage_iter23.jsonl `
  --rass-kd-cache D:\tmp\exp-u06-rass-kd\cache\manifest.jsonl `
  --rass-kd-frac 0.15 --rass-kd-temp 1.5 --rass-kd-alpha 0.5 `
  --sysy-loss-weight 0.30 --restack-equiv-prob 0.30 `
  --steps 4000 --bf16 --save-every-minutes 5.0 `
  --out-dir D:\tmp\mvd-runs\exp-u06-rass-kd
```

## 6. 5-Minute Checkpointing & Resume Plan

- Kaggle miner pushes completed `250`-page `TopKTeacherCache` `.tar` shards to HF `datasets/exp_u06/` every `15 min` (respecting Kaggle's `20 GB` disk cap by pruning uploaded shards) and auto-resumes from HF on restart.
- Colab student saves `--save-every-minutes 5.0` atomically and syncs to HF `checkpoints/exp_u06_rass_kd/` every `10–15 min`.

## 7. Evaluation Gate & Decision Tree

- **Pre-Train Strip-Teacher Gate:** Verify on 20 labeled `suite31_hw` dev-analog strips (or held-out GOLD pages) that `1280px` jitter-filtered strip teacher beats full-page `1280px` decoding by **`>= +5.0 pp` Note F1** (confirming positive resolution-asymmetry teacher headroom).
- **PROMOTE:** Full-page student improves `HW11_valid` `>= +2.5 pp` OR `HWM >= +3.0 Q` at `<= -0.5 pp` PR drift and `100%` NC PASS → integrate `RASS-KD` into `iter24` data pipeline.
- **ITERATE:** Teacher headroom is `>= +5.0 pp` but student gains `+1.0..+2.4 pp` → increase `--rass-kd-frac` to `0.25` and combine with `EXP-U05` measure-level masking on low-confidence strips.
- **DISCARD:** Strip teacher does NOT beat full-page teacher by `>= +3.0 pp` OR student gains `< +1.0 pp` → discard `RASS-KD`.
