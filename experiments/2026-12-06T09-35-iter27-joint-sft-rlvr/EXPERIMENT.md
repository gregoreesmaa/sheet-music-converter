# EXPERIMENT — `iter27` Unified Joint SFT + RLVR (`train_joint_sft_rlvr.py`)

- **Date:** 2026-12-06
- **Status:** `READY FOR DATA & LAUNCH` (code + unit tests verified on CPU; awaits `iter27` manifest freeze from `Wave 13 + Wave 14a` consensus + `EXP-D17/D18` + `Learn26` conductor/percussion/tab batch)
- **Warm-Start Base:** Best checkpoint from `iter26b_s2` (`4k` EMA: `M_geom = 70.58`, `CDR = 80.12`, `RWP = 80.07`, `HWM = 43.16`, `S_expr = 0.6103`, `NUPR = 6.33%`, `HW11_valid_photo = 0.4917`, `24/24 NC PASS`) or `EXP-L6-Unified` winner.

---

## 1. Hypothesis (Why Joint SFT + RLVR Beats Sequential SFT → RLVR)

Sequential SFT → separate RLVR has two structural trade-offs proven across `iter23..iter26b` and `EXP-L1..EXP-L5b`:
1. **Pure SFT drifts on catastrophic failures (`CFR_HWM`):** Even `iter26b_s2 4k` (`M_geom = 70.58`, `HWM = 43.16`) still has `30.0%` `CFR_HWM` because token-level CE does not directly penalize whole-page structural collapse or dropped systems.
2. **Post-hoc RLVR erases Layer-3 text & caps out at `step 400`:** Standalone RLVR (`EXP-L3/L5/L5b`) cuts `CFR_HWM` dramatically (`-10 pp`) but erodes `S_expr_text_nonempty` (`0.0565 -> 0.032`) and peaks at `step 400` because it loses continuous SFT grounding on clean printed/expressive ground truth.

**Solution (`tmp-train/mvd/train_joint_sft_rlvr.py`):**
Interleave **SFT CE steps** and **`RLVR-Next` steps** inside **ONE unified optimizer + WSD LR schedule + EMA shadow + checkpoint loop**:
- **SFT Branch (every step):** Exact `iter26b_s2 -PureCEKeepSysStruct` recipe:
  - `InkTokenRouterV2` (`--dynamic-routing --saliency-loss-weight 0.10`)
  - **`SysYHead` + `sys_count_head` ACTIVE** (`--sys-y-loss-weight 0.25 --sys-count-loss-weight 0.25`) -> guarantees `sys_count_pred` on `261/261` pages!
  - **`--struct-token-loss-weight 3.0`** (now including **`<pickup>`** in `_STRUCT_TOKEN_EXACT` to eliminate mid-piece anacrusis `<pickup>` omissions like `fiddle-strathspey m[7]`!)
  - `EXP-U05 KL-Lock` (`0.25`) + `text-aux 0.75` + `expr 1.5` + `v11` stratification
- **Interleaved RLVR-Next Branch (`1` RLVR step every `N = 10` SFT steps after `300`-step warmup):**
  - Full `RLVR-Next` stack: **`DAPO` + `DensePRM` + `MVSC` + `--expr-preserve-weight 0.25` + `c606d77` 3 era-invariant structural guards (`extra_struct_weight = 0.15`)**
  - Mixed RLVR batch: `50%` unlabeled `rlvr_megacorp_unlabeled_10k.tar` pure-HW + `40%` labeled HW/printed + **`>= 10%` hard `neg_control`** (`>= 5%` hard floor -> locks `24/24 NC PASS`!)
  - Trust-region safety: `rlvr_loss_scale = 0.50`, `rlvr_grad_clip = 0.50`, periodic frozen-ref sync from EMA every `500` steps (`rlvr_ref_sync_every = 500`).

---

## 2. `iter27` Data Targets (Driven by `Learn26` Forensics)

1. **Real-HW Multi-Staff Scaling:** `+480` `Wave 13` pure-HW `19c–21c` + **`Wave 14a` Dual-Teacher Consensus (`db320ac`)** (`1,500` unseen `20c_21c` pages, `tok_lcs >= 0.90`, `note_f1 >= 0.92`, `r_meter >= 0.95`, `n_staves >= 2`).
2. **Dense Polyphonic / Two-Piano / Quartet `synth_hw`:** `+4,088` `EXP-D17` + `+4,500` `EXP-D18` targeting `beethoven-op135` (alto `C3` clef), `debussy-lindaraja` (2-piano 4-staff grand system), and `photo` robustness (`mozart-k387`, `debussy-vetement`).
3. **`20c_21c` Printed Surgical Batch (`32.5% -> < 15%` CFR):** Targeted printed pages covering 20–30 staff conductor scores, percussion grooves, solo orchestral multirests, and guitar TAB.
4. **Mandatory `VARIANCE.md v4` Strict Gate (`EXIT 0`)** + **20-Step Perf Gate** before full `6,000`-step Colab A100/H100 launch.

---

## 3. Success & Kill Gates

- **Primary Goal Progress (`step 2k / 4k / 6k` EMA):**
  - Beat **`NS v0.3 >= 57.5`** (surpassing both `EXP-L3 400` `55.77` and `EXP-L5b 200` `55.06`) with **`24/24 NC PASS (0.0% NMHR)`**!
  - Push **`HWM >= 46.0` (`CFR_HWM <= 20%`)**, **`M_geom >= 72.0`**, **`S_expr_text_nonempty >= 0.05` (no RLVR text erasure!)**, and **`suite31_hw HW11_valid >= 0.60 / 0.52`** (`100%` DecOK).
- **Kill Gate at `2k`:** Stop early if `24/24 NC` regresses (`>= 1` FP) OR `NS < 53.0` OR `S_expr_text < 0.28`.
