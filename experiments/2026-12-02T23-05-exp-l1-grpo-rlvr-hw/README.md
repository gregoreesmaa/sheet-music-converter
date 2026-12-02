# `2026-12-02T23-05-exp-l1-grpo-rlvr-hw` (`EXP-L1`: Sequence-Level GRPO / RLVR Post-Training for HW OMR)

## 1. Hypothesis & Motivation

Teacher-forced CE training has pushed our `265`-vocab `v2a` checkpoints to `PR >= 0.958` and `HW TokF1 >= 0.80`, yet free-run `HW11_valid` Strict Note F1 remains gated at `0.39–0.43` (`tok_lcs ~0.45`, `CFR_HWM 40–50%`) because **exposure bias** causes multi-system drift, dropped `<staff>` voices, excess rest bars, and premature/spurious tokens on handwritten manuscripts.

**Hypothesis:** Running `800` steps of **Sequence-Level GRPO / RLVR** (`tmp-train/mvd/train_grpo_rlvr.py`, commit `67bf80f`) directly on free-run FSA-constrained rollouts — anchored via `--kl-beta 0.04` to our cleanest, best-calibrated `v2a` checkpoint — will directly optimize the composite OMR sequence reward:
- `+0.45 * tok_lcs` (exact bit-parallel token LCS F1)
- `+0.35 * bar_note_f1` (per-bar pitched-note multiset F1)
- `+0.20 * sys_completeness` (system & measure count completeness)
- `-0.15 * min(1.0, rest_bar_excess / 10)` (rest-bar hallucination penalty)
- `-0.25 * staff_drop_penalty` (`<staff>` & multi-voice drop penalty)
- `-0.50 * nc_fp_penalty` (and `+1.0` clean abstention / `-1.0 * min(1, len/20)` on `neg_control` rows)

This should lift `HW11_valid` Clean & Photo and lower `CFR_HWM` while preserving `CDR >= 89.5`, `RWP >= 89.5`, and `4/4` NC PASS (`NMHR 0.0%`).

---

## 2. Warm-Start & Configuration

- **Platform:** Google Colab Slot 2 (`exp-l1-slot2`, `A100 -> H100 -> L4` fallback; Slot 1 is `iter19-slot1`).
- **Warm-Start & Frozen KL Reference (`--init-from`):**
  - HF: `checkpoints/exp_hw01_nokd_wsd8k/milestones/step_002000_ema.pt`
  - Why this checkpoint: Cleanest, highest-calibrated `265`-vocab `v2a` checkpoint to date — **`CDR 90.02`**, **`RWP 90.26`**, **`ALS 89.44`**, **`HW11_valid photo 0.3706`**, **`HW11_valid clean 0.3946`**, **`NS = NS_nc = 44.66`**, **`4/4` NC PASS (`NMHR 0.0%`)**, **`M_geom 69.00`**, `NUPR 8.8%`.
- **Trainer (`tmp-train/mvd/train_grpo_rlvr.py`):**
  - `--preset iter15_pro200m --aniso-patch-merger --max-mem-tokens 6144 --grad-checkpoint --bf16`
  - `--group-size 4 --temperature 0.7 --top-p 0.95 --clip-eps 0.2 --kl-beta 0.04`
  - `--lr 5e-6 --max-steps 800 --save-every 200 --log-every 10`
- **Focused HW + NC Curriculum (`4,000` balanced rows built on VM from HF shards):**
  - `25%` `real_hw_archival` (oversampled from `208` archival real-HW pages)
  - `25%` `real_hw_stitched` (oversampled from `548` stitched real-HW pages)
  - `15%` `real_hw_pseudo` (from HF `datasets/iter19/real_hw_gold_v32_v4/real_hw_gold_v32_v4.tar` when present; else redistributed to `real_hw_archival` + `real_hw_stitched`)
  - `25%` `synth_hw` (stratified across `EXP-D3` `v0.10.4`, `EXP-D2` `v0.10.0`, and `iter15` `synth_hw`)
  - `10%` `neg_control` (`250` blank-staff & non-music pages — strong NC anchor to hold `4/4` NC PASS)
- **HF Sync Target:** `gregoreesmaa/sheet-music-converter-omr` → `checkpoints/exp_l1_grpo_rlvr/step_{000200,000400,000600,000800}.pt` + `latest.pt`.
- **Local Staging:** `D:\tmp\colab_remote_grpo.py` + `D:\tmp\launch_exp_l1_slot2.ps1` (zero bytes on `C:`).

---

## 3. Evaluation & Promotion Gates

| Milestone | Metric (`suite31_hw` + NorthStar v0.2) | Gate | Action |
| :---: | :--- | :--- | :--- |
| `step_000200` / `000400` | `CDR >= 89.0`, `RWP >= 89.0`, `4/4` NC PASS (`NMHR 0.0%`) | **GUARDRAIL** | Stop if KL anchor fails or NC regresses |
| `step_000400` / `000800` | `HW11_valid clean > 0.415` OR `HW11_valid photo > 0.390` OR `NS_nc > 46.5` (`CFR_HWM < 45%`) | **PROMOTE** | Promote GRPO post-training stage to run on top of `iter19_s2` (`bekern-full` 746-vocab) |
