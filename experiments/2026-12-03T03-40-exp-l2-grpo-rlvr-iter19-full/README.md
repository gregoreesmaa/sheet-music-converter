# `2026-12-03T03-40-exp-l2-grpo-rlvr-iter19-full` (`EXP-L2`: `bekern-full` 746-Vocab Sequence-Level GRPO / RLVR on `iter19_s2 2k`)

## 1. Hypothesis & Motivation

Two independent breakthroughs just landed back-to-back:
1. **`EXP-L1` (`step_000400`, `265`-vocab `v2a`)** shattered every all-time OMR-NorthStar & handwritten record via Sequence-Level GRPO / RLVR: **`NS = NS_nc = 54.86` (`+10.20 pts`)**, **`HWM 37.24` (`+6.06`)**, **`CFR_HWM 25.0%` (cut in half)**, **`HW11_valid 0.4724 clean / 0.4087 photo`**, and **`4/4` NC PASS (`NMHR 0.0%`)**.
2. **`iter19_s2` (`step_002000_ema.pt`, `746`-vocab `bekern-full`)** shattered every printed & `wFPP` record while unlocking Layer-3 expressive text for the first time: **`PR 0.9795`**, **`CDR 91.29`**, **`RWP 90.88`**, **`median_wFPP 25.0`**, **`s_expr_text 0.2821`** (first non-zero!), **`NS_nc 51.98`**, and **`4/4` NC PASS**.

**Hypothesis:** Combining BOTH — running `800` steps of `5×`-faster Sequence-Level GRPO / RLVR (`tmp-train/mvd/train_grpo_rlvr.py`, commit `d2a3b5c` with YOCO `v12` KV cache + step-floor NC penalty + Layer-3-aware composite reward) warm-started from `iter19_s2 2k` (`746`-vocab `bekern-full`) with higher rollout temperature **`T = 0.85`** (to reduce zero-variance rollout ties observed at `T = 0.70`) and conservative **`lr = 4e-6`**, **`kl_beta = 0.04`** — will compound `EXP-L1`'s `+10 pt` free-run HW/ordering gain on top of `iter19_s2`'s `91+` printed/expressive foundation, pushing **`NS_nc >= 58.0`**, **`HWM >= 39.0`**, and **`CFR_HWM <= 22%`** while preserving **`s_expr_text >= 0.28`** and **`4/4` NC PASS**.

Composite sequence reward (`compute_omr_sequence_reward`):
- `+0.45 * tok_lcs` (exact bit-parallel token LCS F1 across all layers including Layer-3 spans)
- `+0.35 * bar_note_f1` (per-bar pitched-note multiset F1 on music layer)
- `+0.20 * sys_completeness` (system & measure count completeness)
- `-0.15 * min(1.0, rest_bar_excess / 10)` (rest-bar hallucination penalty)
- `-0.25 * staff_drop_penalty` (`<staff>` & multi-voice drop penalty)
- `neg_control` rows: `+1.0` clean abstention, else step-floor penalty `-0.50 - 0.50 * min(1.0, len(pred) / 10.0)`

---

## 2. Warm-Start, Parity Verification & Configuration

- **Platform:** Google Colab Slot 2 (`exp-l2-slot2`, `A100 -> H100 -> L4` fallback).
- **Codebase:** Fresh clone of `sheet-music-converter @ master` (includes `d2a3b5c`: `5×` faster GRPO rollouts, YOCO `v12` KV cache, and step-floor NC penalty).
- **Warm-Start & Frozen KL Reference (`--init-from`):**
  - HF: `checkpoints/iter19_s2/milestones/step_002000_ema.pt`
  - CPU load parity verified against `train_grpo_rlvr.py --preset iter15_pro200m --bekern-full --aniso-patch-merger --max-mem-tokens 6144`: **`vocab=746`, `loaded=597`, `missing=0`, `shape_skipped=0`, `vocab_expanded=0`, `patch_merger_projected=0`** (only 20 disabled training-aux keys skipped).
  - 1-step `--cpu-smoke --bekern-full --aniso-patch-merger --grad-checkpoint --group-size 2 --max-steps 1` passed cleanly with finite loss & grad norm.
- **Trainer (`tmp-train/mvd/train_grpo_rlvr.py`):**
  - `--preset iter15_pro200m --bekern-full --aniso-patch-merger --max-mem-tokens 6144 --grad-checkpoint --bf16`
  - `--group-size 4 --temperature 0.85 --top-p 0.95 --clip-eps 0.2 --kl-beta 0.04`
  - `--lr 4e-6 --max-steps 800 --save-every 200 --log-every 10`
- **Focused `bekern-full` HW + NC Curriculum (`4,000` balanced rows built on VM from HF `iter19` + `iter15..18` shards):**
  - Base manifest: `/content/data/iter19_data/uni_fullpage_iter19_colab.jsonl` (746-vocab `iter19_bekern_full` labels!)
  - `25%` `real_hw_archival` (`214` archival real-HW pages with `bekern-full` labels)
  - `25%` `real_hw_stitched` (`548` stitched real-HW pages)
  - `15%` `real_hw_pseudo` (`real_hw_gold_v32_v4` + `real_hw_gold_v2_full`)
  - `25%` `synth_hw` (stratified across `EXP-D6` `v0.10.12` `bekern-full`, `EXP-D3`, `EXP-D2`, and `iter15` `synth_hw`)
  - `10%` `neg_control` (`650` blank-staff & non-music pages — strong NC anchor to hold `4/4` NC PASS)
- **HF Sync Target:** `gregoreesmaa/sheet-music-converter-omr` → `checkpoints/exp_l2_grpo_iter19_full/step_{000200,000400,000600,000800}.pt` + `latest.pt`.
- **Local Staging:** `D:\tmp\colab_remote_grpo_l2.py` + `D:\tmp\launch_exp_l2_slot2.ps1` (zero bytes on `C:`).

---

## 3. Evaluation & Promotion Gates

| Milestone | Metric (`suite31_hw` + NorthStar v0.2) | Gate | Action |
| :---: | :--- | :--- | :--- |
| `step_000200` / `000400` | `CDR >= 90.0`, `RWP >= 90.0`, `s_expr_text >= 0.28`, `4/4` NC PASS (`NMHR 0.0%`) | **GUARDRAIL** | Stop if KL anchor fails, expressive text degrades, or NC regresses |
| `step_000400` / `000800` | **`NS_nc >= 58.0`**, **`HWM >= 39.0`**, **`CFR_HWM <= 22%`**, **`s_expr_text >= 0.28`**, **`4/4` NC PASS** | **PROMOTE** | Promote as new all-time flagship checkpoint & WebUI default; stage `EXP-L3` on `iter19_s2` final milestone |
