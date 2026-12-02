# PLAN — `EXP-HW-01`: 0% KD + Fast 8k WSD Cooldown + `--tok-dropout 0.12` (`exp_hw01_nokd_wsd8k`)

## 1. Hypothesis & Motivation

`iter18_s2` (`v6_hw85` `85% HW` + `EXP-D2/D3` `66,940` rows + `4,096`-page Pure-HW All-Centuries style pool + `--max-mem-tokens 6144`) broke **`NS=42.00`** at just step `2,000`. Meanwhile, `iter17a_s2` (`OUTCOME.md`) showed that prolonged high-LR training with printed-teacher KD drifts toward printed overfitting and handwritten forgetting past step `4,000`.

`EXP-HW-01` tests three tightly coupled hypotheses on Colab Slot 1 (warm-started directly from `iter18_s2` `step_002000_ema.pt`):
1. **Zero Teacher KD (`--kd-prob 0.0`, no `--teacher-ckpt`):** Completely removes the Iter 14 printed-biased teacher pull (which has only `0.265` HW F1 and `/16` features) and eliminates teacher VRAM/compute overhead.
2. **Fast `8,000`-Step WSD Cooldown (`warmup=200`, `wsd_decay_frac=0.25` → decay `6,000 → 8,000`):** Locks in handwritten gains with a full WSD anneal inside the `4k–8k` HW sweet spot before printed overfitting can set in.
3. **Stronger Token Dropout (`--tok-dropout 0.12` vs `0.05` default):** Perturbs teacher-forced decoder history at `12%` to suppress autoregressive exposure-bias repetition loops on long/dense handwritten pages.

## 2. Platform & Identifiers

- **Platform:** Colab Slot 1/2 (`A100` 40 GB preferred, fallback `H100` 80 GB / `L4` 24 GB; `iter18_s2` remains active on Slot 2/2).
- **Session:** `exp-hw01-slot1` (configurable via `D:\tmp\launch_exp_hw01_slot1.ps1 -sess ...`).
- **HF Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Rolling checkpoints: `checkpoints/exp_hw01_nokd_wsd8k/latest/`
  - Permanent EMA milestones: `checkpoints/exp_hw01_nokd_wsd8k/milestones/step_{002000,004000,006000,008000}_ema.pt`
  - Warm-start checkpoint: `checkpoints/iter18_s2/milestones/step_002000_ema.pt` (verified present on HF)
- **Local staging & launcher:** `D:\tmp\launch_exp_hw01_slot1.ps1` + `%TEMP%\colab-iter-exp_hw01\{mvd_bundle.tar.gz,run_spec.json}`.

## 3. Training Configuration (`recipe_iter18` / `s2_full` + `EXP-HW-01` overrides)

- **Warm-Start (`--init-from`):** `checkpoints/iter18_s2/milestones/step_002000_ema.pt` (`NS=42.00`, `PatchMerger1x2` `/8×/16`, `SysYHead`, `6144` tokens).
- **Teacher (`--teacher-ckpt`):** **None (`""`)** — `iter_recipe.py` drops all `--kd-*` and `--teacher-max-dim` flags cleanly (`0%` KD).
- **Data (`iter18` shards on Colab `/content/data`):**
  - Full-page (`85%`): `/content/data/iter18_data/uni_fullpage_iter18_colab.jsonl` (`66,940` rows; `v6_hw85`: `85%` HW / `14.5%` PR / `0.5%` NC; `EXP-D2` + `EXP-D3` `shard_00..04`; `0` OOV, `0` eval overlap).
  - Strips (`15%`): `/content/data/real-hw-strips-iter7` (`6,213` bar-clean strips, `--hw-frac 0.30`, `--canonicalize-strips`).
  - Style bank: `/content/data/rism_all_centuries_style_4096` (`4,096` Pure-HW 18c–21c refs, `--rism-style-max-cached 4096`, `--rism-fda-prob 0.35`, `--rism-adain-prob 0.30`).
- **Architecture & Regularization:**
  - `--aniso-patch-merger` (`PatchMerger1x2`, `/8×/16`)
  - `--use-sys-y-aux --sys-y-loss-weight 0.25`
  - `--struct-token-loss-weight 3.0`
  - `--tok-dropout 0.12`
  - `--fullpage-max-dim 1536 --multi-scale --fixed-hw-buckets --max-seq-len 4096 --max-mem-tokens 6144 --max-systems-per-page 16 --adaptive-ink-target --use-sys-count-aux`
- **Optimizer & Schedule:**
  - `muon+adamw`, `--muon-lr 0.0002`, `--lr 0.00015`, `--steps 8000`, `--warmup-steps 200`, `--wsd-decay-frac 0.25` (cooldown `6,000 → 8,000`), `--min-lr-ratio 0.05`, `--bf16`, `--grad-checkpoint`, GPU EMA `0.9985` every `5` steps.
- **Milestones:** `2000, 4000, 6000, 8000`.

## 4. Pre-Launch Perf & Parity Gate

- **CPU CLI Dry-Parse Gate:** Verified `iter_recipe.build_train_cmd()` + `train_uni_v2.build_arg_parser().parse_args()` with `0` CLI errors on all three Colab hardware profiles (`colab_a100`, `colab_h100`, `colab_l4`).
- **On-VM 20-Step Perf Gate:** Verify `sec/step`, peak VRAM (`<= 36 GB` A100 / `<= 72 GB` H100 / `<= 22 GB` L4), `GPU util >= 85%`, `data-wait <= 15%`, `0` NaNs on first 20 steps after boot.

## 5. STOP / GO Milestone Gates

| Step | Metric (`suite31_hw` / NorthStar v0.2 EMA) | Threshold | Severity | Action on Fail |
| ---: | :--- | :--- | :---: | :--- |
| **2,000** | `printed_clean.note_f1_mean` | `>= 0.935` | **STOP** | Halt if `0% KD` causes unacceptable printed drift |
| **4,000** | `NorthStar v0.2 NS` & `HWM` | `NS >= 43.0`, `HWM >= 32.0` | **STOP** | Halt if no clear gain over `iter18_s2` `2k` (`NS=42.00`) |
| **6,000** | `hw_clean.note_f1_mean` | `>= 0.38` | **WARN** | Inspect pre-cooldown plateau before `6k -> 8k` anneal |
| **8,000** | `NorthStar v0.2 NS` + `suite31_hw` | Beat `iter18_s2` at matched step, `NC 4/4 PASS` | **PROMOTE** | Promote `0% KD + tok-dropout 0.12 + fast WSD` into mainline `iter19` |
