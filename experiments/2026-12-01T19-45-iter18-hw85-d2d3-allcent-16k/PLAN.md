# PLAN — Iter 18 HW-Dominant (`v6_hw85`) + `EXP-D2`/`D3` + 4,096 All-Centuries Style Pool 16k (`iter18_s2`)

## 1. Hypothesis & Motivation

To put 100% laser focus on our primary `/goal` (**HW Clean & Photo `>= 0.85`**, **NorthStar `NS >= 80`**), `iter18_s2` upgrades the mainline `iter17` architecture (`PatchMerger1x2` `/8×/16` + `SysYHead` + `struct=3.0`) along three orthogonal HW-generalization axes:

1. **HW-Dominant Stratification (`v6_hw85`: `85% HW / 14.5% PR / 0.5% NC`):**
   Shifts sampling mass from `65% HW / 34.5% PR` (`v5_iter16b_24k`) to **`85% HW`** (`14%` clean `real_hw_archival` + `16%` clean `real_hw_stitched` + `55%` `synth_hw`) while keeping a `15%` Printed + Neg-Control anchor (`6%` legacy + `6%` multi-renderer + `2.5%` rare + `0.5%` neg_control) to hold `PR >= 0.94`.
2. **Expanded `hw-score-sim` Data (`EXP-D2` + `EXP-D3`):**
   Appends `3,475` verified `EXP-D2` (`v0.10.0` dense archival / SQ / faint ink / sepia / scanner border; `14,357` bekern files, `5,007,638` tokens, `0` OOV, `0` eval overlap) AND `3,750` verified `EXP-D3` (`v0.10.4` continuation-clef SQ + 20c–21c modern presets across `shard_00..04`; `10,125` bekern files, `3,752,938` tokens, `0` OOV, `0` eval overlap) to the `59,715`-row `iter16b` manifest for **`66,940` total rows** (`24,383` `synth_hw`).
3. **4,096-Page All-Centuries (18c–21c) Real-HW Style Pool (`rism_all_centuries_style_4096.tar`):**
   Upgrades `--rism-style-dir` from 256 old RISM pages to **`4,096` verified commercial-safe Pure-HW real-HW pages** (`ca2724b` rebuild, `335.62 MB`: `2,560` 18c–19c + `1,536` 20c–21c; `0` Gallica, `0` NC, `0` banned sources, `0` eval overlap) with `--rism-style-max-cached 4096`, `--rism-fda-prob 0.35`, `--rism-adain-prob 0.30`.

## 2. Platform & Identifiers

- **Platform:** Colab Slot 2/2 (or Slot 1/2 swap at `iter17a_s2` 4k; `A100` 40 GB preferred, fallback `H100` 80 GB / `L4` 24 GB).
- **Session:** `iter18-s2-slot2` (configurable via `D:\tmp\launch_iter18_s2.ps1 -sess ...`).
- **HF Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Rolling checkpoints: `checkpoints/iter18_s2/latest/`
  - Permanent EMA milestones: `checkpoints/iter18_s2/milestones/step_{002000,004000,008000,012000,016000}_ema.pt`
  - Datasets:
    - `datasets/iter18/iter18_manifest.tar.gz` (`3.06 MB`, `iter18_data/uni_fullpage_iter18_colab.jsonl`, `66,940` rows)
    - `datasets/iter18/rism_all_centuries_style_4096.tar` (`335.62 MB`, `4,096` Pure-HW RGB JPEGs `max_dim=768 Q=80`)
    - `datasets/iter17a/exp_d2_hwsim_v098/exp_d2_hwsim_v098_shard_00..04.tar` (`3,475` pages)
    - `datasets/iter17a/exp_d3_hwsim_v0104/exp_d3_hwsim_v0104_shard_00..04.tar` (`3,750` pages)
- **Local staging & launcher:** `D:\tmp\launch_iter18_s2.ps1` + `%TEMP%\colab-iter-iter18_s2\{mvd_bundle.tar.gz,run_spec.json}`.

## 3. Training Configuration (`recipe_iter18` / `s2_full`)

- **Warm-Start (`--init-from`):** `checkpoints/iter17a_s2/milestones/step_004000_ema.pt` (all-time record `HWM=28.73`, `TierW_NS=61.17`, `all45_clean=0.7538`, `hw_clean=0.3166`, `hw_photo=0.2712`; already carries both `PatchMerger1x2` `/8×/16` and `SysYHead`).
- **Frozen Teacher (`--teacher-ckpt`):** `checkpoints/iter14_v2a_stage2_16k/uni_omr_v2_ema_latest.pt` (`--kd-prob 0.2`, `--kd-hw-scale 0.0`, `--kd-stop-frac 0.65`, `--kd-temp 1.5`, `--kd-teacher-ce-cap 1.5`).
- **Data (`iter18` shards on Colab `/content/data`):**
  - Full-page (`85%`): `/content/data/iter18_data/uni_fullpage_iter18_colab.jsonl` (`66,940` rows; `v6_hw85`: `14%` archival + `16%` stitched + `55%` synth_hw = `85%` HW; `15%` PR+NC; `0` OOV, `0` eval overlap).
  - Strips (`15%`): `/content/data/real-hw-strips-iter7` (`6,213` bar-clean strips, `--hw-frac 0.30`, `--canonicalize-strips`).
  - Style bank: `/content/data/rism_all_centuries_style_4096` (`4,096` cached refs, `--rism-style-max-cached 4096`, `--rism-fda-prob 0.35`, `--rism-adain-prob 0.30`).
- **Architecture & Loss:**
  - `--aniso-patch-merger` (`PatchMerger1x2`, `/8×/16`)
  - `--use-sys-y-aux --sys-y-loss-weight 0.25`
  - `--struct-token-loss-weight 3.0`
  - `--fullpage-max-dim 1536 --multi-scale --fixed-hw-buckets --max-seq-len 4096 --max-systems-per-page 16 --adaptive-ink-target --use-sys-count-aux`
- **Optimizer & Schedule:**
  - `muon+adamw`, `--muon-lr 0.0002`, `--lr 0.00015`, `--steps 16000`, `--warmup-steps 300`, `--wsd-decay-frac 0.25`, `--min-lr-ratio 0.05`, `--bf16`, `--grad-checkpoint`, GPU EMA `0.9985` every `5` steps.
- **Milestones:** `2000, 4000, 8000, 12000, 16000`.

## 4. Pre-Launch Perf & Parity Gate

- **CPU CLI & Parity Gate:** Verified via `pytest tmp-train/mvd/test_iter_infra.py` (`48` tests) + `train_uni_v2.build_arg_parser()` dry-parse on all Colab profiles (`colab_a100`, `colab_h100`, `colab_l4`).
- **On-VM 20-Step Perf Gate:** Log `sec/step`, peak VRAM (`<= 36 GB` A100 / `<= 72 GB` H100 / `<= 22 GB` L4), `GPU util >= 85%`, `data-wait <= 15%`, `0` NaNs on first 20 steps after Colab boot.

## 5. STOP / GO Milestone Gates

| Step | Metric (`suite31_hw` 1536px EMA) | Threshold | Severity | Action on Fail |
| ---: | :--- | :--- | :---: | :--- |
| **4,000** | `hw_clean.note_f1_mean` | `>= 0.36` | **STOP** | Halt & run `learn-from-suite31` (must clearly beat EXP-ARCH-02 `0.3406`) |
| **4,000** | `printed_clean.note_f1_mean` | `>= 0.94` | **STOP** | Halt & diagnose printed anchor drift under `15%` PR budget |
| **4,000** | `all45_clean.decode_ok_rate` | `>= 0.98` | **STOP** | Halt & inspect truncation / EOS collapse |
| **8,000** | `hw_clean.note_f1_mean` | `>= 0.42` | **STOP** | Halt & iterate (`+8 pp` over EXP-ARCH-02 warm-start) |
| **16,000** | `hw_clean.note_f1_mean` + NorthStar v0.2 | `>= 0.48`, `NC 4/4 PASS` | **PROMOTE** | Promote to flagship checkpoint & update `progress.md` / `todo.md` |
