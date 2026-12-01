# PLAN — Iter 17a Anisotropic `PatchMerger1x2` + `SysYHead` + `struct=3.0` 16k (`iter17a_s2`)

## 1. Hypothesis & Motivation

Two independent Wave 21 architectural ablations broke through the Iter 16b handwritten OMR ceiling:
1. **`EXP-ARCH-02` (`PatchMerger1x2`, `/8×/16` vertical resolution):** Warm-started from Iter 16b, `step 7,253` EMA shattered our all-time handwritten record on `suite31_hw` (`1536px` FSA): **HW Clean `0.3406` (`100.0%` DecOK, `tok_lcs=0.4575`, `tok_f1=0.8125`) / HW Photo `0.2798` (`85.7%` DecOK) / All-45 `0.7445 / 0.7409`**, and hit an all-time NorthStar v0.2 **RWP `87.235`** (`NC 4/4 PASS, 0.0% NMHR`) at `step 4,448`.
2. **`EXP-ARCH-03` (`SysYHead` vertical system-Y auxiliary supervision, `--use-sys-y-aux --sys-y-loss-weight 0.25`):** Reached **`0.2912` HW Clean** at just `step 2,000` on Colab L4, confirming strong vertical system-boundary grounding.

`iter17a_s2` stacks both proven upgrades on top of the `EXP-ARCH-02` `step 7,253` EMA weights (`PatchMerger1x2` `/8×/16` already adapted), adds `--use-sys-y-aux --sys-y-loss-weight 0.25`, raises structural anchor weighting to `--struct-token-loss-weight 3.0`, keeps `--kd-hw-scale 0.0`, and trains for `16,000` steps with a conservative fine-tuning LR (`muon_lr=2.0e-4`, `lr=1.5e-4`, `warmup=300`, `wsd_decay_frac=0.25`) to push HW Clean past `0.38–0.42+` while holding Printed Clean `>= 0.945` and `DecOK >= 98%`.

## 2. Platform & Identifiers

- **Platform:** Colab Slot 1/2 (`A100` 40 GB preferred, fallback `H100` 80 GB / `L4` 24 GB; `exp-arch03-slot2` remains on Slot 2/2).
- **Session:** `iter17a-s2-slot1`
- **HF Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Rolling checkpoints: `checkpoints/iter17a_s2/latest/`
  - Permanent EMA milestones: `checkpoints/iter17a_s2/milestones/step_{002000,004000,008000,012000,016000}_ema.pt`
- **Local staging & launcher:** `D:\tmp\launch_iter17a_slot1.ps1` + `%TEMP%\colab-iter-iter17a_s2\{mvd_bundle.tar.gz,run_spec.json}`.

## 3. Training Configuration (`recipe_iter16b` / `s2_full` + `iter17a_s2` overrides)

- **Warm-Start (`--init-from`):** HF `checkpoints/exp_arch02_aniso1x2/latest/uni_omr_v2_ema_latest.pt` (`PatchMerger1x2` `/8×/16`, step 7,253 EMA; `0.3406 / 0.2798` HW, `0.7445 / 0.7409` All-45).
- **Frozen Teacher (`--teacher-ckpt`):** HF `checkpoints/iter14_v2a_stage2_16k/uni_omr_v2_ema_latest.pt` (`--kd-hw-scale 0.0`, `--kd-prob 0.5`, `--kd-stop-frac 0.65`, `--kd-temp 1.5`, `--kd-teacher-ce-cap 1.5`).
- **Data (`iter16b` shards on Colab `/content/data`):**
  - Full-page (`85%`): `/content/data/iter16b_data/uni_fullpage_iter16b_colab.jsonl` (`59,715` rows, `v5_iter16b_24k` stratified mix: `65.0%` HW / `34.5%` Printed / `0.5%` Neg, `0` OOV, `0` eval overlap).
  - Strips (`15%`): `/content/data/real-hw-strips-iter7` (`6,213` bar-clean strips, `--hw-frac 0.30`, `--canonicalize-strips`).
  - RISM style bank: `/content/data/unlabeled-10k-real/rism_hw` (`--rism-fda-prob 0.25`, `--rism-adain-prob 0.20`).
- **Stacked Architecture & Loss Overrides:**
  - `--aniso-patch-merger` (`PatchMerger1x2`, `/8×/16`)
  - `--use-sys-y-aux --sys-y-loss-weight 0.25`
  - `--struct-token-loss-weight 3.0`
  - `--kd-hw-scale 0.0`
  - `--fullpage-max-dim 1536 --multi-scale --fixed-hw-buckets --max-seq-len 4096 --max-systems-per-page 16 --adaptive-ink-target --use-sys-count-aux`
- **Optimizer & Schedule:**
  - `muon+adamw`, `--muon-lr 0.0002`, `--lr 0.00015`, `--steps 16000`, `--warmup-steps 300`, `--wsd-decay-frac 0.25`, `--min-lr-ratio 0.05`, `--bf16`, `--grad-checkpoint`, GPU EMA `0.9985` every `5` steps.
- **VRAM Safety (`iter_recipe.py` automatic `--aniso-patch-merger` batch halving):**
  - `colab_a100` (40 GB): `batch_size=2, grad_accum=8` (`eff_bs=16`, `strip_batch_size=8`, `num_workers=6`)
  - `colab_h100` (80 GB): `batch_size=4, grad_accum=4` (`eff_bs=16`, `strip_batch_size=12`, `num_workers=8`)
  - `colab_l4` (24 GB): `batch_size=1, grad_accum=16` (`eff_bs=16`, `strip_batch_size=4`, `num_workers=2`)
- **Milestones:** `2000, 4000, 8000, 12000, 16000` (5-minute atomic rolling checkpoints synced to HF `latest/`).

## 4. Pre-Launch Perf & Parity Gate

- **CPU CLI & Parity Gate:** Verified via `pytest tmp-train/mvd/test_iter_infra.py` + `train_uni_v2.build_arg_parser()` dry-parse on all three Colab profiles (`colab_a100`, `colab_h100`, `colab_l4`).
- **On-VM 20-Step Perf Gate:** Log `sec/step`, peak VRAM (`<= 36 GB` A100 / `<= 72 GB` H100 / `<= 22 GB` L4), `GPU util >= 85%`, `data-wait <= 15%`, `0` NaNs on first 20 steps after Colab boot.

## 5. STOP / GO Milestone Gates

| Step | Metric (`suite31_hw` 1536px EMA) | Threshold | Severity | Action on Fail |
| ---: | :--- | :--- | :---: | :--- |
| **4,000** | `hw_clean.note_f1_mean` | `>= 0.34` | **STOP** | Halt & run `learn-from-suite31` (must hold/beat EXP-ARCH-02 7.25k `0.3406`) |
| **4,000** | `printed_clean.note_f1_mean` | `>= 0.94` | **STOP** | Halt & diagnose printed regression (EXP-ARCH-02 7.25k dipped to `0.9269`) |
| **4,000** | `all45_clean.decode_ok_rate` | `>= 0.98` | **STOP** | Halt & inspect truncation / EOS collapse |
| **8,000** | `hw_clean.note_f1_mean` | `>= 0.38` | **STOP** | Halt & pivot/iterate (`+4 pp` over warm-start floor) |
| **16,000** | `hw_clean.note_f1_mean` + NorthStar v0.2 | `>= 0.40`, `NC 4/4 PASS` | **PROMOTE** | Promote to flagship checkpoint & update `progress.md` / `todo.md` |
