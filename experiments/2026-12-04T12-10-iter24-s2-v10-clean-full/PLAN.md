# PLAN — `iter24_s2` (`v10_iter24` + `EXP-U02` Substrates + `EXP-U05` KL-Lock, `6,000` Steps)

## Hypothesis

Combining the expanded `datasets/iter24/` (`23,279` verified Exit-0 `bekern-full` rows: `+3.1×` `real_hw_gold`, `+3.6×` `real_hw_pseudo`, `+2.1×` pure `v0.10.19` `hw_sim`, `+403` orchestral `6–24` st, `292` graphical chord/lyric NCs), `v10_iter24` + `--max-image-repeats 7` (`5.5×` effective `real_hw` gradient), `EXP-U02` real-substrate transplanting (`prob=0.40`), and `EXP-U05` KL-Lock (`rkl_weight=0.25, temp=1.0`) with a gentler WSD LR schedule (`muon-lr=1.5e-4`, `lr=1.0e-4`, `wsd-decay-frac=0.30`) will:
1. Lock **`24/24 NC PASS`** on NorthStar v0.3 (`261p`) (closing `nc03-hard-chord-lyric-01/02`).
2. Prevent `iter23_s2`'s `2k -> 6k` HW drift (`CFR_HWM 25% -> 35%`) so `4k` and `6k` climb monotonically past `iter23_s2 2k` (`NS v0.3 = 52.47`, `HWM = 40.38`, `HW11_valid = 0.5151 / 0.4510`).
3. Substantially lift orchestral (`6–24` st), `20c_21c`, and real handwritten manuscript (`HWM`, `suite31_hw` `HW11_valid` / `HW14`) accuracy.

## Exact Run Configuration

- **Hardware:** Colab Slot 1 (`iter24-slot1`), strictly **`H100 -> A100` ONLY** (zero L4 fallback).
- **Warm-Start (`--init-from`):** Best of `EXP-L3 step_000200.pt` vs `checkpoints/iter23_s2/milestones/step_002000_ema.pt` (based on Agent 2's NorthStar v0.3 + `suite31_hw` evaluation).
- **Dataset:** `datasets/iter24/` (`uni_fullpage_iter24_colab.jsonl` + `iter24_shard_00..11.tar`) + `datasets/exp_u02/real_substrates_bank_v1.tar` -> `/content/data/exp_u02/substrates` + `datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar` -> `/content/data/rism_style_1500`.
- **Flags (`iter20` `stage2` base + overrides):**
  - `--stratified-preset v10_iter24 --max-image-repeats 7`
  - `--require-bekern-full-gt`
  - `--pseudo-struct-rkl-weight 0.25 --pseudo-struct-rkl-temp 1.0`
  - `--real-substrate-dir /content/data/exp_u02/substrates --real-substrate-prob 0.40`
  - `--muon-lr 1.5e-4 --lr 1.0e-4 --lr-schedule wsd --warmup-steps 300 --wsd-decay-frac 0.30 --min-lr-ratio 0.05`
  - `--text-aux-loss-weight 0.25 --struct-token-loss-weight 3.0 --tok-dropout 0.12`
  - `--steps 6000 --ema-milestone-steps 2000,4000,6000`
  - `torch-compile=false` (no `--channels-last`; full Rounds 1–4 eager speed stack)
- **Mandatory Pre-Launch Gate:** Run 20-step perf gate on the provisioned H100/A100 VM before committing to `6,000` steps; abort immediately if `rc != 0` or NaN/OOM.

## Evaluation & Promotion Criteria (NorthStar v0.3 `261p` + `suite31_hw` `90p` ONLY)

- Pull every milestone (`2k / 4k / 6k`) to `D:\tmp\iter24-milestones\step_00{2,4,6}000_ema.pt` and hand off immediately to Agent 2 for **NorthStar v0.3 (`261p`) + `suite31_hw` (`90p`) ONLY**.
- Auto-promote to WebUI if strictly beating current champion (`iter23_s2 2k`: `NS v0.3 = 52.47`, `HWM = 40.38`, `HW11_valid = 0.5151 / 0.4510`, `22/24 NC`).
