# `2026-12-01T15-05-iter17a-aniso1x2-sysy-16k` (`iter17a_s2`)

Flagship 16k-step Colab Slot 1/2 run stacking our two highest-leverage Wave 21 architecture wins:
- **Warm-start:** `EXP-ARCH-02` `step 7,253` EMA (`PatchMerger1x2` `/8×/16`, `0.3406 / 0.2798` HW, `0.7445 / 0.7409` All-45, `100%` HW clean DecOK) from HF `checkpoints/exp_arch02_aniso1x2/latest/uni_omr_v2_ema_latest.pt`.
- **Upgrades:** `--aniso-patch-merger` + `--use-sys-y-aux --sys-y-loss-weight 0.25` + `--struct-token-loss-weight 3.0` + `--kd-hw-scale 0.0` at `1536px`, `max_seq_len=4096`, `16,000` steps (`muon_lr=0.0002`, `lr=0.00015`, WSD decay `25%`).
- **Milestones:** `2000, 4000, 8000, 12000, 16000` → HF `checkpoints/iter17a_s2/milestones/`.
- **Gates:**
  - `4k`: `HW clean >= 0.34`, `PR clean >= 0.94`, `DecOK >= 98%`
  - `8k`: `HW clean >= 0.38`
  - `16k`: Full `suite31_hw` + NorthStar v0.2 (`NC 4/4 PASS`)

See [PLAN.md](PLAN.md) for full configuration, VRAM safety settings, and decision tree.
