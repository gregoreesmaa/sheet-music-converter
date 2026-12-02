# `2026-12-02T05-35-exp-hw01-nokd-wsd8k` (`exp_hw01_nokd_wsd8k`)

Colab Slot 1 controlled experiment testing **0% KD + fast 8k WSD cooldown + stronger `--tok-dropout 0.12`** on top of our new **`iter18_s2` `step_002000_ema.pt` (`NS=42.00`, `6144` tokens)**:
- **Warm-Start:** `checkpoints/iter18_s2/milestones/step_002000_ema.pt` (`PatchMerger1x2` `/8×/16`, `SysYHead`, `max_mem_tokens=6144`, `NS=42.00`).
- **Key Experimental Deltas vs `iter18_s2`:**
  1. **`0% KD`** (`--kd-prob 0.0`, no `--teacher-ckpt` loaded) — removes printed-teacher pull & saves teacher forward VRAM/compute.
  2. **Fast `8k` WSD Schedule (`warmup=200`, `wsd_decay_frac=0.25` -> cooldown `6,000 → 8,000`)** — captures the early-peak (`4k–8k`) HW sweet spot with clean LR annealing instead of drifting past `8k`.
  3. **Stronger `--tok-dropout 0.12` (vs `0.05` default)** — suppresses autoregressive exposure-bias loops on dense handwritten pages.
- **Data & Style Pool (shared with `iter18_s2`):** `v6_hw85` (`85% HW / 14.5% PR / 0.5% NC`), `66,940` rows (`EXP-D2` + `EXP-D3` `shard_00..04`, `0` OOV, `0` eval overlap), `4,096`-page Pure-HW All-Centuries (18c–21c) style pool (`FDA 0.35 / AdaIN 0.30`), `--max-mem-tokens 6144`.
- **Milestones:** `2000, 4000, 6000, 8000` → HF `checkpoints/exp_hw01_nokd_wsd8k/milestones/`.
- **Launcher (staged, ready to launch):** `D:\tmp\launch_exp_hw01_slot1.ps1` (`-sess exp-hw01-slot1`) + `%TEMP%\colab-iter-exp_hw01\{mvd_bundle.tar.gz,run_spec.json}`.

See [PLAN.md](PLAN.md) for full configuration, pre-launch CLI verification, and STOP/GO gates.
