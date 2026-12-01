# `2026-12-01T08-10-exp-arch02-aniso-patchmerger1x2-8k` — Anisotropic `PatchMerger1x2` (`/8×/16`) + `6144` Mem + Zero-Init `/8` Axial Layer (`EXP-ARCH-02`)

- **Experiment ID:** `2026-12-01T08-10-exp-arch02-aniso-patchmerger1x2-8k` (`EXP-ARCH-02`, Wave 21)
- **Status:** `QUEUED`
- **Priority:** `P0`
- **Primary Platform:** **Modal A100-80GB / H100** (Dec-1 `$30/mo` free tier verified ACTIVE via `ap-WsrNAtppsXxJ1vYrYiVwbV`; fallback: Colab A100/H100)
- **Baseline:** `iter16b_s2` `4k` EMA (`D:\tmp\iter16b-milestones\step_004000_ema.pt`, `suite31_hw` HW `0.2765 / 0.2538`, PR `0.9329 / 0.9270` [`0.9551 / 0.9498` ex-`aloha-oe`], NorthStar v0.2 `NS 34.42`, `HWM 25.01`, `HWM CFR 70%`)

## Hypothesis
Replacing isotropic `PatchMerger2x2` (`/8 → /16`) with zero-shock anisotropic `PatchMerger1x2` (`/8` vertical × `/16` horizontal, initialized via `[W_tl + W_bl, W_tr + W_br]` so all 200M weights warm-start 1:1 with net `-1.18M` params), expanding `max_mem_tokens=6144`, and adding 1 zero-init `/8` `AxialEncoderLayer` doubles vertical token density per staff (`Debussy: 1.21 → 2.42 tok/staff`, `Mozart SQ: 1.50 → 3.00 tok/staff`), directly breaking the vertical Nyquist collapse that drives the `0.9820` strip vs `0.2765` full-page HW chasm while preserving a single-stage `< 135 MB` INT4 WebGPU architecture.

## Quick Links
- [PLAN.md](PLAN.md)
- Source design: `D:\tmp\exp_design_17\exp1_arch_visual.md` (`EXP-ARCH-02`)
- HF paths: `checkpoints/2026-12-01T08-10-exp-arch02-aniso-patchmerger1x2-8k/`, `evals/2026-12-01T08-10-exp-arch02-aniso-patchmerger1x2-8k.json`, `runs/2026-12-01T08-10-exp-arch02-aniso-patchmerger1x2-8k.json`
