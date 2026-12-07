# PLAN — `2026-12-07T04-45-exp-l6c-rlvr-next-iter27-6k` (`EXP-L6c`)

- **Status:** `PRE-STAGED (HOT-SWAP ON WARM SLOT 1 A100 RIGHT AFTER iter27_s2 6k)`
- **Parent / Base Checkpoint:** `checkpoints/iter27_s2/milestones/step_006000_ema.pt` (strict `SFT -> WSD Cooldown -> Short 400-step RLVR` order; `iter27_s2` trained `6,000` steps on `44,592` strict rows with `--state-token-loss-weight 2.5` + `97a5d0f` real-HW photo/pencil augs).
- **Platform:** Google Colab Slot 1 A100-40G (`exp-v3-01-slot1`, zero-idle hot-swap via `-ReuseExistingSession`).
- **HF Checkpoint Prefix:** `checkpoints/exp_l6c_unified_10k_iter27_6k/` (`milestones/step_000200_ema.pt`, `milestones/step_000400_ema.pt`).

---

## 1. Hypothesis & Exact Upgrades over `EXP-L6b` (`NS 57.75` / `M_geom 71.46` / `HW11v_photo 0.5015`)

`EXP-L6b` on `iter26b_s2 4k` achieved `#2` all-time NorthStar v0.3 (`NS 57.75` at `400 EMA`) and **9 all-time quality records** at `200 EMA` (`M_geom 71.46`, `HWM Q 45.10`, `HW11v_photo 0.5015`). `EXP-L6c` stacks **four strictly verified upgrades** on top of the stronger, WSD-cooled `iter27_s2 6k` SFT base:
1. **`iter27_s2 6k` SFT Base (WSD-cooled):** Adds `iter27_delta_shard_00.tar` (`44,592` strict rows, `0` leaks) + `--state-token-loss-weight 2.5` + `97a5d0f` real-HW photo/pencil augs.
2. **`5f5ba4d` RLVR Core Fixes:** Fixed `BekernFullGrammarState` + real `_EXPR_L23_TOKENS` expressive preservation + `--suppress-early-eos` fix (automatically active at `origin/master`).
3. **`EXP-V3-07` (`56ba7da` `--mvsc-zoomed-anchor`):** Makes MVSC View 0 a high-resolution ink-cropped zoomed anchor (`--mvsc-zoom-scale 2.0`) with asymmetric edge weighting to sharpen fine handwritten pitch/accidental consensus across the `10,000`-page pure-HW unlabeled corpus (`rlvr_megacorp_unlabeled_10k.tar`).
4. **Empirically Confirmed 400-Step Cap + Policy EMA (`0.995`):** `DAPO` (`ppo_epochs=2`, `clip=[0.20, 0.28]`, `loss-norm=token`, `kl-token-mean`), `DensePRM` (`alpha=0.35`), `MVSC` (`--unlabeled-multiview --unlabeled-compile-gate --mvsc-zoomed-anchor`), `--expr-preserve-weight 0.25`, `--verifier-version v23 --enable-v23-struct-rewards`, saving `step_000200_ema.pt` & `step_000400_ema.pt` + 10-min rolling HF auto-resume.

---

## 2. Mandatory Gates & Verification

- **Pre-Launch 20-Step Perf Gate:** Automatic via `colab_remote_exp_l6_unified.py` (`GPU util >= 85%`, `VRAM < 36 GB`, zero NaN/Inf).
- **Post-Run Evaluation (STRICT — v0.2 retired):**
  - **OMR-NorthStar v0.3 (`261p`, `24/24 NC PASS`, `--no-strict-validate` on `dev-v1`)** + **`suite31_hw` (`90p`, `HW14` + `HW11_valid`)** on both `step_000200_ema.pt` and `step_000400_ema.pt` on Local RTX 4080 SUPER (`Agent 2`).
- **Promotion Target:** Beat current `#1` all-time champion `EXP-L5c 400` (`NS 58.29`, `CFR_max 16.46%`) and `EXP-L6b 200` (`M_geom 71.46`, `HWM Q 45.10`, `HW11v_photo 0.5015`) while preserving `24/24 NC PASS`.
