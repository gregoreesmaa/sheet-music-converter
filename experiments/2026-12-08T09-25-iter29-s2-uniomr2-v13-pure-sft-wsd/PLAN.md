# PLAN — `2026-12-08T09-25-iter29-s2-uniomr2-v13-pure-sft-wsd` (`iter29_s2`)

- **Status:** `LAUNCHING ON COLAB A100/H100 (ZERO LOCAL GPU/CPU LOAD)`
- **Architecture:** `UniOMR-v2` (`iter15_pro200m` + `PatchMerger1x2` + `InkTokenRouterV2` + `SysYHead` with `min_gap` collapse guard).
- **Warm-Start Base & Pinned KL-Lock Anchor:** `checkpoints/iter27_s2/milestones/step_006000_ema.pt` (Current `#1` ALL-TIME CHAMPION: **`NS v0.3 = 59.88`**, `24/24 NC PASS`, `90/90 = 100.0% DecOK` on `suite31_hw`, `HWM Q = 46.46 / 15.0% CFR`, `ALS = 90.09 / 0.00% CFR`). Explicit `--pseudo-rkl-ref-ckpt /content/init_iter26.pt` pinned to `iter27_s2 6k` so no resume/hot-swap ever re-anchors KL-Lock!
- **Platform:** Google Colab `H100 -> A100` ONLY (`iter29-slot1`, zero L4 fallback; `341.25 CU` available; auto-stops cleanly in `finally` at `4000/4000` -> `0.00 CU/hr`, `~3.5–3.8h` = `~35 CU`).
- **HF Checkpoint Prefix:** `checkpoints/iter29_s2/` (`milestones/step_001500_ema.pt`, `step_002500_ema.pt`, `step_004000_ema.pt` + 5-min rolling `latest/`).

---

## 1. Key Upgrades Over `iter28_s2` (`NS 54.62` / `HW11v_photo 0.5139`) & `iter27_s2` (`NS 59.88`)

1. **`56,665`-Row Certified Manifest (`datasets/iter29_delta_shards/uni_fullpage_iter29_colab.jsonl`):**
   - `100%` `bekern_version="full"`, `0` GT violations, **`726` rows stamped `mask_expressive_ce=True`** (`8a03879` exact zero-grad masking on dyn/hairpin/slur), `23,813` certified `EXP-D25..D30` + `2,604` restored rare-tail `hwsim_v01019_5k_*` + `486` `real_hw_gold` + `1,508` `real_hw_pseudo` (`20c_21c` era gate cleared!) + `408` `pre_engraved` + `1,106` `neg_control`.
2. **`--stratified-preset v13_iter29` (`a409d66`) + `--max-image-repeats 5`:**
   - Rebalanced 10-bucket mix protecting `legacy_printed` (`21%`) + `orchestral_8plus` (`5%`, 100% pure printed!) + `printed_tails_perc_tab` (`3%`, perc+tab+cutaway!) + `non_musescore_engraved` (`11%`) + `pre_engraved` (`4%`) + `real_hw_archival` (`7%`) + `real_hw_pseudo` (`3%`) + `synth_hw_3plus` (`26%`) + `synth_hw_1_2` (`13%`) + `neg_control` (`7%`).
3. **WSD-Cooled Warm-Start Stabilization (`4,000` Steps):**
   - Lower warm-start LR (**`muon-lr=7.5e-5`, `lr=5.0e-5`**, `warmup-steps=200`, `wsd-decay-frac=0.20`, `min-lr-ratio=0.10`) to prevent destroying `iter27_s2 6k`'s sharp WSD calibration on `20c_21c` and `ALS`.
   - **Pinned KL-Lock Anchor:** `--pseudo-rkl-ref-ckpt /content/init_iter26.pt` (`weight=0.25`, `temp=1.0`).
4. **Round-2 + Tier-2 Training Upgrades (`6222121` + `a409d66` + `8a03879`):**
   - `--logit-z-loss-weight 1e-4` (PaLM/ST-MoE logit z-loss)
   - `--pos2d-lr-scale 0.25`
   - `--mtp-loss-weight 0.05`
   - `--mixstyle-prob 0.25`
   - Core proven loss weights: `struct 3.0`, `state 2.5`, `expr 1.5`, `sys_y 0.25` (with `min_gap` guard), `sys_count 0.25`, `text-aux 0.75`, `pseudo-struct-rkl 0.25`, `saliency 0.10`, `real-substrate-prob 0.40`, `tok-dropout 0.12`, `label-smoothing 0`, `bd3=0`, `hog=0`, `staff-seg=0`, `cass=0`, `visual-gated-xattn=false`.

---

## 2. Mandatory Gates & Promotion Target

- **Pre-Launch 20-Step Perf Gate:** Automatic via `colab_remote_iter26.py` (`VRAM < 36 GB`, `0` eval leakage, verify `mask_expressive_ce` active, `non_musescore_engraved > 0`, `printed_tails_perc_tab > 0`, `orchestral_8plus` 100% printed, finite `logit_z_loss` & `mtp_loss`).
- **Post-Run Eval (STRICT — v0.2 retired):** **OMR-NorthStar v0.3 (`261p`, `24/24 NC PASS`) + `suite31_hw` (`90p`, `HW14` + `HW11_valid`)** on Local RTX 4080 SUPER (`Agent 2`).
- **Promotion Target:** Beat `iter27_s2 6k` (`NS v0.3 = 59.88`, `CFR_max = 15.79%`, `ALS = 90.09`, `HWM = 46.46 / 15.0%`) while preserving `iter28_s2`'s HW breakthroughs (`HW11v_clean > 0.60`, `HW11v_photo > 0.51`, `delta_engraver < +29`) with `24/24 NC PASS`!
