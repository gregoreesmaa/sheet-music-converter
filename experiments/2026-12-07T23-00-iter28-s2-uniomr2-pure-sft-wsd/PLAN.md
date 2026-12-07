# PLAN — `2026-12-07T23-00-iter28-s2-uniomr2-pure-sft-wsd` (`iter28_s2`)

- **Status:** `PRE-STAGED (LAUNCHING ON COLAB A100/H100 IMMEDIATELY WHEN iter28_delta_shards LAND AT ~22:45 LOCAL — TARGET < 23:30 LOCAL!)`
- **Architecture:** `UniOMR-v2` (`iter15_pro200m` + `PatchMerger1x2` + `InkTokenRouterV2` + `SysYHead` with `a26a9e4+` real visual system-Y centroids).
- **Warm-Start Base:** `checkpoints/iter27_s2/milestones/step_006000_ema.pt` (Current `#1` ALL-TIME CHAMPION: **`NS v0.3 = 59.88`**, `24/24 NC PASS`, `90/90 = 100.0% DecOK` on `suite31_hw`, `HWM Q = 46.46 / 15.0% CFR`, `ALS = 90.09 / 0.00% CFR`).
- **Platform:** Google Colab `H100 -> A100` ONLY (`iter28-slot1`, zero L4 fallback; `407.77 CU` available).
- **HF Checkpoint Prefix:** `checkpoints/iter28_s2/` (`milestones/step_002000_ema.pt`, `milestones/step_004000_ema.pt`, `milestones/step_006000_ema.pt` + 5-min rolling `latest/`).

---

## 1. Recipe & Key Upgrades over `iter27_s2` (`NS 59.88`)

1. **Pure SFT + WSD Cooldown (`train_uni_v2.py`):** Confirmed by `EXP-L6c` (`DISCARD`, `58.11`) and `EXP-L5d` (`200: 57.79`) that WSD-cooled Pure SFT on `pro200m` dominates post-WSD RLVR at `NS ~60`.
2. **`--stratified-preset v12_iter28`:** 100% exact-GT 8-bucket Iter 28 mix (`8% real_hw_archival`, `5% pre_engraved`, `13% non_musescore_engraved` [targeting `delta_engraver=+33.06`], `17% legacy_printed`, `5% orchestral_8plus`, `29% synth_hw_3plus`, `16% synth_hw_1_2`, `7% neg_control`), `max-image-repeats=7`.
3. **Iter 28 Delta Shards (`datasets/iter28_delta_shards/`):** Adds certified zero-bug `EXP-D25` (`5,507` rows, `550` `tablet_stylus`, `355` `T6_orch 8-16st`), `EXP-D26`, `Wave-LilyPond-PDMX-1` (`1,100p` non-MuseScore engraved), and new `20c–21c` GPU Symbolic `real_hw_gold` (`nifc_partbooks` + `polona_rism` + `sbb_cached`).
4. **`a26a9e4+` Real Visual `SysYHead` Centroids:** Replaces uniform-grid `SysYHead` supervision with real visual horizontal-projection centroids from the score image.
5. **Exact Hyperparameters (matching `iter27_s2` winner):**
   - `6,000` steps, `muon-lr=1.5e-4`, `lr=1.0e-4`, `warmup-steps=300`, `wsd-decay-frac=0.30`, `min-lr-ratio=0.05`
   - `struct-token-loss-weight=3.0`, `state-token-loss-weight=2.5`, `expr-token-loss-weight=1.5`, `sys-y-loss-weight=0.25`, `sys-count-loss-weight=0.25`, `text-aux-loss-weight=0.75`, `pseudo-struct-rkl-weight=0.25`, `saliency-loss-weight=0.10`, `real-substrate-prob=0.40`, `tok-dropout=0.12`, `mtp=0`, `bd3=0`, `hog=0`, `staff-seg=0`, `cass=0`, `mixstyle=0`, `label-smoothing=0`, `visual-gated-xattn=false` (explicitly excluded!).

---

## 2. Mandatory Gates & Promotion Target

- **Pre-Launch 20-Step Perf Gate:** Automatic via `colab_remote_iter26.py` (`GPU util >= 85%`, `VRAM < 36 GB`, `0` eval leakage, finite losses).
- **Post-Run Eval (STRICT — v0.2 retired):** **OMR-NorthStar v0.3 (`261p`, `24/24 NC PASS`) + `suite31_hw` (`90p`, `HW14` + `HW11_valid`)** on Local RTX 4080 SUPER (`Agent 2`).
- **Target:** Push past **`62–65+ NS`** (`+2–5 NS` over `iter27_s2 6k` `59.88`) and **`HW11_valid_clean > 0.60` / `HW11_valid_photo > 0.52`** while keeping `24/24 NC PASS` and `100%` Rust!
