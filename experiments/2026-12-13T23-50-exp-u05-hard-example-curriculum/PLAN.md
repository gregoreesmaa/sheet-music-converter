# Experiment Plan: `EXP-U05b` Hard-Example Curriculum (`2026-12-13T23-50-exp-u05-hard-example-curriculum`)

- **Experiment ID:** `2026-12-13T23-50-exp-u05-hard-example-curriculum` (Idea 16 — Phase-2 Hard-Example Curriculum; distinct from historical `2026-12-04T09-00-exp-u05-mplm-and-reverse-kl-lock` Reverse-KL Lock)
- **Status:** `PLANNED` (Queued after `iter30_s2` / `iter31` milestone; `depends_on: ["2026-12-13T12-58-uniomr-144m-v3-sft-kd-4080s"]`)
- **Baseline Repo SHA:** `73a5e5f` (`sheet-music-converter`, `master`)
- **Sole Canonical Benchmark:** `OMR-NorthStar v0.3` (`261p`, `24/24` NC, `--no-strict-validate` on `dev-v1`) — `suite31_hw` is DEPRECATED.

---

## 1. Hypothesis & Code-Review Diagnosis (`train_uni_v2.py` + `uni_omr_v2.py`)

### What We Are Testing (Single Variable)
Phase-2 **Hard-Example Curriculum** combining:
1. **`P98`-capped EMA unsmoothed-NLL sample weighting** `w_i ∈ [0.3, 3.0]` (normalized **within-bucket** and across the `ga=8` gradient-accumulation window so effective LR and inter-bucket ratios stay invariant).
2. **Bounded focal token NLL** with `gamma = 0.75, floor = 0.25`:
   $$m_t = 0.25 + 0.75 \cdot (1 - p_t)^{0.75}$$
   applied to active-class CE tokens (preserving a `25%` gradient floor on easy tokens so calibration does not collapse).

### Code-Review Findings & Interaction with Idea 10 (`v14_iter30` Cyclic Deck)
Auditing `tmp-train/mvd/train_uni_v2.py` (`forward_and_loss_v2`, `ArchivalStratifiedFullPageSampler`) and `tmp-train/mvd/uni_omr_v2.py` (`UniOMRv2Net.compute_loss`, `_active_class_label_smoothed_ce`) identified **four mandatory guardrails** before combining Idea 16 with Idea 10 (`v14_iter30` cyclic deck):
1. **Noisy Pseudo-Label Amplification Risk:** `real_hw_pseudo` (`3%` in `v13_iter29`) and low-trust/soft-M-PLM rows (`sw_out is not None` or `trust_masks < 0.95`) have intrinsically higher unsmoothed NLL due to transcription noise, not informative difficulty. Unfiltered NLL up-weighting + focal boost would amplify label noise up to `3×` and fight `EXP-U05` Reverse-KL Lock (`--pseudo-struct-rkl-weight`).
2. **Negative-Control (`24/24` NC) Erosion Risk:** `neg_control` (`7%`) rows have 2–3 token targets (`<bos> <schema:*> <eos>`) with near-zero NLL once learned. Down-weighting them to `w = 0.3` risks eroding the `0.0%` NMHR lock.
3. **Cross-Bucket `ALS`/`CDR` Calibration Drift Risk:** Global (cross-bucket) NLL weighting would systematically down-weight clean `ALS`/`CDR` printed rows (`w -> 0.3`) and up-weight `HWM`/`synth_hw_3plus` (`w -> 3.0`), overriding Idea 10's `v14_iter30` cyclic deck ratios by up to `10×` and destabilizing `ALS` (`89.17 / 0.00% CFR`) and `CDR` (`78.75 / 15.79% CFR`) calibration.
4. **`bs=1, ga=8` Microbatch Reduction & Active-Class Masking:** On Local RTX 4080 SUPER (`bs=1, ga=8`), `compute_loss` reduces CE to a scalar per microbatch and uses `_active_class_label_smoothed_ce` for `layer_masks`/`mask_expressive_ce`/`v1_mask_btv`. Unsmoothed per-sample NLL must be extracted from active-class `-log p_t` (with `label_smoothing=0.0`), and `w_i` must be normalized by the running EMA `E[w]` so Muon+AdamW step scale stays `≈ 1.0`.

### Mandatory Noise-Exclusion & Calibration Guards (Required Before Launch)
Before launching the A/B arms, wire these exact opt-in guards into `train_uni_v2.py` + `uni_omr_v2.py` (with CPU unit tests):
- **Hard Exclusion Mask (`w_i = 1.0`, `focal_gamma = 0.0`):**
  - Any row matching `_is_pseudo_domain(dom)` or `_is_pseudo_hw_row(img_path, dom)` (`real_hw_pseudo`, `rism_pseudo`, `pseudo_hw`, `pseudolabel`).
  - Any row matching `_is_neg_control_row(img_path, dom)` (`neg_control` — never down-weighted below `1.0`!).
  - Any row with `soft_token_weights` (`sw_out is not None`), `trust_masks` mean `< 0.95`, or manifest `verified == False` / `unverified` / `pseudo` tags.
- **Within-Bucket EMA Normalization (`--hard-example-within-bucket`):** Maintain per-bucket EMA of unsmoothed NLL and `P98` cap (ring buffer `N=512` per bucket; warmup `100` steps at `w = 1.0`), computing `w_i = clip(min(nll_i, p98_b) / max(ema_nll_b, 1e-4), 0.3, 3.0)` so hard pages are emphasized *within* each `v14_iter30` bucket without distorting inter-bucket quotas.
- **WSD Cooldown Calibration Anneal (`--hard-example-cooldown-anneal`):** Linearly anneal `focal_gamma -> 0.0` and `w_i -> 1.0` over the final `20%` of steps (steps `800..1000` in the 1k A/B; WSD decay phase in flagship runs) so final probabilities are calibrated under standard CE.
- **Strict Parity Guard:** With `--hard-example-curriculum` omitted (default `False`), loss is 100% bit-identical to baseline `train_uni_v2.py`.

---

## 2. Platform Chosen & Rationale

- **Platform:** Local **RTX 4080 SUPER (`16 GB` WDDM, BF16 native, `$0.00 / 0.00` Dec 2026 Colab CU)** — strictly compliant with the Calendar Compute Rule (`0.00` Colab CU in Dec 2026).
- **Estimated Wall-Clock & Cost:** At measured `2.323 s/step` (`bs=1, ga=8`, `5.44 GiB` peak VRAM), `1,000` steps = **`~39 min` per arm** (`~78 min` total for matched Control + Treatment) + `~18 min` per `OMR-NorthStar v0.3` eval = **`~1.9 h` total, `$0.00 / 0.00 CU`**.
- **Short-Proxy EMA Rule:** Per `running-an-experiment/SKILL.md` §4, use `--gpu-ema-decay 0.99 --gpu-ema-every 1` (`0.99^1000 = 4.3e-5`) and compare **both** RAW and EMA checkpoints if any anomaly appears.

---

## 3. Identifiers for Follow-Up Queries

- **Local Control Out Dir:** `D:\tmp\exp-u05-hard-curr-ctrl-1k`
- **Local Treatment Out Dir:** `D:\tmp\exp-u05-hard-curr-treat-1k`
- **Local Eval Out Dirs:**
  - `D:\tmp\northstar-eval-runs-v0.3\exp_u05_hard_curr_ctrl_1k_ema\`
  - `D:\tmp\northstar-eval-runs-v0.3\exp_u05_hard_curr_treat_1k_ema\`
- **Local Logs:** `D:\tmp\exp-u05-hard-curr-ctrl-1k\train.log`, `D:\tmp\exp-u05-hard-curr-treat-1k\train.log`
- **HF Paths (on PROMOTE only):** `gregoreesmaa/sheet-music-converter-omr`: `evals/exp_u05_hard_curr_{ctrl,treat}_1k_ns_v03.json`
- **Live Task IDs:** *(record on launch)*

---

## 4. Required Training & Eval Data

- **Training Manifest:** `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`58,352` rows, `21,332` works, `277` composers — certified `audit_hw_variance.py --strict --v5-10d` `EXIT 0`, permissive commercial allowlist only, `0` `CC-BY-NC`, `0` eval leakage).
- **Warm-Start Checkpoint (`--init-from`):** Latest converged `iter30_s2` (or `iter31`) milestone on disk (e.g., `D:\tmp\uniomr-144m-v3-run1\milestones\step_006000_ema.pt` — post-teacher-drop Gear-2 SFT weights so Phase-2 curriculum is tested cleanly without KD teacher confounding).
- **Eval Pack:** `D:\tmp\northstar-eval-pack-v0.3\manifest.json` (`261` pages + `24` negative controls).

---

## 5. Exact 1k-Step Matched A/B Launch Commands (PowerShell, Zero Secrets)

> Replace `$INIT_CKPT` with the exact converged `iter30_s2` / `iter31` EMA milestone (e.g., `D:\tmp\uniomr-144m-v3-run1\milestones\step_006000_ema.pt`). Both arms share identical seed (`42`), data order (`--stratified-preset v14_iter30` once landed, else `v13_iter29`), schedule, and hyperparameters — **the ONLY variable is the hard-example curriculum + bounded focal loss**.

### Arm A — Control (`1,000` steps, Standard CE)
```powershell
$env:TMP="D:\tmp"; $env:TEMP="D:\tmp"
$INIT_CKPT="D:\tmp\uniomr-144m-v3-run1\milestones\step_006000_ema.pt"
.\.venv\Scripts\python.exe -u tmp-train\mvd\train_uni_v2.py `
  --preset v3_rebalanced_140m `
  --bekern-full `
  --init-from $INIT_CKPT `
  --fullpage-manifest D:\tmp\uni_fullpage_v3_140m_v5.jsonl `
  --curriculum fullpage `
  --stratified-preset v14_iter30 `
  --max-image-repeats 4 `
  --fullpage-max-dim 1280 `
  --max-mem-tokens 4096 `
  --batch-size 1 `
  --grad-accum 8 `
  --steps 1000 `
  --optimizer muon `
  --lr 1.5e-4 `
  --lr-schedule wsd `
  --warmup-steps 50 `
  --wsd-decay-frac 0.20 `
  --min-lr-ratio 0.10 `
  --mixstyle-prob 0.0 `
  --grad-checkpoint `
  --no-cudnn `
  --gpu-ema-decay 0.99 `
  --gpu-ema-every 1 `
  --save-every-minutes 5.0 `
  --eval-every 500 `
  --seed 42 `
  --out-dir D:\tmp\exp-u05-hard-curr-ctrl-1k
```

### Arm B — Treatment (`1,000` steps, `P98`-Capped Within-Bucket EMA NLL `w ∈ [0.3, 3.0]` + Bounded Focal `gamma=0.75, floor=0.25` + Noise-Exclusion Guards)
```powershell
$env:TMP="D:\tmp"; $env:TEMP="D:\tmp"
$INIT_CKPT="D:\tmp\uniomr-144m-v3-run1\milestones\step_006000_ema.pt"
.\.venv\Scripts\python.exe -u tmp-train\mvd\train_uni_v2.py `
  --preset v3_rebalanced_140m `
  --bekern-full `
  --init-from $INIT_CKPT `
  --fullpage-manifest D:\tmp\uni_fullpage_v3_140m_v5.jsonl `
  --curriculum fullpage `
  --stratified-preset v14_iter30 `
  --max-image-repeats 4 `
  --fullpage-max-dim 1280 `
  --max-mem-tokens 4096 `
  --batch-size 1 `
  --grad-accum 8 `
  --steps 1000 `
  --optimizer muon `
  --lr 1.5e-4 `
  --lr-schedule wsd `
  --warmup-steps 50 `
  --wsd-decay-frac 0.20 `
  --min-lr-ratio 0.10 `
  --mixstyle-prob 0.0 `
  --grad-checkpoint `
  --no-cudnn `
  --gpu-ema-decay 0.99 `
  --gpu-ema-every 1 `
  --save-every-minutes 5.0 `
  --eval-every 500 `
  --seed 42 `
  --hard-example-curriculum `
  --hard-example-p98-cap `
  --hard-example-w-min 0.3 `
  --hard-example-w-max 3.0 `
  --hard-example-within-bucket `
  --hard-example-warmup-steps 100 `
  --hard-example-exclude-pseudo-nc `
  --hard-example-cooldown-anneal `
  --focal-gamma 0.75 `
  --focal-floor 0.25 `
  --out-dir D:\tmp\exp-u05-hard-curr-treat-1k
```

### Canonical `OMR-NorthStar v0.3` Evaluation Commands (Both Arms)
```powershell
foreach ($arm in @("ctrl", "treat")) {
  .\.venv\Scripts\python.exe -u tmp-train\mvd\eval_uni_northstar_infer.py `
    --ckpt "D:\tmp\exp-u05-hard-curr-$arm-1k\uni_omr_v2_ema_latest.pt" `
    --pack-dir D:\tmp\northstar-eval-pack-v0.3 `
    --out-dir "D:\tmp\northstar-eval-runs-v0.3\exp_u05_hard_curr_${arm}_1k_ema" `
    --gated-no-dewarp `
    --no-strict-validate
}
```

---

## 6. 5-Minute Checkpointing & Resume Plan

- Both arms run `--save-every-minutes 5.0` (atomic `.tmp -> os.replace` for `uni_omr_v2_latest.pt` and `uni_omr_v2_ema_latest.pt`).
- Treatment also serializes per-bucket EMA NLL & `P98` ring-buffer state inside the checkpoint dict (`hard_example_state`) so `--resume` is bit-continuous.
- **Resume command (if interrupted):** re-run the exact arm command above with `--resume D:\tmp\exp-u05-hard-curr-<arm>-1k\uni_omr_v2_latest.pt` (omitting `--init-from`).
- **Early Health Check (Minute 3–5):** Verify `nonfinite_skips == 0`, `VRAM <= 13.5 GiB`, `mean(w_i) ∈ [0.90, 1.10]`, `pseudo/neg_control` rows log `w == 1.000` & `focal_active == False`, and `step_time` overhead `<= +5%` vs Control.

---

## 7. Pass/Fail Gates & Decision Tree (`OMR-NorthStar v0.3`, `261p`, `24/24` NC)

All comparisons are Treatment (`exp_u05_hard_curr_treat_1k_ema`) vs matched Control (`exp_u05_hard_curr_ctrl_1k_ema`) on `OMR-NorthStar v0.3` with `rust_pages == 261`, `0` trunc, `0` py-fallback:

| Gate | Metric | Pass Requirement | Rationale |
|---|---|---|---|
| **G1 (Headline)** | `NS v0.3` | `>= Control + 0.50` | Clear net gain beyond 1-seed noise |
| **G2 (Hard Tail)** | `HWM Q` or `CFR_max` | `HWM Q >= Control + 0.75` **OR** `CFR_max <= Control - 1.50 pp` | Proves hard-example focus helps the tail |
| **G3 (Calibration Lock)** | `ALS Q` & `CDR Q` | `ALS >= Control - 0.30` **AND** `CDR >= Control - 0.50` | Zero clean-printed calibration regression |
| **G4 (Safety Lock)** | `NC PASS` & `NUPR` | `24/24 NC PASS (0.0% NMHR)` **AND** `NUPR <= Control + 0.50 pp` | Zero false-positive or structural drift |
| **G5 (Stability/Speed)** | `nonfinite_skips` & `step_time` | `0` NaNs, `step_time <= 1.05× Control` | Clean Muon+AdamW stability on 4080S |

### Decision Tree
- **`PROMOTE` (All G1–G5 PASS):** Wire Phase-2 Hard-Example Curriculum + bounded focal (`gamma=0.75, floor=0.25`, with noise-exclusion & cooldown anneal) into `iter32` flagship SFT (post-teacher-drop Gear-2).
- **`ITERATE` (G2 PASS on `HWM`/`CFR_max`, but G3 fails on `ALS`/`CDR`):** Spawn a 1k follow-up ablating `focal_gamma = 0.0` (sample-weighting-only, isolating focal miscalibration from within-bucket `P98` NLL weighting) or tightening `w ∈ [0.5, 2.0]`.
- **`DISCARD` (G1 fails `< +0.50 NS`, G2 fails, or G4 `NC < 24/24`):** Drop cleanly, keep standard active-class CE + `v14_iter30` cyclic deck as canonical Phase-2 SFT, and log findings in `OUTCOME.md`.
