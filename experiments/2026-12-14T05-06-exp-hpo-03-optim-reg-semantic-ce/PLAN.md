# Experiment Plan: `EXP-HPO-03` — Optimizer, Schedule, Regularization, Semantic-CE & Secondary-KD Training HPO (`train_uni_v2.py`)

- **Experiment ID:** `EXP-HPO-03` (`2026-12-14T05-06-exp-hpo-03-optim-reg-semantic-ce`)
- **Status:** `PLANNED` (queued post-`iter31` & post-`EXP-HPO-02` Track A/B; strictly `0.00` Dec Colab CU)
- **Date:** `2026-12-14`
- **Code Commit:** `sheet-music-converter@c386243`
- **Platform & Budget:** **Local RTX 4080 SUPER (`16 GB` WDDM, BF16, `--no-cudnn`, `VRAM <= 13.8 GiB`)** for `144M` Muon screening + **Kaggle `2×T4` FP16 (`30h/wk` free tier)** for quarantined 1,100-page validation scoring. **`$0.00 / 0.00` Dec Colab CU** (preserves all `301.79 CU` untouched until `2027-01-01`).
- **Base Checkpoint:** `iter31` pre-cooldown EMA (`D:\tmp\uniomr-144m-iter31\pre_cooldown_step13600.pt`) + Teacher `D:\tmp\iter29-milestones\step_004000_ema.pt`
- **Dataset:** `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`58,352` rows, `VARIANCE.md v5` certified `EXIT 0`, `v14_iter30` 11-bucket deck)
- **Hugging Face Paths (`gregoreesmaa/sheet-music-converter-omr`):** `runs/2026-12-14T05-06-exp-hpo-03.json`, `checkpoints/2026-12-14T05-06-exp-hpo-03/`, `evals/2026-12-14T05-06-exp-hpo-03_summary.json`
- **Local Output Dir:** `D:\tmp\exp-hpo-03\`

---

## 1. Hypothesis & Motivation

`EXP-HPO-02` covers `muon_lr`, `kd_alpha × kd_rel_adv_margin`, `router_bg_percentile`, and DoReMi bucket weights. Our completeness audit of `tmp-train/mvd/train_uni_v2.py` identified **four remaining high-leverage non-differentiable training hyperparameter clusters** still sitting at legacy `85M` / `iter27` defaults:
1. **Track A — Optimizer & Gradient Stability (`train_uni_v2.py:9727-9765`):** `muon_weight_decay` (`0.03`), `weight_decay` (`0.01`), `adamw_beta2` (`0.98`), `pos2d_lr_scale` (`1.0`), `grad_clip` (`2.0`), `muon_grad_clip` (`1.0`). Under `144M` Muon (`match_rms_adamw`), suboptimal `muon_weight_decay` or `muon_grad_clip` causes slow weight-norm drift or clipped updates on dense orchestral microbatches.
2. **Track B — WSD Cooldown & GPU-EMA Dynamics (`train_uni_v2.py:9770-9780, 9932-9951`):** `gpu_ema_decay` (`0.997`), `gpu_ema_cooldown_decay` (`0.99`), `wsd_decay_frac` (`0.15` / `0.25`), `wsd_decay_shape` (`1-sqrt` vs `cosine` vs `linear`), `min_lr_ratio` (`0.05`). Cooldown shape and EMA decay directly govern final checkpoint sharpness and `HWM`/`CDR` generalization.
3. **Track C — Regularization & Data-Augmentation Strength (`train_uni_v2.py:9523-9526, 9592, 9866, 10070`):** `dropout` (`0.1`), `tok_dropout` (`0.0` / `0.05`), `rope_jitter` (`0.08`), `reg_cooldown_decay` (`False` vs `True`), `label_smoothing` (`0.0`), `adaptive_k_train_jitter` (`(0.85, 1.25)`), `aug_prob` (`0.65`). On `58,352` diverse `VARIANCE.md v5` pages, turning off regularization during WSD cooldown (`--reg-cooldown-decay`) or tuning `tok_dropout`/`rope_jitter` can recover fine-grained expressive accuracy (`S_expr`, `S_rhythm`) without hurting OOD `HWM`.
4. **Track D — Metric-Aligned Semantic CE Multipliers, `logit_z`, & Secondary KD Knobs (`train_uni_v2.py:9624-9655, 9867-9885`):** `struct_token_loss_weight` (`3.0`), `state_token_loss_weight` (`2.5`), `expr_token_loss_weight` (`1.5`), `logit_z_loss_weight` (`1e-4`), `text_mode_gate_pos_weight` (`32.0`), plus secondary KD knobs not swept in `EXP-HPO-02` (`kd_temp = 2.0`, `kd_hw_scale = 1.0`, `kd_stop_frac = 1.0`). Because `struct/state/expr` multipliers encode downstream `OMR-NorthStar` metric priority (intentionally excluded from `EXP-DIFF-01` homoscedastic weighting), they must be tuned via outer-loop HPO on the quarantined validation split.

---

## 2. Staged Coordinate + Factorial Screening Grid

To keep total local 4080S compute compact (`~11 h` total across all 4 tracks, `$0.00 / 0.00` CU), run **1D / 2D coordinate screening** (`800`-step matched proxies with `--gpu-ema-decay 0.99 --gpu-ema-every 1`, comparing both RAW and EMA on the quarantined `1,100`-page 11-bucket validation split — NEVER tuning on `OMR-NorthStar v0.3`), followed by a single `4,000`-step joint confirmation run:

| Track | Knobs & Screening Grid | Arms × Steps | 4080S Time |
|---|---|---|---|
| **Track A (Optim)** | `muon_weight_decay ∈ {0.01, 0.03, 0.06}`; `adamw_beta2 ∈ {0.95, 0.98, 0.99}`; `pos2d_lr_scale ∈ {0.5, 1.0, 2.0}`; `(grad_clip, muon_grad_clip) ∈ {(1.0, 0.5), (2.0, 1.0), (2.0, 2.0)}` | `8 × 800` | `~3.2 h` |
| **Track B (Sched/EMA)** | Cooldown-only from `pre_cooldown_step13600.pt`: `wsd_decay_shape ∈ {1-sqrt, cosine, linear}` × `wsd_decay_frac ∈ {0.10, 0.15, 0.25}` (5-point axial) + `gpu_ema_cooldown_decay ∈ {0.98, 0.99, 0.995}` + `min_lr_ratio ∈ {0.01, 0.05}` | `7 × 1,000` (cooldown replay) | `~3.5 h` |
| **Track C (Reg/Aug)** | `dropout ∈ {0.05, 0.10}`; `tok_dropout ∈ {0.0, 0.03, 0.05}`; `rope_jitter ∈ {0.04, 0.08, 0.12}`; `reg_cooldown_decay ∈ {False, True}`; `label_smoothing ∈ {0.0, 0.02}`; `aug_prob ∈ {0.55, 0.65, 0.75}` | `8 × 800` | `~3.2 h` |
| **Track D (CE/KD)** | `(struct, state, expr) ∈ {(2.0, 1.5, 1.0), (3.0, 2.5, 1.5), (4.0, 3.0, 2.0)}`; `logit_z ∈ {0.0, 1e-4, 5e-4}`; `text_mode_gate_pos_weight ∈ {16.0, 32.0, 48.0}`; `kd_temp ∈ {1.5, 2.0, 3.0}`; `kd_hw_scale ∈ {1.0, 1.5, 2.0}`; `kd_stop_frac ∈ {0.75, 1.0}` | `8 × 800` | `~3.2 h` |

*(Note: Tracks A–D can be run incrementally across separate overnight local 4080S windows; Track B runs directly as a fast cooldown replay from `iter31`'s saved `pre_cooldown_step13600.pt` without re-running the 13.6k plateau!)*

---

## 3. Exact Representative Commands & 5-Minute Checkpointing Plan

### Representative Screening Arm (Local RTX 4080 SUPER)
```powershell
.\.venv\Scripts\python.exe -u tmp-train\mvd\train_uni_v2.py `
  --preset v3_rebalanced_140m `
  --bekern-full `
  --init-from D:\tmp\uniomr-144m-iter31\pre_cooldown_step13600.pt `
  --teacher-ckpt D:\tmp\iter29-milestones\step_004000_ema.pt `
  --kd-alpha 0.20 --kd-prob 0.25 --kd-rel-adv-margin 0.0 `
  --kd-temp <1.5|2.0|3.0> --kd-hw-scale <1.0|1.5|2.0> --kd-stop-frac <0.75|1.0> `
  --curriculum fullpage `
  --fullpage-manifest D:\tmp\uni_fullpage_v3_140m_v5.jsonl `
  --stratified-preset v14_iter30 `
  --optimizer muon --lr 3e-4 --muon-lr 3e-4 `
  --muon-weight-decay <0.01|0.03|0.06> --weight-decay 0.01 --no-decay-1d `
  --adamw-beta2 <0.95|0.98|0.99> --pos2d-lr-scale <0.5|1.0|2.0> `
  --grad-clip <1.0|2.0> --muon-grad-clip <0.5|1.0|2.0> `
  --lr-schedule wsd --warmup-steps 100 --wsd-decay-frac <0.10|0.15|0.25> --wsd-decay-shape <1-sqrt|cosine|linear> `
  --dropout <0.05|0.10> --tok-dropout <0.0|0.03|0.05> --rope-jitter <0.04|0.08|0.12> `
  --struct-token-loss-weight <2.0|3.0|4.0> --state-token-loss-weight <1.5|2.5|3.5> --expr-token-loss-weight <1.0|1.5|2.0> `
  --logit-z-loss-weight <0.0|1e-4|5e-4> --aug-prob <0.55|0.65|0.75> `
  --steps 800 --batch-size 1 --dynamic-bs-max 2 --grad-accum 8 `
  --gpu-ema-decay 0.99 --gpu-ema-every 1 `
  --no-cudnn --grad-checkpoint --max-mem-tokens 6144 --adaptive-k-train `
  --fullpage-max-dim 1280 --mixstyle-prob 0.0 `
  --save-every-minutes 5.0 --log-every 25 --seed 42 `
  --out-dir D:\tmp\exp-hpo-03\<track_arm>
```
- **Resume:** Replace `--init-from ...` with `--resume D:\tmp\exp-hpo-03\<track_arm>\uni_omr_v2_latest.pt`.
- **Quarantined Val Scoring (Kaggle `2×T4` FP16):** Score every arm's RAW and EMA checkpoint on the `1,100`-page quarantined 11-bucket val set (`0` overlap with `OMR-NorthStar v0.3`) and push per-arm JSON to HF `evals/2026-12-14T05-06-exp-hpo-03/`.

---

## 4. Abort & Promotion Gates (`OMR-NorthStar v0.3`, `261p`, `24/24` NC)

### Screening Abort Rules
- **Hard Abort:** `nonfinite_skips > 0`, `W_rms_ratio > 1.15×`, `VRAM > 13.8 GiB`, or `logit_z` removal (`0.0`) causing max-logit drift `> 40.0` (BF16 instability risk).
- Only knobs that improve quarantined `1,100`-page val CE by `>= 0.008` (with zero bucket regression `> 0.015`) advance to the joint `4,000`-step confirmation run.

### Final Promotion Gate (Joint Winner vs. `iter31` Defaults)
Evaluate the `4,000`-step joint winner EMA vs. matched `iter31`-default control on **`OMR-NorthStar v0.3` (`261p`, `24/24` NC, `--no-strict-validate`)**:
- **PROMOTE (into `iter32` flagship recipe):**
  1. `OMR-NorthStar v0.3` **`>= +0.50 NS`** over matched control, with no category (`CDR`/`RWP`/`ALS`/`HWM`) dropping `> 0.25`.
  2. `24/24` NC PASS (`0.0%` NMHR), `rust_pages == n_pages`, `0` new truncations/`no_eos`.
- **SPLIT-PROMOTE:** If Track B (cooldown shape/EMA) wins cleanly on `pre_cooldown_step13600.pt` independently, promote Track B immediately to `iter31` cooldown re-export even before `iter32` starts.
- **DISCARD:** Any track that fails to beat baseline on the quarantined val split or regresses `NS v0.3`.

---

## 5. Expected Wall-Clock & Compute Budget

- **Screening (Tracks A–D, staged overnight):** `~13.1 h` total Local RTX 4080 SUPER (or `~3.2 h` per individual track).
- **Final `4,000`-step Joint Confirmation + `2 ×` NorthStar v0.3 Evals:** `~5.0 h` Local RTX 4080 SUPER.
- **Cloud / Colab CU Cost:** **`$0.00 / 0.00 CU`** (100% Local RTX 4080 SUPER + Kaggle free tier; preserves all `301.79` Dec Colab CU).
