# Experiment Plan: `EXP-HPO-02` — Targeted Training HPO (`muon_lr`, `kd_alpha × kd_rel_adv_margin`, Router Params) + Outer-Loop DoReMi / EXP3 Bucket-Weight Updates

- **Experiment ID:** `EXP-HPO-02` (`2026-12-14T04-29-exp-hpo-02-training-hpo-and-doremi`)
- **Status:** `PLANNED` (staged multi-track HPO DAG feeding `iter32`; strictly `0.00` Dec Colab CU)
- **Date:** `2026-12-14`
- **Code Commit:** `sheet-music-converter@c386243`
- **Platform & Budget:** **Local RTX 4080 SUPER (`16 GB` WDDM, BF16, `--no-cudnn`, `VRAM <= 13.8 GiB`)** for `144M` Muon sweeps + **Kaggle `2×T4` FP16 (`30h/wk` free tier)** for validation-loss scoring & DoReMi reference-model/bucket-loss evals. **`$0.00 / 0.00` Dec Colab CU** (preserves all `301.79 CU` untouched until `2027-01-01`).
- **Base Checkpoint:** `iter31` pre-cooldown EMA (`D:\tmp\uniomr-144m-iter31\pre_cooldown_step13600.pt`) + Teacher `D:\tmp\iter29-milestones\step_004000_ema.pt`
- **Dataset:** `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`58,352` rows, `VARIANCE.md v5` certified `EXIT 0`, permissive commercial allowlist only, `v14_iter30` 11-bucket cyclic micro-epoch deck)
- **Hugging Face Paths (`gregoreesmaa/sheet-music-converter-omr`):** `runs/2026-12-14T04-29-exp-hpo-02.json`, `checkpoints/2026-12-14T04-29-exp-hpo-02/`, `evals/2026-12-14T04-29-exp-hpo-02_summary.json`
- **Local Output Dir:** `D:\tmp\exp-hpo-02\`

---

## 1. Hypothesis & Motivation

Unlike continuous in-graph scalars (`EXP-DIFF-01..03`), four of the highest-leverage training knobs in `train_uni_v2.py` are **non-differentiable outer-loop hyperparameters** that cannot be learned by backprop inside a single run:
1. **Track A — `muon_lr` (`3e-4 / 4.5e-4 / 6e-4`, linked to `EXP-U01`):** `EXP-U01` (`experiments/2026-12-13T23-50-exp-u01-muon-lr-6e4-ab/PLAN.md`) tests `3e-4` vs `6e-4`; adding the `4.5e-4` (`1.5×`) midpoint brackets the optimal Muon step size under `match_rms_adamw` + `--muon-wd 0.03` without risking `W_rms` blow-up.
2. **Track B — `kd_alpha × kd_rel_adv_margin` (`{0.10, 0.20, 0.30} × {-0.05, 0.0, +0.05}`):** `iter31` uses `iter29_s2_4k` (`HWM Q = 51.60`) as a relative-advantage-gated KD teacher (`--kd-alpha 0.20 --kd-rel-adv-margin 0.0`). Too little KD (`0.10`) under-anchors `T3 HWM`; too much (`0.30`) or negative margin (`-0.05`) can pull back `CDR`/`ALS`/`s_expr_text` where `UniOMR-144M` already outperforms `iter29`.
3. **Track C — Router Non-Differentiable Thresholds (`router_ink_max_weight × router_bg_percentile`, linked to `EXP-U04`):** `EXP-U04` (`experiments/2026-12-13T23-50-exp-u04-router-6144-adaptive-k/PLAN.md`) tests `(0.50, 0.10)` vs `(0.75, 0.15)`. If `EXP-DIFF-02` does not subsume `router_ink_max_weight`, bracket `router_bg_percentile ∈ {0.08, 0.10, 0.15}` (which is a non-differentiable quantile) against `router_ink_max_weight ∈ {0.50, 0.65, 0.75}`.
4. **Track D — Outer-Loop Validation-Loss DoReMi / EXP3 Bucket-Weight Update (`v14_iter30` 11 Buckets):** `STRATIFIED_FULLPAGE_WEIGHTS_V14_ITER30` (`train_uni_v2.py:5680-5692`) statically assigns:
   - `legacy_printed: 0.180`, `non_musescore_engraved: 0.130`, `orchestral_8plus: 0.060`, `printed_tails_perc_tab: 0.040`, `pre_engraved: 0.050`, `real_hw_archival: 0.090`, `real_hw_pseudo: 0.040`, `synth_hw_8plus: 0.060`, `synth_hw_3plus: 0.240`, `synth_hw_1_2: 0.080`, `neg_control: 0.030`.
   Static weights cannot react when `legacy_printed` saturates while `orchestral_8plus`, `printed_tails_perc_tab`, or `real_hw_archival` still show high excess validation loss. An outer-loop **DoReMi / EXP3 multiplicative-weights update** every `4,000` steps (computed on a quarantined per-bucket held-out validation slice, NEVER on `OMR-NorthStar v0.3`) reallocates sampling mass toward high-excess-loss buckets while respecting hard `VARIANCE.md v5` floors/caps (`neg_control` fixed at `0.030`, `real_hw_archival` capped at `<= 0.140` to prevent rep-cap memorization).

---

## 2. Staged Execution Plan (Zero-CU December Schedule)

All 4 tracks run **sequentially by ROI** (never wasting GPU hours on redundant grid cells) using short `1,000`-step matched screening proxies (`--gpu-ema-decay 0.99 --gpu-ema-every 1`, per `running-an-experiment` short-proxy EMA rule) before a `4,000`-step confirmation run:

| Track | Knobs & Grid | Screening Budget (4080S) | Dependency / Link |
|---|---|---|---|
| **Track A** | `muon_lr ∈ {3e-4, 4.5e-4, 6e-4}` (AdamW fixed `3e-4`) | `3 × 500` steps (`~45 min`) | Extends `EXP-U01` |
| **Track B** | `kd_alpha ∈ {0.10, 0.20, 0.30}` × `kd_rel_adv_margin ∈ {-0.05, 0.0, +0.05}` (5-point central-composite design: center `(0.20, 0.0)` + 4 axial arms) | `5 × 1,000` steps (`~2.5 h`) | Uses Track A winner |
| **Track C** | `router_bg_percentile ∈ {0.08, 0.10, 0.15}` × `router_ink_max_weight ∈ {0.50, 0.65, 0.75}` (skipped/reduced to `bg_percentile`-only if `EXP-DIFF-02` promotes learnable `ink_max_weight`) | `3 × 1,000` steps (`~1.5 h`) | Links `EXP-U04` & `EXP-DIFF-02` |
| **Track D** | Outer-loop DoReMi / EXP3 update on `v14_iter30` 11 buckets: $w_b^{(t+1)} \propto w_b^{(t)} \exp(\eta \cdot \max(0, L_{\text{val},b}^{(t)} - L_{\text{ref},b}))$, $\eta = 0.5$, clamped to `VARIANCE.md v5` floors/ceilings, `neg_control = 0.030` fixed | `4,000`-step A/B (`~4.0 h` 4080S) + Kaggle `2×T4` FP16 val-loss eval (`~20 min`) | Uses Track A+B+C winners |

*(Note: Never run full `144M` Muon DDP on Kaggle `2×T4` FP16 — per verified Idea 18 trap. Kaggle `2×T4` is used strictly for FP16 validation-loss / excess-loss scoring across the 11 buckets and `OMR-NorthStar v0.3` shard evals.)*

---

## 3. Exact Commands & 5-Minute Checkpointing Plan

### Track A/B/C Representative 1k-Step Screening Command (Local RTX 4080 SUPER)
```powershell
.\.venv\Scripts\python.exe -u tmp-train\mvd\train_uni_v2.py `
  --preset v3_rebalanced_140m `
  --bekern-full `
  --init-from D:\tmp\uniomr-144m-iter31\pre_cooldown_step13600.pt `
  --teacher-ckpt D:\tmp\iter29-milestones\step_004000_ema.pt `
  --kd-alpha <0.10|0.20|0.30> --kd-prob 0.25 --kd-rel-adv-margin <-0.05|0.0|+0.05> `
  --curriculum fullpage `
  --fullpage-manifest D:\tmp\uni_fullpage_v3_140m_v5.jsonl `
  --stratified-preset v14_iter30 `
  --optimizer muon --lr 3e-4 --muon-lr <3e-4|4.5e-4|6e-4> --muon-wd 0.03 --no-decay-1d `
  --adamw-beta2 0.98 --lr-schedule wsd --warmup-steps 100 --wsd-decay-frac 0.0 `
  --steps 1000 --batch-size 1 --dynamic-bs-max 2 --grad-accum 8 `
  --gpu-ema-decay 0.99 --gpu-ema-every 1 `
  --no-cudnn --grad-checkpoint --max-mem-tokens 6144 --adaptive-k-train `
  --router-ink-max-weight <0.50|0.65|0.75> --router-bg-percentile <0.08|0.10|0.15> `
  --fullpage-max-dim 1280 --mixstyle-prob 0.0 `
  --save-every-minutes 5.0 --log-every 25 --seed 42 `
  --out-dir D:\tmp\exp-hpo-02\<track_arm>
```

### Track D — DoReMi / EXP3 Outer-Loop Protocol
1. Construct a deterministic `1,100`-page quarantined validation set (`100` pages per `v14_iter30` bucket, `0` overlap with training rows and `0` overlap with `OMR-NorthStar v0.3` / `suite31_hw` / `gate20` / `Vault-60`).
2. Compute reference per-bucket CE loss $L_{\text{ref},b}$ using `iter30_s2 12k` EMA (`Kaggle 2×T4` FP16 forward-only, pushing `val_bucket_losses.json` to HF Private Hub).
3. At step `2,000` (midpoint of the `4,000`-step Track D run), score current model per-bucket CE loss $L_{\text{val},b}$, compute excess loss $\Delta_b = \max(0, L_{\text{val},b} - L_{\text{ref},b})$, update bucket weights via EXP3 (`eta = 0.5`), clamp to `VARIANCE.md v5` floors/caps (`real_hw_archival in [0.06, 0.14]`, `neg_control == 0.030`, every active bucket `>= 0.025`), and resume training with `--stratified-weights-json D:\tmp\exp-hpo-02\doremi_w_step2000.json`.
4. **5-Minute Checkpointing & Resume:** All local arms use `--save-every-minutes 5.0` (atomic `.tmp` → `os.replace`); resume with `--resume <out_dir>\uni_omr_v2_latest.pt`. All Kaggle eval scripts auto-resume from HF `evals/2026-12-14T04-29-exp-hpo-02/`.

---

## 4. Screening, Abort & Promotion Gates (`OMR-NorthStar v0.3`, `261p`, `24/24` NC)

### Per-Track Screening & Abort Rules
- **Hard Abort:** `nonfinite_skips > 0`, `W_rms_ratio > 1.15×` (Track A), `train_ink_recall < 98.5%` (Track C), or `VRAM > 13.8 GiB`.
- **Track A/B/C Selection:** Compare BOTH RAW and EMA checkpoints (short-proxy EMA trap check) on tail-200 `ce_loss` + quarantined `1,100`-page bucket val loss (`CDR`/`HWM`/dense slices). Only the single best config per track advances to the combined `4,000`-step Track D confirmation run.

### Final Promotion Gate (Combined Winner vs. `iter31` Defaults)
Evaluate the combined winning `4,000`-step EMA checkpoint against matched `iter31`-default control on **`OMR-NorthStar v0.3` (`261p`, `24/24` NC, `--no-strict-validate`)**:
- **PROMOTE (into `iter32` flagship recipe):**
  1. `OMR-NorthStar v0.3` **`>= +0.75 NS`** over matched `iter31`-default control, with `HWM Q >= ctrl` and `CDR`/`ALS`/`RWP` each `>= ctrl - 0.25`.
  2. `24/24` NC PASS (`0.0%` NMHR), `rust_pages == n_pages`, `0` new truncations/`no_eos`.
  3. Updated DoReMi bucket weights pass `audit_hw_variance.py --strict --v5-10d EXIT 0`.
- **SPLIT-PROMOTE / ITERATE:** Promote only the individual tracks (e.g., `muon_lr` + `kd_alpha`) that clearly beat control on the quarantined val split; if DoReMi over-concentrates on noisy `real_hw_pseudo`, lower `eta` from `0.5` to `0.25` or exclude `real_hw_pseudo` from positive boost.
- **DISCARD:** Any track that regresses `NS v0.3` or violates `VARIANCE.md v5` / `24/24` NC.

---

## 5. Expected Wall-Clock & Compute Budget

- **Track A (`3 × 500` steps):** `~45 min` (4080S)
- **Track B (`5 × 1,000` steps):** `~2.5 h` (4080S)
- **Track C (`3 × 1,000` steps):** `~1.5 h` (4080S, or `~0.5 h` if `EXP-DIFF-02` subsumes `ink_max_weight`)
- **Track D (`2 × 4,000` steps + `2 ×` NorthStar v0.3 evals):** `~5.0 h` (4080S) + `~0.5 h` Kaggle `2×T4` FP16 val scoring
- **Total Local RTX 4080 SUPER Budget:** `~9.5–10.0 h` across staged runs.
- **Cloud / Colab CU Cost:** **`$0.00 / 0.00 CU`** (100% Local RTX 4080 SUPER + Kaggle free tier; preserves all `301.79` Dec Colab CU).
