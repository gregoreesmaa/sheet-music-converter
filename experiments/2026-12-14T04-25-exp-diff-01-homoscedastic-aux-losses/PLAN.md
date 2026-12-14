# Experiment Plan: `EXP-DIFF-01` — Kendall Homoscedastic Uncertainty Weighting for Auxiliary Losses

- **Experiment ID:** `EXP-DIFF-01` (`2026-12-14T04-25-exp-diff-01-homoscedastic-aux-losses`)
- **Status:** `PLANNED` (queued post-`iter31` on Local RTX 4080 SUPER)
- **Date:** `2026-12-14`
- **Code Commit:** `sheet-music-converter@c386243` (baseline; implementation lands on a dedicated commit before launch)
- **Platform & Budget:** Local **RTX 4080 SUPER (`16 GB` WDDM, BF16, `--no-cudnn`, `VRAM <= 13.8 GiB`, `$0.00 / 0.00` Dec Colab CU)**
- **Base Checkpoint:** `iter31` pre-cooldown EMA (`D:\tmp\uniomr-144m-iter31\pre_cooldown_step13600.pt`, or `D:\tmp\uniomr-144m-v3-run1\uni_omr_v2_ema_step8000.pt` if run prior to `iter31` completion)
- **Dataset:** `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`58,352` rows, `VARIANCE.md v5` certified `EXIT 0`, permissive commercial allowlist only, `0` eval overlap, `v14_iter30` 11-bucket cyclic micro-epoch deck)
- **Hugging Face Paths (`gregoreesmaa/sheet-music-converter-omr`):** `runs/2026-12-14T04-25-exp-diff-01.json`, `checkpoints/2026-12-14T04-25-exp-diff-01/`, `evals/2026-12-14T04-25-exp-diff-01_northstar_v03.json`
- **Local Output Dirs:** `D:\tmp\exp-diff-01-ctrl` (fixed weights) & `D:\tmp\exp-diff-01-treat` (homoscedastic weights)

---

## 1. Hypothesis & Motivation

`UniOMR-144M` currently combines 5 heterogeneous auxiliary objectives with hand-picked scalar weights in `compute_loss()` (`tmp-train/mvd/uni_omr_v2.py:6835-6843, 7484-7490`) and `train_uni_v2.py:3488-3500`:
- `sys_y_loss_weight = 0.25` (SmoothL1 system-Y coordinate regression)
- `sys_count_loss_weight = 0.25` (system/staff count head)
- `saliency_loss_weight = 0.10` (valid-masked ink-router BCE)
- `mtp_loss_weight = 0.05` (multi-token prediction CE)
- `text_aux_loss_weight = 0.10` (auxiliary text-byte CE)

Because these 5 losses have different units, scales, and convergence curves across training (e.g., `sys_y` SmoothL1 drops rapidly toward `~0.01`, while `mtp` and `text_aux` CE sit around `0.4–1.5`), static hand-tuned scalars either under-weight converged geometric heads late in training or allow noisy auxiliary gradients to fight primary notation CE early on.

**Hypothesis:** Replacing the 5 hand-picked auxiliary weights with Kendall et al. (2018) homoscedastic task-uncertainty weighting with a **mandatory one-sided lower clamp** (Scout 9 anti-overfitting safeguard):
$$L_{\text{aux}} = \sum_{i \in \{\text{sys\_y}, \text{sys\_count}, \text{saliency}, \text{mtp}, \text{text\_aux}\}} \left(\frac{1}{2} \exp(-s_i) \, L_i + \frac{1}{2} s_i\right), \quad s_i = \operatorname{clamp}\!\left(\hat{s}_i,\; -\ln(2\,w_{\text{init}, i}),\; 4.0\right)$$
so that $w_{\text{eff}, i} = \frac{1}{2}\exp(-s_i) \le w_{\text{init}, i}$ strictly holds at all steps (Kendall weighting can **ONLY down-weight** noisy auxiliary heads and can **NEVER** blow up converged low-magnitude heads like `sys_y` or `saliency` by $100\times$!), while keeping the **metric-aligned semantic CE token-class multipliers** (`struct=3.0`, `state=2.5`, `expr=1.5`) strictly fixed (since they encode downstream `OMR-NorthStar` metric priority, not task noise), will:
1. Automatically balance gradient magnitudes across heterogeneous auxiliary heads without manual re-tuning on future `iter32+` datasets.
2. Improve `OMR-NorthStar v0.3` headline score by **`>= +0.50 NS`** (or match baseline with lower run-to-run / bucket variance and zero regression).
3. Add only `5` scalar `nn.Parameter`s (excluded from weight decay, `0` inference/ONNX overhead since aux losses are stripped at export).

---

## 2. Exact Code Touchpoints

1. **`tmp-train/mvd/train_uni_v2.py`:**
   - Add CLI flag `--homoscedastic-aux-losses` (default `False` for 100% backward compatibility) and `--homoscedastic-logvar-clamp 4.0`.
   - Define a lightweight `HomoscedasticAuxWeighter(nn.Module)` holding 5 clamped `nn.Parameter` log-variances `log_vars` (`sys_y`, `sys_count`, `saliency`, `mtp`, `text_aux`), initialized so that `0.5 * exp(-s_i)` matches the baseline `iter31` scalar weights at step 0 (`s_init_i = -ln(2 * w_init_i)`: `sys_y -> 0.693`, `sys_count -> 0.693`, `saliency -> 1.609`, `mtp -> 2.303`, `text_aux -> 1.609`) for smooth warm-start continuity.
   - **Mandatory one-sided lower clamp (Scout 9):** Enforce `s_i = clamp(s_hat_i, min=-ln(2 * w_init_i), max=homoscedastic_logvar_clamp)` per head (`sys_y >= 0.693`, `sys_count >= 0.693`, `saliency >= 1.609`, `mtp >= 2.303`, `text_aux >= 1.609`). Because `w_eff_i = 0.5 * exp(-s_i) <= w_init_i`, Kendall weighting can ONLY down-weight noisy auxiliary heads and can NEVER amplify converged low-magnitude heads (`sys_y` / `saliency`) by 100×.
   - Register `HomoscedasticAuxWeighter.parameters()` in the AdamW `no_decay` param group (never Muon, never weight-decayed; `lr = args.lr`).
   - In the training step (`train_uni_v2.py:3488-3500`, loss aggregation around `compute_loss` return), apply `0.5 * exp(-s_i) * L_i + 0.5 * s_i` only when the corresponding raw loss `L_i` is active on that microbatch (skip inactive heads so `0.5 * s_i` does not drift unconstrained when a batch lacks `text_aux` or `sys_y` targets).
   - Keep semantic token-class CE multipliers (`struct=3.0`, `state=2.5`, `expr=1.5`) completely untouched.
   - Log all 5 effective weights `w_eff_i = 0.5 * exp(-s_i)` and raw `s_i` to `train_log.json` every `--log-every` steps, and save/restore `aux_weighter` state dict in rolling checkpoints.
2. **Unit Tests (`tmp-train/mvd/test_uni_omr_v2.py`):**
   - Verify step-0 gradient parity (`w_eff_i == baseline w_i`), one-sided lower clamp enforcement (`s_i in [-ln(2 * w_init_i), 4.0]`, `w_eff_i <= w_init_i` even under tiny `L_i = 1e-4`), inactive-head masking (zero gradient on `s_i` when `L_i` is absent), and checkpoint resume determinism.

---

## 3. Exact 4k-Step 4080S A/B Commands (`$0.00 / 0.00` Dec Colab CU)

Run the mandatory 20-step perf gate (`optimize-training-perf`) first (`VRAM <= 13.8 GiB`, `data-wait <= 15%`), then run matched `4,000`-step Control vs. Treatment arms with identical seed, data deck, and `iter31` recipe (pure SFT + same `iter29` KD settings, changing ONLY `--homoscedastic-aux-losses`).

### Arm A — Control (Fixed `iter31` Aux Weights)
```powershell
.\.venv\Scripts\python.exe -u tmp-train\mvd\train_uni_v2.py `
  --preset v3_rebalanced_140m `
  --bekern-full `
  --init-from D:\tmp\uniomr-144m-iter31\pre_cooldown_step13600.pt `
  --curriculum fullpage `
  --fullpage-manifest D:\tmp\uni_fullpage_v3_140m_v5.jsonl `
  --stratified-preset v14_iter30 `
  --optimizer muon --lr 3e-4 --muon-lr 3e-4 --muon-wd 0.03 --no-decay-1d `
  --adamw-beta2 0.98 --lr-schedule wsd --warmup-steps 200 --wsd-decay-frac 0.15 `
  --steps 4000 --batch-size 1 --dynamic-bs-max 2 --grad-accum 8 `
  --no-cudnn --grad-checkpoint --max-mem-tokens 6144 --adaptive-k-train `
  --prog-res-schedule "0.0:1280,0.75:1536" --mixstyle-prob 0.0 `
  --use-sys-y-aux --sys-y-loss-weight 0.25 --sys-count-loss-weight 0.25 `
  --saliency-loss-weight 0.10 --mtp-loss-weight 0.05 --text-aux-loss-weight 0.10 `
  --save-every-minutes 5.0 --log-every 25 --seed 42 `
  --out-dir D:\tmp\exp-diff-01-ctrl
```

### Arm B — Treatment (Kendall Homoscedastic Aux Weighting)
```powershell
.\.venv\Scripts\python.exe -u tmp-train\mvd\train_uni_v2.py `
  --preset v3_rebalanced_140m `
  --bekern-full `
  --init-from D:\tmp\uniomr-144m-iter31\pre_cooldown_step13600.pt `
  --curriculum fullpage `
  --fullpage-manifest D:\tmp\uni_fullpage_v3_140m_v5.jsonl `
  --stratified-preset v14_iter30 `
  --optimizer muon --lr 3e-4 --muon-lr 3e-4 --muon-wd 0.03 --no-decay-1d `
  --adamw-beta2 0.98 --lr-schedule wsd --warmup-steps 200 --wsd-decay-frac 0.15 `
  --steps 4000 --batch-size 1 --dynamic-bs-max 2 --grad-accum 8 `
  --no-cudnn --grad-checkpoint --max-mem-tokens 6144 --adaptive-k-train `
  --prog-res-schedule "0.0:1280,0.75:1536" --mixstyle-prob 0.0 `
  --use-sys-y-aux --sys-y-loss-weight 0.25 --sys-count-loss-weight 0.25 `
  --saliency-loss-weight 0.10 --mtp-loss-weight 0.05 --text-aux-loss-weight 0.10 `
  --homoscedastic-aux-losses --homoscedastic-logvar-clamp 4.0 `
  --save-every-minutes 5.0 --log-every 25 --seed 42 `
  --out-dir D:\tmp\exp-diff-01-treat
```

### 5-Minute Checkpointing & Resume Plan
- Both arms write atomic rolling checkpoints (`*.tmp` → `os.replace`) every `5.0` min (`uni_omr_v2_latest.pt` + `uni_omr_v2_ema_latest.pt`).
- **Resume command (if interrupted):** Re-run the exact command above replacing `--init-from ...` with `--resume D:\tmp\exp-diff-01-treat\uni_omr_v2_latest.pt`.
- **Early Health Check-In (3–5 min):** Verify finite losses, `VRAM <= 13.8 GiB`, and all 5 `s_i` moving smoothly away from init without saturating `±4.0`.

---

## 4. Parity, Abort & Promotion Gates (`OMR-NorthStar v0.3`, `261p`, `24/24` NC)

### Parity & Early Abort Gates
- **Step-0 Parity:** At step `0`, `w_eff_i` must match `[0.25, 0.25, 0.10, 0.05, 0.10]` within `1e-5` and forward/backward step time overhead must be `<= +1.0%`.
- **Abort immediately** if:
  1. Any `NaN`/`Inf` in loss or `s_i` (`nonfinite_skips > 0`).
  2. Any 2+ log-variances saturate the `±4.0` clamp boundary before step `1,000` (indicating unmasked missing-target drift or scale collapse).
  3. Primary notation `ce_loss` trails Control by `> +0.03` at step `2,000`.

### Final Evaluation & Verdict Decision Tree
Evaluate both `exp-diff-01-ctrl\uni_omr_v2_ema_latest.pt` and `exp-diff-01-treat\uni_omr_v2_ema_latest.pt` on **`OMR-NorthStar v0.3` (`261p`, `24/24` NC, `--no-strict-validate`)** with identical flags (`--max-mem-tokens 8192 --gated-no-dewarp`).

- **PROMOTE (default on in `iter32`):**
  1. `OMR-NorthStar v0.3` headline **`>= +0.50 NS`** over Control, **OR** `>= 0.00 NS` with lower category/aux variance and zero regression on `CDR`, `RWP`, `ALS`, `HWM` (no category drops `> 0.30`).
  2. `24/24` NC PASS (`0.0%` NMHR) and `0` new truncations/`no_eos`.
- **ITERATE:** If `sys_y` or `saliency` dominates (high `w_eff`) and hurts `ce_loss`, test tighter per-task clamp `s_i in [-2.0, 3.0]` or DWA/GradNorm.
- **DISCARD:** If `NS v0.3 < ctrl` or `HWM Q` regresses `> 0.50` — retain fixed `iter31` weights.

---

## 5. Expected Wall-Clock & Compute Budget

- **Throughput (Local RTX 4080 SUPER, `iter31` profile):** `~1.82 s/step` (`VRAM <= 13.5 GiB`).
- **Per-arm (`4,000` steps):** `~2.0 h`.
- **Total A/B (`2 × 4,000` steps + `2 ×` NorthStar v0.3 evals):** `~5.0 h` total on Local RTX 4080 SUPER.
- **Cloud / Colab CU Cost:** **`$0.00 / 0.00 CU`** (100% Local RTX 4080 SUPER; preserves all `301.79` Dec Colab CU).
