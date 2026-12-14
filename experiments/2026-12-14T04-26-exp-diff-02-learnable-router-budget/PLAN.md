# Experiment Plan: `EXP-DIFF-02` — Learnable Router Mixing Scalars (`vrfm_band_alpha`, `router_ink_max_weight`) + Differentiable STE Soft-Gating & Lagrangian Token-Budget Penalty

- **Experiment ID:** `EXP-DIFF-02` (`2026-12-14T04-26-exp-diff-02-learnable-router-budget`)
- **Status:** `PLANNED` (queued post-`iter31` on Local RTX 4080 SUPER)
- **Date:** `2026-12-14`
- **Code Commit:** `sheet-music-converter@c386243` (baseline; implementation lands on a dedicated commit before launch)
- **Platform & Budget:** Local **RTX 4080 SUPER (`16 GB` WDDM, BF16, `--no-cudnn`, `VRAM <= 13.8 GiB`, `$0.00 / 0.00` Dec Colab CU)**
- **Base Checkpoint:** `iter31` pre-cooldown EMA (`D:\tmp\uniomr-144m-iter31\pre_cooldown_step13600.pt`)
- **Dataset:** `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`58,352` rows, `VARIANCE.md v5` certified `EXIT 0`, permissive commercial allowlist only, `v14_iter30` 11-bucket cyclic deck)
- **Hugging Face Paths (`gregoreesmaa/sheet-music-converter-omr`):** `runs/2026-12-14T04-26-exp-diff-02.json`, `checkpoints/2026-12-14T04-26-exp-diff-02/`, `evals/2026-12-14T04-26-exp-diff-02_northstar_v03.json`
- **Local Output Dirs:** `D:\tmp\exp-diff-02-ctrl` & `D:\tmp\exp-diff-02-treat`

---

## 1. Hypothesis & Motivation

`InkTokenRouterV2` (`tmp-train/mvd/uni_omr_v2.py:1813-2255`) already learns `self.ink_prior_scale = nn.Parameter(torch.tensor(1.0))` via `torch.sigmoid(self.ink_prior_scale)` (`uni_omr_v2.py:1864, 2217`), yet three closely coupled routing constants remain frozen hand-tuned floats:
1. `vrfm_band_alpha = 0.30` (`uni_omr_v2.py:497, 1845, 2126-2155`) — controls vertical row-smoothing weight added to saliency logits.
2. `router_ink_max_weight = 0.50` (`uni_omr_v2.py:588, 2686`) — blends `max` vs. `avg` patch ink (`w * ink_max + (1 - w) * ink_avg`); `EXP-U04` showed the thin-symbol recall vs. foxing-noise trade-off is sensitive to this scalar.
3. `saliency_thr = 0.05` (`uni_omr_v2.py:490, 1834, 2251`) — hard non-differentiable threshold used during dynamic routing, meaning the decoder's cross-attention CE loss cannot directly teach the router which marginal patches to keep or drop.

**Hypothesis:**
1. Promoting `vrfm_band_alpha` and `router_ink_max_weight` to constrained learnable `sigmoid(nn.Parameter)` scalars (initialized via `logit(0.30) = -0.8473` and `logit(0.50) = 0.0` so step-0 behavior is bit-exact) allows end-to-end gradient flow to find the optimal thin-symbol vs. noise balance.
2. Replacing the hard `saliency_thr = 0.05` training cutoff with a **Straight-Through Estimator (STE) soft-gate** (`g_soft = sigmoid((score - tau_learn) / temp)`, `g_ste = hard_mask + (g_soft - g_soft.detach())`) multiplied into routed memory values + a **Lagrangian token-budget penalty** (`lambda_budget * relu(mean(g_soft) - target_keep_ratio)`) lets primary notation CE backpropagate directly into the router's selection boundary while keeping **hard Top-K gather** intact at eval and ONNX export (`WebGPU` / `NPU` 100% unchanged).

---

## 2. Exact Code Touchpoints

1. **`tmp-train/mvd/uni_omr_v2.py`:**
   - `UniOMRv2Config` (`lines 490-590`): add opt-in fields `learnable_router_scalars: bool = False`, `router_ste_soft_gate: bool = False`, `router_ste_temp: float = 0.15`, `router_budget_lambda: float = 0.05`, `router_target_keep_ratio: float = 0.55`.
   - `InkTokenRouterV2.__init__` (`lines 1813-1870`):
     - When `learnable_router_scalars=True`, register `self.vrfm_band_alpha_logit = nn.Parameter(torch.tensor(math.logit(vrfm_band_alpha)))` and `self.ink_max_weight_logit = nn.Parameter(torch.tensor(math.logit(ink_max_weight)))` (matching `self.ink_prior_scale` convention).
     - When `router_ste_soft_gate=True`, register `self.saliency_thr_logit = nn.Parameter(torch.tensor(math.logit(saliency_thr)))` (clamped effective `tau in [0.01, 0.30]`).
   - `InkTokenRouterV2.forward` (`lines 2126-2255`):
     - Use `torch.sigmoid(self.vrfm_band_alpha_logit)` and `torch.sigmoid(self.ink_max_weight_logit)` during both train and eval.
     - During training (`self.training and self.router_ste_soft_gate`), modulate selected memory tokens by `g_ste` (so CE gradients flow through `score` and `tau_learn` via `g_soft`) and return `router_budget_loss = F.relu(g_soft_valid.mean() - target_keep_ratio)` in aux outputs.
     - During eval / ONNX export (`not self.training`), execute the exact existing hard Top-K gather using learned `tau = sigmoid(self.saliency_thr_logit)` (zero extra ONNX ops, zero browser/NPU regression).
   - `load_uni_weights_compat` / warm-start loader: handle missing new router scalar parameters cleanly by falling back to their exact logit-initialized defaults.
2. **`tmp-train/mvd/train_uni_v2.py`:**
   - Expose CLI flags `--learnable-router-scalars`, `--router-ste-soft-gate`, `--router-ste-temp`, `--router-budget-lambda`, `--router-target-keep-ratio`.
   - Place the 3 new router scalars in the AdamW `no_decay` group.
   - Add `router_budget_lambda * router_budget_loss` to total loss and log `vrfm_alpha`, `ink_max_w`, `saliency_tau`, `train_ink_recall`, and `mean_keep_ratio` to `train_log.json`.
3. **`tmp-train/mvd/export_uni_v2_onnx.py` (on promotion only):**
   - Read effective `float(torch.sigmoid(r.vrfm_band_alpha_logit).item())`, `float(torch.sigmoid(r.ink_max_weight_logit).item())`, and learned `tau` as static folded constants during ONNX export so exported WebGPU/NPU graphs remain bit-exact and zero-overhead.

---

## 3. Exact 4k-Step 4080S A/B Commands (`$0.00 / 0.00` Dec Colab CU)

Run the mandatory 20-step perf gate (`VRAM <= 13.8 GiB`, `data-wait <= 15%`) first, then launch matched `4,000`-step Control vs. Treatment arms from the exact same checkpoint and seed.

### Arm A — Control (Fixed Router Scalars & Hard Training Cut)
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
  --save-every-minutes 5.0 --log-every 25 --seed 42 `
  --out-dir D:\tmp\exp-diff-02-ctrl
```

### Arm B — Treatment (Learnable Router Scalars + STE Soft-Gate + Lagrangian Budget)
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
  --learnable-router-scalars --router-ste-soft-gate `
  --router-ste-temp 0.15 --router-budget-lambda 0.05 --router-target-keep-ratio 0.55 `
  --save-every-minutes 5.0 --log-every 25 --seed 42 `
  --out-dir D:\tmp\exp-diff-02-treat
```

### 5-Minute Checkpointing & Resume Plan
- Atomic `--save-every-minutes 5.0` saves both raw and EMA checkpoints (`uni_omr_v2_latest.pt`, `uni_omr_v2_ema_latest.pt`).
- **Resume command:** Replace `--init-from ...` with `--resume D:\tmp\exp-diff-02-treat\uni_omr_v2_latest.pt`.
- **Early Health Check-In (3–5 min):** Confirm `train_ink_recall >= 0.985`, `VRAM <= 13.8 GiB`, finite gradients on `vrfm_band_alpha_logit`, `ink_max_weight_logit`, and `saliency_thr_logit`, and `mean_keep_ratio` not collapsing below `0.30`.

---

## 4. Safety, Parity & Promotion Gates (`OMR-NorthStar v0.3`, `261p`, `24/24` NC)

### Hard Safety & Abort Gates
- **Ink Recall Floor (MANDATORY):** `train_ink_recall >= 98.5%` (rolling 100-step mean after step `200`) and eval `ink_recall >= 98.5%` on NorthStar v0.3. If `train_ink_recall` drops below `97.5%` for `>= 200` consecutive steps, **abort immediately** (Lagrangian `router_budget_lambda` is too aggressive).
- **Step-0 Parity:** With logit-matched init, step-0 router `score` must match baseline within `1e-5`.
- **ONNX Export Compatibility:** Hard Top-K eval path must pass `export_uni_v2_onnx.py` parity test (`max_abs_diff <= 1e-3`, zero new unsupported WebGPU/NPU ops).

### Final Evaluation & Verdict Decision Tree
Evaluate both EMA checkpoints on **`OMR-NorthStar v0.3` (`261p`, `24/24` NC, `--no-strict-validate`)** with `--max-mem-tokens 8192 --gated-no-dewarp`:

- **PROMOTE (to `iter32` + ONNX exporter):**
  1. `OMR-NorthStar v0.3` **`>= +0.50 NS`** over Control (or `>= +0.00 NS` with `>= 15%` lower mean eval memory tokens / faster decode and `0` category regression).
  2. `ink_recall >= 98.5%`, `24/24` NC PASS (`0.0%` NMHR), and `S_expr` (thin dots/slurs/accidentals) `>= ctrl - 0.002`.
- **SPLIT-PROMOTE / ITERATE:** If learnable `vrfm_band_alpha` + `ink_max_weight` help but STE soft-gating hurts (or vice-versa), run a 2k-step factor isolation (`--learnable-router-scalars` alone without `--router-ste-soft-gate`, or sweep `--router-budget-lambda 0.01 / 0.02`).
- **DISCARD:** If `NS v0.3 < ctrl` or `ink_recall < 98.5%` — revert to fixed router scalars.

---

## 5. Expected Wall-Clock & Compute Budget

- **Throughput (Local RTX 4080 SUPER):** `~1.85 s/step` (`VRAM <= 13.6 GiB`).
- **Per-arm (`4,000` steps):** `~2.05 h`.
- **Total A/B (`2 × 4,000` steps + `2 ×` NorthStar v0.3 evals):** `~5.1 h` on Local RTX 4080 SUPER.
- **Cloud / Colab CU Cost:** **`$0.00 / 0.00 CU`** (100% Local RTX 4080 SUPER; preserves all `301.79` Dec Colab CU).
