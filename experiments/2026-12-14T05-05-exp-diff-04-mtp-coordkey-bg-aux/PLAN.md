# Experiment Plan: `EXP-DIFF-04` — Per-Horizon `MTP-4` & Remaining-Aux Homoscedastic Weighting + Learnable `FourierCoordMLP` Frequencies, `CoordKey-CA` Spatial Scale & `bg_summary` Penalty

- **Experiment ID:** `EXP-DIFF-04` (`2026-12-14T05-05-exp-diff-04-mtp-coordkey-bg-aux`)
- **Status:** `PLANNED` (queued post-`iter31` / post-`EXP-DIFF-01` on Local RTX 4080 SUPER)
- **Date:** `2026-12-14`
- **Code Commit:** `sheet-music-converter@c386243` (baseline; implementation lands on a dedicated commit before launch)
- **Platform & Budget:** Local **RTX 4080 SUPER (`16 GB` WDDM, BF16, `--no-cudnn`, `VRAM <= 13.8 GiB`, `$0.00 / 0.00` Dec Colab CU)**
- **Base Checkpoint:** `iter31` pre-cooldown EMA (`D:\tmp\uniomr-144m-iter31\pre_cooldown_step13600.pt`)
- **Dataset:** `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`58,352` rows, `VARIANCE.md v5` certified `EXIT 0`, permissive commercial allowlist only, `0` eval overlap, `v14_iter30` 11-bucket cyclic micro-epoch deck)
- **Hugging Face Paths (`gregoreesmaa/sheet-music-converter-omr`):** `runs/2026-12-14T05-05-exp-diff-04.json`, `checkpoints/2026-12-14T05-05-exp-diff-04/`, `evals/2026-12-14T05-05-exp-diff-04_northstar_v03.json`
- **Local Output Dirs:** `D:\tmp\exp-diff-04-ctrl` & `D:\tmp\exp-diff-04-treat`

---

## 1. Hypothesis & Motivation (Completeness Audit Findings)

A full code-level completeness audit of `tmp-train/mvd/uni_omr_v2.py` and `tmp-train/mvd/train_uni_v2.py` confirmed that several architectural scalars are **already learnable** (`ResFormer` `v_res_alpha` at `L4037`, `DiffCrossAttn` `lambda_{q,k}{1,2}` at `L4026-4029`, `ModeGate` linear weight/bias + FiLM `film_gamma`/`film_beta` at `L4064-4071`, `VisualEvidenceGate.gate` at `L4582`, `ink_prior_scale` at `L1864`, `register_tokens` at `L2707`, `bg_queries` at `L1866`, and `soft_band_cross_attn` log-sigma at `L5226`), so duplicating them would be mathematically redundant.

However, **four genuinely fixed, non-redundant continuous knobs** remain outside `EXP-DIFF-01..03`:
1. **Per-Horizon `MTP-4` Uncertainty Weights (`uni_omr_v2.py:7000-7052`):** Currently all `M = mtp_k - 1 = 3` auxiliary horizons (`t+2, t+3, t+4`) are uniformly averaged into a single scalar `mtp_loss`, even though `t+2` has substantially lower irreducible entropy than `t+4`. `EXP-DIFF-01` learns only one aggregate `s_mtp`. Learning per-horizon Kendall log-variances `s_mtp_h` (`h ∈ {1, 2, 3}`, clamped to `[-4.0, 4.0]`) lets each horizon self-weight by its actual predictive uncertainty.
2. **Remaining Active Auxiliary-Head Homoscedastic Weights (`uni_omr_v2.py:6835-6845`, `train_uni_v2.py:9782-9845`):** `EXP-DIFF-01` covers 5 aux heads (`sys_y`, `sys_count`, `saliency`, `mtp`, `text_aux`), leaving active `staff_seg_loss_weight = 0.20`, `prose_layout_loss_weight = 1.0` (active in `v3_rebalanced_140m`), and opt-in `sys_staff_bar_weight = 0.15` / `vprofile_struct_loss_weight = 0.20` / `rectifier_smooth_weight = 0.05` as fixed scalars. Extending `HomoscedasticAuxWeighter` to dynamically include every active aux head eliminates all remaining hand-picked aux loss weights.
3. **Learnable `FourierCoordMLP` Per-Axis Frequencies + `CoordKey-CA` Spatial Scale (`uni_omr_v2.py:3446-3476, 4221-4264`):** `FourierCoordMLP` registers a fixed isotropic power-of-two buffer `freqs = (2^linspace(0, 6, 16)) * pi` shared across Y and X, and `CoordKey-CA` concatenates `k_s_norm` to `k_c_norm` with fixed unit relative weight per KV head. Replacing `freqs` with learnable per-axis `log_freqs_y`, `log_freqs_x` (`clamp([ln(0.5π), ln(128π)])`) and adding a per-KV-head `log_coord_scale` (`exp(clamp(..., -1.0, 1.0))`) lets vertical staff-line pitch frequencies decouple from horizontal beat/measure frequencies and lets each decoder cross-attention head calibrate spatial vs. content weighting.
4. **Learnable `bg_summary` Foreground-Avoidance Scale (`uni_omr_v2.py:2575-2583`):** `InkTokenRouterV2` computes `bg_logits = bg_logits - score_flat.unsqueeze(1)` with a hardcoded `1.0` penalty. Parameterizing it as `F.softplus(self.bg_score_penalty_raw)` (initialized to `softplus^-1(1.0) = 0.5413`) lets background summary tokens learn how strongly to avoid borderline ink patches.

**Hypothesis:** Making these 4 remaining non-redundant continuous mechanisms differentiable with **exact step-0 warm-start identity** will improve `OMR-NorthStar v0.3` by **`>= +0.40 NS`** (especially on dense `CDR`/`ALS` spatial alignment and `HWM` degraded backgrounds) with **`0` ONNX/WebGPU/NPU inference overhead** (all export-active scalars fold into static weights/constants at export time).

---

## 2. Exact Code Touchpoints

1. **`tmp-train/mvd/uni_omr_v2.py`:**
   - `UniOMRv2Config`: add opt-in fields `learnable_coord_freqs: bool = False`, `learnable_coord_scale: bool = False`, `learnable_bg_score_penalty: bool = False`.
   - `FourierCoordMLP` (`lines 3439-3490`): when `learnable_coord_freqs=True`, replace `register_buffer("freqs", ...)` with `self.log_freqs_y = nn.Parameter(freqs.log().clone())` and `self.log_freqs_x = nn.Parameter(freqs.log().clone())`, computing `fy = y_all.unsqueeze(-1) * self.log_freqs_y.clamp(math.log(0.5 * math.pi), math.log(128.0 * math.pi)).exp()` (and analogously `fx`), disabling `_feat_grid_cache` while `self.training` so gradients flow cleanly into `log_freqs_{y,x}` (and re-enabling cache at eval).
   - `GroupedQueryAttention` (`lines 4044-4061, 4221-4264`): when `use_coordkey and owns_kv and learnable_coord_scale`, register `self.log_coord_scale = nn.Parameter(torch.zeros(1, n_kv_heads, 1, 1))` and multiply `k_s_norm` by `torch.exp(self.log_coord_scale.clamp(-1.0, 1.0))` before concatenating with `k_c_norm`.
   - `InkTokenRouterV2` (`lines 1866-1871, 2575-2583`): when `learnable_bg_score_penalty=True`, register `self.bg_score_penalty_raw = nn.Parameter(torch.tensor(math.log(math.e - 1.0)))` (`softplus = 1.0`) and compute `bg_logits = bg_logits - F.softplus(self.bg_score_penalty_raw).to(bg_logits.dtype) * score_flat.unsqueeze(1)`.
   - `compute_loss` (`lines 7000-7052`): optionally return per-horizon `mtp_losses_per_head: List[Tensor]` (`len == mtp_k - 1`) alongside aggregate `mtp_loss`.
   - `load_uni_weights_compat`: default-initialize any missing `EXP-DIFF-04` parameters to exact step-0 identity when loading `iter31`.
2. **`tmp-train/mvd/train_uni_v2.py`:**
   - Expose CLI flags `--homoscedastic-mtp-horizons`, `--homoscedastic-all-aux` (extends `EXP-DIFF-01` to include `staff_seg`, `prose_layout`, `sys_staff_bar`, `vprofile_struct`, `rectifier_smooth`), `--learnable-coord-freqs`, `--learnable-coord-scale`, `--learnable-bg-score-penalty`.
   - Route all new 1D/scalar parameters to the AdamW `no_decay` param group (never Muon, `weight_decay = 0.0`).
   - Log `mtp_w_h{1,2,3}`, `staff_seg_w`, `prose_layout_w`, `coord_freq_y_range`, `coord_freq_x_range`, `coord_scale_mean`, and `bg_score_penalty` to `train_log.json`.
3. **`tmp-train/mvd/export_uni_v2_onnx.py` (on promotion only):**
   - Fold `exp(clamp(log_coord_scale))` into `k_coord_proj.weight` / `k_s*_norm.weight` and export learned `freqs_{y,x}` and `softplus(bg_score_penalty_raw)` as static ONNX initializers (zero new ONNX ops, zero browser/NPU latency overhead).
4. **Unit Tests (`tmp-train/mvd/test_uni_omr_v2.py`):**
   - Verify step-0 FP32 bit-exactness (`max_abs_diff <= 1e-6`) vs. unmodified `UniOMRv2`, finite non-zero gradients on all 4 mechanisms, and ONNX weight-folding equivalence (`max_abs_diff <= 1e-4`).

---

## 3. Exact 4k-Step 4080S A/B Commands (`$0.00 / 0.00` Dec Colab CU)

Run the mandatory 20-step perf gate (`optimize-training-perf`, `VRAM <= 13.8 GiB`, `data-wait <= 15%`) and CPU step-0 identity test first, then launch matched `4,000`-step Control vs. Treatment arms.

### Arm A — Control (`iter31` Baseline)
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
  --out-dir D:\tmp\exp-diff-04-ctrl
```

### Arm B — Treatment (`EXP-DIFF-04` Full Bundle)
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
  --homoscedastic-mtp-horizons --homoscedastic-all-aux `
  --learnable-coord-freqs --learnable-coord-scale --learnable-bg-score-penalty `
  --save-every-minutes 5.0 --log-every 25 --seed 42 `
  --out-dir D:\tmp\exp-diff-04-treat
```

### 5-Minute Checkpointing & Resume Plan
- Atomic `--save-every-minutes 5.0` writes `uni_omr_v2_latest.pt` + `uni_omr_v2_ema_latest.pt` (`.tmp` → `os.replace`).
- **Resume command:** Replace `--init-from ...` with `--resume D:\tmp\exp-diff-04-treat\uni_omr_v2_latest.pt`.
- **Early Health Check-In (3–5 min):** Confirm `0` NaNs, `VRAM <= 13.8 GiB`, monotonic horizon ordering (`w_mtp_h1 >= w_mtp_h2 >= w_mtp_h3`), and `coord_scale` / `bg_score_penalty` moving smoothly without clamping.

---

## 4. Parity, Abort & Promotion Gates (`OMR-NorthStar v0.3`, `261p`, `24/24` NC)

### Parity & Early Abort Gates
- **Step-0 Parity:** `max_abs_diff <= 1e-6` in FP32 logits vs. unmodified `UniOMRv2`; step-time overhead `<= +2.0%`.
- **Abort immediately** if:
  1. `nonfinite_skips > 0` or `VRAM > 13.8 GiB`.
  2. `log_freqs_y/x` or `log_coord_scale` saturate clamp boundaries on `> 30%` of channels before step `1,000`.
  3. Primary `ce_loss` trails Control by `> +0.03` at step `2,000`.

### Final Evaluation & Verdict Decision Tree
Evaluate both EMA checkpoints on **`OMR-NorthStar v0.3` (`261p`, `24/24` NC, `--no-strict-validate`)** with `--max-mem-tokens 8192 --gated-no-dewarp`:
- **PROMOTE (to `iter32` + ONNX weight-folding):**
  1. `OMR-NorthStar v0.3` **`>= +0.40 NS`** over Control (or `>= 0.00 NS` with lower `CFR` / lower aux-loss tuning burden and `0` category drops `> 0.25`).
  2. `24/24` NC PASS (`0.0%` NMHR), `rust_pages == n_pages`, and W4A16 quantization delta `<= Control`.
- **SPLIT-PROMOTE / ITERATE:** Each of the 4 mechanisms is independently flag-gated; if the bundle is mixed, isolate `--homoscedastic-mtp-horizons --homoscedastic-all-aux` (training-only) from `--learnable-coord-freqs --learnable-coord-scale` (architectural).
- **DISCARD:** If `NS v0.3 < ctrl` or spatial alignment (`CDR`/`ALS`) regresses `> 0.30`.

---

## 5. Expected Wall-Clock & Compute Budget

- **Throughput (Local RTX 4080 SUPER):** `~1.85 s/step` (`VRAM <= 13.7 GiB`).
- **Per-arm (`4,000` steps):** `~2.05 h`.
- **Total A/B (`2 × 4,000` steps + `2 ×` NorthStar v0.3 evals):** `~5.1 h` on Local RTX 4080 SUPER.
- **Cloud / Colab CU Cost:** **`$0.00 / 0.00 CU`** (100% Local RTX 4080 SUPER; preserves all `301.79` Dec Colab CU).
