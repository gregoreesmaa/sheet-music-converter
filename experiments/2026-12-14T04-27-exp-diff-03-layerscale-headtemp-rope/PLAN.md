# Experiment Plan: `EXP-DIFF-03` — Warm-Start-Safe `LayerScale` + Learnable `QuantVLA head_temp` + Learnable `AspectNormalizedRoPE2D` Frequency Scale

- **Experiment ID:** `EXP-DIFF-03` (`2026-12-14T04-27-exp-diff-03-layerscale-headtemp-rope`)
- **Status:** `PLANNED` (queued post-`iter31` on Local RTX 4080 SUPER)
- **Date:** `2026-12-14`
- **Code Commit:** `sheet-music-converter@c386243` (baseline; implementation lands on a dedicated commit before launch)
- **Platform & Budget:** Local **RTX 4080 SUPER (`16 GB` WDDM, BF16, `--no-cudnn`, `VRAM <= 13.8 GiB`, `$0.00 / 0.00` Dec Colab CU)**
- **Base Checkpoint:** `iter31` pre-cooldown EMA (`D:\tmp\uniomr-144m-iter31\pre_cooldown_step13600.pt`)
- **Dataset:** `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`58,352` rows, `VARIANCE.md v5` certified `EXIT 0`, permissive commercial allowlist only, `v14_iter30` 11-bucket cyclic deck)
- **Hugging Face Paths (`gregoreesmaa/sheet-music-converter-omr`):** `runs/2026-12-14T04-27-exp-diff-03.json`, `checkpoints/2026-12-14T04-27-exp-diff-03/`, `evals/2026-12-14T04-27-exp-diff-03_northstar_v03.json`
- **Local Output Dirs:** `D:\tmp\exp-diff-03-ctrl` & `D:\tmp\exp-diff-03-treat`

---

## 1. Hypothesis & Motivation

Three architectural scaling parameters in `UniOMR-144M` (`tmp-train/mvd/uni_omr_v2.py`) are currently frozen or absent, limiting per-layer residual conditioning, attention sharpness calibration, and multi-resolution 2D positional adaptation:
1. **Per-Layer `LayerScale` (`gamma`):** `AxialEncoderLayer` (`uni_omr_v2.py:1665`), `GlobalEncoderLayer` (`uni_omr_v2.py:2612`), and `GQADecoderLayer` (`uni_omr_v2.py:4589`) sum attention and SwiGLU residual branches with fixed unit scale (`1.0`). Adding per-channel `gamma_attn`, `gamma_mlp` (and `gamma_ca` in decoder layers) stabilizes deep Muon updates and lets each layer modulate residual contribution.
2. **Learnable `QuantVLA head_temp`:** `GroupedQueryAttention` (`uni_omr_v2.py:4074-4075, 4353-4355, 4532-4534`) currently registers `head_temp` as a frozen post-hoc `register_buffer("head_temp", torch.ones(1, n_heads, 1, 1))`. Promoting it to a constrained learnable `nn.Parameter` (`head_temp = exp(clamp(log_head_temp, -0.7, 0.7))`, i.e., `[0.50, 2.01]`, initialized at `log_head_temp = 0.0 -> 1.0`) allows each attention head to calibrate its own softmax entropy directly during SFT (and remains W4A16/INT8 quantization-friendly).
3. **Learnable `AspectNormalizedRoPE2D` Frequency Scale:** `AspectNormalizedRoPE2D` (`uni_omr_v2.py:1472`) uses fixed inverse-frequency bases (`theta_y`, `theta_x`). Adding learnable per-axis log-frequency scales (`log_freq_scale_y`, `log_freq_scale_x`, initialized to `0.0 -> 1.0×`, clamped to `[-0.5, 0.5]`, i.e., `[0.61×, 1.65×]`) lets the encoder adapt vertical (staff-line pitch) vs. horizontal (bar/beat spacing) positional wavelengths across `1280px` and `1536px` progressive-resolution buckets.

### Critical Warm-Start Compatibility Note (Bit-Exact Step-0 Identity)
- When training **from scratch**, `LayerScale` is conventionally initialized to `1e-2` or `0.1`.
- When **warm-starting from `iter31`** (`--init-from`), initializing `gamma = 1e-2` would attenuate all pretrained residual blocks by `100×` and destroy step-0 representations.
- Therefore, **warm-start mode MUST initialize `gamma = 1.0`** (`--layerscale-init 1.0`), `log_head_temp = 0.0` (`head_temp = 1.0`), and `log_freq_scale_{y,x} = 0.0` (`scale = 1.0`), guaranteeing **Step-0 forward output is bit-exact** (within `1e-6` FP32 / `0` ULP BF16) vs. `iter31` before gradient updates begin. (`--layerscale-init 0.1` is reserved strictly for cold-start runs.)

---

## 2. Exact Code Touchpoints

1. **`tmp-train/mvd/uni_omr_v2.py`:**
   - `UniOMRv2Config`: add opt-in fields `use_layerscale: bool = False`, `layerscale_init: float = 1.0`, `learnable_head_temp: bool = False`, `learnable_rope2d_scale: bool = False`.
   - `AxialEncoderLayer` (`line 1665`), `GlobalEncoderLayer` (`line 2612`), `GQADecoderLayer` (`line 4589`): when `use_layerscale=True`, add `nn.Parameter(torch.full((d_model,), layerscale_init))` vectors (`gamma_1`, `gamma_2`, and `gamma_ca` in decoder) multiplying each residual branch before addition.
   - `GroupedQueryAttention` (`lines 4074-4090, 4353-4355, 4532-4534`): when `learnable_head_temp=True`, replace the `head_temp` buffer with `self.log_head_temp = nn.Parameter(torch.zeros(1, n_heads, 1, 1))` and compute `ht = torch.exp(self.log_head_temp.clamp(-0.7, 0.7))` (remove the `_head_temp_is_unit()` skip when `self.training` so gradients always flow into `log_head_temp`).
   - `AspectNormalizedRoPE2D` (`line 1472`): when `learnable_rope2d_scale=True`, add `self.log_freq_scale_y = nn.Parameter(torch.zeros(1))` and `self.log_freq_scale_x = nn.Parameter(torch.zeros(1))` scaling `inv_freq_y` and `inv_freq_x` by `exp(clamp(..., -0.5, 0.5))`.
   - Checkpoint loader (`load_uni_weights_compat`): auto-initialize missing `gamma_*`, `log_head_temp`, `log_freq_scale_*` to exact identity (`1.0` / `0.0`) when warm-starting from an `iter31` checkpoint.
2. **`tmp-train/mvd/train_uni_v2.py`:**
   - Expose `--use-layerscale`, `--layerscale-init 1.0`, `--learnable-head-temp`, `--learnable-rope2d-scale`.
   - Route all new 1D/scalar parameters to the AdamW `no_decay` parameter group (`weight_decay = 0.0`, never Muon).
   - Log min/mean/max of `gamma`, `head_temp`, and `rope_scale_{y,x}` every `--log-every` steps.
3. **`tmp-train/mvd/export_uni_v2_onnx.py` (on promotion only):**
   - Fold `gamma_*` into adjacent output projection weights (`W_o`, `W_down`) and fold `exp(clamp(log_head_temp))` into `head_temp` / `W_q` at export time so exported Safari WebGPU & static NPU ONNX graphs incur **zero runtime op/latency overhead**.

---

## 3. Exact 4k-Step 4080S A/B Commands (`$0.00 / 0.00` Dec Colab CU)

Run the mandatory 20-step perf gate (`VRAM <= 13.8 GiB`, `data-wait <= 15%`) and Step-0 bit-exactness unit test first, then launch matched `4,000`-step Control vs. Treatment arms.

### Arm A — Control (`iter31` Baseline Architecture)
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
  --out-dir D:\tmp\exp-diff-03-ctrl
```

### Arm B — Treatment (Warm-Start-Safe `LayerScale=1.0` + Learnable `head_temp` + Learnable `RoPE2D` Scale)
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
  --use-layerscale --layerscale-init 1.0 --learnable-head-temp --learnable-rope2d-scale `
  --save-every-minutes 5.0 --log-every 25 --seed 42 `
  --out-dir D:\tmp\exp-diff-03-treat
```

### 5-Minute Checkpointing & Resume Plan
- Atomic `--save-every-minutes 5.0` saves both raw and EMA checkpoints.
- **Resume command:** Replace `--init-from ...` with `--resume D:\tmp\exp-diff-03-treat\uni_omr_v2_latest.pt`.
- **Early Health Check-In (3–5 min):** Verify `0` NaNs, `VRAM <= 13.8 GiB`, `gamma` staying within `[0.5, 1.5]` early on, and `head_temp` / `rope_scale` moving smoothly without boundary pinning.

---

## 4. Parity, Abort & Promotion Gates (`OMR-NorthStar v0.3`, `261p`, `24/24` NC)

### Parity & Early Abort Gates
- **Step-0 Bit-Exact Identity Test (CPU unit test before launch):** Loading `iter31` into the `EXP-DIFF-03` model with `--layerscale-init 1.0` must produce `max_abs_diff <= 1e-6` in FP32 logits vs. unmodified `UniOMRv2`.
- **Abort immediately** if:
  1. Any `NaN`/`Inf` in loss or gradients (`nonfinite_skips > 0`).
  2. `head_temp` hits `0.50` or `2.01` on `> 25%` of heads before step `1,000`, or `ce_loss` trails Control by `> +0.03` at step `2,000`.
  3. Step time overhead exceeds `+3.0%` vs. Control.

### Final Evaluation & Verdict Decision Tree
Evaluate both EMA checkpoints on **`OMR-NorthStar v0.3` (`261p`, `24/24` NC, `--no-strict-validate`)** with `--max-mem-tokens 8192 --gated-no-dewarp`:

- **PROMOTE (to `iter32` + ONNX weight-folding):**
  1. `OMR-NorthStar v0.3` **`>= +0.50 NS`** over Control (especially gains on dense multi-resolution `CDR`/`ALS` or `HWM`).
  2. `24/24` NC PASS (`0.0%` NMHR), `0` new truncations/`no_eos`, and W4A16 quantization degradation (`FP16 -> INT4` delta) `<= Control`.
- **ITERATE (Leave-One-Out):** If the combined bundle is `+0.10..+0.49` or shows mixed category movement, ablate `learnable_head_temp` vs. `LayerScale` vs. `learnable_rope2d_scale` individually (each is cleanly flag-gated).
- **DISCARD:** If `NS v0.3 < ctrl` or W4A16 quantization degrades `> 0.30 NS` due to outlier `gamma`/`head_temp` scales.

---

## 5. Expected Wall-Clock & Compute Budget

- **Throughput (Local RTX 4080 SUPER):** `~1.86 s/step` (`VRAM <= 13.7 GiB`).
- **Per-arm (`4,000` steps):** `~2.1 h`.
- **Total A/B (`2 × 4,000` steps + `2 ×` NorthStar v0.3 evals):** `~5.2 h` on Local RTX 4080 SUPER.
- **Cloud / Colab CU Cost:** **`$0.00 / 0.00 CU`** (100% Local RTX 4080 SUPER; preserves all `301.79` Dec Colab CU).
