# Experiment Plan: `exp-u02-dynamic-bs-selective-ckpt` (Idea 13)

- **Experiment ID:** `2026-12-13T23-50-exp-u02-dynamic-bs-selective-ckpt`
- **Date:** `2026-12-13`
- **Verdict:** **`GOAHEAD -> CHANGE`** (pure systems/throughput optimization — zero model, loss, vocab, or effective-batch-size change; gated by mandatory 20-step perf+VRAM `<= 13.5 GiB` + gradient-cosine `>= 0.999` parity gate before `iter31`)
- **Hardware:** Local **RTX 4080 SUPER (`16 GB` WDDM, `$0.00 / 0.00` Dec Colab CU)**
- **Target Model:** `UniOMR-144M` (`v3_rebalanced_140m`, `d_model=640`, `ax=0, gl=8, dec=12`, `max_mem_tokens=4096`, `750+259=1009` fused vocab) + online frozen `iter29_s2` BF16 KD (`--kd-prob 0.35`, `--teacher-drop-step 6000`)
- **Warm-Start / Dataset:** `D:\tmp\v3_140m_step0.pt` (or `iter30_s2` EMA) on `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`58,352` rows, `audit_hw_variance.py --strict --v5-10d` `EXIT 0`)
- **Patch Spec:** `C:\Users\grego\.gemini\antigravity-cli\brain\d8495aed-74ab-4ac9-9003-85efce31b0cb\scratch\idea_13_patch.md` (5 opt-in `Target`/`Replacement` hunks for `tmp-train/mvd/train_uni_v2.py`; zero edits to `uni_omr.py` or `uni_omr_v2.py`)

---

## 1. Root-Cause Diagnosis (Code & Measured Baseline)

Measured `iter30_s2` 20-step perf gate on Local RTX 4080 SUPER (`optimize-training-perf/SKILL.md` §3):
- **Baseline:** `bs=1, ga=8` (`eff_bs=8`), `--no-cudnn`, `--grad-checkpoint`, `1280px`, BF16 -> **`0.430 steps/s` (`2.323 s/step`)**, `data_wait = 0.2%`, **Peak VRAM = `5.44 GiB`** (`5,566.7 MiB` vs `13.8 GiB` Windows WDDM ceiling -> **`8.36 GiB` idle VRAM**).

Two compounding bottlenecks verified in `train_uni_v2.py` + `uni_omr_v2.py` + `uni_omr.py`:
1. **Fixed `batch_size=1, grad_accum=8` (`iter_recipe.py:74`):**
   - `AsyncThreadPrefetcher` (`uni_omr.py:7726`) disables 2D `(aspect, length)` bucketing whenever `batch_size < 2`.
   - Every optimizer step launches 8 separate `B=1` micro-batches, underutilizing RTX 4080S Tensor Cores on short/medium pages (`T <= 1400`) and paying 8x Python dispatch + grad-accum overhead.
2. **Over-conservative `< 20 GB` `grad_checkpoint` thresholds (`uni_omr_v2.py:418-427, 1375, 2906, 5613`):**
   - RTX 4080S (`15.99 GiB < 20.0`) falls into `(global_thr=2048, dec_full_thr=1024, dec_ffn_thr=512)`, and `AnisotropicMusicBackbone` checkpoints stages 2/3/4 unconditionally whenever `grad_checkpoint=True`.
   - On `UniOMR-144M` (`1280px`, `4096` mem tokens), this recomputes **100%** of backbone, global encoder, and decoder layers (~25–35% backward compute tax) despite using only `5.44 GiB` peak VRAM.

---

## 2. Proposed Change (100% Opt-In in `train_uni_v2.py`)

1. **Dynamic-BS 2D `(aspect, length)` Prefetcher (`--dynamic-bs-max 4`, `--dynamic-bs-max-bytes 14000`):**
   - Subclasses `AsyncThreadPrefetcher` directly in `train_uni_v2.py` (`Dynamic2DBatchPrefetcher`).
   - Activates 2D `(aspect, bekern_bytes)` bucketing with `<= 1` `neg_control` per micro-batch even when `--batch-size 1`.
   - Greedily packs micro-batches `B ∈ {1..4}` subject to `B * max_bytes_in_batch <= 14000` (~4,000 effective batch tokens for `bekern-full`), then bin-packs micro-batches into **exact-sum `target_eff_bs`** (`batch_size * grad_accum = 8`) step-groups so `sum(b_i) == 8` on 99.99% of steps (with `torch._foreach_mul_` remainder guard on epoch boundaries).
   - Each micro-batch backward is sample-weighted by `b_i / target_eff_bs`, preserving exact effective batch size and LR/WD/Muon/EMA schedule equivalence.
2. **3-Tier Per-Micro-Batch Selective `grad_checkpoint` (`--selective-grad-checkpoint`):**
   - Dynamically sets `model.backbone.grad_checkpoint` and `model.cfg.grad_checkpoint` per micro-batch (always restored in `finally:` so saved checkpoints preserve the original `cfg.grad_checkpoint`):
     - **Tier 0 (No ckpt):** `B*H*W <= 2_800_000` AND `B*T <= 2560` -> `backbone=False, cfg=False` (max speed).
     - **Tier 1 (Backbone-only ckpt):** `2_800_000 < B*H*W <= 4_200_000` AND `B*T <= 2560` -> `backbone=True, cfg=False`.
     - **Tier 2 (Full selective ckpt):** `B*T > 2560` OR `B*H*W > 4_200_000` OR OOM ratchet tripped -> `backbone=True, cfg=True` (permanent ratchet-down on any CUDA OOM skip).

**Expected Speedup:** `+45% to +75%` on Local RTX 4080 SUPER (`0.430 steps/s` -> **`0.62–0.75 steps/s`**, cutting a `12k`-step `iter31` run from `~7.7h` to **`~4.4–5.4h`** at `$0 / 0 CU`).

---

## 3. Mandatory Pre-`iter31` Validation Protocol

### Gate A — Unit & Gradient-Cosine Parity Gate (CPU FP32 + CUDA BF16)

Run BEFORE the 20-step GPU perf gate (after applying `idea_13_patch.md` to `train_uni_v2.py`):

1. **Existing unit suite:**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest tmp-train/mvd/test_train_uni_v2.py -q
   ```
   **Pass:** 100% green, zero regressions.
2. **Selective `grad_checkpoint` Gradient-Cosine Parity (fixed-seed `UniOMRv2Net` `v3_rebalanced_140m` or `small_45m`, identical batch, BF16 on CUDA):**
   - Run 1 forward+backward with `backbone.grad_checkpoint=True, cfg.grad_checkpoint=True` (reference).
   - Run 1 forward+backward with Tier 0 (`False, False`) and Tier 1 (`True, False`) on the exact same batch (`torch.manual_seed(42)`).
   - Flatten all trainable parameter `.grad` tensors into a single FP32 vector and compute `F.cosine_similarity(g_opt, g_ref, dim=0)`.
   - **Pass thresholds (non-negotiable):**
     - Relative loss diff `<= 1e-3` (BF16) / `<= 1e-5` (FP32)
     - Global gradient cosine similarity **`>= 0.999`** (BF16) / **`>= 0.9999`** (FP32)
     - Zero `NaN`/`Inf` gradients across all parameters
     - `model.cfg.grad_checkpoint` and `model.backbone.grad_checkpoint` restored to original values after step
3. **Dynamic-BS Exact-`eff_bs` & `neg_control` Invariant Test (CPU):**
   - Construct `Dynamic2DBatchPrefetcher` over a 64-item synthetic dataset with mixed `sample_bytes` (`0` = `neg_control`, `800..6000` = positive) and `target_eff_bs=8, max_batch_size=4, max_batch_bytes=14000`.
   - Assert over 2 full epochs:
     - Every batch has `1 <= len(b) <= 4` and at most 1 `neg_control` (`sample_bytes == 0`) item.
     - Every complete step-group sums to **exact `target_eff_bs = 8`**.
     - Sample-weighted accumulated gradient (`sum_i (b_i / 8) * grad_i`) on equal-length batches matches `B=1 x ga=8` with cosine **`>= 0.9999`** (FP32).

### Gate B — Mandatory 20-Step Perf + VRAM Gate on Local RTX 4080 SUPER

Run 20 optimizer steps (discarding steps 1–5 warmup, measuring steps 6–20) with `--perf-gate` on the exact `iter30_s2` / `iter31` workload:

```powershell
$env:TMP="D:\tmp"; $env:TEMP="D:\tmp"
.\.venv\Scripts\python.exe -u tmp-train/mvd/train_uni_v2.py `
  --preset v3_rebalanced_140m `
  --init-from D:\tmp\v3_140m_step0.pt `
  --teacher-ckpt D:\tmp\iter29-milestones\step_004000_ema.pt `
  --kd-prob 0.35 --teacher-drop-step 6000 `
  --curriculum fullpage `
  --fullpage-manifest D:\tmp\uni_fullpage_v3_140m_v5.jsonl `
  --stratified-preset v13_iter29 --max-image-repeats 4 `
  --batch-size 1 --grad-accum 8 `
  --dynamic-bs-max 4 --dynamic-bs-max-bytes 14000 `
  --selective-grad-checkpoint `
  --selective-ckpt-px-thr 2800000 --selective-ckpt-full-px-thr 4200000 --selective-ckpt-bt-thr 2560 `
  --fullpage-max-dim 1280 --max-mem-tokens 4096 --max-seq-len 4096 `
  --fixed-hw-buckets --no-cudnn --grad-checkpoint --bf16 `
  --mixstyle-prob 0.0 --num-workers 0 --prefetch-threads 4 `
  --steps 20 --eval-every 999999 --save-every-minutes 999 `
  --perf-gate --out-dir D:\tmp\exp-u02-dynbs-perf-gate
```

#### Hard Pass / Fail Thresholds (Steps 6–20)

| Metric | Baseline (`iter30_s2`) | Pass Threshold | Hard Fail / Fallback Action |
|---|---|---|---|
| **Mean `steps/s`** | `0.430 steps/s` (`2.323 s/step`) | **`>= 0.60 steps/s`** (`+40%` min; target `0.62–0.75`) | `< 0.55 steps/s` -> inspect Tier 0/1/2 hit rates |
| **Peak CUDA VRAM** | `5.44 GiB` | **`<= 13.50 GiB`** (`<= 13,824 MiB`, strict margin under `13.8 GiB` WDDM cliff) | **`> 13.50 GiB`** -> tighten `--selective-ckpt-bt-thr 2048` and `--dynamic-bs-max-bytes 11000`, re-run 20-step gate |
| **Data-load wait %** | `0.2%` | **`<= 15.0%`** | `> 15%` -> bump `--prefetch-threads 6` |
| **OOM / Non-finite skips** | `0` | **`0`** | `> 0` -> lower `--selective-ckpt-px-thr` / `--dynamic-bs-max-bytes`, re-verify |
| **Grad norm stability** | `max <= 10.24` | Within `1.5x` of baseline, zero spikes/NaNs | Divergence -> revert dynamic-BS, keep selective-ckpt only |

### Gate C — Post-Pass Integration

1. Update `.agents/skills/optimize-training-perf/SKILL.md` §3 Empirical Speed Ledger with the measured 20-step `steps/s`, peak VRAM (`GiB`), and `data_wait %`.
2. Write `OUTCOME.md` in `experiments/2026-12-13T23-50-exp-u02-dynamic-bs-selective-ckpt/`.
3. Commit and push `train_uni_v2.py` + unit tests + `SKILL.md` before launching `iter31`.
