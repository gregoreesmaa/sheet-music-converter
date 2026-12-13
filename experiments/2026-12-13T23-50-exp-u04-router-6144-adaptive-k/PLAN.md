# Experiment Plan: `EXP-U04` — Router `max_mem_tokens=6144` + Content-Adaptive Jittered `k_train` + Thin-Symbol Saliency (`0.75*max + 0.25*avg`, `p15`, Valid-Masked BCE, Real `train_ink_recall`)

- **Experiment ID:** `EXP-U04` (`2026-12-13T23-50-exp-u04-router-6144-adaptive-k`)
- **Idea Source:** Idea 15
- **Verdict:** **`GOAHEAD -> EXPERIMENT`** (20-step VRAM/perf gate + 500-step matched A/B from `iter30_s2 step8000` EMA before promoting into `iter31`)
- **Date:** `2026-12-13`
- **Hardware:** Local **RTX 4080 SUPER (`16 GB` WDDM, `$0.00 / 0.00` Dec Colab CU)**
- **Checkpoint Compatibility:** **100% `strict=True` (`550/550` tensors)** compatible with `D:\tmp\uniomr-144m-v3-run1\uni_omr_v2_ema_step8000.pt` (zero new parameters, zero shape changes; all behavioral knobs opt-in via `UniOMRv2Config` fields with legacy defaults `0.5`, `0.10`, `False`).

---

## 1. Motivation & Forensic Diagnosis

1. **Silent `<= 4096` CLI Clamp (`train_uni_v2.py:278-280`):**
   - `_build_cfg_from_args()` currently clamps `v3_rebalanced_140m` to `max_mem_tokens = 4096` even when `--max-mem-tokens 6144` is explicitly passed.
   - Under `PatchMerger1x2` (`stride=(8,16)`), a `1280×960` page produces `N = 9,600` patches (`4096` keeps only `42.6%`), and a `1664×1152` eval/B2 page produces `N = 14,976` patches (`4096` keeps only `27.3%`). Meanwhile `eval_uni_northstar_infer.py` defaults to `--max-mem-tokens 8192`. Lifting the clamp to `6144` closes the train/eval token-budget gap on dense multi-system HWM/CDR pages.
2. **Train vs. Eval Routing Mismatch (`InkTokenRouterV2.forward`):**
   - Training currently fixes `k_train = min(ceil(N * max_keep_ratio), max_k)` (`75%` or hard cap), whereas eval dynamically chooses `k_dyn = clamp(above(p_bg + thr), k_min, k_max)`.
   - Content-adaptive jittered `k_train` (`k_dyn * U(0.85, 1.25)` clamped to `[k_min, min(k_max, max_k)]`) aligns the training memory-length distribution with eval AND offsets `max_mem_tokens=6144` VRAM/compute cost on sparse pages.
3. **Thin-Symbol Saliency & `p15` Background Floor:**
   - `0.5 * ink_max + 0.5 * ink_avg` under-weights small/thin symbols (augmentation/staccato dots, ledger lines, hairline slurs, faint pencil accidentals) inside `8×16 = 128 px` patches. Shifting to `0.75 * ink_max + 0.25 * ink_avg` raises thin-symbol recall, while moving the background percentile from `p10` to `p15` prevents shadowed/vignetted photo margins from collapsing the floor and bloating `k_dyn`.
   - **Why A/B instead of blind merge:** `0.75 * max` can also amplify single-pixel foxing/JPEG noise on aged HWM/RWP scans, and `p15` could clip faint pencil ink on sparse pages. A 500-step A/B directly tests net `NorthStar v0.3` impact.
4. **Two Pure Bugfixes Included:**
   - **Valid-masked saliency BCE (`uni_omr_v2.py:6962-6965`):** Masks BCE to `valid_grid` on right/bottom-padded canvases so padded zero cells no longer contribute constant `ln(2)` and dilute valid-pixel gradients.
   - **Sync-free real `train_ink_recall`:** Replaces hardcoded `1.0` during training (and padded eval) with a detached 0-D GPU tensor `ink_recall_tensor` accumulated into `_acc_keys` with zero per-microbatch CUDA-CPU syncs.

---

## 2. Stage 1 — Mandatory 20-Step VRAM & Perf Gate (`~1 min`, `$0 / 0 CU`)

Run **before** launching the 500-step A/B (per `.agents/skills/optimize-training-perf/SKILL.md`):

```powershell
.\.venv\Scripts\python.exe -u tmp-train\mvd\train_uni_v2.py `
  --preset v3_rebalanced_140m `
  --init-from D:\tmp\uniomr-144m-v3-run1\uni_omr_v2_ema_step8000.pt `
  --fullpage-manifest D:\tmp\uni_fullpage_v3_140m_v5.jsonl `
  --out-dir D:\tmp\exp-u04-perf-gate `
  --steps 20 --batch-size 1 --grad-accum 8 `
  --optimizer muon --lr 1e-4 --lr-schedule cosine --warmup-steps 5 `
  --no-cudnn --grad-checkpoint --mixstyle-prob 0.0 `
  --fullpage-max-dim 1280 --max-image-repeats 4 `
  --max-mem-tokens 6144 --adaptive-k-train `
  --router-ink-max-weight 0.75 --router-bg-percentile 0.15 `
  --perf-gate-steps 20 --log-every 5
```

### Stage-1 Pass Criteria (ALL mandatory)
| Metric | Gate Threshold | Baseline (`iter30_s2` @ `4096`) |
|---|---|---|
| Peak VRAM (Windows WDDM) | `<= 13.8 GiB` (`14,131 MiB`) | `5.44 GiB` (`5,566.7 MiB`) |
| Mean step time (`bs=1, ga=8`) | `<= 3.00 s/step` (`<= +30%` vs baseline) | `2.323 s/step` |
| Data-load wait | `<= 15.0%` | `0.2%` |
| `nonfinite_skips` | `== 0` | `0` |
| `train_ink_recall` (steps 10–20) | `>= 0.96` (real tensor, NOT constant `1.000`) | *(previously dummy `1.0`)* |

- **Fallback if VRAM > `13.8 GiB` or step time > `3.00 s/step`:** Re-run Stage 1 with `--max-mem-tokens 5120` before Stage 2.

---

## 3. Stage 2 — Controlled 500-Step Matched A/B Gate (`~20 min/arm`, `$0 / 0 CU`)

Both arms start from the **exact same checkpoint** (`D:\tmp\uniomr-144m-v3-run1\uni_omr_v2_ema_step8000.pt`), **exact same dataset** (`D:\tmp\uni_fullpage_v3_140m_v5.jsonl`), **exact same seed (`--seed 42`)**, and **exact same schedule** (`500` optimizer steps, `bs=1, ga=8`, Muon+AdamW `lr=1e-4`, cosine decay to `1e-5`, `--warmup-steps 50`, `--gpu-ema-decay 0.99`, `--no-cudnn --grad-checkpoint --fullpage-max-dim 1280`, pure SFT without KD so router effects are unconfounded):

### Control Arm (`exp-u04-ctrl`, legacy router)
```powershell
.\.venv\Scripts\python.exe -u tmp-train\mvd\train_uni_v2.py `
  --preset v3_rebalanced_140m `
  --init-from D:\tmp\uniomr-144m-v3-run1\uni_omr_v2_ema_step8000.pt `
  --fullpage-manifest D:\tmp\uni_fullpage_v3_140m_v5.jsonl `
  --out-dir D:\tmp\exp-u04-ctrl `
  --steps 500 --batch-size 1 --grad-accum 8 --seed 42 `
  --optimizer muon --lr 1e-4 --lr-schedule cosine --warmup-steps 50 --min-lr-ratio 0.1 `
  --gpu-ema-decay 0.99 --no-cudnn --grad-checkpoint --mixstyle-prob 0.0 `
  --fullpage-max-dim 1280 --max-image-repeats 4 `
  --max-mem-tokens 4096 --no-adaptive-k-train `
  --router-ink-max-weight 0.50 --router-bg-percentile 0.10 `
  --log-every 25
```

### Treatment Arm (`exp-u04-treat`, Idea 15 full)
```powershell
.\.venv\Scripts\python.exe -u tmp-train\mvd\train_uni_v2.py `
  --preset v3_rebalanced_140m `
  --init-from D:\tmp\uniomr-144m-v3-run1\uni_omr_v2_ema_step8000.pt `
  --fullpage-manifest D:\tmp\uni_fullpage_v3_140m_v5.jsonl `
  --out-dir D:\tmp\exp-u04-treat `
  --steps 500 --batch-size 1 --grad-accum 8 --seed 42 `
  --optimizer muon --lr 1e-4 --lr-schedule cosine --warmup-steps 50 --min-lr-ratio 0.1 `
  --gpu-ema-decay 0.99 --no-cudnn --grad-checkpoint --mixstyle-prob 0.0 `
  --fullpage-max-dim 1280 --max-image-repeats 4 `
  --max-mem-tokens 6144 --adaptive-k-train `
  --router-ink-max-weight 0.75 --router-bg-percentile 0.15 `
  --log-every 25
```

---

## 4. Evaluation & Promotion Gate (Sole Canonical Benchmark: `OMR-NorthStar v0.3`)

Evaluate both `exp-u04-ctrl\uni_omr_v2_ema_latest.pt` and `exp-u04-treat\uni_omr_v2_ema_latest.pt` on **`OMR-NorthStar v0.3` (`261p`, `24/24` NC, `--no-strict-validate`)** using identical eval flags (`--max-mem-tokens 8192 --gated-no-dewarp`).

### Promotion Criteria (`PROMOTE -> iter31` vs `DISCARD` / `SPLIT-PROMOTE`)
- **PROMOTE FULL Idea 15 to `iter31`** if ALL hold vs `exp-u04-ctrl`:
  1. `NS v0.3` delta `>= +0.50` (or `>= +0.00` with `HWM Q >= +1.50` and `CFR_max <= ctrl`).
  2. `24/24` NC PASS (`0.0%` NMHR), `0` trunc / `0` no_eos regressions.
  3. `S_expr` (thin dots/accidentals/slurs) `>= ctrl - 0.002` and `HWM CFR <= ctrl`.
  4. `train_ink_recall >= 0.96` on treatment arm and eval `mean_compression_x` does not collapse (`n_out` stays bounded on sparse pages).
- **SPLIT-PROMOTE (bugfixes + `6144` + `adaptive_k_train` only)** if `0.75*max + 0.25*avg` or `p15` causes HWM/RWP noise regression (`RWP` or `HWM` drops `> 0.5`): keep the 3 zero-risk fixes (lift `<=4096` clamp, valid-masked BCE, sync-free `train_ink_recall`) + re-test `max_mem_tokens=6144` + `adaptive_k_train` at legacy `0.5 / p10`.
- **ONNX Parity Requirement on Promotion:** Apply the companion `export_uni_v2_onnx.py` hunk (reading `r.ink_max_weight` and `r.bg_percentile`) before exporting any `iter31` WebGPU/NPU bundle.
