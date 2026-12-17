---
name: optimize-training-perf
description: Mandatory pre-launch training performance gate and 3-axis optimization playbook for sheet-music-converter. MUST activate BEFORE launching any flagship `iter` training run (Local RTX 4080 SUPER, Colab A100/H100/L4, or multi-hour ablation) to pass the 20-step perf gate, verify hardware-tier profiles, and enforce numerical/gradient parity before committing GPU hours.
---

# Optimize Training Perf — Mandatory Pre-Launch Performance Gate

**Trigger (MANDATORY):** Activate this skill **BEFORE** committing to or launching ANY flagship `iter` training run (`Iter 16+`, `s1_strip` / `s2_full`, or any `>= 4k`-step local/cloud GPU run). Never burn 10–40 hours of GPU compute on an unprofiled data pipeline, silent cuDNN stall, or underutilized batch shape.

Cross-references:
- Experiment lifecycle & pre-launch checklist: `.agents/skills/running-an-experiment/SKILL.md`
- Cloud routing & H100 > A100 > Local fallback: `.agents/skills/test-in-cloud/SKILL.md`
- Platform profiles & recipe builder: `tmp-train/mvd/iter_recipe.py`

---

## 1. Mandatory Pre-Launch 20-Step Perf Gate

Before launching any 24k–64k flagship run (or after changing data loading, augmentations, model architecture, losses, optimizer, or `PlatformProfile`), run a **20-step warm benchmark** (discarding steps 1–5 for warmup/allocator stabilization; measuring steps 6–20) on the target hardware tier and record all 6 metrics in the experiment's `PLAN.md`:

| Metric | How to Measure | Pass Threshold | Hard Fail / Fix First |
|---|---|---|---|
| **`steps/s`** | Wall-clock optimizer steps/sec (steps 6–20) | Meets or beats Empirical Speed Ledger target for tier | Regression `> 10%` vs tier baseline |
| **`samples/s`** | `steps/s × batch_size × grad_accum` | Monotonic with tier compute | Drops after a code/recipe edit |
| **`tokens/s`** | Total non-pad decoder target tokens/sec | Logged for apples-to-apples seq-len comparison | Unexplained drop vs baseline |
| **Data-load wait %** | `t_data / t_step × 100` (time blocked on `next(iter)`) | **`<= 15%`** | **`> 15%`** → fix Axis 1 before launching |
| **GPU util %** | `nvidia-smi` / `torch.cuda.Event` busy fraction | **`>= 85%`** | **`< 85%`** → fix Axis 1 or Axis 3 before launching |
| **Peak VRAM** | `torch.cuda.max_memory_allocated()` + `reserved` | **Windows 4080S: `<= 13.8 GB`**; **A100-40GB: `<= 36 GB`**; **H100-80GB: `<= 72 GB`** | **`> 13.8 GB` on Windows 4080S** (WDDM silently swaps to system RAM!) |

**Gate Rule:** If ANY metric hits **Hard Fail**, **DO NOT launch the full run**. Diagnose along the 3 axes below, fix, pass the Parity Gate (§4), and re-run the 20-step perf gate until GREEN. Also confirm **Hyperparameter Discipline** before launch: any newly added continuous hyperparameters were evaluated for differentiable parameterization first, and active HPO (`--online-hpo-every > 0`, `DeficitJitController`, and/or post-training HPO) is wired and verified active in the training session.

---

## 2. 3-Axis Optimization Checklist

### Axis 1 — DataLoader / Augmentation / Collate CPU Pipeline
- **Zero-starvation prefetching:**
  - **Windows (`local`):** Use `num_workers=0` + `prefetch_threads=4..6` (`AsyncThreadPrefetcher`) so there is zero `spawn` respawn/pickle overhead and `pin_memory=False` (never call `pin_memory()` inside background threads on Windows WDDM — `cudaHostAlloc` takes a global CUDA driver lock and stalls the GPU thread).
  - **Linux (`colab_*`):** Use `num_workers > 0` with `persistent_workers=True`, `prefetch_factor=2..4`, `pin_memory=True`, and `prefetch_threads=0` (avoid dead flags). In `mixed` curriculum, do **not** oversubscribe vCPUs by giving all 3 DataLoaders (`strip`, `hw_strip`, `fullpage`) full worker counts; cap auxiliary strip loaders to `<= 2` workers.
- **Image decode & augmentation hygiene:**
  - Keep images `uint8` across IPC/collate (`return_uint8=True`) and normalize/cast to `BF16` on GPU (`non_blocking=True` on pinned Linux tensors).
  - Profile CPU-heavy augmentations (`rism_fda`, `rism_adain`, geometric warps, PIL resize); hoist invariant precomputations, avoid redundant RGB/grayscale round-trips, and move pure-tensor ops to GPU when bit-compatible.
- **Collate & bucket efficiency:**
  - Keep `--fixed-hw-buckets` enabled on multi-scale runs so `(H, W)` shapes stay finite and aspect-length bucketing minimizes padding waste.
  - Ensure no per-step disk stat/glob or JSON re-parsing inside `__getitem__`.

### Axis 2 — Forward / Loss / KD / MTP / Muon Compute & Memory
- **Attention & precision:**
  - Always use `--bf16` on Ampere/Ada/Hopper (`cc >= 8.0`) with TF32 matmuls enabled.
  - Keep `EFFICIENT_ATTENTION` (CUTLASS) on Windows/Ampere/Ada; allow FlashAttention-2 on Linux `cc >= 8.0` and cuDNN SDPA only on Linux Hopper (`cc >= 9.0`).
- **Auxiliary heads, KD & MTP:**
  - Gate KD (`--kd-prob`, `--kd-stop-frac`, `--teacher-max-dim 1024`) and run teacher forward under `torch.inference_mode()` + `BF16` autocast; drop all KD flags when `--teacher-ckpt` is unset.
  - Avoid redundant full-vocab `[B, T, V]` FP32 materializations in CE / label-smoothing / MTP / BD3-repair / state-expr-struct loss weighting; fuse or chunk where possible.
- **Optimizer & EMA:**
  - Use fused AdamW (`fused=True` on CUDA) for non-Muon params; batch/amortize Newton-Schulz orthogonalization in Muon where numerically equivalent.
  - Keep GPU-resident EMA (`--gpu-ema-every 5` on long runs) with in-place `lerp_` / `_foreach_lerp_` rather than Python per-parameter loops.
  - Avoid per-step `.item()` / `torch.cuda.synchronize()` calls outside `--log-every` boundaries!

### Axis 3 — Hardware-Tier Tuning (`iter_recipe.py` `PlatformProfile`)
- **Windows RTX 4080 SUPER (16 GB, Ada SM 8.9):**
  - **MANDATORY:** `--no-cudnn`, NCHW (NEVER `--channels-last` — Windows cuDNN 9.10 spends `~5.12 s` per unseen `(H, W)` shape recompiling `convolution_backward`, a **33.3×** slowdown; `train_uni_v2.py` now enforces this guard on Windows).
  - Keep CUTLASS `EFFICIENT_ATTENTION` (NEVER force `CUDNN_ATTENTION`, **49×** slowdown).
  - Keep `fullpage_max_dim <= 1280`, `batch_size=1`, peak VRAM **`<= 13.8 GB`** (WDDM swap cliff).
  - Keep `TMP`/`TEMP` on `D:\tmp` (`C:\Users\grego\projects` is on `D:` while `C:` holds dynamic `pagefile.sys`).
  - Launch with `.\.venv\Scripts\python.exe -u` (unbuffered stdout).
- **Linux Colab A100 (40 GB, Ampere SM 8.0):**
  - Keep `--channels-last` **OFF** (causes fused-Adam resume crash on Colab; enforced by `iter_recipe.py`).
  - Linux cuDNN + `--fixed-hw-buckets` (`cudnn.benchmark = True`) is fast — do NOT pass `--no-cudnn`.
  - Saturate with `bs=4, ga=4` (`eff_bs=16`), `max_dim=1536`, and scaled `strip_batch_size >= 8`.
- **Linux Colab H100 (80 GB, Hopper SM 9.0):**
  - Keep `--channels-last` **OFF**; keep Flash + cuDNN SDPA enabled (`cc >= 9.0`).
  - Saturate with `bs=8, ga=2` (`eff_bs=16`), `max_dim=1536`, `strip_batch_size >= 16`.
  - Evaluate **selective or disabled `--grad-checkpoint`** (`grad_checkpoint=False` if 20-step peak VRAM `<= 72 GB` — saves ~20–30% encoder+decoder recomputation FLOPs) and **`torch.compile`** (dynamic/bucketed blocks, verified against Parity Gate).
- **Linux Colab L4 (24 GB, Ada SM 8.9):**
  - Start at `bs=1, ga=16` (or benchmark `bs=2, ga=8` in 20-step gate if VRAM `<= 21 GB`).

---

## 3. Empirical Speed Ledger

**Mandatory Sync Rule:** Whenever a 20-step perf gate or flagship/ablation run establishes a new measured throughput (`steps/s`, VRAM, GPU util), update this table AND commit+push **immediately** — never leave measured speeds only in chat!

| Hardware Tier | Precision & Flags | Eff. Batch (`bs × ga`) | Baseline (`iter15` / `iter16a` / `iter16b`) | Target (Pre-Launch Goal) | Notes |
|---|---|---|---|---|---|
| **Local RTX 4080 SUPER** (Win11, 16 GB) | BF16, NCHW, `--no-cudnn`, `1280px` (`4096 tok`) | `1 × 8 = 8` (or `1 × 16 = 16`) | `0.25` → `0.45–0.53` → **`0.542 steps/s`** (`iter16b`) | `>= 0.55 steps/s` (`eff_bs=8`) | `11.3–12.5 GB <= 13.8 GB` (`AsyncThreadPrefetcher` + fused CE); `1536px` also verified `<= 13.8 GB` |
| **Local RTX 4080 SUPER (`UniOMR-144M` + KD)** (Win11, 16 GB) | BF16, NCHW, `--no-cudnn`, `--grad-checkpoint`, `1280px` (`4096 mem tok`, `750+259=1009` vocab + online `iter29_s2` BF16 KD) | `1 × 8 = 8` | **`0.430 steps/s` (`2.323 s/step`, 2026-12-13)** | `>= 0.40 steps/s` (`eff_bs=8`) | **`5.44 GiB <= 13.8 GB`**, `data_wait = 0.2%`, `nonfinite_skips = 0` (`12k` steps `~7.7h`, `$0 / 0 CU`) |
| **Local RTX 4080 SUPER (`iter32` `UniOMR-144M` + KD + JIT Rust `doc-photo-degrade` + `EXP-DIFF-01..03`)** (Win11, 16 GB) | BF16, NCHW, `--no-cudnn`, `--grad-checkpoint`, `1024→1536px`, `prefetch_threads=6`, `--online-rust-degrade` (`variance_v5` + `camera-only`), `iter29_s2` KD + `KL-Lock` | `1 × 8 = 8` | **`0.387 steps/s` (`2.584 s/step`, 2026-12-14)** | `>= 0.35 steps/s` (`eff_bs=8`, `1536px` + JIT Rust) | **`5.09 GiB <= 13.8 GB`**, **`data_wait = 0.2%`**, `nonfinite_skips = 0` (`10k` steps `~7.2h`, `$0 / 0 CU`) |
| **Local RTX 4080 SUPER (`iter33` `UniOMR-144M` + Infinite Async JIT Render `88.8k` + JIT Rust `doc-photo-degrade` + Hardcoded RLVR)** (Win11, 16 GB) | BF16, NCHW, `--no-cudnn`, `--grad-checkpoint`, `1536px`, `prefetch_threads=4`, `--online-jit-render` (`2` workers, `Verovio`+`hw_sim`), `--online-rust-degrade` (`variance_v5` + `camera-only`), `EXP-DIFF-01..03` | `1 × 8 = 8` | **`0.398 steps/s` (`2.514 s/step`, 2026-12-15)** | `>= 0.35 steps/s` (`eff_bs=8`, `1536px` + JIT Render + JIT Rust) | **`4.67 GiB <= 13.8 GB`**, **`data_wait = 0.2%`**, `nonfinite_skips = 0`, `71` live renders (`33 Verovio`, `38 hw_sim`) in 20 steps (`6k` SFT + `120` RLVR `~5.8h`, `$0 / 0 CU`) |
| **Colab A100** (Linux, 40 GB) | BF16, NCHW, cuDNN+buckets, `1536px` (`4096 tok`) | `4 × 4 = 16` | `0.46` (`iter16a`) → **`0.50 steps/s`** (`iter16b`) | **`>= 0.70 steps/s`** | Beats `iter16a` `0.46` despite longer `4096`-tok context; cut DataLoader oversubscription + scale strip bs for `>= 0.70` |
| **Colab H100** (Linux, 80 GB) | BF16, NCHW, cuDNN+Flash+Hopper SDPA, `1536px` | `8 × 2 = 16` | *(TBD — record first 20-step gate)* | **`>= 1.50 steps/s`** | Test `grad_checkpoint=False` + `torch.compile` within `<= 72 GB` VRAM |
| **Colab L4** (Linux, 24 GB) | BF16, NCHW, cuDNN+buckets, `1536px` | `1 × 16 = 16` | *(TBD)* | `>= 0.18 steps/s` | Test `bs=2, ga=8` within `<= 21 GB` VRAM |

---

## 4. Parity Gate (Non-Negotiable)

**Every performance optimization MUST pass numerical + gradient parity unit tests on CPU (and/or 20-step GPU smoke) BEFORE launch:**

1. **Forward Numerical Parity:** Optimized path vs reference path on identical fixed-seed batch matches within:
   - FP32: `max_abs_diff <= 1e-5` (or `rtol=1e-4, atol=1e-5`)
   - BF16: `max_abs_diff <= 2e-2` and relative loss diff `<= 1e-3`
2. **Backward Gradient Parity:** All trainable parameter `.grad` tensors exist, are finite (zero `NaN`/`Inf`), and match reference gradients within dtype tolerance (cosine similarity `>= 0.9999` in FP32, `>= 0.999` in BF16).
3. **Checkpoint & Resume Parity:** Save → reload (`--resume`) succeeds with zero optimizer-state / memory-format crashes (specifically catching `--channels-last` / fused-Adam mismatches) and reproduces identical next-step loss.
4. **Determinism & Safety:** `iter_recipe.py` denylist checks pass (`0` eval/quarantined path leaks), and all existing `pytest` unit tests stay green before `git commit && git push`.

---

## 5. Empirical Learnings & Gotchas

- **[2026-11-30] `iter_recipe.py` `local` `num_workers=2` bypassed `AsyncThreadPrefetcher`:** `train_uni_v2.py` only enables `AsyncThreadPrefetcher` when `prefetch_threads > 0 and args.num_workers == 0`. Setting `num_workers=2` on Windows forced `spawn` DataLoader without `persistent_workers` AND turned on `pin_memory=True` on Windows WDDM, while `prefetch_threads=4` still clamped `torch.set_num_threads(1)`.
- **[2026-11-30] `mixed` curriculum 3× worker multiplication on Colab:** `strip`, `hw_strip`, and `fullpage` loaders each receive `num_workers` with `persistent_workers=True, prefetch_factor=4`, spawning `18` persistent workers on A100 (`num_workers=6`) and `24` on H100 (`num_workers=8`).
- **[2026-12-03] Colab A100 Rounds 1–4 Speed Stack (`b1a0fac` + `37d3ff9`) measured `3.15×` end-to-end speedup (`0.100 -> 0.315 steps/s`, `3.17 s/step` on `iter22_s2`, `bs=2, ga=8`, `aniso-patch-merger`, `6144` mem tok, `4096` seq, `747`-vocab `bekern-full`):** Disabling `--torch-compile` (`overrides: ["torch-compile=false"]`) eliminated a reproducible `>13m` step-1 Inductor stall across 31 submodules on variable-shape multi-scale A100 batches while retaining 100% of Triton CE, cross-batch L3 packing, FlashAttention-2 Diff+CoordKey pad, BF16 GroupNorm (`-1 GB/sample`), `-1.6 GB` Muon VRAM, and zero-OOM stability.
- **[2026-12-05] Windows disk layout & `train_uni_v2.py` cuDNN guard:** `C:\Users\grego\projects` is on `D:` while `C:` holds Windows' dynamic `pagefile.sys` — keep `TMP`/`TEMP` on `D:\tmp` so temp files never starve `C:`. `train_uni_v2.py` now enforces the `--no-cudnn` + NCHW guard on Windows automatically; still verify both flags in 20-step perf gates.
- *(Amend this section immediately whenever any agent discovers a new perf bottleneck, profiler trap, or throughput win!)*

---

## 6. v17 Unbypassable Two-Tier Pre-Launch Gate & Leak-Free 12-Page Canary

To eliminate multi-hour wasted GPU runs from silent training/inference bugs, all flagship `steps >= 1000` SFT runs are additionally protected by the **v17 Two-Tier Pre-Launch Meta-Guardrails** (`tmp-train/mvd/prelaunch_gates.py` + `tmp-train/mvd/test_prelaunch_gates.py`):

- **Tier A — Fast Offline CPU Recipe Gate (`< 15s` CPU, `tmp-train/mvd/test_prelaunch_gates.py`):**
  - Run before launch with `pytest tmp-train/mvd/test_prelaunch_gates.py --recipe <tag> --stage s2_full --platform local`.
  - Clones the exact recipe CLI flags & loss weights onto `tiny` and verifies: isolated stop-grad on detached heads, calibrated aux loss/grad-norm budget guards, deterministic dead-head checks, optimizer/`GPUEmaShadow` coverage + `--resume` parity, Phase-Warp delayed-schedule hooks (`prefix_corrupt`, WSD cooldown EMA, `OnlineHPOController` pure-CE input, `QAT`/`CASS`/`g11_style_adv`), 1-step RLVR smoke, FP32 KV-cache + post-rewind logit parity (`<= 1e-3`), and 1-page mock-OCR -> Rust E2E smoke.
- **Tier B — Unbypassable Live Startup Gate & In-Loop Circuit Breaker (`< 10s`, `tmp-train/mvd/prelaunch_gates.py`):**
  - Executes **automatically** inside `train_uni_v2.py` startup whenever `steps >= 1000` (pre-`torch.compile`, exempting `--train-prose-head-only`, `--rlvr-grpo`, `--perf-gate`, `--dry-run`).
  - Verifies on the live `v3_rebalanced_140m` model, real DataLoader, and active `amp_dtype`: isolated detached stop-grad, calibrated attached aux loss (`<= 0.50 * ce_ref`) & backbone grad-norm budgets (`<= 0.30` single / `<= 0.50` aggregate), dead-head checks, warm-start/resume CE ceiling (`<= 2.5`) & vocab/key integrity, real-data `<unk>` & `<transpose>` retention, `photo-degrade --cpu` enforcement, dual-enforced programmatic head-bundle guard (`<= 1` brand-new backbone-attached head per `>= 4k`-step warm-start run), and an **OS-aware peak-res VRAM probe** (`max_memory_allocated + lazy_opt_bytes <= 13.8 GB`, gated cleanly behind `sys.platform == "win32"`).
  - Runs a zero-per-step-sync in-loop circuit breaker (batched D2H read + param/EMA finiteness sweep at `--log-every` and `atomic_save_checkpoint`, consecutive-streak explosion/dead-head/starvation aborts, and `win32` `13.8 GB` peak-VRAM abort).
- **Leak-Free 12-Page Internal-Val In-Process Canary (`tmp-train/mvd/internal_canary12.jsonl`):**
  - 12 portable internal-val pages (`4` HW, `3` dense `T5`/transposing, `2` `ALS`/multirest, `1` percussion/`TAB`, `2` `NC`), pinned by LF-normalized SHA-256 (`.gitattributes` enforces `*.jsonl text eol=lf`) and verified `0` 5-layer overlap against both `OMR-NorthStar v0.3` and active training manifests via `internal_canary12_blocklist.json`.
  - Runs OMR-only (`ocr_backend=none`) under `gpu_ema` weights + `torch.inference_mode()` at `steps 500, 1000, 5000, total_steps` (`+ post-RLVR`), hard-aborting on calibrated red flags (`CFR >= +2` vs cached step-0 baseline, `NC` regression, `raw_text_spans` explosion, dead `ProseLayoutHead`, or decode latency spike).
- **Audited Escape Hatches:** `--unsafe-skip-prelaunch-gate`, `--unsafe-skip-canary`, and `--allow-multi-head-bundle` are permanently recorded in checkpoint metadata whenever used.
