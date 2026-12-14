# Experiment Plan: `EXP-ZOOM-01` — Adaptive Zoom-In-and-Retry for `CFR -> 0%` on `OMR-NorthStar v0.3`

- **Experiment ID:** `EXP-ZOOM-01` (`2026-12-14T05-10-exp-zoom-01-adaptive-zoom-retry`)
- **Status:** `PLANNED` (zero-training inference-time test-time compute experiment; eligible immediately on `iter30_s2` and on `iter31` upon completion)
- **Date:** `2026-12-14`
- **Code Commit:** `sheet-music-converter@c386243` (`omr-northstar@02a944c`, `mscz-rs@9e5b5f5`)
- **Platform & Budget:** **Local RTX 4080 SUPER (`16 GB` WDDM, BF16, `--no-cudnn`, `$0.00 / 0.00` Dec Colab CU)** + optional **Kaggle `2×T4` FP16 (`30h/wk` free tier)** for sharded ablations. **`$0.00 / 0.00` Dec Colab CU** (preserves all `301.79 CU` untouched until `2027-01-01`).
- **Target Checkpoints:**
  1. `iter30_s2` 12k EMA (`D:\tmp\uniomr-144m-v3-run1\uni_omr_v2_ema_latest.pt`, baseline `NS v0.3 = 56.92`, `24/24` NC PASS)
  2. `iter31` 16k EMA (`D:\tmp\uniomr-144m-iter31\uni_omr_v2_ema_latest.pt`, queued upon `iter31` completion)
- **Benchmark:** **`OMR-NorthStar v0.3` (`261p`, `24/24` NC, `--no-strict-validate` on `dev-v1`) ONLY**
- **Hugging Face Paths (`gregoreesmaa/sheet-music-converter-omr`):** `runs/2026-12-14T05-10-exp-zoom-01.json`, `evals/2026-12-14T05-10-exp-zoom-01_iter30_s2.json`, `evals/2026-12-14T05-10-exp-zoom-01_iter31.json`
- **Local Output Dir:** `D:\tmp\exp-zoom-01-adaptive-zoom\`

---

## 1. Hypothesis & Motivation

Catastrophic failures (`CFR`) on `OMR-NorthStar v0.3` (`CDR` dense orchestral/choral scores, `ALS` archival layouts, `RWP` tight phone photos, and `HWM` cramped manuscripts) are overwhelmingly **localized acuity failures** rather than whole-page failures:
- At standard full-page resolution (`max_dim = 1536`), a 10–16 staff system or a tightly beamed 32nd-note measure occupies only `~6–9 px` per staff space, causing missed ledger lines, miscounted beams/dots (rhythmic meter mismatch), premature `<eos>` truncation, or rest/copy loops.
- Running the entire page at `2×` resolution (`3072 px`) or running full multi-band tiling (`--two-gear`) on every page wastes latency and memory tokens on the `~80–85%` of pages that already decode cleanly on Pass 1.

**Hypothesis:** An **Adaptive Zoom-In-and-Retry** controller that runs **only** on Pass-1 pages/systems flagged by deterministic, label-free structural/rhythmic verifiers—cropping the suspect system/band from the **native-resolution source image (`work_rgb`)** at **`1.5×–2.0×` effective acuity**, re-decoding **only that local region**, and stitching it back **iff** rhythmic validity, system coverage, and decoder confidence strictly improve—will:
1. Drive **`CFR_max` down by `>= 3.0 pp`** (targeting `CFR -> 0%`) or lift headline **`OMR-NorthStar v0.3` by `>= +1.00 NS`**.
2. Keep **mean page latency overhead `<= +15.0%`** across the full `261p` benchmark (because `<= 15–20%` of pages trigger, and each trigger re-decodes only 1–3 local suspect bands rather than the full page).
3. Strictly preserve **`24/24` NC PASS (`0.0%` NMHR)** by enforcing identical negative-control abstention invariants as `should_trigger_eos_retry`.

---

## 2. Exact Trigger, Zoom-Crop, Re-Decode & Monotonic-Adoption Design

### 2.1 Deterministic Label-Free Triggers (Any-Of, with Strict NC Safety Guard)
**Pre-condition (NC Safety Invariant):** NEVER trigger on empty abstentions (`is_empty_abstention(toks) == True`) or zero-note pages (`count_note_tokens(toks) == 0`) — guarantees `0.0%` NMHR on all `24/24` negative controls.

A Pass-1 decoded page triggers Adaptive Zoom-In-and-Retry if **any** of the following 3 verifiers fires:
1. **Trigger T1 — `mscz-rs` / Bar-Anchor Rhythmic Meter Mismatch:**
   - Either `assembly-serialize --lenient` (`export_page_musicxml` `decode_warnings` / rhythmic meter audit) flags `>= 1` measure with beat-sum mismatch / malformed header / unclosed span (`malformed_headers + unclosed_spans + orphan_closers > 0` or `meter_mismatch_bars > 0` from `bar_kv_rewind.BarAnchorMonitor` beat-sum checker).
   - Identifies the exact suspect system index(es) `s_idx` containing the offending measure(s).
2. **Trigger T2 — `DecodeGuardState` Loop / Rest-Collapse / Truncation Guard:**
   - Pass-1 tripped any active guard in `decode_flags.DecodeGuardState` (`not hit_eos`, `in_sys_loop_breaks > 0`, `cross_sys_loop_breaks > 0`, `consec_rest_loop_breaks > 0`, `all_rest_sys_filtered > 0`, or `staff_overrun_hits > 0`).
   - Targets the system index `s_idx` where the guard first fired (plus its trailing system if truncated).
3. **Trigger T3 — `sys_count_pred` vs. Decoded `<sys>` Disagreement:**
   - `abs(emitted_sys - round(sys_count_pred)) >= 1` (with `sys_count_pred >= 1.5` and `emitted_sys >= 1`) when standard same-resolution `eos_retry` fails to resolve the gap (or when `emitted_sys > round(sys_count_pred) + 1`, indicating phantom system splitting).
   - Targets the missing bottom/top band (using predicted `sys_y` coordinates from `aux_out["sys_y_pred"]` or `band_tiler.partition_systems_by_gutter`).

### 2.2 Local `1.5×–2.0×` Native-Acuity Band Cropping (`band_tiler.py`)
- Retain the full native-resolution `work_rgb` PIL image before Pass-1 downscaling (`eval_uni_northstar_infer.py:1074`).
- Map suspect system index(es) `s_idx` to vertical pixel bounds `[y0, y1]` on `work_rgb` using `band_tiler.partition_systems_by_gutter(work_rgb)` (cross-checked against `aux_out["sys_y_pred"]`), padded by `±1.5` staff-heights (`~8%` vertical context overlap) to preserve inter-system dynamics/slurs/ledger lines.
- Resize the cropped band via `band_tiler.crop_band_image` to **`1.5×` (default; sweep `{1.5×, 1.75×, 2.0×}`)** the Pass-1 vertical pixels-per-staff-space (capped at `max_dim = 1536` on the crop's long edge, so a 1–2 system crop naturally gets `~1.8×–2.0×` native acuity with **no extra encoder memory tokens** above `max_mem_tokens = 8192`!).
- Cap maximum zoom-retry regions per page at **`max_zoom_regions = 2`** (merging adjacent suspect systems into a single 2-system band) to hard-bound worst-case page latency.

### 2.3 Local Re-Decode, `bar_kv_rewind` Synergy & Monotonic Stitch-Back Acceptance
- Re-decode ONLY the cropped band(s) using `_decode_view_candidate` with `compute_logprob=True` (and optionally `bar_kv_rewind` enabled on the zoomed crop if Trigger T1 fired).
- Stitch the zoomed system(s) back into Pass-1's full-page token stream via `band_tiler.stitch_mode_a_bands` / `band_tiler.stitch_mode_b_bands` (using `slice_prev_state_for_band` to preserve clef/key/time-signature state across the boundary).
- **Strict Monotonic Adoption Gate (Zero-Regression Guarantee):** Adopt the stitched candidate **ONLY IF** ALL of the following hold:
  1. `hit_eos == True` and `not is_empty_abstention(stitched_toks)` and `count_note_tokens(stitched_toks) >= count_note_tokens(orig_toks) * 0.85` (blocks empty/dropped-note regressions).
  2. Export succeeds via Rust `mscz-rs` (`export_status == "ok-rust"`).
  3. **Strict Improvement Criterion:**
     - Rhythmic/structural violation score strictly decreases (`meter_mismatch_bars_new < meter_mismatch_bars_orig` OR `decode_warnings_total_new < decode_warnings_total_orig` OR `guard_trips_new < guard_trips_orig` OR `abs(emitted_sys_new - round(sys_count_pred)) < abs(emitted_sys_orig - round(sys_count_pred))`), **AND**
     - No new guard trips or rhythmic violations are introduced, **AND**
     - Local region mean token log-probability `mean_logprob_zoom >= mean_logprob_orig - 0.05` (prevents low-confidence hallucinated fixes).

---

## 3. Exact Code Touchpoints

1. **New Helper Module `tmp-train/mvd/adaptive_zoom_retry.py`:**
   - `ZoomRetryConfig` dataclass (`enabled`, `zoom_scale=1.75`, `max_regions_per_page=2`, `pad_frac=0.08`, `min_logprob_delta=-0.05`, `enable_t1_rhythm=True`, `enable_t2_guard=True`, `enable_t3_syscount=True`, `use_bar_rewind_on_zoom=False`).
   - `detect_zoom_triggers(pass1_cand, export_info, work_rgb) -> List[ZoomRegion]`: inspects `export_info["decode_warnings"]`, `bar_kv_rewind` beat-sum audit (`_extract_staff_vcurs_tsig` / `BarAnchorMonitor`), `pass1_cand["pf"]` / `DecodeGuardState` flags, and `sys_count_pred` vs `emitted_sys`; maps suspect systems to native `work_rgb` pixel boxes via `band_tiler.partition_systems_by_gutter` + `aux_out["sys_y_pred"]`.
   - `run_adaptive_zoom_retry(work_rgb, pass1_cand, export_info, decode_fn, cfg) -> Tuple[Dict, Dict]`: crops at `1.5×–2.0×` acuity via `band_tiler.crop_band_image`, re-decodes local region(s), stitches via `band_tiler.stitch_mode_b_bands` / `slice_prev_state_for_band`, verifies via `mscz-rs`, and applies the strict monotonic adoption gate; returns `(winner_cand, zoom_telemetry)`.
2. **`tmp-train/mvd/eval_uni_northstar_infer.py`:**
   - Add CLI flags (`lines 625-720`): `--adaptive-zoom-retry` (default `False`), `--zoom-retry-scale` (`float`, default `1.75`), `--zoom-retry-max-regions` (`int`, default `2`), `--zoom-retry-bar-rewind` (`store_true`, default `False`).
   - Hook `run_adaptive_zoom_retry(...)` in `main()` right after `eos_retry` (`line 1174`, before `export_page_musicxml` final write), logging per-page `zoom_retry` telemetry (`triggered`, `trigger_reasons`, `n_regions`, `adopted`, `extra_ms`, `orig_violations`, `new_violations`) into `pf["pre_meta"]["zoom_retry"]` and aggregating `zoom_trigger_rate`, `zoom_adopt_rate`, and `mean_latency_overhead_pct` into `build_ns_flags_summary()`.
3. **`tmp-train/mvd/decode_flags.py`:**
   - Ensure `DecodeGuardState` exposes a lightweight `telemetry_dict()` summary (`guard_trip_systems`, `in_sys_loop_breaks`, `cross_sys_loop_breaks`, `consec_rest_loop_breaks`, `staff_overrun_hits`) attached to `aux_out["guard_telemetry"]` so Trigger T2 knows the exact suspect system index `s_idx`.
4. **Unit Tests (`tmp-train/mvd/test_adaptive_zoom_retry.py`):**
   - Test NC safety invariant (blank/text/zero-note pages NEVER trigger), T1/T2/T3 trigger detection, native-res crop coordinate bounds, monotonic adoption rejection when zoomed decode degrades logprob or drops notes, and stitch state preservation (`clef`/`key`/`time`).

---

## 4. Zero-CU Evaluation Protocol (`iter30_s2` & `iter31`, `261p`, `24/24` NC)

Run matched Baseline vs. Adaptive Zoom-In-and-Retry evaluations on **BOTH** `iter30_s2` (`12k` EMA) and `iter31` (`16k` EMA) on **`OMR-NorthStar v0.3` (`261p`, `24/24` NC, `--no-strict-validate`)** on Local RTX 4080 SUPER (`$0.00 / 0.00` Dec Colab CU):

### Step 1 — Zoom Scale & Trigger Ablation (on `iter30_s2` `tune_split` `80p` + `24/24` NC)
Sweep `zoom_retry_scale ∈ {1.5, 1.75, 2.0}` and `zoom_retry_bar_rewind ∈ {False, True}` on the deterministic `80p` + `24/24` NC `tune_split` (`seed=20261214`) to verify latency `<= +15%` and select the best scale without overfitting to full `261p`.

### Step 2 — Full `261p` Canonical Eval Commands (Local RTX 4080 SUPER)
```powershell
# Arm A — Baseline (Standard Single-Pass + eos_retry)
.\.venv\Scripts\python.exe -u tmp-train\mvd\eval_uni_northstar_infer.py `
  --ckpt D:\tmp\uniomr-144m-iter31\uni_omr_v2_ema_latest.pt `
  --max-mem-tokens 8192 --gated-no-dewarp --no-strict-validate `
  --pred-dir D:\tmp\exp-zoom-01-adaptive-zoom\iter31_baseline_261p

# Arm B — Treatment (Adaptive Zoom-In-and-Retry)
.\.venv\Scripts\python.exe -u tmp-train\mvd\eval_uni_northstar_infer.py `
  --ckpt D:\tmp\uniomr-144m-iter31\uni_omr_v2_ema_latest.pt `
  --max-mem-tokens 8192 --gated-no-dewarp --no-strict-validate `
  --adaptive-zoom-retry --zoom-retry-scale 1.75 --zoom-retry-max-regions 2 `
  --pred-dir D:\tmp\exp-zoom-01-adaptive-zoom\iter31_zoom_261p
```
*(Run the exact same pair with `--ckpt D:\tmp\uniomr-144m-v3-run1\uni_omr_v2_ema_latest.pt` for `iter30_s2`.)*
- **Resume:** `eval_uni_northstar_infer.py` auto-skips already-exported stems in `--pred-dir`; re-running resumes cleanly from the last completed page.
- **Scoring:** Score all 4 pred dirs with `omr-northstar` (`eval_northstar_runner.py --no-strict-validate`) asserting `rust_pages == 261` and `24/24` NC PASS.

---

## 5. Latency Budget & Promotion Gate (`OMR-NorthStar v0.3`, `261p`, `24/24` NC)

### Hard Guardrails
- **Mean Page Latency Overhead:** **`<= +15.0%`** over Baseline across full `261p` (expected trigger rate `10–18%` of pages × `~0.6–0.8×` single-page cost per triggered page = `+8–13%` mean overhead).
- **Negative Control Safety:** **`24/24` NC PASS (`0.0%` NMHR)** — `0` NC pages may trigger zoom-retry.
- **Rust Path Integrity:** `rust_pages == n_pages` (`100%` `mscz-rs`, zero Python fallback).

### Promotion Decision Tree
- **PROMOTE (enable `--adaptive-zoom-retry` by default in `eval_uni_northstar_infer.py` & port controller to `web/v2_runtime.js`):**
  1. **`CFR_max` drops by `>= 3.0 pp`** **OR** headline **`OMR-NorthStar v0.3` improves by `>= +1.00 NS`** over Baseline (verified on `holdout_split` `181p` as well as full `261p`).
  2. Mean page latency overhead **`<= +15.0%`**.
  3. Zero category (`CDR`/`RWP`/`ALS`/`HWM`) regresses by `> 0.20`, and improvement holds on **BOTH** `iter30_s2` and `iter31`.
- **ITERATE:** If `CFR_max` drops `>= 2.0 pp` but latency exceeds `+15%`, tighten `max_regions_per_page` from `2` to `1` or restrict Trigger T1 to pages with `>= 2` meter-mismatch bars; if trigger recall is high but adoption rate is `< 40%`, inspect stitched boundary errors via `learn-from-northstar` (likely clef/key-signature handoff in `slice_prev_state_for_band`).
- **DISCARD:** If `CFR_max` drops `< 1.0 pp` AND `NS` gain is `< +0.40`, or if any NC page fails.

---

## 6. Expected Wall-Clock & Compute Budget

- **Implementation + CPU Unit Tests (`test_adaptive_zoom_retry.py`):** `~1.5 h` engineering (0 GPU).
- **Scale Ablation (`6` arms × `80p` `tune_split` on Kaggle `2×T4` FP16):** `~1.2 h` wall-clock (`~2.4` T4 GPU-hrs, `$0.00`).
- **Full `261p` Paired Evals (`iter30_s2` + `iter31` baseline vs. zoom on Local RTX 4080 SUPER):** `4 × ~45 min = ~3.0 h` (baseline evals already cached/reused if present, dropping net cost to `~1.6 h`).
- **Cloud / Colab CU Cost:** **`$0.00 / 0.00 CU`** (100% Local RTX 4080 SUPER + Kaggle free tier; preserves all `301.79` Dec Colab CU).
