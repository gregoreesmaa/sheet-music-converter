# Experiment Plan: `EXP-HPO-01` — Post-Hoc Inference Decode-Guard Sweep on `iter30_s2` & `iter31` (`OMR-NorthStar v0.3`)

- **Experiment ID:** `EXP-HPO-01` (`2026-12-14T04-28-exp-hpo-01-decode-guard-sweep`)
- **Status:** `PLANNED` (zero-training post-hoc inference sweep; eligible immediately on `iter30_s2` via Kaggle `2×T4` FP16 shards and on `iter31` upon completion)
- **Date:** `2026-12-14`
- **Code Commit:** `sheet-music-converter@c386243` (`omr-northstar@02a944c`, `mscz-rs@9e5b5f5`)
- **Platform & Budget:** **Kaggle `2×T4` FP16 sharded eval (`30h/wk` free tier, `$0.00 / 0.00` Dec Colab CU)** + final verification on **Local RTX 4080 SUPER (`$0.00 / 0.00` CU)**
- **Target Checkpoints:**
  1. `iter30_s2` 12k EMA (`D:\tmp\uniomr-144m-v3-run1\uni_omr_v2_ema_latest.pt`, current baseline `NS v0.3 = 56.92`, `24/24` NC PASS)
  2. `iter31` 16k EMA (`D:\tmp\uniomr-144m-iter31\uni_omr_v2_ema_latest.pt`, queued upon `iter31` completion)
- **Benchmark:** **`OMR-NorthStar v0.3` (`261p`, `24/24` NC, `--no-strict-validate` on `dev-v1`) ONLY**
- **Hugging Face Paths (`gregoreesmaa/sheet-music-converter-omr`):** `runs/2026-12-14T04-28-exp-hpo-01.json`, `evals/2026-12-14T04-28-exp-hpo-01_grid_val.json`, `evals/2026-12-14T04-28-exp-hpo-01_full261.json`
- **Local Output Dir:** `D:\tmp\exp-hpo-01-decode-guards\`

---

## 1. Hypothesis & Motivation

`eval_uni_northstar_infer.py` and `eval_uni_suite31.py` enforce 7 hand-tuned inference decode guards that directly trade off premature `<eos>` truncation, empty-bar rest loops, cross-system hallucination loops, dense orchestral staff caps, and mode-gate confidence abstention:
1. `eos_penalty` (`eval_uni_suite31.py:1159`, default `8.0`)
2. `eos_retry_penalty` (`eval_uni_northstar_infer.py:200`, default `20.0`)
3. `eos_retry_min_frac` (minimum output-length fraction triggering `<eos>` retry)
4. `max_consec_rest_bars` (`eval_uni_suite31.py:1164`, default `8`)
5. `cross_sys_loop_min_sim` (cross-system n-gram/token similarity threshold triggering loop break)
6. `header_staff_cap_margin` (`eval_uni_northstar_infer.py:323`, `eval_uni_suite31.py:1149`, margin above detected staff count)
7. `mode_gate_conf_thresh` (`uni_omr_v2.py:548, 912`, `eval_uni_northstar_infer.py:369`, default `0.75`)

Because `UniOMR-144M` (`iter30_s2` / `iter31`) has sharper probability calibration and different token-entropy profiles than legacy `iter27`/`iter29` `85M` models, defaults inherited from `iter27` can prematurely trip rest/loop guards on dense orchestral/choral pages (`CDR`/`ALS`) or fail to catch `<eos>` truncation on sparse/archival pages (`HWM`/`RWP`).

**Hypothesis:** A zero-training, anti-overfit coordinate + pairwise sweep of these 7 decode guards will recover **`>= +0.50` to `+1.50` `OMR-NorthStar v0.3`** points and reduce `CFR` at **`0` training cost** and **`0.00` Colab CU**, transferable directly into both `eval_uni_northstar_infer.py` and `web/v2_runtime.js` defaults.

---

## 2. Exact Search Grid (Coordinate + Top-Interaction Sweep)

To avoid a `3^7` combinatorial explosion while capturing pairwise interactions (`eos_penalty × eos_retry_penalty × eos_retry_min_frac`), run a **2-stage sweep**:

### Stage A — Coordinate Sweep (1D around current defaults, `20` arms)
| Knob | Default | Sweep Values | Primary Failure Mode Targeted |
|---|---|---|---|
| `eos_penalty` | `8.0` | `4.0, 6.0, 8.0, 10.0, 12.0` | Premature `<eos>` vs. tail hallucination |
| `eos_retry_penalty` | `20.0` | `14.0, 20.0, 26.0` | Under-coverage on `eos_retry` second pass |
| `eos_retry_min_frac` | `0.35` | `0.25, 0.35, 0.45, 0.55` | Trigger sensitivity for short-page retry |
| `max_consec_rest_bars` | `8` | `4, 6, 8, 12` | Rest-bar hallucination loops vs. legitimate multi-bar rests |
| `cross_sys_loop_min_sim` | `0.85` | `0.75, 0.80, 0.85, 0.90, 0.95` | Cross-system copy loops vs. repeated refrains/ostinati |
| `header_staff_cap_margin` | `1` (`+1`) | `0, 1, 2, None (off)` | Dense orchestral/choral staff truncation vs. phantom staves |
| `mode_gate_conf_thresh` | `0.75` | `0.55, 0.65, 0.75, 0.85` | Negative-control (`NMHR`) safety vs. valid-page over-abstention |

### Stage B — Joint Top-K Confirmation (`<= 6` arms)
Combine the top-2 winning values from Stage A on the highest-leverage pair (`eos_penalty × eos_retry_min_frac` + best `cross_sys_loop_min_sim` + best `header_staff_cap_margin` + best `mode_gate_conf_thresh`) and verify jointly.

---

## 3. Anti-Overfit Split Protocol (MANDATORY)

To guarantee zero benchmark overfitting to `OMR-NorthStar v0.3`:
1. **Deterministic Stratified Dev-Subset (`tune_split`, ~80 pages):** Stratified 30% subset of `OMR-NorthStar v0.3` `dev-v1` (fixed deterministic hash seed `seed=20261214`, stratified across `CDR`, `RWP`, `ALS`, `HWM`, plus **all `24/24` Negative Control pages** so `NMHR == 0.0%` is enforced on every single arm).
2. **Held-Out Verification Split (`holdout_split`, remaining ~181 pages):** Untouched during Stage A & Stage B selection.
3. **Cross-Checkpoint Transfer Check:** The winning config selected on `iter30_s2` `tune_split` MUST also improve (or not regress) on `iter31` `holdout_split` before changing global repo defaults in `eval_uni_northstar_infer.py` or `web/v2_runtime.js`.
4. **Full `261p` Canonical Eval:** Run the top-1 winner + baseline on the full **`261p` `OMR-NorthStar v0.3`** (`--no-strict-validate`, asserting `rust_pages == n_pages` and `24/24` NC PASS).

---

## 4. Exact Execution & Ephemeral-VM HF Resume Plan

### Kaggle `2×T4` Sharded Eval (Stage A/B on `tune_split`, `$0.00 / 0.00` CU)
- Run FP16-only (`--fp16`, Turing T4 `cc 7.5` — never BF16!) across 2 T4 GPUs in parallel (1 arm per GPU), pushing per-arm JSON results to HF Private Hub (`evals/2026-12-14T04-28-exp-hpo-01/arm_<id>.json`) every arm and auto-skipping completed arm JSONs on resume.

### Local RTX 4080 SUPER Full `261p` Confirmation Command
```powershell
.\.venv\Scripts\python.exe -u tmp-train\mvd\eval_uni_northstar_infer.py `
  --ckpt D:\tmp\uniomr-144m-iter31\uni_omr_v2_ema_latest.pt `
  --max-mem-tokens 8192 --gated-no-dewarp --no-strict-validate `
  --eos-penalty <BEST> --eos-retry-penalty <BEST> --eos-retry-min-frac <BEST> `
  --max-consec-rest-bars <BEST> --cross-sys-loop-min-sim <BEST> `
  --header-staff-cap-margin <BEST> --mode-gate-conf-thresh <BEST> `
  --out-dir D:\tmp\exp-hpo-01-decode-guards\iter31_best_full261
```
- **Resume:** `eval_uni_northstar_infer.py` skips already-decoded page stems in `--out-dir`; re-running the exact command resumes from the last completed page.

---

## 5. Promotion Gate & Decision Tree

- **PROMOTE (update defaults in `eval_uni_northstar_infer.py`, `eval_uni_suite31.py`, and `web/v2_runtime.js`):**
  1. Full `261p` `OMR-NorthStar v0.3` improves by **`>= +0.40 NS`** over current defaults AND **`holdout_split` (`181p`) improves by `>= +0.25 NS`** (proving generalization beyond `tune_split`).
  2. **`24/24` NC PASS (`0.0%` NMHR)** strictly preserved (`0` false positives on blank/text/non-music controls).
  3. `rust_pages == n_pages` (`100%` Rust `mscz-rs` path, zero Python fallback) and no category (`CDR`/`RWP`/`ALS`/`HWM`) regresses by `> 0.25`.
  4. Confirmed non-regressive on BOTH `iter30_s2` and `iter31`.
- **ITERATE:** If `mode_gate_conf_thresh` or `eos_penalty` shows strong domain split (e.g., `HWM` wants different `eos_penalty` than `CDR`), inspect per-page entropy/length distributions via `learn-from-northstar` rather than overfitting per-category magic numbers.
- **DISCARD:** If `holdout_split` gain is `< +0.25 NS` or any NC page fails — keep existing defaults.

---

## 6. Expected Wall-Clock & Compute Budget

- **Stage A (`20` arms × `80p` `tune_split` on Kaggle `2×T4` parallel):** `~3–4 h` wall-clock (`~6–8` T4 GPU-hrs out of `30h/wk` free quota).
- **Stage B + Full `261p` verification (Local RTX 4080 SUPER):** `~45 min` per full `261p` eval (`~1.5 h` total for baseline + winner).
- **Cloud / Colab CU Cost:** **`$0.00 / 0.00 CU`** (100% Kaggle free tier + Local RTX 4080 SUPER; preserves all `301.79` Dec Colab CU).
