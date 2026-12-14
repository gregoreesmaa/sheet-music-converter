# Experiment Plan: `EXP-HPO-04` — Post-Hoc Inference Resolution, Router Threshold, Bar-KV-Rewind & Remaining Decode-Guard Sweep (`eval_uni_northstar_infer.py` & `decode_flags.py`)

- **Experiment ID:** `EXP-HPO-04` (`2026-12-14T05-07-exp-hpo-04-infer-res-router-rewind`)
- **Status:** `PLANNED` (zero-training post-hoc inference sweep; eligible immediately on `iter30_s2` via Kaggle `2×T4` FP16 shards and on `iter31` upon completion)
- **Date:** `2026-12-14`
- **Code Commit:** `sheet-music-converter@c386243` (`omr-northstar@02a944c`, `mscz-rs@9e5b5f5`)
- **Platform & Budget:** **Kaggle `2×T4` FP16 sharded eval (`30h/wk` free tier, `$0.00 / 0.00` Dec Colab CU)** + final confirmation on **Local RTX 4080 SUPER (`$0.00 / 0.00` CU)**
- **Target Checkpoints:**
  1. `iter30_s2` 12k EMA (`D:\tmp\uniomr-144m-v3-run1\uni_omr_v2_ema_latest.pt`)
  2. `iter31` 16k EMA (`D:\tmp\uniomr-144m-iter31\uni_omr_v2_ema_latest.pt`, upon completion)
- **Benchmark:** **`OMR-NorthStar v0.3` (`261p`, `24/24` NC, `--no-strict-validate` on `dev-v1`) ONLY**
- **Hugging Face Paths (`gregoreesmaa/sheet-music-converter-omr`):** `runs/2026-12-14T05-07-exp-hpo-04.json`, `evals/2026-12-14T05-07-exp-hpo-04_tune.json`, `evals/2026-12-14T05-07-exp-hpo-04_full261.json`
- **Local Output Dir:** `D:\tmp\exp-hpo-04-infer-sweep\`

---

## 1. Hypothesis & Motivation

`EXP-HPO-01` covers 7 primary decode guards (`eos_penalty`, `eos_retry_penalty`, `eos_retry_min_frac`, `max_consec_rest_bars`, `cross_sys_loop_min_sim`, `header_staff_cap_margin`, `mode_gate_conf_thresh`). Our completeness audit of `tmp-train/mvd/eval_uni_northstar_infer.py` and `tmp-train/mvd/decode_flags.py` identified **four remaining high-leverage post-hoc inference clusters** still sitting at un-swept defaults:
1. **Track A — Input Resolution & Area-Budget Geometry (`eval_uni_northstar_infer.py:480-498`):** `max_dim = 1536`, `min_max_dim = 1280`, `area_budget = False`, `area_budget_max_edge = 2048`. Tall/narrow orchestral pages (`ALS`/`CDR`) lose vertical staff-space acuity at fixed `max_dim = 1536`, whereas `--area-budget` preserves total pixel budget across extreme aspect ratios.
2. **Track B — Eval Router Threshold & Memory Token Cap (`eval_uni_northstar_infer.py:500, 586, 663`):** `router_eval_thr = None` (falls back to `0.05`), `max_mem_tokens = 8192`, `router_percentile_border_thr = False`. Tightening or loosening `router_eval_thr` directly trades off thin-accidental/dot recall vs. foxing-noise clutter on `RWP`/`HWM` at zero training cost.
3. **Track C — `Bar-KV-Rewind` Constrained Rhythmic Re-Decode (`eval_uni_northstar_infer.py:671-715`, `bar_kv_rewind.py:74-138`):** `bar_kv_rewind = False`, `bar_kv_rewind_max_per_page = 3`, `bar_kv_rewind_beam = 4`, `bar_kv_rewind_max_bar_toks = 64`, `bar_kv_rewind_visual_kl = False`, `rewind_visual_kl_thr = None`. Enabling beam-constrained bar-level KV rewind on rhythm-violating bars directly targets `S_rhythm` and `CFR` without full-page re-encoding.
4. **Track D — Remaining `DecodeGuardConfig` Knobs (`decode_flags.py:134-162`, `eval_uni_northstar_infer.py:534-573`):** `all_rest_gate` (`False`), `all_rest_max_bars` (`3`), `all_rest_penalty` (`10.0`), `eos_min_sys_gap` (`2`), `eos_min_tokens_per_sys` (`180`), `max_in_sys_measure_repeat` (`3`), `soft_sys_overrun_penalty` (`0.0`), `max_sys_overrun` (`None`), `suppress_post_multirest_bar_rest` (`True`), `max_lyrics_per_notehead` (`0`).

**Hypothesis:** Sweeping these 4 remaining inference clusters on the deterministic anti-overfit split (`tune_split` `80p` + `24/24` NC) and validating on the untouched `holdout_split` (`181p`) will recover **`>= +0.50` to `+1.50` `OMR-NorthStar v0.3`** and reduce `CFR` at **`0` training cost** and **`0.00` Colab CU**.

---

## 2. Exact Search Grid (4 Staged Tracks, Anti-Overfit Split)

Uses the **exact same anti-overfit split** as `EXP-HPO-01` (`tune_split`: deterministic 30% stratified `~80p` + all `24/24` NC pages with `seed=20261214`; `holdout_split`: remaining `~181p` untouched until final confirmation):

| Track | Knobs & Sweep Values | Arms (`tune_split`) | Primary Failure Mode Targeted |
|---|---|---|---|
| **Track A (Resolution)** | `max_dim ∈ {1408, 1536, 1664, 1792}`; `area_budget ∈ {False, True}` × `area_budget_max_edge ∈ {1792, 2048, 2304}`; `min_max_dim ∈ {1152, 1280}` | `8` arms | Dense orchestral/choral acuity (`CDR`/`ALS`) |
| **Track B (Router)** | `router_eval_thr ∈ {0.03, 0.05, 0.07, 0.10}`; `max_mem_tokens ∈ {6144, 8192, 10240}`; `router_percentile_border_thr ∈ {False, True}` | `7` arms | Foxing noise vs. thin-symbol recall (`RWP`/`HWM`) |
| **Track C (Bar-KV-Rewind)** | `bar_kv_rewind=True` × `beam ∈ {2, 4, 6}` × `max_per_page ∈ {2, 3, 5}` (5-point axial) + `bar_kv_rewind_visual_kl=True` × `rewind_visual_kl_thr ∈ {0.15, 0.30, 0.50}` + `max_bar_toks ∈ {48, 64, 96}` | `8` arms | Local rhythmic beat-sum errors (`S_rhythm`, `CFR`) |
| **Track D (Guards)** | `all_rest_gate ∈ {False, True}` (`max_bars ∈ {2, 3}`, `penalty ∈ {8, 10, 14}`); `eos_min_sys_gap ∈ {1, 2, 3}`; `eos_min_tokens_per_sys ∈ {120, 180}`; `max_in_sys_measure_repeat ∈ {0, 2, 3, 4}`; `soft_sys_overrun_penalty ∈ {0.0, 2.0, 5.0}`; `max_lyrics_per_notehead ∈ {0, 2, 3}` | `10` arms | Rest collapse, intra-system loops, lyric runaways |

---

## 3. Exact Execution & Ephemeral-VM HF Resume Plan

### Kaggle `2×T4` FP16 Sharded Sweep (Tracks A–D on `tune_split`, `$0.00 / 0.00` CU)
- Dispatch 2 parallel arms per Kaggle `2×T4` session (FP16 only — Turing `cc 7.5`, NEVER BF16), uploading each arm's JSON to HF `evals/2026-12-14T05-07-exp-hpo-04/arm_<id>.json` immediately upon completion and auto-skipping completed arms on resume.

### Local RTX 4080 SUPER Full `261p` Confirmation Command
```powershell
.\.venv\Scripts\python.exe -u tmp-train\mvd\eval_uni_northstar_infer.py `
  --ckpt D:\tmp\uniomr-144m-iter31\uni_omr_v2_ema_latest.pt `
  --max-dim <BEST> --min-max-dim <BEST> --max-mem-tokens <BEST> `
  --router-eval-thr <BEST> --gated-no-dewarp --no-strict-validate `
  --bar-kv-rewind --bar-kv-rewind-beam <BEST> --bar-kv-rewind-max-per-page <BEST> `
  --max-in-sys-measure-repeat <BEST> --eos-min-sys-gap <BEST> `
  --pred-dir D:\tmp\exp-hpo-04-infer-sweep\iter31_best_full261
```
- **Resume:** `eval_uni_northstar_infer.py` skips already-exported page XMLs in `--pred-dir`; re-running the exact command resumes cleanly.

---

## 4. Promotion Gate & Decision Tree (`OMR-NorthStar v0.3`, `261p`, `24/24` NC)

- **PROMOTE (update global defaults in `eval_uni_northstar_infer.py`, `decode_flags.py`, and `web/v2_runtime.js` where applicable):**
  1. Full `261p` `OMR-NorthStar v0.3` improves by **`>= +0.40 NS`** over baseline AND untouched **`holdout_split` (`181p`) improves by `>= +0.25 NS`**.
  2. **`24/24` NC PASS (`0.0%` NMHR)** strictly preserved (`0` false positives on blank/text/non-music controls).
  3. `rust_pages == n_pages` (`100%` Rust `mscz-rs`), mean page latency overhead **`<= +20%`** (e.g., if `bar_kv_rewind` or `max_dim=1792` adds latency, its gain must clear `+0.50 NS` within the latency budget), and no category (`CDR`/`RWP`/`ALS`/`HWM`) drops `> 0.25`.
  4. Confirmed non-regressive on **BOTH** `iter30_s2` and `iter31`.
- **SPLIT-PROMOTE:** Promote winning zero-latency tracks (e.g., `router_eval_thr` + `all_rest_gate`) immediately even if higher-latency tracks (`max_dim=1792`, `bar_kv_rewind`) are held back for an opt-in "high-accuracy" mode.
- **DISCARD:** Any track with `< +0.25 NS` on `holdout_split` or any NC regression.

---

## 5. Expected Wall-Clock & Compute Budget

- **Kaggle `2×T4` (`33` arms × `80p` `tune_split`, parallel across 2 GPUs):** `~5–6 h` wall-clock (`~10–12` T4 GPU-hrs out of `30h/wk` free quota).
- **Local RTX 4080 SUPER (Joint Top-K + Full `261p` confirmation on `iter30_s2` & `iter31`):** `~2.0 h`.
- **Cloud / Colab CU Cost:** **`$0.00 / 0.00 CU`** (100% Kaggle free tier + Local RTX 4080 SUPER; preserves all `301.79` Dec Colab CU).
