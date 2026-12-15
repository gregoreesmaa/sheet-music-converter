# Experiment Plan: `iter33` — `UniOMR-144M` 6k Warm-Start + Infinite Async JIT Render (`88.8k` Works) + Restored `HWM` (`>= 9%`) + Fixed `text_aux` + Hardcoded Post-SFT RLVR (Local RTX 4080 SUPER)

- **Experiment ID:** `2026-12-15T15-00-iter33-uniomr-144m-6k-jitrender-rlvr-4080s`
- **Hardware & Budget:** Local RTX 4080 SUPER (`16 GB` WDDM, **`$0 / 0.00` Colab CU** — Dec 2026 budget preserved at `301.79 CU`)
- **Warm-Start Checkpoint:** `D:\tmp\uniomr-144m-iter32\rlvr_v2\uni_omr_v2_ema_latest.pt` (`strict=True`, `NS=58.16`, `M_geom=72.49`, `ALS=90.38`, `RWP=79.66`, `CDR=79.23`)
- **Training Manifest:** `D:\tmp\uni_fullpage_v3_140m_v5_r2_jit.jsonl` (`68,971` verified rows) + **Infinite Non-Blocking Async JIT Render Engine (`--online-jit-render`, `D:\tmp\symbolic_score_catalog_iter33.jsonl` = `88,847` unique commercial-clean works)**

## Hypothesis
`iter32_rlvr_120_ema` (`144M`) already beats `iter29_s2` (`198M`, `NS=62.46`) on `ALS` (`90.38` vs `89.17`), `RWP` (`79.66` vs `79.35`), and `CDR` (`79.23` vs `78.75`), with `Tier-W = 66.26` vs `66.34`. The ONLY two remaining deficits were:
1. `HWM` (`48.40 / 25% CFR`) due to `real_hw_archival` being capped down to `4.1%`,
2. `s_expr_text` due to the `EXP-DIFF-01` `mode_gate`/`text_aux` inversion (fixed in `f864f85`).

Warm-starting `iter33` from `iter32_rlvr_120_ema` for `6,000` `1536px` steps (`lr=1.5e-4` WSD cosine) with:
- **Full `real_hw_archival >= 9.0%` + `real_hw_pseudo >= 4.0%`** (`--max-run-epochs-per-bucket real_hw_archival:14.0,real_hw_pseudo:4.0,default:4.0`), backed by `98.7%` JIT `camera-only` phone-photo morphing,
- **Fixed `mode_gate=1.0×` & `text_aux=1.0×`** (`f864f85`) through WSD cooldown,
- **Infinite Non-Blocking Async JIT Render (`--online-jit-render`, `2` low-priority workers, `prob=0.35`, `88,847` works)** feeding `Verovio` + `hw-score-sim clean_for_degrade` straight into JIT Rust `doc-photo-degrade` (`variance_v5`),
- **Hardcoded automatic in-process post-SFT RLVR (`--auto-post-sft-rlvr --post-sft-rlvr-steps 120 --post-sft-rlvr-lr 2e-5`)**,
should push `HWM > 52 / CFR <= 15%`, recover `S_expr > 0.65`, and break **`NS > 62.46` (new overall all-time high!)** on `OMR-NorthStar v0.3`.

## Pre-Launch Mandatory 20-Step Perf Gate (`optimize-training-perf`)
Run `--steps 20 --perf-gate` with `--online-jit-render` enabled to verify `data_wait <= 15%`, `VRAM <= 14.5 GiB` (no WDDM stall), `nonfinite_skips = 0`, and zero CPU contention between `AsyncJitRenderPool` (`2` workers) and `RustPhotoDegradeWorkerPool` (`4` prefetch threads).
