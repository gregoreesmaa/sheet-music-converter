# `2026-12-16T00-45-iter34-uniomr-144m-32k-v64-4080s`

**Status:** `RUNNING` (Local RTX 4080 SUPER, `$0 / 0 CU`, Dec 2026 Colab freeze preserved)

## Summary & Hypothesis
Flagship **32,000-step WSD** training run of **Two-Gear `UniOMR-144M` (`v3_rebalanced_140m`)** incorporating **100% of `VARIANCE.md v6.4`** (4-engine live JIT `Verovio`/`LilyPond`/`MuseScore`/`hw-score-sim`, `enable_v64_perturb=True`, `G1` 70/20/10 manifolds, `G2`–`G5`, `G7` 6D SMuFL morphing & staff decoupling, `G8` `sym_perturb=0.18`, `G4` `cutmix=0.12`, `variance_v5` Rust `photo-degrade.exe`, `G6`/`G9` online visual aug & loader parity, calibrated halved `G11` GPU invariance + `VisualGroupDRO`, `G10` live `stream_variance_telemetry.jsonl` + closed-loop `DeficitJitController` fed by `D:\tmp\iter33_northstar_deficits.json`, online HPO every 1k steps, and automatic in-process post-SFT RLVR), **plus every `iter33` forensic learning**:
- Warm-start from clean pre-RLVR **`D:\tmp\uniomr-144m-iter32\uni_omr_v2_ema_best.pt`** (`step=10000`) instead of RLVR-shifted `iter33`.
- Gentler LR (`--muon-lr 2.0e-4`, `--lr 1.0e-4`, `--warmup-steps 1000`) eliminating `iter33`'s LR-shock (`val_loss` spike `0.0750 -> 0.0808`).
- Capped `--online-jit-render-prob 0.20` with `4` workers (eliminating `iter33`'s `35%` Verovio starvation of LilyPond/percussion/TAB/`real_hw_archival` and startup queue-empty fallbacks).
- Permanent EMA milestone checkpoints every **4,000 steps** (`4k, 8k, 12k, 16k, 20k, 24k, 28k, 32k`), each evaluated on `OMR-NorthStar v0.3` (`261p`, `24/24` NC) with the 6-scout `learn-from-northstar` loop (stopping early to start `iter35` if learning agents identify a higher-leverage model/data fix).

## Quick Links
- [PLAN.md](PLAN.md)
- `OUTCOME.md` *(written on completion / early-stop)*
- Output dir: `D:\tmp\uniomr-144m-iter34`
- Baseline checkpoints: `iter32_rlvr120` (`NS=58.16`, `144M` ATH), `iter29_v2` (`NS=62.46`, `198M` ATH), `iter33_rlvr120` (`NS=55.27`)
