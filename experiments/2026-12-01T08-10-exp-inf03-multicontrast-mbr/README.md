# `2026-12-01T08-10-exp-inf03-multicontrast-mbr` — Confidence-Gated Multi-Contrast × Multi-Scale Structural-MBR Reranking (`EXP-INF-03`)

- **Experiment ID:** `2026-12-01T08-10-exp-inf03-multicontrast-mbr` (`EXP-INF-03`, Wave 21)
- **Status:** `DONE` (`DISCARD` — see [OUTCOME.md](OUTCOME.md))
- **Priority:** `P1`
- **Primary Platform:** **Kaggle `2× T4` (FP16 ONLY — NEVER `--bf16`!)** (`30.00h/wk` quota verified ACTIVE via `omr-dec1-gpu-probe`) or Local RTX 4080 SUPER
- **Baseline:** `iter16b_s2` `4k` EMA + `EXP-INF-01` Bucket C inference stack (`suite31_hw` + NorthStar v0.2)

## Hypothesis
Replacing scale-only TTA with a confidence-gated **5-view multi-contrast × multi-scale candidate pool** (`1536px`, `1792px`, `sepia_clahe(2.0)`, `sepia_clahe(3.5)+unsharp`, `local_binarize_blend@1408px`, plus optional dual-arm `s2`+`fastadapt` ensemble `03b`) scored by a **structural-honesty MBR reranker** (`fsa_logprob_mbr_struct`, penalizing `|n_sys - round(sys_count_pred)|`, `rest_bar_frac > 0.30`, and truncation/loops) will recover pitch/rhythm consensus on faint-sepia and noisy archival pages while keeping printed latency at `1.0×` (`<= 10%` overhead).

## Quick Links
- [PLAN.md](PLAN.md)
- Source design: `D:\tmp\exp_design_17\exp4_inference_2pass.md` (`EXP-INF-03`)
- HF paths: `evals/2026-12-01T08-10-exp-inf03-multicontrast-mbr.json`, `runs/2026-12-01T08-10-exp-inf03-multicontrast-mbr.json`
