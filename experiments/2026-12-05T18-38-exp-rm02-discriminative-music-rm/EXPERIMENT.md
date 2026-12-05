# Experiment: `EXP-RM-02` — Bidirectional Discriminative / Contrastive OMR-Error Reward Model (`DiscriminativeMusicRM`)

- **Slug:** `2026-12-05T18-38-exp-rm02-discriminative-music-rm`
- **Status:** `READY FOR LOCAL RTX 4080S (~10 min train + ~1 min GPU Phase-0 gate, 0 CU)`
- **Motivation (Direct Iteration from `EXP-RM-01`):**
  - `EXP-RM-01` (generative `P(y)`, `val_ppl = 1.499`) failed Tier-2 (`within_page ρ = -0.058..-0.161`) because of **LM simplicity bias**: thinned/repetitive/diatonic OMR outputs score *lower* NLL than dense chromatic real handwritten scores.
  - `EXP-RM-02` warm-starts directly from `D:\tmp\exp-rm01-music-lm\best.pt` and switches to a **bidirectional discriminative reward model** trained with **Bradley-Terry pairwise ranking `L = -log σ(s(y_clean) - s(y_corrupt) - 0.25)` + per-bar OMR-error BCE** across **6 realistic OMR corruption classes** (30% weight on explicit `simplify_drop` + `2×` chromatic upsampling so dense chromatic GT MUST beat simplified/thinned/rest-padded versions!).

## Run Commands (Local RTX 4080 SUPER, `0 CU`, BF16, `--no-cudnn` built-in)
```powershell
# 1. Train (~8-10 min on RTX 4080S, ~4 GB VRAM):
.\.venv\Scripts\python.exe -u tmp-train/mvd/train_music_rm_disc.py --max-steps 2000

# 2. Apples-to-apples 3-Tier Phase-0 Gate (~1 min on RTX 4080S):
.\.venv\Scripts\python.exe -u experiments/2026-12-05T18-38-exp-rm02-discriminative-music-rm/eval_rm02_phase0.py --device cuda
```

## Apples-to-Apples Kill-Gates (Same 3 Tiers as `EXP-RM-01`)
- **Tier 1 (`n=240` stratified held-out `val_pages.jsonl` × 6 realistic OMR corruptions incl. `simplify_drop`):** overall AUROC `>= 0.90`, every class `>= 0.85`, `20c_21c` era gap `< 0.5 σ`.
- **Tier 2 (`413` cached real v0.3 HWM pairs / `20` pages):** raw within-page Spearman `ρ >= +0.40` AND partial `ρ(s_rm, s_note | s_struct, parseable, bsvr) >= +0.20` (`p < 0.01`).
- **Tier 3 (LOPO-CV Top-1 Rerank on HWM):** `>= +0.5 pp` over both `S_struct`-only (`0.4711`) and `exp_l3_400` (`0.4322`), `0/552` NC FP.
