# `2026-12-01T08-10-exp-d1-multicanvas-iiif-gold` — Multi-Canvas IIIF GOLD Expansion & Debussy Archive Promotion (`EXP-D1`)

- **Experiment ID:** `2026-12-01T08-10-exp-d1-multicanvas-iiif-gold` (`EXP-D1`, Wave 21)
- **Status:** `QUEUED`
- **Priority:** `P0`
- **Primary Platform:** **Kaggle CPU/GPU** (`30.00h/wk` quota verified ACTIVE) or Local CPU (harvest/slicing) + **Modal/Colab A100** (4k warm-start A/B)
- **Baseline:** `iter16b_s2` `4k` EMA trained on `uni_fullpage_iter16c_ready.jsonl` (`real_hw_archival = 208` pages, ~14.4× oversampling collapse)

## Hypothesis
Expanding `real_hw_archival` by `4×–6×` (`208 → 800–1,200` verified single-page archival manuscripts across 2–5 staves) via sequential multi-canvas IIIF roll-out (`c02..c25`) of the 48 GOLD works in `rism_pae_100k_gold_matches.jsonl`, unlocking `rej_staff_mismatch`/`rej_verovio` without relaxing Tier 1–3 integrity gates, and promoting `D:\tmp\debussy-omr\train_pages\` (`95` files, currently only `4` promoted) eliminates the `14.4×` real-HW memorization bottleneck and transfers authentic historical ink/layout statistics directly to `suite31_hw` and NorthStar `HWM`.

## Quick Links
- [PLAN.md](PLAN.md)
- Source design: `D:\tmp\exp_design_17\exp2_data_realhw.md` (`EXP-D1`)
- Pipeline skill: `.agents/skills/hw-gold-harvest/SKILL.md`
- HF paths: `datasets/rism_gold_multicanvas_v25.tar`, `evals/2026-12-01T08-10-exp-d1-multicanvas-iiif-gold.json`, `runs/2026-12-01T08-10-exp-d1-multicanvas-iiif-gold.json`
