# `2026-12-01T18-10-exp-d3-v0104-contclef-modern-4500` — Targeted `hw-score-sim` `v0.10.4` Continuation-Clef Quartets + 20c–21c Modern Presets (`EXP-D3`)

- **Experiment ID:** `2026-12-01T18-10-exp-d3-v0104-contclef-modern-4500` (`EXP-D3`, Wave 21)
- **Status:** `COMPLETED — PROMOTE` (`4,500 / 4,500` pages across `shard_00..05.tar` on HF, `0` GPU burn; see [OUTCOME.md](OUTCOME.md))
- **Priority:** `P0`
- **Primary Platform:** **Kaggle CPU** (`0` GPU quota burn, `<= 11 h` soft time budget)
- **Predecessor:** `EXP-D2` (`3,475` `hw-score-sim` `v0.9.8` failure-cluster pages, `PROMOTE`)

## Hypothesis
Forensic analysis of `suite31_hw` showed that all 5 valid historical string quartet autographs omit clefs and key signatures on continuation systems (systems 2+), causing systematic pitch/key-signature drift after system 1, while contemporary 20th–21st-century handwritten scores (pencil, blue/black ballpoint, fineliner jazz charts, annotated rehearsal scores on white printed staff paper) remain severely underrepresented in archival-only synthetic data. Synthesizing **`4,500` targeted pages** with `hw-score-sim` `v0.10.4` (`9b8da40`+) — **`2,250`** multi-system archival pages with `omit_continuation_clefs_keys=True` (heavy weight on 4-staff string quartets & dense 6–10 staff piano/choral scores) + **`2,250`** modern 20c–21c pages balanced evenly (`450` each) across all 5 `modern_presets.py` styles — will close both the continuation-clef string-quartet gap and the modern-stationery OOD gap for `iter17b`.

## Quick Links
- [PLAN.md](PLAN.md)
- Kaggle Kernel: `gregoreesmaa/omr-exp-d3-hwsim-v0104` ([kaggle_kernel/run_exp_d3.py](kaggle_kernel/run_exp_d3.py))
- HF Dataset Target: `datasets/iter17a/exp_d3_hwsim_v0104/` (`750`-page `.tar` shards + `manifest_exp_d3.jsonl` + `summary_exp_d3.json`)
- HF Run Ledger: `runs/2026-12-01T18-10-exp-d3-v0104-contclef-modern-4500.json`
