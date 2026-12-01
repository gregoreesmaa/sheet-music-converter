# `2026-12-01T08-10-exp-d2-hwsim-failure-clusters` — Targeted `hw-score-sim` v0.9.5+ Failure-Cluster Synthesis (`EXP-D2`)

- **Experiment ID:** `2026-12-01T08-10-exp-d2-hwsim-failure-clusters` (`EXP-D2`, Wave 21)
- **Status:** `DONE` (`PROMOTE` — `3,475` verified pages on HF `datasets/iter17a/exp_d2_hwsim_v098/`, ready for `iter17b`; see [OUTCOME.md](OUTCOME.md))
- **Priority:** `P0`
- **Primary Platform:** **Kaggle CPU** (or Local CPU `7800X3D`, `~3 CPU-hr`) for rendering + **Modal/Colab A100** or Local 4080S (4k warm-start A/B)
- **Baseline:** `iter16b_s2` `4k` EMA (`HW 0.2765 / 0.2538`, faint-sepia 3-piece mean `0.090`, Debussy `berceuse` 3→2 & `lindaraja` 4→3 staff collapses, `NS 34.42`, `HWM CFR 70%`)

## Hypothesis
`hw-score-sim v0.9.1` (`+1,200` SQ pages) lifted 4-staff SQ HW F1 by `+56.4%` (`0.1031 → 0.1612`) in just 4k steps. Synthesizing `+4,500` targeted failure-cluster pages (`hw-score-sim` v0.9.5+) covering the three remaining unmodeled regimes — (A) `1,500` sparse-voice 3–4 staff Debussy pages, (B) `1,000` mixed-key transposing + mid-piece clef/volta pages, and (C) `2,000` extreme iron-gall hairline (`0.55–0.95 px`, `ΔL=15–35`, verso bleed) + archival-bordered low-res landscape SQs — will rescue the faint-sepia flatline and cure sparse-staff collapses.

## Quick Links
- [PLAN.md](PLAN.md)
- Source design: `D:\tmp\exp_design_17\exp2_data_realhw.md` (`EXP-D2`)
- Companion repo: `C:\Users\grego\projects\hw-score-sim`
- HF paths: `datasets/hwsim_v095_failure_clusters_4500.tar`, `evals/2026-12-01T08-10-exp-d2-hwsim-failure-clusters.json`, `runs/2026-12-01T08-10-exp-d2-hwsim-failure-clusters.json`
