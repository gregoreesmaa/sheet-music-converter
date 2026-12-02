# `2026-12-01T22-10-exp-d4-v0106-allcenturies-4500` — `hw-score-sim` `v0.10.6` All-Centuries Full-Page Synthesis (`EXP-D4`)

- **Experiment ID:** `2026-12-01T22-10-exp-d4-v0106-allcenturies-4500` (`EXP-D4`, Wave 22)
- **Status:** `COMPLETED (PROMOTE)` — `4,500 / 4,500` pages verified on HF (`6/6` shards, `2,547.10 MB`, `0` OOV, `0` eval overlap, `0` GPU burn; see [OUTCOME.md](OUTCOME.md))
- **Priority:** `P0`
- **Primary Platform:** **Kaggle CPU** (`0` GPU quota burn, `<= 11 h` soft time budget)
- **Predecessor:** `EXP-D3` (`4,500` `hw-score-sim` `v0.10.4/v0.10.5` pages, `PROMOTE`)

## Hypothesis
`hw-score-sim` `v0.10.6` (`526cce5`) achieved a new Round 14 realism record (200p Patch CNN `binary = 0.5324`, `highfreq_gray = 0.5652`, `C2 = 0.8120`) via directional capillary bleed, 1.6x archival laid-wire ribbing, warm oxidized ochre rag tint, and warm 20c–21c modern paper. Synthesizing **`4,500` fresh, disjoint `v0.10.6` full-page handwritten scores** with a balanced **all-centuries mix** — **`35%` (`1,575`)** 18c–19c archival with `omit_continuation_clefs_keys=True` (SQ/chamber/vocal/orchestral shorthand), **`35%` (`1,575`)** 20c–21c modern presets (`modern_presets.py`: pencil, blue/black ballpoint, fineliner jazz, rehearsal annotated), and **`30%` (`1,350`)** 18c–19c dense multi-staff polyphony / piano / choir — will further close the sim-to-real gap for `iter19`.

## Quick Links
- [PLAN.md](PLAN.md)
- Kaggle Kernel: `gregoreesmaa/omr-exp-d4-hwsim-v0106` ([kaggle_kernel/run_exp_d4.py](kaggle_kernel/run_exp_d4.py))
- HF Dataset Target: `datasets/iter19/exp_d4_hwsim_v0106/` (`exp_d4_hwsim_v0106_shard_00..05.tar` + `manifest_shard_00..05.jsonl` + `manifest_exp_d4.jsonl` + `summary_exp_d4.json`)
- HF Run Ledger: `runs/2026-12-01T22-10-exp-d4-v0106-allcenturies-4500.json`
