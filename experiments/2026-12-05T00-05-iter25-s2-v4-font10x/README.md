# `iter25_s2` — `VARIANCE.md v4` + 10× Font Diversity + `BugFix-B1..B5` (6k Steps, Colab Slot 2)

- **Experiment ID:** `2026-12-05T00-05-iter25-s2-v4-font10x`
- **Status:** `STAGING -> LAUNCHING` (Colab Slot 2 `iter25-slot2`, strictly `H100 -> A100` ONLY, `torch-compile=false`, NO `--channels-last`)
- **Warm-Start Checkpoint:** `checkpoints/iter24_s2/milestones/step_006000_ema.pt` (`24/24` NC PASS, `CDR 77.40`, `RWP 76.39`, `ALS 89.73`, `20c_21c 61.47`, `S_expr_text 0.3186`, `HW11v 0.5116/0.4380`)
- **Dataset:** `datasets/iter25_shards/` (`25,453` verified `0`-offending `bekern-full` rows from `D:\tmp\uni_fullpage_iter25.jsonl` — filtered `3` `missing_staff_def_in_header` rows out of `25,456` — EXIT 0 strict `VARIANCE.md v4` audit: `62` unique music fonts, `115` unique text fonts, `0` P0 blockers, `0` zero-cell blind spots, `0` Vault-60 leakage, `+51` net-new blind-eyeball GOLD, all 4 `V4Waves` + 3 `FontWaves`) + `datasets/exp_u02/real_substrates_bank_v1.tar` + `datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar`
- **HF Checkpoint Target:** `checkpoints/iter25_s2/` (`milestones/step_{002000,004000,006000}_ema.pt` + `latest/`)
- **Eval Protocol (User Standing Directive):** **NorthStar v0.3 (`261p`) + `suite31_hw` (`90p`) ONLY** (no v0.2).
