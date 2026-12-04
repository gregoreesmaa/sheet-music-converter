# PLAN — `iter25_s2` (`VARIANCE.md v4` + `62` Music Fonts / `115` Text Fonts + `+51` Blind-Eyeball GOLD + `BugFix-B1..B5`, `6,000` Steps)

## Hypothesis

Training `6,000` WSD steps from `iter24_s2 step_006000_ema.pt` on `datasets/iter25_shards/` (`25,453` strictly verified `bekern-full` rows passing `VARIANCE.md v4` EXIT 0 with `62` unique music fonts, `115` unique text fonts, `+51` net-new blind-eyeball GOLD, all 4 `V4Waves` + 3 `FontWaves`, `0` zero-cell blind spots, `0` Vault-60 leakage) on `origin/master` (including all 5 `BugFix-B1..B5` fixes) will push SFT performance across every NorthStar v0.3 (`261p`) and `suite31_hw` (`90p`) axis while preserving `24/24` NC PASS (`0.0% NMHR`) and creating an even stronger base for post-SFT RLVR.

## Exact Run Configuration

- **Hardware:** Colab Slot 2 (`iter25-slot2`), strictly **`H100 -> A100` ONLY** (zero L4 fallback).
- **Warm-Start (`--init-from`):** `checkpoints/iter24_s2/milestones/step_006000_ema.pt`.
- **Dataset:** `datasets/iter25_shards/` (`uni_fullpage_iter25_colab.jsonl` + `shards/iter25_shard_00..12.tar`) + `datasets/exp_u02/real_substrates_bank_v1.tar` -> `/content/data/exp_u02/substrates` + `datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar` -> `/content/data/rism_style_1500`.
- **Recipe:** Proven `iter24_s2` recipe (`v10_iter24`, `max-image-repeats=7`, `EXP-U02` substrates `prob=0.40`, `EXP-U05` KL-Lock `rkl=0.25`, WSD `muon-lr=1.5e-4, lr=1.0e-4, warmup=300, wsd-decay-frac=0.30`, `torch-compile=false`, NO `--channels-last`), with optional `-PureCE` toggle if `EXP-Z0` Arm B decisively beats `iter24_s2 2k` before launch.
- **Mandatory Pre-Launch Gate:** Run 20-step perf gate on the provisioned H100/A100 VM before committing to `6,000` steps; abort immediately if `rc != 0` or NaN/OOM.
- **Milestones:** `step_002000_ema.pt`, `step_004000_ema.pt`, `step_006000_ema.pt` auto-synced to `checkpoints/iter25_s2/milestones/` and handed off to Agent 2 for **NorthStar v0.3 (`261p`) + `suite31_hw` (`90p`) ONLY**.
