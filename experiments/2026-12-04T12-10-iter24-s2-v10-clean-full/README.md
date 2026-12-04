# `iter24_s2` — Clean True-`bekern-full` + `v10_iter24` + `EXP-U02` Substrates + `EXP-U05` KL-Lock (6k Steps, Colab Slot 1)

- **Experiment ID:** `2026-12-04T12-10-iter24-s2-v10-clean-full`
- **Status:** `STAGED` (auto-launching on Colab Slot 1 `iter24-slot1`, strictly `H100 -> A100` ONLY, immediately upon `EXP-A01+A12` completion ~`12:39` local)
- **Codebase Commit:** `6b97d72+` (`Learn23-4k6k` Wave 1: orchestral rest-bar fix, UTF-8 lyric loop breaker, `v10_iter24` preset, `EXP-U02` real-substrate transplanting, `EXP-U05` pseudo-struct RKL lock)
- **Dataset:** `datasets/iter24/` (`23,279` Exit-0 / `0`-offending `bekern-full` rows, `12` shards, `14.25 GB`) + `datasets/exp_u02/real_substrates_bank_v1.tar` (`1,000` `PDM-1.0` era-balanced archival substrates, `294.9 MB`) + `datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar`
- **Warm-Start Checkpoint:** Best of `EXP-L3 step_000200.pt` vs `checkpoints/iter23_s2/milestones/step_002000_ema.pt` (selected from Agent 2's NorthStar v0.3 `261p` + `suite31_hw` `90p` eval before launch)
- **HF Checkpoint Target:** `checkpoints/iter24_s2/` (`milestones/step_{002000,004000,006000}_ema.pt` + `latest/`)
- **Eval Protocol (User Standing Directive):** **NorthStar v0.3 (`261p`) + `suite31_hw` (`90p`) ONLY** (no v0.2).

## Key Upgrades Over `iter23_s2`

1. **`v10_iter24` + `--max-image-repeats 7`:** Fixes `iter23`'s `15% -> 1.99%` `real_hw` truncation -> `5.5×` more effective `real_hw` gradient + `28.6×` more orchestral (`6–24` st) exposure!
2. **`datasets/iter24/` (`23,279` rows, `0` offending `validate_bekern_full_gt_rows`):**
   - `+3.1×` `real_hw_gold` (`36 -> 112`)
   - `+3.6×` `real_hw_pseudo` (`50 -> 182`, Waves 8 & 9 strict multistaff `bekern-full`)
   - `+2.1×` pure `v0.10.19` `hw_sim` (`3,784 -> 7,775`, incl. `EXP-D11` + `iter24_p1_boost` + 2-piano 4-st + 3-st piano)
   - `+403` `6–24` st orchestral printed scores
   - `200` graphical-fretboard `chord_lyric_hard` + `92/92` graphical `chord_lyric_sheet` (`0` eviction -> `24/24` NC lock!)
3. **`EXP-U05` KL-Lock (`--pseudo-struct-rkl-weight 0.25 --pseudo-struct-rkl-temp 1.0`):** Anchors structural tokens to the warm-start policy to prevent `iter23_s2`'s `2k -> 6k` `CFR_HWM` drift (`25% -> 35%`).
4. **`EXP-U02` Real-Substrate Transplanting (`--real-substrate-dir /content/data/exp_u02/substrates --real-substrate-prob 0.40`):** Transplants real archival paper substrates onto synthetic pages for sim-to-real HW robustness.
5. **Tuned WSD Schedule:** `--muon-lr 1.5e-4 --lr 1.0e-4 --lr-schedule wsd --warmup-steps 300 --wsd-decay-frac 0.30 --min-lr-ratio 0.05`.
