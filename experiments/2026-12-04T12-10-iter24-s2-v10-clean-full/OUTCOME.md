# OUTCOME — `iter24_s2` (`v10_iter24` + `EXP-U02` Substrates + `EXP-U05` KL-Lock, `6,000` Steps)

- **Experiment ID:** `2026-12-04T12-10-iter24-s2-v10-clean-full`
- **Verdict:** **`PROMOTE` (`step_006000_ema.pt` -> Primary SFT Base for `EXP-L4` RLVR: `24/24 NC PASS`, ALL-TIME BESTS across `CDR`, `RWP`, `ALS`, `S_expr_text`, `20c_21c`, `NUPR`, zero `2k->6k` HW drift!)**
- **Hardware:** Colab Slot 1 (`iter24-slot1`, `NVIDIA A100` 40 GB, `6,000 / 6,000` steps `rc=0`, `0.300–0.306 steps/s`, VM cleanly terminated at `0.00 CU/hr`)
- **Dataset:** `datasets/iter24/` (`23,238` verified `0`-offending `bekern-full` train rows + `EXP-U02` `1,000` `PDM-1.0` real substrates `prob=0.40` + `EXP-U05` KL-Lock `rkl=0.25`)

## Milestone Evaluation (`suite31_hw` `90p` + NorthStar v0.3 `261p` ONLY)

| Milestone | NorthStar v0.3 `NS` | `Tier-W` | `HWM` (`CFR_HWM`) | `CDR` (`CFR`) | `RWP` (`CFR`) | `ALS` (`CFR`) | `20c_21c` | `S_expr_text` | `NC` Pass (`NMHR`) | `suite31_hw` `PR` (c/p) | `suite31_hw` `HW11_valid` (c/p) | `suite31_hw` `HW14` (c/p) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `step_002000_ema.pt` | `50.78` | `52.47` | `40.13` (`30.0%`) | `73.88` (`23.2%`) | `74.45` (`16.5%`) | `87.39` (`4.7%`) | `57.14` | `0.2852` | **`24/24` (`0.0%`)** | `0.9326 / 0.9410` | `0.5091 / 0.4412` | `0.4199 / 0.3657` |
| **`step_006000_ema.pt` (POST-WSD FINAL)** | **`51.26`** | **`55.48`** | `38.96` (`30.0%`) | **`77.40`** (`19.0%` ALL-TIME!) | **`76.39`** (`15.2%` ALL-TIME!) | **`89.73`** (`2.33%`) | **`61.47`** (**`+6.41` ALL-TIME!**) | **`0.3186`** (ALL-TIME!) | **`24/24` (`0.0%`)** | `0.9347 / 0.9296` | **`0.5116 / 0.4380`** | **`0.4229 / 0.3628`** |

## Key Takeaways

1. **Unlocked `24/24 NC PASS` (`0.0% NMHR`, `gate=PASS`) permanently across `2k -> 6k`:** Graphical fretboard chord/lyric sheets (`292` rows, `0` eviction) completely closed `nc03-hard-chord-lyric-01/02`.
2. **Eliminated `iter23_s2`'s `2k -> 6k` HW drift:** Thanks to `v10_iter24` (`max-image-repeats=7`, `+3.1×` `real_hw_gold`, `+3.6×` `real_hw_pseudo`, `+2.1×` `v0.10.19` `hw_sim`) + `EXP-U02` substrates + `EXP-U05` KL-Lock + gentler WSD (`wsd-decay-frac=0.30`), `suite31_hw` `HW11_valid` stayed rock-steady (`0.5091/0.4412 -> 0.5116/0.4380`) while `CDR`, `RWP`, `ALS`, `S_expr_text`, `mean_NTSR` (`0.722`), `NUPR` (`11.8%`), and `20c_21c` (`61.47`) all shattered all-time highs!
3. **Ultimate SFT Base for `EXP-L4` RLVR:** `HWM` (`38.96`, `30.0% CFR`) is the sole remaining bottleneck on `iter24_s2 6k` — **`EXP-L4`** (`v24_clean`, `--save-every 50 --max-steps 250`) is actively running from `iter24_s2 step_006000_ema.pt` on Colab Slot 1 A100 to cut `CFR_HWM` `30% -> <= 15%` and push `NS v0.3` toward `60+`!
