# `iter39` — UniOMR-144M 32k SFT + Fast 200-Step RLVR (Gear-2 + 18-Family Symbol Soup + `hw-score-sim` Waves A/B/C + `v6.5` Distractors)

- **Start Time:** 2026-12-19 14:10 local
- **Hardware:** Local RTX 4080 SUPER (`16 GB` WDDM, `$0 / 0 CU` — December 2026 zero-Colab-CU rule)
- **Warm-Start Base:** `D:\tmp\uniomr-144m-iter38\uni_omr_v2_ema_step032000.pt` (clean pre-RLVR 32k SFT EMA per `iter33` warm-start rule)
- **Baseline to Beat:** `iter38 @ 32k + RLVR176 + ProseV5 + Bucket B/C` (`NS = 67.93` CPU replay / `~68.6+` w/ `tons-of-funk`, `M_geom = 77.14`, `HWM = 54.26 / CFR 5.0%`, `NC = 24/24 PASS`)

## Key Upgrades Over `iter38`
1. **Gear-2 Native-Acuity Co-Training (`--gear2-cotrain-prob 0.25`, `--online-jit-hwsim-max-parts 52`):** Unlocks `20–52`-staff orchestral conductor scores (`tableaux`, `enigma`, `national-anthem` — 44% of `20c_21c` era gap).
2. **18-Family 100% Model-Predictable `bekern_full` Symbol Soup (`--online-jit-symbol-soup-prob 0.04 → 0.01` WSD cooldown, `a00b51e`):** Covers 596/760 vocab tokens (100% across all 18 families incl. text/structural anchors), `19.5%` TAB rate, bounded `<extend>`, visually verified across 45 pages.
3. **`hw-score-sim@6e23346` (Waves A + B + C + *Simile* Unmarked Tuplets + 5 Visual Fixes, `644+` tests):** Zero-archetype registries (`measure_repeat`, `navigation`, `tremolo`, `bowing`), decoupled ultra-flat ties + opposing chord double-ties, beam-conditioned tuplet omission, *simile* unmarked tuplets (`schubert-d810`), merged ledger lines, beaming across rests + stemlets, on-staff white-out patches, and 8 silent-bug fixes.
4. **`photo-degrade` `v6.5` Band-Folder Distractors (`7f4c4a2`, release rebuilt):** Full upstream `VarianceV5` delegation with `BandFolderConfig::variance_v65()`.
5. **Architecture & Loss Upgrades:** `VerticalSpatialLayoutHead` (`797K`), `--ce-inv-freq-gamma 0.25`, `--text-gate-loss-weight 0.25`, refreshed `D:\tmp\iter38_northstar_deficits.json`.
6. **Fast 8×–10× Post-SFT `RLVR-GRPO` (`7e8e585`, `ea97d3a`):** `200` steps, `--rlvr-micros-per-step 2`, single-step `rlvr_adaptive_ctrl.update`, `StaticSelfKVCache`, `--rlvr-max-len 1536` + loop abort, `jepa_prob = 0.0` (~25–35 min vs 20h).

## Success Gates
- **NS Score:** `>= 71.0` (`+3.0+` over `iter38` `67.93`)
- **`HWM`:** `>= 60.0` (`CFR <= 5.0%`)
- **`20c_21c` Era:** `>= 80.0` (Gear-2 `20–52`st + Symbol Soup percussion/TAB/jazz)
- **Negative Controls:** `24/24 PASS` (`NMHR = 0.0%`)
