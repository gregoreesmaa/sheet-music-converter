# `iter31` — UniOMR-144M (`v3_rebalanced_140m`) 16k-Step Continuation with 18-Idea Audit Fixes

- **Date:** `2026-12-14`
- **Code Commit:** `sheet-music-converter@07103bd` (`mscz-rs@9e5b5f5`)
- **Hardware / Budget:** Local RTX 4080 SUPER (`16 GB` WDDM, `--no-cudnn`, `VRAM <= 13.8 GiB`, **`$0.00 / 0.00` Dec Colab CU**)
- **Output Dir:** `D:\tmp\uniomr-144m-iter31`
- **Init From:** Pre-cooldown `D:\tmp\uniomr-144m-v3-run1\uni_omr_v2_ema_step8000.pt` (avoids WSD valley-ejection shock)
- **Teacher (Rel-Adv Gated KD):** `D:\tmp\iter29-milestones\step_004000_ema.pt` (`--kd-alpha 0.20 --kd-prob 0.25 --kd-rel-adv-margin 0.0 --teacher-drop-step 12000`, annealing smoothly to `0.0` at step 12,000 so `iter29` anchors `T3 HWM` without pulling back `CDR`/`ALS`/`s_expr_text`)
- **Dataset:** `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`58,352` rows, `audit_hw_variance.py --strict --v5-10d EXIT 0`) with `v14_iter30` 11-bucket cyclic micro-epoch deck (`0` unseen rows, `real_hw_archival` `9%` unclipped, `synth_hw_8plus` `6%`, `neg_control` `3%`)

## Hypothesis
Branching `iter31` (`16,000` steps, `eff_bs=8`, `128,000` page views = `2.20` fresh epochs on top of `step8000`) with all 10 verified `26e8ca1` fixes (`use_sys_y_aux=True [0.25]`, `struct=3.0/state=2.5/expr=1.5`, `logit_z=1e-4`, `label_smoothing=0.0`, `mtp=0.05`, `txt=0.10`, `hog=0.0`, `bd3=0.0`, `SwiGLU(dropout=0.0)`, per-domain `65/35` photo balance, `--no-decay-1d`, decoupled `grad_clip=2.0/1.0`, `adamw_beta2=0.98`, `muon_wd=0.03`, `GPUEmaShadow` warmup + `0.997->0.990` cooldown, `1-sqrt` WSD, `v14_iter30` cyclic deck, `--dynamic-bs-max 2`, `--max-mem-tokens 6144 --adaptive-k-train`, `--prog-res-schedule "0.0:1280,0.75:1536"`) will:
1. Close the `T3 HWM` `-16.82 Q` gap vs `iter29_s2_4k_reval_v2` (`HWM Q 42.84 -> >= 55.0`, `HWM CFR 20% -> <= 10%`).
2. Push headline `OMR-NorthStar v0.3` (`261p`, `24/24` NC) from `56.92` (`iter30_s2_12k`) past `iter29_s2_4k` (`62.46`) to **`>= 65.0`** and `Tier-W NS` from `67.18` (ATH) to **`>= 70.0`**.
3. Run `~1.5×` faster than `iter30_s2` (`~1.82 s/step` -> `~8–9h` for `16,000` steps on Local RTX 4080S).

## Milestones & Promotion Gates (`OMR-NorthStar v0.3`, `261p`, `24/24` NC)
- Save EMA milestones every `4,000` steps (`4k, 8k, 12k, 16k`) + automatic `pre_cooldown_step13600.pt`.
- **PROMOTE** if `NS > 62.46` (beats `iter29_s2_4k_reval_v2`), `24/24` NC PASS (`0.0%` NMHR), and `HWM Q >= 52.0` (`CFR <= 10%`).
- **ITERATE** if `NS <= 62.46` -> run 6-scout `learn-from-northstar`, fold `EXP-D31` (`+107` GOLD + `20c_21c` dense/perc/TAB/jazz) + `EXP-U06b` (Gear-2 `B4p/B4l`) into `iter32`.
