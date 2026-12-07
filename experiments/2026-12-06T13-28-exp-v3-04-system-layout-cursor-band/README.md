# EXP-V3-04 — Real-Pixel System Layout Detector, `SysStaffBarHead` & Soft 2D Cross-Attention Band Bias

- **Experiment ID:** `2026-12-06T13-28-exp-v3-04-system-layout-cursor-band` (`EXP-V3-04`)
- **Status:** `CLOSED — DISCARD (2026-12-07; see OUTCOME.md)`
- **DAG Dependencies:** `depends_on: []` (warm-startable immediately on Colab A100)
- **Baseline Commit:** `5607901` (`master`)
- **Baseline Control Checkpoint:** `iter26b_s2` EMA (`checkpoints/iter26b_s2/milestones/step_004000_ema.pt` warm-start init; matched 3,000-step A100 control against `iter26b_s2` `4k -> 6k/7k` trajectory)
  - `iter26b_s2 4k` EMA (`NorthStar v0.3`, `261p`): `NS = 54.17`, `M_geom = 70.58`, `Tier-W = 65.22`, `HWM = 43.16 (30.0% CFR)`, `CDR = 80.12`, `RWP = 80.07`, `NUPR = 6.33%`, `24/24 NC PASS`, `0/0` trunc/no_eos; `suite31_hw`: `PR 0.9422/0.9422`, `HW11v 0.5504/0.4917`.
  - `iter26b_s2 6k` EMA (`NorthStar v0.3`, `261p`): `NS = 55.17`, `M_geom = 69.70`, `Tier-W = 65.42`, `HWM = 43.13 (25.0% CFR)`, `delta_hwm_photo = +1.14`, `24/24 NC PASS`, `0/0` trunc/no_eos; `suite31_hw`: `PR 0.9431/0.9412`, `HW11v 0.5459/0.4362`.
  - `dropped_system` baseline range across current champions (`iter26b_s2` / `EXP-L6b 400`): **`5.06%–6.33%`**.

---

## Summary & Hypothesis

`UniOMRv2` currently supervises system layout with two crude proxies: `SysYHead` (`tmp-train/mvd/uni_omr_v2.py:2317`) trained on a synthetic uniform ramp `y = (sys_idx + 0.5) / n_systems` (`build_sys_y_targets`, `train_uni_v2.py:2650`) that ignores real page geometry (headers, margins, unequal orchestral vs. piano system heights, blank space), and `SysCountHead` (`uni_omr_v2.py:2335`) which predicts a scalar count from a flat global mean+max pool of encoder memory. As a result, vertical system-cursor drift (skipped/duplicated systems and collapsed staff counts on handwritten and dense pages) accounts for a persistent `5.06%–6.33%` `dropped_system` rate and `25%–30%` `CFR_HWM` on NorthStar v0.3.

**Single Variable Tested:** Replace uniform-ramp `SysYHead` + global-pool `SysCountHead` with a unified real-pixel system-layout & 2D cursor-band stack:
1. **Real-pixel `SystemLayoutDetector` (`+1.6M` params):** 1D vertical conv + 2-layer DETR decoder over row-pooled encoder/staff-seg features predicting per-system real pixel `(y_top, y_bot, x_l, x_r, p_valid)` sorted top-to-bottom.
2. **`SysStaffBarHead` (training-only, `0%` inference cost):** predicts per-`<sys>` `(n_staves, n_bars)` on decoder `<sys>` hidden states to anchor staff/measure cardinality per system.
3. **Soft Gaussian 2D `(y_sys, x_bar)` Cross-Attention Band Bias (`+144` params in `GroupedQueryAttention` `CoordKey-CA`, zero-init residual):** adds a differentiable, ONNX/WebGPU-safe soft 2D Gaussian prior centered on the active system's `(y_top, y_bot)` band and left-to-right measure cursor `x_bar`, initialized to exact numerical identity with `iter26b_s2 4k` at step `0`.
4. **Training-only Guided Cross-Attention Box Supervision:** penalizes cross-attention mass falling outside the active system's real GT `(y_top, y_bot)` band during training (`0%` inference cost).

**Hypothesis:** Giving the decoder real pixel-grounded system boundaries and a zero-init soft 2D `(y_sys, x_bar)` attention prior will cut NorthStar v0.3 `dropped_system` from `5.06%–6.33%` to `<= 2.5%`, halve `CFR_HWM` to `<= 15%`, and lift `NS v0.3` by `>= +2.0` pts while preserving `24/24 NC PASS` and `0/0` truncations — and the exact same module stack plugs cleanly into from-scratch `UniOMRv3` without architectural changes.

---

## Quick Links

- **Execution Plan & Decision Tree:** [`PLAN.md`](PLAN.md)
- **Outcome Report:** `OUTCOME.md` *(to be written immediately upon completion via `.agents/skills/experiment-finished/SKILL.md`)*
- **Prior Design Reference:** [`experiments/2026-12-04T09-15-exp-a04-system-layout-detector-cursor-band/PLAN.md`](../2026-12-04T09-15-exp-a04-system-layout-detector-cursor-band/PLAN.md)
- **HF Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-06T13-28-exp-v3-04-system-layout-cursor-band.json`
  - Checkpoints: `checkpoints/exp_v3_04_syslayout/`
  - Eval JSONs:
    - `evals/2026-12-06T13-28-exp-v3-04-syslayout_northstar_v03.json`
    - `evals/2026-12-06T13-28-exp-v3-04-syslayout_suite31_hw.json`
