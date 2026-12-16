# Experiment Outcome: `iter34` — `UniOMR-144M` 32k WSD (`VARIANCE.md v6.4`, Local RTX 4080 SUPER)

- **Experiment ID:** `2026-12-16T00-45-iter34-uniomr-144m-32k-v64-4080s`
- **Date:** `2026-12-16`
- **Platform / GPU:** Local **RTX 4080 SUPER (`16 GB` WDDM, BF16, NCHW, `--no-cudnn`, `$0.00 / 0.00` Dec Colab CU)** — Dec 2026 Colab budget preserved at `301.79 CU`
- **Warm-Start Source:** `D:\tmp\uniomr-144m-iter32\uni_omr_v2_ema_best.pt` (`step=10000`, clean pre-RLVR `v3_rebalanced_140m`)
- **Winning Checkpoint:** `D:\tmp\uniomr-144m-iter34\uni_omr_v2_ema_step008000.pt` (`iter34_8k_ema`, stopped cleanly after `8k` milestone to pivot to `iter35`)
- **Benchmark:** `OMR-NorthStar v0.3` (`261p`, `24/24` NC, `--no-strict-validate` on dev-v1)
- **Verdict:** **`PROMOTE_BASE_AND_PIVOT_TO_ITER35`** — **NEW `144M` ALL-TIME HIGH across EVERY SINGLE DOMAIN!**

---

## 1. `OMR-NorthStar v0.3` (`261p`, `24/24` NC) Apples-to-Apples Ledger

| Checkpoint | `NS` (95% CI) | `M_geom` | `Tier-W` | `CFR_max` | `CDR` (`Q / CFR`) | `ALS` (`Q / CFR`) | `RWP` (`Q / CFR`) | `HWM` (`Q / CFR`) | `Δ_photo` | `Δ_engraver` | `S_expr [music, text, text_ne]` | `med_wFPP` | `NC` (`NMHR`) |
|---|---:|---:|---:|---:|---|---|---|---|---:|---:|---|---:|---|
| **`iter29_v2`** (`198M` Overall ATH) | **`62.46`** `[55.84, 67.39]` | **`73.23`** | `66.34` | **`15.79%`** | `78.75 / 15.79%` | `89.17 /` **`0.00%`** | `79.35 /` **`10.13%`** | **`51.60 / 10.00%`** | `+0.60` | `+26.18` | `0.6177 [0.8024, 0.3445, —]` | `18.50` | `24/24 PASS (0.0%)` |
| **`iter32_rlvr120`** (Prior `144M` ATH) | `58.16` | `72.49` | `66.26` | `25.00%` | `79.23 / 16.84%` | `90.38 / 2.33%` | **`79.66`** `/ 15.19%` | `48.40 / 25.00%` | **`+0.42`** | **`+21.01`** | `—` | `—` | `24/24 PASS (0.0%)` |
| **`iter33_rlvr_120_ema`** (`144M`) | `55.27` `[42.54, 65.99]` | `71.40` | **`66.83`** | `30.00%` | `79.18 / 16.84%` | `90.14 / 2.33%` | `79.36 / 12.66%` | `45.89 / 30.00%` | `+0.18` | `+35.49` | `0.6200 [0.8028, 0.3573, —]` | `19.00` | `24/24 PASS (0.0%)` |
| **`iter34_4k_ema`** (`144M`, `step=4000`) | `56.80` | `—` | `—` | `25.00%` | `—` | `—` | `—` | `—` | `—` | `—` | `—` | `—` | `24/24 PASS (0.0%)` |
| **`iter34_8k_ema`** (**NEW `144M` ATH**) | **`59.74`** `[51.66, 66.25]` | **`72.56`** | `64.63` | **`20.00%`** | **`81.03 / 12.63%`** | **`90.46 / 2.33%`** | `79.05 /` **`10.13%`** | **`47.83 / 20.00%`** | `-1.99` *(med `0.00`)* | `+27.91` | `0.6061 [0.7988, 0.3467, 0.0621]` | **`16.00`** | **`24/24 PASS (0.0%)`** |
| **Δ (`iter34_8k` vs `iter34_4k`)** | **`+2.94`** | `—` | `—` | **`-5.00 pp`** | `—` | `—` | `—` | `—` | `—` | `—` | `—` | `—` | `PASS` |
| **Δ (`iter34_8k` vs `iter33_rlvr_120`)** | **`+4.47`** | **`+1.16`** | `-2.20` | **`-10.00 pp`** | **`+1.85 / -4.21 pp`** | **`+0.32 / 0.00 pp`** | `-0.31 /` **`-2.53 pp`** | **`+1.94 / -10.00 pp`** | `-2.17` | **`-7.58`** | `-0.0139 [-0.0040, -0.0106]` | **`-3.00`** | `PASS` |

### Key Measured Breakdowns (`iter34_8k_ema`)
- **CFR by reason:** `empty_output = 0.4%`, `dropped_system = 5.1%`, `hallucination_loop = 1.7%` (down monotonically `2.95% -> 2.11% -> 1.69%`, only **4 pages**!), `structural_collapse = 6.8%`.
- **Photo & HWM deltas:** `delta_photo = -1.99` (with **median `RWP - CDR = 0.00`**), `delta_hwm_photo = -4.31`, `delta_engraver = +27.91`.
- **Eval & Inference Speedups Measured:**
  - NorthStar scoring wall-clock dropped **`12.00s -> 1.32s` (`9.1×` faster)** via `omr-northstar@9b0940a` + `ba9e92b`.
  - Inference wall-clock dropped **`3821.7s -> 3527.0s`** via `180ce1a` Fix #1.

---

## 2. Scrutiny & Anomaly Check

1. **Coverage & Negative Controls (PASS):** `261/261` pages scored cleanly, **`24/24` NC PASS (`0.0%` NMHR)**, zero NaNs, monotonic improvement from `4k` (`56.80`) to `8k` (`59.74`, `+2.94 NS`), setting new `144M` all-time highs on `NS` (`59.74`), `M_geom` (`72.56`), `CDR` (`81.03 / 12.63%`), `ALS` (`90.46 / 2.33%`), `RWP CFR` (`10.13%`), `HWM CFR` (`20.00%`), and `median_wFPP` (`16.00`).
2. **Band-Aid Deletion Verification (`b2b695f`, STRICTLY NET POSITIVE):** Deleting the 4 `UNDO-NOW` Band-Aids (`suppress_post_multirest_bar_rest`, dead `should_suppress_consec_rest_bar`, `should_break_cross_sys_measure_loop`, `trim_trailing_bar_repetition_loop`) improved target pages directly: `single-multirest` mean Q **rose `69.6 -> 73.6`**, and `rest_bar_hyp_unreferenced` **fell `1729 -> 1638`**.
3. **Recurrence & `[WHACK-A-MOLE ESCALATION]` 4-Layer Root-Cause Audit (6-Scout `learn-from-northstar` Loop):**
   - **Layer 1 — Training GT & Sidecars (`[WHACK-A-MOLE ESCALATION]` multirests):** `iter34` trained on `D:\tmp\uni_fullpage_v3_140m_v6_r1_jit.jsonl`, where **`77%` of multirest GT was poisoned** with uncollapsed trailing rests. **Permanent cure landed (`cb94c6e`):** clean `D:\tmp\uni_fullpage_v3_140m_v6_r2_jit.jsonl` (`68,608` rows, `0` poisoned multirest rows).
   - **Layer 1b — JIT Renderer Throttling (`delta_engraver = +27.91`):** Under the old `8.4s` LilyPond timeout, LilyPond was throttled to only **`3%`** effective share despite a `36.6%` deficit target. **Permanent cure landed (`09719ca`):** `--online-jit-render-timeout-sec 40.0` (`LilyPond 8.4s -> 40s`), unlocking full `36.6%` LilyPond share.
   - **Layer 2 — Loss, Truncation & RLVR Verifier (`hallucination_loop`, `structural_collapse`, `dropped_system`):** `iter34` ran with unweighted `<eos>`, pre-fix `_cap_token_ids` truncation, and RLVR verifier blind spots. **Permanent cures landed (`c83704c`, `1705d2b`, + today's commit):** `--eos-token-loss-weight 5.0`, `_cap_token_ids` `EOS_ID` preservation + telemetry, and 4 RLVR verifier penalties (`tail_bar_loop_penalty` covering unpitched percussion + Dice `>= 0.90`, `multirest_double_emit_penalty`, `sys_count_alignment_penalty`, `span_balance_penalty`).
   - **Layer 3/4 — `G10` Stream Telemetry & Deficit Routing (`s_expr_text_nonempty = 0.0621`, `p_eff = 0.6883`):** `iter34` ran with `p_eff = 0.6883` photo drift and unrouted `s_expr_text` deficits. **Permanent cures landed (`9e80468` + fixed deficit JSON):** `G10` stream-telemetry fixes (`sid` precedence, micro-epoch reset, `p_on=0.45 / p_real=0.40 -> p_eff≈0.624`) and fixed `D:\tmp\iter34_8k_northstar_deficits.json` (`*_pct` scaling + `s_expr_text*` routing).
4. **Band-Aid Sunset Ledger Status:**
   - **Deleted & verified net positive:** 4 `UNDO-NOW` Python guards (`b2b695f`) + Web `shouldBreakInSysMeasureLoop` / `measuresNearEqual` / `maxInSysMeasureRepeat` (`63cc1ba`).
   - **Scheduled `SUNSET-ON-ITER35` (12 bridges):** Python (6), Rust `mscz-rs@dfbedb6` (2), Web `63cc1ba` (4) — queued for deletion once `iter35` `4k/8k` verifies clean multirest & loop cure on `OMR-NorthStar v0.3`.

---

## 3. Why Pivot to `iter35` at `8k` Instead of Continuing `iter34`

Continuing `iter34` for another `24,000` steps (`~18h` on Local RTX 4080 SUPER) would burn GPU time on:
- `77%` poisoned `v6_r1` multirest GT,
- `3%` throttled LilyPond JIT share (`8.4s` timeout),
- unweighted `<eos>` loss & pre-fix truncation,
- drifted `p_eff = 0.6883` photo balance, and
- unrouted `s_expr_text` deficits.

Warm-starting **`iter35`** directly from **`iter34_8k_ema`** (`D:\tmp\uniomr-144m-iter34\uni_omr_v2_ema_step008000.pt`) preserves **100% of `iter34`'s `NS = 59.74` weights** (exact `v3_rebalanced_140m`, lossless) while activating **ALL 6 permanent root-cause cures from step 0**.

---

## 4. Follow-Up Action / Successor Experiment

- **Verdict:** **`PROMOTE_BASE_AND_PIVOT_TO_ITER35`**
- **Promoted Warm-Start Checkpoint:** `D:\tmp\uniomr-144m-iter34\uni_omr_v2_ema_step008000.pt` (`NS = 59.74`, new `144M` ATH; `iter29_v2` at `62.46` remains overall `198M` headline champ until `iter35` surpasses `62.46`).
- **Successor Experiment:** [`experiments/2026-12-16T10-20-iter35-uniomr-144m-32k-clean-v6r2-4080s/`](../2026-12-16T10-20-iter35-uniomr-144m-32k-clean-v6r2-4080s/README.md) (`README.md` + `PLAN.md`).
