# `EXP-V3-06`: 0-CU Human Working Memory — Bar-Level Verifier-Triggered `past_kvs` Rewind + Per-Measure Visual-KL

- **Experiment ID:** `2026-12-06T13-30-exp-v3-06-bar-kv-rewind-backtracking`
- **Status:** `PLANNED (QUEUED)`
- **DAG:** `depends_on: []` (highest-priority **0-CU** experiment for Local RTX 4080 SUPER right after `EXP-L5c`/`EXP-L6b` evals)
- **Baseline Commit SHA:** `5607901` (`master`)
- **Frozen Checkpoints Evaluated (Inference-Only, `0` extra params, `0 CU`):**
  1. `iter26b_s2 4k` EMA (`D:\tmp\iter26b-milestones\step_004000_ema.pt` — `NS v0.3 = 54.17`, `M_geom = 70.58`, `HWM = 43.16`, `HW11_valid = 0.5504 / 0.4917`, `24/24 NC PASS`)
  2. `EXP-L6-Unified 400` EMA (`D:\tmp\exp-l6-unified-milestones\step_000400_ema.pt` — `NS v0.3 = 55.75`, `Tier-W = 65.58`, `CFR_HWM = 20.00%`, `HW11_valid = 0.5357 / 0.4493`, `24/24 NC PASS`)

---

## Summary & Hypothesis

**Single Variable Tested:** Inference-only (**`0` extra parameters, `0 CU`**) **bar-level verifier-triggered `past_kvs` rewind backtracking + per-measure Visual-KL uncertainty detection** during `UniOMRv2.generate()` on frozen checkpoints (`iter26b_s2 4k` EMA and `EXP-L6-Unified 400` EMA), compared strictly apples-to-apples against deterministic greedy decoding.

1. **O(1) Incremental Bar-Anchor Monitoring:** Maintain an incremental `BekernFullGrammarState` (`tmp-train/mvd/bekern_full.py:1076`) beat/staff/register monitor inside `UniOMRv2.generate()`, snapshotting `(kv_len, grammar_state, guard_state, text_span_count)` at every `bar` / `<sys>` anchor.
2. **Dual Backtrack Trigger (Structural Invariant + Silent Hallucination):** Trigger local bar rewind when a closed bar exhibits either:
   - **Structural invariant violation:** meter overflow/underfill (`meter_err > 0`), within-system staff-count mismatch (`voice_err / staff_mismatch`), or extreme clef-relative register jump; **OR**
   - **High-prob / low-Visual-KL silent hallucination:** high model confidence (`p_max >= conf_hi`) paired with abnormally low visual grounding `D_KL(p(·|img) || p(·|blank)) < kl_thr` (computed lazily via the existing blank-memory KV catch-up pattern from `generate_conf_gated_ilms`).
3. **Local `past_kvs` Rewind + `k=4` Remaining-Beat-Constrained Beam (Not Full-Page BoN-4):** Instead of full-page stochastic BoN-4 — which failed catastrophically in [`EXP-INF-04`](../2026-12-05T10-15-exp-inf04-selective-bon4-verifier/OUTCOME.md) (`0/104` wins, `+73.13%` median latency overhead) because full-page sampling corrupts already-correct bars — we slice `past_kvs` back to the bar anchor using the existing O(1) `UniOMRv2._slice_music_prefix_kvs()` (`tmp-train/mvd/uni_omr_v2.py:5233`), ban the failed greedy argmax bar prefix, and re-decode **only that single bar** with a deterministic `k=4` remaining-beat-constrained beam (capped at `<= 3` rewinds/page).

**Why we expect it to help:** Human musicians reading dense or messy manuscripts do not re-read the whole page when a bar fails to add up — they glance back to the last barline and re-parse just that measure. Local KV-rewind preserves every already-correct bar bit-for-bit, incurs zero encoder re-runs and zero prefix re-prefill, eliminates catastrophic bar-level meter/staff derailments (`CFR_HWM`), and catches visually ungrounded LM-prior hallucinations on degraded handwritten staves while keeping median latency overhead `<= +10%`.

---

## Quick Links

- **Execution Plan & Decision Tree:** [`PLAN.md`](PLAN.md)
- **Outcome (written after completion):** `OUTCOME.md` *(pending)*
- **Prior Negative Control (`BoN-4`):** [`experiments/2026-12-05T10-15-exp-inf04-selective-bon4-verifier/OUTCOME.md`](../2026-12-05T10-15-exp-inf04-selective-bon4-verifier/OUTCOME.md)
- **HF Eval Archive Paths:**
  - `gregoreesmaa/sheet-music-converter-omr`: `evals/exp_v3_06_iter26b_4k_northstar_v03.json`, `evals/exp_v3_06_iter26b_4k_suite31_hw.json`, `evals/exp_v3_06_l6_unified_400_northstar_v03.json`, `evals/exp_v3_06_l6_unified_400_suite31_hw.json`
- **Local Output Paths:**
  - `D:\tmp\northstar-eval-runs-v0.3\exp_v3_06_iter26b_4k\`
  - `D:\tmp\northstar-eval-runs-v0.3\exp_v3_06_l6_unified_400\`
  - `D:\tmp\uni-omr-suite31-ood\exp_v3_06_iter26b_4k\`
  - `D:\tmp\uni-omr-suite31-ood\exp_v3_06_l6_unified_400\`
