# `2026-12-01T08-10-exp-l1-rlvr-grpo-ordering` — Sequence-Level Verifiable-Reward GRPO (`EXP-L1`)

- **Experiment ID:** `2026-12-01T08-10-exp-l1-rlvr-grpo-ordering` (`EXP-L1`, Wave 21)
- **Status:** `QUEUED`
- **Priority:** `P0`
- **Primary Platform:** **Modal A100-80GB** (fallback: Colab A100; optional 300-step pilot on Local RTX 4080S)
- **Baseline:** `iter16b_s2` `4k` EMA (`HW 0.2765 / 0.2538`, `TokF1 0.751 → TokLCS 0.353`, `NS 34.42`, `HWM 25.01`, `HWM CFR 70%`)

## Hypothesis
Token-level CE + 1-step CASS cannot close the `TokF1 (0.751) → TokLCS (0.353) → Note F1 (0.277)` ordering cliff because a single misplaced `bar`/`voice-k` token shifts all downstream notes. Directly optimizing a deterministic, sub-millisecond Python beKern verifier reward (`TokLCS + BarNoteF1 + sys_completeness - RBE - staff_drop`) via Group Relative Policy Optimization (`--rlvr-grpo`, `G=4` rollouts amortized over 1 encoder pass, interleaved 1:1 with printed SFT anchor) will simultaneously collapse barline/voice drift, suppress premature `<eos>` on 4-staff SQs, and eliminate bar-rest flooding.

## Quick Links
- [PLAN.md](PLAN.md)
- Source design: `D:\tmp\exp_design_17\exp3_loss_ordering_rlvr.md` (`EXP-L1`)
- HF paths: `checkpoints/2026-12-01T08-10-exp-l1-rlvr-grpo-ordering/`, `evals/2026-12-01T08-10-exp-l1-rlvr-grpo-ordering.json`, `runs/2026-12-01T08-10-exp-l1-rlvr-grpo-ordering.json`
