# EXP-D21-Pre-Engraved-Consensus-Pseudo — Dual-Teacher Consensus + Forced-Alignment Harvesting on House-Balanced `pre_engraved` Plates

- **Experiment ID:** `2026-12-06T15-40-exp-d21-pre-engraved-consensus-pseudo` (`EXP-D21`)
- **Status:** `PLANNED (QUEUED)`
- **DAG Dependencies:** `depends_on: ["EXP-L6b", "EXP-L8-pool-build"]` *(uses `EXP-L5c 200` + winning `EXP-L6b 200/400` as independent dual teachers over the house-balanced `D:\tmp\exp_l8_pre_engraved_house_balanced.jsonl` pool)*
- **Baseline Commit:** `770cfb4` (`master` — includes `pseudo_consensus_filter.py`, `align_gold_via_bekern.py --allow-vetted-pd-archives`, `validate_bekern_full_gt_rows`, and `VARIANCE.md` v5 14-field canonical schema)
- **Teacher & Reference Checkpoints (Measured on `OMR-NorthStar v0.3` `261p` + `suite31_hw` `90p`):**
  - **Teacher A — `EXP-L5c step_000200` (All-Time Champion):** `checkpoints/exp_l5c_grpo_v23_iter26b_4k/step_000200.pt` — **`NS v0.3 = 57.11`**, **`ALS = 89.94`**, `24/24 NC PASS`.
  - **Teacher B — `EXP-L6b step_000200` / `step_000400` EMA (Independent RLVR-Next Teacher):** `checkpoints/exp_l6b_unified_10k_iter26b_4k/step_000{200,400}_ema.pt` *(diverse training objective: `DAPO + DensePRM + MVSC + PolicyEMA + expr-preserve`, breaking single-teacher hallucination correlation)*.
  - **Downstream SFT Reference Baseline (`iter26b_s2 4k` EMA):** `checkpoints/iter26b_s2/milestones/step_004000_ema.pt` — `NS v0.3 = 54.17`, **`delta_engraver = 32.02`**, `ALS = 89.65`, `CDR = 80.12`, `RWP = 80.07`, `HWM = 43.16`, `24/24 NC PASS`.

---

## Summary & Hypothesis

Our current `NS v0.3 = 57.11` champion (`EXP-L5c 200`) already achieves **`89.94` on `ALS` archival prints**, yet the overall model still carries a **`32.02`-point `delta_engraver` gap** (`iter26b_s2 4k` EMA) because supervised SFT training data is heavily concentrated in MuseScore/Verovio synthetic renders rather than real punch-engraved metal-plate publisher typography (Breitkopf & Härtel, Edition Peters, Durand, Ricordi, Schott, Boosey & Hawkes, Polona).

**Single Variable Tested:** Generate a large-scale, near-GOLD supervised `pre_engraved` SFT dataset (`domain="pre_engraved"`, `layer_mask=14`) by running **strict dual-teacher consensus (`EXP-L5c 200` × `EXP-L6b 200/400`, `note_f1 >= 0.95`, `tok_lcs >= 0.93`, Rust `assembly-serialize` compile gate)** combined with **`hw-gold-harvest` monotonic DP forced alignment (`align_gold_via_bekern.py`)** over our house-balanced, commercial-clean Public Domain `pre_engraved` pool (`D:\tmp\exp_l8_pre_engraved_house_balanced.jsonl`, `0` eval overlap).

**Hypothesis:** Because `EXP-L5c 200` already reads archival prints at `ALS = 89.94` and `EXP-L6b 200/400` provides an independent RLVR-Next decoding trajectory, enforcing tight cross-teacher agreement (`note_f1 >= 0.95`, `tok_lcs >= 0.93`, `r_meter >= 0.95`, Rust compile pass) plus `hw-gold-harvest` forced alignment where digital PD matches exist will yield **`~15,000–25,000` near-GOLD supervised SFT pages** spanning real publisher engraving houses at **`>= 95%` visual eyeball purity** and **`0` `validate_bekern_full_gt_rows` errors** — directly breaking our `delta_engraver = 32.02` pt MuseScore layout monoculture in `iter27+` SFT.

---

## Quick Links

- **Execution Plan, Kaggle `2× T4` (FP16) & Local Pipeline, QA Gates & Decision Tree:** [`PLAN.md`](PLAN.md)
- **Outcome Report:** `OUTCOME.md` *(to be written immediately upon completion via `.agents/skills/experiment-finished/SKILL.md`)*
- **Related & Predecessor Experiments:**
  - [`experiments/2026-12-06T13-37-exp-l8-engraving-rlvr-100k/PLAN.md`](../2026-12-06T13-37-exp-l8-engraving-rlvr-100k/PLAN.md) (`EXP-L8` — shared house-balanced `pre_engraved` source pool)
  - [`experiments/2026-12-06T08-10-exp-l5c-grpo-v23-iter26b-4k/PLAN.md`](../2026-12-06T08-10-exp-l5c-grpo-v23-iter26b-4k/PLAN.md) (`EXP-L5c` — Teacher A)
  - [`experiments/2026-12-06T06-50-exp-l6b-unified-iter26b-4k/PLAN.md`](../2026-12-06T06-50-exp-l6b-unified-iter26b-4k/PLAN.md) (`EXP-L6b` — Teacher B)
- **HF Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-06T15-40-exp-d21-pre-engraved-consensus-pseudo.json`
  - Raw dual-teacher predictions (resumable): `datasets/exp_d21_pre_engraved_consensus/preds/`
  - Promoted consensus + forced-aligned shards: `datasets/exp_d21_pre_engraved_consensus/shards/` (`exp_d21_pre_engraved_shard_00..NN.tar` + `manifest_exp_d21_pre_engraved.jsonl`)
  - Audit & eyeball artifacts: `evals/2026-12-06T15-40-exp-d21-pre-engraved-consensus-pseudo_audit.json`
