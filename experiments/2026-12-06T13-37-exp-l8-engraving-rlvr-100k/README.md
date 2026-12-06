# EXP-L8-Engraving-RLVR-100k — Custom-Engraving Unlabeled RLVR Scale-Up

- **Experiment ID:** `2026-12-06T13-37-exp-l8-engraving-rlvr-100k` (`EXP-L8-Engraving-RLVR-100k`)
- **Status:** `PLANNED (QUEUED)`
- **DAG Dependencies:** `depends_on: ["EXP-L6b"]` *(inherits the winning RLVR recipe and optimal base checkpoint from the `EXP-L5c` vs. `EXP-L6b` head-to-head on `iter26b_s2 4k` EMA)*
- **Baseline Commit:** `5f5ba4d` (`master` — includes `BekernFullGrammarState` in RLVR/DensePRM, real `_EXPR_L23_TOKENS` expr-preserve, `c606d77` structural guards, and `412002f` `<pickup>` meter exemption + `<=25%` spam guard)
- **Baseline Control Checkpoints (Measured on `NorthStar v0.3` `261p` + `suite31_hw` `90p`):**
  - **`iter26b_s2 4k` EMA** (`checkpoints/iter26b_s2/milestones/step_004000_ema.pt` — RLVR base for `EXP-L5c`/`EXP-L6b`): **`NS v0.3 = 54.17`**, **`delta_engraver = 32.02`**, `Tier-W = 65.22`, `M_geom = 70.58`, `CDR = 80.12 (14.74% CFR)`, `ALS = 89.65 (2.33% CFR)`, `RWP = 80.07 (13.92% CFR)`, `HWM = 43.16 (30.00% CFR)`, `24/24 NC PASS (0.0% NMHR)`, `0/0` trunc/no_eos; `suite31_hw`: `PR = 0.9422 / 0.9422`, `HW11v = 0.5504 / 0.4917`.
  - **`iter26b_s2 6k` EMA** (`checkpoints/iter26b_s2/milestones/step_006000_ema.pt` — Live WebUI Default): `NS v0.3 = 55.17`, `delta_engraver = 36.18`, `Tier-W = 65.42`, `M_geom = 69.70`, `CDR = 78.68 (12.63% CFR)`, `ALS = 88.46 (2.33% CFR)`, `RWP = 78.61 (12.66% CFR)`, `HWM = 43.13 (25.00% CFR)`, `24/24 NC PASS`.
  - **`EXP-L6-Unified 400` EMA** (`checkpoints/exp_l6_unified_10k_iter25_4k/step_000400_ema.pt` — All-Time `24/24`-NC RLVR Champ on 10k pure-HW): `NS v0.3 = 55.75`, `delta_engraver = 32.69`, `Tier-W = 65.58`, `M_geom = 69.00`, `CDR = 78.77 (13.68% CFR)`, `ALS = 89.14 (2.33% CFR)`, `RWP = 79.23 (10.13% CFR)`, `HWM = 40.75 (20.00% CFR)`, `24/24 NC PASS`.

---

## Summary & Hypothesis

Despite reaching `CDR = 80.12`, `ALS = 89.65`, and `RWP = 80.07` on `NorthStar v0.3`, our current champions still exhibit a **`32.02`-point `delta_engraver` gap** (`32.02` on `iter26b_s2 4k`, `32.69` on `EXP-L6-Unified 400`, `36.18` on `iter26b_s2 6k`). Open-source renderers (MuseScore 4, Verovio, OSMD, LilyPond) cannot reproduce the punch-engraved metal-plate typography, beam slopes, slur curvature, dense ledger spacing, clef/accidental geometry, and house-specific layout conventions of historical and modern commercial publishers (Breitkopf & Härtel, Edition Peters, Durand, Ricordi, Schott, Boosey & Hawkes, Polona, Schirmer, Dover, Henle-style plates). Because paired MusicXML ground truth does not exist at scale for these custom engravings, supervised SFT alone leaves an engraving-domain generalization gap.

**Single Variable Tested:** Scale unlabeled RLVR post-training (`RLVR-Next`: `DAPO + DensePRM [fixed BekernFullGrammarState] + MVSC + PolicyEMA + expr-preserve [_EXPR_L23_TOKENS] + c606d77 structural guards + 412002f <pickup> exemption`, strictly inheriting the winning RLVR recipe from `EXP-L5c` vs. `EXP-L6b`) onto a **house-balanced pool of up to 100k commercial-clean Public Domain custom-engraved archival plates** — seeded immediately by our **`44,496` already-pruned `pre_engraved` music-only plates** (`D:\tmp\mega_corpus_200gb\unlabeled_hw\megacorp_archival_prints_music_only.jsonl`) and expanded to `<= 100k` balanced to a few thousand pages per distinct engraving house/style, with `0` eval overlap and `>= 5%` hard `neg_control`.

**Hypothesis:** Running `RLVR-Next` with multi-view symbolic self-consistency (`MVSC` + Rust compile gate) and structural/expressive guards over a house-balanced 100k custom-engraved unlabeled plate corpus (jointly anchored with our labeled HW/printed curriculum + `>= 5%` hard `neg_control`) will force the policy to generalize across non-MuseScore/non-Verovio engraving conventions without ground-truth MusicXML — cutting **`NorthStar v0.3` `delta_engraver` by `>= 5.0` pts** (`32.02 -> <= 27.02`), lifting **`ALS`/`CDR`/`RWP`** and reducing printed/engraved CFR, while maintaining **`24/24 NC PASS (0.0% NMHR)`** and **zero `HWM` regression**.

---

## Quick Links

- **Execution Plan, Data Sourcing, Hyperparameters & Decision Tree:** [`PLAN.md`](PLAN.md)
- **Outcome Report:** `OUTCOME.md` *(to be written immediately upon completion via `.agents/skills/experiment-finished/SKILL.md`)*
- **Predecessor Experiments (DAG):**
  - [`experiments/2026-12-06T06-50-exp-l6b-unified-iter26b-4k/PLAN.md`](../2026-12-06T06-50-exp-l6b-unified-iter26b-4k/PLAN.md) (`EXP-L6b`)
  - [`experiments/2026-12-06T08-10-exp-l5c-grpo-v23-iter26b-4k/`](../2026-12-06T08-10-exp-l5c-grpo-v23-iter26b-4k/) (`EXP-L5c`)
  - [`experiments/2026-12-05T16-45-exp-l6-rlvr-next-10k/OUTCOME.md`](../2026-12-05T16-45-exp-l6-rlvr-next-10k/OUTCOME.md) (`EXP-L6-Unified`)
- **HF Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-06T13-37-exp-l8-engraving-rlvr-100k.json`
  - Unlabeled engraving shards: `datasets/rlvr/rlvr_engraving_100k/` (`rlvr_engraving_100k_shard_00..NN.tar` + `rlvr_engraving_100k_balanced.jsonl`)
  - Checkpoints: `checkpoints/exp_l8_engraving_rlvr_100k/`
  - Eval JSONs:
    - `evals/2026-12-06T13-37-exp-l8-engraving-rlvr-100k_northstar_v03.json`
    - `evals/2026-12-06T13-37-exp-l8-engraving-rlvr-100k_suite31_hw.json`
