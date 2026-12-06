# EXP-V3-08 — Compositional Zero-Shot Generalization: Cross-Style Logit Consistency + `.mss` Geometry Randomization + `CASS` Scheduled Sampling

- **Experiment ID:** `2026-12-06T13-32-exp-v3-08-cross-style-consistency-cass`
- **Status:** `PLANNED (QUEUED)`
- **DAG Dependencies:** `depends_on: []` (`.mss` engraving-geometry randomization & paired multi-renderer views can be pre-rendered on CPU immediately; GPU training queues for Colab A100)
- **Baseline Commit SHA:** `5607901` (`master`)
- **Baseline Checkpoint:** `checkpoints/iter26b_s2/milestones/step_004000_ema.pt` (`NS v0.3 = 54.17`, `M_geom = 70.58`, `CDR = 80.12`, `RWP = 80.07`, `HWM = 43.16`, `CFR_HWM = 30.0%`, `24/24 NC PASS`, `delta_engraver = 32.02` pts) — plus reference comparison against live WebUI champion `iter26b_s2 step_006000_ema.pt` (`NS v0.3 = 55.17`, `HWM = 43.13`, `CFR_HWM = 25.0%`, `24/24 NC PASS`)

---

## Summary & Hypothesis

**Single Variable Tested (Compositional Generalization Bundle):** Break MuseScore engraving-layout monoculture (`delta_engraver = 32.02` pts across unseen engravers on NorthStar v0.3) and autoregressive teacher-forcing exposure bias (`CFR_HWM = 25–30%`) via three tightly coupled, zero-inference-cost training mechanisms:

1. **Page-Consistent `.mss` Engraving-Geometry Perturbation + Paired Multi-Renderer Views:** Both `data-gen/score-render/src/main.rs:614-645` (`combo_style_mss_with_page`) and `tmp-train/mvd/build_full_rerender_v1.py:2555-2637` (`write_musescore_style_mss`) currently emit only page dimensions, `<Spatium>`, font faces, and coarse tight/loose `<measureSpacing>`, leaving ~15 core engraving-geometry keys frozen at MuseScore 4 defaults (`staffLineWidth`, `stemWidth`, `barWidth`, `beamWidth`, `beamMaxSlope`, `slurMidWidth`, `measureSpacing`, `bracketWidth`, `ledgerLineWidth`, `endBarWidth`, `doubleBarWidth`, `doubleBarDistance`, `tieMidWidth`, `tupletBracketWidth`, `hairpinLineWidth`). Randomizing these ~15 keys **page-consistently** per render and pairing perturbed MuseScore renders with Verovio and `hw-score-sim` renders of the **exact same `bekern` score** exposes the encoder to wide intra-page-consistent typographic/geometric variation without altering musical semantics.
2. **Cross-Style Logit KL Consistency Loss (`w = 0.10`):** On paired renders $(x^{(a)}, x^{(b)})$ of the same `bekern` target sequence $y$, add symmetric/stop-grad KL divergence $\mathcal{L}_{\text{KL}} = \tfrac{1}{2}\big[\mathrm{KL}(\mathrm{sg}(p_a) \parallel p_b) + \mathrm{KL}(\mathrm{sg}(p_b) \parallel p_a)\big]$ over valid non-PAD token positions. This forces style-invariant visual representations and page-local prototype induction rather than memorizing renderer-specific pixel shortcuts.
3. **Enable `CASS` Parallel Scheduled Sampling (`--cass-prob 0.0 -> 0.20`):** Activate the existing two-pass parallel scheduled sampling implementation (`tmp-train/mvd/uni_omr.py:8663-8690` and `tmp-train/mvd/train_uni_v2.py:2860-2897`), upgraded with a linear ramp `0.0 -> 0.20` across training steps, so the decoder learns to recover from its own argmax token errors without extra image-encoder passes.

**Why we expect it to help:**
- `delta_engraver = 32.02` pts on NorthStar v0.3's paired 4-work × 7-engraver suite (including unseen LilyPond, OSMD, and Verovio layouts) is the largest non-HW generalization gap in UniOMR; randomizing `.mss` stroke/spacing geometry + enforcing cross-style logit invariance directly targets the root cause.
- Enabling `CASS` closes the train/test exposure-bias gap that triggers cascade failures (`CFR_HWM`) on out-of-distribution engraving and handwritten pages, at zero inference overhead.

---

## Quick Links

- **Execution Plan & Decision Tree:** [`PLAN.md`](PLAN.md)
- **Outcome Report:** `OUTCOME.md` *(to be written immediately upon completion via `.agents/skills/experiment-finished/SKILL.md`)*
- **Key Code Touchpoints Inspected (`5607901`):**
  - `data-gen/score-render/src/main.rs:614-645` (`combo_style_mss_with_page`)
  - `tmp-train/mvd/build_full_rerender_v1.py:2555-2637` (`write_musescore_style_mss`)
  - `tmp-train/mvd/uni_omr.py:8663-8690` (CASS two-pass parallel scheduled sampling)
  - `tmp-train/mvd/train_uni_v2.py:2860-2897,6122,7039-7051` (CASS hooks & CLI flags)
- **Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-06T13-32-exp-v3-08-cross-style-consistency-cass.json`
  - Checkpoints: `checkpoints/exp_v3_08_cross_style_cass/`
  - Paired style-view shard: `shards/exp_v3_08_paired_styles_v1.tar`
  - Eval reports:
    - `evals/exp_v3_08_cross_style_cass_northstar_v0.3.json`
    - `evals/exp_v3_08_cross_style_cass_suite31_hw.json`
