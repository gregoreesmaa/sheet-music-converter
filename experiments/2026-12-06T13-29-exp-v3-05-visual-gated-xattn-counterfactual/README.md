# `2026-12-06T13-29-exp-v3-05-visual-gated-xattn-counterfactual` (`EXP-V3-05`)

- **Title:** Human Precision-Weighted Top-Down vs Bottom-Up Visual-Evidence Gating (`GQADecoderLayer`) + Counterfactual-Ink & Masked-Ink Denoising SFT
- **Experiment ID:** `2026-12-06T13-29-exp-v3-05-visual-gated-xattn-counterfactual` (`EXP-V3-05`)
- **Status:** `PLANNED (QUEUED)`
- **DAG Dependencies:** `depends_on: []` (immediately eligible for next free Colab A100 slot)
- **Baseline Commit SHA:** `5607901` (`origin/master`)
- **Baseline Checkpoint (`--init-from`):** `checkpoints/iter26b_s2/milestones/step_004000_ema.pt` (matched 3,000-step A100 warm-start proxy vs un-gated control; alternative: matched 4k from-scratch proxy)

---

## Summary & Single-Variable Hypothesis

**Context (`EXP-RM-01..03` Dead-End Lesson):** Vision-free music-theory reward models (`EXP-RM-01` autoregressive LM, `EXP-RM-02` discriminative RM, `EXP-RM-03` beat-aligned cross-staff dissonance probe) were permanently retired because unconditional harmonic priors penalize genuine accidentals and chromatic polyphony on Debussy / 20c–21c scores (`16/16` dissonance features negatively correlated, `20c_21c -0.86..-7.10 pp`).

**Single Variable Tested:** Add a lightweight, zero-init **Visual-Evidence-Gated Residual** inside `GQADecoderLayer` (`tmp-train/mvd/uni_omr_v2.py`):
$$\alpha_t = \sigma\!\left(W\bigl[\mathrm{ent}(\mathrm{xattn}_t),\; \|\mathrm{xattn\_out}_t\|\bigr] + b\right)$$
which throttles the self-attention language-model prior when cross-attention is sharp on crisp ink and admits top-down musical context when ink is genuinely smudged or occluded. Train this gate jointly with **Counterfactual-Ink + Masked-Ink Denoising SFT**:
1. **10% Crisp-Ink Valid Random-Accidental Counterfactuals:** Inject valid random accidental swaps paired with crisp rendered/augmented ink so the decoder *must* trust bottom-up visual evidence on Debussy/chromatic/atonal passages instead of snapping to diatonic priors.
2. **10% Localized Smudge-Occlusion Dropout:** Apply localized ink smudge/dropout patches while keeping ground-truth notation intact so the decoder learns to open the self-attention prior *only* when visual ink evidence is genuinely destroyed.

**Expected Gain:** Lift both `NorthStar v0.3` **`HWM >= +2.0`** and **`20c_21c >= +2.0`** (with accidental F1 improving and zero regression on Debussy/chromatic pieces) and overall **`NS >= +1.5`** over the matched control, while adding `< 0.01M` parameters, `0%` KV-cache overhead, and maintaining `24/24 NC PASS`.

---

## Baseline Reference (`iter26b_s2 step_004000_ema.pt` @ `5607901`)

| Benchmark | Key Measured Metrics |
|---|---|
| **NorthStar v0.3 (`261p`)** | `NS = 54.17`, `M_geom = 70.58`, `CDR = 80.12`, `RWP = 80.07`, `HWM = 43.16`, `S_expr = 0.6103`, `NUPR = 6.33%`, `med_wFPP = 15.5`, `24/24 NC PASS (0.0% NMHR)`, `0/0` trunc/no_eos |
| **`suite31_hw` (`90p`)** | `PR = 0.9422 / 0.9422`, `HW11_valid = 0.5504 / 0.4917`, `HW14_photo = 0.4053` |

*(For full-scale context, pure-SFT champ `iter26b_s2 6k` is `NS 55.17 / HWM 43.13 / CFR_HWM 25.0%` and all-time `24/24`-NC champ `EXP-L6-Unified 400` is `NS 55.75 / CFR_HWM 20.0%`.)*

---

## Quick Links

- **Execution Plan & Decision Tree:** [`PLAN.md`](PLAN.md)
- **Outcome Report:** `OUTCOME.md` *(to be written immediately upon completion via `experiment-finished` skill)*
- **Target Code:** `tmp-train/mvd/uni_omr_v2.py` (`GQADecoderLayer`, `UniOMRv2Config`), `tmp-train/mvd/train_uni_v2.py`
- **HF Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Checkpoints: `checkpoints/exp_v3_05_visual_gated_xattn/{latest,milestones}/`
  - Run ledger: `runs/exp_v3_05_visual_gated_xattn.json`
  - Evals: `evals/exp_v3_05_visual_gated_xattn_northstar_v03.json`, `evals/exp_v3_05_visual_gated_xattn_suite31_hw.json`
