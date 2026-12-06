# `2026-12-06T15-41-exp-d22-cpdl-mutopia-proprietary-pairs` — EXP-D22: CPDL-PD & Mutopia Paired Proprietary/LilyPond Render ↔ MusicXML/bekern Harvest

- **Experiment ID:** `2026-12-06T15-41-exp-d22-cpdl-mutopia-proprietary-pairs` (`EXP-D22`)
- **Status:** `PLANNED (QUEUED)`
- **DAG Dependencies:** `depends_on: []` *(CPU data-harvest, single-page alignment, validation, and eyeball QA pipeline; feeds directly into `iter27+` SFT and cross-engraver generalization)*
- **Baseline Git SHA:** `770cfb4` (`master`)
- **Primary Baselines (Frozen Controls):**
  - **Manifest Baseline (`VARIANCE.md v5`):** `iter25` / `iter26b` training manifest — `choral_v3plus = 0` (`[P1]` `>= 0.8%` floor), `choral_melisma_multiverse = 0` (`[P0]` `t=3` blind spot), and severe LilyPond / proprietary-engraver underrepresentation (`pre_engraved` LilyPond floor `13%`, Dorico/Sibelius/Finale floor `10%` in `VARIANCE.md §2.1`).
  - **Model Baseline (Live Champion):** `iter26b_s2 step_006000_ema.pt` (`NS v0.3 = 55.17`, `24/24 NC PASS`, `HWM = 43.13 / 25.0% CFR`, `lyr F1 = 0.013`, worst cross-engraver failure: **LilyPond `Q = 4.49` on `aloha-oe`**).

---

## Summary & Hypothesis

**Single Variable Tested (Paired Commercial-Clean Non-MuseScore/Proprietary Pre-Engraved Render ↔ `bekern-full` Data Wave):** Harvest, single-page-align, validate, and eyeball-audit 100% commercial-clean public-domain **paired `(Proprietary/LilyPond Render ↔ MusicXML/bekern-full)`** pages from two open archives to simultaneously close **two measured production blind spots**:

1. **CPDL-PD (Choral Public Domain Library — Public Domain / `PDM 1.0` / `CC0 1.0` / `CC-BY 4.0`):** Choral editions that ship **BOTH** native proprietary-engraver PDFs (Finale, Sibelius, Dorico, LilyPond — verified via PDF `/Creator`/`/Producer` metadata, zero MuseScore/Verovio mislabels) **AND** matching MusicXML sources, featuring multi-verse SATB lyrics (`v1..v4+`), Unicode diacritics, and melismas (`___` / `‿`). Directly closes `choral_v3plus = 0` and `choral_melisma_multiverse = 0` while injecting authentic proprietary-engraver typography, beam/slur geometry, and vocal spacing.
2. **Mutopia Project (`2,124` `CC0 1.0` / `PDM 1.0` works):** Native LilyPond-engraved PDFs paired with `.ly` sources (converted to MusicXML via commercial-clean tooling and verified against the native PDF pages via model-free single-page forced alignment). Directly attacks our worst measured cross-engraver failure (**LilyPond `Q = 4.49` on `aloha-oe`**) and fills the `VARIANCE.md §2.1` `13%` LilyPond printed floor.

**Why We Expect It to Help:** Today's printed training distribution is dominated by MuseScore/Verovio re-renders (`FontWave-Overnight-7k` varies SMuFL/text fonts, not underlying engraving engines), leaving the encoder brittle to authentic Finale/Sibelius/Dorico/LilyPond spacing, stem/beam geometry, and stacked multi-verse choral lyric layouts (`lyr F1 = 0.013`, LilyPond `aloha-oe Q = 4.49`). Pairing genuine pre-engraved PDFs with exact single-page-sliced `bekern-full` GT (`hw-gold-harvest` model-free alignment + `validate_bekern_full_gt_rows` + 3-way eyeball QA + `65/35` `photo-degrade` clean/photo parity) gives the model clean supervision on real proprietary/LilyPond layouts and multi-verse Unicode lyrics without compromising `24/24 NC PASS` or commercial hygiene (`VARIANCE.md §6.1`).

---

## Quick Links

- **Execution Plan, Compliance Gates, Commands & Decision Tree:** [`PLAN.md`](PLAN.md)
- **Outcome Report:** `OUTCOME.md` *(to be written immediately upon completion via `.agents/skills/experiment-finished/SKILL.md`)*
- **Reference Standards & Skills:**
  - Commercial Hygiene & 10D Variance Standard: [`VARIANCE.md`](../../VARIANCE.md) (§2.1, §4.2, §5.2, §6.1–§6.3, v5 10D)
  - Single-Page Forced Alignment & Eyeball QA Protocol: [`.agents/skills/hw-gold-harvest/SKILL.md`](../../.agents/skills/hw-gold-harvest/SKILL.md)
  - `bekern-full` GT Validator: [`tmp-train/mvd/train_uni_v2.py`](../../tmp-train/mvd/train_uni_v2.py#L4657-L4700) (`validate_bekern_full_gt_rows`)
  - Variance Audit Gate: [`tmp-train/mvd/audit_hw_variance.py`](../../tmp-train/mvd/audit_hw_variance.py)
- **Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-06T15-41-exp-d22-cpdl-mutopia-proprietary-pairs.json`
  - Staged dataset tarball: `datasets/exp_d22_cpdl_mutopia_proprietary_pairs.tar`
  - Manifest & audit reports: `datasets/exp_d22_cpdl_mutopia_proprietary_pairs_manifest.jsonl`, `evals/2026-12-06T15-41-exp-d22-cpdl-mutopia-proprietary-pairs_audit.json`
  - Downstream eval target (once merged into `iter27+`): `evals/2026-12-06T15-41-exp-d22-cpdl-mutopia-proprietary-pairs_suite31_hw.json`
