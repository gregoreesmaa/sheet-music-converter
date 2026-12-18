---
name: learn-from-northstar
description: >-
  Mandatory post-evaluation forensic learning loop for OMR-NorthStar benchmarks
  in sheet-music-converter (eval -> learn -> categorize -> fix -> repeat).
  Activate IMMEDIATELY whenever ANY OMR-NorthStar (eval_northstar_runner.py /
  eval-northstar-*) evaluation finishes (for UniOMR or a competitor baseline):
  record the full apples-to-apples NorthStar ledger, spawn 6 parallel read-only
  CPU forensic scouts across CDR/RWP/ALS/HWM, expressive/structural axes,
  negative controls (NMHR), and competitor differentials, separate fixes into
  Model/Export/Inference/Harness buckets, unit-test on CPU, commit & push, and
  feed into the next training iteration or omr-northstar update.
---

# Learn From OMR-NorthStar — Mandatory Post-Evaluation Forensic Learning Loop

**Trigger:** Activate this skill **IMMEDIATELY** whenever ANY **OMR-NorthStar** (`eval_northstar_runner.py` / `eval-northstar-*`) evaluation finishes — whether for a UniOMR checkpoint or a competitor baseline (`homr`, `Audiveris`, `oemer`, etc.). Never launch the next training run or publish a benchmark update without completing this loop + committing & pushing first.

## Core Principles (Standing Rules)

1. **NorthStar v0.3 (`261p`, `24/24` NC) is the sole active benchmark (`v0.2` retired).** Always pass `--no-strict-validate` on v0.3 `dev-v1` runs (required due to `omr-northstar@07b61f5`'s 15% normalized MuseScore-4 governance cap).
2. **Verify `assembly-serialize.exe` freshness before EVERY eval (MANDATORY):** Always check `converter/assembly-serialize/target/release/assembly-serialize.exe`'s build timestamp against `mscz-rs` `HEAD` and rebuild (`cargo build --release`) if stale. A stale binary silently hid `mscz-rs@323dbf5` during `iter25` and corrupts Bucket B vs Bucket A attribution.
3. **Full-spectrum NorthStar scoreboard — never cherry-pick `S_note`.** Always report the full headline composite (`NS Score`, `95% CI`, `Tier-Weighted NS`, `M_geom`, `Worst Stratum Q`, `CFR_max`), all 4 domain strata (`CDR`, `ALS`, `RWP`, `HWM`), `Δ_photo`, all 4 fidelity axes (`S_note`, `S_struct`, `S_expr`, `S_play`), human utility (`median_wFPP`, `mean_NTSR`, `NUPR`), and `Negative Controls (NMHR)`.
4. **Never conflate a scorer or exporter bug with a model bug.** Every failure must be traced across the full chain: `raw PNG → UniOMR beKern → bekern2musicxml → MusicXML → cer.py / omr-northstar scorer`. Fix the exact layer that broke.
5. **Visually eyeball actual PNGs and inspect raw `beKern` / MusicXML diffs (`read_file`).** Summary metrics hide catastrophic alignment bugs, silent `bekern2musicxml` drops, blank-page hallucinations, and archival scan failure modes.
6. **Verify hypotheses with fast CPU ablations — never guess.** Run read-only CPU checks (`CUDA_VISIBLE_DEVICES=""`) to confirm whether a `CFR` spike comes from model decoding, XML serialization, or CER alignment.
7. **Protect frozen evals & GPU.** Never modify frozen OMR-NorthStar ground-truth assets or manifests to flatter scores; verify `0` eval overlap on any training data; keep all 6 forensic scouts strictly read-only and CPU-only.
8. **Sealed `NorthStar-Vault-60` blind governance (MANDATORY):** **NEVER** eyeball, inspect per-page outputs, or tune heuristics/hyperparams on `NorthStar-Vault-60` — it is strictly a promotion-only aggregate gate via `tmp-train/mvd/eval_vault60_blind.py` (`NS_vault`, `HWM_vault`, `CFR_HWM_vault`, `NC_pass_rate`, `ALS_vault`, `CDR_RWP_vault`). Any break-glass audit requires explicit `--break-glass-audit --break-glass-reason` and is logged append-only.
9. **Ban eval-slug targeting & PIL-clone NC mirroring (MANDATORY):** Never curate training samples targeting specific NorthStar eval slugs/works or PIL-rendered synthetic clones of negative-control pages; improve general domain/era/substrate distributions instead.
10. **Log `--raw-decode` heuristic debt (`Δ_heur`) on every promotion candidate:** Run both guarded and `--raw-decode` inference and report `Δ_heur = NS_guarded - NS_raw` on every promotion candidate so inference-time guards never silently mask model capability regressions.
11. **Hyperparameter Discipline (Differentiable-First or Mandatory HPO):** Whenever a Bucket A (model/training) or Bucket C (inference) fix introduces a new hyperparameter (loss weight, probability, temperature, threshold, scaling factor), first evaluate whether it can be made **differentiable** and learned during training (with stability clamps); if not differentiable, wire it into **in-training online HPO** (`--online-hpo-every` / `--online-hpo-arms` / `DeficitJitController`) or **post-training decode HPO** (`EXP-HPO-01..04`) so it is actively optimized in every training session.
12. **Anti-Whack-a-Mole & Band-Aid Sunset Discipline (MANDATORY):** Never stack surface Bucket B/C workarounds on a recurring failure mode. Every scout and synthesis pass MUST enforce the **Anti-Whack-a-Mole & Recurrence Escalation Protocol** below and prune obsolete `# TEMPORARY-BAND-AID(...)` patches once upstream root causes are fixed.
13. **Strongest-Model Requirement for All Learning Scouts (MANDATORY):** Every forensic learning subagent — both the **6 core forensic scouts (Step 2)** and the **up-to-3 weakest-works visual eyeball subagents (Step 2b)** — MUST run on the **strongest available model tier** (use `Model="inherit"` when the coordinator is already on the strongest model, or the top reasoning tier e.g. `Model="pro"` — **NEVER** downgrade to a lighter/faster tier such as `flash` or `flash_lite`). Deep root-cause attribution across music notation, visual score inspection, token streams, and MusicXML diffs requires maximum reasoning and visual acuity.

---

## Step 1 — Apples-to-Apples NorthStar v0.3 Ledger

Present a compact comparison table benchmarking **Previous UniOMR Iter(s) → Current UniOMR Iter → Competitors (`homr`, `Audiveris`, `oemer`) → `Oracle GT`** on **NorthStar v0.3 (`261p`, `24/24` NC, `--no-strict-validate` on `dev-v1`)** across every mandatory NorthStar metric:

### Active v0.3 Reference Anchors

| Checkpoint | Benchmark | `NS Score` | `M_geom` | `NC Pass` | Notes |
|---|---|---:|---:|---:|---|
| **`EXP-L3 400`** | v0.3 (`261p`) | **55.77** | — | — | Current v0.3 `NS` headline champion |
| **`EXP-L5b 200`** | v0.3 (`261p`) | **55.06** | **69.91** | **24/24** | High `M_geom` / clean `24/24` NC anchor |

- **Headline Composite:** `NS Score`, `95% CI`, `Tier-Weighted NS`, `M_geom`, `Worst Stratum Q`, `CFR_max`.
- **Per-Domain Breakdown (`Q / CFR`):** `CDR` (Clean Digital Renders), `ALS` (Archival Library Scans), `RWP` (Real-World Photos), `HWM` (Handwritten Manuscripts), plus `Δ_photo` (`CDR → RWP` / photo drop).
- **4 Fidelity Axes:** `S_note`, `S_struct`, `S_expr`, `S_play`.
- **Human Utility:** `median_wFPP`, `mean_NTSR`, `NUPR`.
- **Pillar 3B Negative Controls:** `NMHR` (Non-Music Hallucination Rate) and non-music false-positive breakdown.
- **Sanity Callouts:** Flag any `Oracle GT < 1.0`, partial coverage, timeout/crash spikes, or `CFR` jumps immediately before attributing them to the model.

---

## Step 2 — Mandatory 6-Scout Parallel CPU Forensic Swarm (Strongest Model Tier Only)

Spawn **6 parallel read-only CPU subagents** (`typeName: "self"`, **strongest available model tier mandatory — e.g. `Model="inherit"` if coordinator is on the strongest model or top tier `Model="pro"`; NEVER downgrade to lighter/faster tiers**, explicit constraint: *STRICTLY READ-ONLY, ZERO FILE EDITS, CPU-only*). Each scout MUST cite exact piece IDs, measured deltas, and visual/token evidence, and MUST run **Recurrence Detection** (see protocol below) against the last `>= 2` NorthStar ledgers / `OUTCOME.md` files before proposing any fix:

1. **Scout 1 — `CDR`/`RWP` `CFR` & MusicXML Export / CER Alignment Autopsy:**
   - Inspect every `CDR` and `RWP` catastrophic failure (`CFR`) and worst-scoring outlier; eyeball input PNGs (`read_file`) alongside predicted `beKern`, exported MusicXML, and GT MusicXML.
   - Strictly distinguish **real model recognition errors** from **`bekern2musicxml` serialization bugs** (dropped voices, broken measure durations, clef/key/meter export bugs) and **`cer.py` / alignment scorer bugs**.
2. **Scout 2 — `ALS` (Archival Scans) Domain-Drop Autopsy (`CDR → ALS` Paired Delta):**
   - Rank the worst `CDR → ALS` paired drops; visually inspect paired clean vs archival scan PNGs (`read_file`).
   - Diagnose scan-specific bottlenecks: yellowed/bleed-through paper, low contrast, engraving/font shifts, border margins, skew, router saliency loss, and layout/system-break drift.
3. **Scout 3 — `HWM` (Handwritten) `CFR` & Human-Utility (`wFPP` / `NTSR` / `NUPR`) Autopsy:**
   - Rank all `HWM` pieces by `Q`, `CFR`, `wFPP`, `NTSR`, and `NUPR`; eyeball worst vs best handwritten PNGs (`read_file`).
   - Identify which failure modes drive `wFPP` / `NUPR` penalties (early `<eos>`, looping, wrong staff count, onset drift, catastrophic measure misalignment) vs usable near-miss outputs.
4. **Scout 4 — Expressive & Structural Fidelity (`S_expr`, `S_struct`, `S_play` vs `S_note`) Autopsy:**
   - Quantify the gap between `S_note` and `S_struct` / `S_expr` / `S_play` across all 4 domains.
   - Audit missing or mis-exported clefs, key/time signatures, barlines, ties, slurs, articulations, dynamics, beaming, tuplets, and multi-voice playability errors (`S_play`).
5. **Scout 5 — Pillar 3B Negative Controls (`NMHR`) & OOD Hallucination Autopsy:**
   - Inspect every non-music / negative-control page where the system emitted spurious notes (`NMHR > 0`); eyeball the actual PNGs (`read_file`).
   - Diagnose whether hallucinations originate from router threshold/saliency leakage, missing negative-control training exposure, decoder grammar forcing note emission, or empty-page post-processing.
6. **Scout 6 — Head-to-Head Competitor Differential (`omr_northstar.compare` vs `homr`, `Audiveris`, `oemer`, etc.):**
   - Run/read `omr_northstar.compare` piece-by-piece differentials against every evaluated competitor (`homr`, `Audiveris`, `oemer`, etc.).
   - Isolate the exact pieces, domains, and axes where competitors still beat UniOMR — and diagnose **why** (layout/staff-count stability, archival contrast robustness, expressive symbols, MusicXML validity, or negative-control rejection).

## Step 2b — Absolute Weakest-Works Visual Eyeball Swarm (MANDATORY, Up to 3 Subagents, Strongest Model Tier Only)

In addition to comparing regressions against previous iterations, **ALWAYS** pick out the **absolute weakest-scoring works across all 4 domains** (`CDR`, `RWP`, `ALS`, `HWM` — regardless of whether they regressed vs the prior iter!) and spawn **up to 3 parallel read-only CPU subagents** (**strongest available model tier mandatory — e.g. `Model="inherit"` if coordinator is on the strongest model or top tier `Model="pro"`; NEVER downgrade to lighter/faster tiers**, partitioned cleanly by work/domain so each subagent inspects unique works with zero overlap):
- Visually **eyeball the actual input PNGs (`read_file`)** alongside GT MusicXML, predicted `beKern`, and exported MusicXML.
- Diagnose **why** each weakest work scores poorly in absolute terms (e.g., dense 20–52 staff layout, handwriting ink/spacing, unusual notation/clefs/tuplets/repeats, OCR/layout misses, compiler/schema gaps).
- Propose concrete, non-whack-a-mole **next-iteration improvements** (data, architecture, representation, inference, or compiler) ranked by expected Q/NS lift.

---

## Anti-Whack-a-Mole & Recurrence Escalation Protocol (MANDATORY)

1. **Recurrence Detection (Required Before Proposing ANY Fix):**
   - Before recommending a fix, every scout MUST check the last `>= 2` NorthStar ledgers / `OUTCOME.md` files for the same failing page, CFR class, or symptom (e.g., `single-multirest`, `hallucination_loop`, `structural_collapse`).
   - If a failure mode recurs across `>= 2` consecutive runs after a prior Bucket B/C patch attempted to fix it, the scout MUST tag it **`[WHACK-A-MOLE ESCALATION]`**.
2. **Mandatory 4-Layer Root-Cause Trace (Forbids Stacking Surface Patches):**
   - Any **`[WHACK-A-MOLE ESCALATION]`** item **FORBIDS** adding another surface inference logit-penalty, post-hoc trimmer, or serializer workaround until ALL 4 upstream layers are audited with quantitative evidence:
     1. **Training GT & Sidecars:** Inspect actual manifest/sidecar tokens for GT contamination, schema drift, or sparsity (e.g., 77% uncollapsed multirests).
     2. **Loss, Tokenizer & Truncation:** Check CE loss weights, `<eos>` starvation, silent token-cap truncation, and RLVR reward blind spots.
     3. **Model Architecture & Capacity:** Compare checkpoints/configs across lineage transitions (e.g., decoder depth, FFN width, cross-KV, DeepStack).
     4. **Inference / Serializer Interaction:** Check whether an earlier patch is being bypassed or causing collateral damage (e.g., mid-system `<eos>` amputation).
3. **Mandatory Patch-Pruning / Band-Aid Sunset Rule:**
   - Whenever a temporary Bucket B/C workaround IS added (strictly for zero-retrain evaluation of an existing checkpoint), tag it in code with `# TEMPORARY-BAND-AID(root-cause: <cause>, sunset: <iter>)` and log it in the **Band-Aid Sunset Ledger** in `todo.md`.
   - As soon as the upstream root cause is fixed and verified on NorthStar, **actively delete/undo the obsolete Band-Aids** (and confirm `Δ_heur` drops) instead of letting brittle heuristics accumulate.

---

## Step 3 — Actionable Fix Categorization

Synthesize all 6 scout reports into a single ranked action table, strictly separating every finding into **four non-overlapping buckets** (never conflate a scorer/exporter bug with a model bug!). Flag any recurring item as **`[WHACK-A-MOLE ESCALATION]`** with its 4-layer root-cause trace, and list any obsolete `# TEMPORARY-BAND-AID(...)` patches ready for deletion:

| Bucket | Scope | Examples |
|---|---|---|
| **(A) Model / Training Fixes** | Architecture, router, loss, curriculum, data mix, augmentation | Archival scan augmentation, negative-control training samples, expressive token weighting, HW exposure |
| **(B) Export / Serialization (`bekern2musicxml`) Fixes** | `beKern → MusicXML` conversion & `mscz-rs` serialization | Multi-voice duration sync, ties/slurs/dynamics export, valid measure divisions, empty-score XML handling |
| **(C) Inference / Post-Processing Fixes** | Decoding, FSA grammar, tiling/scaling, empty-page gating | Negative-control confidence/ink gate, loop breaker, `max_len` / resolution handling |
| **(D) NorthStar Harness / CER Fixes** | `omr-northstar` runner, `cer.py`, alignment, or metric edge cases | Scorer alignment bug, Oracle GT `< 1.0` defect, parser crash on valid MusicXML |

For each item, record: **Root Cause → Affected Metric(s) → Exact Bucket `(A/B/C/D)` → Measured Evidence → Expected Gain**.

---

## Step 4 — Verify, Commit & Feed Into Next Iteration

1. **Zero-Drop Disposition Rule (act on ALL ready findings immediately):** Every finding across all 6 scouts MUST receive an explicit disposition — **`ACT-NOW`** (dispatched immediately in parallel CPU subagents across Buckets A/B/C/D without waiting for user prompting), **`DEFER-BLOCKED`** (genuine hard dependency such as frozen `v0.3` scorer or future GPU stage, logged in `todo.md`), or **`DROP`** (disputing/rejecting unnecessary or low-ROI recommendations is explicitly allowed — just state your evidence-backed rationale and log it in `todo.md`). **Never silently drop or park a ready finding.**
2. **Unit-test every fix on CPU** before touching the GPU:
   - Run relevant unit suites (`test_uni_omr.py`, `test_uni_decode.py`, `bekern2musicxml` round-trip tests, `omr-northstar` / `cer.py` tests).
   - Re-score affected NorthStar pieces on CPU (or verify `Oracle GT == 1.0` for Bucket D harness fixes) to prove the fix works without regressions.
   - Verify `0` eval overlap for any new training data added under Bucket A.
3. **Update ledgers (`progress.md`, `todo.md`, and `experiments/<exp_id>/OUTCOME.md` if run as an experiment)** with the full Step 1 NorthStar ledger and Step 3 categorized root-cause summary.
4. **Commit & push immediately after every verified change** using `Gregor Eesmaa <6941817+gregoreesmaa@users.noreply.github.com>` (in `sheet-music-converter` and every touched companion repo).
5. **Feed directly into the next iteration:** wire Bucket A/C wins into the next UniOMR training/eval run and Bucket B/D wins into the next `omr-northstar` / `bekern2musicxml` update (and note that when `suite31_hw` runs alongside OMR-NorthStar, run `learn-from-suite31` in tandem so both benchmarks stay synchronized).
