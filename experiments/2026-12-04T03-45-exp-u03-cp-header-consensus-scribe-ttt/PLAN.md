# PLAN — EXP-U03: Cross-Page Header Consensus + Anchor-to-Hard Scribe TTT + Scribe-VICM (`2026-12-04T03-45-exp-u03-cp-header-consensus-scribe-ttt`)

- **Experiment ID:** `EXP-U03` (`2026-12-04T03-45-exp-u03-cp-header-consensus-scribe-ttt`)
- **Tier:** Tier 1 — Zero Label-Poisoning Risk (**READY NOW** for diagnostic/eval; inference-time & multi-page adaptation)
- **Status:** `PLANNED (READY)`
- **Baseline Commit:** `ad24f75`
- **Dependencies:** Frozen champion checkpoint (`EXP-L1 400` `NS 54.86` or `iter23_s2 2k` EMA); multi-page manuscript test packets (NorthStar HWM multi-folio works + `suite31_hw` multi-page manuscripts)

## 1. Hypothesis & Mechanism

Real archival manuscripts are multi-page books written by a **single scribe** with consistent instrumentation, staff count, clef/key/meter headers, and calligraphic style — yet current `UniOMR` decodes every page independently from scratch, causing catastrophic `4→3` staff drops, key/clef drift, and cold-start scribe errors. **EXP-U03** exploits unlabeled multi-page book structure in three composable, zero-poisoning stages:
1. **Cross-Page Manuscript Header Consensus (`CP-HeaderConsensus`, zero-grad):** Decode all pages in a manuscript (Pass 1), aggregate posterior distributions over `(staff_count, clefs, key_sig, time_sig)` weighted by per-page `mscz-rs` bar-math validity, and run Pass 2 with a **soft logit prior (`λ = 3.0`)** equipped with a **change-point release gate** (drops prior immediately when local visual evidence strongly signals a genuine movement/meter/key change).
2. **Manuscript-Pooled Anchor-to-Hard Scribe TTT (`MP-ScribeTTT`):** Select the top-25% highest-confidence, `mscz-rs` bar-math-verified **anchor pages** in the manuscript, run `6–8` gradient steps of **rank-4 encoder-only LoRA** (`lr=1e-4`, strict KL anchor to base weights), then re-decode the remaining hard pages of that manuscript (resetting LoRA between manuscripts).
3. **Zero-Grad Visual In-Context Memory (`Scribe-VICM`):** Extract `M = 16` pooled scribe-prototype visual memory tokens from the manuscript's anchor pages and prepend them to encoder memory during cross-attention (zero test-time backprop; evaluated as a fast latency alternative to `MP-ScribeTTT`).

**Expected Impact:** Directly kills `4→3` staff-drop failures and scribe-specific clef/notehead confusions, projecting **`+6–10 pp` HW F1** on multi-page manuscripts.

## 2. Platform Chosen & Rationale

- **Platform:** **Local RTX 4080 SUPER (BF16)** for fast `CP-HeaderConsensus` + `MP-ScribeTTT` evaluation (`~30–60 min`), or **Colab A100** if training `Scribe-VICM` prototype projector (`~2 h`, `~19 CU`).
- **Estimated Wall-Clock & Cost:** `45 min` local 4080S (`$0`) for Phase A (`CP-HeaderConsensus` + `MP-ScribeTTT` eval) + optional `2 h` A100 (`~19 CU`) for Phase B (`Scribe-VICM`).

## 3. Identifiers for Follow-Up Queries

- **Local Eval Dir:** `D:\tmp\exp-u03-scribe-ttt\`
- **Hugging Face Repo (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-04T03-45-exp-u03-cp-header-consensus-scribe-ttt.json`
  - Checkpoints (if Phase B `Scribe-VICM` trained): `checkpoints/exp_u03_scribe_vicm/`
  - Eval JSON: `evals/2026-12-04T03-45-exp-u03-cp-header-consensus-scribe-ttt_eval.json`

## 4. Required Training & Eval Data

- **Eval Benchmarks:**
  - `suite31_hw` (`data-gen/score-corpus/suite31/suite31_hw_manifest.json`) grouped by manuscript/work ID (plus multi-folio sibling pages from the same archival manuscript where available, strictly **unlabeled** at test time).
  - NorthStar v0.2 & v0.3 HWM multi-page benchmark (`4/4` v0.2 NC + `24/24` v0.3 NC; single-page NC items must pass with zero false triggers).
- **Baseline Checkpoint:** `EXP-L1 400` (`NS 54.86`) and `iter23_s2 2k` EMA (evaluated identically with and without `EXP-U03`).

## 5. Exact Launch Command & Hyperparameters

```powershell
# Phase A1: Zero-grad CP-HeaderConsensus (Pass 1 -> Pass 2, lambda=3.0 + change-point release)
.\.venv\Scripts\python.exe -u tmp-train/mvd/exp_u03_scribe_adapt.py `
  --ckpt D:\tmp\exp-l1-400\step_000400.pt `
  --mode cp-header-consensus `
  --header-prior-lambda 3.0 `
  --changepoint-kl-thresh 2.5 `
  --out-dir D:\tmp\exp-u03-scribe-ttt\phase_a1

# Phase A2: MP-ScribeTTT (rank-4 encoder LoRA, 6-8 steps on top-25% bar-math anchors)
.\.venv\Scripts\python.exe -u tmp-train/mvd/exp_u03_scribe_adapt.py `
  --ckpt D:\tmp\exp-l1-400\step_000400.pt `
  --mode mp-scribe-ttt `
  --lora-rank 4 --ttt-steps 8 --ttt-lr 1e-4 `
  --anchor-top-frac 0.25 --require-bar-math-valid `
  --header-prior-lambda 3.0 `
  --out-dir D:\tmp\exp-u03-scribe-ttt\phase_a2
```

## 6. 5-Minute Checkpointing & Resume Plan

- Per-manuscript predictions, Pass-1/Pass-2 consensus headers, and LoRA diagnostics are written atomically (`*.tmp` → `os.replace`) after each manuscript (`< 1 min`/manuscript); `--resume` skips completed manuscripts.
- Any Phase B `Scribe-VICM` training uses `--save-every-minutes 5.0` and HF rolling sync every `10–15 min`.

## 7. Evaluation Gate & Decision Tree

- **Metrics:** `HW11_valid` clean/photo, NorthStar `HWM`, `CFR_HWM`, `4→3` staff-drop count, `4/4` v0.2 & `24/24` v0.3 NC PASS (`NMHR = 0.0%`), and added latency per page (`<= +1.5 s/page` target for production).
- **PROMOTE:** `CP-HeaderConsensus` alone improves `HWM >= +2.0 Q` OR cuts `4→3` staff drops `>= 50%` with `0` NC regressions → ship immediately into multi-page inference & WebUI batch mode; promote `MP-ScribeTTT` / `Scribe-VICM` if it adds a further `>= +2.5 pp` HW F1 within latency budget.
- **ITERATE:** `CP-HeaderConsensus` helps on uniform movements but hurts on mid-manuscript meter/key changes → lower `changepoint-kl-thresh` and add per-system header confidence gating.
- **DISCARD:** Net gain `< +1.0 pp` HW F1 or `MP-ScribeTTT` drifts on noisy anchor pages (`CFR_HWM` increases) → discard TTT and keep only verified zero-grad consensus if positive.
