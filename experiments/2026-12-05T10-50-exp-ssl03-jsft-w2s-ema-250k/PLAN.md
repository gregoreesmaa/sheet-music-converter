# PLAN — `EXP-SSL-03`: Joint SFT (`80%`) + Weak-to-Strong EMA SSL (`20%`) on `250k` Unlabeled Real-HW Tail (`2026-12-05T10-50-exp-ssl03-jsft-w2s-ema-250k`)

- **Experiment ID:** `EXP-SSL-03` (`2026-12-05T10-50-exp-ssl03-jsft-w2s-ema-250k`)
- **Status:** `DEFERRED / PARKED` *(HARD HOLD until `Wave 11` XML-twin GOLD + `EXP-D14..D16` + `iter26` SFT → `EXP-L5b` RLVR hit a measured data/pseudo-label plateau.)*
- **Baseline Commit SHA:** `24561e2`
- **Depends On:** `Wave 11` GOLD harvest + `iter26` SFT plateau confirmation + implementation of the `80/20` joint SFT + W2S EMA cosine / `InkTokenRouter` saliency KL branch in `tmp-train/mvd/uni_omr.py` (or dedicated joint trainer).

---

## 1. Why Deferred & Scientific Motivation

At current `HW11_valid = 0.5425`, supervised XML-twin GOLD (`Wave 11`), synthetic-HW realism upgrades (`EXP-D14..D16`), `iter26` SFT, and `EXP-L5b` RLVR deliver strictly higher OOD return per CU than unsupervised SSL. `EXP-SSL-03` is formalized now so it is ready to trigger **the moment** labeled GOLD + pseudo-label scaling plateaus.

**Why `EXP-SSL-01` Failed (`NS 51.98 -> 2.19`) & How `EXP-SSL-03` Fixes It:**
- `EXP-SSL-01` used post-SFT **Gram-only** encoder anchoring with a frozen decoder. Gram matrices are invariant to $O(d)$ orthogonal rotations, so the encoder rotated its feature basis out of the frozen decoder's `K/V` subspace.
- `EXP-SSL-03` eliminates that failure mode with **three coupled invariants**:
  1. **Joint `80%` Labeled SFT + `20%` Unlabeled Real-HW Tail (`mega_corpus_200gb`):** The decoder and encoder co-adapt continuously on `80%` labeled `bekern-full` SFT pages (`iter26+` manifest), while `20%` of each batch consumes the **pseudo-label-rejected real-HW tail** (`~250k` pages where pseudo-labeling confidence was too low to enter SFT).
  2. **Direct Cosine EMA Feature Matching (NO Gram-only anchoring):** Student sees an asymmetric photo/ink-corrupted view of the unlabeled real-HW page; EMA teacher (`decay = 0.996`) sees the clean/weak view. Direct per-token cosine alignment breaks $O(d)$ rotational invariance and locks feature geometry.
  3. **`InkTokenRouter` W2S Saliency KL + `0.10` L2 Visible-Token Anchor:** Distills the EMA teacher's weak-view router saliency distribution into the student's strong-view `InkTokenRouterV2` via KL divergence (`w = 0.20`), plus a `0.10` L2 visible-token anchor to prevent drift from the decoder's `K/V` manifold.

**Hard Geometric & Data Invariants:**
- **ZERO horizontal or vertical flips** (`ZERO_HV_FLIP_POLICY = True` — music notation is non-mirror-invariant).
- **Aspect-locked crops only** (`[0.85, 1.15]` relative aspect, `[0.85, 1.0]` scale).
- **Commercial-clean allowlist only:** `PDM-1.0` / `CC0-1.0` / `CC-BY-4.0` (ZERO `CC-BY-NC`, ZERO `suite31_hw` / NorthStar `HWM` overlap via 64-bit `dhash` Hamming `<= 6`).
- **`VARIANCE.md` Real-HW Era Quotas:** `<=18c <= 45%`, `19c >= 20%`, `20c_21c >= 35%`, `era=unknown <= 5%`.
- **HF Storage Cap:** Rolling `<= 20 GB` unlabeled `.tar` wave shards so total HF repo footprint stays strictly **`<= 75 GB`**.

---

## 2. Two-Stage Budget & Hard Kill Protocol (`4 CU` Canary / `<= 22 CU` Full)

### Stage 1 — Step-500 Canary (`~4 CU`, `500` steps)
- **Platform:** Google Colab **`H100 -> A100` ONLY** (BF16 native; ZERO L4 fallback).
- **Warm-Start:** Active flagship `iter26+` SFT EMA checkpoint (at plateau).
- **Canary Health & Kill-Gate (step `500`, `0` exceptions):**
  - `mem_erank >= 16.0`, `tok_std >= 0.20`, `within_cos <= 0.65`, zero NaNs.
  - **Zero `K/V` subspace drift:** `NS v0.3` within `>= -0.5` of the warm-start SFT checkpoint AND **`24/24` NC PASS (`0.0% NMHR`)**.
  - **HWM / `HW11_valid` signal:** Positive slope on `HWM` or `HW11_valid_photo` (or `>= +0.3 pp` vs matched `80%`-only SFT control).
  - **HARD KILL:** If `NS v0.3` drops `> 0.5` or `mem_erank < 12.0` at step `500` → **STOP immediately** (total spend capped at `~4 CU`).

### Stage 2 — Full Joint SFT + W2S EMA Run (`<= 22 CU` total, `3,000` steps)
- Unlocked **only** if Stage 1 Canary passes all gates.
- Evaluates `step_001500_ema.pt` and `step_003000_ema.pt` on **NorthStar v0.3 (`261p`)** + **`suite31_hw` (`90p`)**.

---

## 3. Identifiers for Follow-Up Queries

- **Colab Session:** `exp-ssl03-jsft-w2s-ema-250k`
- **Local Staging / Eval Dir:** `D:\tmp\colab-exp-ssl03\` and `D:\tmp\exp-ssl03-milestones\`
- **Hugging Face (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-05T10-50-exp-ssl03-jsft-w2s-ema-250k.json`
  - Checkpoints: `checkpoints/exp_ssl03_jsft_w2s_ema_250k/` (`step_000500_ema.pt`, `step_001500_ema.pt`, `step_003000_ema.pt`)
  - Rolling unlabeled tail shards: `datasets/exp_ssl03/tail_wave0/` (`<= 20 GB`, deleted after wave completes)
  - Eval JSONs: `evals/2026-12-05T10-50-exp-ssl03-jsft-w2s-ema-250k_{ns_v03,suite31_hw}.json`

---

## 4. Exact Launch Commands & 5-Minute Checkpointing / HF Auto-Resume

```powershell
# 1. Dry-run (verifies spec & HF shards; zero GPU cost)
.\experiments\2026-12-05T10-50-exp-ssl03-jsft-w2s-ema-250k\launch_exp_ssl03.ps1 -Stage canary -DryRun

# 2. Stage 1 Canary (~4 CU, 500 steps — ONLY after GOLD/pseudo plateau is confirmed)
.\experiments\2026-12-05T10-50-exp-ssl03-jsft-w2s-ema-250k\launch_exp_ssl03.ps1 -Stage canary -ConfirmPlateauUnlocked

# 3. Stage 2 Full (<= 22 CU, 3000 steps — ONLY after Stage 1 Canary passes)
.\experiments\2026-12-05T10-50-exp-ssl03-jsft-w2s-ema-250k\launch_exp_ssl03.ps1 -Stage full -ConfirmPlateauUnlocked
```

- **5-Minute Checkpointing & Auto-Resume:** `--save-every-minutes 5.0` (atomic `.tmp -> os.replace` for raw + EMA) with HF startup auto-resume from `checkpoints/exp_ssl03_jsft_w2s_ema_250k/` and periodic + `SIGTERM`/final HF sync.
- **Pre-Launch Perf Gate (`.agents/skills/optimize-training-perf/SKILL.md`):** Before Stage 2 Full, run the mandatory 20-step perf gate (`GPU util >= 85%`, `data-wait <= 15%`, zero NaNs) and verify numerical parity of the `80%` SFT branch when `--ssl-unlabeled-frac 0.0`.

---

## 5. Falsifiable Evaluation Gate & Decision Tree

- **PROMOTE:** Beats matched-step `100%`-SFT control on **`HWM >= +1.5`** AND **`HW11_valid >= +1.5 pp`** (with `PR` non-regressed, `S_expr_text >= -0.01`, and **`24/24` NC PASS**) → fold `80/20` W2S EMA SSL into the flagship Stage 2 recipe and rotate across the full `250k` unlabeled real-HW tail.
- **ITERATE:** `HWM` / `HW11_valid` improves `+0.5` to `+1.5` with zero `K/V` drift → sweep unlabeled ratio `0.20 -> 0.15` or visible-token L2 anchor `0.10 -> 0.05`.
- **DISCARD (Hard Kill):** Step-500 canary regresses `NS v0.3 > 0.5` or Stage 2 gains `< +0.5 pp` on `HW11_valid` vs matched SFT control → close post-SFT / joint-SFT SSL track and reallocate 100% of compute to GOLD data harvesting + SFT + RLVR.
