# PLAN — EXP-U02: Real-Substrate Transplanting (`2026-12-04T03-45-exp-u02-real-substrate-transplanting`)

- **Experiment ID:** `EXP-U02` (`2026-12-04T03-45-exp-u02-real-substrate-transplanting`)
- **Tier:** Tier 1 — Zero Label-Poisoning Risk (**READY NOW**)
- **Status:** `PLANNED (READY)`
- **Baseline Commit:** `ad24f75`
- **Dependencies:** Commercial-allowlist unlabeled archival HW pool (`D:\tmp\unlabeled-10k-real\rism_hw` + `mega_corpus_200gb` HW archives) + `hw-score-sim@v0.10.19`

## 1. Hypothesis & Mechanism

A large fraction of the sim-to-real HW gap (measured by Tier-1/Tier-2 realism classifiers) comes from real archival paper physics that procedural noise models approximate poorly: non-uniform rag/laid-paper fibers, foxing, binding gutter shadows, iron-gall halos, ink bleed-through, and genuine **verso-ghosting** from the reverse side of the folio. **EXP-U02** eliminates this substrate gap with **0% label noise**:
1. **Offline Pure-Substrate Extraction (`~25 min` CPU):** For each unlabeled real archival HW page $I_{\text{real}}$, apply a `31×31` high-pass local-background filter to mask foreground notation ink, followed by morphological dilation + fast Telea/Navier-Stokes inpainting to recover a clean, notation-free real archival substrate $B_{\text{real}}$ preserving authentic paper texture, yellowing, binding edges, and faint verso-ghosting.
2. **Online Beer–Lambert Multiplicative Blending (`< 2 ms/page`):** During `hw-score-sim@v0.10.19` synthesis (or online training augmentation), composite exact-GT synthetic ink transmission $T_{\text{ink}} \in (0, 1]$ onto a randomly sampled real substrate $B_{\text{real}}$ via physical Beer–Lambert attenuation $I_{\text{syn}} = B_{\text{real}} \odot T_{\text{ink}}^{\gamma}$ (with matched paper-white normalization and ink-SNR floor `>= 3.5`).

**Expected Impact:** Zero label noise (`100%` exact `bekern --full` GT), cuts real-vs-sim substrate RF AUC sharply, projecting **`+6–10 pp` HW F1**.

## 2. Platform Chosen & Rationale

- **Platform:** **Local CPU** (`~25 min` offline bank build of `2,000–5,000` substrates; `< 2 ms/page` online compositing) + **RTX 4080 SUPER / Colab A100** for 2k-step controlled A/B validation against `iter23_s2`.
- **Estimated Wall-Clock & Cost:** `25 min` CPU (`$0`) for bank build + `~1.5 h` A100 (`~14 CU`) or `~3 h` local 4080S (`$0`) for A/B proxy.

## 3. Identifiers for Follow-Up Queries

- **Local Substrate Bank:** `D:\tmp\exp-u02-real-substrates\bank\` (`JPEG q=92` or lossless WebP + `substrates_manifest.jsonl`)
- **Local A/B Run Dir:** `D:\tmp\mvd-runs\exp-u02-substrate-ab\`
- **Hugging Face Repo (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-04T03-45-exp-u02-real-substrate-transplanting.json`
  - Substrate bank shard: `datasets/exp_u02/real_substrates_bank_v1.tar`
  - Checkpoints: `checkpoints/exp_u02_substrate_ab/`
  - Eval JSON: `evals/2026-12-04T03-45-exp-u02-real-substrate-transplanting_suite31_hw.json`

## 4. Required Training & Eval Data

- **Unlabeled Source Pool:** `D:\tmp\unlabeled-10k-real\rism_hw` (`5,707` PDM-1.0/CC0 pages) + `19c–21c` commercial-allowlist archival pages from `mega_corpus_200gb` (**ZERO** BnF Gallica/`debussy-omr`, **ZERO** `CC-BY-NC`, **ZERO** `suite31_hw` / `NorthStar` eval pages).
- **Exact-GT Ink Source:** `hw-score-sim@v0.10.19` clean-paper (`clean_paper=True`) renders with exact `bekern --full` labels.
- **Baseline Checkpoint (for A/B proxy):** `checkpoints/iter23_s2/milestones/step_002000_ema.pt` (once `iter23_s2` reaches 2k) or `EXP-L1 400` (`NS 54.86`).

## 5. Exact Launch Command & Hyperparameters

```powershell
# Step 1: Extract real-archival substrate bank (25 min local CPU)
.\.venv\Scripts\python.exe -u tmp-train/mvd/exp_u02_extract_substrates.py `
  --in-dir D:\tmp\unlabeled-10k-real\rism_hw `
  --out-dir D:\tmp\exp-u02-real-substrates\bank `
  --hp-kernel 31 `
  --dilate-px 3 `
  --inpaint-radius 5 `
  --max-residual-ink-frac 0.015 `
  --target-count 3000 `
  --workers 12 `
  --save-every-minutes 5.0

# Step 2: Controlled 2k-step A/B proxy (Real-Substrate Beer-Lambert vs procedural paper)
.\.venv\Scripts\python.exe -u tmp-train/mvd/uni_omr.py `
  --init-from D:\tmp\iter23_s2\step_002000_ema.pt `
  --manifest D:\tmp\uni_fullpage_iter23.jsonl `
  --real-substrate-bank D:\tmp\exp-u02-real-substrates\bank `
  --real-substrate-prob 0.60 `
  --beer-lambert-gamma-range 0.85,1.20 `
  --min-ink-snr 3.5 `
  --steps 2000 --no-cudnn --bf16 `
  --gpu-ema-decay 0.99 --gpu-ema-every 1 `
  --save-every-minutes 5.0 `
  --out-dir D:\tmp\mvd-runs\exp-u02-substrate-ab
```

## 6. 5-Minute Checkpointing & Resume Plan

- **Bank extraction:** Writes per-page substrate atomically (`*.tmp` → `os.replace`) and updates `substrates_manifest.jsonl` every `5.0 min`; supports `--resume`.
- **A/B training:** `--save-every-minutes 5.0` atomic `.tmp` → `os.replace` for both raw & EMA checkpoints; if run on Colab, syncs rolling checkpoints every `10–15 min` to HF `checkpoints/exp_u02_substrate_ab/`.
- **Resume command:** Append `--resume` to Step 1 or Step 2.

## 7. Evaluation Gate & Decision Tree

- **Bank QA Gate (before GPU A/B):** Eyeball 30 random substrates + 30 Beer–Lambert composites: `< 1.5%` residual foreground ink ghosts, zero readable phantom noteheads from original page, ink-SNR `>= 3.5` on 100% of composites, online overhead `< 2 ms/page`.
- **GPU A/B Metrics:** 45-piece `suite31_hw` (`HW11_valid` clean/photo, `PR` clean/photo) + NorthStar v0.2 (`NS`, `HWM`, `CFR_HWM`, `4/4` NC) + NorthStar v0.3 (`24/24` NC).
- **PROMOTE:** `HW11_valid` photo or clean improves `>= +1.5 pp` OR `HWM` improves `>= +2.0 Q` with `<= -0.5 pp` PR drift and `100%` NC PASS → wire `real_substrate_bank_v1.tar` into `hw-score-sim` & `iter24` online augmentation (`p=0.60`).
- **ITERATE:** Substrate RF AUC drops `>= 0.08` but `HW11_valid` gain is `+0.5..+1.4 pp` → tune Beer–Lambert gamma / verso-ghosting attenuation and combine with `EXP-U04` CMA-ES ink-stroke knobs.
- **DISCARD:** `HW11_valid` gain `< +0.5 pp` or phantom-ink hallucinations increase `NMHR > 0%` → discard bank.
