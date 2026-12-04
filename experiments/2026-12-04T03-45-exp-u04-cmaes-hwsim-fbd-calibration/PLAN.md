# PLAN — EXP-U04: Closed-Loop CMA-ES Simulator Calibration via FBD (`2026-12-04T03-45-exp-u04-cmaes-hwsim-fbd-calibration`)

- **Experiment ID:** `EXP-U04` (`2026-12-04T03-45-exp-u04-cmaes-hwsim-fbd-calibration`)
- **Tier:** Tier 1 — Zero Label-Poisoning Risk (**READY NOW**)
- **Status:** `PLANNED (READY)`
- **Baseline Commit:** `ad24f75`
- **Dependencies:** `hw-score-sim@v0.10.19`, `doc-photo-degrade`, frozen `UniOMR` encoder (`EXP-L1 400` or `iter23_s2 2k`), commercial-allowlist unlabeled HW pool

## 1. Hypothesis & Mechanism

Manual tuning of `hw-score-sim` + `doc-photo-degrade` knobs has pushed realism significantly, yet a frozen `UniOMR` feature classifier still separates synthetic HW from real archival HW at **RF AUC `0.922`**. Rather than hand-guessing ~35 coupled stroke, spacing, wobble, ink-bleed, and degradation parameters, **EXP-U04** closes the loop automatically using unlabeled real HW with **100% exact labels**:
1. **Cluster Real Unlabeled HW (`K = 16`):** Embed `~5,000` commercial-allowlist real archival HW pages (`18c–21c` era-balanced per `VARIANCE.md`) through the frozen `UniOMR` encoder and fit `K = 16` scribe/era clusters $(\mu_k, \Sigma_k)$.
2. **Closed-Loop CMA-ES Optimization:** For each cluster (or mixture), optimize `~35` continuous `hw-score-sim@v0.10.19` + `doc-photo-degrade` parameters using **CMA-ES** to minimize **Fréchet Backbone Distance (`FBD`)** + domain-discriminator RF AUC against cluster $k$, subject to a hard **ink-SNR floor `>= 3.5`** and **symbol-legibility guardrail** (preventing degenerate blank/blurry optima).
3. **Export Calibrated Scribe Presets:** Emit `16` JSON preset profiles directly consumable by `hw-score-sim` for `iter24+` data generation (composable with `EXP-U02` real substrates).

**Expected Impact:** Drives real-vs-sim RF AUC from `0.922 -> <= 0.72` with `100%` exact `bekern --full` labels, projecting **`+6–12 pp` compounding HW F1** across `iter24+`.

## 2. Platform Chosen & Rationale

- **Platform:** **Local CPU (Ryzen 7 7800X3D, 12 workers for fast `hw-score-sim` batch renders) + Local RTX 4080 SUPER** for frozen `UniOMR` backbone embedding (`~20 ms/page` batched).
- **Estimated Wall-Clock & Cost:** `~6 h` pilot (`16` clusters × `40` CMA-ES generations × `16` pop × `8` pages/eval, `$0`, `0 CU`).

## 3. Identifiers for Follow-Up Queries

- **Local Work Dir:** `D:\tmp\exp-u04-cmaes-fbd\`
- **Calibrated Presets Output:** `D:\tmp\exp-u04-cmaes-fbd\calibrated_presets_k16.json`
- **Hugging Face Repo (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-04T03-45-exp-u04-cmaes-fbd-calibration.json`
  - Calibrated presets & bench report: `evals/2026-12-04T03-45-exp-u04-cmaes-fbd_report.json`

## 4. Required Data & License Compliance

- **Real Unlabeled Target Pool:** `5,000` commercial-allowlist archival HW pages (`18c–21c`, strictly excluding `suite31_hw`, `NorthStar`, BnF Gallica/`debussy-omr`, `CC-BY-NC`).
- **Digital Score Seeds for Sim Rendering:** `200` diverse commercial-allowlist MusicXML scores (`1–6` staves, mixed meters/keys, `0` eval overlap).
- **Frozen Feature Extractor:** `EXP-L1 400` or `iter23_s2 2k` EMA encoder (frozen, `eval()` mode).

## 5. Exact Launch Command & Hyperparameters

```powershell
# Step 1: Extract frozen UniOMR embeddings & fit K=16 scribe/era clusters
.\.venv\Scripts\python.exe -u tmp-train/mvd/exp_u04_cmaes_fbd.py fit-clusters `
  --ckpt D:\tmp\exp-l1-400\step_000400.pt `
  --real-hw-dir D:\tmp\unlabeled-10k-real\rism_hw `
  --k-clusters 16 `
  --out-dir D:\tmp\exp-u04-cmaes-fbd

# Step 2: Run CMA-ES calibration per cluster (ink-SNR floor >= 3.5, save every 5 min)
.\.venv\Scripts\python.exe -u tmp-train/mvd/exp_u04_cmaes_fbd.py optimize `
  --clusters-path D:\tmp\exp-u04-cmaes-fbd\clusters_k16.npz `
  --ckpt D:\tmp\exp-l1-400\step_000400.pt `
  --score-pool D:\tmp\exp-u04-cmaes-fbd\seed_scores `
  --generations 40 --popsize 16 --pages-per-eval 8 `
  --min-ink-snr 3.5 `
  --workers 10 `
  --save-every-minutes 5.0 `
  --out-dir D:\tmp\exp-u04-cmaes-fbd
```

## 6. 5-Minute Checkpointing & Resume Plan

- CMA-ES optimizer state (`es.pickle` + per-generation best knob vector + `FBD`/RF-AUC history) is saved atomically (`*.tmp` → `os.replace`) every generation (`< 5 min`) per cluster.
- **Resume command:** Re-run Step 2 with `--resume` (continues from latest completed cluster & generation).

## 7. Evaluation Gate & Decision Tree

- **Metrics:** (1) Held-out `FBD` reduction (`%`), (2) Held-out Real-vs-Sim RF AUC (`target <= 0.72` from `0.922`), (3) `VARIANCE.md` anti-collapse check (`variance_ratio in [0.85, 1.25]`, `within_page_std_ratio >= 0.85`, `ink_SNR >= 3.5`), (4) 30-page human/agent eyeball legibility check, and (5) downstream 2k-step SFT A/B on `suite31_hw` + NorthStar.
- **PROMOTE:** Held-out RF AUC `<= 0.72` AND `FBD` drops `>= 35%` AND eyeball legibility `>= 95%` AND `VARIANCE.md` anti-collapse passes → commit calibrated `K=16` presets to `hw-score-sim` and generate `iter24` Wave-1 synthetic HW.
- **ITERATE:** RF AUC lands in `0.73–0.82` → inspect top RF discriminator features (e.g., beam geometry, ledger-line thickness, paper substrate) and either expand knob parameterization or pair with `EXP-U02` real substrates.
- **DISCARD:** RF AUC stays `> 0.85` or CMA-ES collapses onto illegible/low-variance presets despite SNR floor → discard automated search and log discriminator diagnostics.
