# PLAN — `2026-12-05T10-15-exp-inf04-selective-bon4-verifier` (`EXP-INF-04`)

- **Experiment ID:** `2026-12-05T10-15-exp-inf04-selective-bon4-verifier`
- **Status:** `PLANNED`
- **Baseline Commit SHA:** `24561e2`
- **Origin:** Rank #4 (`0 CU` Local Probe) from the 21-agent 7-Experiment Weekly Post-Mortem (`EXP-INF03` pixel-jitter MBR retired as `TRUE DEAD END`).
- **Config File:** [`config.json`](config.json) | **Runner:** [`run_exp_inf04.py`](run_exp_inf04.py)

---

## 0. Hypothesis (Single Variable)

`EXP-INF03` failed because OOD pixel-jitter views (`sepia`, `clahe`, `binarize`) degraded every individual view (`-0.97` to `-2.03 pp`) and MBR majority voting collapsed toward shorter/simpler predictions.

**`EXP-INF-04` tests a strictly different inference-time mechanism:**
1. **Hard-failure-only trigger:** Run standard single-pass greedy decoding (`Pass-1`) on every page. Trigger fallback **ONLY** when Pass-1 exhibits a hard structural failure:
   - `no_eos` (truncation at `max_len`),
   - Rust `assembly-serialize` strict compile failure or `grammar.PrefixState` parse failure,
   - repetition / rest-bar loop (`repeat_ratio >= 0.35` or `>= 4` consecutive pure-rest bars),
   - interior-bar meter conservation failure (`r_meter < 0.80` with `>= 2` interior bars), OR
   - system-count mismatch (`sys_count_pred >= 1.5` and `|emitted_sys - round(sys_count_pred)| >= 1.0`).
2. **Same-image BoN-4 (`T=0.70`, `top_p=0.92`) + Gated-Dewarp Alt:** Keep the exact in-distribution Pass-1 image and reuse the cached encoder `memory` across `4` deterministic-seed stochastic decoder rollouts (`seeds=[101, 202, 303, 404]`), plus `1` gated-dewarp toggle candidate (un-dewarped raw image when Pass-1 used `oemer_staffline_vertical_dewarp`).
3. **Deterministic Rust Verifier Reranking with Three Guardrails:**
   - **Verifier score:** Weighted combination of strict Rust `assembly-serialize` compile success (`+1.00`), `eos_ok` (`+0.45`), `no_loop` (`+0.60`), `r_meter` (`+0.55`), staff/system-count agreement (`+0.40`), `mean_logprob` (`+0.35`), gated-dewarp tie-break (`+0.05`), minus decode-warning (`-0.10`) and excess rest-bar (`-0.25`) penalties.
   - **Swap Hysteresis (`0.05`):** A BoN candidate replaces Pass-1 **only** if `score_cand >= score_pass1 + 0.05`.
   - **NC Abstention Guard:** If Pass-1 is a clean empty abstention with `sys_count_pred <= 0.50` and `mean_logprob >= -0.05`, NEVER trigger BoN-4 — guarantees `24/24 NC PASS` (`0.0% NMHR`).
   - **Anti-Simplification Floor:** When Pass-1 has `>= 8` pitched notes and did not loop, penalize (`-1.50`) any candidate whose note count drops below `0.65 * pass1_notes` or whose emitted systems drop below `0.70 * sys_count_pred`, blocking trivial empty/truncated verifier hacks.

---

## 1. Platform Chosen & Rationale

- **Platform:** **Local RTX 4080 SUPER (16 GB VRAM, `BF16`, `--no-cudnn`)**
- **Cloud Cost:** **`0 CU`** (zero Colab / Modal / Kaggle quota spent)
- **Estimated Wall-Clock:** `~15 min` on NorthStar v0.3 (`261` pages; only the ~10–25% hard-failure tail triggers BoN-4, and encoder memory is shared across all 4 same-image samples).
- **Windows WDDM Guardrails:** `torch.backends.cudnn.enabled = False`, NCHW (no `--channels-last`), `VRAM <= 13.8 GB`, unbuffered `.\.venv\Scripts\python.exe -u`.

---

## 2. Identifiers for Follow-Up Queries

- **Local Runner:** `experiments/2026-12-05T10-15-exp-inf04-selective-bon4-verifier/run_exp_inf04.py`
- **Local Output Dir:** `D:\tmp\northstar-eval-runs-v0.3\exp_inf04_selective_bon4\`
  - MusicXML predictions: `D:\tmp\northstar-eval-runs-v0.3\exp_inf04_selective_bon4\musicxml\`
  - Incremental per-page telemetry cache: `D:\tmp\northstar-eval-runs-v0.3\exp_inf04_selective_bon4\page_cache.jsonl`
  - Run summary & kill-gate check: `D:\tmp\northstar-eval-runs-v0.3\exp_inf04_selective_bon4\inf04_summary.json`
  - Official NorthStar v0.3 report: `D:\tmp\northstar-eval-runs-v0.3\exp_inf04_selective_bon4\report.json`
- **Local Background Task ID / Log Path:** *(Record on launch)*
- **Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-05T10-15-exp-inf04-selective-bon4-verifier.json`
  - Eval report: `evals/2026-12-05T10-15-exp-inf04-selective-bon4-verifier_northstar_v03.json`

---

## 3. Required Eval Data & Checkpoints

- **Baseline Checkpoint (Read-Only):** `D:\tmp\iter25-milestones\step_004000_ema.pt`
  - Measured NorthStar v0.3 baseline (`261p`): `NS = 54.18`, `Tier-W = 64.88`, `CDR = 78.28 (14.74% CFR)`, `RWP = 78.37 (10.13% CFR)`, `ALS = 0.00% CFR`, `HWM = 41.01 (25.0% CFR)`, `24/24 NC PASS (0.0% NMHR)`.
  - *(Script also supports `--ckpt` override to verify against `EXP-L3 400` or `EXP-L5b 400` without code edits.)*
- **Evaluation Pack:** `D:\tmp\northstar-eval-pack-v0.3\manifest.json` (`261` pages including `24` negative controls; zero training data touched; zero `CC-BY-NC`).
- **Rust Verifier Binary:** `converter/assembly-serialize` (`--release`, located via `dual_verifier.find_assembly_serialize_bin()`; mandatory assertion `rust_pages + empty_abstain == n_pages` and `py_fallback == 0` for clean Rust parity).

---

## 4. Exact Launch Commands & Hyperparameters

### A. Dry-Run Verification (`0 GPU`, CPU-only self-test)
```powershell
.\.venv\Scripts\python.exe -u experiments\2026-12-05T10-15-exp-inf04-selective-bon4-verifier\run_exp_inf04.py `
  --config experiments\2026-12-05T10-15-exp-inf04-selective-bon4-verifier\config.json `
  --dry-run
```

### B. Full Local RTX 4080 SUPER Run (`0 CU`)
```powershell
.\.venv\Scripts\python.exe -u experiments\2026-12-05T10-15-exp-inf04-selective-bon4-verifier\run_exp_inf04.py `
  --config experiments\2026-12-05T10-15-exp-inf04-selective-bon4-verifier\config.json `
  --ckpt D:\tmp\iter25-milestones\step_004000_ema.pt `
  --manifest D:\tmp\northstar-eval-pack-v0.3\manifest.json `
  --out-dir D:\tmp\northstar-eval-runs-v0.3\exp_inf04_selective_bon4
```

### C. Official NorthStar v0.3 Scoring (CPU, Stdlib)
```powershell
.\.venv\Scripts\python.exe -u tmp-train\mvd\eval_northstar_runner.py `
  --manifest D:\tmp\northstar-eval-pack-v0.3\manifest.json `
  --pred-dir D:\tmp\northstar-eval-runs-v0.3\exp_inf04_selective_bon4\musicxml `
  --system-name exp-inf04-selective-bon4 `
  --out D:\tmp\northstar-eval-runs-v0.3\exp_inf04_selective_bon4\report.json
```

### D. Key Hyperparameters (from `config.json`)
| Parameter | Value | Purpose |
|---|---|---|
| `bon.n_samples` / `temperature` / `top_p` | `4` / `0.70` / `0.92` | Same-image stochastic candidates sharing encoder memory |
| `bon.include_gated_dewarp_alt` | `true` | Adds un-dewarped greedy alt when Pass-1 dewarp fails |
| `triggers.r_meter_min` / `sys_diff_min` | `0.80` / `1.0` | Hard structural failure triggers |
| `reranker.hysteresis_margin` | `0.05` | Candidate must beat Pass-1 by `>= 0.05` to swap |
| `nc_abstention_guard` | `lp >= -0.05`, `sys_pred <= 0.50` | Preserves `24/24 NC PASS` (`0.0% NMHR`) |
| `anti_simplification_floor` | `note_ratio >= 0.65`, `sys_ratio >= 0.70` | Blocks short/empty verifier hacks (`-1.50` penalty) |

---

## 5. 5-Minute Checkpointing & Resume Plan

- Every completed page atomically writes `<page_id>.musicxml` (`*.tmp` → `os.replace`) and appends a structured JSON record to `page_cache.jsonl`.
- `inf04_summary.json` is atomically flushed at least every **`5.0` minutes** (and every `10` pages, plus on `SIGINT`/`SIGTERM`/normal exit).
- **Resume Command (if interrupted):** Re-run the exact Launch Command above with `--resume`; already-exported pages with valid `<page_id>.musicxml` + cache entries are skipped with zero lost work.

---

## 6. Evaluation Gate & Decision Tree

All metrics are compared apples-to-apples on **NorthStar v0.3 (`261p`)** against single-pass `step_004000_ema.pt` (`NS = 54.18`, `CFR_HWM = 25.0%`, `24/24 NC PASS`) with `rust_pages + empty_abstain == n_pages` asserted.

| Hard Kill-Gate Metric | Required Threshold |
|---|---|
| `ΔCFR_HWM` | **`<= -5.0 pp`** (at least `-5 pp` reduction in HWM catastrophic failures) |
| `ΔNS` (NorthStar v0.3) | **`>= +1.5`** overall NorthStar points |
| Clean / CDR Trigger Rate | **`<= 10.0%`** of clean printed pages |
| Median Per-Page Latency Overhead | **`<= +5.0%`** vs Pass-1 single-pass |
| Negative Controls (`NC`) | **`24/24 PASS`** (`NMHR == 0.0%`, zero regressions) |

- **PROMOTE:** All 5 gates pass → wire selective BoN-4 + Rust verifier behind an opt-in `--selective-bon4` flag in `eval_uni_northstar_infer.py` (and evaluate on `suite31_hw` + `EXP-L5b 400`).
- **ITERATE:** `ΔCFR_HWM <= -5.0 pp` OR `ΔNS >= +1.0` with `24/24 NC PASS`, but clean trigger `> 10%` or median latency `> +5%` → spawn a single `0 CU` tightening pass (`N=2`, stricter `r_meter < 0.70`).
- **DISCARD:** Fails `ΔCFR_HWM <= -5.0 pp` OR `ΔNS < +1.5` OR any NC regression → permanently retire inference-time BoN/reranking (consistent with `INF03-C`'s complexity caution) and concentrate all compute on SFT (`EXP-Z1`) and RLVR (`EXP-L6`).
