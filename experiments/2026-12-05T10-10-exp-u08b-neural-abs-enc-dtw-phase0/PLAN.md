# PLAN — EXP-U08b: Frozen UniOMR Encoder Column-Wise Banded 1D-DTW Analysis-by-Synthesis Phase-0 Gate (`2026-12-05T10-10-exp-u08b-neural-abs-enc-dtw-phase0`)

- **Experiment ID:** `EXP-U08b` (`2026-12-05T10-10-exp-u08b-neural-abs-enc-dtw-phase0`)
- **Status:** `PLANNED (READY — 0 CU CPU Phase-0 Gate)`
- **Baseline Commit:** `24561e2`
- **Parent / Superseded Experiment:** `EXP-U08` (`2026-12-04T03-45-exp-u08-sa-abs-rasterizer-dtw-rlvr`, `DISCARD`)
- **Dependencies:** Cached `EXP-U08` Phase-0 baseline (`D:\tmp\exp-u08-sa-abs-gate\phase0_spearman.json`), NorthStar v0.2 HWM pack (`D:\tmp\northstar-eval-pack-v0.2\manifest_hwm.json`), 10 cached NorthStar v0.2 model prediction directories (`D:\tmp\northstar-eval-runs-v0.2\`), and frozen UniOMR checkpoint (`D:\tmp\iter25-milestones\step_004000_ema.pt`).

---

## 1. One-Paragraph Summary & Hypothesis

In `EXP-U08`, raw Sauvola pixel-projection 1D-DTW (`SA-AbS`) failed its Phase-0 kill-gate on the 200 real historical handwritten manuscript (HWM) page-candidate pairs (`within-page ρ = +0.1636`, `dtw_sim ρ = -0.0061`, 10-candidate Top-1 rerank `0.3065` = `-6.14 pp` vs `exp_l2b_600` greedy `0.3679`) because verso ink bleed-through, cursive slurs, staff-line curvature, and 4-staff vertical crowding destroy raw pixel projections. **EXP-U08b** isolates a single architectural replacement: **replace Sauvola pixel projections with column-wise spatial feature embeddings from the frozen UniOMR visual encoder** (which is already trained to be invariant to archival paper/bleed/lighting/cursive ink across printed and handwritten scores), comparing each real HWM page against the Verovio-rendered PNG of each candidate MusicXML via **column-wise banded 1D-DTW cosine similarity (`Sakoe-Chiba`, `band_frac=0.15`)** on the **exact same 200 cached `EXP-U08` HWM pairs**. If frozen neural encoder features fail to clear the Phase-0 correlation and reranking gates on CPU (`0 CU`), we permanently close all render-and-compare (`AbS`) RLVR tracks.

---

## 2. Platform Chosen & Rationale

- **Platform:** **Local CPU only** (Ryzen 7 7800X3D, 64 GB RAM; `torch` CPU inference, `verovio` + `resvg_py` SVG→PNG rendering).
- **Compute Budget:** **`0 CU` / `$0`** (strictly zero cloud GPU burn and zero local GPU contention with active runs).
- **Estimated Wall-Clock:** `~10–15 min` on CPU for `20` HWM pages (encoded once) + `200` rendered candidate PNGs (`max_dim=1024`, incremental on-disk feature/score caching).

---

## 3. Identifiers for Follow-Up Queries

- **Experiment Folder:** `experiments/2026-12-05T10-10-exp-u08b-neural-abs-enc-dtw-phase0/`
  - Config: `config.json`
  - Runner: `run_phase0_neural_abs.py`
- **Baseline Reference JSON:** `D:\tmp\exp-u08-sa-abs-gate\phase0_spearman.json`
- **Local Output & Resume Cache Dir:** `D:\tmp\exp-u08b-neural-abs-phase0\`
  - Results JSON: `D:\tmp\exp-u08b-neural-abs-phase0\phase0_neural_abs_results.json`
  - Incremental pair cache: `D:\tmp\exp-u08b-neural-abs-phase0\pair_cache.jsonl`
  - Rendered candidate PNG cache: `D:\tmp\exp-u08b-neural-abs-phase0\rendered_pngs\`
- **Hugging Face Repo (`gregoreesmaa/sheet-music-converter-omr`):**
  - Eval JSON (uploaded on completion): `evals/2026-12-05T10-10-exp-u08b-neural-abs-enc-dtw-phase0.json`

---

## 4. Required Data & Exact 200 Cached Pairs

- **Baseline Reference (`EXP-U08`):** `D:\tmp\exp-u08-sa-abs-gate\phase0_spearman.json`
  - `n_pages = 20`, `n_models = 10`, `n_pairs = 200`
  - Baseline `SA-AbS`: `within_page_spearman.mean_vs_s_note = +0.1636`, `dtw_sim_vs_s_note = -0.0061`, `sa_abs_top1_rerank = 0.3065` vs `exp_l2b_600_greedy = 0.3679` (`iter22_s2_2k_greedy = 0.3225`, `oracle_top1 = 0.4162`).
- **Evaluation Pages (20 HWM pages, eval-only, zero training):** `D:\tmp\northstar-eval-pack-v0.2\manifest_hwm.json` (`10` clean + `10` photo verified HWM pages; images under `D:\tmp\northstar-eval-pack-v0.2\images\`).
- **Exact 10 Cached Candidate Models (`D:\tmp\northstar-eval-runs-v0.2\<model>\`):**
  1. `iter22_s2_2k`
  2. `iter21_s2_2k`
  3. `exp_l2b_200`
  4. `exp_l2b_400`
  5. `exp_l2b_600` (best greedy baseline: `s_note = 0.3679`)
  6. `exp_l2b_800`
  7. `exp_l2_800_no_overrun`
  8. `iter19_s2_4k`
  9. `exp_ssl01_step2000`
  10. `exp_l2b_600_mbr_hires`
- **Frozen Visual Encoder Checkpoint:** `D:\tmp\iter25-milestones\step_004000_ema.pt` (loaded via `eval_uni_suite31.load_uni_checkpoint(..., device=torch.device("cpu"))`, strictly `eval()` + `torch.inference_mode()`).

---

## 5. Exact Launch Command & Hyperparameters

```powershell
# 1. Dry-run verification (0s, checks config, baseline JSON, 200 pairs, checkpoint, and deps)
.\.venv\Scripts\python.exe -u experiments/2026-12-05T10-10-exp-u08b-neural-abs-enc-dtw-phase0/run_phase0_neural_abs.py `
  --config experiments/2026-12-05T10-10-exp-u08b-neural-abs-enc-dtw-phase0/config.json `
  --dry-run

# 2. Full CPU Phase-0 gate run (0 CU, ~10-15 min on CPU, auto-resumes from pair_cache.jsonl)
.\.venv\Scripts\python.exe -u experiments/2026-12-05T10-10-exp-u08b-neural-abs-enc-dtw-phase0/run_phase0_neural_abs.py `
  --config experiments/2026-12-05T10-10-exp-u08b-neural-abs-enc-dtw-phase0/config.json
```

**Key Hyperparameters (all locked in `config.json`):**
- `device = "cpu"` (strictly CPU-first; no GPU allocated)
- `max_dim = 1024` (matches UniOMR full-page encoder resolution; both real HWM page and Verovio-rendered candidate use `uni_omr._resize_fullpage_pil` + `uni_omr._pil_to_chw_tensor`)
- `keep_ratio_override = 1.0` (dense spatial grid from frozen encoder so no ink column is dropped by router thresholding)
- `n_vertical_bands = 4` (pools dense `(H_p, W_p, D)` encoder grid into `4` vertical bands per x-column, then averages column-wise banded 1D-DTW cosine across bands to preserve vertical system/staff ordering while allowing arbitrary handwritten horizontal x-stretch)
- `dtw_band_frac = 0.15` (identical Sakoe-Chiba band width to `EXP-U08`'s `sa_abs_verifier.sakoe_chiba_dtw_cosine`)

---

## 6. Incremental Checkpointing & Resume Plan

- Because this is a `0 CU` local CPU evaluation probe (`~10–15 min`), `run_phase0_neural_abs.py` appends each completed `(page_id, model_name)` score record to `D:\tmp\exp-u08b-neural-abs-phase0\pair_cache.jsonl` immediately after scoring and caches rendered candidate PNGs under `D:\tmp\exp-u08b-neural-abs-phase0\rendered_pngs\`.
- Re-running the exact launch command above automatically skips already-cached pairs and resumes from the last completed pair.
- Final aggregated metrics are written atomically (`.tmp` → `os.replace`) to `D:\tmp\exp-u08b-neural-abs-phase0\phase0_neural_abs_results.json`.

---

## 7. Evaluation Gate & Decision Tree ("What We Do With the Result")

All three **Hard Kill-Gate** criteria must pass simultaneously on the exact 200 cached `EXP-U08` HWM pairs:

| Gate Metric | `EXP-U08` Baseline (Pixel DTW) | `EXP-U08b` Hard Kill-Gate |
|---|---:|---:|
| **Within-page Spearman `ρ(enc_dtw_sim, s_note)` (mean)** | `+0.1636` (composite) | **`>= +0.60`** |
| **Global Spearman `ρ(enc_dtw_sim, s_note)` (`n=200`)** | `-0.0061` (`dtw_sim`) | **`>= +0.45`** |
| **10-Candidate Top-1 Rerank `s_note` vs `exp_l2b_600` (`0.3679`)** | `0.3065` (`-6.14 pp`) | **`>= +1.0 pp`** (`>= 0.3779`) |

- **PROMOTE (Phase-0 PASS → Queue Phase-1):** All 3 hard kill-gates pass (`ρ_within >= +0.60`, `ρ_global_enc_dtw >= +0.45`, Top-1 rerank `>= +1.0 pp` over `exp_l2b_600`) → write `OUTCOME.md` with `PROMOTE` verdict and design a fast GPU-batched Phase-1 neural render-and-compare reranker / RLVR reward ablation.
- **ITERATE:** `ρ_within ∈ [0.50, 0.59]` AND `ρ_global_enc_dtw >= +0.40` with positive rerank (`> 0.0 pp`) → run a single `0 CU` CPU follow-up ablating encoder layer depth (e.g., DeepStack `mem_levels[0]` vs `mem_levels[-1]`) or vertical band count (`n_vertical_bands ∈ {1, 4, 8}`).
- **DISCARD (Hard Kill — Permanently Close Render-and-Compare RLVR):** Fails kill-gate (`ρ_within < +0.60`, OR `ρ_global_enc_dtw < +0.45`, OR Top-1 rerank `< +1.0 pp`) → write `OUTCOME.md` with `DISCARD` verdict and **permanently close all render-and-compare (`SA-AbS` / `Neural-AbS`) RLVR tracks** (`0 CU` spent).
