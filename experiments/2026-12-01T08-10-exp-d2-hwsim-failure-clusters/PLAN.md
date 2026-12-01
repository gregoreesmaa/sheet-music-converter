# PLAN — `2026-12-01T08-10-exp-d2-hwsim-failure-clusters` (`EXP-D2`)

## 1. Platform Chosen & Rationale
- **Stage 1 (Synthesis):** **Kaggle CPU** (or Local CPU `7800X3D`, 6 workers, `~3 CPU-hr` for `4,500` pages) — deterministic CPU rendering via `hw-score-sim` + `assembly-serialize.exe bekern`.
- **Stage 2 (4k Warm-Start A/B):** **Modal A100** (`~3.5 GPU-hr`) or **Local RTX 4080 SUPER** (`~4.5 GPU-hr`, `--no-cudnn`, `VRAM <= 13.8 GB`).

## 2. Identifiers for Follow-Up Queries
- **Kaggle Kernel (if run on Kaggle):** `gregoreesmaa/omr-exp-d2-hwsim-clusters` (`title == slug`, `"is_private": true`)
- **Local Staging Dirs:** `D:\tmp\hwsim-v095-train-clusters\`, merged manifest `D:\tmp\uni_fullpage_iter17_d2.jsonl` (`65,219` rows)
- **HF Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Dataset shard: `datasets/hwsim_v095_failure_clusters_4500.tar`
  - Run ledger: `runs/2026-12-01T08-10-exp-d2-hwsim-failure-clusters.json`
  - Eval JSON: `evals/2026-12-01T08-10-exp-d2-hwsim-failure-clusters.json`

## 3. Required Training & Eval Data
- **Permissive Source Pools:** `openscore_lieder`, `nifc_polish`, `openscore_sq`, `pdmx`, `mscx5000` (ZERO `CC-BY-NC`, hard eval blocklist excluding `suite31_hw`, NorthStar v0.1/v0.2, `gate20`, `hw-mozart-k458`).
- **3 Targeted Slices (`+4,500` total):**
  - **Slice A (`1,500` pages, `hwsim_v095_sparse_34st`):** 3–4 staff scores with `--sparse-staff-mask-prob 0.55` replacing `50–85%` of measures on 1–2 staves with exact `<rest measure="yes"/>` before both rendering and `bekern` export.
  - **Slice B (`1,000` pages, `hwsim_v095_mixedkey`):** Genuine transposing + programmatically per-staff transposed 2–5 staff scores + mid-piece `<clef number="2">` and `<ending number="1|2">` volta brackets.
  - **Slice C (`2,000` pages, `hwsim_v095_archival_phys`):** `1,000` `hairline_irongall` (`0.55–0.95 px`, `ΔL=15–35`, verso show-through `alpha=0.08–0.18`) + `1,000` `archival_frame_lowres_sq` (35% dark scanner borders + ruler/color-checker, 50% `1150×820` bicubic MTF pass).
- **Mandatory Round-Trip Gate:** Every Slice A & B modified MusicXML must pass `bekern → bekern2musicxml → strict-xml` with `Strict Note F1 >= 0.995`, `0` OOV, and `PrefixState(strict=False)` valid before rendering.

## 4. Exact Code Changes & Launch Command
- **Companion repo (`C:\Users\grego\projects\hw-score-sim`):** Add `hairline_irongall` & `archival_frame_lowres_sq` presets in `styles.py` / `layout_quirks.py` / `stroke_engine.py`; run `pytest` and commit/push upstream.
- **Renderer (`tmp-train/mvd/render_hwsim_v09_train.py`):** Add `--sparse-staff-mask-prob` and `--mixedkey-transpose` pre-passes with round-trip verification.
- **Stage 1 Command (CPU):**
  ```powershell
  $env:CUDA_VISIBLE_DEVICES = ""
  .\.venv\Scripts\python.exe -u tmp-train/mvd/render_hwsim_v09_train.py --out-dir D:\tmp\hwsim-v095-train-clusters --workers 6 --sparse-34st 1500 --mixedkey 1000 --archival-phys 2000
  ```
- **Stage 2 Command (4k Warm-Start A/B):**
  `train_uni_v2.py --init-from step_004000_ema.pt --fullpage-manifest uni_fullpage_iter17_d2.jsonl --fullpage-max-dim 1536 --multi-scale --stratified-fullpage --struct-token-loss-weight 3.0 --kd-hw-scale 0.0 --lr 2e-4 --muon-lr 3e-4 --eff-bs 16 --max-steps 4000 --save-every-minutes 5.0`

## 5. 5-Minute Checkpointing & Remote HF Resume Plan
- Stage 1 is resumable per stem with atomic `.tmp` → `os.replace` JPEG + label writes; upload final tar to HF `datasets/hwsim_v095_failure_clusters_4500.tar`.
- Stage 2 saves every `5.0 min` and syncs rolling checkpoints to HF.

## 6. Evaluation Gate & Decision Tree
- **PROMOTE Gate:** Faint-sepia 3-piece mean `>= 0.16` (up from `0.090`), `berceuse` predicts `3/3` staves & `lindaraja` `4/4` staves, overall HW F1 `>= +0.025` over `iter16c_ready` control, `PR >= 0.945`, `NC = 4/4 PASS (0.0% NMHR)`.
- **KILL Gate:** Kill/redesign any slice whose target sub-group fails to gain `>= +0.02` at 4k steps or causes `> 0.008` printed regression.
- **Expected Gain:** `ΔHW F1 +0.05 to +0.09` (`0.277 → 0.33–0.37`), `ΔNS +5.5 to +9.5` (`34.4 → 40–44`, `HWM CFR 70% → 45–50%`).
