# PLAN — `2026-12-01T08-10-exp-d1-multicanvas-iiif-gold` (`EXP-D1`)

## 1. Platform Chosen & Rationale
- **Stage 1 (Harvest & Model-Free Slicing):** **Kaggle CPU/GPU** (or Local CPU `7800X3D`, `~8 CPU-hr`) — pure CPU IIIF fetch + Verovio DP alignment; zero local GPU contention.
- **Stage 2 (4k Warm-Start A/B):** **Modal A100** (or Colab A100, `~3.5 GPU-hr`) against identical-flag control on `uni_fullpage_iter16c_ready.jsonl`.

## 2. Identifiers for Follow-Up Queries
- **Kaggle Kernel (if run on Kaggle):** `gregoreesmaa/omr-exp-d1-iiif-gold` (`title == slug`, `"is_private": true`, `"enable_internet": true`)
- **Local Staging Dirs:** `D:\tmp\rism-gold-multicanvas\`, `D:\tmp\debussy-gold-modelfree\`, merged manifest `D:\tmp\uni_fullpage_iter17_d1.jsonl`
- **HF Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Dataset shard: `datasets/rism_gold_multicanvas_v25.tar`
  - Run ledger: `runs/2026-12-01T08-10-exp-d1-multicanvas-iiif-gold.json`
  - Eval JSON: `evals/2026-12-01T08-10-exp-d1-multicanvas-iiif-gold.json`

## 3. Required Training & Eval Data
- **Input Sources:**
  - `D:\tmp\hw-align\rism_pae_100k_gold_matches.jsonl` (`48` verified GOLD works, `1,838` IIIF canvases, PDM 1.0)
  - `D:\tmp\debussy-omr\train_pages\` (`95` archival Debussy pages) + permissive Debussy MusicXMLs (`pdmx`, `openscore-*`)
  - Base manifest: `D:\tmp\uni_fullpage_iter16c_ready.jsonl` (`60,719` rows)
- **Warm-Start Checkpoint:** `D:\tmp\iter16b-milestones\step_004000_ema.pt` (or `iter16b_s3` 4k EMA)
- **Zero-Poison / Zero-Eval-Overlap Guardrails (MANDATORY per `hw-gold-harvest`):**
  - Keep all 3 Tiers untouched: Tier 1 Decoy Z `>= 2.5` & gap `>= 0.05`; Tier 2 per-staff DTW `>= 0.22` & spread `<= 0.45`; Tier 3 2-best DP margin `>= 0.025/sys`.
  - `EvalLeakageGuard` blocking `suite31_hw`, NorthStar v0.1/v0.2, `gate20`, `hw-mozart-k458`, and the 4 held-out Debussy works (`berceuse-heroique`, `la-plus-que-lente`, `vetement-du-blesse`, `lindaraja`).
  - `0` OOV tokens, `PrefixState(strict=False)` pass, `bekern_canon.canonicalize_bekern_text()`, and mandatory **10% visual eyeball audit** before manifest merge.

## 4. Exact Code Changes & Launch Command
- **Code prerequisites (`tmp-train/mvd/modelfree_slicer.py`):**
  1. Add `--expand-canvases --max-canvases-per-work 25` propagating `m_start(c+1) = m_end(c)` with `[m_end(c)-1, m_end(c)+2]` DP window.
  2. Enable `extract_single_staff_musicxml` for `rej_staff_mismatch` where `vis_staves == 1`.
  3. Apply blue-channel contrast + dark-border trim **exclusively inside Stage 2/3 feature extraction** (never mutating saved training JPEGs).
- **Stage 1 Command (CPU):**
  ```powershell
  $env:CUDA_VISIBLE_DEVICES = ""
  .\.venv\Scripts\python.exe -u tmp-train/mvd/modelfree_slicer.py --gold-jsonl D:\tmp\hw-align\rism_pae_100k_gold_matches.jsonl --expand-canvases --max-canvases-per-work 25 --out-dir D:\tmp\rism-gold-multicanvas
  ```
- **Stage 2 Command (4k Warm-Start A/B on A100):**
  `train_uni_v2.py --init-from step_004000_ema.pt --fullpage-manifest uni_fullpage_iter17_d1.jsonl --fullpage-max-dim 1536 --multi-scale --stratified-fullpage --struct-token-loss-weight 3.0 --kd-hw-scale 0.0 --lr 2e-4 --muon-lr 3e-4 --eff-bs 16 --max-steps 4000 --save-every-minutes 5.0`

## 5. 5-Minute Checkpointing & Remote HF Resume Plan
- Stage 1 is idempotent per `(work_id, canvas_idx)` with atomic `.tmp` → `os.replace` writes and resumable JSONL append.
- Stage 2 saves every `5.0 min` and syncs rolling checkpoints to HF `checkpoints/2026-12-01T08-10-exp-d1-multicanvas-iiif-gold/`.

## 6. Evaluation Gate & Decision Tree
- **PROMOTE Gate:** `yield >= 400` verified real-HW archival pages (`0` errors in 10% eyeball audit) **AND** 4k warm-start beats `iter16c_ready` control by `>= +0.015` HW clean & photo F1 with `PR >= 0.945` and `NC = 4/4 PASS (0.0% NMHR)`.
- **KILL Gate:** Reject any work/batch with `> 2%` eyeball alignment error; kill training arm if 4k HW gain `< +0.008` or PR drops `> 0.010`.
- **Expected Gain:** `ΔHW F1 +0.04 to +0.08` (`0.277 → 0.32–0.36`), `ΔNS +3.0 to +6.0` (`34.4 → 37.5–40.5`).
