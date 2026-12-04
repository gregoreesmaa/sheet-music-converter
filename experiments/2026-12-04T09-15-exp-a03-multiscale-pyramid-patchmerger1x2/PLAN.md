# PLAN — EXP-A03: `/4+/8+/16` Multi-Scale Context Pyramid + `PatchMerger1x2` (`2026-12-04T09-15-exp-a03-multiscale-pyramid-patchmerger1x2`)

- **Experiment ID:** `EXP-A03` (`2026-12-04T09-15-exp-a03-multiscale-pyramid-patchmerger1x2`)
- **Track:** Architecture Ablation — Multi-Scale Spatial Resolution & Context Pyramid (`+0.52M` params)
- **Status:** `PLANNED (QUEUED — depends on iter23_s2 best EMA)`
- **Baseline Commit:** `e61eeb3`
- **Dependencies:** `iter23_s2` best EMA (`checkpoints/iter23_s2/milestones/step_002000_ema.pt` or best of `2k/4k/6k` EMA on HF `gregoreesmaa/sheet-music-converter-omr`)

---

## 1. Hypothesis & Architectural Mechanism

Dense handwritten polyphony and multi-staff orchestral/quartet pages suffer from a two-sided resolution bottleneck in the standard isotropic `/16` `PatchMerger2x2` backbone:
- **Vertical under-resolution:** Isotropic `2×2` merging collapses vertical staff-line pitch resolution (`16 px` per token), blurring tight ledger lines, accidentals, and densely stacked chords (`EXP-ARCH-02` previously proved anisotropic `PatchMerger1x2` breaks this ceiling).
- **Missing coarse `/16` structural context & fine `/4` post-merger detail:** While `UniOMRV2Backbone` currently fuses `p2_unshuffled` into `p3`/`p4` at `/8`, it lacks (a) a wider `/16` receptive-field context branch for system braces, grand-staff brackets, and multi-bar alignment, and (b) a direct high-frequency `P2 (/4)` residual skip onto the routed `mem_post_merger` tokens that feed DeepStack decoder layer 0.

**EXP-A03** combines three synergistic, warm-start-safe upgrades totaling **`+0.52M` params** in `tmp-train/mvd/uni_omr_v2.py`:

1. **Anisotropic `PatchMerger1x2` (`aniso_patch_merger=True`, `max_mem_tokens=3072`):**
   - Enables `PatchMerger1x2` (`/8` vertical × `/16` horizontal effective patch stride, preserving `2×` vertical staff-line fidelity).
   - Warm-starts cleanly from `iter23_s2`'s `PatchMerger2x2` weights via the existing `warm_start_patch_merger_2x2_to_1x2` operator (`uni_omr_v2.py`), preserving pretrained feature alignment from step 0.
   - Caps routed encoder tokens at `max_mem_tokens=3072` to keep A100/4080S memory and step latency bounded while doubling vertical density over active staff bands.
2. **Zero-Init `/16` Coarse Context Branch into `p4` (`+0.32M` params):**
   - Adds a parallel stride-2 coarse context path off `p3` (`(B, c3, H/8, W/8)` → stride-2 DW-sep conv to `/16` → `3×3` DW + `1×1` PW context block → bilinear upsample back to `/8` → **zero-init `1×1` projection** added residually into `p4`).
   - Expands the effective spatial receptive field across adjacent staves and measure boundaries without sacrificing `/8` localization; exact identity at step 0.
3. **Zero-Init `P2 (/4)` `PixelUnshuffle(2)` Skip onto Routed `mem_post_merger` (`+0.20M` params):**
   - Projects `p2_unshuffled` (`(B, 4*c2, H/8, W/8)`) through a lightweight `1×1` bottleneck + `GroupNorm` + `SiLU` + **zero-init `1×1` projection** to `d_model`, pools horizontally `1×2` to match `PatchMerger1x2`'s `/8 × /16` grid, and gathers at the router's `kept_idx` to add directly onto `mem_post_merger` (which feeds DeepStack early decoder fusion).
   - Injects crisp `/4` glyph edges (dots, accidentals, flags, thin ledger lines) directly into the visual memory without perturbing step-0 representations.

**Parameter & Compute Overhead:** `+0.52M` params (`+0.32M` `/16` context branch + `+0.20M` `P2` post-merger skip); `~45 min` for `2,000` steps on Colab A100 BF16; 100% ONNX/WebGPU exportable (builds on already-tested `TestBekernFullAnisoExport` `aniso_patch_merger=True` path).

---

## 2. Platform Chosen & Rationale

- **Platform:** **Google Colab A100** (`H100 -> A100` ONLY — strictly **zero L4 fallback**, 30 retry rounds × 60s backoff on transient 503).
- **Rationale:** `PatchMerger1x2` (`max_mem_tokens=3072`) + `/4+/8+/16` pyramid adds slight attention sequence length over `/16`; `2,000`-step BF16 proxy warm-started from `iter23_s2` best EMA runs in `~45 min` on A100 (`~10–12 CU`) or `~22 min` on H100. Local RTX 4080 SUPER remains dedicated to NorthStar v0.3 (`261p`) + `suite31_hw` (`90p`) evaluations.
- **Pre-Launch Perf & Parity Gate (`.agents/skills/optimize-training-perf/SKILL.md`):**
  - Run a 20-step dry gate (`--steps 20 --log-every 1 --eval-every 999999`) before committing to 2k steps: verify `warm_start_patch_merger_2x2_to_1x2` loads with `0` missing/shape-mismatch warnings, `0` NaNs, both zero-init branches emit exact `0.0` delta at step 0, `steps/s >= 0.60` (A100), and peak VRAM `<= 36 GB` (A100) / `<= 13.8 GB` (if ever run on local 4080S).
  - **NO `--torch-compile`** and **NO `--channels-last`**.

---

## 3. Identifiers for Follow-Up Queries

- **Colab Session:** `exp-a03-ms-pyramid-1x2`
- **Local Staging / Eval Output Dir:** `D:\tmp\exp-a03-multiscale-pyramid-patchmerger1x2\`
- **Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-04T09-15-exp-a03-multiscale-pyramid-patchmerger1x2.json`
  - Rolling & milestone checkpoints: `checkpoints/exp_a03_multiscale_pyramid_patchmerger1x2/` (`latest/`, `milestones/step_001000_ema.pt`, `step_002000_ema.pt`, `step_002000_raw.pt`)
  - `suite31_hw` (`90p`) eval JSON: `evals/2026-12-04T09-15-exp-a03_suite31_hw.json`
  - `NorthStar v0.3` (`261p`) eval JSON: `evals/2026-12-04T09-15-exp-a03_northstar_v03.json`

---

## 4. Required Training & Eval Data

- **Warm-Start Checkpoint:** `iter23_s2` best EMA (`checkpoints/iter23_s2/milestones/step_002000_ema.pt` or best verified milestone on HF `gregoreesmaa/sheet-music-converter-omr`), automatically remapping `PatchMerger2x2 -> PatchMerger1x2` via `warm_start_patch_merger_2x2_to_1x2` if source checkpoint is `/16` (or loading directly if already `aniso_patch_merger=True`). Control arm = exact same `iter23_s2` checkpoint evaluated with identical decode flags.
- **Training Manifest & Shards (100% Commercial-Allowlist, ZERO `CC-BY-NC`, ZERO eval overlap):**
  - Manifest: `datasets/iter23/uni_fullpage_iter23_colab.jsonl` (`18,408` Exit-0 pure `bekern-full` rows, `0` OOV, `0` eval overlap)
  - Shards: `datasets/iter23/shards/iter23_shard_*.tar`
  - RISM Style Pool: `datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar` (`142.3 MB`, PDM-1.0 / CC0)
  - Stratified preset: `v9_iter23` (1:1 match with `iter23_s2`).
- **Evaluation Benchmarks (ONLY NorthStar v0.3 `261p` + `suite31_hw` `90p`):**
  - **`suite31_hw` (`90p`):** `data-gen/score-corpus/suite31/suite31_hw_manifest.json` (`31` printed + `14` real HW × `clean`/`photo` = `90` pages; report `PR`, `HW14`, `HW11_valid`, `All45`, `DecOK` domain-separated).
  - **`NorthStar v0.3` (`261p`):** `D:\tmp\northstar-eval-pack-v0.3\manifest.json` (`261` pages incl. `24` Negative Controls; assert `rust_pages == n_pages` and `24/24` non-vacuous NC PASS `NMHR = 0.0%`).

---

## 5. Exact Launch Command & Hyperparameters

```powershell
# 0. Unit tests (CPU, <10s): warm_start_patch_merger_2x2_to_1x2, /16 branch & P2 skip zero-init parity, max_mem_tokens=3072, ONNX export
.\.venv\Scripts\python.exe -m pytest tmp-train/mvd/test_multiscale_pyramid_1x2.py -q

# 1. Colab A100 Launch (2,000-step proxy, short-proxy EMA 0.99/1, 5-min atomic ckpt + HF sync)
.\.venv\Scripts\python.exe -u tmp-train/mvd/run_colab_iter.py `
  --session exp-a03-ms-pyramid-1x2 `
  --gpu-preference H100,A100 `
  --exp-id 2026-12-04T09-15-exp-a03-multiscale-pyramid-patchmerger1x2 `
  --init-from checkpoints/iter23_s2/milestones/step_002000_ema.pt `
  --manifest datasets/iter23/uni_fullpage_iter23_colab.jsonl `
  --stratified-preset v9_iter23 `
  --steps 2000 --milestones 1000,2000 `
  --eff-bs 16 --bf16 --no-torch-compile `
  --gpu-ema-decay 0.99 --gpu-ema-every 1 `
  --aniso-patch-merger `
  --max-mem-tokens 3072 `
  --use-p4-coarse-ctx-branch `
  --use-p2-post-merger-skip `
  --pyramid-lr-mult 2.0 `
  --text-aux-loss-weight 0.25 `
  --require-bekern-full-gt `
  --save-every-minutes 5.0 `
  --hf-sync-every-minutes 10.0 `
  --hf-out checkpoints/exp_a03_multiscale_pyramid_patchmerger1x2

# 2. Post-Run Apples-to-Apples Eval on Local RTX 4080 SUPER (compare BOTH RAW and EMA!)
# 2a. suite31_hw (90p)
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_uni_suite31.py `
  --ckpt D:\tmp\exp-a03-multiscale-pyramid-patchmerger1x2\step_002000_ema.pt `
  --manifest data-gen/score-corpus/suite31/suite31_hw_manifest.json `
  --max-dim 1536 --max-len 4096 --use-grammar --use-mtp-spec --oemer-dewarp `
  --suppress-early-eos --bf16 --no-cudnn `
  --out D:\tmp\exp-a03-multiscale-pyramid-patchmerger1x2\step_002000_ema_suite31_hw.json

# 2b. NorthStar v0.3 (261p)
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_northstar_runner.py `
  --ckpt D:\tmp\exp-a03-multiscale-pyramid-patchmerger1x2\step_002000_ema.pt `
  --pack-manifest D:\tmp\northstar-eval-pack-v0.3\manifest.json `
  --max-dim 1536 --max-len 6144 --use-grammar --use-mtp-spec --oemer-dewarp `
  --suppress-early-eos --bf16 --no-cudnn `
  --out-dir D:\tmp\exp-a03-multiscale-pyramid-patchmerger1x2\step_002000_ema_ns_v03
```

*Short-proxy EMA note:* Uses `--gpu-ema-decay 0.99 --gpu-ema-every 1` (`0.99^2000 = 1.9e-9`, zero step-0 lag) and explicitly compares `step_002000_ema.pt` vs `step_002000_raw.pt` on `suite31_hw` in `OUTCOME.md`.

---

## 6. 5-Minute Checkpointing & Ephemeral-VM HF Resume Plan

- **Local Atomic Saves:** `--save-every-minutes 5.0` writes raw & EMA checkpoints via `.tmp` → `fsync` → `os.replace`.
- **Ephemeral-VM HF Sync & Auto-Resume:** On startup, the Colab worker checks HF `checkpoints/exp_a03_multiscale_pyramid_patchmerger1x2/latest/` and automatically resumes from the latest saved step if preempted. Rolling checkpoints push to HF every `10 min` plus on `SIGTERM` / final flush; milestones (`1000`, `2000`) are archived under `milestones/`.
- **Manual Resume Command:** Re-run the exact Step 1 launch command above with `--resume-from-hf checkpoints/exp_a03_multiscale_pyramid_patchmerger1x2/latest/`.
- **3–5 Minute Early Health Check-In:** Inspect live logs within 3–5 min to verify `BF16` active, `warm_start_patch_merger_2x2_to_1x2` applied cleanly, `max_mem_tokens <= 3072` respected (no VRAM spike), finite `ce_loss`, non-zero grad norms on both `/16` context and `P2` skip branches, and 5-min checkpoint loop healthy.

---

## 7. Evaluation Gate & Decision Tree (NorthStar v0.3 `261p` + `suite31_hw` `90p` ONLY)

All deltas are measured apples-to-apples against the exact `iter23_s2` best EMA warm-start checkpoint under identical decode flags. Mandatory honesty checks: `rust_pages == n_pages` (`0` Python fallback), `0` silent truncation regressions, and **`24/24` NorthStar v0.3 NC PASS (`NMHR = 0.0%`)**.

- **PROMOTE (Go-Gate — wire into `iter24` flagship):**
  - `suite31_hw` **`HW11_valid >= +1.5 pp`** (clean or photo, without regressing the other by `> 0.5 pp`), **AND**
  - `NorthStar v0.3` (`261p`) **`HWM >= +2.0` Q-pts** with `24/24` NC PASS (`NMHR = 0.0%`), **AND**
  - `suite31_hw` **`PR >= 0.975`** (clean & photo non-regressing).
  - **Action:** Promote `/4+/8+/16` Multi-Scale Context Pyramid + `PatchMerger1x2` (`max_mem_tokens=3072`) into `iter24` default config, extend `TestBekernFullAnisoExport` to cover the `/16` context branch and `P2` skip, and stack with any passing `EXP-A01`/`EXP-A02` winners.
- **ITERATE:**
  - `HW11_valid` lands in **`[+0.5, +1.5) pp`** OR `HWM` lands in **`[+0.8, +2.0)`** with `PR >= 0.975` and `24/24` NC PASS, OR `max_mem_tokens=3072` clips dense 6–8 staff pages (`ink_recall < 0.95`):
  - **Action:** Run a zero-retrain inference-time ablation raising `--max-mem-tokens` to `4096`/`6144` and zeroing `/16` vs `P2` skip individually to isolate the winning branch, then queue a targeted follow-up.
- **DISCARD:**
  - `HW11_valid < +0.5 pp` AND `NorthStar v0.3 HWM < +0.8`, OR `PR < 0.975`, OR any `NorthStar v0.3` NC failure (`< 24/24`).
  - **Action:** Keep new pyramid flags default-off (`False`), record findings in `OUTCOME.md`, and reallocate A100 slot to the next highest-ROI DAG experiment.
