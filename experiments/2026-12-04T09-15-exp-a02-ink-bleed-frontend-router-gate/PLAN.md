# PLAN — EXP-A02: `InkBleedFrontend` + Bleed-Aware Router Gate (`2026-12-04T09-15-exp-a02-ink-bleed-frontend-router-gate`)

- **Experiment ID:** `EXP-A02` (`2026-12-04T09-15-exp-a02-ink-bleed-frontend-router-gate`)
- **Track:** Architecture Ablation — Archival Ink-Bleed & Sepia/Photo Robustness (`+0.18M` params)
- **Status:** `PLANNED (QUEUED — depends on iter23_s2 best EMA)`
- **Baseline Commit:** `e61eeb3`
- **Dependencies:** `iter23_s2` best EMA (`checkpoints/iter23_s2/milestones/step_002000_ema.pt` or best of `2k/4k/6k` EMA on HF `gregoreesmaa/sheet-music-converter-omr`)

---

## 1. Hypothesis & Architectural Mechanism

Forensic analysis of `suite31_hw` photo and `NorthStar v0.3` `HWM` failures shows two coupled photometric failure modes on archival handwritten manuscripts and phone captures:
1. **Show-through / bleed-through & chromatic ink-vs-paper ambiguity:** Verso iron-gall ink bleeds through thin rag paper as warm brown/yellowish ghost strokes, while phone shadows and sepia foxing create low-frequency luminance drops that raw RGB convolutions struggle to separate from true recto ink.
2. **Router budget pollution (`InkTokenRouterV2`):** Because `InkTokenRouterV2`'s high-pass ink prior responds to high-contrast bleed-through and paper stains, the top-`k` token budget wastes slots on verso ghosting and foxing instead of recto staff lines and noteheads — causing `4→3` staff drops and phantom note hallucinations on photo/archival pages.

**EXP-A02** adds two lightweight, zero-init/identity-warm-started modules totaling **`+0.18M` params** in `tmp-train/mvd/uni_omr_v2.py`:

1. **`InkBleedFrontend` (`+0.04M` params, pre-backbone at full input resolution):**
   - Computes an 8-channel physics-motivated photometric tensor from input RGB $I \in [0, 1]^{B \times 3 \times H \times W}$:
     - Raw `RGB` (3 ch)
     - Local Beer–Lambert reflectance contrast `(bg - RGB) / (bg + eps)` (3 ch), where `bg` is a fast strided large-kernel background estimate (`AvgPool2d(31, stride=1, padding=15)` or `max_pool` morphological paper envelope)
     - Chromatic opponent channels `R - B` (1 ch, separates warm iron-gall/sepia bleed & foxing from neutral/dark recto ink) and `G - 0.5*(R + B)` (1 ch, captures greenish/cyan paper tint & lighting casts)
   - Passes the 8-channel tensor through a compact `3×3` depthwise + `1×1` pointwise residual block (`DWConv2d(8, 8, k=3, p=1) -> GroupNorm -> SiLU -> PWConv2d(8, 3, k=1)`) whose **final `1×1` pointwise conv is zero-initialized**, outputting `x_clean = x + Δx_frontend` directly into `backbone.stage1`.
   - At step 0, `Δx_frontend ≡ 0`, guaranteeing bit-exact identity warm-start from `iter23_s2`.
2. **Bleed-Aware Foreground Gate inside `InkTokenRouterV2` (`+0.14M` params):**
   - Adds a dedicated foreground-vs-bleed gating head on `feat_2d` (`(B, D, H', W')`) inside `InkTokenRouterV2`:
     $$g_{\text{fg}}(x, y) = \sigma\!\left(\text{Conv}_{1\times 1}(\text{feat\_2d}) + 2.0\right)$$
     *(with a lightweight `3×3` DW + `1×1` PW bottleneck if `D=768`, initialized so the final `1×1` weight is `0` and bias is `+2.0`, yielding $g_{\text{fg}} \approx \sigma(2.0) = 0.8808$ at step 0 for smooth, non-destructive warm-start gradients).*
   - Modulates both `feat_2d` (`feat_2d * g_fg`) and the router saliency logits (`saliency + log(g_fg + eps)`) before top-`k` selection so verso bleed-through, margin borders, and foxing are actively suppressed before tokens enter the Transformer encoder.
   - **Auxiliary Supervision via `StaffSegHead` / `StrokeHogHead`:** Supervises $g_{\text{fg}}$ (BCE + Dice loss, `λ_gate = 0.15`) using the clean recto ink / staff-band masks already computed for `StaffSegHead` and `StrokeHogHead` (high-gradient recto strokes vs synthetic/real paper bleed), teaching the gate to pass recto notation and suppress verso ghosting with **zero extra annotation cost**.

**Parameter & Compute Overhead:** `+0.18M` params (`+0.04M` frontend + `+0.14M` router gate); `< 1.0 ms/step` overhead on A100 BF16; 100% standard `Conv2d`/`AvgPool2d`/`Sigmoid` ops (full ONNX/WebGPU fp16 & CPU int8 compatibility).

---

## 2. Platform Chosen & Rationale

- **Platform:** **Google Colab A100** (`H100 -> A100` ONLY — strictly **zero L4 fallback**, 30 retry rounds × 60s backoff on transient 503).
- **Rationale:** `2,000`-step BF16 proxy warm-started from `iter23_s2` best EMA runs in `~40 min` on A100 (`~8–10 CU`) or `~20 min` on H100. Local RTX 4080 SUPER remains dedicated to NorthStar v0.3 (`261p`) + `suite31_hw` (`90p`) evaluation.
- **Pre-Launch Perf & Parity Gate (`.agents/skills/optimize-training-perf/SKILL.md`):**
  - Run a 20-step dry gate (`--steps 20 --log-every 1 --eval-every 999999`) before committing to 2k steps: verify `0` NaNs, finite `bleed_gate_loss`, frontend zero-init parity (`max |x_clean - x| == 0.0` at step 0), gate mean starting near `0.88` without collapsing to `0` or `1`, and peak VRAM `<= 36 GB` (A100).
  - **NO `--torch-compile`** and **NO `--channels-last`**.

---

## 3. Identifiers for Follow-Up Queries

- **Colab Session:** `exp-a02-bleed-frontend`
- **Local Staging / Eval Output Dir:** `D:\tmp\exp-a02-ink-bleed-frontend-router-gate\`
- **Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-04T09-15-exp-a02-ink-bleed-frontend-router-gate.json`
  - Rolling & milestone checkpoints: `checkpoints/exp_a02_ink_bleed_frontend_router_gate/` (`latest/`, `milestones/step_001000_ema.pt`, `step_002000_ema.pt`, `step_002000_raw.pt`)
  - `suite31_hw` (`90p`) eval JSON: `evals/2026-12-04T09-15-exp-a02_suite31_hw.json`
  - `NorthStar v0.3` (`261p`) eval JSON: `evals/2026-12-04T09-15-exp-a02_northstar_v03.json`

---

## 4. Required Training & Eval Data

- **Warm-Start Checkpoint:** `iter23_s2` best EMA (`checkpoints/iter23_s2/milestones/step_002000_ema.pt` or best verified milestone on HF `gregoreesmaa/sheet-music-converter-omr`). Control arm = exact same checkpoint evaluated with identical decode flags.
- **Training Manifest & Shards (100% Commercial-Allowlist, ZERO `CC-BY-NC`, ZERO eval overlap):**
  - Manifest: `datasets/iter23/uni_fullpage_iter23_colab.jsonl` (`18,408` Exit-0 pure `bekern-full` rows, `65/35` photo/clean parity including `doc-photo-degrade` bleed-through, foxing, and shadow stages)
  - Shards: `datasets/iter23/shards/iter23_shard_*.tar`
  - RISM Style Pool: `datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar` (`142.3 MB`, PDM-1.0 / CC0)
  - Stratified preset: `v9_iter23` (1:1 match with `iter23_s2` so `InkBleedFrontend` + Bleed-Aware Router Gate is the sole isolated variable).
- **Evaluation Benchmarks (ONLY NorthStar v0.3 `261p` + `suite31_hw` `90p`):**
  - **`suite31_hw` (`90p`):** `data-gen/score-corpus/suite31/suite31_hw_manifest.json` (primary focus on `HW11_valid_photo`, `HW11_valid_clean`, clean→photo gap, `PR`, and `DecOK`).
  - **`NorthStar v0.3` (`261p`):** `D:\tmp\northstar-eval-pack-v0.3\manifest.json` (`261` pages incl. `24` Negative Controls; assert `rust_pages == n_pages` and `24/24` non-vacuous NC PASS `NMHR = 0.0%`).

---

## 5. Exact Launch Command & Hyperparameters

```powershell
# 0. Unit tests (CPU, <10s): 8ch photometric math, zero-init frontend parity, gate init ~0.88, StaffSeg/StrokeHog aux loss, ONNX export
.\.venv\Scripts\python.exe -m pytest tmp-train/mvd/test_ink_bleed_frontend.py -q

# 1. Colab A100 Launch (2,000-step proxy, short-proxy EMA 0.99/1, 5-min atomic ckpt + HF sync)
.\.venv\Scripts\python.exe -u tmp-train/mvd/run_colab_iter.py `
  --session exp-a02-bleed-frontend `
  --gpu-preference H100,A100 `
  --exp-id 2026-12-04T09-15-exp-a02-ink-bleed-frontend-router-gate `
  --init-from checkpoints/iter23_s2/milestones/step_002000_ema.pt `
  --manifest datasets/iter23/uni_fullpage_iter23_colab.jsonl `
  --stratified-preset v9_iter23 `
  --steps 2000 --milestones 1000,2000 `
  --eff-bs 16 --bf16 --no-torch-compile `
  --gpu-ema-decay 0.99 --gpu-ema-every 1 `
  --use-ink-bleed-frontend `
  --use-bleed-router-gate `
  --bleed-gate-init-bias 2.0 `
  --bleed-gate-aux-weight 0.15 `
  --frontend-lr-mult 2.0 `
  --text-aux-loss-weight 0.25 `
  --require-bekern-full-gt `
  --save-every-minutes 5.0 `
  --hf-sync-every-minutes 10.0 `
  --hf-out checkpoints/exp_a02_ink_bleed_frontend_router_gate

# 2. Post-Run Apples-to-Apples Eval on Local RTX 4080 SUPER (compare BOTH RAW and EMA!)
# 2a. suite31_hw (90p)
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_uni_suite31.py `
  --ckpt D:\tmp\exp-a02-ink-bleed-frontend-router-gate\step_002000_ema.pt `
  --manifest data-gen/score-corpus/suite31/suite31_hw_manifest.json `
  --max-dim 1536 --max-len 4096 --use-grammar --use-mtp-spec --oemer-dewarp `
  --suppress-early-eos --bf16 --no-cudnn `
  --out D:\tmp\exp-a02-ink-bleed-frontend-router-gate\step_002000_ema_suite31_hw.json

# 2b. NorthStar v0.3 (261p)
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_northstar_runner.py `
  --ckpt D:\tmp\exp-a02-ink-bleed-frontend-router-gate\step_002000_ema.pt `
  --pack-manifest D:\tmp\northstar-eval-pack-v0.3\manifest.json `
  --max-dim 1536 --max-len 6144 --use-grammar --use-mtp-spec --oemer-dewarp `
  --suppress-early-eos --bf16 --no-cudnn `
  --out-dir D:\tmp\exp-a02-ink-bleed-frontend-router-gate\step_002000_ema_ns_v03
```

*Short-proxy EMA note:* Uses `--gpu-ema-decay 0.99 --gpu-ema-every 1` (`0.99^2000 = 1.9e-9`, zero step-0 lag) and explicitly compares `step_002000_ema.pt` vs `step_002000_raw.pt` on `suite31_hw` in `OUTCOME.md`.

---

## 6. 5-Minute Checkpointing & Ephemeral-VM HF Resume Plan

- **Local Atomic Saves:** `--save-every-minutes 5.0` writes raw & EMA checkpoints via `.tmp` → `fsync` → `os.replace`.
- **Ephemeral-VM HF Sync & Auto-Resume:** On startup, the Colab worker checks HF `checkpoints/exp_a02_ink_bleed_frontend_router_gate/latest/` and automatically resumes from the latest saved step if preempted. Rolling checkpoints push to HF every `10 min` plus on `SIGTERM` / final flush; milestones (`1000`, `2000`) are archived under `milestones/`.
- **Manual Resume Command:** Re-run the exact Step 1 launch command above with `--resume-from-hf checkpoints/exp_a02_ink_bleed_frontend_router_gate/latest/`.
- **3–5 Minute Early Health Check-In:** Inspect live logs within 3–5 min to verify `BF16` active, finite `ce_loss` + `bleed_gate_loss`, frontend residual norm growing smoothly (`||Δx||_2 < 0.15`), router gate foreground/background separation (`mean(g_fg | ink) > mean(g_fg | paper)`), and 5-min checkpoint loop healthy.

---

## 7. Evaluation Gate & Decision Tree (NorthStar v0.3 `261p` + `suite31_hw` `90p` ONLY)

All deltas are measured apples-to-apples against the exact `iter23_s2` best EMA warm-start checkpoint under identical decode flags. Mandatory honesty checks: `rust_pages == n_pages` (`0` Python fallback), `0` silent truncation regressions, and **`24/24` NorthStar v0.3 NC PASS (`NMHR = 0.0%`)** (critical: ensure the foreground gate never suppresses blank-staff NC evidence or creates false positives on stained blank paper).

- **PROMOTE (Go-Gate — wire into `iter24` flagship):**
  - `suite31_hw` **`HW11_valid_photo >= +2.0 pp`** (with `HW11_valid_clean` non-regressing `>= -0.5 pp`), **AND**
  - `NorthStar v0.3` (`261p`) **`HWM >= +2.0` Q-pts** with `24/24` NC PASS (`NMHR = 0.0%`), **AND**
  - `suite31_hw` **`PR >= 0.975`** (clean & photo non-regressing).
  - **Action:** Promote `InkBleedFrontend` + Bleed-Aware Router Gate into `iter24` default config, verify WebGPU `fp16` & CPU `int8` ONNX parity, and stack with any passing `EXP-A01`/`EXP-A03` winners.
- **ITERATE:**
  - `HW11_valid_photo` lands in **`[+0.8, +2.0) pp`** OR `HWM` lands in **`[+0.8, +2.0)`** with `PR >= 0.975` and `24/24` NC PASS, OR `HW11_valid_clean` dips `> 0.5 pp`:
  - **Action:** Run a 10-min CPU/GPU diagnostic ablating `InkBleedFrontend` alone vs Bleed-Aware Router Gate alone (by zeroing each residual at inference) to isolate which half carries the gain, then queue a targeted follow-up (e.g., adjusting `bleed_gate_aux_weight` or adding negative-control blank-paper supervision to `g_fg`).
- **DISCARD:**
  - `HW11_valid_photo < +0.8 pp` AND `NorthStar v0.3 HWM < +0.8`, OR `PR < 0.975`, OR any `NorthStar v0.3` NC failure (`< 24/24`).
  - **Action:** Keep both flags default-off (`False`), record root cause in `OUTCOME.md`, and pivot A100 slot to `EXP-A03` / `EXP-U02` Beer–Lambert substrate training.
