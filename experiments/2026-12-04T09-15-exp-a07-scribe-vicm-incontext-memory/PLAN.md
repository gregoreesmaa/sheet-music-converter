# PLAN — EXP-A07: `Scribe-VICM` Zero-Grad Scribe Visual In-Context Memory (`2026-12-04T09-15-exp-a07-scribe-vicm-incontext-memory`)

- **Experiment ID:** `EXP-A07` (`2026-12-04T09-15-exp-a07-scribe-vicm-incontext-memory`)
- **Tier:** Tier 1 — High-Leverage Multi-Page Handwritten Adaptation (`+1.21M` params, zero decoder KV growth)
- **Status:** `PLANNED (READY — Blocked only on iter23_s2 checkpoint)`
- **Baseline Commit:** `e61eeb3`
- **Dependencies:** `iter23_s2` EMA checkpoint (`step_002000_ema.pt` or final `iter23_s2` EMA)
- **Evaluation Anchors:** **NorthStar v0.3 (`261p`) + `suite31_hw` (`90p`) ONLY**

---

## 1. Hypothesis & Mechanism

Every real historical composer or copyist has an idiosyncratic visual "hand" (clef curvature, flag/beam slant, accidental geometry, rest shapes, pen nib thickness, and paper/ink contrast). Currently, `UniOMRv2Net` processes every page in isolation, forcing the encoder to re-disambiguate scribe-specific glyph conventions from scratch on every page — even when multi-page manuscripts or multi-movement works provide clean sibling pages by the exact same hand.

**EXP-A07 (`Scribe-VICM`)** equips `HybridAxialMergerEncoder` (`tmp-train/mvd/uni_omr_v2.py:1784`) with a lightweight, **zero-gradient-encoder** visual in-context memory (`+1.21M` params) that adapts to a scribe's hand from a single sibling page at **zero decoder KV-cache growth** and **zero single-page regression**:

1. **Zero-Grad Sibling Reference Encoding:**
   - Given a sibling page `img_ref` from the same manuscript/work (or same synthetic scribe seed during training), encode `mem_ref` through the shared encoder under **`torch.no_grad()`** (no activation storage or backward pass through the reference branch; at inference on a multi-page score, `mem_ref` is simply reused from an already-encoded page at zero extra encoder cost).
2. **1-Layer 4-Head Perceiver Cross-Attention Pooler (`+1.21M` params):**
   - `M = 16` learned latent queries (`(1, 16, d_model)`) attend over `mem_ref` via a 1-layer, 4-head Perceiver cross-attention + SwiGLU FFN block to compress the sibling page into `16` scribe-style memory tokens $Z_{\text{scribe}} \in \mathbb{R}^{B \times 16 \times D}$.
   - Output is scaled by a **zero-initialized scalar gate** $\tanh(\alpha)$ (initialized to $\alpha = 0.0$), guaranteeing bit-exact warm-start parity with `iter23_s2` at step 0.
3. **RoPE-Exempt Prefix beside `register_tokens` (`n = 8`) & Post-Global Slice:**
   - Inside `HybridAxialMergerEncoder.forward` (`uni_omr_v2.py:2011`), prepend the `16` `Scribe-VICM` tokens right beside `register_tokens` (`n = 8`):
     $$X_{\text{in}} = [\,\tanh(\alpha) \cdot Z_{\text{scribe}}\ (16),\ \text{register\_tokens}\ (8),\ \text{routed\_tokens}\ (L)\,]$$
   - Both `Scribe-VICM` and `register_tokens` are **RoPE-exempt** (`cos = 1, sin = 0`, reusing `_reg_rope_cache`), so the `global_layers` freely exchange scribe-style context with all `L` spatial tokens without corrupting 2D spatial geometry.
   - Immediately after `self.global_layers` (`uni_omr_v2.py:2040`), slice off all `16 + 8` prefix tokens (`mem = mem[:, n_vicm + n_reg:, :]`), yielding **zero decoder KV growth** (decoder memory length `L`, `yoco_cross_banks=(0, 3, 7)` KV cache size, and ONNX decoder graph remain 100% unchanged).
4. **30% Single-Page Dropout (`P_scribe = ∅`):**
   - During training, drop the sibling reference with probability `p = 0.30` (passing `mem_ref = None`, which skips prepending the `16` VICM tokens entirely). This guarantees single-page inference (`P_scribe = ∅`) remains strictly calibrated with zero degradation.

---

## 2. Platform Chosen & Rationale

- **Platform:** **Google Colab A100 (40 GB / 80 GB, native BF16)** — strictly no L4 fallback.
- **Estimated Wall-Clock & Budget:** `2,000` steps ≈ **45 min** (`~10–12 CU` on Colab A100; reference pass is `torch.no_grad()` and can cache/reuse in-batch sibling features across paired samples).
- **Pre-Launch Verification (Local CPU + 20-step Perf Gate):**
  - Run unit tests on CPU verifying: (a) step-0 bit-exact parity vs `iter23_s2` in both `P_scribe = ∅` and `P_scribe ≠ ∅` modes (`α = 0.0`), (b) exact `0%` decoder KV shape change (`mem_final.shape == (B, L, D)`), (c) `mem_ref` receives zero gradients (`requires_grad == False`), and (d) parameter delta `+1.21M` (`±0.05M`).
  - Run 20-step perf gate per `.agents/skills/optimize-training-perf/SKILL.md` (`GPU util >= 85%`, `data-wait <= 15%`, zero NaNs).

---

## 3. Identifiers for Follow-Up Queries

- **Colab Session / Runtime:** `exp-a07-scribe-vicm` (update with live runtime ID on launch)
- **Local Staging / Eval Output Dir:** `D:\tmp\mvd-runs\exp-a07-scribe-vicm\`
- **NorthStar v0.3 Eval Dir:**
  - Single-page (`P_scribe = ∅`): `D:\tmp\northstar-eval-runs-v0.3\exp_a07_2k_single\`
  - Paired sibling (`P_scribe ≠ ∅`): `D:\tmp\northstar-eval-runs-v0.3\exp_a07_2k_paired\`
- **Suite31 HW Eval JSONs:**
  - Single-page (`P_scribe = ∅`): `D:\tmp\uni-omr-suite31-ood\exp_a07_2k_single_suite31_hw.json`
  - Paired sibling (`P_scribe ≠ ∅`): `D:\tmp\uni-omr-suite31-ood\exp_a07_2k_paired_suite31_hw.json`
- **Hugging Face Repo (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-04T09-15-exp-a07-scribe-vicm-incontext-memory.json`
  - Checkpoints: `checkpoints/exp_a07_scribe_vicm/`
  - Eval JSONs:
    - `evals/2026-12-04T09-15-exp-a07_suite31_hw_single.json`
    - `evals/2026-12-04T09-15-exp-a07_suite31_hw_paired.json`
    - `evals/2026-12-04T09-15-exp-a07_northstar_v0.3_single.json`
    - `evals/2026-12-04T09-15-exp-a07_northstar_v0.3_paired.json`

---

## 4. Required Training & Eval Data

- **Warm-Start Checkpoint (`--init-from`):** `iter23_s2` EMA (`checkpoints/iter23_s2/step_002000_ema.pt` or latest promoted `iter23_s2` EMA on HF).
- **Training Manifest & Scribe Pairing Index:**
  - Active `iter23` unified full-page commercial-clean manifest (`VARIANCE.md` compliant, `0` OOV, `0` eval overlap, `0` `CC-BY-NC`).
  - Deterministic pairing index grouping pages by `(work_id / manuscript_id)` for real multi-page scores/manuscripts and by `(scribe_seed / hw_sim_preset)` for synthetic HW pages. Every paired batch samples a **strictly distinct sibling page** (`ref_page_id != target_page_id`) with independent photometric degradation.
- **Evaluation Benchmarks (STRICTLY NorthStar v0.3 + `suite31_hw` ONLY):**
  1. **`suite31_hw` (`90p`):** `data-gen/score-corpus/suite31/suite31_hw_manifest.json` — evaluated in BOTH `P_scribe = ∅` (single-page) and `P_scribe ≠ ∅` (held-out sibling page from the same manuscript/work, strictly different page, zero target leakage).
  2. **`NorthStar v0.3` (`261p`):** `D:\tmp\northstar-eval-pack-v0.3\manifest.json` — evaluated in BOTH `P_scribe = ∅` and `P_scribe ≠ ∅` (where a sibling page exists in the same source work; `P_scribe = ∅` for standalone/NC pages; must assert `rust_pages == 261`).

---

## 5. Exact Launch Command & Hyperparameters

```powershell
# Step 0: CPU Unit Tests (zero-init parity, no_grad ref, zero decoder KV growth, param delta)
.\.venv\Scripts\python.exe -m pytest tmp-train/mvd/test_exp_a07_scribe_vicm.py -v

# Step 1: 2k-Step A100 Proxy Training (run inside Colab A100 launcher)
python -u tmp-train/mvd/train_uni_omr.py `
  --config-preset v2_bekern_full `
  --init-from /content/ckpts/iter23_s2_ema.pt `
  --strict-load false `
  --use-scribe-vicm `
  --vicm-num-queries 16 `
  --vicm-num-heads 4 `
  --vicm-num-layers 1 `
  --vicm-single-page-dropout 0.30 `
  --vicm-no-grad-ref `
  --max-steps 2000 `
  --lr 1.5e-4 --new-module-lr-mult 3.0 `
  --warmup-steps 150 --cosine-min-lr 1.5e-5 `
  --bf16 `
  --gpu-ema-decay 0.99 --gpu-ema-every 1 `
  --save-every-minutes 5.0 --save-every-steps 500 `
  --out-dir /content/runs/exp_a07_scribe_vicm

# Step 2a: Evaluate suite31_hw (90p) — Single-Page (P_scribe = empty) vs Paired Sibling
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_uni_suite31.py `
  --ckpt D:\tmp\mvd-runs\exp-a07-scribe-vicm\step_002000_ema.pt `
  --manifest data-gen/score-corpus/suite31/suite31_hw_manifest.json `
  --vicm-mode single --max-mem-tokens 0 --bf16 `
  --out-json D:\tmp\uni-omr-suite31-ood\exp_a07_2k_single_suite31_hw.json

.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_uni_suite31.py `
  --ckpt D:\tmp\mvd-runs\exp-a07-scribe-vicm\step_002000_ema.pt `
  --manifest data-gen/score-corpus/suite31/suite31_hw_manifest.json `
  --vicm-mode sibling --max-mem-tokens 0 --bf16 `
  --out-json D:\tmp\uni-omr-suite31-ood\exp_a07_2k_paired_suite31_hw.json

# Step 2b: Evaluate NorthStar v0.3 (261p) — Single-Page & Paired Sibling
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_northstar_runner.py `
  --ckpt D:\tmp\mvd-runs\exp-a07-scribe-vicm\step_002000_ema.pt `
  --manifest D:\tmp\northstar-eval-pack-v0.3\manifest.json `
  --vicm-mode single `
  --out-dir D:\tmp\northstar-eval-runs-v0.3\exp_a07_2k_single

.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_northstar_runner.py `
  --ckpt D:\tmp\mvd-runs\exp-a07-scribe-vicm\step_002000_ema.pt `
  --manifest D:\tmp\northstar-eval-pack-v0.3\manifest.json `
  --vicm-mode sibling `
  --out-dir D:\tmp\northstar-eval-runs-v0.3\exp_a07_2k_paired
```

*(Note: `--gpu-ema-decay 0.99 --gpu-ema-every 1` avoids the short-proxy EMA lag trap; always compare both RAW and EMA at `step_002000` in `OUTCOME.md`, and log the learned gate magnitude `|tanh(α)|`.)*

---

## 6. 5-Minute Checkpointing & Remote HF Resume Plan

- **Local atomic saves:** `--save-every-minutes 5.0` writes both `latest.pt` and `latest_ema.pt` via `.tmp` → `os.replace`, plus milestone snapshots at steps `500`, `1000`, `1500`, and `2000`.
- **Ephemeral-VM HF Sync & Auto-Resume (MANDATORY on Colab):**
  - On startup, the Colab wrapper checks HF `checkpoints/exp_a07_scribe_vicm/` for `latest.pt` + `latest_ema.pt` and automatically appends `--resume` if found.
  - Background sync pushes rolling checkpoints every `10–15 min` and on `SIGTERM`/completion to HF `checkpoints/exp_a07_scribe_vicm/`.
- **Manual Resume Command (if preempted):**
  Re-run the Step 1 command with `--resume /content/runs/exp_a07_scribe_vicm/latest.pt` (omitting `--init-from`).

---

## 7. Evaluation Gate & Decision Tree

All comparisons are apples-to-apples against the `iter23_s2` warm-start baseline on **NorthStar v0.3 (`261p`)** and **`suite31_hw` (`90p`)** (`rust_pages == 261`, `24/24` NC PASS, `NMHR == 0.0%`):

- **PROMOTE (Go-Gate):**
  - **`>= +2.0 pp` `suite31_hw` `HW11_valid` Strict Note F1 with sibling ref (`P_scribe ≠ ∅`) vs without (`P_scribe = ∅`)**,
  - **`0` regression on single-page inference (`P_scribe = ∅`)** vs `iter23_s2` across `suite31_hw` (`PR` and `HW11_valid`) and **NorthStar v0.3 (`261p`)**,
  - **`24/24` NorthStar v0.3 NC PASS** (`NMHR == 0.0%`) in both modes, and verified `0%` decoder KV growth.
  - **Action:** Promote `Scribe-VICM` into the next flagship `iter` architecture (`iter24`), wire multi-page sibling caching into the converter & WebUI multi-page pipeline, and run `learn-from-suite31` + `learn-from-northstar`.
- **ITERATE:**
  - Sibling gain lands in `+0.8 to +1.9 pp` OR `|tanh(α)|` stays near `0` (under-trained gate) OR slight single-page drift (`-0.3 to -0.8 pp`).
  - **Action:** Inspect `|tanh(α)|` trajectory and cross-attention entropy; if gate is under-excited, increase `--new-module-lr-mult 5.0` or add a lightweight scribe-contrastive auxiliary loss on the 16 pooled tokens; if single-page drifted, raise `--vicm-single-page-dropout` from `0.30` to `0.50`; queue follow-up experiment in the DAG.
- **DISCARD:**
  - Sibling gain `< +0.8 pp` over single-page inference even with active `|tanh(α)| > 0.1`, OR single-page regression `> 1.0 pp`, OR any NorthStar v0.3 NC failure (`< 24/24`).
  - **Action:** Record forensic findings in `OUTCOME.md`, keep code behind default-off flags (or revert), and reallocate compute to the next DAG candidate.
