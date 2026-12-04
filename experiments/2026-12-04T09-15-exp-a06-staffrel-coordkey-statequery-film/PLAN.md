# PLAN — EXP-A06: `StaffRel-CoordKey` + `StateQuery-FiLM` (`2026-12-04T09-15-exp-a06-staffrel-coordkey-statequery-film`)

- **Experiment ID:** `EXP-A06` (`2026-12-04T09-15-exp-a06-staffrel-coordkey-statequery-film`)
- **Tier:** Tier 1 — High-Leverage Architectural Upgrade (`+0.51M` params, zero-init warm-start safe)
- **Status:** `PLANNED (READY — Blocked only on iter23_s2 checkpoint)`
- **Baseline Commit:** `e61eeb3`
- **Dependencies:** `iter23_s2` EMA checkpoint (`step_002000_ema.pt` or final `iter23_s2` EMA)
- **Evaluation Anchors:** **NorthStar v0.3 (`261p`) + `suite31_hw` (`90p`) ONLY**

---

## 1. Hypothesis & Mechanism

Forensic error analysis on `suite31_hw` and NorthStar v0.3 `HWM` consistently identifies two structural failure modes on dense historical handwritten manuscripts (notably `hw-beethoven-op135` and `hw-mozart-k421`):
1. **Absolute-coordinate pitch/staff drift:** `CoordKey` currently supplies only page-normalized `(x, y)` coordinates via `self.coord_mlp` (`tmp-train/mvd/uni_omr_v2.py:4151`). On warped, hand-ruled, or unevenly spaced staves, absolute page `y` does not directly encode *where a notehead sits relative to its local 5-line staff* (`y_rel_norm`), local staff-space scale (`log_ss`), or which staff band in the system it belongs to (`staff_band_idx`).
2. **Long-horizon musical state forgetting:** In multi-system/multi-staff decoding, the decoder must implicitly re-infer active clef, key signature, time signature, current staff index within the system, and beat position from hundreds of tokens back in the self-attention KV cache. A single missed or misread clef/key-sig token cascades into systemic pitch transposition across an entire system.

**EXP-A06** injects both missing inductive biases cleanly with **`+0.51M` total parameters** and **strict step-0 identity initialization** for lossless warm-start from `iter23_s2`:

1. **`StaffRel-CoordKey` (`+0.15M` params):**
   - Keep `StaffSegHead` (`uni_omr_v2.py:2090`, consuming backbone `P2 (/4) + P3 (/8)`) **active at inference** (update `need_pyramid` in `UniOMRv2Net.encode_image` and preserve `staff_seg_head` in `strip_aux_heads()` when `use_staffrel_coordkey=True`).
   - Attach a lightweight 3-channel `StaffGeoHead` sharing the `P2 + P3` fused feature map to predict dense per-cell `(y_rel_norm, log_ss, staff_band_idx)`.
   - Gather/pool the 3 channels onto the routed encoder token coordinates `router_info["kept_idx"]` (zero-filled for `n_bg_summary` tokens), encode with **8 Fourier frequency bands** (`3 × 2 × 8 = 48` dims), and pass through a **zero-initialized residual MLP** added directly onto `router_info["coord_feat"]`:
     $$\text{coord\_feat}' = \text{coord\_feat} + \text{MLP}_{\text{zero}}(\text{Fourier}_8(\hat{y}_{\text{rel}}, \log \hat{s}_s, \hat{b}_{\text{staff}}))$$
   - Because the final projection is zero-initialized, `coord_feat' == coord_feat` bit-exactly at step 0, and downstream `CoordKey` cross-attention (`k_coord_proj`) requires zero schema changes.

2. **`StateQuery-FiLM` (`+0.36M` params):**
   - Implement a deterministic, vectorized `compute_running_state(tgt_ids)` function (pure PyTorch tensor scan — zero Python loops over sequence length `T`, bit-identical between teacher-forced training and incremental autoregressive decoding) tracking 5 running musical state variables:
     `(active_clef, active_key, active_meter, staff_in_sys, beat_pos_bin)`.
   - Embed the 5 state indices into a compact state vector $s_t$ and inject it into the decoder via:
     - a **zero-initialized additive residual** onto the decoder input stream, and
     - a **zero-initialized shared FiLM** $(\gamma(s_t), \beta(s_t))$ modulating the cross-attention queries specifically on **`yoco_cross_banks=(0, 3, 7)`**:
       $$q'_t = (1 + \gamma(s_t)) \odot q_t + \beta(s_t)$$
   - Apply **20% state-dropout** during training (randomly dropping individual state slots or the full state vector to `<unk_state>`) so the decoder stays calibrated and never over-relies on brittle state tokens during free-running inference.

---

## 2. Platform Chosen & Rationale

- **Platform:** **Google Colab A100 (40 GB / 80 GB, native BF16)** — strictly no L4 fallback.
- **Estimated Wall-Clock & Budget:** `2,000` steps ≈ **45 min** (`~10–12 CU` on Colab A100).
- **Pre-Launch Verification (Local CPU + 20-step Perf Gate):**
  - Run unit tests on CPU verifying: (a) step-0 bit-exact forward parity vs `iter23_s2` (zero-init check), (b) `compute_running_state(tgt_ids)` vectorized vs incremental step-by-step exact equivalence, (c) `20%` state-dropout determinism, and (d) parameter count delta `+0.51M` (`±0.05M`).
  - Run 20-step perf gate per `.agents/skills/optimize-training-perf/SKILL.md` (`GPU util >= 85%`, `data-wait <= 15%`, step-time overhead `<= +8%` vs `iter23_s2`, zero NaNs).

---

## 3. Identifiers for Follow-Up Queries

- **Colab Session / Runtime:** `exp-a06-staffrel-statefilm` (update with live runtime ID on launch)
- **Local Staging / Eval Output Dir:** `D:\tmp\mvd-runs\exp-a06-staffrel-statefilm\`
- **NorthStar v0.3 Eval Dir:** `D:\tmp\northstar-eval-runs-v0.3\exp_a06_2k\`
- **Suite31 HW Eval JSON:** `D:\tmp\uni-omr-suite31-ood\exp_a06_2k_suite31_hw.json`
- **Hugging Face Repo (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-04T09-15-exp-a06-staffrel-coordkey-statequery-film.json`
  - Checkpoints: `checkpoints/exp_a06_staffrel_statefilm/`
  - Eval JSONs:
    - `evals/2026-12-04T09-15-exp-a06_suite31_hw.json`
    - `evals/2026-12-04T09-15-exp-a06_northstar_v0.3.json`

---

## 4. Required Training & Eval Data

- **Warm-Start Checkpoint (`--init-from`):** `iter23_s2` EMA (`checkpoints/iter23_s2/step_002000_ema.pt` or latest promoted `iter23_s2` EMA on HF).
- **Training Manifest:** Active `iter23` unified full-page commercial-clean manifest (all `VARIANCE.md` gates verified, `0` OOV, `0` eval overlap, `0` `CC-BY-NC` / quarantined sources), with staff-geometry supervision targets (`y_rel_norm`, `log_ss`, `staff_band_idx`) derived on-the-fly from staff-mask connected components / `hw-score-sim` metadata.
- **Evaluation Benchmarks (STRICTLY NorthStar v0.3 + `suite31_hw` ONLY):**
  1. **`suite31_hw` (`90p`):** `data-gen/score-corpus/suite31/suite31_hw_manifest.json` (31 printed + 14 real historical HW × `clean`/`photo`).
  2. **`NorthStar v0.3` (`261p`):** `D:\tmp\northstar-eval-pack-v0.3\manifest.json` (`261` pages including `24` negative controls; must assert `rust_pages == 261`).

---

## 5. Exact Launch Command & Hyperparameters

```powershell
# Step 0: CPU Unit Tests (zero-init parity, running-state train/decode equivalence, param delta)
.\.venv\Scripts\python.exe -m pytest tmp-train/mvd/test_exp_a06_staffrel_statefilm.py -v

# Step 1: 2k-Step A100 Proxy Training (run inside Colab A100 launcher)
python -u tmp-train/mvd/train_uni_omr.py `
  --config-preset v2_bekern_full `
  --init-from /content/ckpts/iter23_s2_ema.pt `
  --strict-load false `
  --use-staffrel-coordkey `
  --staffrel-fourier-bands 8 `
  --staff-geo-loss-weight 0.15 `
  --use-statequery-film `
  --statequery-banks 0,3,7 `
  --state-dropout 0.20 `
  --max-steps 2000 `
  --lr 1.5e-4 --new-module-lr-mult 3.0 `
  --warmup-steps 150 --cosine-min-lr 1.5e-5 `
  --bf16 `
  --gpu-ema-decay 0.99 --gpu-ema-every 1 `
  --save-every-minutes 5.0 --save-every-steps 500 `
  --out-dir /content/runs/exp_a06_staffrel_statefilm

# Step 2a: Evaluate BOTH RAW & EMA on suite31_hw (90p)
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_uni_suite31.py `
  --ckpt D:\tmp\mvd-runs\exp-a06-staffrel-statefilm\step_002000_ema.pt `
  --manifest data-gen/score-corpus/suite31/suite31_hw_manifest.json `
  --max-mem-tokens 0 --bf16 `
  --out-json D:\tmp\uni-omr-suite31-ood\exp_a06_2k_suite31_hw.json

# Step 2b: Evaluate Winner on NorthStar v0.3 (261p)
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_northstar_runner.py `
  --ckpt D:\tmp\mvd-runs\exp-a06-staffrel-statefilm\step_002000_ema.pt `
  --manifest D:\tmp\northstar-eval-pack-v0.3\manifest.json `
  --out-dir D:\tmp\northstar-eval-runs-v0.3\exp_a06_2k
```

*(Note: `--gpu-ema-decay 0.99 --gpu-ema-every 1` avoids the short-proxy EMA lag trap; always compare both RAW and EMA at `step_002000` in `OUTCOME.md`.)*

---

## 6. 5-Minute Checkpointing & Remote HF Resume Plan

- **Local atomic saves:** `--save-every-minutes 5.0` writes both `latest.pt` and `latest_ema.pt` via `.tmp` → `os.replace`, plus milestone snapshots at steps `500`, `1000`, `1500`, and `2000`.
- **Ephemeral-VM HF Sync & Auto-Resume (MANDATORY on Colab):**
  - On startup, the Colab wrapper checks HF `checkpoints/exp_a06_staffrel_statefilm/` for `latest.pt` + `latest_ema.pt` and automatically appends `--resume` if found.
  - Background sync pushes rolling checkpoints every `10–15 min` and on `SIGTERM`/completion to HF `checkpoints/exp_a06_staffrel_statefilm/`.
- **Manual Resume Command (if preempted):**
  Re-run the Step 1 command with `--resume /content/runs/exp_a06_staffrel_statefilm/latest.pt` (omitting `--init-from`).

---

## 7. Evaluation Gate & Decision Tree

All comparisons are apples-to-apples against the `iter23_s2` warm-start baseline on **NorthStar v0.3 (`261p`)** and **`suite31_hw` (`90p`)** (`rust_pages == 261`, `24/24` NC PASS, `NMHR == 0.0%`):

- **PROMOTE (Go-Gate):**
  - `suite31_hw` `HW11_valid` Strict Note F1 **`>= +2.5 pp`** vs `iter23_s2` (with verified clef & key-signature recovery on `hw-beethoven-op135` and `hw-mozart-k421`),
  - **`NorthStar v0.3` `HWM >= +3.0`** vs `iter23_s2`,
  - **`suite31_hw` `PR >= 0.975`** (clean & photo non-regressing),
  - **`24/24` NorthStar v0.3 NC PASS** (`NMHR == 0.0%`), and inference latency overhead `<= +8%`.
  - **Action:** Promote both `StaffRel-CoordKey` and `StateQuery-FiLM` into the next flagship `iter` architecture (`iter24`), update `export_uni_v2_onnx.py` parity tests, and trigger `learn-from-suite31` + `learn-from-northstar`.
- **ITERATE:**
  - Partial win (`HW11_valid +1.0 to +2.4 pp` OR `HWM +1.5 to +2.9`), OR one sub-module helps while the other is neutral/noisy.
  - **Action:** Immediately run a 2-arm 1k-step ablation (`StaffRel-CoordKey`-only vs `StateQuery-FiLM`-only) or tune `state_dropout` (`0.20 -> 0.35`) / `staff_geo_loss_weight` (`0.15 -> 0.05`) if `StaffGeoHead` gradients destabilize `P2/P3` features; queue follow-up experiment in the DAG.
- **DISCARD:**
  - `HW11_valid < +1.0 pp` AND `NorthStar v0.3 HWM < +1.5`, OR `PR < 0.970`, OR any NorthStar v0.3 NC failure (`< 24/24`).
  - **Action:** Record forensic failure analysis in `OUTCOME.md`, keep code behind default-off flags (or revert), and reallocate compute to the next DAG candidate.
