# PLAN — `2026-12-06T13-27-exp-v3-03-staff-relative-geometry-rope` (`EXP-V3-03`)

- **Experiment ID:** `2026-12-06T13-27-exp-v3-03-staff-relative-geometry-rope`
- **Short Slug:** `exp_v3_03_staff_rel_rope`
- **Status:** `PLANNED (QUEUED)`
- **DAG Dependencies:** `depends_on: []` (queues immediately for Colab A100 from-scratch proxy track)
- **Baseline Git Commit:** `5607901` (`origin/master`; update to exact pushed implementation commit SHA before launch)

---

## 1. Platform Chosen & Rationale

- **Platform:** **Google Colab A100 (40GB or 80GB, native `BF16`, Flash/CUTLASS SDPA)** via `google-colab-cli` (`.venv\Scripts\colab.exe`).
- **Rationale:**
  - From-scratch 4,000-step full-page proxy requires high throughput in native `BF16` (`cc >= 8.0`) without Windows WDDM VRAM/cuDNN constraints.
  - Both the **Treatment arm** (`StaffRelativeRoPE` + `StaffGeometryField` + `coord_scale_y=256` + `V-bekern` aux) and the **Matched Control arm** (standard page-normalized `AspectNormalizedRoPE2D`, `coord_scale=128`) run on the exact same GPU tier, manifest, seed, and step budget (`4,000` steps) for an apples-to-apples comparison.
- **Estimated Wall-Clock & Quota:**
  - ~`2.0–2.5 h` per 4,000-step arm on Colab A100 (~`15–22` Colab Compute Units per arm; ~`30–44` CU total for matched pair; if a shared `iter26` 4k A100 page-RoPE control already exists from another `EXP-V3-*` run on the exact same commit/manifest/seed, reuse it and spend only `1` arm).
  - Post-training evals (`suite31_hw` 90p + `OMR-NorthStar v0.3` 261p): ~`12–18 min` per checkpoint on A100 or Local RTX 4080 SUPER.

---

## 2. Identifiers for Follow-Up Queries (Zero-Prior-Context Handoff)

*(Populate live Colab runtime / session IDs immediately upon launch and commit/push.)*

| Resource | Identifier / Path |
|---|---|
| **Colab Session / Runtime** | `TBD_ON_LAUNCH` (check via `.\.venv\Scripts\colab.exe list` / `status`) |
| **Colab Launcher Script** | `experiments/2026-12-06T13-27-exp-v3-03-staff-relative-geometry-rope/run_colab_exp_v3_03.py` *(create before launch)* |
| **HF Repo** | `gregoreesmaa/sheet-music-converter-omr` (Private Dataset Hub) |
| **HF Run Ledger** | `runs/2026-12-06T13-27-exp-v3-03-staff-relative-geometry-rope.json` |
| **HF Treatment Checkpoints** | `checkpoints/exp_v3_03_staff_rel_rope/` (`latest.pt`, `latest_ema.pt`, `step_002000_ema.pt`, `step_004000.pt`, `step_004000_ema.pt`) |
| **HF Control Checkpoints** | `checkpoints/exp_v3_03_ctrl_page_rope/` (`latest.pt`, `latest_ema.pt`, `step_004000.pt`, `step_004000_ema.pt`) |
| **HF Eval Reports** | `evals/exp_v3_03_staff_rel_rope_suite31_hw.json`, `evals/exp_v3_03_staff_rel_rope_northstar_v03.json`, `evals/exp_v3_03_ctrl_page_rope_suite31_hw.json`, `evals/exp_v3_03_ctrl_page_rope_northstar_v03.json` |
| **Local Eval Mirror** | `D:\tmp\uni-omr-suite31-ood\exp_v3_03\`, `D:\tmp\northstar-eval-runs-v0.3\exp_v3_03\` |

---

## 3. Required Training & Eval Data

- **Training Manifest:** `iter26` full-page manifest (HF Private Hub `datasets/iter26/` / local `D:\tmp\iter26_manifest.jsonl`, built from `iter25` 25,453-row strict-v4 base + `FontWave-Overnight-7k` + repaired `EXP-D14..D16` `v0.10.19+` synth HW + verified `Near-GOLD` & `Wave 12` GOLD + `Wave 10/11b` multi-staff pseudo).
  - **License & Variance Compliance:** Permissive / commercial-clean allowlist ONLY; **ZERO** `CC-BY-NC` (`cvc-muscima`), **ZERO** BnF Gallica (`debussy-omr`), **ZERO** `openewld` EU-copyright-risk rows, **ZERO** eval leakage (`train_uni_v2.py` startup leakage check against `suite31_hw_manifest.json` & NorthStar `manifest.json` MUST pass).
  - **Baseline Initialization:** **From scratch** (no `--init-from` / `--init-encoder-from`) so positional geometry and staff-relative inductive biases are measured without warm-start inertia from page-normalized RoPE.
- **Evaluation Benchmarks (STRICT — v0.2 retired):**
  1. **`suite31_hw` (45 pieces = 31 printed + 14 real historical HW, `clean` + `photo` = 90 pages):** `data-gen/score-corpus/suite31/suite31_hw_manifest.json` — track `HW11_valid` (and specifically landscape string quartets `beethoven-op135`, `mozart-k421`, `schubert-d810`), `printed_clean/photo`, `hw_clean/photo`, `all45_clean/photo`, plus `vbkern.gauge_error_decomposition` (`visual_sp_errors`, `visual_acc_errors`, `gauge_transport_errors`).
  2. **`OMR-NorthStar v0.3` (261 pages, `24/24` Negative Controls, `--no-strict-validate` on dev-v1):** track overall `NS v0.3`, `HWM`, `CFR_HWM`, `CDR`, `RWP`, `ALS`, `24/24 NC PASS`, pitch/accidental error breakdown, and assert `rust_pages == n_pages`.

---

## 4. Pre-Launch Implementation Scope (Single Variable Delta)

Before launching, implement the following behind opt-in `UniOMRv2Config` / CLI flags (default `False` so existing checkpoints remain 100% backward-compatible), with CPU unit tests in `tmp-train/mvd/tests/`:

1. **Inference-Active `~0.5M` Staff Geometry Field (`StaffSegHead` in `tmp-train/mvd/uni_omr_v2.py`):**
   - Extend `StaffSegHead` (currently `p2_ch + p3_ch -> mid_ch=96 -> 1ch`, `~0.12M` params) with an opt-in `staff_geom_field=True` mode (`mid_ch=128`, depthwise-separable + 3×3 residual refinement, total `~0.45–0.55M` params) outputting 5 channels at `H/4 × W/4`:
     - `ch 0`: `staff_seg_logits` (existing staff-band BCE+Dice supervision)
     - `ch 1..2`: `(sin(2π·Δy/s), cos(2π·Δy/s))` unit-normalized staff-line phase (periodic every inter-line spacing `s`)
     - `ch 3`: `signed_diatonic_pos` (continuous signed offset from nearest staff center in units of `s/2`, clamped `[-16, +16]`)
     - `ch 4`: `log_s` (log local inter-line spacing in pixels, normalized)
   - Keep `self.staff_seg_head` active during inference when `cfg.use_staff_geom_field=True` (do NOT null it in `strip_aux_heads()`).
   - Supervision targets computed on-the-fly from staff-line y-profiles / horizontal Sobel-autocorrelation peak spacing `s` + synthetic/rendered staff-line metadata (fallback to differentiable horizontal-projection peak detector for real HW pages without ground-truth staff bboxes, masked by staff-band confidence).
2. **`StaffRelativeRoPE` / FiLM + Anisotropic `coord_scale_y = 256.0` (`AspectNormalizedRoPE2D`, `HybridAxialMergerEncoder`, `FourierCoordMLP`):**
   - Split `rope_coord_scale` into `(rope_coord_scale_y=256.0, rope_coord_scale_x=128.0)` in `AspectNormalizedRoPE1D`, `AspectNormalizedRoPE2D`, and `_get_pos2d_grid` / `_sinusoidal_pos2d`.
   - Pool the predicted 4-ch geometry field `(sin/cos 2π·Δy/s, signed_diatonic_pos, log_s)` to the `/8` and routed `/16` patch grid and inject into `HybridAxialMergerEncoder`:
     - **Staff-Relative RoPE phase shift:** Add a learned, zero-init-gated staff-relative phase term into the vertical rotary frequencies (`fy_eff = fy_page + tanh(gate) * fy_staff_rel`) so step-0 behavior is stable and smooth.
     - **Zero-init FiLM modulation:** `x = x * (1 + gamma(geom)) + beta(geom)` on post-merger routed tokens (and concatenate/project into `FourierCoordMLP` cross-attention coordinate keys).
3. **Training-Only `V-bekern` Visual-Gauge & Diatonic-Interval Auxiliary Head (`0%` inference cost):**
   - Using `tmp-train/mvd/vbkern.py` (`bekern_to_vbkern`, `extract_notes_with_gauge`), map each target `bekern` sequence on CPU in the dataloader to aligned per-note targets:
     - Visual staff position class `sp ∈ [-36, +36]` (`73` classes)
     - Visually drawn accidental class `{none, acc-2, acc-1, acc0, acc+1, acc+2}` (`6` classes)
     - Consecutive diatonic interval `Δsp = clip(sp_t - sp_{t-1}, -14, +14)` (`29` classes)
   - Attach a lightweight linear/2-layer MLP aux head on decoder hidden states (`loss_weight = 0.15`), skipped at inference and removed by `strip_aux_heads()`.
4. **Unit Tests & Latency Microbench (CPU + GPU):**
   - Verify round-trip `vbkern` alignment on `iter26` sample rows (`100%` exact).
   - Verify `StaffGeometryField` param count (`<= 0.6M`), gradient flow through `StaffRelativeRoPE` + FiLM, `strip_aux_heads()` preserves `staff_seg_head` while removing `vbkern_aux_head`, and forward latency overhead is `<= +2%`.

---

## 5. Mandatory Pre-Launch 20-Step Perf & Parity Gate

Before committing GPU hours to the 4,000-step run, activate `.agents/skills/optimize-training-perf/SKILL.md` on the Colab A100 runtime:
- Run a 20-step warmup + timing probe for both Treatment and Control.
- **Pass Criteria:**
  - `GPU util >= 85%`, `data-wait <= 15%`, finite loss (zero NaNs/Infs), native `BF16` active.
  - Inference latency microbench (10 pages, `1536px` batch=1): Treatment latency `<= 1.02 × Control`.
- Record measured `steps/s`, `samples/s`, `tokens/s`, peak VRAM (GB), and inference ms/page here before proceeding to 4,000 steps:
  - *Control 20-step probe:* `TBD`
  - *Treatment 20-step probe:* `TBD`

---

## 6. Exact Launch Commands & Hyperparameters

*(Zero secrets in commands; `HF_TOKEN` is read from Colab environment/secret store.)*

### Treatment Arm (`exp_v3_03_staff_rel_rope`, 4,000 steps from scratch)

```bash
python -u tmp-train/mvd/train_uni_v2.py \
  --fullpage-manifest /content/data/iter26_manifest.jsonl \
  --out-dir /content/runs/exp_v3_03_staff_rel_rope \
  --max-steps 4000 \
  --seed 42 \
  --bf16 \
  --grad-checkpoint \
  --use-staff-seg-aux \
  --staff-seg-loss-weight 0.20 \
  --use-staff-geom-field \
  --staff-geom-loss-weight 0.20 \
  --use-staff-relative-rope \
  --rope-coord-scale-y 256.0 \
  --rope-coord-scale-x 128.0 \
  --use-vbkern-aux \
  --vbkern-aux-loss-weight 0.15 \
  --gpu-ema-decay 0.99 \
  --gpu-ema-every 1 \
  --save-every-minutes 5.0 \
  --save-every 2000 \
  --hf-repo gregoreesmaa/sheet-music-converter-omr \
  --hf-prefix checkpoints/exp_v3_03_staff_rel_rope
```

### Matched Control Arm (`exp_v3_03_ctrl_page_rope`, 4,000 steps from scratch)

```bash
python -u tmp-train/mvd/train_uni_v2.py \
  --fullpage-manifest /content/data/iter26_manifest.jsonl \
  --out-dir /content/runs/exp_v3_03_ctrl_page_rope \
  --max-steps 4000 \
  --seed 42 \
  --bf16 \
  --grad-checkpoint \
  --use-staff-seg-aux \
  --staff-seg-loss-weight 0.20 \
  --rope-coord-scale-y 128.0 \
  --rope-coord-scale-x 128.0 \
  --gpu-ema-decay 0.99 \
  --gpu-ema-every 1 \
  --save-every-minutes 5.0 \
  --save-every 2000 \
  --hf-repo gregoreesmaa/sheet-music-converter-omr \
  --hf-prefix checkpoints/exp_v3_03_ctrl_page_rope
```

*(Note: `--gpu-ema-decay 0.99 --gpu-ema-every 1` is mandatory for `<= 4,000`-step from-scratch proxies to avoid the short-proxy EMA lag trap; ALWAYS evaluate both RAW `step_004000.pt` and EMA `step_004000_ema.pt` in `OUTCOME.md`.)*

---

## 7. 5-Minute Checkpointing, HF Auto-Resume & Early Health Check-In

- **5-Minute Atomic Checkpointing:** `--save-every-minutes 5.0` writes `latest.pt.tmp -> latest.pt` and `latest_ema.pt.tmp -> latest_ema.pt` via atomic `os.replace`.
- **Ephemeral-VM HF Sync & Auto-Resume (MANDATORY on Colab):**
  - On startup, the Colab launcher script checks `gregoreesmaa/sheet-music-converter-omr` at `checkpoints/exp_v3_03_staff_rel_rope/latest.pt` (and `latest_ema.pt`); if present, downloads and passes `--resume /content/runs/exp_v3_03_staff_rel_rope/latest.pt` automatically.
  - Every `10–15 min` (and on `SIGTERM` / clean exit), a background sync pushes `latest.pt`, `latest_ema.pt`, milestone `step_002000_ema.pt`, `step_004000*.pt`, and `runs/2026-12-06T13-27-exp-v3-03-staff-relative-geometry-rope.json` to HF Private Hub.
- **Exact Manual Resume Command (if preempted):**
  ```bash
  python -u tmp-train/mvd/train_uni_v2.py \
    --resume /content/runs/exp_v3_03_staff_rel_rope/latest.pt \
    --fullpage-manifest /content/data/iter26_manifest.jsonl \
    --out-dir /content/runs/exp_v3_03_staff_rel_rope \
    --max-steps 4000 --bf16 --grad-checkpoint \
    --use-staff-seg-aux --use-staff-geom-field --use-staff-relative-rope \
    --rope-coord-scale-y 256.0 --rope-coord-scale-x 128.0 --use-vbkern-aux \
    --gpu-ema-decay 0.99 --gpu-ema-every 1 --save-every-minutes 5.0 \
    --hf-repo gregoreesmaa/sheet-music-converter-omr \
    --hf-prefix checkpoints/exp_v3_03_staff_rel_rope
  ```
- **Mandatory 3–5 Min Early Health Check-In:** Verify `nvidia-smi` A100 `BF16` utilization `>= 85%`, finite `ce_loss`, `staff_geom_loss`, and `vbkern_aux_loss`, zero `StaffRelativeRoPE` grad explosion, and first 5-min checkpoint written cleanly.

---

## 8. Evaluation Protocol & Hard Decision Tree

### Post-Training Evaluation Commands

Run on **both** `step_004000_ema.pt` and `step_004000.pt` (RAW vs EMA sanity check) for Treatment and Control:

```powershell
# 1. 45-piece suite31_hw OOD benchmark (90 pages: clean + photo) + gauge error decomposition
.\.venv\Scripts\python.exe -u tmp-train\mvd\eval_uni_suite31.py `
  --checkpoint D:\tmp\exp-v3-03\step_004000_ema.pt `
  --manifest data-gen\score-corpus\suite31\suite31_hw_manifest.json `
  --out D:\tmp\uni-omr-suite31-ood\exp_v3_03\staff_rel_rope_4k_ema.json

# 2. OMR-NorthStar v0.3 (261 pages, 24/24 NC, --no-strict-validate on dev-v1; assert rust_pages == n_pages)
.\.venv\Scripts\python.exe -u tmp-train\mvd\eval_northstar_runner.py `
  --checkpoint D:\tmp\exp-v3-03\step_004000_ema.pt `
  --no-strict-validate `
  --out-dir D:\tmp\northstar-eval-runs-v0.3\exp_v3_03\staff_rel_rope_4k_ema
```

### Hard Decision Tree

| Verdict | Exact Measured Condition (vs Matched 4k Control) | Action |
|---|---|---|
| **`PROMOTE`** | (`suite31_hw` `HW11_valid >= Control + 2.0 pp`, with clear gains on landscape quartets `beethoven-op135`, `mozart-k421`, `schubert-d810`) **OR** (`NorthStar v0.3` `HWM >= Control + 3.0` **AND** pitch/accidental error drops `>= 2.0 pp`), **AND** inference latency overhead `<= +2.0%` | Merge `StaffGeometryField` + `StaffRelativeRoPE` + `coord_scale_y=256` + `V-bekern` aux into the `UniOMRv3` flagship architecture and wire into next full-scale `iter`. |
| **`ITERATE`** | `V-bekern` visual-gauge aux improves pitch/accidental accuracy (confirmed via `gauge_error_decomposition`), **but** `StaffRelativeRoPE` destabilizes early training or degrades convergence | Immediately queue follow-up DAG experiment (`depends_on: ["2026-12-06T13-27-exp-v3-03-staff-relative-geometry-rope"]`) ablating **Arm A (`V-bekern` aux + `coord_scale_y=256` only)** vs **Arm B (`StaffRelativeRoPE` with delayed warmup / stronger staff-geom pre-supervision)** separately. |
| **`DISCARD`** | `NorthStar v0.3` `HWM < Control + 0.5` **AND** `suite31_hw` `HW11_valid < Control + 0.5 pp` | Drop `StaffRelativeRoPE` / `StaffGeometryField` cleanly, archive `OUTCOME.md`, and keep standard `AspectNormalizedRoPE2D`. |

### Post-Completion Mandatory Loops
Immediately on completion, activate `.agents/skills/experiment-finished/SKILL.md`, `.agents/skills/learn-from-suite31/SKILL.md`, and `.agents/skills/learn-from-northstar/SKILL.md` to write `OUTCOME.md`, inspect `visual_sp_errors` vs `gauge_transport_errors` on `beethoven-op135` / `mozart-k421` / `schubert-d810`, verify remote Colab VM termination, and execute the verdict action.
