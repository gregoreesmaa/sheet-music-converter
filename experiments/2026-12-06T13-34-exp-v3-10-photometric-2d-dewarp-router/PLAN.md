# PLAN — `2026-12-06T13-34-exp-v3-10-photometric-2d-dewarp-router` (`EXP-V3-10`)

- **Status:** `PLANNED (QUEUED)`
- **DAG:** `depends_on: []` *(Phase A is 0-CU and eligible immediately on Local RTX 4080 SUPER)*
- **Baseline Git SHA:** `5607901` (`master`)
- **Standard Benchmark Protocol (STRICT):** `suite31_hw` (`90p`, `suite31_hw_manifest.json`) + **OMR-NorthStar v0.3** (`261p`, `24/24` NC, `--no-strict-validate` on `dev-v1`) ONLY. Assert `rust_pages == n_pages` (never Python fallback) and `0` missing NC files.

---

## 1. Platform Chosen & Rationale

| Phase | Platform | Precision & Guardrails | Est. Wall-Clock | Est. Cost | Rationale |
|---|---|---|---|---|---|
| **Phase A (0-CU Inference Gate)** | **Local RTX 4080 SUPER (16 GB, Agent 2)** | `BF16`, `--no-cudnn` (NCHW, VRAM `< 13.8 GB`), `TMP`/`TEMP` on `D:\tmp` | `~35–45 min` total (2 ckpts × `suite31_hw` + `NorthStar v0.3`) | **`0 CU` ($0)** | Zero-CU proof-of-lift on frozen `iter26b_s2 4k` & `EXP-L6-Unified 400` before spending any cloud A100 compute. |
| **Phase B (3k-Step Warm-Start SFT)** | **Google Colab A100 (40/80 GB)** | `BF16` native, Flash/CUTLASS SDPA, mandatory 20-step perf gate (`optimize-training-perf`) | `~1.8–2.5 hrs` (`3,000` steps) | `~12–18 CU` | Warm-start SFT with clean-recto router supervision + `variance_v4` + real-HW photo/pencil augs vs `iter26b_s2` control. |

---

## 2. Identifiers for Follow-Up Queries

*(Populate live `taskId` / Colab session name upon launch and commit immediately.)*

- **Local RTX 4080 SUPER (Phase A):**
  - `taskId`: `TBD (populate on launch)`
  - Output / log dir: `D:\tmp\exp-v3-10-phaseA\`
  - Local eval JSONs:
    - `D:\tmp\uni-omr-suite31-ood\exp_v3_10_phaseA_iter26b_4k\report.json`
    - `D:\tmp\northstar-eval-runs-v0.3\exp_v3_10_phaseA_iter26b_4k\report.json`
    - `D:\tmp\uni-omr-suite31-ood\exp_v3_10_phaseA_expl6_400\report.json`
    - `D:\tmp\northstar-eval-runs-v0.3\exp_v3_10_phaseA_expl6_400\report.json`
- **Google Colab A100 (Phase B):**
  - Colab CLI: `.\.venv\Scripts\colab.exe`
  - Session name: `exp-v3-10-a100` *(TBD on launch)*
  - Local milestone mirror: `D:\tmp\exp-v3-10-phaseB-milestones\`
- **Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Ledger: `runs/2026-12-06T13-34-exp-v3-10-photometric-2d-dewarp-router.json`
  - Phase B checkpoints: `checkpoints/exp_v3_10_photometric_2d_dewarp_router/` (rolling `latest.pt` / `latest_ema.pt` + milestones `step_001500_ema.pt`, `step_003000_ema.pt`)
  - Evals: `evals/exp_v3_10_phaseA_*.json`, `evals/exp_v3_10_phaseB_*.json`

---

## 3. Code Changes Scoped to This Experiment

### Phase A (0-CU Inference & Router Front-End — Unit-Tested on CPU Before Eval)
1. **`tmp-train/mvd/preprocess_dewarp.py`:**
   - Add `oemer_staffline_2d_bilinear_dewarp(...)` (3 horizontal bands: top / middle / bottom, fitting per-band `y_b(x)` vertical shift + horizontal keystone `x_b(y)` and bilinearly interpolating `map_x(y, x), map_y(y, x)`). Retain `rigid_deskew_page` pre-pass and bit-identical auto-skip (`peak_to_peak < 1.5 px`) on clean flat pages; keep `< 100 ms` CPU budget on `<= 1280px` proxy.
   - Expose `crop_dark_borders` with optional percentile-relative threshold mode (`0.35 * p75_interior`) so dim parchment is never clipped.
2. **`tmp-train/mvd/struct_mbr.py`:**
   - Add `should_auto_bg_flat(img_pil) -> (bool, dict)` computing `bgR` (coarse background luma range `(p95_bg - p5_bg) / max(p95_bg, 1e-3)`) and global dynamic range `(p95 - p5)` on normalized `[0, 1]` luma, triggering `apply_bg_flat_rgb` iff `bgR > 0.25` OR `(p95 - p5) < 0.55` (strictly NO-OP on clean flat pages).
3. **`tmp-train/mvd/uni_omr_v2.py` (`InkTokenRouterV2._compute_ink_and_paper_gate`):**
   - Add opt-in flag `percentile_border_thr` (default off for backward parity; enabled via CLI `--router-percentile-border-thr` in Phase A and default ON in Phase B) replacing fixed `0.30/0.45` / hard `0.22/0.35` caps with `0.35 * p75_interior` (computed on center-crop interior paper pixels, clamped to `[0.05, 0.45]`).
4. **`tmp-train/mvd/eval_uni_suite31.py` & `tmp-train/mvd/eval_uni_northstar_infer.py`:**
   - Wire `--crop-dark-borders`, `--auto-bg-flat`, `--dewarp-2d-3band`, and `--router-percentile-border-thr` cleanly into the inference pipeline (ordering: `crop_dark_borders` -> `auto_bg_flat` -> `oemer_staffline_2d_bilinear_dewarp` -> encoder/router) with per-page telemetry logged in the report JSON.

### Phase B (3k-Step SFT Training Upgrades — After Phase A Passes or Concurrently Staged)
1. **`tmp-train/mvd/uni_omr_v2.py` (`InkTokenRouterV2` & loss):**
   - Pass optional `clean_recto_ink_mask` (pre-degradation recto ink grid) into `forward()` / loss computation so `saliency_logits` BCE supervises against **true clean recto ink** rather than degraded shadow/bleed/glare pixels.
   - Add **train-time `k` sampling** (randomizing `keep_ratio` across `[min_keep_ratio, max_keep_ratio]` during training) so the decoder is robust to variable routed token counts on dense vs sparse pages.
2. **`tmp-train/mvd/uni_omr.py` (`apply_real_hw_phone_photo_augment`):**
   - Extend real-HW online phone-photo augmentation with: (a) specular glare hotspots, (b) directional cast shadows, (c) reverse-side ink bleed-through, (d) mobile-camera unsharp-mask (USM) halos, and (e) **staff-anchored musician pencil overlays** (fingerings, bowings, breath marks, faint dynamics/circles anchored to detected staff bands).
3. **`tmp-train/mvd/train_uni_v2.py`:**
   - Wire `--profile-mix variance_v4` (`variance_v3` defaults ON, enforcing `VARIANCE.md` era/DPI/photo-clean/neg-control quotas), `--router-clean-recto-mask`, and `--router-train-k-sample`.

---

## 4. Required Training & Eval Data

- **Commercial License Confirmation:** 100% permissive commercial-clean datasets ONLY. **ZERO** `CC-BY-NC` (`cvc-muscima` excluded), **ZERO** BnF Gallica (`debussy-omr` eval-only), **ZERO** `openewld` EU-copyrighted rows, **ZERO** unsliced `rism-pdm-hw-intl` incipits.
- **Phase A Eval Inputs (Frozen):**
  - `suite31_hw`: `suite31_hw_manifest.json` (`45` pieces × `clean` + `photo` = `90` pages; `31` printed + `14` real HW, `HW11_valid` primary HW metric).
  - **OMR-NorthStar v0.3:** `261` pages (`CDR` / `RWP` / `ALS` / `HWM` + `24` Negative Controls), `--no-strict-validate` on `dev-v1`, Rust `assembly-serialize.exe --release` (`mscz-rs@9f307b8+`).
  - **Frozen Checkpoints:**
    - `checkpoints/iter26b_s2/milestones/step_004000_ema.pt` (local mirror: `D:\tmp\iter26b-s2-milestones\step_004000_ema.pt`)
    - `checkpoints/exp_l6_unified_10k/milestones/step_000400_ema.pt` (local mirror: `D:\tmp\exp-l6-unified-milestones\step_000400_ema.pt`)
- **Phase B Training Data (HF Private Hub `gregoreesmaa/sheet-music-converter-omr`):**
  - `iter25` base manifest (`25,453` rows, strict `variance_v4` EXIT 0) + `FontWave-Overnight-7k` (`7,000p`) + repaired `EXP-D14..D16` (`27,000` `v0.10.19+` `synth_hw`) + verified `Near-GOLD` (`+78` `real_hw_gold`, `+31` `pre_engraved`) + `Wave 12` (`+26` `pre_engraved` GOLD) + `Wave 10/11b` (`388` `real_hw_pseudo`), audited against `VARIANCE.md` (`<=18c <= 45%`, `19c >= 20%`, `20c–21c >= 35%`, `65/35` photo/clean parity, `variance_ratio ∈ [0.85, 1.25]`).
  - **Init Checkpoint (`--init-from`):** `checkpoints/iter26b_s2/milestones/step_004000_ema.pt` (`-PureCEKeepSysStruct` control).

---

## 5. Exact Launch Commands & Hyperparameters

### Phase A — 0-CU Inference Gate (Local RTX 4080 SUPER, PowerShell)
```powershell
$env:TMP = "D:\tmp"; $env:TEMP = "D:\tmp"

# 1. CPU unit tests first (2D dewarp flat-page skip, auto bg_flat gate, percentile router border)
.\.venv\Scripts\python.exe -m pytest tmp-train\mvd\test_eval_uni_suite31_v2_tta.py tmp-train\mvd\test_b5_parity.py -q

# 2. suite31_hw (90p) on frozen iter26b_s2 4k EMA
.\.venv\Scripts\python.exe -u tmp-train\mvd\eval_uni_suite31.py `
  --checkpoint D:\tmp\iter26b-s2-milestones\step_004000_ema.pt `
  --manifest D:\tmp\suite31_hw\suite31_hw_manifest.json `
  --out-dir D:\tmp\uni-omr-suite31-ood\exp_v3_10_phaseA_iter26b_4k `
  --no-cudnn --bf16 --max-mem-tokens 0 `
  --crop-dark-borders --auto-bg-flat --dewarp-2d-3band --router-percentile-border-thr

# 3. OMR-NorthStar v0.3 (261p, 24/24 NC) on frozen iter26b_s2 4k EMA
.\.venv\Scripts\python.exe -u tmp-train\mvd\eval_northstar_runner.py `
  --checkpoint D:\tmp\iter26b-s2-milestones\step_004000_ema.pt `
  --out-dir D:\tmp\northstar-eval-runs-v0.3\exp_v3_10_phaseA_iter26b_4k `
  --no-strict-validate --no-cudnn --bf16 --max-mem-tokens 0 `
  --crop-dark-borders --auto-bg-flat --dewarp-2d-3band --router-percentile-border-thr

# 4. Repeat (2) & (3) on frozen EXP-L6-Unified step_000400_ema.pt -> exp_v3_10_phaseA_expl6_400
```
*(New Phase A flags `--crop-dark-borders`, `--auto-bg-flat`, `--dewarp-2d-3band`, `--router-percentile-border-thr` are implemented & unit-tested in Step 1 before running Steps 2–4.)*

### Phase B — 3k-Step Warm-Start SFT (Colab A100)
*Mandatory pre-launch gate:* Run `.agents/skills/optimize-training-perf/SKILL.md` 20-step perf gate (`GPU util >= 85%`, `data-wait <= 15%`) + numerical/gradient Parity Gate and record measured `steps/s`, `samples/s`, `tokens/s`, and peak VRAM in this section before committing the full `3,000` steps.

```bash
python -u tmp-train/mvd/train_uni_v2.py \
  --init-from /content/ckpts/iter26b_s2_step_004000_ema.pt \
  --manifest /content/data/iter26_variance_v4_manifest.jsonl \
  --out-dir /content/out/exp_v3_10_phaseB \
  --max-steps 3000 \
  --bf16 \
  --profile-mix variance_v4 \
  --router-percentile-border-thr \
  --router-clean-recto-mask \
  --router-train-k-sample \
  --real-hw-photo-aug-v2 \
  --saliency-loss-weight 0.15 \
  --gpu-ema-decay 0.995 --gpu-ema-every 1 \
  --save-every 1500 --save-every-minutes 5.0 \
  --hf-repo gregoreesmaa/sheet-music-converter-omr \
  --hf-prefix checkpoints/exp_v3_10_photometric_2d_dewarp_router
```
*(Note: `--gpu-ema-decay 0.995 --gpu-ema-every 1` avoids short-run EMA lag; `0.995^3000 = 2.9e-7`. Always evaluate both RAW and EMA at `step 1500` and `step 3000`.)*

---

## 6. 5-Minute Checkpointing & Remote HF Auto-Resume Plan (MANDATORY)

- **Atomic Rolling Checkpoints:** `--save-every-minutes 5.0` writes `latest.pt.tmp` / `latest_ema.pt.tmp` -> `os.replace` so preemption never corrupts weights.
- **Colab Ephemeral-VM HF Auto-Resume (Phase B):**
  - On startup, the Colab launcher checks `gregoreesmaa/sheet-music-converter-omr` under `checkpoints/exp_v3_10_photometric_2d_dewarp_router/latest.pt` (and `latest_ema.pt`). If present, it downloads and passes `--resume /content/out/exp_v3_10_phaseB/latest.pt` automatically; otherwise it warm-starts from `--init-from checkpoints/iter26b_s2/milestones/step_004000_ema.pt`.
  - Background sync pushes rolling `latest*.pt` every `10–15 min`, milestone `step_001500*.pt` / `step_003000*.pt` immediately on save, and executes a `SIGTERM`/exit flush before teardown.
- **Manual Resume Command (if preempted):**
  ```bash
  python -u tmp-train/mvd/train_uni_v2.py \
    --resume /content/out/exp_v3_10_phaseB/latest.pt \
    --manifest /content/data/iter26_variance_v4_manifest.jsonl \
    --out-dir /content/out/exp_v3_10_phaseB \
    --max-steps 3000 --bf16 --save-every-minutes 5.0 \
    --hf-repo gregoreesmaa/sheet-music-converter-omr \
    --hf-prefix checkpoints/exp_v3_10_photometric_2d_dewarp_router
  ```
- **Early Health Check-In (Minute 3–5):** Verify non-NaN finite `ce_loss` + `saliency_loss`, `BF16` active, `GPU util >= 85%`, `data-wait <= 15%`, clean-recto mask hit rate logged, and first 5-min checkpoint written + synced to HF.

---

## 7. Evaluation Gate & Hard Decision Tree

### Reference Baseline Targets
| Metric | `iter26b_s2 4k` EMA | `EXP-L6-Unified 400` EMA | Target Pain Point |
|---|---|---|---|
| **NorthStar v0.3 (`261p`)** | `54.17` (`24/24 NC`) | `55.75` (`24/24 NC`) | Overall + `delta_hwm_photo` |
| **RWP (incl. shadows/glare)** | `80.07` (`-20.3 pt` shadow/glare drop) | `79.23` (`10.13% CFR`) | Shadow/glare photometric drop |
| **HWM / `CFR_HWM`** | `43.16` | `CFR_HWM = 20.00%` | Landscape HW photo collapse |
| **`suite31_hw` `PR` (clean/photo)** | `0.9422 / 0.9422` | `0.9342 / 0.9360` | Clean regression guard (`<= +0.2 pp`) |
| **`suite31_hw` `HW11_valid` (clean/photo)** | `0.5504 / 0.4917` | `0.5357 / 0.4493` | Landscape HW photo (`k464`, `k387`, `d810`) |

### Hard Decision Tree
- **`PROMOTE` Phase A (Immediate Inference & WebUI/Eval Default):**
  - `HW11_valid_photo >= baseline + 3.0 pp` (cutting the landscape HW photo gap by `>= 40%`) **OR** `RWP shadows/glare >= baseline + 5.0 pts`, **AND** clean-page regression `<= 0.2 pp` (on `PR_clean`, `HW11_valid_clean`, and `CDR`), **AND** `24/24 NC PASS` (`0.0% NMHR`, `rust_pages == 261`).
- **`PROMOTE` Phase B (Merge into `iter27+` & `UniOMRv3` Training Default):**
  - `HW11_valid_photo >= baseline + 5.0 pp` cumulative (Phase A + B), **AND** `delta_hwm_photo >= 0.0`, **AND** `NS v0.3 >= baseline + 1.5`, **AND** `24/24 NC PASS`.
- **`ITERATE` (Mandatory Follow-Up in DAG):**
  - Partial lift (`+1.0` to `+3.0 pp` on `HW11_valid_photo` or `+2.0` to `+5.0 pts` on `RWP shadows/glare`) OR clean-page drift `> 0.2 pp` -> run `learn-from-suite31` + `learn-from-northstar` forensic scouts on per-piece deltas (`k464`, `k387`, `schubert-d810`, RWP shadow/glare slice), tighten the auto-trigger threshold / 2D dewarp guard, and queue a targeted follow-up.
- **`DISCARD` (Clean Drop):**
  - `HW11_valid_photo < baseline + 1.0 pp` **AND** `RWP shadows/glare < baseline + 2.0 pts` (or any `NC` failure that cannot be attributed to a harness bug).
