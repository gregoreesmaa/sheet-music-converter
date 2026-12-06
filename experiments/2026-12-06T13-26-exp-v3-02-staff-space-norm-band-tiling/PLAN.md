# Execution Plan — `2026-12-06T13-26-exp-v3-02-staff-space-norm-band-tiling` (`EXP-V3-02`)

- **Status:** `PLANNED (QUEUED)`
- **DAG:** `depends_on: []`
- **Baseline Commit SHA:** `5607901` (`master`)
- **Single Variable Tested:** Staff-Space Normalization (`sp ≈ 14–16 px`) + Global Thumbnail (`~384` tokens) & Overlapping 4–6-Staff Native-DPI Band Tiling (`Arch-V3-1/2`) vs fixed `max_dim=1536` single-pass baseline.

---

## 1. Architecture Delta (`Arch-V3-1/2` over `UniOMRv2`)

1. **Front-End Scale & Geometry Estimator (`tmp-train/mvd/staff_unet2d.py`):**
   - Reuse `StaffUNet2D` (`base_channels=40`, `out_stride=2`, `~1.35M` params, `<15 ms` GPU / `<120 ms` CPU at `1024x768`, ONNX-clean) loaded via `load_staff_unet2d()`.
   - Run `extract_curved_systems()` on the 4-channel 1/2-res output (`ch0` 5-line mask, `ch1` centerline mask, `ch2` system-body mask, `ch3` `sp_normal_px / H`) to obtain median `sp_normal_px` and per-system vertical spans.
   - Compute isotropic scale factor `s = clamp(sp_target / sp_normal_px, s_min, s_max)` with `sp_target = 15.0 px` (`[14, 16] px` operating band) using anti-aliased `BOX` (downscale) / `LANCZOS` (upscale) via `resize_page_image()`.
2. **Routing Rule (Single-Pass vs Overlapping Native-DPI Band Tiling):**
   - **`<= 6` staves detected:** Keep fast single-pass decode on the `sp`-normalized page (`scale_id = 0`, zero tiling overhead).
   - **`> 6` staves (dense 10–30-staff conductor, quartet, and landscape HW pages):** Partition into soft overlapping bands of **4–6 staves** each with **`>= 1`-staff vertical overlap margin** (replacing the hard non-overlapping 1D-DP cuts in `tmp-train/mvd/twopass_system_crop.py`).
3. **Shared `UniOMRv2` Foveated Visual Memory & Carryover:**
   - **Visual Memory:** Concatenate `[global_thumb (~384 tokens) || native_band]` along the visual token sequence, adding a learned 2-way `scale_id` embedding (`0 = global_thumb`, `1 = native_band`) so cross-attention distinguishes page-level context (braces, instrument order, key/time headers) from native-DPI local glyphs.
   - **Band Carryover (`<prev_state>`):** Prefix band `b > 0` decoder prompt with compact serialized `<prev_state>` tokens (active clef, key signature, time signature, staff count, and last committed measure header from band `b - 1`) and deduplicate the `>= 1`-staff overlap zone by matching system/measure boundaries so zero bars are dropped or duplicated and zero pages hit `max_dec_len=4096` truncation.
   - **Size Budget:** Total deployed footprint (`StaffUNet2D` + `UniOMRv2` `edge85m` + `scale_id` embedding) must remain `<= 145 MB` INT4/INT8 (`StaffUNet2D` adds `~1.35M` params / `< 3 MB` FP16, `scale_id` adds `< 4 KB`).

---

## 2. Two-Phase Platform Plan & Rationale

| Phase | Platform | Compute / Cost | Purpose |
|---|---|---|---|
| **Phase A** (Diagnostic Gate) | Local CPU / RTX 4080 SUPER (Windows 11, `--no-cudnn`, NCHW, VRAM `<= 13.8 GB`) | `0 CU` / `$0`, `~10–15 min` | Measure `StaffUNet2D` `sp_normal_px` error and overlapping 4–6-staff band-split recall on NorthStar v0.3 dense conductor/quartet/HWM pages **before** spending any Colab A100 compute. |
| **Phase B** (4k-Step Proxy Training + Full Eval) | Google Colab **A100-40GB** (BF16 native, FlashAttention-2) via `.\.venv\Scripts\colab.exe` | `~20–30 CU` (~2.5–3.5 h incl. 20-step perf gate + 4k steps + NorthStar v0.3 / `suite31_hw` eval) | Controlled A/B proxy: shared `UniOMRv2` (`edge85m`, warm-started from `iter26b_s2 6k` EMA or matched from-scratch arm) trained with `[global_thumb || native_band]` + `scale_id` + `<prev_state>` vs matched `max_dim=1536` single-pass baseline. |

*Pre-Launch Mandatory Gate (before Phase B full 4k launch):* Activate `.agents/skills/optimize-training-perf/SKILL.md` and pass the **20-step perf gate** (`GPU util >= 85%`, `data-wait <= 15%`, A100 VRAM `< 36 GB`) plus the **Numerical/Gradient Parity Gate** (verify single-pass `<= 6`-staff forward/backward parity with `scale_id` zero-init). Record measured `steps/s`, `samples/s`, `tokens/s`, and peak VRAM in Section 7 below before committing GPU hours.

---

## 3. Identifiers for Follow-Up Queries

*(Populate live IDs immediately upon launch and commit/push.)*

- **Phase A (Local 4080S / CPU):**
  - Local output dir: `D:\tmp\exp-v3-02-phase-a\`
  - Diagnostic JSON: `D:\tmp\exp-v3-02-phase-a\phase_a_diag.json`
  - Background `taskId`: `TBD (populate on Phase A launch)`
- **Phase B (Colab A100):**
  - Colab runtime / session ID: `TBD (populate on Phase B launch)`
  - Colab working dir: `/content/exp-v3-02/` (ephemeral — synced to HF every 10–15 min)
  - Local mirror dir: `D:\tmp\exp-v3-02-phase-b\`
- **Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-06T13-26-exp-v3-02-staff-space-norm-band-tiling.json`
  - Checkpoints: `checkpoints/2026-12-06T13-26-exp-v3-02-staff-space-norm-band-tiling/`
  - Phase A eval: `evals/2026-12-06T13-26-exp-v3-02-staff-space-norm-band-tiling_phase_a_diag.json`
  - NorthStar v0.3 eval: `evals/2026-12-06T13-26-exp-v3-02-staff-space-norm-band-tiling_northstar_v03.json`
  - `suite31_hw` eval: `evals/2026-12-06T13-26-exp-v3-02-staff-space-norm-band-tiling_suite31_hw.json`

---

## 4. Required Training & Evaluation Data

- **Commercial-Clean Training Corpus (Permissive Licenses Only — ZERO `CC-BY-NC`, ZERO Gallica, ZERO `openewld`):**
  - Base `iter25` / `iter26` full-page shards (`D:\tmp\iter25_shards\` + `D:\tmp\iter26_delta_shards\`, manifest `D:\tmp\uni_fullpage_iter26.jsonl`, strict `VARIANCE.md` v4/v5 compliant, `65/35` photo/clean, 4 DPI buckets, 18c–21c era quotas) mirrored on HF Private Hub (`gregoreesmaa/sheet-music-converter-omr`).
  - Dense multi-staff band-tiling samples synthesized on-the-fly during dataloading by cropping 4–6-staff overlapping bands (`>= 1`-staff margin) from native-DPI `>= 6`-staff training pages + pairing with a `~384`-token global thumbnail and GT `<prev_state>` header, while preserving `<= 6`-staff single-pass samples in the same batch schedule.
- **Baseline Warm-Start Checkpoint (`--init-from`):**
  - `D:\tmp\iter26b-milestones\step_006000_ema.pt` (HF: `checkpoints/iter26b_s2/step_006000_ema.pt`, `UniOMRv2` `edge85m`, `NS v0.3 = 55.17`, `24/24 NC PASS`).
  - `StaffUNet2D` weights: latest verified `StaffUNet2D` checkpoint from HF / `D:\tmp\staff-unet-data\` (frozen during Phase B; if missing locally, pull from HF `checkpoints/staff_unet2d/` or train/verify on `D:\tmp\staff-unet-data\manifest_with_hwsim_v03_6k.jsonl` during Phase A prep).
- **Phase A Target Dense Diagnostic Pages (Verified in `D:\tmp\northstar-eval-pack-v0.3\manifest.json`, 261p total):**
  - `hwm-clean-hw-beethoven-op135` & `hwm-photo-hw-beethoven-op135` (quartet HW)
  - `hwm-clean-hw-debussy-lindaraja` & `hwm-photo-hw-debussy-lindaraja` (dense 2-piano / landscape HW)
  - `cdr-v03-rep-cond-inst-change-01-tableaux-d-une-expositio` & `rwp-v03-rep-cond-inst-change-01-tableaux-d-une-expositio` (`T5` dense conductor)
  - `cdr-v03-rep-rehearsal-01-enigma-variations` & `rwp-v03-rep-rehearsal-01-enigma-variations` (`T5` dense orchestral)
  - Plus all `Partituur` / `n_gt >= 450` / `>= 8`-staff / landscape HW pages across NorthStar v0.3 (`261p`) and `suite31_hw` (`90p`).
- **Phase B Full Evaluation Benchmarks:**
  - **NorthStar v0.3 (`261p`, `24/24` NC, `--no-strict-validate` on dev-v1):** `D:\tmp\northstar-eval-pack-v0.3\manifest.json`
  - **`suite31_hw` (`90p` = 45 pieces × clean/photo):** `suite31_hw_manifest.json` (never the legacy 31-piece printed-only manifest)

---

## 5. Exact Launch Commands & Hyperparameters

### Pre-Phase-B Implementation Gate (Required Code Diff Before Launch)
Before running Phase B, implement and unit-test on CPU (new pytest file `tmp-train/mvd/test_exp_v3_02_band_tiling.py`):
1. `tmp-train/mvd/staff_space_band_tiler.py`: `StaffUNet2D` `sp_normal_px` estimator (`sp_target=15.0`), `<= 6`-staff single-pass bypass, soft overlapping 4–6-staff band splitter (`>= 1`-staff margin), `<prev_state>` serializer, and overlap seam bar-deduplication stitcher.
2. `tmp-train/mvd/uni_omr_v2.py`: opt-in `use_foveated_band_tiling: bool = False` in `UniOMRv2Config` (100% backward-compatible default `False`), adding zero-init `scale_id_emb = nn.Embedding(2, d_model)` and `[global_thumb || native_band]` encoder forward path.
3. `tmp-train/mvd/train_uni_v2.py` & `tmp-train/mvd/eval_uni_northstar_infer.py`: CLI flags `--foveated-band-tiling`, `--sp-target 15.0`, `--band-min-staves 4`, `--band-max-staves 6`, `--band-overlap-staves 1`, `--global-thumb-tokens 384`, `--staff-unet-ckpt <path>`.

### Phase A — 0-CU Local Diagnostic (CPU / RTX 4080 SUPER)
```powershell
$env:TMP="D:\tmp"; $env:TEMP="D:\tmp"
.\.venv\Scripts\python.exe -u tmp-train\mvd\staff_space_band_tiler.py `
  --diag-northstar `
  --manifest D:\tmp\northstar-eval-pack-v0.3\manifest.json `
  --staff-unet-ckpt D:\tmp\staff-unet-data\staff_unet2d_best.pt `
  --target-ids hwm-clean-hw-beethoven-op135,hwm-photo-hw-beethoven-op135,hwm-clean-hw-debussy-lindaraja,hwm-photo-hw-debussy-lindaraja,cdr-v03-rep-cond-inst-change-01-tableaux-d-une-expositio,rwp-v03-rep-cond-inst-change-01-tableaux-d-une-expositio,cdr-v03-rep-rehearsal-01-enigma-variations,rwp-v03-rep-rehearsal-01-enigma-variations `
  --sp-target 15.0 `
  --band-min-staves 4 --band-max-staves 6 --band-overlap-staves 1 `
  --out-json D:\tmp\exp-v3-02-phase-a\phase_a_diag.json
```
*Phase A Pass Criteria (must pass before launching Phase B):*
- Median relative `sp_normal_px` error `<= 10%` across verified dense pages.
- Staff-band recall `>= 98%` (every ground-truth staff covered by at least one band with `>= 1`-staff overlap margin on `> 6`-staff pages, zero clipped outer ledger zones).
- Zero false band-splits on `<= 6`-staff single-pass pages (`>= 95%` single-pass routing accuracy).

### Phase B — Colab A100 4k-Step Proxy Training (After Passing 20-Step Perf Gate)
```bash
# Run on Colab A100-40GB (BF16 native, Linux FlashAttention-2)
# 1) 20-step perf gate first (--max-steps 20) per .agents/skills/optimize-training-perf/SKILL.md
# 2) Full 4,000-step proxy with 5-minute atomic checkpointing + HF auto-resume:
python3 -u tmp-train/mvd/train_uni_v2.py \
  --preset edge85m \
  --manifest /content/data/uni_fullpage_iter26.jsonl \
  --init-from /content/ckpts/iter26b_s2_step_006000_ema.pt \
  --out-dir /content/exp-v3-02/run \
  --foveated-band-tiling \
  --sp-target 15.0 \
  --band-min-staves 4 --band-max-staves 6 --band-overlap-staves 1 \
  --global-thumb-tokens 384 \
  --staff-unet-ckpt /content/ckpts/staff_unet2d_best.pt \
  --optimizer muon --lr 1.5e-4 \
  --max-steps 4000 \
  --gpu-ema-decay 0.995 --gpu-ema-every 1 \
  --save-every-minutes 5.0 \
  --hf-repo gregoreesmaa/sheet-music-converter-omr \
  --hf-prefix checkpoints/2026-12-06T13-26-exp-v3-02-staff-space-norm-band-tiling \
  --hf-sync-every-minutes 10.0 \
  --auto-resume
```
*(Matched control arm uses the identical commit, manifest, `--init-from`, LR, and 4k step budget with `--foveated-band-tiling` disabled and standard `--max-dim 1536` single-pass mode, or compares directly against `iter26b_s2 step_006000_ema.pt` + 4k matched control if warm-started.)*

### Phase B Evaluation Commands (NorthStar v0.3 + `suite31_hw` — Both RAW & EMA)
```powershell
# 1. NorthStar v0.3 inference (261 pages)
.\.venv\Scripts\python.exe -u tmp-train\mvd\eval_uni_northstar_infer.py `
  --ckpt D:\tmp\exp-v3-02-phase-b\step_004000_ema.pt `
  --manifest D:\tmp\northstar-eval-pack-v0.3\manifest.json `
  --pred-dir D:\tmp\northstar-eval-runs-v0.3\exp-v3-02-4k-ema\preds `
  --foveated-band-tiling --sp-target 15.0 `
  --band-min-staves 4 --band-max-staves 6 --band-overlap-staves 1 `
  --max-len 4096

# 2. NorthStar v0.3 scoring (assert rust_pages == 261 and 24/24 NC PASS)
.\.venv\Scripts\python.exe -u tmp-train\mvd\eval_northstar_runner.py `
  --manifest D:\tmp\northstar-eval-pack-v0.3\manifest.json `
  --pred-dir D:\tmp\northstar-eval-runs-v0.3\exp-v3-02-4k-ema\preds `
  --system-name exp-v3-02-4k-ema `
  --no-strict-validate `
  --out D:\tmp\northstar-eval-runs-v0.3\exp-v3-02-4k-ema\report.json `
  --per-page-out D:\tmp\northstar-eval-runs-v0.3\exp-v3-02-4k-ema\per_page.json

# 3. suite31_hw (90 pages: 45 pieces x clean/photo)
.\.venv\Scripts\python.exe -u tmp-train\mvd\eval_uni_suite31.py `
  --ckpt D:\tmp\exp-v3-02-phase-b\step_004000_ema.pt `
  --manifest suite31_hw_manifest.json `
  --out-json D:\tmp\uni-omr-suite31-ood\exp_v3_02_4k_ema_suite31_hw.json
```

---

## 6. 5-Minute Checkpointing & Ephemeral-VM HF Auto-Resume Plan (MANDATORY)

- **Local atomic saves (`--save-every-minutes 5.0`):** Every 5.0 minutes, write both `latest_raw.pt.tmp` → `os.replace` → `latest_raw.pt` and `latest_ema.pt.tmp` → `os.replace` → `latest_ema.pt`, plus milestone snapshots at steps `1000`, `2000`, `3000`, `4000`.
- **Colab Ephemeral-VM HF Sync & Auto-Resume:**
  - On startup, the Colab launcher checks HF `gregoreesmaa/sheet-music-converter-omr` under `checkpoints/2026-12-06T13-26-exp-v3-02-staff-space-norm-band-tiling/`; if `latest_raw.pt` / `latest_ema.pt` exists, it downloads and passes `--resume /content/exp-v3-02/run/latest_raw.pt` automatically.
  - Every `10–15 min` (and on `SIGTERM` / clean exit), sync rolling checkpoints + `metrics.jsonl` to HF Private Hub so a Colab disconnect or preemption loses at most `<= 10 min` of GPU time.
- **Manual Resume Command (if preempted):** Re-run the exact Phase B Colab launcher command above (`--auto-resume` pulls the latest HF checkpoint and resumes seamlessly at the exact step and optimizer state).
- **3–5 Minute Early Health Check-In:** Within 3–5 minutes of Phase B launch, verify finite loss, BF16 active, `GPU util >= 85%`, `data-wait <= 15%`, non-zero gradients on `scale_id_emb`, and first 5-minute atomic checkpoint written.

---

## 7. Pre-Launch 20-Step Perf Gate & Parity Gate (Fill Before Full Phase B Launch)

| Check | Gate Target | Measured Value | Status |
|---|---|---|---|
| GPU Utilization (A100 20-step) | `>= 85%` | `TBD` | `PENDING` |
| Data-Wait Fraction | `<= 15%` | `TBD` | `PENDING` |
| Throughput (`steps/s` / `samples/s` / `tokens/s`) | Baseline parity (`>= 0.85x`) | `TBD` | `PENDING` |
| Peak VRAM (A100-40GB) | `<= 36.0 GB` | `TBD` | `PENDING` |
| Parity Gate (`<= 6`-staff single-pass zero-init `scale_id`) | Max logit diff `<= 1e-4` | `TBD` | `PENDING` |

---

## 8. Evaluation Gate & Hard Decision Tree

Compare apples-to-apples on **NorthStar v0.3 (`261p`, `rust_pages == 261`, `24/24 NC PASS`)** and **`suite31_hw` (`90p`)**, checking **both RAW and EMA** checkpoints against `iter26b_s2 step_006000_ema.pt` (`NS v0.3 = 55.17`, `HWM = 43.13 / 25.0% CFR`) and the matched 4k control:

- **`PROMOTE` into `UniOMRv3`** if ALL of the following hold:
  1. Dense pages (`n_gt >= 450` / `>= 8` staves / landscape HW) gain **`>= +8.0 Q`** over baseline;
  2. `NorthStar v0.3` overall **`NS >= baseline + 3.0`** with **`CFR_T5 <= 8%`** and **`0` truncations** (`max_dec_len=4096` never hit);
  3. Regression on `<= 4`-staff pages is **`<= +0.5 pp`**;
  4. `24/24` Negative Controls PASS (`rust_pages == 261`, zero missing prediction files);
  5. Total deployed model size (`StaffUNet2D` + `UniOMRv2` + `scale_id`) is **`<= 145 MB`** INT4/INT8.
- **`ITERATE`** if dense pages gain **`>= +8.0 Q`** (proving the foveation + staff-space normalization representation works), **but** seam deduplication drops or duplicates bars at band boundaries (or `CFR_T5 > 8%` solely from stitching). *Mandatory action:* immediately queue follow-up experiment `EXP-V3-02b` (`depends_on: ["2026-12-06T13-26-exp-v3-02-staff-space-norm-band-tiling"]`) targeting DP/alignment-based overlap seam merging + wider `>= 1.5`-staff overlap margin.
- **`DISCARD`** if overall **`NS < baseline + 1.0`** OR **`HWM` regresses `> 1.0 pt`** (`< 42.13` vs `43.13` baseline). Cleanly revert experimental flags, record forensic root cause in `OUTCOME.md`, and keep `iter26b_s2` single-pass path untouched.
