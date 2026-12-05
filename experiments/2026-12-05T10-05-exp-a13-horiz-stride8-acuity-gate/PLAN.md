# EXP-A13 — Zero-Train Horizontal Acuity Gate (`1.0×` vs `1.5×` Scale) & Conditional `(8, 8)` Stride Spec

- **Experiment ID:** `2026-12-05T10-05-exp-a13-horiz-stride8-acuity-gate`
- **Status:** `PLANNED` *(Phase-0 local RTX 4080S diagnostic queued; do not launch while RTX 4080S is busy)*
- **Baseline Commit SHA:** `24561e2`
- **Baseline Checkpoint:** `D:\tmp\iter25-milestones\step_004000_ema.pt` (`UniOMRv2Config.pro200m`, `bekern-full`, stride `(8, 16)`, `max_mem_tokens=3072`)
- **Origin:** `postmortem_7_failed_exps_deduped.md` Rank #3 (from `EXP-A01+A12` adversarial post-mortem `A01A12-C`)
- **Single Variable Tested:** Effective horizontal/spatial input resolution (`1.0×` = `max_dim=1536, min_max_dim=1280` vs `1.5×` = `max_dim=2304, min_max_dim=1920`) on a **frozen** `iter25_s2 4k` checkpoint (zero training, `0 CU`).

---

## 1. Hypothesis & Scientific Rationale

`UniOMRv2Config.pro200m` currently operates at anisotropic patch stride `(8, 16)` (height `/8`, width `/16`), which preserves vertical staff-line resolution while halving horizontal token density. On NorthStar v0.3, `iter25_s2 4k` achieves strong note/structure scores (`NS = 54.18`, `CDR = 78.28`, `ALS = 89.53`, `RWP = 78.37`, `S_note = 0.8448`, `S_struct = 0.8948`) while lagging sharply on **small horizontal glyphs / expressive text** (`S_expr_text = 0.3176`, `S_expr_text_nonempty = 0.0565`) and **archival handwritten manuscripts** (`HWM = 41.01`, `CFR_HWM = 25.0%`).

Before spending any cloud compute on a Phase-1 architectural change to isotropic `(8, 8)` stride (which doubles raw spatial token count and carries WebGPU/VRAM overhead), we run a **`0 CU`, ~10-minute Phase-0 acuity gate**:
- Because `UniOMRv2` uses `AspectNormalizedRoPE1D` (coordinates normalized to `[0, 1] * coord_scale`), a frozen checkpoint can be probed directly at `1.5×` input resolution (`max_dim=2304`, `min_max_dim=1920`) with `max_mem_tokens` proportionally raised (`3072 -> 6912`, i.e., `2.25×`) so `InkTokenRouterV2` does not clip the extra spatial patches.
- **If horizontal spatial acuity is genuinely the bottleneck** for `S_expr_text` or `HWM`, feeding `1.5×` finer pixels to the frozen encoder should yield a clear positive lift (`ΔS_expr_text >= +0.05` OR `ΔHWM >= +3.0`).
- **If `1.5×` scale fails to move either axis** (`ΔS_expr_text < +0.05 AND ΔHWM < +3.0`), the bottleneck is **not** horizontal `(8, 16)` Nyquist acuity (it is training data / supervision / decoder calibration), and `(8, 8)` stride is permanently retired as a **`TRUE DEAD END` at `0 CU`**.

---

## 2. Platform Chosen & Rationale

| Phase | Platform | Precision | Est. Wall-Clock | Quota / Credit Cost |
|---|---|---|---|---|
| **Phase-0 (Active)** | **Local RTX 4080 SUPER (16 GB)** | BF16, `--no-cudnn` | **~8–10 min** (60 pages × 2 scales) | **`0 CU` ($0)** |
| **Phase-1 (Conditional)** | Colab A100 40/80 GB *(ONLY if Phase-0 PASSES)* | BF16 | ~2.5 h (`2,000`-step controlled fork from `iter25_s2 2k`) | `~15–18 CU` *(gated; `0 CU` until Phase-0 passes)* |

---

## 3. Identifiers for Follow-Up Queries

- **Local Runner Script:** `experiments/2026-12-05T10-05-exp-a13-horiz-stride8-acuity-gate/run_phase0_acuity_gate.py`
- **Config:** `experiments/2026-12-05T10-05-exp-a13-horiz-stride8-acuity-gate/config.json`
- **Local Output Dir:** `D:\tmp\exp-a13-phase0-acuity-gate\`
  - Filtered slice manifest: `D:\tmp\exp-a13-phase0-acuity-gate\phase0_slice_manifest.json`
  - `1.0×` predictions & report: `D:\tmp\exp-a13-phase0-acuity-gate\scale_1.0x\` (`preds/`, `report.json`, `per_page.json`)
  - `1.5×` predictions & report: `D:\tmp\exp-a13-phase0-acuity-gate\scale_1.5x\` (`preds/`, `report.json`, `per_page.json`)
  - Gate verdict JSON: `D:\tmp\exp-a13-phase0-acuity-gate\phase0_verdict.json`
- **Local Log Path:** `D:\tmp\exp-a13-phase0-acuity-gate\phase0.log`
- **Local Background Task ID:** `TBD` *(record on launch)*
- **Hugging Face Archive (post-completion):** `gregoreesmaa/sheet-music-converter-omr` → `evals/2026-12-05T10-05-exp-a13-horiz-stride8-acuity-gate_phase0.json`

---

## 4. Required Eval Data & Baseline Reference

- **NorthStar v0.3 Manifest:** `D:\tmp\northstar-eval-pack-v0.3\manifest.json` (`261` total pages: `237` music + `24` negative controls; permissive / internal-eval verified).
- **Phase-0 Diagnostic Slice (`60` pages, deterministic seed `42`):**
  - **All `20` `HWM` music pages** (100% of NorthStar v0.3 HWM stratum; all 20 also carry GT text tags).
  - **`40` stratified non-HWM GT-text-bearing pages** sampled deterministically across `CDR` (`15`), `RWP` (`15`), and `ALS` (`10`) from the `162` non-HWM pages containing `<lyric>`, `<words>`, `<harmony>`, `<rehearsal>`, or `<metronome>` in `gt_musicxml`.
  - *(Optional `--full-text-slice` flag runs all `182` text-bearing + HWM pages if a borderline signal needs lower variance.)*
- **Baseline Checkpoint (`iter25_s2 4k` EMA):** `D:\tmp\iter25-milestones\step_004000_ema.pt`
  - Full NorthStar v0.3 (`261` pages) reference (`D:\tmp\northstar-eval-runs-v0.3\iter25_s2_4k\report.json`):
    - `NS = NS_nc = 54.1806`, `Tier-W = 64.8821`, `NC = 24/24 PASS (NMHR 0.0%)`
    - `HWM = 41.0088` (`CFR_HWM = 25.0%`)
    - `S_expr = 0.5872`, `S_expr_music = 0.7964`, `S_expr_text = 0.3176`, `S_expr_text_nonempty = 0.0565`
- **Honesty Assertions (enforced in `run_phase0_acuity_gate.py`):**
  - Both `1.0×` and `1.5×` arms are scored on the **exact same `phase0_slice_manifest.json`** using `eval_northstar_runner.py` (`omr-northstar` stdlib scorer).
  - Both arms MUST satisfy `py_fallback == 0` and `fail == 0` (`rust + empty_abstain == n_pages`) in `ns_infer_flags.json`.
  - Both arms use identical decoding flags (`--max-len 4096`, cuDNN disabled, BF16, default grammar + MTP-spec + oemer dewarp).

---

## 5. Exact Launch Commands

### Dry-Run Verification (CPU-only, `0` GPU usage)
```powershell
.\.venv\Scripts\python.exe -u experiments/2026-12-05T10-05-exp-a13-horiz-stride8-acuity-gate/run_phase0_acuity_gate.py --dry-run
```

### Phase-0 Launch (Local RTX 4080 SUPER — run ONLY when 4080S is idle)
```powershell
.\.venv\Scripts\python.exe -u experiments/2026-12-05T10-05-exp-a13-horiz-stride8-acuity-gate/run_phase0_acuity_gate.py
```

### Resume / Re-Score Behavior
`eval_uni_northstar_infer.py` skips any `page_id` whose `<pred_dir>/<page_id>.musicxml` already exists on disk, so re-running the exact same command automatically resumes from the last completed page with zero wasted work. To reuse already-decoded `1.0×` predictions from `D:\tmp\northstar-eval-runs-v0.3\iter25_s2_4k\preds` (cutting runtime to ~5 min), pass `--reuse-1x-dir D:\tmp\northstar-eval-runs-v0.3\iter25_s2_4k\preds`.

---

## 6. Evaluation Gate & Decision Tree

Compute paired deltas on `phase0_slice_manifest.json` (`scale_1.5x` minus `scale_1.0x`):
- `ΔS_expr_text = S_expr_text(1.5×) - S_expr_text(1.0×)` *(and track `ΔS_expr_text_nonempty` as a secondary diagnostic)*
- `ΔHWM = HWM_Q(1.5×) - HWM_Q(1.0×)` *(in NorthStar 0–100 Q-score points)*

| Outcome | Condition | Verdict & Mandatory Action |
|---|---|---|
| **HARD KILL** | `ΔS_expr_text < +0.05` **AND** `ΔHWM < +3.0` | **`DISCARD` — `TRUE DEAD END` (`0 CU` spent).** Write `OUTCOME.md`, permanently retire `(8, 8)` horizontal stride proposals, do NOT launch Phase-1. |
| **PASS (Promote to Phase-1)** | `ΔS_expr_text >= +0.05` **OR** `ΔHWM >= +3.0` (with zero Rust-export fallback and `CFR_HWM` not regressing `> +5 pp`) | **`ITERATE` → Unlock Phase-1 `(8, 8)` stride training spec below.** First verify on `--full-text-slice` (`182` pages) if margin is within `20%` of threshold, then schedule Phase-1 on Colab A100. |

---

## 7. Conditional Phase-1 Spec — Isotropic `(8, 8)` Horizontal Stride *(LOCKED until Phase-0 PASSES)*

Do **NOT** implement or train Phase-1 unless Phase-0 clears the kill-gate above.

If Phase-0 **PASSES**:
1. **Architecture Change (`tmp-train/mvd/uni_omr_v2.py`):**
   - Replace the post-stem horizontal `(1, 2)` spatial merge (which turns `p4` `/8 × /8` into effective `(8, 16)` tokens) with an **isotropic `(8, 8)` token grid** (or configurable `horiz_merge_stride: int = 1` vs legacy `2` in `UniOMRv2Config`), keeping `stage1..3` (`/8`) and `p2_unshuffle` lateral fusion untouched.
   - Keep `InkTokenRouterV2` active (`max_mem_tokens=4096` or `4608` during SFT, capped to preserve `< 55 MB` WebGPU INT8/FP16 export budget and `< 13.8 GB` 4080S VRAM).
   - Weight init: warm-start all matching conv/transformer weights from `iter25_s2 step_002000_ema.pt` (only the horizontal merge projection changes or becomes identity).
2. **Controlled A/B Training Run (`~15–18 CU`, Colab A100):**
   - `2,000`-step delta (`2k -> 4k`) on the exact `iter25` manifest & recipe (`iter25_s2 4k` as apples-to-apples baseline: `NS 54.18`, `HWM 41.01`, `S_expr_text 0.3176`).
   - Mandatory pre-launch 20-step perf gate (`optimize-training-perf/SKILL.md`): verify `GPU util >= 85%`, `data-wait <= 15%`, and measure exact inference latency + WebGPU memory penalty.
   - **5-Minute Checkpointing & HF Auto-Resume:** `--save-every-minutes 5.0`, rolling HF sync to `checkpoints/exp-a13-phase1-stride8/` every `10–15 min`.
3. **Phase-1 Promotion Gate (`step 4k` on full 261-page NorthStar v0.3 + 45-piece `suite31_hw`):**
   - **PROMOTE** only if `ΔS_expr_text >= +0.05` OR `ΔHWM >= +3.0` vs `iter25_s2 4k`, `NS >= 54.5`, `24/24 NC PASS`, and end-to-end inference latency regression `<= +20%`.
   - **DISCARD** if gains vanish under trained `(8, 8)` or inference/VRAM cost exceeds budget.
