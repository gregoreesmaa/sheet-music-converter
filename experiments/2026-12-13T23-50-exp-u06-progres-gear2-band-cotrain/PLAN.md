# Experiment Plan: `EXP-U06` — Progressive Resolution (`1024 -> 1280 -> 1536`) + `70/30` Gear-1/Gear-2 `B4p/B4l` Band Co-Training (`2026-12-13T23-50-exp-u06-progres-gear2-band-cotrain`)

- **Experiment ID:** `EXP-U06` (Idea 17 — staged as **`EXP-U06a`** in `iter31` on Local RTX 4080S + **`EXP-U06b`** in `iter32` / Jan 2027 Colab A100/H100)
- **Verdict:** **`GOAHEAD -> EXPERIMENT`** (Staged Split)
- **Date:** `2026-12-13`
- **Owner:** Idea 17 (`ProRes + Two-Gear B4p/B4l Band Co-Training`)
- **Calendar Compute Rule:** **`0.00` Colab CU in Dec 2026** — all December work runs on **Local RTX 4080 SUPER (`16 GB` WDDM, `$0 / 0 CU`)**; `EXP-U06b` full-scale `12k–18k` run can execute on Local 4080S (`iter32`) or burst on Jan 2027 Colab A100/H100.

---

## 1. Motivation & Empirical Failure Evidence (`iter30_s2_10k_ema`)

`iter30_s2_10k_ema` (`UniOMR-144M` / `v3_rebalanced_140m`, trained at fixed `--fullpage-max-dim 1280` with Gear-1 whole-page inputs only; `NS = 55.26`, `M_geom = 69.90`, `CFR_max = 25.0%`) confirmed that **Nyquist aliasing on dense multi-staff conductor & rehearsal scores** is the **#1 and #2 worst catastrophic failure mode** on `OMR-NorthStar v0.3`:

| Rank | Page ID | Domain | `iter30_s2_10k_ema` `Q` | `wFPP` | CF |
|---|---|---|---:|---:|---|
| **#1 worst** | `rwp-v03-rep-rehearsal-01-enigma-variations` | RWP | **`4.21`** | `862.0` | `True` |
| **#2 worst** | `cdr-v03-rep-cond-inst-change-01-tableaux-d-une-expositio` | CDR | **`5.44`** | `712.5` | `True` |
| **#5 worst** | `rwp-v03-rep-cond-inst-change-01-tableaux-d-une-expositio` | RWP | **`11.64`** | `789.5` | `True` |
| **CF** | `cdr-v03-rep-rehearsal-01-enigma-variations` | CDR | **`17.45`** | `756.5` | `True` |

At `fullpage_max_dim = 1280`, dense `16–26`-staff conductor pages compress to `~4.5–6.0 px/sp`, well below the `~9.5 px/sp` Nyquist floor for thin staff lines, accidentals, and beams.

---

## 2. Codebase Readiness Audit

1. **`tmp-train/mvd/uni_omr_v2.py` — Model Hooks ALREADY READY (Untrained in `iter30_s2`):**
   - `UniOMRv2Config.v3_rebalanced_140m()` already enables `use_scale_id_emb=True`, `max_mem_tokens=4096`, `aniso_patch_merger=True`, `p2_subpatch_pack=True` (`L931-942`).
   - `HybridAxialMergerEncoder` already allocates zero-init `scale_id_emb = nn.Embedding(2, 768)` and `scale_id_coord_emb = nn.Embedding(2, 128)` (`L2619-2625`) and wires `scale_id`, `y_range_norm`, and `content_hw_px` through `AspectNormalizedRoPE2D`, `_sinusoidal_pos2d`, `FourierCoordMLP`, and `UniOMRv2Net.encode()/forward()` (`L2755-2872, 5331-5418, 6666-6676`).
   - **Gap:** Because `train_uni_v2.py` never passes `scale_id=1` or `y_range_norm`, `scale_id_emb.weight[1]` and `scale_id_coord_emb.weight[1]` remain **strictly zero (untrained)** in `iter30_s2`.
2. **`tmp-train/mvd/train_uni_v2.py` — Progressive Resolution ALREADY WIRED; Gear-2 Band Co-Training NOT WIRED:**
   - `--prog-res-schedule` (`parse_prog_res_schedule` `L1268`, `resolve_prog_res_dim` `L1292`, live update of `fp_train_ds.fullpage_max_dim` & `fp_batch_sampler.base_dim` `L7814-7824`) is **100% implemented** and requires **zero code changes** to activate.
   - Per-row `close_prev_state_idx` masking (CE, MTP, CASS, `SysCountHead`, `SysYHead`, KD/KL-Lock stripping) is **already implemented** (`L2981-3486, 3820, 4121, 7465-7469`).
   - **Gap:** `train_uni_v2.py` has **0 references** to `band_tiler`, `scale_id`, or `y_range_norm`.
3. **`tmp-train/mvd/band_tiler.py` — Two-Mode Band Geometry & GT/`<prev_state>` Slicers ALREADY READY:**
   - `make_global_thumbnail(max_dim=512)`, `partition_systems_by_gutter`, `plan_two_mode_bands`, `slice_gt_for_band` (injects active `time-*`, handles bisected braced `<part><staff-def>`, remaps Layer-3 `@i_global -> @i_band`), `slice_prev_state_for_band` (`<staff>`-delimited slicing + active `time-*` broadcast), `stitch_mode_a_bands`, and `stitch_mode_b_bands` are all implemented and unit-tested (`L679-1578`).
   - **Gap:** Not yet hooked into `UniFullPageDataset` / `collate_uni_batch` or `eval_uni_northstar_infer.py`, and `plan_two_mode_bands` must be called with Spec §5.1.1 band heights (`max_band_h=896` for `B4p 896×2496` portrait, `max_band_h=704` for `B4l 704×3072` landscape) under uniform `s_gear2 = min(14.5 / sp_px, W_b4 / W)`.

---

## 3. Staged Split Decision (`iter31` vs `iter32` / Jan H100)

| Stage | Target Slot | Scope | Compute & Risk | Why Split? |
|---|---|---|---|---|
| **`EXP-U06a`: Progressive Resolution (`1024 -> 1280 -> 1536`, or `1280 -> 1536` late-WSD fine-tune)** | **`iter31` (Dec 2026, Local RTX 4080S, `0 CU`)** | Activate existing `--prog-res-schedule` (`0.0:1024,0.35:1280,0.75:1536` on full run, or `1280->1536` 2k–4k continuation from best `iter30_s2` checkpoint) + eval `eval_uni_northstar_infer.py --max-dim 1536` on dense pages (`sp_at_1280 < 9.5`). | **Zero training-code risk**; `iter30_s2` peaked at only `5.44 GiB` at `1280px`, leaving `>8 GiB` headroom for `1536px` (`~7.5–9.2 GiB <= 13.5 GiB`). | Fast controlled measurement of pure Gear-1 acuity gain (`+20%` linear / `1.44×` area) without stitcher confounds. |
| **`EXP-U06b`: `70/30` Gear-1/Gear-2 `B4p/B4l` Band Co-Training (`scale_id_emb[1]` + `y_range_norm` + `<prev_state>` slicing)** | **`iter32` (Local 4080S `12k` or Jan 2027 Colab A100/H100 `12k–18k`)** | Wire `band_tiler.py` (`B4p 896×2496`, `B4l 704×3072`, `Thumb 512×512`) into `UniFullPageDataset` / `train_uni_v2.py` (`--gear2-band-prob 0.30` on `>= 6`-staff / `sp_at_B2 < 9.5` pages) + wire Gear-2 Mode-A/Mode-B stitching into `eval_uni_northstar_infer.py`. | Medium engineering scope (`~250 LOC` + unit tests); `B4p`/`B4l` is `2.24 MP` (`~8.5–10.5 GiB` on 4080S with `--grad-checkpoint --no-cudnn --max-mem-tokens 4096`). | True `14.5 px/sp` Nyquist recovery for `16–30`-staff conductor scores (`tableaux`/`enigma`) where even `1536px` full-page only reaches `~6–7 px/sp`. |

---

## 4. Exact Implementation Scope

### 4.1 `EXP-U06a` (`iter31` — Immediate, Zero-Code-Delta)
1. **Training:** Launch `train_uni_v2.py` with `--preset v3_rebalanced_140m --no-cudnn --grad-checkpoint --max-mem-tokens 4096 --mixstyle-prob 0.0` and `--prog-res-schedule "0.0:1024,0.35:1280,0.75:1536"` (or `2k–4k` WSD continuation at `--fullpage-max-dim 1536` from `iter30_s2` peak EMA).
2. **Evaluation:** Run `OMR-NorthStar v0.3` (`261p`, `24/24` NC, `--no-strict-validate`) comparing `--max-dim 1280` vs `--max-dim 1536` (and adaptive `1280` for `sp_at_1280 >= 9.5`, `1536` for `sp_at_1280 < 9.5`).

### 4.2 `EXP-U06b` (`iter32` / Jan 2027 H100 — `70/30` Gear-1/Gear-2 `B4p/B4l` Co-Training)
1. **Dataset & Collator (`tmp-train/mvd/uni_omr.py` + `tmp-train/mvd/train_uni_v2.py`):**
   - Add CLI flags: `--gear2-band-prob 0.30`, `--gear2-min-staves 6`, `--gear2-sp-target 14.5`, `--gear2-b4p-hw 896,2496`, `--gear2-b4l-hw 704,3072`, `--gear2-include-thumb` (optional `Thumb 512×512` `k_cap=512` concat with `Band_m` `k_cap=3072` -> `K_total <= 3584`).
   - On `30%` of eligible dense full-page samples (or pages where `sp_at_B2 < 9.5` / `sp_at_B3 < 9.5`), run `staff_space_norm` + `band_tiler.plan_two_mode_bands(img, staff_centers, sp_px, max_band_h=H_b4)`, sample one `TwoModeBandSpec`, crop & uniformly scale by `s_gear2 = min(14.5 / sp_px, W_b4 / W)` anchored at `(0, 0)` with `#ffffff` right/bottom padding (`<= 2.24 MP`), and emit:
     - Sliced target via `band_tiler.slice_gt_for_band(full_bekern, band_spec)`
     - Sliced `<prev_state>` via `band_tiler.slice_prev_state_for_band(prev_state, band_spec.staff_start, band_spec.staff_end)` (when carryover active; preserving per-row `close_prev_state_idx`)
     - Metadata tensors: `scale_id = 1`, `y_range_norm = [band_spec.y0_norm, band_spec.y1_norm]`, `content_hw_px = [h_content_px, w_content_px]`.
   - On the `70%` Gear-1 samples, emit `scale_id = 0`, `y_range_norm = [0.0, 1.0]`, `content_hw_px = [h_content_px, w_content_px]`.
   - Keep `bs=1, ga=8` (or homogeneous `scale_id` micro-batches) so Gear-1 and Gear-2 shapes never trigger cross-bucket padding waste.
2. **Training Loop Wiring (`tmp-train/mvd/train_uni_v2.py`):**
   - Forward `scale_id`, `y_range_norm`, and `content_hw_px` from `batch_dict` into `model(...)` (`UniOMRv2Net.forward`).
   - **KD Gate:** Skip online `iter29_s2` BF16 teacher KD whenever `scale_id == 1` (teacher has no `scale_id_emb` and was never trained on `B4p/B4l` band crops); keep Step-0 `144M` `--pseudo-rkl-ref-ckpt` KL-Lock active on both gears (passing `scale_id` + `y_range_norm` + `content_hw_px`).
   - **Aux Head Alignment:** Pass `content_hw_px` + `y_range_norm` into `build_sys_y_targets` so `SysYHead` targets align to `y_page` and `SysCountHead` targets match `N_sys_in_band_m`.
   - **Unit Tests (CPU, before GPU launch):** Verify (i) `scale_id_emb.weight[1]` and `scale_id_coord_emb.weight[1]` receive non-zero gradients on `scale_id=1` batches and zero gradients on `scale_id=0` batches, (ii) `slice_gt_for_band` + `slice_prev_state_for_band` round-trip `100%` part/bar/`@i` conservation on synthetic 24-staff & 2×12-staff conductor scores, and (iii) `content_hw_px` border-mask parity.
3. **Inference Wiring (`tmp-train/mvd/eval_uni_northstar_infer.py`):**
   - Add `--two-gear-band` trigger strictly following Spec §5.1.1 (`conf >= 0.25 and sp_px > 0 and sp_at_B2 < 9.5` for portrait `B4p`, `sp_at_B3 < 9.5` for landscape `B4l`), invoking `plan_two_mode_bands` + `scale_id=1` + `y_range_norm` + `stitch_mode_a_bands` / `stitch_mode_b_bands`. Standard `<= 6`-staff and NC pages stay 100% Gear-1 single-pass (`0/24` NC false splits).

---

## 5. Mandatory 20-Step Pre-Launch Perf & VRAM Gate (Local RTX 4080 SUPER)

Activate `.agents/skills/optimize-training-perf/SKILL.md` before launching either stage. Must pass ALL thresholds on `bs=1, ga=8, --no-cudnn --grad-checkpoint --max-mem-tokens 4096`:

| Gate Metric | `EXP-U06a` (`1536px` worst-case) | `EXP-U06b` (`B4p 896×2496` / `B4l 704×3072` `2.24 MP`) | Hard Threshold |
|---|---|---|---|
| **Peak CUDA VRAM (Windows WDDM)** | Measure at `1536×1088` & `1088×1536` (`~7.5–9.2 GiB` est.) | Measure at `896×2496` (`B4p`) & `704×3072` (`B4l`) (`~8.5–10.5 GiB` est.) | **`<= 13.5 GiB`** (hard WDDM cap; never swap to host RAM) |
| **Data-Load Wait %** | `20` steps (`num_workers=0`, `AsyncThreadPrefetcher`) | `20` steps including live `plan_two_mode_bands` + `slice_gt_for_band` | **`<= 15.0%`** (if `> 15%`, pre-cache band plans in JSONL metadata) |
| **Step Time / GPU Util** | Record `s/step` vs `iter30_s2` `2.323 s/step` | Record `s/step` for `70/30` mix (`<= 3.8 s/step` target) | **`GPU util >= 85%`** |
| **Numerical & Gradient Parity** | `0` `nonfinite_skips`, finite `max_grad_norm` | `0` `nonfinite_skips`, non-zero `scale_id_emb[1].grad` | **`nonfinite_skips == 0`** |

*(Fallback if `EXP-U06b` `B4p/B4l` + `Thumb` exceeds `13.5 GiB` on 4080S: cap `Band_m` `k_cap = 2560` during 4080S training or train `Band_m` standalone on 4080S and enable full `Thumb+Band` concat on Jan 2027 Colab A100/H100 `40/80 GB`.)*

---

## 6. Pass / Fail Evaluation Targets (`OMR-NorthStar v0.3` ONLY — `261p`, `24/24` NC)

### Baseline Reference (`iter30_s2_10k_ema` @ `1280px`, Gear-1 only)
- Global: `NS = 55.26`, `M_geom = 69.90`, `CDR = 78.69 (15.79% CFR)`, `RWP = 79.02 (16.46% CFR)`, `ALS = 89.49 (4.65% CFR)`, `HWM = 42.90 (25.00% CFR)`
- Target dense conductor/rehearsal pages (4/4 currently `[CF]`):
  - `rwp-v03-rep-rehearsal-01-enigma-variations`: `Q = 4.21` (`wFPP = 862.0`, CF)
  - `cdr-v03-rep-cond-inst-change-01-tableaux-d-une-expositio`: `Q = 5.44` (`wFPP = 712.5`, CF)
  - `rwp-v03-rep-cond-inst-change-01-tableaux-d-une-expositio`: `Q = 11.64` (`wFPP = 789.5`, CF)
  - `cdr-v03-rep-rehearsal-01-enigma-variations`: `Q = 17.45` (`wFPP = 756.5`, CF)

### Promotion Gates

| Metric | `EXP-U06a` (`iter31` `1280->1536` ProRes) PASS | `EXP-U06b` (`iter32` `70/30` `B4p/B4l` Co-Train) PASS | HARD FAIL / DISCARD Trigger |
|---|---|---|---|
| **`enigma` (RWP + CDR mean `Q`)** | `>= 25.0` (vs `10.83` base, `+14+ Q`), RWP `Q >= 18.0` | **`>= 55.0`** (vs `10.83` base), **0/2 CF** (`wFPP < 250`) | `< +5.0 Q` gain on `enigma` mean |
| **`tableaux` (CDR + RWP mean `Q`)** | `>= 25.0` (vs `8.54` base, `+16+ Q`), CDR `Q >= 18.0` | **`>= 55.0`** (vs `8.54` base), **0/2 CF** (`wFPP < 250`) | `< +5.0 Q` gain on `tableaux` mean |
| **Overall `OMR-NorthStar v0.3` `NS`** | `>= +1.5 NS` over matched `1280px` control (and `>= 62.5` if stacked on `iter31` champion) | **`>= +3.0 NS`** over Gear-1-only control; `CDR CFR <= 10%`, `RWP CFR <= 10%` | Net `NS` regression or `M_geom` drop `> 0.5` |
| **Standard Gear-1 (`ALS` / `HWM`) Non-Regression** | `ALS >= 89.0`, `HWM Q` non-regressing (`>= -0.5`) | `ALS >= 89.5`, `HWM Q >= +0.5`, **0** Gear-2 false triggers on `<= 6`-staff pages | `ALS` drop `> 0.5` or `HWM CFR` regression `> 0 pp` |
| **Negative Control Gate** | **`24/24` NC PASS (`0.0% NMHR`)** | **`24/24` NC PASS (`0.0% NMHR`, `0/24` false band splits)** | Any NC failure (`< 24/24`) |
| **Hardware / Safari Parity** | `<= 13.5 GiB` 4080S train VRAM | `<= 13.5 GiB` 4080S train VRAM; `B4p/B4l` WebGPU single-buffer `<= 72.0 MiB` | Exceeds WDDM `13.5 GiB` or Safari `72.0 MiB` |
