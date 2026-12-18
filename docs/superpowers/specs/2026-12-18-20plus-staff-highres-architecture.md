# Native `20–52` Staff High-Resolution OMR Architecture Specification

- **Date:** `2026-12-18`
- **Governing Docs:** [`goal.md`](../../../goal.md) (Locked Product Decision #6 & Goal 5 / Phase 4 Gate `1–52` staves) | [`AGENTS.md`](../../../AGENTS.md) | [`VARIANCE.md`](../../../VARIANCE.md) | [`2026-12-13-practical-edge-omr-library-design.md`](2026-12-13-practical-edge-omr-library-design.md) (Final v14)
- **Status:** **Locked Architecture Blueprint (Synthesized Across 10 Architects)**

---

## 1. Core Mandate & Zero Resolution-Excuse Rule

Full orchestral and concert-band conductor scores (**`20–52` staves**) are a first-class `[P0]` product target alongside `1–19` staff repertoire.

- **Input Resolution Is Model Capacity:** Input pixel acuity and visual-token bandwidth are part of model capacity—never an external ceiling and never an acceptable excuse for recognition collapse (e.g., crushing a 36-staff score to `3.0 px/sp` in a single pass).
- **Mandatory `effective_sp >= 10.0 px` Invariant:** Every page whose single-pass Gear-1 resize yields `< 10.0 px/sp`—including **`100%` of `20+`-staff pages**—MUST route through Gear 2 (`Thumb 512×512 || B4p/B4l` at `14.5 px/sp` target) so the final reading band fed to the encoder satisfies **`effective_sp >= 10.0 px`**.
- **Part-Count Uncapping:** `hwsim_max_parts` (and all synthetic/JIT orchestral renderers) MUST enforce `>= 24` parts with a **`52`-staff orchestral target** (`never cap max_parts < 24`).
- **Release Gate (`1–52` Staves):** `OMR-NorthStar v0.3` (`1–52` staves) **`NS >= 80`**, with **`20+`-staff sub-slice `NS >= 75`**, **`0%` staff truncation**, and **`effective_sp >= 10.0 px` on `100%` of `20+`-staff pages**.

---

## 2. Native-Acuity Adaptive Two-Gear Vision Engine (`0.00M` New Vision Params)

Building on [`tmp-train/mvd/staff_space_norm.py`](../../../tmp-train/mvd/staff_space_norm.py) and [`tmp-train/mvd/band_tiler.py`](../../../tmp-train/mvd/band_tiler.py), the vision frontend adapts per page without adding a single new vision parameter (`0.00M` new weights; existing zero-initialized `scale_id_emb` / `scale_id_coord_emb` distinguish `scale_id=0` global views from `scale_id=1` Gear-2 bands):

| Gear & Bucket | Trigger Condition | Static Canvas `(H × W)` | Target / Effective Acuity | Stage-1/2 Peak FP16 Buffer | Routed Ink Budget |
|---|---|---|---|---|---|
| **Gear 1 — `B1` Portrait** | `H >= W`, `<= 9` staves & `sp_at_B1 >= 9.5 px` (and `effective_sp >= 10.0 px` post-fit) | `1408 × 1024` | `>= 10.0 px/sp` (capped `16.0 px/sp`) | `44.00 MiB` (`S1`) | `k_cap = 3072` |
| **Gear 1 — `B2` Tall Portrait** | `H >= W`, `<= 9` staves & `sp_at_B2 >= 9.5 px` (and `effective_sp >= 10.0 px` post-fit) | `1664 × 1152` | `>= 10.0 px/sp` (capped `16.0 px/sp`) | `58.50 MiB` (`S1`) | `k_cap = 4096` |
| **Gear 1 — `B3` Landscape** | `W > H`, `<= 9` staves & `sp_at_B3 >= 9.5 px` (and `effective_sp >= 10.0 px` post-fit) | `1152 × 1664` | `>= 10.0 px/sp` (capped `16.0 px/sp`) | `58.50 MiB` (`S1`) | `k_cap = 4096` |
| **Gear 2 — `Thumb` + `B4p` Portrait Band** | `H >= W` AND (`> 9` staves OR single-pass `effective_sp < 10.0 px` / `sp_at_B2 < 9.5 px`) | `Thumb`: `512 × 512`<br>`B4p`: `896 × 2496` | **`14.5 px/sp`** (`effective_sp >= 10.0 px` guaranteed) | `Thumb`: `8.00 MiB`<br>`B4p`: **`68.25 MiB`** (`S1`) | `512` (`Thumb`) + `3072` (`B4p`) = `3584` (`<= 4096`) |
| **Gear 2 — `Thumb` + `B4l` Landscape Band** | `W > H` AND (`> 9` staves OR single-pass `effective_sp < 10.0 px` / `sp_at_B3 < 9.5 px`) | `Thumb`: `512 × 512`<br>`B4l`: `704 × 3072` | **`14.5 px/sp`** (`effective_sp >= 10.0 px` guaranteed) | `Thumb`: `8.00 MiB`<br>`B4l`: **`66.00 MiB`** (`S1`) | `512` (`Thumb`) + `3072` (`B4l`) = `3584` (`<= 4096`) |

### 2.1 Mode-A & Mode-B Band Planning and Cross-Band Stitching

1. **Inter-System Gutter Partitioning (`band_tiler.py`):**
   - Detect 5-line comb staff centers and partition the page into discrete systems `S_1 .. S_R` by splitting candidate inter-staff gaps where continuous left-edge barline/bracket ink is absent and `gap > 2.5 * sp_px` (with `1.65 * median_intra_sys_staff_pitch` fallback).
2. **Mode-A — Vertical Staff-Group Slicing (`20–52`st Single-System Orchestral):**
   - Triggered whenever `height(S_r) > H_b4` (e.g., `20–52`-staff conductor systems).
   - Slices `S_r` vertically into **`8–10` staves + `2` overlap staves** per `B4p`/`B4l` band at `14.5 px/sp`, clipped strictly at inter-system gutters.
   - **Cross-Band Consensus `X_bar` + `ca_xy_stats` Zipper:** Aligns measures across overlap staves via monotonic DP over `(overlap-staff measure duration/note LCS + per-barline ca_xy_stats E[x])`, establishes a consensus measure timeline `X_bar[1..M]`, deduplicates the `2` shared overlap staves (pruning discarded overlap-staff Layer-3 spans prior to `@i_global` remapping), re-merges bisected braced `<staff-def>`s under `<part>`, and zips `m_j: staff_1 <staff> ... <staff> staff_K bar`.
3. **Mode-B — Dense Multi-System Packing:**
   - Triggered for multi-system pages with `height(S_r) <= H_b4` that fail single-pass Gear-1 acuity (`< 10.0 px/sp`).
   - Packs **`1–2` whole systems per band** with `>= 1`-system overlap across consecutive bands, bounded by `ca_xy_stats` `[y_p10, y_p90]` per `<sys>` block (`stitch_mode_b_bands`), eliminating strophic/ostinato deletions.
4. **Safari, NPU, and Latency Compliance:**
   - Peak Stage-1/2 FP16 activation buffer stays **`<= 68.25 MiB`** (`< 72.0 MiB` iOS Safari single WebGPU buffer cap).
   - 100% compatible with opset-17 `FLOAT16`-internal static NPU graphs (`rank <= 4`, zero `TopK`/`Loop`, `npu_stem_router_{B1,B2,B3,Thumb,B4p,B4l}` + `npu_global_enc_{K512,K3072,K4096}` + `npu_decoder`).
   - Page latency scales **proportionally** with band count `M` (`Thumb` encoded once + `M` parallel/sequential `B4p`/`B4l` passes).

---

## 3. Long-Sequence Context (`12288`) & Lossless `beKern` Compression

High-staff-count bands and dense full-page conductor systems overflow `4096` decoder tokens when transcribed verbosely. Two orthogonal upgrades remove sequence truncation:

### 3.1 Context Extension (`4096 -> 12288`) with NTK RoPE Scaling
- Extend `UniOMRv2Config.max_dec_len` (`tmp-train/mvd/uni_omr_v2.py`) from **`4096` to `12288`**.
- Apply **NTK-aware RoPE base scaling** (`rope_base: 10000.0 -> 100000.0`) across the decoder 1D RoPE cache (`_CachedRoPE1D`) so long multi-staff measures and 30–52 staff conductor bands extrapolate smoothly without attention phase collapse.

### 3.2 Lossless `beKern` Compression (`bekern_canon.py` + `mscz-rs`)
Four deterministic, 100% lossless canonical compressions shrink token length on dense orchestral/ensemble scores before training and decoding:
1. **`mrep-N` Measure-Repeat Elision:** Emit canonical `mrep-1` / `mrep-2` / `mrep-4` repeat tokens rather than re-transcribing identical repeated bar contents when engraved as `%` / `//` repeats.
2. **`<brest> N` Consecutive Rest-Staff Run-Length Encoding:** Collapse contiguous runs of tacet/resting staves within a measure (common across `20–52`-staff orchestral scores where only a few choirs play per system) into a compact `<brest> N` run token rather than repeating full per-staff `bar-rest` boilerplate.
3. **Compact `<chord>` Representation:** Deduplicate shared stem/beam/duration attributes across simultaneous vertical chord noteheads.
4. **Page-Level Header Hoisting:** Emit invariant per-part clef/key/transposition/instrument declarations once at the page/opening-system boundary instead of repeating verbose boilerplate across every band or system.

**Measured Lossless Token Savings on Dense Scores:**
- **`lindaraja`:** **`5,330 -> 3,334` tokens (`-37.4%`)**
- **`tableaux`:** **`3,035 -> 1,616` tokens (`-46.8%`)**

*(Combined with `max_dec_len = 12288`, effective capacity increases by `~4.8×–5.6×` on dense orchestral pages with `0%` staff truncation.)*

---

## 4. Training Architecture, Memory Scaling & `20–52` Staff Data Pipeline

### 4.1 Crop-First Mode-A / Mode-B Co-Training on RTX 4080 SUPER (`<= 13.5 GiB`)
- **Native-Resolution Band Co-Training:** Co-train `UniOMR-144M` directly on native-acuity (`14.5 px/sp`) Mode-A (`8–10 + 2` staves) and Mode-B (`1–2` whole systems) `B4p/B4l` bands paired with `Thumb (512×512)` alongside Gear-1 full-page batches (`scale_id ∈ {0, 1}`).
- **Chunked Cross-Entropy (`--chunked-ce-tokens 512`):** Compute LM Cross-Entropy in `512`-token chunks so extending `max_dec_len` up to `12288` never materializes full `[B, T, V]` FP32 logit tensors—keeping Local RTX 4080 SUPER WDDM VRAM **`<= 13.5 GiB`** (paired with `--no-cudnn`, CUTLASS SDPA, and `--grad-checkpoint`).

### 4.2 January 2027+ Colab H100 High-Res Profile (`colab_h100_highres`)
- Unlocked `2027-01-01` (preserving `301.79 CU` untouched throughout Dec 2026):
  - Dedicated `iter_recipe.py` profile **`colab_h100_highres`** scaling single-canvas high-res ceiling to **`2048 px`** and **`8192`** visual-memory / sequence tokens (`max_mem_tokens = 8192`, `max_dec_len = 12288`, `NTK rope_base = 100000`), paired with Gear-2 `B4p/B4l` bands for ultra-dense `33–52`-staff orchestral scores.

### 4.3 `VerticalSpatialLayoutHead` (`n_bins = 128`, JEPA-Shielded `p3`)
- Lightweight auxiliary vertical spatial density head predicting `n_bins = 128` vertical staff, system, and inter-system gutter occupancy profiles from encoder `p3` features.
- **JEPA-Shielded Attachment:** Driven via gradient-isolated / detached projection from `p3` (`p3.detach()` or shielded adapter) so vertical staff/gutter localization sharpens Mode-A/B band planning and cross-band vertical registration without distorting JEPA semantic representations.

### 4.4 Native SFT Co-Trained `ProseLayoutHead`
- Move the 11-class + `orientation_deg ∈ {0, 90, 270}` `ProseLayoutHead` (`p3.detach()`) from post-hoc frozen-backbone training into **native SFT co-training** so it directly sees Gear-1 (`B1/B2/B3`) and Gear-2 (`B4p/B4l`) native-acuity crops (capturing rotated orchestral `part_label`s along `20–52`st left brackets, section headers, and bottom footnotes at `Recall@0.5 >= 0.96`).

### 4.5 `20–52` Staff Tier-1 Data Pipeline & `OP_MEASURE_REPEAT`
To satisfy `VARIANCE.md`'s split `20+`-staff `[P0]`/`[P1]` quotas (`T7_20_32st`: `20–32`st `>= 1.2%` `[P1]` / `>= 60p/15w` `[P0]`; `T8_33_52st`: `33–52`st `>= 0.8%` `[P1]` / `>= 30p/10w` `[P0]`; `>= 2.0%` combined; `mrep-* >= 3.5%`):
1. **Existing `20–36`st Commercial-Clean Pool:** **`944`** mined `20–36`-staff works from the Tier-1 commercial-clean catalog (`CC0`/`PDM-1.0`/`CC-BY-4.0`/`EU-POPC2-PD-Art14`), rendered across `jit_verovio`, `jit_lilypond`, `jit_musescore`, and `hw-score-sim` (`hwsim_max_parts >= 24`, uncapped up to `52`).
2. **`jit_orch_stacker.py` (`37–52`st Procedural Orchestral Stacker):** Composes valid, musically coherent `37–52`-staff conductor MusicXML/beKern pages (doubled woodwinds/brass, percussion battery, timpani, harp/celesta, optional chorus, divisi strings; cutaway/tacet `<brest>` choirs; transposing `<transpose>` headers) so `T8_33_52st` clears `>= 30p/10w` (`[P0]`) and `>= 0.8%` (`[P1]`) across both printed JIT and `hw-score-sim` + `doc-photo-degrade`.
3. **`OP_MEASURE_REPEAT` (`mrep-* >= 3.5%`):** Live JIT engraving/symbolic operator emitting `%` (`mrep-1`) and `//` (`mrep-2` / `mrep-4`) measure repeats with exact matching `mrep-1/2/4` GT across orchestral/band parts and lead sheets, raising corpus `mrep-*` floor from `1.5%` to **`>= 3.5%`**.

---

## 5. Four-Phase Execution Rollout

| Phase | Compute & Window | Core Engineering Scope | Exit / Verification Gate |
|---|---|---|---|
| **Phase 1 — Zero-Retrain Two-Gear + Codification & Gates** | CPU + Local 4080S (`0.00` Dec CU) | Codify Locked Decision #6 & `1–52`st gate (`goal.md`), `20+`-staff convention (`AGENTS.md`), `T7_20_32st`/`T8_33_52st`, `mrep >= 3.5%`, and `effective_sp >= 10.0 px` (`VARIANCE.md`); verify zero-retrain Gear-2 `Thumb || B4p/B4l` (`14.5 px/sp`) + Mode-A/B `band_tiler` routing on `20+`-staff pages. | Governance docs synced; `band_tiler` / `staff_space_norm` unit tests pass; `100%` of `20+`-staff eval pages route at `effective_sp >= 10.0 px` (`0` `3.0 px` single-pass fallbacks). |
| **Phase 2 — `iter38` Post-SFT `ProseLayoutHead` Refresh** | Local 4080S (`0.00` Dec CU) | Land `bar_kv_rewind.py:929` `_in_part_name_span` & `mscz-rs` TAB pitch fixes; run `iter38` post-SFT `ProseLayoutHead` refresh (`<= 13.5 GiB` VRAM) and evaluate `OMR-NorthStar v0.3`. | `ProseLayoutHead` `Recall@0.5 >= 0.96`, `< 2%` page-number confusion; `bar_kv_rewind` & `mscz-rs` test suites `100%` green. |
| **Phase 3 — `iter39` Crop-First Mode-A/B + `VerticalSpatialLayoutHead` + `52`-Part JIT + `mrep-*`** | Local 4080S (`0.00` Dec CU) | Train `iter39` on Local 4080S with crop-first Mode-A (`8–10 + 2`st) / Mode-B (`1–2` sys) co-training, `--chunked-ce-tokens 512`, `VerticalSpatialLayoutHead` (`n_bins=128`, JEPA-shielded `p3`), native SFT co-trained `ProseLayoutHead`, `944` `20–36`st works + `jit_orch_stacker.py` (`37–52`st) + `OP_MEASURE_REPEAT` (`mrep >= 3.5%`, `hwsim_max_parts >= 24..52`). | `audit_hw_variance.py --strict --v5-10d` `EXIT 0` (`T7_20_32st >= 60p/15w`, `T8_33_52st >= 30p/10w`, `mrep >= 3.5%`); Local 4080S VRAM `<= 13.5 GiB`; `0%` truncation on Mode-A `8–10 + 2`st bands. |
| **Phase 4 — Jan H100 `2048px`/`8192` + `beKern` Compression + WebGPU/NPU Gear-2 Export** | Colab H100 (`2027-01-01+`, `301.79 CU`) + Local 4080S | Launch `colab_h100_highres` (`2048 px`, `max_mem_tokens = 8192`, `max_dec_len = 12288`, `NTK rope_base = 100000`) with full lossless `beKern` compression (`mrep-N`, `<brest> N`, compact `<chord>`, page-level headers) + post-SFT RLVR; export unified `<= 90 MB` WebGPU INT4 (`<= 68.25 MiB` Safari buffer) & `<= 155 MB` opset-17 static INT8 NPU Gear-2 bundles. | **Phase 4 Gate:** `OMR-NorthStar v0.3` (`1–52`st) **`NS >= 80`**, **`20+`-staff sub-slice `NS >= 75`**, **`0%` staff truncation**, **`effective_sp >= 10.0 px` on `100%` of `20+`-staff pages**, `HWM Q >= 80`, `24/24` NC PASS. |
