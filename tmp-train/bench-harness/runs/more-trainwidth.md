# Canonical model-input width: 2480 vs 1024 (subtask: confirm + canonicalize)

Date: 2026-10-25. Scope: read-only audit of the converter consuming path +
`photo-degrade` sizing flags + `big10-train1024.md` evidence. No source edits;
this file is the only write.

## TL;DR

- **No 1024-pixel consumer exists in the repo today.** Every converter stage
  consumes native resolution (~1823-2317 px warehouse JPEGs, 2481 px clean
  renders). `1024` appears only as an opt-in `--train-width` flag (default
  off) and a help-text assertion ("standard detector input size").
- **Confirmed true width today: 2480-class (full res).** 1024 becomes
  canonical only for the *future* learned detector (`DETECTOR_DESIGN.md`,
  which itself names no input size).
- **The Nyquist caveat does NOT clear at 1024-native.** Grating period
  (4.13 px) stays Nyquist-resolvable (2.06x margin), but the staff *line*
  (0.41-0.54 px) is subpixel: contrast collapses before Otsu, and the gate
  run measures ~half the surviving line ink and ~1/3 the complete staves vs
  the downscale-after-degrade control. Mitigation required (recipe below).
- **Recommendation: canonicalize the control recipe** (full-res degrade,
  downscale to 1024 at pack/store time) as the 1024 training standard now;
  keep `--train-width` native-1024 opt-in for ablations. Storage win
  (~4x) without the fidelity loss; the 5.29x compute win stays on the table
  until inference is proven 1024-native end to end.

## 1. What width does the converter truly need? (file:line evidence)

### 1a. ingest-cleanup: native resolution, no downsample

- Load is full-frame: `converter/ingest-cleanup/src/main.rs:112-116`
  (`image::open` + EXIF orient + `to_luma8`, dims printed as-is).
- Gates run on the native grayscale (`:119-139` Laplacian variance, glare
  fractions). Deskew rotates the full-res buffer (`:160-168`); binarize
  writes native size (`:174-196`).
- The ONLY downscale is a throwaway deskew probe:
  `estimate_skew_angle` (`:447-459`) resamples a copy to max 400 px
  (`(400.0 / w.max(h)).min(1.0)`) purely for angle search; the correction
  applies to the full-res image. Internal, resolution-agnostic.
- Tuned gates (`--blur-threshold 6`, `--glare-threshold 0.12`, defaults at
  `:42`/`:47`) were calibrated on full-res warehouse photos
  (`converter/TRAINING_BIG500.md:112-115`, n=398, blur min 6.54).

### 1b. layout-staff: native resolution, absolute-px knobs

- `load_gray` (`converter/layout-staff/src/main.rs:173-177`) decodes at
  native size; `row_fill_profile` (`:221-234`) scores every native row.
- No resize/downsample anywhere in the file (only "same size as the input"
  probmap, `:520-522`). Knobs that assume full res:
  `--merge-px 3` (`:50-51`), fallback staff-space estimator
  (`:274-295`, `height/110 clamp(4,40)`), `--min-fill 0.10` (`:46-47`,
  a fraction so scale-invariant), `--system-gap-spaces 4.0` (`:54-55`,
  in staff spaces so scale-invariant).

### 1c. symbol-detect: native pixels, full-res-tuned defaults

- `converter/symbol-detect/src/main.rs:43` `--threshold 128`,
  `:50` `--min-area 16` (absolute px^2, tuned at full res per `:47-49`),
  `:54` `--staff-spacing 10.0` fallback (matches the 10 px full-res staff
  space, `TRAINING_BIG500.md:67-69`).

### 1d. Orchestrator configs: 2480x3508 is a placeholder reference, not a resize

- `converter/pipeline-orchestrator/src/main.rs:320-324`: `page_width`
  defaults 2480, `page_height` 3508; consumed only by fake-box derivation
  (`:610-614`, `:684-685`). All three shipped TOMLs pin 2480/3508:
  `config.example.toml:32-33`, `from-degraded10.toml:32-33`,
  `trained-big500.toml:34-35` (volumes = training means, not geometry).
  Documented as "Reference page size boxes are computed against"
  (`converter/pipeline-orchestrator/README.md:71`).
- The tuned gate flags behind `trained-big500.toml` are full-res values
  (`TRAINING_BIG500.md:98-102`: blur 6 / glare 0.12 / min-fill 0.10 /
  min-area 16 / staff-spacing 10.0).

### 1e. Where 1024 actually lives

- `data-gen/photo-degrade/src/main.rs:61-71`: `--train-width` (default 0 =
  off, legacy bit-identical). Help text asserts "Canonical training width
  is 1024 ... standard detector input size" (`:66-69`) — canonical by
  assertion; nothing consumes it by default.
- Sizing order (`:489-509`): cap to `--max-width` (default 2480, `:58`),
  then single Triangle resample to `--train-width`, one resample total.
- `DETECTOR_DESIGN.md` (the future-model doc) names **no** input size and
  sets acceptance gates in full-res units (`:47-53`: recall 9.6/page,
  CV 0.44, unknown 0.07).
- `tmp-train/bench-harness/runs/big10-train1024.md:16-26` already concluded
  this: "No exact model-input size exists in-repo ... Pinned 1024" as an
  assumption, with `train_width`/`rescale_k` recorded per params file.

### 1f. Warehouse ground truth (measured 2026-10-25, `System.Drawing`)

- `big500-degraded10/`: **25,490 JPGs, 12,672,950,710 B (~11.8 GiB)**,
  sampled widths 1823-2317 px (e.g. `ds0001-1_d0.jpg` 2280x3116,
  `ds0001-1_d4.jpg` 1823x2631) — the `[scale_min, 1.0]` capture downscale
  (default 0.5) already applies, so "the converter feeds ~2200 px photos".
- `big500-renders/`: 2,549 PNGs, 1,144,247,266 B (~1.07 GiB) at 2481x3507.
- Held-out `degraded10/`: 10 photos, same width class
  (`sample01-1_degraded.jpg` 2201x3068).
- NOTE: the "6.8 GB" figure in the task brief does not match the FS
  (12.67 GB JPEGs alone). Projections below re-derive from measured bytes;
  use 12.67 GB as the base, not 6.8 GB.

**Answer to Q1: 2480-class.** The true consumed width is full res
(2481 px masters, ~1823-2317 px degraded warehouse); 1024 is unattached
until a learned detector with a pinned input size lands.

## 2. What must change to make 1024 canonical

Two wirings are possible (see sec. 4 for why they differ). Changes listed
per wiring; nothing here is applied (read-only task).

### Wiring A (recommended): full-res degrade, downscale to 1024 at pack time

Training data matches what a 1024-input detector sees at inference
(detector downsamples the ingest binary; degrade physics all happen at
full res). Fidelity risk ~zero; keeps full degrade cost.

1. `data-gen/dataset-pack` (or the pack recipe): add the canonical
   downscale step (`big10-full-to1024/` control recipe in
   `big10-train1024.md:31-37` is the reference; bicubic/Lanczos-equivalent
   of that control, pinned + tested).
2. Record target width in manifest/SHA-256 set (pack owns the layout).
3. Docs: `converter/TRAINING_BIG500.md` sec. 8 + `DETECTOR_DESIGN.md`
   sec. 4 re-baseline acceptance gates at 1024 (recall/CV/unknown numbers
   there are full-res).
4. `converter/pipeline-orchestrator/{config.example,from-degraded10,
   trained-big500}.toml` + `src/main.rs:320-324` + `README.md:71`:
   `page_width/height` 2480/3508 -> 1024/~1448 (placeholder boxes only,
   but consistency matters once 1024 is canonical).
5. `AGENTS.md` photo-degrade row: document the canonical 1024-pack step
   next to `--max-width`.

### Wiring B (defer): native-1024 end to end (`--train-width 1024` default)

Only valid if deployment ALSO runs ingest at 1024 (downsample before
ingest, not at the detector). Unlocks the 5.29x. Requires all of:

1. `data-gen/photo-degrade/src/main.rs:70`: `--train-width` default
   `0 -> 1024` (or set it in every orchestrator/sample config; note
   `data-gen/pipeline-orchestrator` `[degrade]` has no width knob at all —
   `config.example.toml:42-51`, `samples10.toml:33-36` — placeholder stage
   never wired to photo-degrade flags).
2. Gate re-tunes valid ONLY at 1024 (do not reuse full-res values):
   - `layout-staff --merge-px 3 -> 1` (3 px = 0.73 staff spaces at 1024
     vs 0.30 at full res; merges adjacent lines — arithmetic, see sec. 3).
   - `symbol-detect --min-area 16 -> ~3` (area scales k^2 = 0.1705).
   - `symbol-detect --staff-spacing 10.0 -> ~4.1`.
   - `ingest-cleanup --blur-threshold 6`: MUST be re-swept at 1024
     (Laplacian variance is resolution-dependent; analytic scaling is
     unreliable) — rerun `tmp-train/retrain_ingest*.ps1` protocol at
     train res. Glare fractions are scale-invariant, no change.
   - `estimate_staff_space` fallback (`layout-staff/src/main.rs:281`):
     `height/110 clamp(4,40)` still fine at 1024 heights (~13), no change.
3. `TRAINING_BIG500.md` round-3 section + `DETECTOR_DESIGN.md` gates
   re-baselined (expect recall well below 9.6/page per sec. 3).
4. Frame 3 px safety floor: no change (binds <= 1500 px min-dim per
   `big10-train1024.md:99-101`; at 1024 it is ~0.7 staff spaces, strictly
   more conservative than full res).

## 3. Thin-staff-line wash margin re-derived at 1024

Constants: k = 1024/2480 = 0.4129 (recorded as `rescale_k`);
staff space 10 px -> **4.13 px**; staff line 1.0-1.3 px -> **0.41-0.54 px**
(`big10-train1024.md:102-107,146-153`).

- **Grating period: CLEARS.** 4.13 samples/period vs Nyquist 2 -> 2.06x
  margin for spacing estimation, *if* lines survive to the estimator.
- **Line feature: DOES NOT CLEAR (needs mitigation).** A 0.41-0.54 px
  line covers at most ~40-50% of one output pixel under the single
  Triangle resample (`main.rs:507-509`); peak darkening lands near gray
  ~150 on ~244 paper (`big10-train1024.md:102-107`), ink fade lifts toward
  ~180; subsequent bilinear warp + defocus + lighting spread it further,
  and Otsu can place the threshold above the washed peak -> dropout.
  Measured downstream (`big10-train1024.md:137-153`, tuned gates,
  same 10 pages): center-crop page-ink **1.9% native-train vs 3.7%
  control (full-degrade-then-downscale) vs 4.2% full** — native loses ~half
  the surviving line ink vs the control; complete staves/page
  **44.0 -> 14.2** (control 21.9), zero empty pages in all three.
  Notes/beams survive (thick elements); staves fade (thin elements).
- **Second, independent margin collapse (new):** `--merge-px 3` is 0.73
  staff spaces at 1024 (0.30 at full res). Adjacent-line merging inside
  `pick_lines` (`layout-staff/src/main.rs:240-269`) is now one jittered
  pixel away; this compounds the wash (fewer, merged lines -> underestimated
  counts, inflated spacing). Rescale to 1 under any 1024 canonicalization.
- **What clears without mitigation:** frame geometry (`cut <= quiet`
  algebraic at any size; 3 px floor more conservative at 1024), parity F1
  of every scale-correct knob (mean 0.983, min 0.963,
  `big10-train1024.md:113-131`), determinism/legacy contracts
  (`:89-96`).

**Verdict:** the caveat stands for native-1024. Wiring A (control recipe)
sidesteps it entirely — the control keeps ~2x more line ink by construction
(degrade physics at full res, downscale last). Wiring B ships only with the
sec. 2 re-tunes AND an accepted recall loss, or a line-preserving downscale
(max-pool-ish; untested, not in-repo).

## 4. Expected end-to-end effect

- **Compute (measured, `big10-train1024.md:41-70`): 4887 ms -> 924 ms =
  5.29x** full-pipeline wall on 10 pages (release, parallel; per-stage
  5-9x; JPEG encode alone 6.7x). Reduced preset 4.81x. Applies to the
  degrade share of a regen; render (MuseScore headless at 2481 px masters)
  and vary/pack are unchanged — masters MUST stay hi-res (engraving label
  source per `DETECTOR_DESIGN.md:25-30`). Unmeasured: `--train-width` on
  the GPU path (fused GPU 4.3 s vs CPU 5.4-5.5 s at full res per AGENTS.md;
  combined speedup unknown — do not stack the two figures).
- **Storage (re-derived from measured 12.67 GB, NOT the brief's 6.8 GB):**
  JPEG bytes scale ~linearly with pixels. Mean warehouse width ~2100 px.
  - Wiring A / B with `--scale-min 1.0`: (1024/2100)^2 = 0.238 ->
    **~3.0 GB (~4.2x)**.
  - Wiring B with default `--scale-min 0.5` (outputs 512-1024, mean 768):
    (768/2100)^2 = 0.134 -> **~1.7 GB (~7.5x)** — this is the brief's
    1.7 GB, i.e. it assumes the capture downscale still applies
    post-train. The brief's 6.8 GB base remains unexplained (FS says
    12.67 GB); panel should budget from 12.67 GB -> ~3.0/~1.7 GB.
  - Renders (~1.07 GB PNG masters) unchanged under both wirings.
- **Fidelity price of the 5.29x (Wiring B):** complete staves/page
  44.0 -> 14.2 at tuned gates; parity F1 holds for knobs but not for grid
  wash (sec. 3). Wiring A pays full compute, keeps 21.9 (control) and the
  storage win.

## 5. Risks / open items

1. `DETECTOR_DESIGN.md` pins no input size; until it does, "canonical 1024"
   is a degrade-flag default in search of a consumer. Pin the detector
   input size there first.
2. `data-gen/pipeline-orchestrator` `[degrade]` cannot express any width
   (placeholder stage); real regens shell out to `photo-degrade` directly.
   Canonicalization must land in `photo-degrade` defaults + pack recipe,
   not the datagen TOML.
3. Blur-gate re-sweep at 1024 is the only re-tune that cannot be derived
   analytically — schedule the n=398 protocol rerun before Wiring B.
4. Do not quote 5.29x x GPU-fusion as combined; unmeasured.
5. Base storage figures from 12.67 GB (measured), not 6.8 GB (unexplained).
