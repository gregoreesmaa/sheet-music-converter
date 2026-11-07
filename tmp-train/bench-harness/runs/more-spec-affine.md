# Spec: fused rotate+downscale affine GPU pass (`--gpu` path)

Date: 2026-10-25. Type: implementation-ready spec for the top-ranked swap
(~700 ms / 10 full pages): fuse rotation (stage 3a) and capture downscale
(6b) into ONE single-sample affine GPU pass. Builds on prior art in-repo:
`runs/algo-rotation-downscale.md` (proposals A–D, CPU-side math) and
`runs/online-rotation-downscale.md` (§3, GPU single-pass proposal).

Scope: **`--gpu` path only. The CPU pipeline is untouched** (no golden-SHA
churn on the default path). A CPU mirror exists only as a test reference
(§6). No new CLI flag: the fused pass is intrinsic to `--gpu` (params gain
one additive bool, §6).

Read-only pre-work; all line refs vs current
`data-gen/photo-degrade/src/main.rs` (2693 lines),
`data-gen/photo-degrade/src/gpu_backend.rs`,
`data-gen/degrade-gpu/src/gpu.rs` + `chain.rs`.

## 1. What the pipeline does today

Order and draw sites (shared per-file ChaCha stream — order is the contract):

| # | Stage | Pixel work | RNG draws | Dims |
|---|---|---|---|---|
| 3 | perspective warp | CPU loop / chain1 `c-persp` | 8 corner draws | same |
| 3a-frame | photo framing (CPU only, both backends) | inset/crop | several | changes |
| 3a | **rotation** ±10° | eager: CPU loop (`main.rs:904-937`) / `g.resample` + `rotation_frame` (`main.rs:898-903`, `gpu_backend.rs:297-317`) | **1** (`rotation_deg`, `:896`) | expands → `(w2,h2)` |
| 3b…5c | artifacts, lens, blur, light, CA, capture, noise | CPU loops / chain2 (`c-blur/light/ca/noise`) | many | same (at rotated dims) |
| 6b | **downscale** `sx,sy ∈ [scale_min·0.97, 1]` | CPU-only Triangle `imageops::resize` + u8 round-trip (`main.rs:1459-1467`), **even under `--gpu`** (`gpu_backend.rs:14-15`) | **3** (`base_scale`, x-var, y-var, `:1456-1458`) | truncates → `(nw,nh)` |
| 7 | JPEG round-trip | | 1 (quality) | same |

Key formulas to preserve exactly:

- Rotation canvas: `w2 = ceil(w·cos + h·sin)`, `h2 = ceil(w·sin + h·cos)`
  (`:906-910`, mirrored by `rotation_frame`, `chain::rotation_dims`).
- Rotation inverse (dst→src, row-major 3×3, `ww = 1`), positive = clockwise
  in image coords: `sx = cx0 + dx·cst + dy·snt`, `sy = cy0 − dx·snt + dy·cst`
  (`:913-922`); GPU form in `rotation_frame` (`gpu_backend.rs:305-314`).
- Skip gates: rotation skipped if `|deg| ≤ 0.05` (`:897`); downscale skipped
  if `sx ≥ 1 && sy ≥ 1`, dims truncate via `as u32` (`:1459-1461`).
- Downscale knob: `base = scale_min + u·(1−scale_min)`,
  `sx = clamp(base·(1±0.025), scale_min·0.97, 1.0)` (same `sy`) (`:1456-1458`).
- Fills: rotation OOB (canvas) → DESK `[25,25,30]` (`:911,923-927`);
  GPU resample tap OOB → `fill` uniform (desk for rotation, paper for warp).
  Note the edge nuance: the CPU rotation loop bounds-checks the *canvas*
  (→DESK) but its inner `sample_bilinear` blends toward PAPER
  `[246,243,236]` for taps past the *source* edge (`:1941-1961`, BG const).
  The GPU rotation path instead returns DESK for every OOB tap. The fused
  kernel follows the GPU behavior (§4) — edge pixels (one bilinear radius
  around the source border) differ from CPU-legacy by design, exactly as
  today's GPU rotation already does.

## 2. Design decision: deferred rotation + terminal single-sample affine

Rotation (3a) and downscale (6b) are NOT adjacent: stages 3b…6 sit between
them, so no single pass can span them without moving pixel work. Two
possible directions:

- (a) Advance downscale to 3a: every later stage would run at reduced res.
  Absolute-pixel sigmas that scale with `rescale_k` (blur/tilt/noise,
  `:1244-1245,1375`) would become relatively stronger; fraction-of-dim
  knobs stay proportional but absolute ones (`coffee r = min_dim·frac`,
  tear mouth/depth, motion radius) change meaning. Rejected: changes the
  strength calibration of six stages.
- (b) **Defer rotation pixel work to 6b (chosen):** at 3a, sample
  `rotation_deg` exactly as today and compute the analytic frame
  (`w2,h2`, `R⁻¹` rows), but do NOT resample and do NOT touch `w,h`.
  Stages 3b…6 run on the unrotated buffer at unrotated dims; at 6b, after
  the three scale draws (same site, same order), run ONE affine dispatch
  reading the pre-rotation buffer and writing `(nw,nh)` directly.

No RNG draw moves: `rotation_deg` is still drawn at 3a, the three scale
draws still at 6b, everything between untouched → the ChaCha stream
position is bit-identical to today, downstream (JPEG quality) draws
included. Only pixel-work placement changes.

Consequences of (b), all bounded and wash-neutral (each is a ≤10° rotation
of a photometric/low-frequency effect field, or a dims-ratio rescale —
see §7 for the gates that prove it):

1. **Rotation-variant effects rotate with the page** instead of staying
   fixed in the camera frame: shadow-gradient direction (`:1305-1322`),
   motion-blur direction (capture stage), glare-center position, tilt-band
   orientation. Max deviation 10°. Distribution-equivalent; Otsu-robust.
2. **Rotation-invariant stages are semantically unchanged:** grain, noise
   (per-pixel); CA (radial about the frame center — commutes with
   center-rotation); lens distortion (radial — commutes); isotropic blur
   (commutes; only the tilt branch does not, and only by ≤10°).
3. **Dims-derived knob VALUES shift by the canvas ratio** (≤1.18× at train
   res, ≤1.36× worst case at 10°): any knob computed from `wf/hf/min_dim`
   at stages 3b…6 (`glare_radius = min·frac`, coffee `r`, tear
   mouth/depth, blur-adjacent absolute radii — NOT `rescale_k`-scaled
   sigmas or fraction-of-h knobs like `focus_y/focus_h`, which are
   unaffected). Same draws, slightly different values; all recorded in
   params as today. `rotation_deg`, `scale_x/scale_y`, final `width/height`
   are unaffected (dims formula needs no pixels, per algo-doc §3).
4. **Desk-fill triangles appear AFTER intermediates** instead of before:
   blur/lighting/noise no longer touch the exposed desk corners (they stay
   exact `[25,25,30]`). Corners only — the center-crop wash probe is
   unaffected; the full-frame Otsu probe (§7.5) covers the dark-tail shift.

## 3. Exact composed-matrix math

Pipeline order is rotate-then-downscale: `dst = S(R(src))`, so the inverse
map the kernel evaluates is `M⁻¹ = R⁻¹ · S⁻¹` (order preserved — S first
inversely). With `S⁻¹ = diag(1/sx, 1/sy)`:

```text
For output pixel (x, y) in [0, nw) × [0, nh):
  xr = x / sx,  yr = y / sy            # position on the virtual rotated canvas
  if xr ∉ [0, w2) or yr ∉ [0, h2):  emit DESK
  else:
    sx_ = cst*xr + snt*yr + tx         # R⁻¹ rows, exactly rotation_frame's
    sy_ = -snt*xr + cst*yr + ty        #   tx = cx0 − cx1·cst − cy1·snt
    emit bilinear(src, sx_, sy_)       #   ty = cy0 + cx1·snt − cy1·cst
                                       #   OOB taps → DESK (GPU convention)
```

where `(w2,h2)` is the ceil-expanded canvas, `(cx0,cy0)`/`(cx1,cy1)` the
pre/post centers, `(cst,snt)` cos/sin of `rotation_deg`, and:

```text
nw = trunc(w2·sx),  nh = trunc(h2·sy)   # `as u32` truncation, matching :1460-1461
```

Representation decision: keep the **R⁻¹ rows separate** and carry
`(w2, h2, sx_inv = 1/sx, sy_inv = 1/sy)` as metadata, rather than folding
`1/sx,1/sy` into the matrix rows. Rationale: the rotated-canvas bounds
check needs `xr,yr` anyway (folding does not remove it — `nw = trunc(w2·sx)`
means `w2/nw ≠ sx` exactly, so `xr` cannot be recovered from `x,nw,w2`
alone), and the explicit form evaluates the identical expression tree as
`rotation_frame` + one divide, minimizing transcription risk. Cost: 2 extra
mults/px — negligible against 4 bilinear taps × 3 channels.

Gates (unchanged, evaluated in this order at 6b):
`rot_active = |deg| > 0.05 && w,h > 4`; `ds_active = sx < 1 || sy < 1`.
Neither → no-op (buffer untouched, dims unchanged). Only-rot →
rotation-only dispatch through the SAME kernel with `sx=sy=1`
(`nw,nh == w2,h2`); only-scale → plain bilinear scale (no desk logic needed
but harmless: canvas == source so the bounds check never fires — still
route through the same kernel to keep one code path).

Worked example (train res, `w,h = 1024,1447`, `deg = 5`, `sx = sy = 0.75`):
`sn,cs = 0.0872,0.9962` → `w2 = ceil(1020.1+126.1) = 1147`,
`h2 = ceil(89.3+1441.5) = 1531`; `nw = trunc(1147·0.75) = 860`,
`nh = trunc(1531·0.75) = 1148`. Fused writes 860×1148 ≈ 0.99M px with one
bilinear each; today writes 1147×1531 ≈ 1.76M rotation px + 0.99M Triangle
px (two-pass separable ≈ 2× taps each) + the u8 round-trip passes.
Arithmetic matches algo-doc §3 (~3.6× fewer tap-ops); the GPU bonus on top
is deleting the rotation round-trip (1.76M×3×4 B ≈ 21 MB each way) and the
CPU Triangle passes entirely.

## 4. WGSL kernel sketch

New `AFFINE_SHADER` in `data-gen/degrade-gpu/src/gpu.rs` (mirrored verbatim
in `chain.rs` per the verbatim-copy convention, §5). Same bindings as
`RESAMPLE_SHADER` (`gpu.rs:14-53`): storage src/dst, `Dims` uniform,
16-float params uniform (the 16-float/64 B uniform shape is load-bearing —
an 8-float buffer fails bind-group validation, per AGENTS.md). Reuses the
`Dims { src_w, src_h, dst_w, dst_h }` struct unchanged: `src` = pre-rotation
`(w,h)`, `dst` = `(nw,nh)`.

```wgsl
struct Dims { src_w : u32, src_h : u32, dst_w : u32, dst_h : u32 }
// r0/r1 = R^-1 rows (rotation_frame convention); meta = (w2, h2, sx_inv, sy_inv)
struct Aff { r0 : vec4<f32>, r1 : vec4<f32>, meta : vec4<f32>, fill : vec4<f32> }

@group(0) @binding(0) var<storage, read> src : array<f32>;
@group(0) @binding(1) var<storage, read_write> dst : array<f32>;
@group(0) @binding(2) var<uniform> dims : Dims;
@group(0) @binding(3) var<uniform> prm : Aff;

fn tap(ix : i32, iy : i32) -> vec3<f32> {
    if (ix < 0 || iy < 0 || ix >= i32(dims.src_w) || iy >= i32(dims.src_h)) {
        return vec3<f32>(prm.fill[0], prm.fill[1], prm.fill[2]);  // DESK
    }
    let i = (u32(iy) * dims.src_w + u32(ix)) * 3u;
    return vec3<f32>(src[i], src[i + 1u], src[i + 2u]);
}

@compute @workgroup_size(16, 16)   // matches every existing kernel
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= dims.dst_w || y >= dims.dst_h) { return; }
    let xr = f32(x) * prm.meta.z;   // x / sx
    let yr = f32(y) * prm.meta.w;   // y / sy
    var out : vec3<f32>;
    if (xr < 0.0 || yr < 0.0 || xr >= prm.meta.x || yr >= prm.meta.y) {
        out = vec3<f32>(prm.fill[0], prm.fill[1], prm.fill[2]);  // virtual-canvas OOB
    } else {
        let sx_ = prm.r0.x * xr + prm.r0.y * yr + prm.r0.z;
        let sy_ = prm.r1.x * xr + prm.r1.y * yr + prm.r1.z;
        let x0 = i32(floor(sx_));
        let y0 = i32(floor(sy_));
        let tx = sx_ - f32(x0);
        let ty = sy_ - f32(y0);
        let top = tap(x0, y0) * (1.0 - tx) + tap(x0 + 1, y0) * tx;
        let bot = tap(x0, y0 + 1) * (1.0 - tx) + tap(x0 + 1, y0 + 1) * tx;
        out = top * (1.0 - ty) + bot * ty;
    }
    let i = (y * dims.dst_w + x) * 3u;
    dst[i] = out.x;
    dst[i + 1u] = out.y;
    dst[i + 2u] = out.z;
}
```

Design notes (each is a deliberate compatibility choice):

- **Sampler: manual bilinear taps, NOT a texture sampler.** Same as every
  existing kernel — keeps filtering exactly specified and deterministic
  (no sampler LOD/precision variance across adapters).
- **Workgroup 16×16, dispatch `div_ceil(16)`** — identical to all current
  kernels (`chain_full` `:808`, `RESAMPLE_SHADER` `:31`).
- **Fill = DESK `[25,25,30]`** for both OOB levels (virtual canvas + source
  taps), matching the GPU rotation path (`chain_full` `:855-860`).
- **Dims handling:** `dims` carries pre-rotation src + `(nw,nh)` dst; the
  *virtual* canvas `(w2,h2)` lives in `prm.meta` because no buffer ever has
  that shape (it is never materialized — that is the point).
- Host-side packing (`[f32; 16]`, mirroring `resample_prm`, `chain.rs:629`):
  `[cst, snt, tx, 0, -snt, cst, ty, 0, w2, h2, sx_inv, sy_inv, 25, 25, 30, 0]`
  with `sx_inv = 1/sx` in f32. `w2,h2` passed as `as f32` (exact below 2²⁴).
- No `ww` divide: the map is affine (`row2 = [0,0,1]`), so the perspective
  divide is skipped by construction — state this in a comment so a future
  reader does not "fix" it back in.

## 5. Chain plumbing (`gpu.rs::chain_full`, `chain.rs`, `main.rs`)

`chain_full` already supports a dims-changing stage (rotation `(w,h)→(w2,h2)`,
`:751-754,853-865`) and runs blur/light/ca/noise at the post dims. The fused
design needs the opposite: everything stays at `(w,h)` and ONE terminal
affine dispatch writes `(nw,nh)`. Minimal diff:

1. `ChainConfig` += `scale_x: f32, scale_y: f32` (the 6b draws, stored, not
   sampled in the config) and `run_rotscale: bool`. `rot_deg`/`run_rot` stay
   for the pre-framing segment API but the pipeline never sets `run_rot`
   again (with `run_rot=false`, `w2,h2 == w,h` already, `:751-754`, so
   stages 5–8 need no dims edits). Keep the `c-rot` slot + `rotation_inv`
   for unit tests; mark pipeline-retired in a comment.
2. New terminal stage in `chain_full` (after noise, same `dispatch` closure
   pattern): dims `[w, h, nw, nh]` where
   `(nw,nh) = rot_scale_out_dims(rot_deg, w, h, scale_x, scale_y)` computed
   on host (pure fn, §3; unit-tested); prm packed per §4; fill DESK.
   Resident sizing today is `max(w·h, w2·h2)·3`; with no eager rotation this
   becomes `max(w·h, nw·nh)·3` (note `nw·nh` CAN exceed `w·h`: 10°
   expansion 1.36× vs `sx·sy ≥ ~0.9` typical — size for the max, one-line
   change at `:756` and the `ResidentChain` mirror).
3. `chain.rs`: mirror `AFFINE_SHADER` verbatim + `rotscale_prm` packer +
   terminal dispatch in `ResidentChain::run`; extend the triple-proof test
   (`shared_chain_bit_exact_vs_separate_calls` pattern) to cover the new
   stage — here "bit-exact" means chain-vs-own-device-executor agreement
   (same kernels, same order), NOT vs legacy sequential (§7.1 explains why
   that stronger claim is unachievable — this corrects online-doc §3's
   "do the former": two-stage bilinear has up-to-16-px support while
   single-sample has 4-px support, so no single-tap kernel can be bit-exact
   vs rotate-then-bilinear-scale; the fused output is instead validated by
   the tolerance + Otsu + converter gates of §7).
4. `main.rs` GPU path:
   - 3a: replace the eager `g.resample` (`:898-903`) with frame computation
     only: `(w2, h2, r-rows) = composed frame` via a new
     `gpu_backend::rotscale_frame(rotation_deg, w, h, /* scales unknown yet */
     )` split — scales are NOT yet drawn at 3a, so stash `(rotation_deg,
     rot_active)` in locals; `w,h,buf` untouched.
   - chain2 `post_cfg` (`:1386-1431`): unchanged dims flow (runs at `(w,h)`).
   - 6b: after the three scale draws (`:1456-1458`), compute `(nw,nh)`; if
     `rot_active || ds_active`, run the terminal affine as part of chain2's
     submit — i.e. move the 6b dispatch INTO `g.chain` by passing
     `rot_deg/scale_x/scale_y/run_rotscale` in `post_cfg` (preferred: keeps
     ONE submit — chain2's download becomes `(nw,nh)` directly, zero extra
     round-trips), else keep the existing CPU Triangle 6b for the
     `gpu.is_none()` path only. Clamp `buf` + set `w,h = nw,nh` after.
   - Delete the now-dead eager-rotation branch; keep `rotation_frame` (tests
     + CPU? CPU keeps its loop — `rotation_frame` stays as the tested
     reference for the R⁻¹ rows).

## 6. CPU-mirror plan and params recording

**No CPU pipeline change.** The CPU path keeps sequential rotation +
Triangle downscale bit-for-bit (no golden churn, no re-baseline on the
default path). The "CPU mirror" is a TEST-ONLY reference: a pure function
in `gpu_backend.rs` tests (or a `#[cfg(test)]` helper in `main.rs`) that
evaluates §3's math in f32 with the identical expression tree as the WGSL
(explicit `xr = x*sx_inv`, then `r0x*xr + r0y*yr + r0z`, DESK fill on both
OOB levels, same tap blend order as `sample_bilinear`). Purpose: §7.3
parity probe. It must NOT share code with the production CPU loop (which
uses paper-BG inner taps) — the mirror models the GPU kernel, and any
"make the mirror match legacy" drift defeats its purpose.

Params recording (all additive; downstream readers — dataset-pack keys by
stem — are unaffected):

- `rotation_deg`, `scale_x`, `scale_y`, final `width/height`: values and
  draw order UNCHANGED (same draws; dims formula needs no pixels).
- dims-derived knobs (§2.3): values shift by the canvas ratio; keys and
  draw order unchanged. Enumerate exactly with a same-seed CPU-vs-GPU
  params-diff test (§7.4) rather than hand-maintaining the list.
- `backend` stays `"gpu"` (existing field, `:516,1498`).
- ADD `rot_scale_fused: true` (bool) on the fused path so benches and
  dataset manifests can separate fused vs legacy-GPU runs. Default
  `false`; CPU path always `false`.

## 7. Test plan

### 7.1 Dropped claim (read before implementing tests)

Do NOT test fused-vs-sequential `max-abs-diff == 0`. It cannot pass — not
from implementation sloppiness but mathematically: sequential
bilinear-then-bilinear combines up to 16 source pixels per output (the
second bilinear blends four first-stage blends), while single-sample
affine combines exactly 4. Different support ⇒ different values (LSB-level
on gradients, larger on edges). This supersedes online-doc §3's "do the
former". Bit-exactness IS claimed (and tested) only for: same-kernel
same-order comparisons — chain-vs-own-device-executor for the new stage,
and determinism re-runs (§7.4).

### 7.2 Unit tests (pure math, no GPU needed)

In `gpu_backend.rs` tests, mirroring the existing `rotation_frame_*` tests:

- `rotscale_frame_zero_is_identity`: `deg=0, sx=sy=1` → `M⁻¹` identity,
  `(nw,nh) == (w,h)`; spot-check `apply_inv` at corners/center < 1e-4.
- `rotscale_frame_dims_match_legacy_formula`: for deg ∈
  {-10,-3.25,0.5,7.75,10} × scales {(1,1),(0.75,0.75),(0.5,0.9),(1,0.6)}:
  `(nw,nh) == (trunc(w2·sx), trunc(h2·sy))` with `(w2,h2)` from the
  legacy ceil formula at full res (2480×3508) and train res (1024×1447).
- `rotscale_frame_corners_contained`: forward-map all four source corners
  (inverse of the orthonormal part) inside `[0,nw)×[0,nh)` with the same
  ±2 px tolerance style as `rotation_frame_90_*`; dst center maps to src
  center < 2 px.
- `rotscale_degenerate_is_rotation`: with `sx=sy=1`, composed rows equal
  `rotation_frame` rows bit-for-bit (same inputs → same f32 ops).

### 7.3 Tolerance parity tests (GPU needed, skip-cleanly pattern as today)

- Fused(`deg≠0, sx=sy=1`) vs `g.resample` rotation-only (`rotation_frame`
  matrix) on the synthetic page from `backend_parity_on_synthetic_page`
  (96×64 staff-band) AND a 256×256 luma ramp: `max-abs-diff ≤ 2 LSB`,
  `mean < 1e-4` (the existing backend-parity bar,
  `gpu_backend.rs:490-502`). Rationale for ≤2 not 0: op-order ULP between
  `x*sx_inv`+rows vs legacy row eval.
- CPU-mirror (§6) vs GPU-fused on both fixtures, same bar. This is the
  cross-backend bridge: if it passes, WGSL transcription is proven and the
  Otsu gates below transfer.
- Only-scale case (`deg=0`, active scales) vs CPU Triangle 6b on the ramp:
  record `max-abs-diff` (informational, NOT gated — Triangle≠bilinear by
  design; the gate is Otsu, §7.5). Prevents silent future filter drift.

### 7.4 Determinism tests

- Same `file_seed` twice through `--gpu` fused on 2–3 corpus pages:
  byte-identical PNG + identical params JSON (extend the existing
  determinism test pattern; `cargo test -p photo-degrade` 21 tests,
  `pipeline-orchestrator` JPEG/dims + determinism tests per AGENTS.md).
- Params-diff test (§6): same seed CPU-legacy vs GPU-fused — assert the
  ONLY differing keys are dims-derived knobs + `backend` + `rot_scale_fused`
  + final-noise/JPEG-unchanged; `rotation_deg/scale_x/scale_y` equal,
  final `width/height` equal.

### 7.5 Wash / fidelity gates (the real acceptance bar)

Run on 10 pages (full-res bench + `--train-width 1024` path):

- Otsu ink-F1 fused-vs-legacy ≥ **0.98 hard gate**, **≥ 0.993 target**
  (existing chromatic-ablation probe value, `main.rs:107`; grain probe
  0.997 at `:93-94`). Below 0.98 → reject; 0.98–0.993 → investigate
  (expected: single interpolation is *sharper* than bilinear+Triangle, so
  F1 should rise slightly toward the 3.7% downscaled-full control, per
  algo-doc §3 — a drop is the alarm signal).
- Center-crop ink% ≥ 1.9% (train wash bar, algo-doc §3) and full-frame
  Otsu ink-mass delta vs legacy within ±10% (covers the desk-triangle
  dark-tail shift, §2.4).
- Converter gates over `from-degraded10.toml`-style run: zero-pages = 0,
  staff_space ≈ 4.1 px (algo-doc §3 validation list).
- `frame_quiet_px` distribution identical seed-by-seed (framing precedes
  rotation — assert equality, catches accidental 3a-frame disturbance).

### 7.6 Perf protocol (proves the ~700 ms / 10 pp claim)

- `PHOTO_DEGRADE_TIMING=1` (`main.rs:517-521`) on 10 full pages (2481×3507),
  `--gpu`, release build (`--release` required: 10–50× pixel-loop factor;
  `photo-degrade` threads per file so wall ≈ stage-sum/parallelism):
  record rotation + downscale stage sums before/after. Expectation from the
  assigned shares (11.7% + 11.8% of 3.50 s ≈ 0.82 s/10 pp, online-doc §3):
  fused ≈ 0.10–0.15 s/10 pp → **saving ≈ 0.65–0.72 s per 10 pages,
  ≈ 20% end-to-end (3.50 s → ~2.8 s)**. Second-order check: rotation's
  upload+download of the ~21 MB intermediate disappears from the trace.
- Train-res secondary: `--train-width 1024` 10 pages; expect per algo-doc
  §3 arithmetic (stages 783 ms → ~220 ms sum). Report wall, not just sums.
- Regression guard: full `--gpu` 10-page wall must not exceed legacy
  `--gpu` wall (fused removes a submit + a CPU stage; any regression means
  the terminal dispatch landed outside chain2's submit — see step 9).

## 8. Implementation checklist

Implementer order (each step independently testable; stop-points marked):

1. [ ] `gpu_backend.rs`: add pure `rotscale_frame(deg, w, h, sx, sy) ->
   ([f32; 9] R⁻¹ rows, w2, h2, nw, nh)` + `rot_scale_out_dims` helper.
   Reuse `rotation_frame`'s body for rows/canvas; add truncation dims.
   Add §7.2 unit tests (no GPU). Run `cargo test -p photo-degrade
   rotscale` green. STOP-POINT: math reviewed, dims proven vs legacy.
2. [ ] `gpu.rs`: add `AFFINE_SHADER` (§4) + `affine()` method mirroring
   `resample()` (`:324-...`: upload → dispatch `div_ceil(16)` → download),
   + `rotscale_prm` packer. Add §7.3 standalone-call tests
   (fused-vs-`resample`-rotation tolerance; degenerate dims).
3. [ ] `gpu.rs::chain_full` + `chain.rs`: `ChainConfig::{scale_x, scale_y,
   run_rotscale}`; terminal `c-rotscale` dispatch after noise with
   `max(w·h, nw·nh)` resident sizing; verbatim-mirror shader + packer in
   `chain.rs`; extend bit-exact chain-vs-executor test to the new stage.
   STOP-POINT: `cargo test -p degrade-gpu` green (28+3 pattern intact).
4. [ ] `main.rs` 3a: stash `(rotation_deg, rot_active)`; delete eager GPU
   resample (`:898-903` branch); CPU loop untouched. Assert framing-stage
   tests + `frame_quiet` tests still green (framing untouched, but it reads
   `w,h` — confirm no 3a edit leaks upward).
5. [ ] `main.rs` 6b + chain2 wiring: thread `rot_deg/scale/ run_rotscale`
   into `post_cfg`; terminal fused dispatch; `w,h = nw,nh`; CPU Triangle
   branch now `gpu.is_none()`-only. Add `rot_scale_fused` to `Params`
   (`:386-...` struct + constructor at `:1493-1559`, default false).
6. [ ] §6 CPU mirror (test-only) + §7.3 mirror-parity test.
7. [ ] §7.4 determinism + params-diff tests. Re-baseline GPU goldens
   (one-time; CPU goldens MUST NOT change — if any CPU test golden moves,
   the CPU path was touched: stop and revert).
8. [ ] §7.5 wash gates on 10 pages + converter gates; §7.6 timing.
   Update the `--gpu` paragraph in AGENTS.md (dense-stage list +
   "downscale stays on CPU" wart removal) — the one docs edit in scope.
9. [ ] Rollback criterion: if §7.5 hard gate fails, keep steps 1–3 (tested
   kernel, no pipeline impact) and stop before step 4 — the pipeline diff
   is the only user-visible change.

## 9. Risks and explicit non-goals

- NPP/OpenCV-CUDA/DALI/Winograd: rejected per online-doc §§2b–2e,4 — no new
  deps (permissive-license rule; orchestrators stay std-only; WGPU backend
  already owned). Not revisited here.
- No CPU-path speedup in this spec (Triangle+u8 detour stays; algo-doc
  proposal B is a separate, independent change — do not bundle).
- No `fast_image_resize` swap bundled (dominated on the GPU path; CPU-only
  benefit — separate proposal).
- Perspective+rotation composition (bend_persp-style, pre-framing) is NOT
  this spec: the framing seam must stay between warp and rotation
  (`chain.rs:4-7`), and perspective keeps its paper fill vs rotation's desk
  fill — different OOB domains, no shared kernel.
- WGSL float accuracy is implementation-defined: all cross-backend claims
  are tolerance-based (§7.3); bit-exactness is claimed ONLY same-device
  same-kernel-order (§7.1) and for re-run determinism (§7.4).
