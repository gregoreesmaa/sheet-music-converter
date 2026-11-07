# Spec: grain/noise Irwin-Hall-4 + PCG-hash WGSL swap

Date: 2026-10-25. Type: implementation-ready spec (read-only research; no
source edits made). Target: `GRAIN_SHADER` + `NOISE_SHADER` in
`data-gen/degrade-gpu/src/gpu.rs`, mirrored in `chain.rs`. Expected gain:
~400–550 ms / 10 full pages (~12–16% wall off the 3.50 s best).

## 0. Baseline (exact current code)

- `GRAIN_SHADER`, `data-gen/degrade-gpu/src/gpu.rs:1268-1308`: 8x `hash01`
  taps (Wang-style mixer, `gpu.rs:1277-1282`) + 3x Box-Muller
  (`sqrt(-2 ln u)·cos(2πv)`, one Gaussian per channel, `gpu.rs:1293-1298`)
  + warm tint + speckle (`n=6,7`, `gpu.rs:1299-1302`). Uniforms:
  `A=(sigma, seed_bits, speckle_prob, strength)`, `B=(warm_r, warm_g, warm_b, 0)`.
- `NOISE_SHADER`, `gpu.rs:1491-1527`: 6x `hash01` + same 3x Box-Muller
  (`gpu.rs:1516-1521`). Uniforms: `A=(sigma, seed_bits, 0, 0)` inside a
  4x`vec4<f32>` (64 B) `Nse` struct — **keep 16 floats**: an 8-float buffer
  fails bind-group validation (`gpu.rs:1210` comment, AGENTS.md).
- Verbatim mirrors: `CHAIN_GRAIN` (`data-gen/degrade-gpu/src/chain.rs:99-139`),
  `CHAIN_NOISE` (`chain.rs:363-399`). Module rule (`chain.rs:40-43`): any edit
  must be mirrored in both files; the triple-proof bit-exact test fails on drift.
- Param packing: `grain_prm` (`chain.rs:585-604`), `noise_prm` (`chain.rs:674-681`),
  `GpuContext::grain` (`gpu.rs:668-676`), `GpuContext::noise` (`gpu.rs:1188+`),
  `chain_full` stages 1+8 (`gpu.rs:812-823`, `912-923`). Packing is unchanged
  by this swap (same uniforms, same seeds).
- Stream ids: `noise_seed32` / `grain_seed32` in
  `data-gen/photo-degrade/src/gpu_backend.rs:280-291` (fold + `^ 0x9E3779B97F4A7C15`
  tag so grain ≠ noise per file). Seeds stay; tap indices extend (see §1).
- Dispatch order (`chain.rs:683-830`, `gpu.rs:742-947`):
  grain → bend → persp → rot → blur → light → ca → noise.
  **Grain is first, noise is last — they are NOT adjacent.**

### Fusion question (answered)

Can grain+noise fuse into one launch? **No, not without reordering.**
They sit at opposite ends of the chain (positions 1 and 8), separated by
geometry (bend/persp/rot), blur, light, CA — and in production by the CPU
framing seam: `chain_full` is called **twice per file** (pre: grain/bend/persp,
post: rot/blur/light/ca/noise, `gpu.rs:723-732`, `main.rs:1383-1436`), because
framing must see paper fill, not desk triangles. Both stages are pointwise
additive, so commuting them past the resamples would change interpolated
values (different pixels get noised before vs after bilinear taps). A fused
grain+noise kernel would require moving noise before the warps (or grain after
CA) — a semantic change needing its own fidelity gate, not a free dispatch
save. **Do not fuse; swap each kernel in place.** Each stays one dispatch in
the same slot; the win is ALU (transcendentals → 0), not round-trips.

## 1. Proposed shader code (exact sketch)

### 1.1 PCG hash (replaces `hash01`, both shaders)

Jarzynski & Olano JCGT PCG-32 (see `runs/online-grain-noise.md` S2).
Keyed per pixel+tap, pure function of `(seed, x, y, n)`:

```wgsl
fn pcg01(seed : u32, x : u32, y : u32, n : u32) -> f32 {
    // Key mix: same inputs as hash01 (seed^x*k1^y*k2^n*k3), then PCG output perm.
    var state = (seed ^ (x * 374761393u) ^ (y * 668265263u) ^ (n * 2246822519u))
        * 747796405u + 2891336453u;
    let word = ((state >> (u32(state >> 28u) + 4u)) ^ state) * 277803737u;
    let out = (word >> 22u) ^ word;
    return f32(out) / 4294967295.0;
}
```

Notes:

- Keep the `seed ^ x*k1 ^ y*k2 ^ n*k3` pre-mix so stream-id separation
  (`grain_seed32` vs `noise_seed32`) keeps working unchanged.
- `f32(u32)/4294967295.0` matches the current `hash01` return convention
  (24-bit mantissa rounding accepted — identical treatment to today).
- Cost ≈ 5–6 integer ops/tap vs ~4 for `hash01`; the 12-tap count still nets
  ~2–3x ALU saving because all 9 transcendentals disappear.

### 1.2 Irwin-Hall-4 Gaussian (replaces Box-Muller, both shaders)

IH4: sum of 4 uniforms has mean 2, var 4/12 = 1/3 → unit-variance scale
`sqrt(3) = 1.7320508075688772`. Per channel (12 taps total per pixel):

```wgsl
// n-base b: channel c uses taps b+4*c .. b+4*c+3
fn ih4(seed : u32, x : u32, y : u32, b : u32) -> f32 {
    let s = pcg01(seed, x, y, b) + pcg01(seed, x, y, b + 1u)
          + pcg01(seed, x, y, b + 2u) + pcg01(seed, x, y, b + 3u);
    return (s - 2.0) * 1.7320508075688772;
}
```

Scale constant: `1.7320508075688772` (i.e. `sqrt(3.0)`; WGSL `f32` rounds it —
fine, the statistical gates in §2 absorb the 1e-8-level shift; do NOT
re-tune per shader copy).

Properties (document in code comment): kurtosis 2.4 vs 3.0, bounded support
±2·√3 ≈ ±3.464σ vs unbounded BM tails. At production σ (grain 2–5 LSB,
noise 3–14 LSB on 0–255 + `clamp`) the bound binds only far out; downstream
is downscale → luma → Otsu, blind to tail shape at these amplitudes.

### 1.3 Tap layout (12-tap, both shaders)

- Noise (`CHAIN_NOISE` / `NOISE_SHADER` `main`): base `b = 0`:
  - R: taps 0–3, G: taps 4–7, B: taps 8–11.
- Grain (`CHAIN_GRAIN` / `GRAIN_SHADER` `main`): same 0–11 Gaussian layout;
  **speckle path byte-unchanged**, renumbered only:
  - Old: `n=6` (hit test `< prob`), `n=7` (depth `(10+25·u)·s`).
  - New: `n=12` (hit test), `n=13` (depth). Same comparison, same formula,
    same `prob`/`s` uniforms → speckle statistics untouched.

```wgsl
// NOISE main body
let sigma = prm.a.x;
let seed = bitcast<u32>(prm.a.y);
let g0 = ih4(seed, x, y, 0u);
let g1 = ih4(seed, x, y, 4u);
let g2 = ih4(seed, x, y, 8u);
let i = (y * dims.src_w + x) * 3u;
dst[i]        = clamp(src[i]        + g0 * sigma, 0.0, 255.0);
dst[i + 1u]   = clamp(src[i + 1u]   + g1 * sigma, 0.0, 255.0);
dst[i + 2u]   = clamp(src[i + 2u]   + g2 * sigma, 0.0, 255.0);
```

```wgsl
// GRAIN main body (warm + speckle preserved)
let sigma = prm.a.x;
let seed = bitcast<u32>(prm.a.y);
let prob = prm.a.z;
let s = prm.a.w;
let g0 = ih4(seed, x, y, 0u);
let g1 = ih4(seed, x, y, 4u);
let g2 = ih4(seed, x, y, 8u);
var dd = 0.0;
if (pcg01(seed, x, y, 12u) < prob) {
    dd = (10.0 + 25.0 * pcg01(seed, x, y, 13u)) * s;
}
let i = (y * dims.src_w + x) * 3u;
dst[i]        = clamp(src[i]        + g0 * sigma + prm.b.x - dd, 0.0, 255.0);
dst[i + 1u]   = clamp(src[i + 1u]   + g1 * sigma + prm.b.y - dd, 0.0, 255.0);
dst[i + 2u]   = clamp(src[i + 2u]   + g2 * sigma + prm.b.z - dd, 0.0, 255.0);
```

Per-pixel ALU, noise shader today vs proposed:

| op | today (BM) | proposed (IH4+PCG) |
|---|---|---|
| hash taps | 6x Wang-style | 12x PCG |
| transcendentals | 3x log + 3x sqrt + 3x cos | 0 |
| other ALU | ~6 mul/add | ~9 adds + 3 scales |

Zero-knob identity must hold exactly as today: `sigma=0, prob=0, warm=0`
→ `dst == src` (IH4 output multiplied by 0; speckle gate `u < 0.0` never
fires since `pcg01 ≥ 0`). Existing `chained_zero_knobs_is_identity`
(`chain.rs:1026-1088`) covers this with no changes.

## 2. Statistical gates (all must pass before default-on)

Run on GPU (`--gpu` path or direct `Gpu` calls); compare IH4 build vs the
current BM build at the same seeds where noted, else vs analytic targets.

- **G1 — flat-field mean/std.** Input: 512×512 flat 128.0 f32 RGB.
  Grain: `sigma=3.0, warm=0, prob=0` → sample mean 128 ± 0.15 per channel,
  sample std 3.0 ± 0.15. Noise: `sigma=8.0` → mean 128 ± 0.2, std 8.0 ± 0.3.
  (Tolerances mirror the in-tree bank tests:
  `gauss_bank_is_deterministic_and_gaussian` mean |m|<0.3/std ±0.5 @σ=5,
  `noise_bank_matches_sigma_statistics` std ±0.6 @σ=8 — tightened here
  because N=786k samples/stage.) Repeat at the second production sigma
  (grain σ=5, noise σ=3) with ±5% std bands.
- **G2 — two-sample KS vs Box-Muller.** Same 512×512 flat field, same seed,
  old shader vs new shader; collect per-channel residuals (out − in, center
  256×256 crop to dodge edge effects, N≈65k). Two-sample KS
  (`scipy.stats.ks_2samp` or a Rust equivalent); PASS if D < 0.02 at both
  production sigmas (grain σ=3, noise σ=8). Rationale: IH4 kurtosis (2.4)
  vs normal (3.0) guarantees a nonzero D at large N — the bar is
  "indistinguishable at training amplitudes", not D=0. Record D + p in the
  bench note.
- **G3 — lag-256 autocorrelation (tiling/period check).** Flat-field IH4
  output (grain σ=3), normalized autocorrelation along +x at lags {128, 256,
  300} and +y at lag 256, over ≥1 Mpx. Requirement: |ρ| < 3/√N at every
  probed lag with no spike at 256 (the CPU-bank period from
  `runs/algo-grain-noise.md` §4 — the GPU path has no tiling, so this gate
  is cheap insurance against PCG lattice structure). Fail → halt, do not
  promote (same fallback rule as P1/P2: IH3-CPU fallback per §3).
- **G4 — Otsu staff survival + ingest PASS.**
  (a) One Lieder page from `data-gen/score-corpus` (voice+piano): degrade
  with the IH4 GPU build at seed fixed, downscale → luma → Otsu (same
  recipe as the ingest front-end); staff-line dark-pixel recall vs the
  current-BM GPU output ≥ 99.5% (both directions: no extra dropout, no
  extra speckle-bridged gaps).
  (b) Converter ingest PASS 10/10 over the degraded set
  (`converter/.../from-degraded10.toml` procedure). Both must pass; (b)
  alone is insufficient for channel-correlation changes (N/A here —
  channels stay independent — but keep the rule).

Determinism probes (existing tests, rerun unchanged): `chained_is_bit_exact`
(`chain.rs:960-1005`), `chained_run_is_deterministic`, GPU `grain`/`noise`
determinism tests in `gpu_backend.rs`. Bit-exactness vs the OLD shader is
NOT required (different stream by design); bit-exactness between the two
new copies (`gpu.rs` vs `chain.rs`) IS required via the triple-proof test.

## 3. Params recording + CPU-bank interplay

### 3.1 Params (precedent: `backend` field, `main.rs:386-387,516,1498`)

- Add `noise_gen: String` to `Params` (`main.rs:381+`), values `"bm"`
  (current hash+Box-Muller) / `"ih4"`. Set `"ih4"` on every GPU run after
  the swap; CPU runs record `"bm"` (CPU path untouched — its banks stay
  BM-built, see §3.2). Serialize alongside `backend` (`"cpu"`/`"gpu"`
  unchanged) and `fast_banks` (unchanged).
- Stream-id bump plan: tap range extends 6/8 → 14 taps, so pixel values
  change at fixed seeds regardless. To make the break explicit and to keep
  a future BM-vs-IH4 A/B possible in one binary, bump the GPU stream tags:
  `grain_seed32(file_seed)` / `noise_seed32(file_seed)` gain an IH4-domain
  constant, e.g. `noise_seed32_ih4(fs) = noise_seed32(fs ^ 0x4948345F474E4F)`
  ("IH4_GNO" ASCII tag; any fixed odd constant works — determinism per
  backend is all that matters). Wire the post-swap call sites
  (`main.rs:559`, `main.rs:1419`) to the `_ih4` variants and gate on
  `noise_gen`. Keep old functions for the `"bm"` branch; delete only when
  BM support is retired.
- Downstream ChaCha draws shift (documented precedent, same as `--gpu`
  introduction, `gpu_backend.rs:9-12`): GPU grain/noise consume no shared
  draws either way, so no ChaCha re-derivation is needed — but any
  same-seed cross-backend knob-equality statement must be re-cut for IH4
  (equality already ends at stage 1 by design; `main.rs:2471-2474` test
  comment needs an IH4 line).

### 3.2 CPU-bank interplay — does P1 (de-modulo) still make sense?

**Yes, fully — P1/P2 and this swap are orthogonal and both should land:**

- P1 (`runs/algo-grain-noise.md` §P1: `%` → `&` bitmask + row-hoist in
  `banks.rs:80-141`) targets the **CPU `--fast-banks`** apply path. It is
  bit-identical, contract-free, ~20 lines. This spec targets the **GPU
  `--gpu`** shader ALU. Different backend, different bottleneck (integer
  modulo vs WGSL transcendentals), different files. No conflict; land both.
- P2 (fused banked grain+noise CPU pass) likewise unaffected — CPU passes
  stay as they are; GPU fusion is explicitly rejected in §0.
- P3 (CPU-direct IH3) becomes **deprioritized but not deleted**: it was the
  designated fallback if bank tiling ever fails G3-style gates. After IH4
  lands on GPU, the CPU direct path stays BM (banks stay BM-built — bank
  *build* is 0.25% of samples, so re-building banks as IH is pointless).
  Only revisit P3 if a CPU-side ALU profile re-opens the direct path.
- Bank content MUST NOT change: `generate_gauss_bank` stays Box-Muller.
  Changing bank fill would break bit-identity of the banked CPU path for
  zero measured win (build cost is negligible).

## 4. Implementation checklist

1. `gpu.rs`: replace `hash01` with `pcg01` (§1.1) in `GRAIN_SHADER` +
   `NOISE_SHADER`; replace BM triples with `ih4` calls + 12-tap layout
   (§1.2–1.3); speckle taps → 12/13 in grain only. Keep struct names
   (`Grn`, `Nse`), uniform packing, `Dims`, workgroup size, clamp logic.
2. `chain.rs`: mirror the identical edits into `CHAIN_GRAIN` + `CHAIN_NOISE`
   (verbatim-copy rule, `chain.rs:40-43`).
3. `gpu_backend.rs`: add `_ih4` stream-id variants + `noise_gen` plumbing;
   `main.rs`: add `Params.noise_gen`, wire call sites (`main.rs:559,1419`),
   update the backend-parity test comment (`main.rs:2471-2474`).
4. Compile: `cargo check -p degrade-gpu` (+ `cargo test -p degrade-gpu`
   compile-only to catch WGSL string errors early — WGSL compiles at
   pipeline creation, i.e. at test runtime, not at `cargo check`).
5. Tests (all existing, no tolerance changes except new gates):
   `chained_is_bit_exact_vs_separate_calls`, `chained_run_is_deterministic`,
   `chained_zero_knobs_is_identity`, `gpu_grain_is_deterministic_and_zero_is_identity`,
   `gpu_blur_is_deterministic_and_zero_is_identity`, `backend_parity_on_synthetic_page`,
   `gpu_backend_labels_itself_and_stays_deterministic`.
6. Micro-bench: `chain` 10-page bench (2481×3507, RTX 4080 SUPER, release)
   IH4 vs BM same dispatch; confirm ~2–3x on the pair's ALU
   (≈0.4–0.55 s saved → ~2.95–3.10 s / 10 pp). `PHOTO_DEGRADE_TIMING=1`
   for stage splits.
7. Gates G1–G4 (§2) in order; record D/p, ρ values, Otsu recall in the
   bench note. Any gate fails → halt, do not default-on.
8. Default-on + docs: flip the GPU path to IH4, record `noise_gen:"ih4"`;
   update AGENTS.md GPU paragraph (IH4 + `noise_gen` precedent, stream-id
   bump) and close `online-grain-noise.md` §4 items 1–2 (transcendental
   ratio now measured; grain/noise fusion answered: no).
