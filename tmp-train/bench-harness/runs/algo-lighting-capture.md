# Lighting + capture: faster-algorithm options

Algo-research note (read-only; no source touched). Scope: the lighting
smooth-field stage (`main.rs` §5 + `banks.rs` lighting field) and the
capture/handling stage (`degrade_capture.rs`: exposure, banding, motion
blur, prints, tape, holes, sticky) plus the sensor-noise tail
(`main.rs` §6), which fuses naturally with the capture head. Joint
share ≈ **9.4% of wall** (bench brief).

Sources: [photo-degrade `main.rs`](../../../../data-gen/photo-degrade/src/main.rs),
[`degrade_capture.rs`](../../../../data-gen/photo-degrade/src/degrade_capture.rs),
[`banks.rs`](../../../../data-gen/photo-degrade/src/banks.rs),
sibling note [`algo-focus-chromatic.md`](./algo-focus-chromatic.md).

## 1. What the code actually does

### 1.1 Lighting (`main.rs:1277-1336`, `banks.rs:143-251`)

Knobs (all drawn on the shared ChaCha stream before either backend
branch, so CPU/GPU agree on stream position): glare center/radius/alpha,
`shadow_angle_deg`, shadow/vignette strengths, `ca_px` (consumed here,
applied in §5b). Per pixel the direct loop computes:

- glare: `sqrt` of squared distance → quadratic falloff `add`
  (`main.rs:1317-1319`) — 1 `sqrt` + `powi(2)`×2;
- shadow: linear gradient dot product (`main.rs:1321-1322`);
- vignette: `sqrt` of squared radial distance, quadratic darkening
  (`main.rs:1324-1325`) — a 2nd `sqrt` + `powi(2)`×2;
- `out = clamp(buf * shadow*vig + add)`, 3 channels (`main.rs:1327-1329`).

The `--fast-banks` path (CPU only) already splits this into
`precompute_lighting` (field `(mult, add)` per px) + `apply_lighting_field`
(`main.rs:1297-1302`, `banks.rs:156-205`) — the **1.5× precedent**: same
formula, two passes, bit-exact parity proven
(`lighting_field_matches_direct_bit_exact`, `banks.rs:564`). Every swap
below builds on the banked path; none re-litigates it.

### 1.2 Capture (`degrade_capture.rs:67-276`)

In order, with per-pixel cost:

1. **Exposure** (`:116-118`): 1 full sweep, `v=(v-128)*compress+128+lift`.
2. **Banding** (`:120-126`): 1 full sweep; `sin` is already hoisted to
   one evaluation per *row* (`off` per `y`), so the sweep is pure
   read-add-write + clamp.
3. **Motion blur** (`:128-145`): 1 full `buf.to_vec()` clone (93.6 MB at
   7.8 MP) + a directional box gather, `(2r+1)` taps × 3 ch per px with
   `round()`-quantised coords and per-tap clamping; `r = motion_radius`
   ∈ 1..=3 at `px=1` (3–7 taps). **Dominant sub-stage**: ~(2r+1)+2
   buffer-sweeps of traffic, all gather (cache-hostile) reads.
4. **Fingerprint** (`:148-160`): bounded ellipse bbox, `sin` ridges —
   small (rx ≈ 3–6% of min-dim), negligible.
5. **Tape + sheen** (`:166-200`), **residue** (`:204-235`, ≤2 small
   rects), **hole** (`:238-252`, bbox ≈ 2r+4), **sticky note**
   (`:260-274`, opaque corner square — one `memset`-class fill, cheap).

All of 4–5 are already bbox/sparse-limited: there is no full-frame loop
left to kill there (the `CoffeeStamp` precedent in `banks.rs:357-397`
already established the stamp pattern for this class).

### 1.3 Sensor-noise tail (`main.rs:1437-1448`)

Direct: per-float `gauss()` (Box-Muller, 2 draws per pair) + add, 1 sweep
+ `clamp_buf`. Banked (`fast_banks`): tiled Gaussian bank + 1 add sweep
(`banks.rs:125-141`). Noise is therefore already RNG-free per pixel on
the fast path — but it is still a **standalone full sweep** that visits
every float exactly once, in the same row-major order as the lighting
apply. That makes it a free fusion candidate (§3.1).

## 2. Cost model

No per-substage `PHOTO_DEGRADE_TIMING=1` split exists yet for
lighting-vs-capture-internals — §5 lists the confirming measurement.
Traffic arithmetic at a full page (7.8 MP f32 RGB = 93.6 MB/buffer;
in-place sweep ≈ 187 MB; sequenced R/W ≈ 20–40 GB/s attainable):

| sweep | traffic | notes |
|---|---|---|
| lighting precompute (banked) | ~62 MB W + transcendental eval/px | 2 `sqrt` + 4 `powi` per px |
| lighting apply | ~250 MB (buf R+W, field 2×R) | 1 mul + 1 add / ch |
| exposure + banding | 2 × 187 MB | pure streaming ALU |
| motion-blur clone | 187 MB | pure copy |
| motion-blur gather | (2r+1)×94 MB R + 94 MB W ≈ 376–750 MB | gather, `r` ∈ 1..3 |
| noise add (banked) | 187 MB | streaming + bank R |
| `clamp_buf` ×4 (after light, CA, capture-via stages, noise) | 4 × 187 MB | pure streaming min/max |

Estimated split of the 9.4% joint share (to confirm, §5):
motion blur ~4%, exposure+banding ~2%, lighting field+apply ~2.5%,
noise add ~1% (rest is the small stamps + draws).

## 3. Proposed swaps

### Swap 1 — Fuse exposure + banding + banked noise into the lighting apply (do first)

`apply_lighting_field` already visits every px once
(`banks.rs:196-205`). Fold the three streaming stages into it:

- exposure: `m' = m*compress`, `a' = a*compress + lift` — folded at
  **precompute time** (zero per-px cost; `add`/`mult` are per-px anyway);
- banding: row offset `off[y]` (already hoisted, `degrade_capture.rs:121`)
  added into `add` at precompute time — zero per-px cost;
- banked noise: `buf[i] += gauss[gi]` inside the same loop — the bank
  traversal (`banks.rs:127-141`) is row-major per float, exactly the
  lighting loop order grouped by 3, so fusion preserves evaluation order.

Effect: **−4 full sweeps** (exposure, banding, noise, plus one
`clamp_buf` — clamp once after the fused loop; intermediate clamps are
no-ops in f32 range since `m ≤ ~1.15`, `add ≤ ~153`, no overflow path).
- Gain: ≈ −3% of wall (roughly the whole exposure+banding+noise ~5%
  sub-share minus the retained single fused sweep, i.e. ~0.6 × 5%).
- Fidelity: exposure/banding differ by float reassociation only
  (≤1–2 ulp); noise is bit-exact. F1 ≥ 0.95 gate passes by construction;
  confirm with `ablate.rs` ΔF1 < 0.001.
- Determinism: stream-preserving — no draws added/removed (knobs
  already drawn; bank stream untouched; offsets unchanged). Re-baseline
  golden bytes once (ulp-level), then per-`(seed, stage, key)` stable.
- Effort: ~30 lines; CPU `fast_banks` path only. GPU path already fuses
  light+CA+noise in chain2 — this is the CPU mirror of that idea.

### Swap 2 — Coarse-grid lighting field + bilinear upsample (biggest lighting win)

Glare (quadratic disc), shadow (linear), vignette (quadratic) are all
low-frequency: sample `precompute_lighting` at stride 8 (64× fewer
`sqrt`/`powi` evals; grid ≈ 0.5 MB at full page — L2-resident vs today's
62 MB field), bilinear-upsample during apply (≈4 mul + 3 add per px
from 4 resident corners, separable row/col pass).
- Gain: precompute −98%; apply ≈ wash (upsample ≈ saved field-read
  traffic). Net lighting ≈ −60…−70% vs the already-1.5×'d banked path,
  ≈ **−1.5% of wall**.
- Fidelity: LOW but bounded risk. Shadow is linear (bilinear-exact);
  vignette quadratic with interpolation error ≤ `v·(8/max_d)²·255`
  ≈ 0.25·(8/3000)²·255 ≪ 1 LSB. The one non-smooth feature is the glare
  cutoff kink (`max(0,·)` at `gd = glare_radius`): bilinear rounds it
  over a ≤8 px band with error ≤ `glare_alpha·255·(8/R)²` ≈ 0.6·255·(8/600)²
  ≈ 0.03 LSB typical — sub-LSB everywhere. Gate: max-abs vs exact field
  on canonical pages (expect < 1.0/255) + `ablate.rs` ΔF1.
- Determinism: pure function of sampled knobs; new baseline bytes once.
- Effort: ~60 lines; keep `precompute_lighting` for the parity test.

### Swap 3 — Row-incremental closed-form shadow + vignette (exact-formula alternative to Swap 2)

Eliminates the remaining transcendentals *without* resampling error:
along a row, shadow `t = ax+by+c` is linear (1 add/px from a row start),
and vignette `cd² = ((x−cx)²+(y−cy)²)/max_d²` is quadratic in `x` with
constant second difference (2 adds/px). Glare keeps its `sqrt` but is
evaluated only inside the disc bbox (rows/cols clamped to
`[gy−R, gy+R]`×`[gx−R, gx+R]`); with `R ∈ 0.2–0.6 × min-dim` the bbox
covers ~12–35% of a 3:2 page, so ~2/3 of pixels skip the `sqrt`
entirely. Restart the recurrences from closed form every 16 px to bound
float drift (< 1e-4 relative).
- Gain: −100% of `powi`, −65…−90% of `sqrt` in precompute; precompute
  becomes add-bound (~5× faster); overall lighting ≈ −40…−50%,
  ≈ **−1% of wall**. Smaller than Swap 2 but formula-exact.
- Fidelity: near-zero risk (same formula, drift bounded by restart;
  max-abs vs direct expect < 1e-3 as in the existing parity test).
- Determinism: pure function of knobs; ulp-level new baseline.
- Ladder note: Swaps 2 and 3 attack the same precompute; do 3 first
  (safe, keeps the bit-exact parity story), then 2 (bigger, needs the
  ablation gate). Do not stack both — pick the winner on
  `PHOTO_DEGRADE_TIMING=1` + `ablate.rs`.

### Swap 4 — Motion-blur sliding window along the blur direction (biggest capture win)

Replace clone + `(2r+1)`-tap gather with an O(1)/px sliding window:
traverse the buffer along lines parallel to `(dx, dy)` (Bresenham-step
major-axis walk, reusing the existing `round()`-quantised tap geometry),
maintaining a per-line window sum in a ring buffer of length `2r+1 ≤ 7`.
Each input is read once, each output written once; the 93.6 MB
`buf.to_vec()` clone disappears.
- Gain: motion traffic (2r+1)×94 MB R + 187 MB clone + 94 MB W →
  ≈ 1×94 MB R + 94 MB W (≈ −75…−85% of the sub-stage),
  ≈ **−3% of wall** — the largest single swap in this note.
- Fidelity: LOW-MEDIUM risk. The kernel weights are unchanged (uniform
  `(2r+1)` taps), but traversal quantisation can shift which source px
  a tap lands on by ≤1 px vs the direct `round()` per-tap mapping on a
  small fraction of pixels. Bound: outputs differ only where the two
  quantisations disagree (near tap-boundary pixels); max-abs vs direct
  on canonical pages, then `ablate.rs` (blur differences are
  Otsu-attenuated; expect ΔF1 < 0.002). Fallback rung: keep the clone
  and only window the taps (still −(2r) reads/px, zero traversal risk
  beyond the same quantisation).
- Determinism: pure function of `(buf, angle, r)`; no RNG inside.
  Re-baseline goldens once; `(seed, stage, key)` contract untouched.
- Effort: moderate (~80 lines); the only swap here with non-trivial
  indexing — fuzz against direct on small sizes × all `r` × 8 angles
  in a unit test before wiring.

## 4. Validation protocol (per swap, before merge)

1. `cargo run --release -p photo-degrade` over the canonical 10-page
   set, exact vs swap, same seed: two runs bit-identical (determinism)
   + `PHOTO_DEGRADE_TIMING=1` stage deltas for §2 confirmation.
2. `examples/ablate.rs` (downscale → luma → Otsu, ink-F1 vs clean) on
   both outputs. Gate: **swap ink-F1 ≥ 0.95 absolute AND ΔF1 vs exact
   < 0.005**. Precedent floor: existing ablations hold > 0.993.
3. Swap 2/3: max-abs field/output diff vs `apply_lighting_direct` on
   seeded pages (Swap 3: < 1e-3 like the existing parity test; Swap 2:
   < 1.0/255). Swap 4: max-abs vs direct motion loop + the small-size
   angle×radius fuzz grid.
4. Keep the existing parity tests (`lighting_field_matches_direct_bit_exact`,
   capture `same_seed_same_bytes`) green; add one parity/fuzz test per
   swap following the `banks.rs` test pattern.

Recommended order: Swap 1 (fusions, near-free) → Swap 4 (largest) →
Swap 3 (safe lighting) → Swap 2 (largest lighting, gated) — then keep
the Swap 2/3 winner only.

## 5. Open measurement (do not assume)

The 9.4% joint share is taken from the bench brief; the internal split
(motion ~4 / exposure+banding ~2 / lighting ~2.5 / noise ~1) is
traffic arithmetic, not a measurement. Before committing to the
Swap 2-vs-3 choice, take one `PHOTO_DEGRADE_TIMING=1` run on the
canonical 10-page set with per-substage ticks around the four capture
head loops and the lighting precompute/apply halves.
