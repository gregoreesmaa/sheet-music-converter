# Algo research: faster paper-grain + sensor-noise stages

Date: 2026-10-25. Scope: the RNG-heavy per-pixel loops — stage-1 paper
grain (`main.rs` grain loop, `gauss()` Box-Muller over ChaCha8) and stage-6
sensor noise (same `gauss()` helper, per-channel). Read-only research; no
source edits. All paths below are `data-gen/photo-degrade/src/…` and
`data-gen/degrade-gpu/src/gpu.rs` unless noted.

## 1. Baseline cost model (measured, not estimated)

Inputs: 10 full pages, 2481×3507 ≈ **8.70 Mpx**, RGB f32 working buffer
(104 MB/frame). Per file per stage: 8.70 M × 3 channels = **26.1 M Gaussian
samples** for grain, another 26.1 M for noise.

| stage | legacy (direct ChaCha+BM) | `--fast-banks` | speedup |
|---|---|---|---|
| paper-grain (thread-sum /10 pp) | 4775.9 ms → **~478 ms/page ≈ 55 ns/px** | 509.6 ms → **~51 ms/page ≈ 5.9 ns/px** | **9.4×** |
| sensor-noise (thread-sum /10 pp) | 5618.1 ms → **~562 ms/page ≈ 65 ns/px** | 923.8 ms → **~92 ms/page ≈ 10.6 ns/px** | **6.1×** |

Source: `runs/big10-banks.md` (legacy wall 4.96 s, banked wall 4.0–4.4 s,
end-to-end only ~1.1–1.2× because warps/JPEG/codecs dominate wall).
Per-sample direct cost ≈ 18–22 ns/gauss: two `gen_range` ChaCha8 draws
(block-cipher amortized + float-range math) + `ln` + `sqrt` + `cos`
(`fn gauss`, `main.rs:1564`). The bank win is exactly removing those two
terms: one 256×256 bank build per stage (65 k Box-Muller samples ≈ 0.25 %
of a page's 26.1 M) plus strided reads.

GPU reference: hash-stream grain/noise (`GRAIN_SHADER`/`NOISE_SHADER`,
`gpu.rs`) — 8 taps of `hash01` (2 integer muls + shifts each) + 3×
`log`/`sqrt`/`cos` per pixel, keyed by `(seed, x, y, tap)`, stateless.
Deterministic per backend; pixels differ from CPU by design
(`grain_seed32`/`noise_seed32`, `gpu_backend.rs:280`).

Fidelity gates already in tree: `gauss_bank_is_deterministic_and_gaussian`
(mean |m|<0.3, std ±0.5 @ σ=5), `noise_bank_matches_sigma_statistics`
(std ±0.6 @ σ=8 on 320×200), downstream converter ingest PASS 10/10 both
paths (`runs/big10-banks.md`). Determinism contract: bank content from
independent `ChaCha8Rng(bank_seed(file_seed, stage_tag))`; only the two
tiling offsets come from the shared stream (`banks.rs:1-19`). Any proposal
that changes shared-stream draw count shifts downstream knobs (accepted
precedent — same as `--gpu`; must bump/record a params flag).

## 2. Proposals (ranked)

### P1 (top pick): de-modulo + row-hoist the banked apply — bit-identical, no contract change

What: `apply_grain_banked` / `apply_noise_banked` (`banks.rs:80-141`)
compute **two `%` per element** (`(y+oy) % tile`, `(x+ox) % tile`, plus
`% n` for the channel third) — i.e. ~52 M integer modulos per stage per
page for noise. `BANK_TILE = 256 = 2^8`, so every modulo is a bitmask:
`(y+oy) & 255`, `((row_base) + (x+ox)) & (n-1)` with `n = 65536 = 2^16`
likewise. Hoist the row base out of the inner loop
(`row = ((y+oy)&255)*256`, then `base = row | ((x+ox)&255)`), and hoist
`c*third` per channel outside the pixel loop.

- Expected gain: u32 `%` with non-const divisor ≈ 10–20 cycles each;
  ~2 mods + 1 div-ish index per element dominate the current ~6–11 ns/px.
  Bitmask ≈ 1 cycle. Projected banked apply **2–3× faster**: grain
  ~51 → ~20 ms/page, noise ~92 → ~35 ms/page (thread-sum /10 pp:
  ~510 → ~200 ms, ~924 → ~350 ms). Wall saving on a banked run
  (~4.1 s wall, parallel): **~0.3–0.5 s, ≈ 8–12 %**.
- Fidelity risk: **zero** — same bank contents, same `(ox, oy)`, same
  indices, only cheaper index arithmetic. Should be bit-identical; verify
  with the existing rerun-identity test.
- Determinism contract: **untouched** (no stream change, no flag needed).
- Work: ~20 lines in `banks.rs` + a bit-identity test vs the modulo version.

### P2: fuse grain + noise into one banked pass — halves frame bandwidth

What: today grain and noise are each a full read-modify-write pass over the
104 MB f32 frame (~200 MB traffic each incl. writeback; ×10 pages ≈ 4 GB
moved for the pair). One fused pass reads each pixel once, adds
`grain_bank + warm + noise_bank`, speckles, clamps once. Both banks are
independent `(file_seed, TAG_*)` streams, so fusion is stream-clean.

- Expected gain: passes are bandwidth-bound post-P1 (~26 M px × 12 B read
  + 12 B write ≈ 300+ MB per pass with write-allocate). Fusion removes one
  full round trip → **~1.3–1.5× on the pair combined** (multiplies with P1:
  pair thread-sum ~1.43 s → ~0.5–0.6 s /10 pp; wall −0.2–0.3 s on top of P1).
- Fidelity risk: **low but nonzero** — must preserve the intermediate
  `clamp_buf` between grain and noise *in registers* to stay bit-identical
  (clamp is nonlinear; clamping once at the end changes values). Do the
  mid-pass clamp explicitly; assert bit-equality vs sequential banked in a
  test.
- Determinism contract: **small change** — fused consumes one `(ox, oy)`
  pair (or two, keep both) instead of two separate pairs; downstream draws
  shift by 0–2 positions. Same precedent as banked-vs-legacy: record under
  the existing `fast_banks` flag (or a `fast_banks_fused` sub-flag if both
  variants must coexist).

### P3: cheaper Gaussian for the *direct* path — Irwin-Hall (sum of 3 uniforms), no transcendentals

What: replace `gauss()` Box-Muller (`ln`+`sqrt`+`cos` ≈ 30–50 cycles/sample)
with `(u1+u2+u3−1.5) × 1.032…` (variance 3/12 → scale to unit): 3 cheap
ChaCha draws, zero transcendentals. Applies to the legacy direct loops
(grain + noise) and would also cheapen bank *builds* (irrelevant — builds
are 0.25 % of samples; skip that).

- Expected gain: removes the transcendental ~2/3 of the ~20 ns/sample
  direct cost → **~2–3× on the direct path only** (grain ~478 → ~180 ms/page).
  Strictly worse than banks (P1) in absolute terms — this is the fallback
  if bank tiling ever fails a fidelity gate (see risk below), not a
  competitor to P1.
- Fidelity risk: **medium-low** — Irwin-Hall-3 is bounded (±1.73σ after
  scaling vs BM unbounded) and kurtosis 2.4 vs 3.0; at σ = 2–14 LSB on
  0–255 with downstream downscale+Otsu, tails are already truncated by
  `clamp_buf`. Gate: rerun the two bank-stats tests' tolerances + the
  converter ingest PASS 10/10 before accepting.
- Determinism contract: **changes values** (different draws per sample and
  3 draws vs 2 per gauss → full downstream reseed-shift). Needs a params
  flag exactly like `fast_banks`.

### P4: luminance-factored noise — 1 gauss/px + cheap chroma dither (3× fewer RNG draws)

What: sensor noise currently draws 3 independent gaussians/px. Replace with
one shared `g·σ` added to all channels plus a small per-channel decorrelator
(e.g. ±1 LSB hash dither or σ/4 second draw). Cuts Box-Muller triples by 3×
on the direct path and bank reads by 3× on the banked path.

- Expected gain: **~2–2.5× on the noise stage** either path (noise is
  ~pure RNG+ALU, no transcendentals beyond BM itself). Banked noise
  ~92 → ~40 ms/page; combined with P1 indexing, ~15–20 ms/page.
- Fidelity risk: **medium — the highest of the four.** Real sensor noise has
  a genuine chroma component; fully correlated (monochrome) noise changes
  the demosaic-era statistics a detector could key on. The σ/4 dither keeps
  channels from locking, but this needs the strongest gate: side-by-side
  detector parity (train small head on each variant, compare OMR error —
  the `fixes-per-page` gate in AGENTS.md), not just ingest PASS.
- Determinism contract: **changes values** (1 draw/px vs 3) → flag + stream
  shift, same handling as P3.

## 3. Explicitly rejected

- **Separable / low-rank approximation of grain or noise**: invalid by
  construction — white noise is uncorrelated by design, and any blur/down-up
  changes its spectrum into blotchiness the detector *will* see. (Low-frequency
  mottle is already analytic sines in `degrade_paper.rs:109-134` — that part
  is the correct separable form and needs no work.)
- **Larger tiles (512²)**: bank build is already 0.25 % of per-page samples;
  512² = 1 MB f32 hurts L2 residency for zero measurable win.
- **Unit-σ bank + runtime scale**: saves nothing (build is free) while adding
  a multiply per element and an f32 rounding step that breaks bit-identity
  with the current banked outputs for no reason.

## 4. Fidelity watch common to P1/P2 (banked paths)

256-px tiling repeats ~10×14 per page. White-noise autocorrelation should be
blind to it (offsets randomize phase per file), but a CNN detector with a
large receptive field could in principle key on the period. Cheap check
before promoting P1/P2 to default: autocorrelation of a flat-field banked
output at lag 256 vs lag 128/300 — must be flat within noise. If it ever
fails, P3 (tiling-free) is the designated fallback.

## 5. Recommendation

Land **P1 first** (bit-identical, contract-free, ~1 day incl. tests;
projected −8–12 % wall on banked runs). Then **P2** (one fused pass,
in-register mid-clamp, ~multiplies P1's win on the pair). Keep **P3** as the
banked-tiling fallback and **P4** behind a detector-parity gate — do not
land P4 on ingest-PASS alone.
