# Algo research: faster final-JPEG-write + PNG-load/maxwidth-resample in photo-degrade

Date: 2026-10-25. Scope: the two codec-crossing segments of
`data-gen/photo-degrade/src/main.rs` — input load + pre-degrade sizing
(`decode_input_image`, `main.rs:1599-1628`, maxwidth/train resample
`main.rs:493-509`) and the final file write (nvJPEG encode + `fs::write`,
`main.rs:303-325`, via `encode_jpeg_bytes` `main.rs:1676-1695` and the new
`data-gen/jpeg-nv` crate). Read-only study; no source touched. Line refs vs
current `main.rs` (2693 lines).

Brief reconciliation first: the "3.1%" in the parent brief is the
**pre-nvJPEG** round-trip share (1285.3 ms / 41.1 s tick-sum = 3.1%, from
`runs/big10-codec.md:46`). Post-nvJPEG it is 1.04% (below). The remaining
load+jpeg ticks sum to 2.40% — presumably the brief's "2.4%". The final
write itself is **unticked** (it happens in `run()`, outside `degrade_file`);
it is bounded, not measured, in §3.

## 1. What the code does today

- **Load** (`decode_input_image`): `fs::read` whole file, magic-byte sniff.
  PNG → `zune-png` decode (`U8` direct, `U16` downshifted,-layout → RGB8 via
  `rgb8_from_components`, `main.rs:1630-1643`); JPEG → `zune-jpeg` decode to
  RGB8 (`decode_jpeg_bytes`, `main.rs:1646-1671`); anything else rejected.
  Same contract as the old `image` reader: any depth → RGB8, 40k-px-dim /
  4 GB-alloc caps kept (`check_input_dims`, `main.rs:1581-1595`).
- **Pre-degrade sizing**: cap width to `--max-width` (default 2480), then
  `--train-width` if set, aspect-kept, **one** Triangle `imageops::resize`
  landing directly on the final size (`main.rs:507-509`). With train off this
  is exactly the legacy maxwidth block.
- **In-pipeline JPEG round-trip** (stage 7, `main.rs:1471-1491`): sampled
  quality 30–95, `encode_jpeg_bytes` (nvJPEG GPU first, `jpeg-encoder` SIMD
  fallback) → `decode_jpeg_bytes` (zune-jpeg) → replaces the working image
  if dims survive. Ticked as `jpeg`.
- **Final write** (`main.rs:303-325`): `encode_jpeg_bytes(img.as_raw(), …,
  75)` — hardcoded q75, the old `image` default — then `fs::write` through
  `write_artifact` (tmp+rename). Params `codec` records the backend that won
  (`"nvjpeg"` vs `"zune"`); initial `"zune"` default inside `degrade_file`
  (`main.rs:1558`) is overwritten by the write tag. PNG output (`--format
  png`) still uses `image::save_with_format` — the only remaining
  `image`-crate codec call, deliberately out of scope (corpus format is JPEG).
- **nvJPEG call shape** (`jpeg-nv/src/lib.rs:141-277`): one process handle,
  one cached encoder state per thread, NULL-stream synchronous calls. Per
  call it still does `cudaMalloc`/`cudaFree` of the `w*h*3` frame plus
  params create/set/destroy; quality varies per file so params cannot be
  shared verbatim, but a per-quality cache would be legal.

## 2. Measured baseline (repo's own logs, no new runs)

Per-stage thread-time sums, `runs/big10-nvjpeg-cpu-timing.log`, 10 pages
2481x3507 PNG, `--format jpeg`, CPU path (the first `load+maxwidth` stderr
echo duplicated by `Measure-Command` is subtracted: 605.3 − 43.8):

| segment | thread-sum / 10 pp | per file | share of tick-sum |
|---|---|---|---|
| `load+maxwidth` (read + zune-png + Triangle) | 561.5 ms | ~56 ms | **1.37%** |
| `jpeg` round-trip (nvJPEG enc + zune dec) | 427.4 ms | ~43 ms | **1.04%** |
| all other 16 stages | ~40.1 s | ~4.0 s | ~97.6% |
| tick-sum (wall denominator basis) | ~41.1 s | ~4.1 s | wall 4769.5 ms |

Wall share ≈ thread share here (10 files over 16 threads, balanced), so the
two ticked segments are **~2.4% of wall jointly**.

Decoder-swap null result is the load-side proof (`runs/big10-codec.md:46-47`):
swapping `image`-PNG → `zune-png` (typically 2–3x faster decode) moved
`load+maxwidth` 513.1 → 538.6 ms — noise, wrong direction. The PNG decoder is
therefore **not** the bottleneck inside that tick; the full-frame Triangle
resample is. Decode+read ≤ ~1/3 of the tick (~≤20 ms/file); resample ≥ ~2/3.

## 3. Verify: the codec is ~1% and exhausted

Three generations of the round-trip tick on identical inputs/flags:

| era | round-trip thread-sum | share | delta |
|---|---|---|---|
| `image` crate (baseline) | 1285.3 ms | 3.1% | — |
| jpeg-encoder SIMD + zune-jpeg | 609.4 ms | 1.5% | −676 ms |
| nvJPEG + zune-jpeg | 427.4 ms | **1.04%** | −182 ms |

Diminishing returns are already visible (676 → 182 ms). The final write is
unticked, but it is strictly bounded: same mean dims (~4.9 MP post-6b
downscale), encode-only, no decode — so per file it costs **less than the
42.7 ms/file round-trip**, i.e. ≤ ~430 ms sum, ≤ ~1.0% wall-share-equivalent,
likely ~0.6–0.7% (encode ≈ 60% of a round-trip). Total codec-attributable
work (both JPEG encodes + JPEG decode + PNG decode) is therefore **≈ 2%**,
and the codec proper (encode/decode hot loops) is **≈ 1%**.

Fantasy ceiling: a zero-cost codec (0 ns encode/decode, free) saves at most
the ~1.0% round-trip + ~0.7% final encode + ~0.5% PNG decode ≈ **~2.2% wall**,
and no real swap captures more than a fraction of that. A concrete next swap
(libjpeg-turbo CPU encode, ~1.5x jpeg-encoder) would take ~1/3 of the
remaining CPU-fallback encode ≈ ~100–140 ms thread-time ≈ **~0.3% wall**, at
the price of the first C dependency in the crate, farm-toolchain impact, and
a second IJG-attribution surface. Pinned host buffers + a persistent device
buffer + per-quality params cache in `jpeg-nv` remove per-call
`cudaMalloc/Free` + params churn ≈ ~1–3 ms/file ≈ **~0.1% wall**. Both confirm
the verdict: **the codec lever is exhausted; only structural changes — fewer
pixels through a codec, fewer codec crossings, no files — can beat it.**

Two measurement footnotes that shrink the target further. (a) The bench
corpus is 2481 px wide against the 2480 default cap, so **every bench file
pays a full 8.7 MP Triangle resample to shave 1 px (0.04%)**. Real corpora
sized at exactly the cap skip the resample via the `tw != img.width()` guard
(`main.rs:507`) — the timed 1.37% overstates production load cost wherever
inputs sit at the cap. (b) On `--gpu` runs the first two `jpeg` ticks are
outliers (154.6 + 362.5 ms: one-time CUDA/nvJPEG init inside the tick plus
WGPU contention); the CPU-run 427 ms is the clean figure — compare walls
(3.50 s GPU best), not GPU ticks, across configs.

## 4. Proposal A (recommend): raw-buffer training path that skips files entirely

Compose score-render → degrade → train batch in-process: degrade consumes an
in-memory RGB8 buffer and returns one (or an f32 working buffer / tensor
view), instead of `decode_input_image(path)` in and JPEG+JSON files out.
What disappears per file: fs read + PNG decode (~20 ms) + maxwidth Triangle
(~36 ms) + final nvJPEG encode (~25–30 ms) + two `fs::write`s + JSON
serialize/write (~2–5 ms) ≈ **~90–100 ms/file ≈ ~950 ms thread-time ≈
~2.3% wall** on this box — the entire remaining load/write ceiling, the only
proposal that captures all of it. The in-pipeline round-trip stays (fidelity
effect, §5 of the requirements it feeds). Two larger uncounted upsides sit
outside photo-degrade: score-render-side PNG **encode** of 8.7 MP frames
(~hundreds of ms, slower than decode) also vanishes, and stored-warehouse
bytes go to zero for online augmentation (nvJPEG already cut stored bytes
2.3x; this cuts the rest).

- Determinism: pure function of the same `(seed, stage, key)` streams; the
  shared ChaCha8 stream is untouched (no draws added/removed — sizing math
  must run identically, only its *source* changes from file dims to buffer
  dims). Same seeds ⇒ same pixels; file goldens stay valid for the file path.
- Contract impact (the real cost): new entry API beside `degrade_file`, e.g.
  `degrade_buffer(RgbImage, file_seed, …) -> (RgbImage, Params)` with `Params`
  returned to the caller (serialize upstream or drop for pure-online use);
  `dataset-pack` stem validation / SHA-256 manifest / DVC layout is bypassed
  by construction — keep the file path for corpus builds, use the raw path
  only for online training. `decode_input_image`'s caps (40k dim, RGB8
  normalization) become the *caller's* precondition; document it.
- Validation: byte-compare `degrade_buffer(decode(x))` vs `degrade_file(x)`
  on bench10 (must be identical — proves the refactor moved no pixels);
  params-field parity check; Otsu ink-F1 vs file path ≥ 0.999.
- Sequencing: do B first — B's helper is reused inside `degrade_buffer`
  (sizing in memory), and B helps the file path that stays.

## 5. Proposal B (recommend, prerequisite-free): f32-direct sizing resample, shared helper

Same waste class as sibling `algo-rotation-downscale.md` §4 (downscale 6b),
applied to the pre-degrade resample: today `img` (u8) → `imageops::resize`
→ f32 `buf` (`main.rs:507-532`, flat_map pass + full-frame Triangle +
  per-pixel collect). Hand-roll the identical separable Triangle weights
  directly producing f32 (weights are public filter math; ~60 lines, test vs
  `imageops` on a ramp to ≤ 1 LSB). Kills the u8 intermediate alloc and one
  full-frame pass: ~56 → ~35 ms/file on bench inputs (**wall ~−0.5%**), more
  wherever inputs sit far above the cap (12 MP phone photos → 2480: the
  resample dominates load, decode is negligible there too).

- Fidelity: strictly more accurate (no 8-bit quantization before the f32
  pipeline). Wash-positive-to-neutral.
- Determinism: LSB-level pixel change vs u8 path (one-time golden
  re-baseline); RNG untouched — resize draws nothing. Keep weight
  normalization exact (rows sum to 1.0 in f32).
- Validation: `framing_never_cuts_notation`-style tests green (dims math
  unchanged), Otsu ink-F1 ≥ 0.98 vs current outputs.

## 6. Proposal C (conditional micro): snap-to-cap epsilon for near-identity resamples

Skip the Triangle pass when the computed target is within ε (e.g. 0.5%) of
native dims. On the bench corpus (2481 → 2480, §3a) this removes the whole
~36 ms/file resample ≈ **~0.9% wall there**; on exactly-at-cap corpora it
fires never (guard already skips); on phone-photo corpora (12 MP → 2480) it
fires never. So: pure bench/corpus-cluster win, zero production-wide gain.

- Contract impact: outputs differ from the exact-cap pipeline (near-identity
  ≠ identity; staff edges shift sub-LSB) — golden re-baseline plus a
  `maxwidth_snapped: bool` params flag so pack/provenance can distinguish.
  The `(seed, stage, key)` stream is unaffected (sizing draws nothing), but
  every downstream stage sees slightly different pixels by design.
- Recommendation: land **only** if a production corpus clusters within ε of
  the cap (measure first: log `|tw−w|/w` histogram for one pack run — free,
  no behavior change). Otherwise the flag + re-baseline cost exceeds a win
  that B already halves.

## 7. Proposal D (negative result — do NOT do): direct-to-target-size decode

No PNG fast path exists (filtering mandates full decode — information-theoretic,
not a missing optimization). JPEG DCT-scale decode (1/2, 1/4, 1/8) exists only
in libjpeg-turbo, not in the `zune-jpeg` dep; k ≈ 1.0 on the maxwidth path
(2481 → 2480) and k = 0.41 on the train path match no DCT fraction
(sibling §6 already rejected it there at ceiling ~1.3%), and 1/2-decode +
upscale would trade a second resample for worse quality. Adding a C dep +
JPEG-only branch for a ceiling of ≤ 1.37% (the whole tick, resample included,
which scaled decode cannot even remove) is negative value. Revisit only if
inputs go JPEG **and** target k lands exactly on 1/2 or 1/4 **and** the load
tick ever exceeds ~5% of profile.

## 8. Recommendation order

1. **A** (raw-buffer path): only proposal that captures the whole ~2.3%
   load+write ceiling plus the score-render-side encode and zero-warehouse
   upsides; enables online augmentation. Cost is API/contract work, not pixels.
2. **B** (f32-direct sizing): small, strict-accuracy, helps both the file path
   that stays and A's in-memory sizing. Do first (A reuses it).
3. **C** (snap epsilon): only after measuring a real corpus histogram; bench-only
   win otherwise. Never without the params flag.
4. **D**, turbo/pinned/cached-params micro-opts: rejected with arithmetic above;
   the last two are sub-0.5% combined — evidence of exhaustion, not a roadmap.

Realistic total: A + B remove ~1050 ms of 41.1 s thread-time ⇒ **wall ~−2.5%**
CPU file path equivalent (4.77 → ~4.65 s / 10 pp), larger on I/O-bound farm
shards where fs + PNG-encode costs dominate, and unbounded storage savings on
the online path. No new deps, `(seed, stage, key)` contract intact throughout.
