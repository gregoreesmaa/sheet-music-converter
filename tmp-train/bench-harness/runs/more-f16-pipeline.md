# Half-precision (f16) pipeline for the photo-degrade GPU path

Date: 2026-10-25. Machine: Windows 11, Ryzen 7 7800X3D, RTX 4080 SUPER 16 GB.
Scope: can the `degrade-gpu` WGSL kernels + `chain_full` residency move from
f32 to f16 storage, what breaks, and what wall-clock gain to expect.
Read-only research - no source edits. Code refs are to the current tree.
Probe: `D:\tmp\f16probe` (throwaway, outside the repo), wgpu 30.0.1,
Vulkan backend, live on this machine.

## 1. Verdict up front

**Feasible, low-risk, small end-to-end gain.** Store pixels as f16, compute
everything in f32 (convert on load/store). Measured live on this RTX 4080
SUPER: `SHADER_F16` is advertised, a device with the feature requests
cleanly, and an `enable f16` compute shader with `array<f16>` storage
compiles and runs. Expected result: all buffer traffic halves (104 MB/page
-> 52 MB, resident 3x141 MB -> 3x70 MB), pixel error vs f32 stays <= ~0.06
LSB (far below the u8 output quantization of 0.5), Otsu/food-chain
downstream unaffected. Expected wall gain is only **~2-5% end-to-end**
(~10-25 ms/page off ~430 ms), because the path is submit/ALU-bound, not
bandwidth-bound. The larger prize is **VRAM footprint** (multi-file thread
scaling headroom), not speed. Do it only together with another GPU change,
or when VRAM pressure bites.

## 2. Q1 — WGSL f16 support on RTX 4080 SUPER via wgpu 30.x

### 2.1 Short answer: yes, on both backends wgpu can pick on Windows

- `SHADER_F16` (`shader-f16`) is a **web and native** feature in
  wgpu-types 30.0.1 (`registry/.../wgpu-types-30.0.1/src/features.rs`,
  `const SHADER_F16`, "Supported Platforms: Vulkan, Metal, DX12, WebGPU").
  Shaders opt in with `enable f16;` before any global item; f16 is allowed
  in storage buffers, uniforms, and locals — **not in immediates** (use
  explicit `f16(...)` conversions, not bare literals, in const positions).
- DX12 (`wgpu-hal-30.0.1/src/dx12/adapter.rs:582`): advertises `SHADER_F16`
  iff `Native16BitShaderOpsSupported` is true. Ada (SM 8.9, DX12 Ultimate)
  supports native 16-bit ops. `dx12/shader_compilation.rs:416-418` passes
  `-enable-16bit-types` to DXC when the feature is requested (dynamic or
  static DXC).
- Vulkan (`wgpu-hal-30.0.1/src/vulkan/adapter.rs:437-449,1254-1293`):
  wires `SHADER_F16` to `VK_KHR_shader_float16_int8` (core in Vulkan 1.2)
  plus `VK_KHR_16bit_storage` (core in 1.1). NVIDIA's Vulkan driver exposes
  both on Ada.

### 2.2 Verified live on this machine (2026-10-25, throwaway probe)

wgpu selected the **Vulkan** backend for the RTX 4080 SUPER here:

- `adapter.features().contains(SHADER_F16)`: **true**
- `request_device` with `required_features = SHADER_F16`: **ok**
- `enable f16` compute shader, `array<f16>` storage read/write: **compiles
  and runs, correct results**
- DX12 was not probed (adapter selection picked Vulkan), but the hal code
  path above shows the same gate; risk is low.

### 2.3 Caveats

- Requesting the feature changes `try_new`/`request_device`: on a machine
  whose adapter lacks it, device request **fails** — keep the current
  fallible constructor and fall back to the f32 pipeline (or CPU) when the
  feature is absent. Never unconditionally require it.
- Naga const-evaluator has a known f16 limitation (upstream
  gfx-rs/wgpu#4507, surfaced via Mozilla's shader-f16 Windows testing):
  keep f16 out of `const`/`override` arithmetic; convert runtime values
  only. Our shaders have no const float arithmetic today, so this is a
  non-issue as long as it stays that way.
- `half` 2.7.1 is already in `data-gen/degrade-gpu/Cargo.lock` (transitive
  via naga) — promoting it to a direct dependency for host-side f32<->f16
  conversion is frictionless. `bytemuck` already casts `[u16]` slices.
- Fallback without the feature exists if ever needed: WGSL core
  `pack2x16float`/`unpack2x16float` need no feature. But RGB triples pack
  awkwardly into `u32`s (3x16 b = 1.5 words/px); the padded `vec4<f16>`
  variant costs 8 B/px (only a 33% saving). The feature path
  (`array<f16>`, 6 B/px, full 50%) is strictly better — use the feature,
  fall back to f32, skip the packed middle ground.

## 3. Q2 — which stages lose fidelity at f16 (quantified vs 0..255 px)

Ground facts about f16: 1 sign + 5 exp + 10 mantissa bits. Integers up to
2048 are **exact**. ulp(255) = 0.125, ulp(128..256) = 0.125,
ulp(3508) = **2.0**. u8 output quantizes at 0.5 LSB, so any error < ~0.1
LSB is invisible downstream (and Otsu/binning downstream of u8 sees
nothing at all). The probe confirmed: all 256 integer values 0..255
round-trip through f16 storage **with zero error**; fractional values err
<= 0.025 at pixel scale (measured 0.05 on a 2x+1-amplified compute test,
i.e. <= 0.025 unamplified).

Per-stage analysis (`data-gen/degrade-gpu/src/gpu.rs` shaders):

### 3.1 Storage only: every stage is safe (error <= 0.0625 LSB)

Pixel values live in [0, 255]. Storing any value in that range as f16
rounds by at most half an ulp: <= 0.03125 below 128, <= 0.0625 below 256.
That is ~8-16x below u8 quantization. So **f16 storage is essentially
lossless for this pipeline** as long as computation stays f32. The only
real question is what must NOT be computed in f16:

### 3.2 MUST stay f32: warp coordinates (resample/bend/lens/rotation/CA)

`RESAMPLE_SHADER` (line 38-40), `BEND_SHADER` (161-215), `LENS_SHADER`,
`CA_SHADER` all compute source coordinates up to 3508 in magnitude. f16
ulp at 3508 is **2.0 px** — coordinates would quantize to a ~2 px grid and
staff lines (~3 px thick) would visibly jump. Catastrophic. Coordinates,
inverse-map matrices, `floor`/`fract` splits, and bilinear weights
**must be computed in f32** (load f16 -> `vec3<f32>` on tap, do the math,
convert back only on store). Same for `MOTION_SHADER` tap accumulation
indices (they are integer; fine either way, but keep f32).

### 3.3 SHOULD stay f32: accumulators (blur, motion) — cheap insurance

- `BLUR_SHADER` (line 1475): `acc` sums up to (2r+1)^2 taps, radius
  r = ceil(3σ), σ <= 3.0 (tilt branch, `main.rs:1244`) so r <= 9,
  <= 361 taps. Worst case all-white: acc ≈ 255 x norm, norm ≈ 2πσ² ≈ 57,
  acc ≈ 14,500 << 65,504 (no overflow). But f16 ulp at 14,500 is **8.0**,
  and the small corner taps (weight ~1e-5 x 255 ≈ 0.004) would be
  absorbed once acc grows — dropped tail mass is ~0.1% of norm (~0.25
  LSB error). Tolerable, but f32 accumulation costs nothing (registers)
  and keeps the bit-exact-vs-CPU story. Note the loop already adds
  smallest-first (corner to center), which is the right order for either
  precision.
- `MOTION_SHADER` (line 1551): box sum of <= 2r+1 taps of values <= 255;
  acc <= ~41 x 255 ≈ 10,455, ulp 4-8. Same verdict: accumulate in f32.
- `NOISE_SHADER` / `GRAIN_SHADER` (chain.rs:116-139): per-pixel
  `src + g*sigma (+warm) - dd`, then clamp. No accumulation across
  pixels; f16 arithmetic error ~1e-3 LSB — irrelevant next to sigma 2-14
  of actual noise. Either precision fine; f32 is free, keep it.
- Transcendentals (`sin`/`exp`/`log`/`sqrt` in bend/paper/grain/noise,
  `smoothstep`/`pow` in paper water ring): keep in f32. On NVIDIA, f16
  transcendentals are emulated (slower than f32 SFU) — f16 compute would
  be a pessimization here, not just a fidelity question.

### 3.4 MUST stay u32/f32: hashes and seeds

`hash01` (gpu.rs:1500, chain.rs:108) does `u32` multiply/xor/shift
mixing, then `f32(h) / 4294967295.0`. A u32 hash value does not fit in
f16 at all; the existing `f32(h)` rounding is load-bearing for
CPU-parity of the stream. Keep the hash in `u32`/`f32` exactly as-is;
only its *output* (already f32) feeds pixel math. Same for
`bitcast<u32>(prm.a.y)` seed unpacking — uniforms stay f32/u32 (they are
64 B; converting them saves nothing).

### 3.5 Otsu/u8-downstream note

The pipeline ends in u8 (`clamp_buf`, JPEG/quantize). f16 store error
(<= 0.0625) is 8x below the 0.5 rounding step, so the u8 pixels are
bit-identical to the f32 pipeline except where an f32 value lands within
0.0625 of a .5 rounding boundary — expect isolated single-LSB flips at a
rate of roughly (0.125/1.0) ≈ 12% of pixels worst case, each +-1. The
`main.rs:107` comment already records ink-F1 > 0.993 at noise sigma 10;
a +-1 LSB dither is two orders of magnitude below that noise floor. Otsu
thresholds and staff-line geometry are unaffected.

## 4. Q3 — mixed-precision design (f16 storage + f32 compute)

Recommended shape — minimal diff, all traffic halves, zero ALU risk:

1. **Buffers**: `array<f32>` -> `array<f16>` for `src`/`dst` in all 10
   shaders (`RESAMPLE`, `PAPER`, `NOISE`, `LIGHTING`, `MOTION`, `CA`,
   `GRAIN`, `BEND`, `LENS`, `BLUR`) and in `run_pointwise`, `run_device`,
   `chain_full` (`up`/`ping`/`pong`), `sepblur.rs`, `sparse.rs`,
   `chain.rs` resident executor. Keep the `x3` RGB-interleaved indexing —
   no layout change, no stride risk (`array<f16>` stride is 2; avoid
   `vec3<f16>` storage, whose padding rules add risk for no benefit).
2. **Shaders**: add `enable f16;` to each shader prologue; change
   `tap()` to `return vec3<f32>(vec3<f16>(...))` (load + widen once per
   tap); keep every subsequent line `f32` as today; narrow on store
   (`dst[i] = f16(out.x)` — implicit conversion also works but explicit
   is grep-able). Uniform structs (`Dims`, `Params`/`Lit`/`Nse`/...)
   stay `vec4<f32>` — 64 B, no saving, no churn in the `[f32; 16]`
   packing all call sites share.
3. **Host** (`gpu_backend.rs`, `gpu.rs` entry points): convert
   `&[f32]` -> `Vec<u16>` via `half::f16::from_f32` on upload,
   `half::f16::to_f32` on download. Conversion cost: 26 M x
   vectorizable casts per page, ~ms on CPU, parallel with GPU work.
   Public signatures (`&[f32]` in, `Vec<f32>` out) do not change —
   readers/writers and the `(seed, stage, key)` contract are untouched.
4. **Gating**: request `SHADER_F16` in `try_new`; if the adapter lacks
   it, fall back to the existing f32 path (same code, second set of
   shader strings or a `precision` flag at pipeline creation). Record
   `"backend": "gpu-f16"` in params JSON — the existing bit-exactness
   proofs (`chained_is_bit_exact`, `shared_chain_bit_exact_vs_separate`)
   remain f32-only by design; add f16 determinism (same seed -> same
   bytes) plus CPU-parity tolerance (mean abs err < 0.25 LSB) tests.
5. **Do NOT convert**: coordinates, accumulators, transcendentals,
   hashes, seeds, uniforms (see 3.2-3.4). This is a storage-only change;
   any f16 arithmetic is opt-in later, per-kernel, with proof.

Estimated diff: ~10 shader prologues + `tap()`/`store` lines, buffer-size
halving at ~6 allocation sites, 2 host conversion helpers, feature
request + fallback, ~3 tests. No on-disk naming/layout changes.

## 5. Q4 — wall-gain arithmetic (measured, not modeled)

Baseline (AGENTS.md): fused GPU 4.3 s vs CPU 5.4-5.5 s per 10 full pages
at release, i.e. **~430 ms/page GPU**, ~110 ms/page saved vs CPU.

### 5.1 Page and traffic inventory (from code)

- Page buffer: 2480 x 3508 x 3 x 4 B = **104.4 MB f32** (52.2 MB f16).
  Rotated canvas <= ~1.35x => <= ~141 MB f32 resident.
- `chain_full` (gpu.rs:756-774) allocates `up` + `ping` + `pong` at nmax:
  **~423 MB f32 -> ~211 MB f16** per call alive at once.
- Per file (current `--gpu` path, gpu_backend.rs:105-120): two `chain`
  calls (pre/post CPU framing seam) = 2 uploads + 2 downloads ≈
  **~450-500 MB** PCIe traffic f32, ~225-250 MB f16.

### 5.2 Measured transfer rate (probe, this machine, Vulkan)

4x upload+copy+download round-trips of a page-size buffer:
f32 104 MB: 63.2 ms total (13.2 GB/s effective);
f16 52 MB: 19.4 ms total (21.5 GB/s effective).
Per-round-trip saving ≈ **~11 ms**; per file ≈ **~20 ms** (2 round-trips).

### 5.3 End-to-end expectation

~20 ms saved off ~430 ms/page ≈ **~4-5% end-to-end** (range 2-5% allowing
for submit/sync overhead differences across runs). Sanity check against
the alternative hypothesis: kernel VRAM traffic (8 stages x read+write x
~100 MB ≈ 1.6 GB at ~736 GB/s) is ~2 ms — negligible either way; grain
ALU (7 u32-hashes + sqrt/log/cos per px) is unchanged by a
storage-only conversion. So the gain is bounded by the PCIe-transfer
fraction, exactly as measured. Halving compute (packed `vec2<f16>` ALU)
is NOT recommended: the hot kernels are transcendental-bound, and f16
transcendentals on NVIDIA are emulated — likely slower.

### 5.4 Where f16 actually pays

- **VRAM footprint**: 423 -> 211 MB alive per in-flight file. With N
  worker threads sharing one `GpuContext`, peak committed VRAM drops by
  ~200 MB x N — headroom for more threads / larger pages on the 16 GB
  card, and less allocator pressure per file.
- **Host staging**: map/read buffers halve too (host RAM bandwidth,
  less page-cache churn in directory runs).
- **Compounding**: every future stage moved into the resident chain
  inherits the halved traffic for free.

## 6. Precedents for half-precision image work

- **OpenEXR "half"** (ILM/Academy Software Foundation): 16-bit float is
  the default production pixel type for VFX — 10-bit mantissa gives 1024
  steps per stop, judged sufficient for film. Our use is far less
  demanding (LDR 0..255, u8 output).
  ([tech intro](https://openexr.com/en/rb-3.1/TechnicalIntroduction.html):
  "Conversions from float to half round the mantissa to 10 bits...
  Conversions from half to float are lossless.")
- **Apple Core Image / Metal**: the OS image pipeline computes in half
  float throughout (16-bit framebuffers); mobile GPUs (Arm/Mali/Adreno)
  do most fragment ALU in fp16 ("mediump") — same storage-cheap,
  compute-careful split recommended here.
- **WebGPU `shader-f16`** itself: shipped in Chrome 120 (Dec 2023),
  enabled on Linux/NVIDIA in Chrome 155-156; Construct's engine
  auto-selects an `f16or32` alias type for shaders when the feature is
  present — i.e. the ecosystem already treats f16 as an opportunistic
  storage/ALU optimization with f32 fallback, exactly the gating in §4.
- **ML image-adjacent**: quantized diffusion/LLM image pipelines run
  activations in fp16/bf16 with fp32 accumulators — the same
  narrow-store/wide-accumulate pattern as §4.

## 7. Suggested next step (not done here)

If VRAM or throughput pressure justifies it: implement §4 as
`backend = "gpu-f16"` behind a `--gpu-f16` flag (or auto-select when
`SHADER_F16` is present), reusing every existing kernel line except
prologues/taps/stores; add the determinism + tolerance tests from §4.4;
re-run the 10-page bench to replace the §5 estimate with a measurement.
Keep the f32 path as the reference for the bit-exact proofs.

## Sources

- Pinned toolchain evidence (this tree's cargo registry):
  `wgpu-types-30.0.1/src/features.rs` (`SHADER_F16`, web+native,
  Vulkan/Metal/DX12/WebGPU),
  `wgpu-hal-30.0.1/src/dx12/adapter.rs:582` (Native16BitShaderOpsSupported
  gate), `dx12/shader_compilation.rs:416-418` (`-enable-16bit-types`),
  `vulkan/adapter.rs:437-449` (float16_int8 + 16bit_storage wiring).
- Live probe 2026-10-25, RTX 4080 SUPER, Vulkan: SHADER_F16 advertised,
  device ok, `array<f16>` compute ok, integer 0..255 exact, transfer
  13.2 GB/s (f32) vs 21.5 GB/s (f16) effective on page-size buffers.
- [WGSL spec: f16 enable-extension](https://www.w3.org/TR/2024/CR-WGSL-20241219/)
  (`enable f16`, `shader-f16` feature gate).
- [WebGPU Chrome 155-156 update](https://developer.chrome.com/blog/new-in-webgpu-155-156)
  (shader-f16 on Linux/NVIDIA).
- [gpuweb issue #2512: FP16 design constraints](https://git.jl-k.com/gpuweb/gpuweb/issues/2512)
  (D3D12 SM6.2 + Native16BitShaderOpsSupported; Vulkan optional 16-bit
  access; Metal universal).
- [OpenEXR half technical intro](https://openexr.com/en/rb-3.1/TechnicalIntroduction.html)
  (10-bit mantissa production-image precedent).
- [AIcassandra: WebGPU f16 + subgroups for LLM inference](https://www.aicassindra.com/blogs/gpu/gpu_webgpu.html)
  ("accumulations should stay in f32" — same rule as §3.3).

