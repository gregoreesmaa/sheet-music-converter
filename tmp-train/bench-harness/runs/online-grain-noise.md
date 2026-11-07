# Online research: faster grain + sensor-noise stages (GPU hash-stream path)

Date: 2026-10-25. Assignment: stages grain + sensor noise (RNG-heavy Gaussian
fields, ~15% + ~8.8% of wall). Current best: 3.50 s / 10 full pages
(2481x3507) on RTX 4080 SUPER, CUDA 13.3 installed. Read-only research; no
source edits. Repo paths below are relative to repo root unless noted.

## 1. Current repo implementation (read, not summarized second-hand)

CPU path (`data-gen/photo-degrade/src/`):

- `main.rs:1564` `fn gauss(rng)` — Box-Muller over two `ChaCha8Rng`
  `gen_range` draws: `(-2*ln u1).sqrt() * cos(2*pi*u2)`. Direct (legacy) loops
  call it per channel: grain loop `main.rs:575` (`px[c] += gauss()*sigma +
  warm[c]`), noise loop `main.rs:1445` (`*v += gauss()*noise_sigma`).
- `--fast-banks` path (`banks.rs:42-68`): one 256x256 Gaussian bank per stage
  (`generate_gauss_bank`, Box-Muller, keyed by `(file_seed, stage_tag)` via
  `bank_seed`, `banks.rs:33-38`) + uniform bank for speckle; apply loops
  (`banks.rs:80-141`) tile with two `%`-modulos per element. Bank build is
  ~65 k samples vs 26.1 M samples/page/stage (~0.25%).
- Per-page arithmetic: 2481x3507 ~= 8.70 Mpx, x3 channels = **26.1 M Gaussian
  samples per stage**, x2 stages = 52.2 M. Direct cost measured previously at
  ~18-22 ns/gauss (see `runs/algo-grain-noise.md` for the ledger).

GPU path (`data-gen/degrade-gpu/src/gpu.rs`, `--gpu`):

- `NOISE_SHADER` (`gpu.rs:1491-1527`): per pixel, **6x `hash01`** taps
  (seed^x*374761393^y*668265263^n*2246822519, mul-xor-shift — a Wang-hash
  family mixer) + **3x (log, sqrt, cos)** Box-Muller, one Gaussian per channel.
- `GRAIN_SHADER` (`gpu.rs:1268-1308`): **8x `hash01`** + same 3x
  (log, sqrt, cos) + warm tint + speckle (2 more taps on hit).
- Keyed by `(seed, x, y, tap)` — stateless, deterministic per backend; pixels
  differ from CPU ChaCha by design (`gpu_backend.rs:9-12`, `backend` params
  field). Resident-chain mode (`chain.rs`) keeps buffers on device, so these
  kernels are ALU-bound, not bandwidth-bound — transcendental count is the
  lever.

Why it is slower than SOTA: (a) Box-Muller spends ~2/3 of its cost in `log` +
`sqrt` + `cos` (~30-50 cycles/sample on CPU, comparable weight in WGSL where
transcendentals are multi-cycle special-function ops); (b) the hash is a
Wang-style mixer, which Jarzynski & Olano's JCGT study found is Pareto-
dominated (see S2 below) — same-or-cheaper hashes exist with far better
statistics; (c) 6-8 hash taps + 9 transcendentals per pixel per stage is ~2x
the ALU a CLT construction needs (see proposal).

## 2. SOTA web findings (measured vs marketing separated)

- **S1. cuRAND Philox4_32_10 is the fastest counter-based GPU RNG.**
  NVIDIA documents Philox as counter-based (no per-thread state in global
  memory; each thread computes 4 numbers at once) and ships throughput tables
  in the cuRAND Library PDF "Testing" chapter
  ([CUDA 13.3 cuRAND PDF](https://docs.nvidia.com/cuda/archive/13.3.0/pdf/CURAND_Library.pdf)).
  Independent check: VecRNG/CUDA measurements report cuRAND's Philox host-API
  path ~5x faster than a vectorized CPU-SIMD Philox on 1e7 doubles
  ([MDPI Computation 2021](https://www.mdpi.com/2079-3197/9/12/142/html)).
  A secondary source cites 145.3 GB/s for a Feistel/counter construction on an
  older NVIDIA GPU ([Cracking Chaos PDF](https://github.heygears.com/1nfocalypse/Cracking-Chaos/raw/refs/heads/main/Cracking_Chaos__Making__Using__and_Breaking_PRNGs.pdf))
  — **reported, old hardware, treat as directional not quotable for 4080 SUPER.**
  Device-side `curand_uniform4`/`curand_normal2` are the vectorized entry
  points ([cuRAND 11.3 PDF notes `normal2` as the efficient pair form](https://prx.oniket.workers.dev/:443/https/docs.nvidia.com/cuda/archive/11.3.1/pdf/CURAND_Library.pdf)).
  Verdict: cuRAND-class counter RNG is the ceiling, but reaching it from this
  pipeline means CUDA kernels + CUDA/WGPU interop — a framework swap, not a
  shader edit. Runner-up, not the pick.
- **S2. Default GPU hash should be PCG, not Wang — Pareto frontier.**
  Jarzynski & Olano, "Hash Functions for GPU Rendering" (JCGT, via
  [ReedBeta summary](https://www.reedbeta.com/blog/hash-functions-for-gpu-rendering/)):
  across perf (quad-render time) x quality (BigCrush failures), the 32-bit PCG
  hash (`state = input*747796405+2891336453; word = ((state>>((state>>28)+4))
  ^state)*277803737; return (word>>22)^word`) dominates the Wang hash the repo
  uses — slightly faster, much better statistics. Measured paper data, not
  marketing. Cheap, drop-in quality upgrade for every `hash01` tap.
- **S3. Gaussian-without-transcendentals: sum-of-uniforms (Irwin-Hall / CLT).**
  Standard result: sum of n uniforms ~= Gaussian; n=4 is already visually
  indistinguishable from normal
  ([John D. Cook, sums of uniforms](https://www.johndcook.com/blog/?p=1491));
  the general CLT(k) construction and Kabal's warped-sum refinement are
  catalogued with code ([Oupc random notes](https://peteroupc.github.io/randomnotes.html)).
  Cost per Gaussian: 4 cheap uniform draws + 3 adds + 1 scale — zero `log` /
  `sqrt` / `sin` / `cos`. Known exact moments: IH4 has mean 2, var 1/3, so
  `g = (u1+u2+u3+u4-2)*1.7320508` is unit-variance; kurtosis 2.4 vs 3.0 and
  bounded support ±3.46 sigma vs Box-Muller's unbounded tails.
- **S4. DALI / kornia / NPP: exist, but wrong framework.**
  DALI documents `noise.gaussian` on CPU and GPU
  ([DALI 1.24 op docs](https://docs.nvidia.com/deeplearning/dali/archives/dali_1_24_0/user-guide/docs/operations/nvidia.dali.fn.noise.gaussian.html));
  kornia is a differentiable Kornia/PyTorch augmentation library
  ([Kornia survey](https://ar5iv.labs.arxiv.org/html/2009.10521));
  no direct NPP single-call Gaussian-noise image kernel could be confirmed.
  All require Python/CUDA-framework runtimes and carry no (seed,stage,key)
  determinism contract — incompatible with the std-only/WGPU pipeline.
  Rejected as swaps; useful only as cross-checks of the "fused GPU noise
  kernel" shape, which the repo already has.
- **S5. OpenRAND (header-only Philox) matches cuRAND without device state**
  ([LibHunt OpenRAND vs kompute](https://www.libhunt.com/compare-OpenRAND-vs-kompute)):
  ~50-line Philox core, performance at/above cuRAND because it avoids
  `curandState` traffic. Corroborates the "counter/stateless RNG wins on GPU"
  direction the repo's hash streams already exploit — the remaining gap is
  purely the Box-Muller transcendentals, i.e. S3.

## 3. Proposal (single best swap)

**Replace Box-Muller with Irwin-Hall-4 over a PCG hash in `GRAIN_SHADER` and
`NOISE_SHADER` (fused where the chain already dispatches them back-to-back).**

Per-pixel per-stage ALU, noise shader today vs proposed:

| op | today (BM) | proposed (IH4+PCG) |
|---|---|---|
| hash taps | 6x Wang-style | 12x PCG (4 uniforms x 3 channels) |
| transcendentals | 3x log + 3x sqrt + 3x cos | 0 |
| other ALU | ~6 mul/add | ~9 adds + 3 scales |

Hashes are ~3 integer ops each; transcendentals are tens of cycles each
(CPU: BM's ln+sqrt+cos ~= 2/3 of the ~20 ns/sample; WGSL special-function
ops are similarly the long pole). Net: kernel ALU falls ~2-3x on both
shaders. Grain keeps its warm-add + speckle taps unchanged (same taps,
same thresholds — speckle statistics untouched).

Gain arithmetic (against the 3.50 s / 10 pages best, grain 15% + noise 8.8%
= 23.8% ~= 0.83 s for the pair): 2-3x on the pair's ALU ~= save ~0.4-0.55 s
**-> ~2.95-3.10 s / 10 pages (~12-16% wall)**. Multiplies with, not instead
of, the in-flight CPU bank work (P1/P2 in `algo-grain-noise.md` target the
CPU path; this targets the GPU path that the 3.50 s best already uses).

Fidelity risk: **low-medium**. (1) Tails bounded at ±3.46 sigma and kurtosis
2.4 vs 3.0 — but at sigma 2-14 LSB on 0-255 with `clamp`, the bound binds
only far out; downstream is downscale -> luma -> Otsu, which is blind to
tail shape at these amplitudes. (2) Values WILL differ from current
hash+BM outputs (same distribution family, different stream) — record under
the existing `backend` params-field precedent (suggest `noise_gen:"ih4"` /
bump the gpu hash-stream id), never silently. Gates before default-on:
flat-field mean/std + a KS test vs Box-Muller at the two production sigmas;
lag-256 autocorrelation flat (tiling/period check per section 4 of
`algo-grain-noise.md`); converter ingest PASS 10/10; Otsu-thresholded staff
line survival on one Lieder page. Determinism contract fully preserved:
every tap stays a pure function of (seed, x, y, n) with n extended 6/8 ->
12 — same key derivation, no shared-stream draws, no cross-file state.

Why not the alternatives: full cuRAND/CUDA port (S1) has a higher ceiling
but needs CUDA kernels + CUDA<->WGPU buffer interop and breaks the WGPU-only
`degrade-gpu` crate shape — months-scale risk for what is at most another
~0.3 s; DALI/kornia/NPP (S4) import a Python/CUDA framework for a kernel the
repo already owns; luminance-factored single-draw noise (P4 in
`algo-grain-noise.md`) correlates channels and needs a detector-parity gate.

## 4. Unresolved / explicitly not verified

- Exact WGSL transcendental vs integer-op cycle ratio on RTX 4080 SUPER —
  projected 2-3x from CPU-side ratios and published SFn costs; confirm with
  one `chain` micro-bench (IH4 shader vs current, same dispatch).
- Whether `chain.rs` dispatches grain and noise adjacently enough to fuse
  into one kernel launch (would additionally save one dispatch + one
  resident round-trip); needs a read of `chain.rs` dispatch order.
- cuRAND-on-4080-SUPER GB/s numbers for S1 — vendor tables are older GPUs;
  now measurable locally with CUDA 13.3 installed (see S1 links).
