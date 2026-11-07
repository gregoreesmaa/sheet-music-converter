# Codec stage (PNG decode + JPEG encode): SOTA survey + exhaustion verdict

Assignment: stages PNG decode + JPEG encode (now nvJPEG + zune, ~1-2% of wall,
declared exhausted). Current best: 3.50 s per 10 full pages (2481x3507) on RTX
4080 SUPER, CUDA 13.3. Goal: confirm-or-overturn the exhaustion verdict with
numbers, and name the single best swap if one exists.

Verdict up front: **CONFIRM exhausted.** No codec swap moves the 3.50 s wall
by more than ~1% (~20-50 ms per 10 pages), because the stage is only 35-70 ms
to begin with. The single best remaining swap is not a faster codec at all: it
is decoding each clean input PNG **once** and fanning the bytes out to N seeded
variants in memory (plus persistent nvJPEG device buffers), which removes
redundant work with zero fidelity risk. Expected gain: ~0.5-1% of wall.

## 1. What the repo does today (read from source)

- Input load (`data-gen/photo-degrade/src/main.rs`, `decode_input_image`, ~line
  1599): PNG via `zune-png` (`PngDecoder`), JPEG via `zune-jpeg`, anything else
  rejected; every depth/layout normalized to RGB8 (`rgb8_from_components`).
  Called once per output file (`degrade_file`, ~line 488).
- Output encode (`encode_jpeg_bytes`, ~line 1676): GPU first via the
  `data-gen/jpeg-nv` crate (`encode_rgb_jpeg`: one nvJPEG handle per process,
  one encoder state per thread, NULL-stream synchronous calls, `cudaMalloc` +
  H2D + `nvjpegEncodeImage` + retrieve-per-bitstream per file), CPU fallback to
  `jpeg-encoder` with SIMD. Same quality number either way; bytes may differ.
  Params record `codec: "nvjpeg"` (verified in a real params file:
  `runs/big10-nvjpeg-gpu/ds0001-1_degraded_params.json` carries
  `"codec": "nvjpeg"`, output 1698x2412 q61).
- Deps (`data-gen/photo-degrade/Cargo.toml`): `zune-jpeg 0.5.15`,
  `zune-png 0.5.2`, `jpeg-encoder 0.7.1` with `simd`, local `jpeg-nv`.
- zune is already the right CPU family: `zune-jpeg` is "1.5-2x faster than
  `jpeg-decoder` and on par with libjpeg-turbo" (author's announcement), and
  with experimental SIMD IDCT/colorspace "as fast, or in places even faster,
  than libjpeg-turbo/mozjpeg, even on 4k images". So the CPU fallback is
  already at parity with the fastest CPU baseline; swapping CPU codecs can only
  reshuffle single-digit percents of a 1-2% stage.

Why this is already near the ceiling: a full page is 2481x3507x3 = 26.1 MB
raw. Published libjpeg-turbo encode throughput is ~38.5 MPix/s
(EPFL measured benchmark), i.e. ~8.7 MPix needs ~225 ms single-thread; across
16 threads and 10 files that is tens of ms — exactly the observed 1-2% order.
The repo's measured per-stage table (`BENCH.md`) shows `jpeg` at 29-39 ms per
3 small pages on the GPU path. There is simply almost nothing left to take.

## 2. SOTA survey (measured vs marketing separated)

### 2a. Batched nvJPEG encode — does not exist as an API

- The classic nvJPEG public API has **single-image encode only**
  (`nvjpegEncodeImage(handle, state, params, ...)`); batching
  (`nvjpegDecodeBatched`, `-b 32 -pipelined -batched`) is **decode-only**.
  The docs enumerate "single image and batched image decoding" while the
  encoding section shows only the per-image call
  ([nvJPEG docs](https://docs.nvidia.com/cuda/nvjpeg),
  [PDF 12.5](https://docs.nvidia.com/cuda/archive/12.5.0/nvjpeg/index.html)).
- Throughput scaling for encode therefore comes from **concurrent streams /
  states**, which the repo already exploits (one encoder state per worker
  thread). There is no `nvjpegEncodeBatched` symbol to switch to — this avenue
  is closed by API absence, not by effort.
- Successor path: **nvImageCodec** is NVIDIA's open-source unified codec with
  true batch encode/decode of variable-shape images, resource reuse
  (`Image`/`CodeStream` pre-allocation), and Torch DataLoader integration
  ([GitHub](https://github.com/NVIDIA/nvImageCodec),
  [reuse-resources sample](https://docs.nvidia.com/cuda/nvimagecodec/samples/reuse_resources.html)).
  It is the correct answer to "batched GPU codec" — but see 2e for why it still
  does not move this wall: it is a Python/C++ training-loader library with no
  Rust binding, and the stage it would accelerate is 35-70 ms.
- Encode backend note: nvJPEG 13.x defines `NVJPEG_ENC_BACKEND_{DEFAULT,GPU,
  HARDWARE}` ([docs](https://docs.nvidia.com/cuda/nvjpeg)) — hardware encode
  where available, CUDA-kernel fallback otherwise. Either way the repo's
  per-file NULL-stream + per-file `cudaMalloc` pattern is the overhead, not
  the kernel math (see 3).

### 2b. GPU-direct PNG — does not exist, for a structural reason

- No vendor ships a GPU PNG decoder: nvImageCodec's own support table lists
  **PNG decode CPU-only, GPU "planned"**; JPEG/TIFF/JPEG2000 get GPU paths
  ([Practical ML benchmark writeup](https://arikpoz.github.io/posts/2025-04-07-fast-image-loading-with-nvidia-nvimagecodec/)).
- Reason: stock PNG IDAT is DEFLATE — serial Huffman bitstream + LZ77
  back-references. "Everybody who implemented a DEFLATE decoder found a
  ceiling... inherently scalar, almost impossible to SIMD the bit-stream"
  ([Blend2D PNG codec notes](https://blend2d.com/blog/png-image-codec.html)).
  Parallel DEFLATE (nvCOMP GDeflate) only works on specially-chunked streams,
  not stock PNG IDAT
  ([GDeflate docs](https://docs.nvidia.com/cuda/nvcomp/gdeflate.html)).
  So PNG decode is CPU-bound by format design; zune-png is already among the
  fastest CPU options. **There is no GPU swap to evaluate.**
- The only way to pay less for PNG decode is to decode fewer times (see 3), or
  to stop accepting PNG input — impossible, since MuseScore exports PNG.

### 2c. DALI external-source zero-copy — right answer to the wrong question

- DALI feeds GPU training directly: `fn.external_source(device='gpu')` removes
  a copy, `device='mixed'` decodes JPEG on GPU
  ([DALI docs](https://docs.nvidia.com/deeplearning/dali/archives/dali_1_48_0/user-guide/plugins/pytorch_dali_proxy.html),
  [serving writeup](https://www.aicassindra.com/blogs/gpu/gpu_image_class_serving.html)).
  Its decoder is nvJPEG under the hood — same kernels as today.
- This pipeline is a **Rust offline generator writing JPEG files to disk**,
  not a Python training loop consuming GPU tensors. There is no GPU-resident
  consumer to zero-copy into; every byte must cross back to host for the file
  write (and for the CPU-resident ink/wear/capture stages anyway). DALI would
  add a Python dependency for zero measurable gain. **No swap.**

### 2d. GPUDirect Storage — irrelevant at this size and OS

- GDS bypasses the CPU bounce-buffer on NVMe-to-GPU transfers, but it targets
  large sequential IO (4 KB alignment requirements, `gds_threshold` minimum
  sizes in KvikIO, Linux/cuFile stack;
  [GDS overview](https://docs.nvidia.com/gpudirect-storage/overview-guide/index.html),
  [KvikIO notes](https://openaimpact.com/news/gpu-direct-python-io-kvikio-cufile-data-flow-insight/)).
- This workload moves ~1-5 MB input PNGs and ~200-600 KB output JPEGs on
  **Windows 11**, is compute-bound (seconds of pixel math vs ms of IO), and
  the bytes must touch CPU regardless (CPU stages, file writes). GDS saves
  nothing here. **No swap.**

### 2e. Claimed numbers, labeled

| Claim | Value | Status |
|---|---|---|
| nvImageCodec 2.18x JPEG loading | 2.18x | **Measured**, but end-to-end (decode+resize+tensor vs OpenCV+PIL on small ImageNet images, incl. inference preprocessing) — decode-only delta is smaller, and there is no Rust binding for this pipeline ([source](https://arikpoz.github.io/posts/2025-04-07-fast-image-loading-with-nvidia-nvimagecodec/)) |
| nvJPEG2000 batched decode 24x vs CPU (8x single + 3x batching) | 24x | **Measured** (NVIDIA blog), but JPEG2000, not baseline JPEG, and batch-of-many-small-images regime ([source](https://developer.nvidia.com/blog/?p=33611)) |
| NVDEC hardware JPEG >3000 fps 1080p @ batch 128 | 3000+ fps | **Marketing** — forum users fail to reproduce with stock samples ([thread](https://forums.developer.nvidia.com/t/nvjpegs-jpeg-encode-performance-on-ampere-a100/202349/19)); decode-only in any case |
| FastVideo CUDA JPEG 100 GB/s on RTX 4090 | 100 GB/s | **Vendor marketing** — in-RAM ideal batch, no independent reproduction found ([source](https://www.fastcompression.com/products/cuda-jpeg.htm)) |
| libjpeg-turbo ~38 MPix/s encode, ~94 MPix/s decode | 38/94 | **Measured** (EPFL benchmark PDF) — the honest CPU yardstick; implies ~100-225 ms single-thread per full page, consistent with the repo's threaded 1-2% |
| zune-jpeg ~= libjpeg-turbo | parity | **Measured** (author benchmarks, SIMD paths) — CPU fallback already optimal |

## 3. The single best swap (and its arithmetic)

**Decode each clean input once; fan out in memory. Keep nvJPEG but with
persistent device buffers.** Two sub-changes, both inside the stage:

1. **Input decode cache (the real win).** `degrade_file` calls
   `decode_input_image` per output file. Under render-once-degrade-many
   (subtask 3: N seeded variants per clean page), the same PNG is decoded N
   times for byte-identical results — input decode involves no RNG. Cache the
   RGB8 per input stem (one 26 MB entry per distinct page; bounded map keyed
   by path+mtime). Saving: (N-1)/N of all PNG-decode time. At N=10, ~90% of
   the decode half of the stage disappears.
2. **Persistent nvJPEG device buffers + non-NULL stream.** Today every file
   pays `cudaMalloc` + synchronous H2D + sync encode + retrieve on the NULL
   stream (see `jpeg-nv/src/lib.rs`, lines ~210-270: alloc, memcpy, encode,
   two-step retrieve, free — all per call). Reuse one device buffer per
   thread (pages are near-uniform size; realloc only on growth) and overlap
   H2D/encode across the worker pool. Saving: the fixed per-file CUDA
   overhead, roughly half the encode half of the stage.

**Gain arithmetic** (upper bound, generous): codec stage = 1.5% x 3.50 s =
~52 ms per 10 pages. Assume decode:encode = 50:50. Swap 1 removes ~90% of 26
ms = ~23 ms. Swap 2 removes ~50% of 26 ms = ~13 ms. Total ~35 ms = **~1.0%
of wall**. This is a hard ceiling: even infinite codec speedup (0 ms stage)
saves only 52 ms = 1.5%. Amdahl's law confirms exhaustion — the remaining
~3.45 s is pixel math, and that is where subtasks 1/2/4/5 already operate.

**Fidelity risk: zero.** Input decode is seed-independent (same bytes in,
same bytes out — cache returns identical RGB8). nvJPEG quality/sub sampling
params stay per-call (quality varies per file by design); only the scratch
allocation changes. Determinism contract (`seed,stage,key`) untouched:
outputs remain bit-identical; `codec` params tag unchanged.

Costs honestly noted: a small boundedRAM cache (~26 MB x distinct pages in
flight) and slightly more complex `jpeg-nv` state handling. No new
dependencies, no Python, no OS-specific IO, no format changes.

## 4. What NOT to do

- Do not adopt nvImageCodec/DALI/GDS for this pipeline (2c/2d): wrong layer,
  no Rust story, zero wall impact.
- Do not chase CPU JPEG/PNG codec swaps (turbojpeg, mozjpeg, libpng):
  zune is already at parity (1.5-2x over `jpeg-decoder`, ~= turbo); the whole
  stage is 52 ms, so even a 2x CPU-codec miracle is ~13 ms = 0.4%.
- Do not trust the 100 GB/s / 3000 fps figures for planning: ideal-batch
  vendor numbers in regimes (many tiny images) opposite to ours (10 huge
  pages, already threaded).

## 5. Gaps / unresolved (needs a timed run, not more reading)

- Exact decode:encode split of the 1-2% on full pages at CUDA 13.3
  (`PHOTO_DEGRADE_TIMING=1` on the canonical 10; this agent was read-only and
  did not execute benches). The ~50:50 split above is an estimate — but the
  ceiling argument (<=1.5% total) holds regardless of split.
- Exact zune-png MB/s on the 2481x3507 MuseScore PNGs (only needed to size
  swap 1's share; does not affect the verdict).
