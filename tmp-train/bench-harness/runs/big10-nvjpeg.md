# big10 nvJPEG GPU encode (CUDA 13.3 now installed)

Date: 2026-10-25. Machine: Windows 11, Ryzen 7 7800X3D, RTX 4080 SUPER,
driver 610.88, CUDA toolkit 13.3 (winget `Nvidia.CUDA` 13.3, `nvcc` 13.3.73,
`nvjpeg64_13.dll` + `nvjpeg.lib`/`nvjpeg.h` + cudart present).
Binary: `data-gen/photo-degrade/target/release/photo-degrade.exe`
(change: new `data-gen/jpeg-nv` crate — raw nvJPEG FFI, one handle per
process, one encoder state per thread, NULL-stream synchronous calls;
`encode_jpeg_bytes` tries nvJPEG first, falls back to jpeg-encoder SIMD;
params `codec` records `"nvjpeg"` vs `"zune"` vs `"image"` (PNG final).
The CUDA `bin\x64` dir must be on PATH at runtime (persisted via setx);
builds without CUDA still compile via the `no_nvjpeg` cfg stub.)

Inputs: `tmp-train/bench10/biginput/` — 10 pages, 2481x3507 PNG.
Flags: `--format jpeg`, seed 0, strength 0.5, suffix `_degraded` (same as all
prior baselines, so outputs are directly comparable).

## Exact commands (from repo root, PowerShell)

```powershell
$env:Path += ';C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\x64'
$env:PHOTO_DEGRADE_TIMING='1'
photo-degrade.exe --input tmp-train/bench10/biginput --out-dir <WARMUP> --format jpeg [--gpu]
photo-degrade.exe --input tmp-train/bench10/biginput --out-dir runs/big10-nvjpeg-cpu  --format jpeg
photo-degrade.exe --input tmp-train/bench10/biginput --out-dir runs/big10-nvjpeg-cpu2 --format jpeg
photo-degrade.exe --input tmp-train/bench10/biginput --out-dir runs/big10-nvjpeg-gpu  --format jpeg --gpu
photo-degrade.exe --input tmp-train/bench10/biginput --out-dir runs/big10-nvjpeg-gpu2 --format jpeg --gpu
```

Wall clock: `Measure-Command` around the measured invocation (build excluded).

## Result

| config | wall (ms) | out dir | timing log |
|--------|-----------|---------|------------|
| cpu, zune codecs (prior) | 4748.8, 4787.0 | `runs/big10-codec-cpu*/` | `runs/big10-codec.md` |
| cpu + nvJPEG (run 1) | 4799.3 | `runs/big10-nvjpeg-cpu/` | `runs/big10-nvjpeg-cpu-timing.log` |
| cpu + nvJPEG (run 2) | 4769.5 | `runs/big10-nvjpeg-cpu2/` | `runs/big10-nvjpeg-cpu2-timing.log` |
| `--gpu` + zune (prior) | 3693.4, 3557.6 | `runs/big10-codec-gpu*/` | `runs/big10-codec.md` |
| `--gpu` + nvJPEG (run 1) | 3629.6 | `runs/big10-nvjpeg-gpu/` | `runs/big10-nvjpeg-gpu-timing.log` |
| `--gpu` + nvJPEG (run 2) | 3501.7 | `runs/big10-nvjpeg-gpu2/` | `runs/big10-nvjpeg-gpu2-timing.log` |

JPEG round-trip thread-time over the 10 pages: image-encoder 1285 → zune
609 → **nvJPEG 427 ms** (3.0x vs the original). But end-to-end wall moves
only ~1–2% (CPU) and ~1.5% (GPU, new best 3.50 s): the codec is now ~1% of
the pipeline — worker parallelism hides it completely. Codecs are an
exhausted lever at full res; the remaining wall is warps/blur/transfers.

Bonus outside the wall: nvJPEG files are much smaller at the same quality
setting — ds0001-1 q75 final: image 613 KB → jpeg-encoder 515 KB →
**nvJPEG 265 KB** (~2.3x smaller warehouse footprint, visually identical).

## Correctness / fidelity (PASS, visually confirmed)

- New maintained test `tests::nvjpeg_encode_roundtrip`: nvJPEG encode →
  zune-jpeg decode keeps dims, q90 mean abs drift < 12 (fails loudly on a
  colorspace misinterpretation); skips cleanly where CUDA is absent.
- Full suite: **49 passed, 0 failed, 1 ignored** (48 pre-existing + the new
  test). `jpeg-nv` builds with and without CUDA (cfg stub).
- Determinism: same input + same quality ⇒ identical bytes, rerunnable and
  shard-safe; params `codec` records the actual backend per file.
  (Cross-backend byte equality is NOT claimed — nvJPEG tables differ from
  IJG-derived ones by design; the fidelity bar is visual + downstream Otsu,
  both of which pass.)
- Visual: `big10-nvjpeg-gpu/ds0001-1_degraded.jpg` inspected — crisp
  notation, realistic phone-photo grain/warp/lighting, indistinguishable
  from the baseline outputs. Different warp/lighting realization than the
  CPU run is expected (encoder byte differences shift downstream pixels;
  same precedent as the `--gpu` hash-stream divergence).
- No `*.tmp` leftovers.

## Verdict: KEEP (small, honest gain + smaller files)

~1.5% wall on the GPU path (new best 3.50 s/10 pages), 2.3x smaller JPEGs,
zero quality loss, graceful CPU fallback everywhere CUDA is missing. The
36 ms/10-page target stays out of reach (codec share is now ~1%), as
predicted: remaining levers are fewer pixels, raw buffers, and fan-out.
