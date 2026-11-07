# big10 codec swap: zune-png in, jpeg-encoder out, zune-jpeg back

Date: 2026-10-25. Machine: Windows 11, Ryzen 7 7800X3D, RTX 4080 SUPER.
Binary: `data-gen/photo-degrade/target/release/photo-degrade.exe`
(change: PNG decode via zune-png, JPEG encode via jpeg-encoder 0.7.1
`simd`, JPEG round-trip decode via zune-jpeg; quality numbers unchanged:
round-trip sampled 30-95 as before, final write q75 = old `image` default.
Params record `codec: "zune"`. No `deny_unknown_fields` anywhere downstream,
so the additive field is pack-safe.)

Inputs: `tmp-train/bench10/biginput/` — 10 pages, 2481x3507 PNG.
Flags: `--format jpeg`, seed 0, strength 0.5, suffix `_degraded` (same as the
subtask-0 baseline, so outputs are directly comparable).

## Exact commands (from repo root, PowerShell; `$env:PHOTO_DEGRADE_TIMING='1'`)

```powershell
photo-degrade.exe --input tmp-train/bench10/biginput --out-dir <WARMUP> --format jpeg
photo-degrade.exe --input tmp-train/bench10/biginput --out-dir runs/big10-codec-cpu --format jpeg
photo-degrade.exe --input tmp-train/bench10/biginput --out-dir runs/big10-codec-cpu2 --format jpeg
photo-degrade.exe --input tmp-train/bench10/biginput --out-dir runs/big10-codec-gpu --format jpeg --gpu
photo-degrade.exe --input tmp-train/bench10/biginput --out-dir runs/big10-codec-gpu2 --format jpeg --gpu
```

Wall clock: `Measure-Command` around the measured invocation (build excluded).

## Result (honest: keep, but small on this box)

| config | wall (ms) | out dir | timing log |
|--------|-----------|---------|------------|
| cpu baseline (subtask 0) | 4803.5 | `runs/big10-cpu/` | `runs/big10-cpu-timing.log` |
| cpu + zune codecs (run 1) | 4748.8 | `runs/big10-codec-cpu/` | `runs/big10-codec-cpu-timing.log` |
| cpu + zune codecs (run 2) | 4787.0 | `runs/big10-codec-cpu2/` | `runs/big10-codec-cpu2-timing.log` |
| `--gpu` chain old band (subtask 4, 5 runs) | 3606–4584, median 3863 | `runs/big10-chain-gpu*/` | `runs/chain10.md` |
| `--gpu` + zune codecs (run 1) | 3693.4 | `runs/big10-codec-gpu/` | `runs/big10-codec-gpu-timing.log` |
| `--gpu` + zune codecs (run 2) | 3557.6 | `runs/big10-codec-gpu2/` | `runs/big10-codec-gpu2-timing.log` |

CPU wall gain is 16–55 ms (0.3–1.1%) — inside run-to-run noise. GPU lands at
the good end of the old band but that band spans ~1 s, so no wall claim
either. The win is real but sits in thread-time, where 16 workers hide it:

Per-stage thread-time sums over the 10 pages, cpu+zune vs baseline (ms):

| stage | baseline | zune | ratio |
|-------|----------|------|-------|
| jpeg (round-trip encode+decode) | 1285.3 | 609.4 | 2.11x |
| load+maxwidth (png decode+resample) | 513.1 | 538.6 | 0.95x (noise) |
| all other stages | — | — | 0.98–1.04x (untouched) |

Reading: the JPEG round-trip (the in-pipeline `tick!("jpeg")`) more than
halved; PNG decode was never the bottleneck (its share is mostly the
Triangle resample, unchanged). Final file writes also use the faster
encoder but sit outside the tick region; their saving is inside the ~55 ms
wall delta. On a 4-core farm shard the ~0.7 s saved thread-time would be
~170 ms wall (~3.5%) — this change pays more off-farm than on this box.

## Correctness / fidelity (PASS, visually confirmed)

- New maintained test `tests::zune_codecs_roundtrip_rgb`: `image`-written
  PNG decodes pixel-identically via zune-png; q90 JPEG round-trip keeps
  dims with mean abs drift < 8 (fails on colorspace misinterpretation).
- Full suite: **48 passed, 0 failed, 1 ignored** (47 pre-existing + the new
  test).
- Visual: `big10-codec-cpu/ds0001-1_degraded.jpg` inspected — crisp
  notation, realistic phone-photo grain/warp/lighting, indistinguishable
  from the baseline full-res output. File is 515 KB vs baseline 613 KB
  (jpeg-encoder's tables compress slightly better at the same q75).
- No `*.tmp` leftovers; `codec: "zune"` recorded in every params JSON.

## License note (required)

`jpeg-encoder` is licensed `(MIT OR Apache-2.0) AND IJG`. The IJG portion
requires attribution in documentation for binary distribution: this
software is based in part on the work of the Independent JPEG Group.
`zune-jpeg` / `zune-png` / `zune-core` are pure MIT/Apache-2.0. No C
toolchains, no system libs — farm offline builds unaffected.

## Verdict: KEEP

Not slower (thread-time halved on JPEG, wall neutral-to-slightly-positive),
not worse quality (visually equivalent, test-gated). Magnitude honestly
small on 16 threads; the codec share of wall was overestimated because
worker parallelism hides it. No GPU JPEG path: no CUDA toolkit on this box,
and a WGSL DCT/Huffman encoder is unjustifiable for ~0.6 s of thread-time;
vendored `ffmpeg`/NVENC would break the permissive/GPL-free toolchain rule.
