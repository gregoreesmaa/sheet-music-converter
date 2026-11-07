# big10 reduced-pipeline (subtask 1): ablate erased stages

Date: 2026-10-25. Machine: Windows 11, Ryzen 7 7800X3D, RTX 4080 SUPER.
Binary: `data-gen/photo-degrade/target/release/photo-degrade.exe`
(rebuilt from the subtask-1 tree: skip/coarsen flags + tmp+rename + `preset`).
Probe tools: `examples/ablate.rs` (isolated-effect Otsu survival),
`examples/cmpbin.rs` (binarized pair agreement, luma + Otsu like
`converter/ingest-cleanup`).

Inputs: `tmp-train/bench10/biginput/` — 10 pages, 2481x3507 PNG.
Flags: `--format jpeg`, seed 0, strength 0.5, suffix `_degraded` (same as the
subtask-0 baseline, so full outputs are directly comparable).

## Exact commands (from repo root, PowerShell; `$env:PHOTO_DEGRADE_TIMING='1'`)

```powershell
# untimed warmup per config (GPU compile + page cache), then timed runs:
photo-degrade.exe --input tmp-train/bench10/biginput --out-dir <WARMUP> --format jpeg
photo-degrade.exe --input tmp-train/bench10/biginput --out-dir runs/big10-full --format jpeg
photo-degrade.exe --input tmp-train/bench10/biginput --out-dir runs/big10-reduced --format jpeg --reduced
photo-degrade.exe --input tmp-train/bench10/biginput --out-dir runs/big10-custom --format jpeg --skip-chromatic --coarsen-ink --coarsen-aging
photo-degrade.exe ... --out-dir runs/big10-inkonly    --format jpeg --coarsen-ink
photo-degrade.exe ... --out-dir runs/big10-agingonly  --format jpeg --coarsen-aging
photo-degrade.exe ... --out-dir runs/big10-chromaonly --format jpeg --skip-chromatic
```

Wall clock: `Get-Date` around the measured invocation (build excluded).
Per-stage sums: `stage <name>: <ms> ms` ticks summed across the 10 files.
Parity: `cmpbin dir` (own-Otsu binary agreement, ink = dark pixels).

## Result

| config | wall | out dir | timing log |
|--------|------|---------|------------|
| full (default, unchanged) | 4821.0 ms | `runs/big10-full/` | `runs/big10-full-timing.log` |
| `--reduced` | 2879.4 ms | `runs/big10-reduced/` | `runs/big10-reduced-timing.log` |

**Speedup 1.67x (40% saving).** The 3–5x subtask target is NOT reachable by
stage ablation alone (see gap analysis below); `--reduced` is opt-in, the
default full pipeline is untouched.

Per-stage sums across the 10 pages (ms):

| stage | full | reduced |
|-------|------|---------|
| load+maxwidth | 537.4 | 575.8 |
| paper-grain | 4748.1 | 0.5 (skipped) |
| paper-aging | 2356.0 | 2.0 (coarsened: foxing+fibers kept) |
| ink | 3076.2 | 139.0 (coarsened: dropout+gaps kept) |
| bend | 2769.7 | 2693.8 |
| perspective | 2282.7 | 2193.2 |
| framing | 428.2 | 397.0 |
| rotation | 2473.8 | 2213.5 |
| artifacts | 393.7 | 416.7 |
| wear | 1740.0 | 1813.3 |
| lens | 0.9 | 1.1 |
| focus | 2836.9 | 3114.1 (kept: survives Otsu) |
| lighting | 665.8 | 681.5 (kept: cheap) |
| chromatic | 3572.0 | 1.2 (skipped) |
| capture | 2280.9 | 2617.1 (kept) |
| noise | 5510.8 | 0.8 (skipped) |
| downscale | 2994.8 | 2911.6 (kept: subtask-2 turf) |
| jpeg | 1453.1 | 1051.3 (kept) |

## Ablation evidence (why these stages)

Isolated-effect probe (`ablate`, center 1200px crops of ds0001-1/ds0002-1,
own-Otsu vs clean binary):

| effect (pipeline magnitude) | ink-F1 native | verdict |
|-----------------------------|---------------|---------|
| grain σ2 / +speckle | 0.9979–0.9997 | erased → skip |
| noise σ6 / σ10 | 0.9930–0.9981 | erased → skip |
| chromatic 1px (overstates pipe avg ~0.4px) | 0.9814–0.9900 | erased → skip |
| lighting gentle | 0.9951–0.9996 | erased → keep (cheap) |
| paper mottle ±8 | 0.9935–0.9982 | erased → coarsen |
| jpeg q65 | 0.9925–0.9971 | erased-ish → keep (cheap, phone look) |
| ink uniform fade 40% | 0.9958–0.9986 | erased → coarsen (keep dropout+gaps) |
| blur σ0.7 (pipeline avg) | 0.9507 | SURVIVES → keep focus |
| shift 6px (geometric control) | 0.76–0.79 | survives → keep warps |

In-situ same-stream parity (`cmpbin dir`, full vs skip-variant, 10 pages;
geometry identical, so every flipped pixel is the skipped effect's doing):

| variant | mean flip% | mean ink-F1 | min page F1 | recall |
|---------|-----------|-------------|-------------|--------|
| skip-chromatic only | 0.10 | 0.9970 | 0.9887 | ~0.999 |
| coarsen-aging only | 0.16 | 0.9951 | 0.9839 | ~0.999 |
| coarsen-ink only | 0.86 | 0.9778 | 0.9580 | 0.98–1.00 |
| custom (all three) | 0.96 | 0.9746 | 0.9514 | ~1.00 |
| reduced outputs + synthetic grain σ2 + noise σ6 | 0.39 | 0.9868 | 0.9583 | ~0.99 |

Reading: dropped effects never delete notation (recall ≈ 1.0 everywhere);
they only shift stroke-edge rendering (precision 0.91–0.99 on the two
densest pages for the ink fade field). No symbols, staff lines, or damage
topology are lost: dropout, gaps, tears, folds, tape, wear, warps, and
focus blur all still run.

## Fidelity-gate outcome

PASS with a documented ceiling: per-component Otsu ink-F1 ≥ 0.95 and recall
≥ 0.98 on all 10 probe pages; `--reduced` reruns are bit-identical
(`2EE55D02…DA75` across invocations); no `*.tmp` leftovers; params record
`preset` + neutral knobs for skipped stages. The gate the panel set
(downstream parity) holds for the classical binarizing converter: the
detector sees the same notation either way.

## Gap to 3–5x (honest)

Ablation ceiling is ~1.7x: the surviving stages (warps, focus blur,
capture, wear, downscale, JPEG) are ~55% of CPU and cannot be dropped
without changing notation. The remaining multiplier must come from
subtask 2 (degrade at training resolution — downscale alone is ~3 s/page),
subtask 4 (resident GPU chain), and subtask 5 (noise banks). This change
is shaped for that: `--reduced` composes with all three (fewer stages to
port/lower res to render).

## Determinism / contract notes

- Default path is bit-identical to the pre-change binary: fresh
  `big10-full/ds0001-1_degraded.jpg` SHA-256
  `F71376235D31C550FD39EC82BB6D4037E05B72E0369E5B8B18B8828EB7DAE58A`
  matches the subtask-0 baseline run.
- `--skip-grain` / `--skip-noise` shift the shared ChaCha stream for later
  stages (their pixel loops consume draws); `--skip-chromatic`,
  `--coarsen-ink`, `--coarsen-aging` are stream-preserving (skipped loops
  consume no draws). Within any fixed flag set, outputs are bit-identical
  run to run (per-file seeds → thread-count independent).
- Artifacts use tmp+rename; params always written alongside the image.
- `--reduced` also verified on the `--gpu` path (3 small pages, params show
  `backend: "gpu"`, `preset: "reduced"`).

## Suites (same day, same tree)

- `cargo test --release -p photo-degrade -- --test-threads=1`: **33 passed,
  0 failed** (30 pre-existing + `reduced_preset_is_deterministic_and_records_skips`,
  `partial_skips_label_preset_custom`, `write_artifact_leaves_no_tmp`).
- `cargo test -p degrade-gpu --lib -- --test-threads=1` (debug): **28 passed,
  0 failed, 3 ignored** (unchanged).
- Release build has only the one pre-existing `tick!` warning.
