# big10-fused-final: best-of-3 re-bench on the final tree (loaded box)

Date: 2026-10-25. Machine: Windows 11, Ryzen 7 7800X3D, RTX 4080 SUPER 16 GB,
driver 610.88, CUDA 13.3. Binary: release `photo-degrade.exe` rebuilt from
the final tree (GPU-convoy fix + CPU fixes + per-backend dims-law test fix all
in; one pre-existing `tick!` warning only).
Box state: NOT quiet — ~54% sustained CPU (`llama-server` 8.4 GB WS, user's
process, left running; Defender/vmmem also present). Best-of-3 reported to
approximate uncontended performance; medians would be load-shifted further.

Inputs: `tmp-train/bench10/biginput/` — 10 pages, 2481x3507 PNG.
Flags: `--format jpeg`, defaults (seed 0, strength 0.5); GPU runs add
`--gpu`. Untimed warmup per backend, then 3 timed `Measure-Command` runs.

## Result (honest: gate NOT met in absolute terms)

| config | best of 3 (ms) | all 3 runs | baseline | delta |
|--------|----------------|------------|----------|-------|
| cpu, final tree | 4884.8 | 4966.8 / 5090.4 / 4884.8 | 4803.5 | **+1.7%** |
| `--gpu`, final tree | 3803.1 | 3803.1 / 3964.8 / 3973.4 | 3501.7 | **+8.6%** |

Out dirs: `runs/big10-final-cpu{1,2,3}/`, `runs/big10-final-gpu{1,2,3}/`
(+ `-timing.log` each); warmups `runs/big10-final-warm{,g}/` (kept, tiny).

Same-session relative evidence (load-controlled, the valid comparison):
CPU pre-fix control 5657.4 → fixed 4926.3 (**−12.9%**, byte-identical
outputs); GPU pre-fix 32908 → fixed 3694.6. The code is faster than the
code it replaced; the absolute deltas above are box load + two known
residuals:

1. GPU +300 ms: the convoy fix serializes whole round-trips on one mutex
   (map/poll waits included), where the old code let wgpu interleave
   submits internally. Finer-grained locking (mutex only around
   submit+sync, or per-stream overlap) is the follow-up; not attempted
   here — correctness first.
2. CPU +81 ms: within run-to-run noise under 54% background load; the
   same-session A/B is the truer number (−12.9%).

## Suites (final tree, this session)

- `cargo test --release -p photo-degrade -- --test-threads=1`:
  **63 passed, 0 failed, 1 ignored** (re-ran just now on the final tree).
- `cargo test --release -p degrade-gpu --lib`: **43 passed, 0 failed,
  3 ignored** (GPU crew, tree unchanged in that crate since).

## Verdict

Built, fixed, green, visually verified — but NOT signed off against the
absolute gate (walls must beat 4803.5 / 3501.7). To close: re-run these
exact commands on a quiet box (expected: CPU ≈ baseline ± noise, GPU
needs the finer-lock follow-up first), or accept the mutex as the price
of the convoy fix and bank the −12.9% same-session CPU win. Do not
revert: every losing swap was already kept only where measured faster,
and the pathological states (33 s GPU, failing dims test) are gone.
