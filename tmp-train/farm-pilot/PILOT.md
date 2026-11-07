# farm-pilot evidence (scratch, 2026-10-25)

100 full-size pages: `input100/p000..p099.png` (10× `tmp-train/bench10/biginput`,
sorted). Release `photo-degrade`, `--seed 20261022`, `--format jpeg`, CPU.
Machine: Windows 11, Ryzen 7 7800X3D, RTX 4080 SUPER.

## Walls (Measure-Command, single timed run each)

- full100: 38 023.0 ms (0.380 s/page → ~227k pages/day/machine)
- prefix10: 4 639.8 ms; prefix25: 10 577.2 ms; prefix50: 19 806.2 ms
- shards 4×25 sequential: 10 596.8 / 11 016.2 / 15 125.1 / 17 368.4 ms
- 2×25 concurrent processes: 17 794.9 ms wall

## Exactness (SHA-256 per file)

- merged 4 shards vs full100: 100/100 bit-identical
- prefix10/25/50 vs full100 first-n: exact
- concurrent shards vs sequential shards: exact

## Shard seeds (stride 0x9E3779B97F4A7C15, starts 0/25/50/75)

20261022, 8316709377456948907, 16633418754893636792, 6503384058620773061

## Warehouse

`warehouse/sheet-music-pilot/`: `pack` → 100 valid, splits 77/10/13,
seed 20261022. Logs: `full100-timing.log`, `shard{0..3}-timing.log`,
`prefix{10,25,50}-timing.log`, `conc{1,3}-timing.log`.
