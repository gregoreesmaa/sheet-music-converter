# Subtask 3 bench: render-once-degrade-many + streaming overlap

Scope: `data-gen/pipeline-orchestrator` only. Release binary
`data-gen/pipeline-orchestrator/target/release/pipeline-orchestrator.exe`.

## Configs (this dir)

- `bench-base.toml`: count=2, vary=2, degrade default (`degrades_per_variant=1`),
  full dims 2480x3508, seed 20261022 → `out-base/` (11 units, 4 degrade pages)
- `bench-fanout.toml`: same + `degrades_per_variant = 10` → `out-fanout/`
  (47 units, 40 degrade pages, keys `r..v..d0..d9`)
- `bench-fanout-rerun.toml`: same as fan-out, `out_dir=out-fanout-rerun`
- `base.log`, `fanout.log`, `rerun.log`: captured stdout (`done:` + `timing ms:`)

## Results (dev machine, release)

| run | wall | render | vary | degrade | pack | degrade pages | render ms/page |
|---|---|---|---|---|---|---|---|
| base (D=1) | 635 ms | 71 ms | 153 ms | 333 ms | 5 ms | 4 | **17.75** |
| fan-out (D=10) | 3520 ms | 71 ms | 142 ms | 3268 ms | 15 ms | 40 | **1.775** |

Render cost per training page drops **10.0x** (17.75 → 1.775 ms/page) at
D=10: the two renders cost the same 71 ms in both runs while serving 10x
the degrade pages. Total wall rises ~5.5x because it does 10x the degrade
work for 10x the pages — that is the intended trade (more pages per render).
Streaming: plan is sample-major, so the first degrade finishes before the
last render starts (covered by `plan_streams_sample_major_...` unit test);
no whole-stage barrier remains.

## Gates

- Determinism: `out-fanout/pack/manifest.txt` ==
  `out-fanout-rerun/pack/manifest.txt`, SHA-256
  `730b2e05c9ca8114ad2a177d4f4444753b9e8c73af474ef2f6e8d5833ff4db5a`.
  Fresh rerun is bit-identical (per-unit `(seed, stage, key)` streams,
  tmp+rename, `.pipeline-state` resume verified: `--resume` on `out-base`
  skips 11/11).
- Back-compat: D=1 keeps legacy `r..v..d` keys (unit test
  `fanout_default_keeps_legacy_degrade_keys`); render/vary/degrade payload
  code paths untouched.
- Suite: `cargo test --manifest-path
  data-gen/pipeline-orchestrator/Cargo.toml` → 8 passed, 0 failed
  (3 pre-existing + 5 new: legacy keys, fan-out key/stream independence,
  streaming order, end-to-end determinism+resume, config validation).
- Revert check: not triggered — render/page drops the full ~Nx, suite green,
  determinism holds, no slowdown of the D=1 path (same code path as before).
