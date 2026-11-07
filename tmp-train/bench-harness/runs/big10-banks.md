# Subtask 5 — Precomputed noise and damage: 10-page bench (big10-banks)

Date: 2026-10-25. Inputs: `tmp-train/bench10/biginput` (10 PNGs, ~2480 px
wide). Binary: `data-gen/photo-degrade/target/release/photo-degrade.exe`,
`--seed 0 --format jpeg`. Legacy out: `runs/big10-banks-legacy`
(suffix `_degraded`); banked out: `runs/big10-banks-fast`
(`--fast-banks`, suffix `_banked`).

## Wall (10 full pages, release, parallel threads)

- Legacy: 4.96 s (5.15 s first run, 4.96 s rerun).
- `--fast-banks`: 4.04 s / 4.02 s / 4.39 s (three runs, last after the
  crease revert).
- End-to-end ≈ 1.1–1.2x. Expected: only the RNG-heavy stages were ported;
  warps/JPEG/codecs dominate the wall (see todo.md: one pixel touch ≈ 1 ms
  at 25 GB/s, codecs ~100–200 ms/page serial).

## Per-stage CPU sums, 10 pages (PHOTO_DEGRADE_TIMING=1, thread-sums)

| stage | legacy ms | fast ms | speedup |
|---|---|---|---|
| paper-grain | 4775.9 | 509.6 | 9.37x |
| noise | 5618.1 | 923.8 | 6.08x |
| lighting | 737.3 | 494.5 | 1.49x |
| artifacts | 419.6 | 459.5 | 0.91x |
| rest (bend/persp/rot/focus/CA/capture/ink/aging/wear/jpeg/…) | — | — | 0.98–1.36x (noise) |

RNG-heavy stages (grain, noise) beat the 2–4x bar at 6–9x: the win is
removing per-pixel ChaCha draws + Box-Muller transcendentals
(`ln/sqrt/cos/sin` per channel), replaced by one 256×256 bank build per
stage plus strided reads. Lighting (transcendental-heavy, no RNG) gains
1.5x from the two-pass field. Artifacts is ~neutral (coffee/notch stamps
are same-work).

## Correctness

- Legacy bit-identity: `big10-banks-legacy/ds0001-1_degraded.jpg` SHA-256
  `F71376…7E58A` matches the subtask-0/1 baseline exactly. Default path
  (no flag) untouched.
- Banked determinism: `--fast-banks` rerun bit-identical
  (`ds0001-1_banked.jpg` `376A7E…19FB` both runs); no `*.tmp` leftovers.
- Parity tests (all in `src/banks.rs`, all green): lighting field vs direct
  <1e-3; bend field vs direct <1e-3 all 6 mode/edge combos; coffee stamp vs
  direct <1e-4; crease field vs direct <1e-3; notch profile + desk stamp;
  bank determinism/decorrelation; banked-noise σ statistics. Pipeline gate
  `fast_banks_is_deterministic_and_labels_itself` (rerun identity, params
  record, grain-knob equality, framing cut law).
- Downstream gate (converter ingest-cleanup, default blur-6/glare-0.12):
  PASS 10/10 legacy and 10/10 banked; mean page-ink 0.193 vs 0.151
  (same order; exact values not comparable — diverged stream samples
  different geometry/knobs per page, as documented below).

## Contract notes (read before reusing)

- Bank content: independent `ChaCha8Rng(bank_seed(file_seed, stage_tag))`
  stream (`TAG_GRAIN=0x01`, `TAG_NOISE=0x02`); tiling offsets are the only
  draws taken from the shared pipeline stream. Same `(seed, stage, key)` ⇒
  identical bytes.
- Divergence: banked stages consume 2 shared-stream draws where the direct
  loops consumed millions, so all downstream knobs/geometry legitimately
  differ from the legacy run at the same seed — the same precedent as the
  `--gpu` hash-stream backend (knob equality ends at stage 1). Recorded as
  `fast_banks: true` in params; `preset` unaffected.
- Deliberately unwired (parity-tested library in `banks.rs`): `BendField`
  (would reshuffle the bend/persp interleaving the chain suite pins) and
  `CreaseField` (measured regression: full-frame double buffer + second
  pass slowed artifacts 419.6 → 662.7 ms; direct loop kept, see
  NOTE(subtask-5) in `main.rs`).

## Files

- `data-gen/photo-degrade/src/banks.rs` (new): bank/field/stamp library +
  10 tests + 1 ignored micro-bench probe.
- `data-gen/photo-degrade/src/main.rs`: `mod banks`, `--fast-banks` flag,
  `StageToggles::fast_banks` (preset-neutral), `Params::fast_banks`,
  banked grain/noise/lighting + coffee/notch stamps, 1 pipeline test.
- Suites: photo-degrade release 47 passed / 1 ignored (was 36+1i);
  non-test build warning-clean except the pre-existing `tick!` warning.
