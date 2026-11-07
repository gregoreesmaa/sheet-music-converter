# Baseline bench7 — 2026-10-24

Small-chunk rerun of the crashed benchmark. Same seed lineage (20261022),
7 deformed pages already staged in `inputs/`.

## Inputs
- ds0001-1_d0, ds0001-2_d0, ds0001-3_d0 (ground truth `big500-renders/ds0001.musicxml`, 617 notes / 3 pages)
- ds0005-1_d0 … ds0005-4_d0 (ground truth `big500-renders/ds0005.musicxml`, 1797 notes / 4 pages)
- Ground truth has per-page breaks (5 newPage markers in ds0001), so per-page scoring is valid.

## Ours (converter pipeline-orchestrator, tuned placeholders)
Config: `bench7.toml`, out `ours-out/`. 28 units, 7 pages, all stages completed.
Placeholder `<note>` counts per output page (NOT transcription — deterministic boxes):
- ds0001-1_d0: 97; ds0001-2_d0: 92; ds0001-3_d0: 99
- ds0005-1_d0: 98; ds0005-2_d0: 118; ds0005-3_d0: 109; ds0005-4_d0: 102
Real-note recall: 0 by construction (no detector / box-to-note mapper yet).

## External systems
- oemer: not installed (no `oemer` command, no python module). Skipped, no install attempted.
- Audiveris: not installed (no `audiveris` command). Skipped, no install attempted.
- SMT++: weights not fetched. Skipped.
Lesson from crashed run: never bundle torch-size installs into the scoring run.
Install each behind a version pin in its own step, then score.

## Next
1. Pin + install one external system at a time (oemer first: phone-photo prints).
2. Score it on these same 7 pages vs the same ground truth, per-page.
3. Keep handwriting-500 as eval-only until a real transcription path exists.
