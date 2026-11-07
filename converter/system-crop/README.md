# system-crop

Page PNG + [`layout-staff`](../layout-staff) `<stem>_layout.json` → one
grayscale PNG per staff system, plus the seam files the next stages need.

## What it writes (`--out-dir`)

| File | Consumer |
|---|---|
| `<page>-sys<NN>.png` | `symbol-detect --crops-dir` (grayscale, padded ~1 staff space, clamped to page) |
| `staff-map.json` | `symbol-detect --staff-map` (bare array of `{crop_id, staff_lines, staff_spacing}`; lines are crop-relative) |
| `<page>-sys<NN>.bekern` | **STUB** — carried `clef/key/time` headers + `span bars A-B`. `#` comment lines mark it non-supervision; never train on these |
| `manifest.json` | bar-anchored stage: per page/system `bbox_xyxy`, `staff_space_px`, `bar_start/bar_end`, `clef/key` carry, `crop_stream` nonce |
| `.pipeline-state` | resume bookkeeping (`seed=` header + `v1 system-crop <crop>` rows) |

## Usage

```sh
layout-staff --input page.png --out-dir layout/
system-crop --input page.png --layout layout/<stem>_layout.json --out-dir crops/ \
  --musicxml score.musicxml --seed 20261107
symbol-detect --crops-dir crops/ --staff-map crops/staff-map.json --out glyphs.json
```

Batch mode pairs directories by stem (`<stem>.png` ↔ `<stem>_layout.json`):

```sh
system-crop --input pages/ --layout layout/ --out-dir crops/ --seed 20261107
```

`--musicxml` is optional: without it, page headers come from
`--clef/--key/--time` (defaults `clef-G-2 key+0 time-4-4`,
`header_source: "cli-default"`). With it, the score's first
clef/key/time are carried down the page and the score measure count is
recorded for reference (`score_measures`).

## Conventions (AGENTS.md)

- **Determinism:** per-crop nonces derive from `(seed, "system-crop",
  <crop>)` via SplitMix64 over FNV-1a; geometry never reads the RNG, so
  re-runs are pixel-identical and `--seed` changes only `crop_stream`.
- **Resume:** fresh runs truncate `<out>/.pipeline-state`; `--resume`
  skips recorded crops and refuses a seed mismatch (state header and
  manifest `seed` both checked).
- **Seams:** artifacts go through tmp+rename; no half-files survive a
  kill. Orchestrator signatures, stage function signatures, and on-disk
  naming are untouched — this crate only reads `layout-staff` JSON and
  writes files `symbol-detect` already consumes.
- **Gate pages:** never build crops from `data-gen/score-corpus/gate20`
  (frozen 20) or the `ds0005` 4-page gate / 11 train-set probe pages in
  `exclusion.json`; use other `big500-renders` pages.

## Open gaps

- Bar spans are stubs (`max(1, detected barlines)`, cumulative):
  score-level measure→page alignment needs the planned Verovio
  second-engraver before spans become supervision.
- `symbol-detect` still needs a `sequence` backend shape for bekern
  output (see `converter/MVD-DECODER-SPEC.md` §5); crops feed the
  `classical`/`onnx`/`heatmap` glyph backends today.
