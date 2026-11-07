# Training the converter on the big500 corpus

## 1. Training materials found

All under `data-gen/score-corpus/` (regenerable, not fixtures):

| Set | Size | Contents |
|---|---|---|
| `big500/` | 500 `.mscx` | Source scores (`ds0001`–`ds0500`, OpenScore Lieder engraving) |
| `big500-renders/` | 2,549 PNG + 500 `.musicxml` + 500 `.json` | Clean pages (`dsXXXX-Y.png`), per-score MusicXML ground truth (`dsXXXX.musicxml`), render record (`dsXXXX.json`: `pages[]`, `note_count`, `renderer: musescore-batch`) |
| `big500-degraded10/` | 25,490 JPG + 25,490 params JSON | **The 25k+ training set**: 10 phone-photo variants per clean page (`dsXXXX-Y_dZ.jpg`, `Z=0..9`) + full degrade params (`<stem>_params.json`: seed, geometry, ink/paper/wear/capture knobs) |
| `degraded10/` + `degrade-input/` | 10 JPG + 10 clean PNG | Held-out validation set (different scores: `sample01`–`sample04`), used for all validation below |

Pairing: strip `_dZ` from a degraded stem to get the clean page
(`ds0001-1_d0.jpg` -> `ds0001-1.png`); strip `-Y` to get the score
(`ds0001-1` -> `ds0001.musicxml` / `ds0001.json`).
Per-page note density estimate = `note_count / len(pages)` from the score JSON.

## 2. What "training" means here

The converter has no neural weights to fit: `ingest-cleanup`, `layout-staff`,
and `symbol-detect` are classical algorithms with a neural hook each
(`StaffLineModel`, `GlyphDetector`/`OnnxDetectorHook`, quality-gate thresholds).
The trainable parameters of this converter are those thresholds, and the
25k degraded pages are exactly the calibration data for them
(the READMEs say to calibrate `--blur-threshold` on known-good/known-bad shots).
So training = stratified measurement on big500-degraded10, grid search per
stage, held-out check on `degraded10/`. The trained values are now the CLI
defaults (pinned by `defaults_match_big500_training` tests in each crate);
the flags below reproduce them explicitly, and
`pipeline-orchestrator/trained-big500.toml` carries the placeholder stage
volumes (= training means).

Toolchain: release builds (`photo-degrade`-style pixel loops are 10–50x slower
in debug). Python is not installed; all statistics are PowerShell + the stage
binaries themselves (see `tmp-train/stage{1,2,3,4}_*.ps1`, scratch, not committed).

## 3. Stage 1 — ingest-cleanup gates (n=201 degraded + 30 clean, `--no-deskew --force`)

| Metric | Degraded (training) | Clean |
|---|---|---|
| Laplacian variance | min 16.3, p5 25.3, med 88.9 | min 833 |
| Raw hot fraction | max 0.0915, p95 0.0514 | 0.90+ (effective 0: median 255 = uniform paper) |
| Ink fraction | min 0.023 (gate floor 0.002 fine) | min 0.012 |

Default `--blur-threshold 100` **rejects 112/201 (56%) of valid training photos**.
Default `--glare-threshold 0.05` rejects 11/201 (5%).

Trained: `--blur-threshold 12` (passes 201/201, still > 0 so blank pages reject),
`--glare-threshold 0.10` (passes 201/201; max observed 0.0915).
`--glare-level 250` and the washed-out floor unchanged.

## 4. Stage 2 — layout-staff (n=24 cleaned pages, 3 x 3 grid)

Sweep on ingest-cleaned pages (`--threshold {110,140,170}` x
`--min-fill {0.15,0.22,0.30}`).
`--threshold` is inert post-ingest (binary 0/255 input: identical output at all
three values — keep default 140). `--min-fill` decides everything:

| min-fill | mean staves/page | mean complete/page | zero-system pages/24 |
|---|---|---|---|
| 0.15 | 14.46 | 11.25 | 0 |
| 0.22 | 9.33 | 7.42 | 10 |
| 0.30 (default) | 6.58 | 5.25 | 13 |

Trained: `--min-fill 0.15`. Default 0.30 (tuned for clean scans) starves on
faded/degraded ink. Staff-space median at 0.15 is 10 px = symbol default
`--staff-spacing 10.0`, so no change there. `merge_px`/`system_gap_spaces`
unchanged.

## 5. Stage 3 — symbol-detect (5 pages x 4 variants = 20 crops, 4 x 3 grid)

Weak supervision (no per-glyph labels): stability of glyph counts across
degrade variants of the same page (mean CV, lower better) + correlation of
glyph count vs per-page note estimate (higher better) + unknown rate +
degenerate-count penalty. `--threshold` again inert post-ingest (keep 128).

| min-area | mean n/page | unk rate | mean CV | corr |
|---|---|---|---|---|
| 8 | 871.8 | 0.028 | 0.441 | 0.379 |
| 12 (default) | 688.6 | 0.036 | 0.437 | 0.365 |
| 24 | 488.8 | 0.050 | 0.445 | 0.446 |

Trained: `--min-area 24` (best score 0.900: best density correlation, counts
closest to note-density plausibility). CV ~0.44 at all settings is the honest
domain gap: degradation merges/splits blobs, so counts swing across variants.

## 6. Held-out validation (`degraded10/`, 10 photos, unseen scores)

| Stage | Default | Tuned |
|---|---|---|
| ingest pass (real gates, no `--force`) | 5/10 | **10/10** |
| layout complete staves/page | 2.1 | **9.6** (staves 3.8 -> 12.3, zero-sys 0 both) |
| symbol mean n/page (unk rate) | 387.7 (0.055) | 301.0 (0.071) |

Tuned flags for deployment (round 2 values; see sec. 8 for the re-train):

```sh
ingest-cleanup --blur-threshold 6 --glare-threshold 0.12 ...
layout-staff --threshold 140 --min-fill 0.10 ...
symbol-detect --backend classical --threshold 128 --min-area 16 --staff-spacing 10.0 ...
```

## 7. Re-train (round 2, fresh samples)

Re-run on interleaved fresh samples to confirm rather than re-fit: ingest
n=398 degraded + 69 clean (offsets 32/17, step 64/37), layout 24 fresh pages
(offset 531) with fills {0.05, 0.08, 0.10, 0.15, 0.20}, symbol 24 fresh crops
(6 pages x 4 variants) with areas {16, 24, 32}. Scripts:
`tmp-train/retrain_{ingest,layout,symbol}.ps1` (scratch).

Ingest (n=398): blur min 6.54 (round 1's n=201 sample missed the tail), hot max
0.1069 (above round 1's 0.10 gate). Adopted: `--blur-threshold 6` (passes
398/398; blank pages score exactly 0), `--glare-threshold 0.12` (passes
398/398). Lesson: n=201 underestimated both tails; gates need the larger sample.

Layout (48 pages combined): count rises monotonically as fill drops
(0.20 -> 13.5, 0.15 -> 14.6 avg, 0.10 -> 25.6 avg, 0.05 -> 43.0 complete/page)
with slowly eroding confidence — the count metric can be gamed downward, so
the call is judgment, not argmax. Decisive evidence: at 0.15, three pages from
dense scores (305/283/211 est. notes/page: `ds0192-5`, `ds0245-2`, `ds0422-4`)
return zero systems — genuine misses, not title pages. At 0.10, zero empty
pages across all 48. Adopted 0.10 as a recall-favoring knee: a missed system
loses notation entirely, while fragments keep low confidence downstream.

Symbol: round 2 unanimously favors 16 over 24/32 on all sub-metrics (CV 0.25
vs 0.27, corr 0.38 vs 0.36, unknown 0.049 vs 0.062; n=24 crops). Round 1 had
favored 24 on a 5-point correlation alone. Adopted 16; the 24-vs-16 conflict
shows these proxies are noisy at n<=6 pages and only per-glyph ground truth
(`DETECTOR_DESIGN.md` sec. 2) settles it.

Held-out check with final round-2 defaults (no explicit flags, `degraded10/`):
ingest 10/10, layout 14.7 complete staves/page with 0 empty pages (was 9.6 at
min-fill 0.15), symbol 351 glyphs/page. Suites green: ingest 9, layout 5,
symbol 13.

## 8. Known limits

- Placeholder `pipeline-orchestrator` stages are still fake boxes; the tuned
TOML only grounds their volumes (5 systems/page, 96 symbols/system).
- No per-glyph/per-line ground truth exists, so layout/symbol tuning optimizes
recall + stability + density correlation, not transcription accuracy.
- End-to-end note assembly (placeholders -> MusicXML notes) needs a real
detector behind `StaffLineModel`/`OnnxDetectorHook` plus a box-to-note mapper;
that is the next training step once such a backend lands.
