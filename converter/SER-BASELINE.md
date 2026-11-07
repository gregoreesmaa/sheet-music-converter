# SER baseline (honest starting line)

First end-to-end SER on `data-gen/score-corpus/degraded10/` (10 phone-photo
pages), classical stages plus the naive mapper. Recorded 2026-11-04.
Rerun: `powershell -NoProfile -ExecutionPolicy Bypass -File
$env:TEMP/ser-eval/run.ps1` (scratch, not committed) with release binaries.

Chain per page: `ingest-cleanup` (defaults) → `layout-staff` (defaults) →
`symbol-detect --backend classical` on the full page → `boxnote-mapper
--backend naive` → `assembly-serialize ser` against
`assembly-serialize import --pages` references from `renders/*.musicxml`.

References assume MusicXML `<print new-page>` page N matches render page N
(`sampleNN-M.png`); verified structurally (7/4/4/4 page files matching the
render JSON `pages[]`), not yet geometrically.

## Results

| Page | Ref symbols | Hyp notes | SER |
|---|---|---|---|
| sample01-1 | 244 | 51 | 1.0000 |
| sample01-2 | 51 | 62 | 1.2157 |
| sample01-3 | 195 | 93 | 1.0000 |
| sample02-1 | 69 | 152 | 2.2029 |
| sample02-2 | 124 | 74 | 1.0000 |
| sample03-1 | 396 | 204 | 1.0000 |
| sample03-2 | 378 | 317 | 1.0000 |
| sample03-3 | 379 | 458 | 1.2084 |
| sample04-1 | 230 | 136 | 1.0000 |
| sample04-2 | 337 | 196 | 1.0000 |

Gates: ingest 10/10 PASS (blur variance 40–322, glare 0.00–0.05).
Hypothesis volumes are the same order of magnitude as references;
pitches are treble-only guesses and polyphony collapses to one voice,
so nearly every symbol is a substitution or deletion.

## Reading this number

SER ≈ 1.0–2.2 is the floor the plan beats: staff-line model (gate recall
≥ 9.6/page, CV ≪ 0.44), glyph detector (gate unknown ≤ 0.07), real
box-to-note mapper, then fine-tune. Next: renderer symbol boxes for the
50-score pilot (`DETECTOR_DESIGN.md` §5).

## Addendum 2026-11-05: divisions grid fix + neural stages

SER tick symbols (`d{dur_ticks}`) compared raw ticks across different
grids: mapper output uses divisions 480 while `import` passed the file's
divisions through (4–6), so even identical beats never matched and SER
sat at exactly 1.0000 on most pages. `import` now emits the house grid
`SCORE_DIVISIONS = 480` (beats are grid-independent); new test
`import_emits_house_grid_divisions` pins it. Rerun `sergate.py` (ds0005,
neural layouts + pianoform mapper): classical 0.974–0.980, onnx
0.974–0.984. Pitch-only multiset recall is 0.29–0.41 but full-symbol
recall 0.10–0.13: with the grid fixed, the remaining SER is mapper-bound
(nominal 1.0/2.0-beat durations, treble-only pitch, one voice), not
detector-bound. Detector leg stays gated at blob level (see
`DETECTOR_DESIGN.md` §5): exact-box match on held-out ds0005 crops —
neural notehead-black P 0.929/R 0.861 vs classical P 0.561/R 0.712;
rest R 0.850 (17/20) vs classical 0/20 at P 0.170 (83 FPs, mostly
line-merged rests and beam fragments — needs staff-line removal or a
beam class, tracked in §5).

## Addendum 2026-11-05: 4-class beam PatchNet gate verdict

Trained 4-class PatchNet (notehead/rest/beam/other, `glyphnet_beam.onnx`;
VAL recall notehead 0.960 / rest 0.90 / beam 0.956 / other 0.821,
beam precision 0.632). Detector is dim-agnostic (3-class and 4-class
models both run; class 2 maps to beam only when 4 logits present) and
`map_voiced` pools primary-doc beam levels contested-checked against
the classical aux doc (29 mapper tests + 2 new pooling tests green;
26 detector tests green; clippy/fmt clean).

Oracle-lines gate (oracle staff lines + spacing, ds0005-1..4):

| Setup | ds1 | ds2 | ds3 | ds4 |
|---|---|---|---|---|
| Baseline (3-class, old+new binaries identical) | 0.7812 | 0.7206 | 0.7525 | 0.7609 |
| 4-class drop-in + pooling | 0.7976 | 0.7308 | 0.8035 | 0.7843 |
| 4-class, beams stripped (model-only control) | 0.8071 | 0.7389 | 0.7937 | 0.7843 |
| 3-class + injected 4-class beams + pooling | 0.7718 | 0.7287 | 0.7348 | 0.7609 |

Verdict: the 4-class model as a drop-in REGRESSES (model head/rest
behavior, proven by the strip control — not the pooling). As additive
evidence on the 3-class base it nets -9 edits over 4 pages (ds1 -4,
ds3 -9, ds2 +4, ds4 0): marginal and mixed, so it is NOT wired into
the default path. Structural ceiling: box-level beam recall is only
~30-55% (27-61 beams/page vs ~110 truth) because connected beams
merge into head boxes and never reach the classifier; VAL 95.6% does
not transfer. New code is proven behavior-neutral on the default path
(`noop3c.py`: exact baseline repro on all 4 pages with new binaries).
Scratch: `oraclelines_beam.py`, `nobeam.py`, `mergebeam.py`, `noop3c.py`.

## Addendum 2026-11-05: true production gate + import prefix bug

`prodtrack2.py` (clean pagecrops, current chain, layout backend swap):
classical 0.9109–1.1100 vs neural 0.8565–1.0570 — both far from the
oracle 0.72–0.78, and classical over-segments clean pages too (42–57
staves at min-fill 0.10, tuned for degraded photos). `prodphoto.py`
(degraded10 phone photos, ingest → classical layout → onnx+classical
detect → voiced map): 0.9555–2.0290, seven pages at the 1.0 floor.
Photo error mass is part-correct but pitch+duration wrong throughout.

Root cause of part of the floor: `import` swallowed whole MuseScore
measures. `measure_items` ended the measure at any tag starting with
`</measure`, including `</measure-layout>` and `</measure-distance>`
inside the `<print>` header — notes AND the `<divisions>` after the
header vanished, so sample refs came out at raw-ticks/480 (e.g. eighth
= 0.0063 "beats", 80x too small) while ds0005 (no print header, plain
measures) was unaffected. Fixed to exact `</measure>` with TDD tests
(`import_reads_divisions_after_print_header`,
`import_bisect_print_vs_direction`; 18 lib tests green, clippy/fmt
clean). Photo refs regenerated sane (sample01-p2: 0.5/1/2/4/5/12).
With wired flag+beam evidence (`prodphoto_flag.py`): 0.9839 / 0.9804 /
1.0000 / 1.7051 / 0.9919 / 1.0000 / 1.1667 / 1.0000 / 0.9652 / 0.9614 —
duration-neutral on photos as expected (photo SER is layout/pitch-bound;
sample04-2 wobbles +2 edits). Oracle track is the content metric.

## Addendum 2026-11-05 (pm): neural photo gate + pitch attribution

`prodphoto_neural.py` (neural layout on degraded photos): 0.9719 /
1.0000 / 0.9538 / 1.6410 / 0.9597 / 1.0000 / 1.0820 / 1.1293 / 0.9348 /
0.9288 — wins 7/10 pages over classical by small margins, but both
over-segment wildly (neural 15–42 staves, classical 6–28; truth ~4–15).
Layout decides nothing while both detectors fail: on ds0005-1
pagecrops, classical lines miss 60/75 oracle lines by >2px (only 15
within tolerance) — row-fill maxima are pulled off the staff lines by
dense notation, so template-matching on classical lines is moot. The
neural row model (AUC 0.67) plus classical recall failure jointly force
a row-detector retrain; no grouping hack fixes either backend.
Scratch: `prodphoto_neural.py`.

Pitch error mass on the flag+beam oracle outputs (attrfb/pitchiv):
pitch-involved ~770 edits, dur-involved ~520, DEL 349, INS 110.
Pitch-only interval histogram: 1–2 semitones 88/210 (42%), 12+ 23
(11%). Of the 88 step errors: 25 are missing-key Bb (ds2/ds3, hyp
sharp of ref pc10 — unrecoverable at box level, needs staff-line
removal or key input), 63 pure-natural diatonic misassignments, 75% in
piano-upper at chordal onsets (42/46): split-fragment centers drift to
step boundaries (ds3: 76/421 head boxes near-boundary, half with stack
siblings). Key mass is blocked; chordal-step mass needs split-boundary
anchoring (TDD + gate). Scratch: `pitchiv.py`, `pitchpc.py`,
`pitchdir.py`, `pitchacc.py`, `pitchpart.py`, `pitchhi.py`,
`pitchchord.py`, `casedump.py`, `stepcheck.py`, `attrfb.py`,
`duronly_fb.py`.

DEL mass (349): 240 notes (166 eighths!) + 109 quarter rests.
Detector output vs symbox truth — rests 49/30/38/72 vs 64/70/78/47
(ds2/ds3 recall ~43-49%, ds4 over-fires), heads 332/334/421/287 vs
370/426/438/304. Fragment-vs-truth registration failed (x-fit
unreliable), but fill analysis shows boundary boxes are stretched
fragments (fill 0.650 vs 0.706), consistent with split drift. The
recurring structural blocker across rests/flats/beams/heads is
staff-line merging: rests/flats/beams touching lines form unclassifiable
blobs. Scoped fix: staff-line removal in symbol-detect (subtract lines
via staff map before connected components), TDD + gates — unblocks
line-merged rests, key flats, and learned beam recall at once.
Scratch: `delbreak.py`, `fragtruth.py`, `fragmap.py`, `fragoff.py`,
`cleffit.py`.

## Addendum 2026-11-05: flag detection leg (KEEP)

88% of pure duration errors are ref 0.5/0.25 called quarter, and symbox
truth shows 80–103 Hook (flag) boxes/page vs ~40 Beams: flagged singles
were invisible to the pipeline (no flag class anywhere). Built
`glyphdata5` (mkcropdata recipe + `Hook→flag`; 328 flag blobs) and
trained 5-class PatchNet (`patchnet_flag.pt`, ep14 acc 0.8638, VAL
recall notehead 0.942 / rest 0.90 / beam 0.894 / flag 0.982 / other
0.805; `glyphnet_flag.onnx`, parity 5.96e-08). Flag precision at argmax
is 0.512 (94 other→flag, small-blob confusion: dots/articulations, med
12×16px) but thresholding fixes it (p≥0.9: recall ~0.9, precision
~0.7+; p≥0.95: 0.864/0.754), so the mapper gates flags at
`FLAG_CONFIDENCE = 0.9` with beam-mirror geometry (x-column ±0.5sp,
within 4sp above/below).

Detector maps class 4→`flag` via a factored `label_for_class` (pure fn,
unit-tested for all arities; 3-/4-class behavior unchanged —
`noopflag.py` exact baseline repro with the refactored binary). Lesson
from the beam post-mortem applied: the 5-class model is NOT the primary
(it would regress heads/rests); flags enter only as aux evidence
(5-class run merged into the classical aux doc, mapper `has_flag` in
`note_dur`). 33 mapper + 27 detector tests green, clippy/fmt clean.

Oracle gate (3-class primary + flags in aux), full SER:
ds1 0.7576 (base 0.7812, −10), ds2 0.7206 (=, −0), ds3 0.7092
(base 0.7525, −22), ds4 0.7551 (base 0.7609, −2): −34 edits net, no
page regresses. Blind SER confirms: 0.6168/0.6061/0.5731/0.6427 vs blind
baseline 0.6425/0.6343/0.6335/0.6571. KEEP. Notes: inference emits
~300–590 flag boxes/page (fragments + FPs; geometry + 0.9 gate absorb
them); 5-class beams (precision 0.849 vs 4-class 0.632) are a follow-up
beam-evidence upgrade. Production wiring is DONE: `symbol-detect` gained `--evidence-model`
+ `--evidence-labels` (default `flag,beam`): the evidence model runs on
the same proposer boxes and appends listed labels with confidence to the
output doc, backend-agnostic (classical or onnx primary). `wireflag.py`
proves parity with the python-merge gate EXACTLY on all 4 pages.
`gatefb.py`: flag+beam evidence beats flags-only on ds1–3, holds ds4
(0.7506/0.7166/0.7033/0.7551: −42 edits net vs baseline), so the
`flag,beam` default stands — 5-class beams (VAL precision 0.849) are a
strict upgrade over classical-only beam evidence here. Blind fb:
0.6098/0.5960/0.5614/0.6427, all better than blind baseline.
Fixture `tests/glyphnet_flag5.onnx` (constant class-4) pins the
evidence path; detector 28 + mapper 33 tests green, clippy/fmt clean
(non-onnx dead-code warnings pre-existing).
Scratch: `mkcropdata_flag.py`, `train_glyph_flag.py`,
`export_flag.py`, `flagpr.py`, `flagfp.py`, `mergeflag.py`,
`noopflag.py`, `blindser_flag.py`, `mkfixture_flag5.py`,
`wireflag.py`, `gatefb.py`, `blindser_fb.py`.

Layout grouping: valley-aware twin-peak merging (RED→GREEN unit tests)
chained full pages on real data (classical 1 line/page, neural 4) and
was fully reverted with a note in `pick_lines`. Row-model probe (exact
Rust preprocessing replicated in Python/onnxruntime): both `rownet`
weights score AUC 0.67 lines-vs-background on clean crops (gap rows
score HIGHER than staff rows) — the neural layout path needs a
retrained row model, not better grouping.

## Addendum 2026-11-05 (pm): staff-line removal gate verdict (DEFER wiring)

`erase_staff_lines` (vertical-run guard, TDD RED→GREEN, 2 unit tests;
detector 27 + onnx 30 green, clippy/fmt clean) gated on real surfaces
with spacing-matched A/B arms (control = oracle spacing, empty lines;
treatment = same spacing + lines), release binaries:

- Clean render (`big500-renders/ds0001-1.png`, symbox oracle lines,
  40 rows): erase removes 81,736/387,776 dark px (21%) but splits
  NOTHING (319→319 components, same label counts, 102 px² box-area
  delta). The mega-blobs (e.g. 2245×667 px, fill 0.06) are
  barline/bracket/beam-connected systems, not line-connected — exact-row
  erasure cannot separate them. GT-IoU recall is unmeasurable here
  (classical emits system-spanning blobs on full pages either way).
- Warped photo (`big500-degraded10/ds0001-1_d0.jpg`, classical layout
  lines, spacing 9.0): 677→675 boxes with label churn — unknown 64→103,
  dot 62→18, void 52→36, beam 35→46, heads 245→227, rests 0→0. Erasing
  exact rows through warp-misaligned layout lines (row run-length mode
  8–9 px, not thin lines) fragments blobs into unknowns. No recall lift,
  unknown inflation is a regression signal.

Verdict: mechanism unit-proven, but wiring is REVERTED (production
`detect` untouched; fn kept + tested for the row-retrain future, one
`never used` warning in the pre-existing dead-code style). Trusted line
rows are the prerequisite — the row-detector retrain must land first,
then re-gate erase behind retrained lines. No ser-eval/ scripts or
ds0005 renders survive in-tree, so the ds0005 oracle SER re-gate waits
on re-rendered inputs.

## Addendum 2026-11-05 (pm): split-boundary anchoring (KEEP, WIRED)

Chordal pitch mass: 42 split-drift step errors — equal-count quantile
boundaries drift when an attachment (beam/stem) contributes extra wide
rows to one head, parking fragment centers on step boundaries
(ds3: 76/421 head boxes near-boundary, half with stack siblings).
`split_one_head` now anchors each interior boundary to the narrowest row
within 0.25sp (the neck between heads), with quantile fallback keeping
groups non-empty and ordered. TDD: `splitter_anchors_boundary_to_neck_
between_heads` (beam-dragged third stack) failed authentic-RED with
steps [2.5, 4.5], GREEN at [2.0, 4.0]. Detector 28 + onnx 31 green,
fmt clean, clippy errors 0. Real-page smoke (`big500-renders/ds0001-1`,
release, oracle map): 319 boxes, zero box/label changes vs pre-anchor —
no splittable neck-drift stacks on this page, no regression. End-to-end
proof of the 42-error mass still needs the ds0005 oracle SER harness.

## Addendum 2026-11-05 (pm): row-detector retrain (KEEP v2+v3, WIRED via --weights)

No surviving recipe for `rownet_pilot` (AUC 0.67, gap rows score higher
than staff rows), so retrained from symbox GT. Train: clean 300dpi
renders ds0001–ds0004 (26 pages, ~91k rows) with exact symbox line rows
as labels (|y-line|<=1 positive). Preprocessing mirrors
`onnx_model.rs` exactly (width 248 BILINEAR, binarize @140, 33-row
replicate windows). Same I/O contract (`patch` [N,1,33,248] → `logit`
[N]): drop-in, no seam change. Recipe:
`tmp-train/row-retrain/train_rownet.py` (v2, clean only) and
`train_rownet_aug.py` (v3, +1 geometry-preserving photometric copy per
page: blur, brightness/contrast, downscale, JPEG, noise — rows stay
exact). Arch: Conv(1,16,3x9)→/4 →Conv(16,32,3x5)→/2 →Conv(32,48,3x3)→
width-pool→FC(1584,128)→1, BCE pos-weighted, Adam 1e-3, 8–12 epochs,
RTX 4080. PYTHONIOENCODING=utf-8 required (torch export log emoji).

Held-out clean ds0005 (Rust `layout-staff --model neural` end-to-end):
v2 75/75 + 75/75 + 75/75 + 60/60 lines within 2px, 0 FP (vs classical
15/75 on pagecrops and pilot AUC 0.67); v3 AUC 1.0000/AP 0.9993 with
32–41 FP/page (augmentation trades clean precision for robustness).
Photo probe (no exact labels): v2 probs ~0 everywhere (no transfer);
v3 restores signal (d0 maxp 0.92/54 peaks, d3 0.99/84). Rust photo
layouts, complete 5-line staves: d0 CLASSICAL 7 vs V3 12, d3 CLASSICAL
2 vs V3 20 (v3 over-segments d3 — FPs group into phantom staves).
Weights: `tmp-train/row-retrain/rownet_v2.onnx` (clean-exact, erase
partner) + `rownet_v3.onnx` (photo-robust). No default weights in-tree;
pass via `--weights`. Follow-up: hard-negative mining (barlines/beams
are the confident FPs) and warp-aware training for photos.

## Addendum 2026-11-05 (pm): erase pagecrop gate (STAYS REVERTED)

Re-gated `erase_staff_lines` on 15 per-staff pagecrops of ds0005-1
(symbox staff bboxes ±2sp, oracle lines, spacing-matched control):
136 boxes control vs 142 erase, GT recall 0/356 notes, 0/64 rests,
0/37 beams in BOTH arms. The classical proposer emits cross-staff
mega-blobs (2124px `clef` spans survive erase) — line-merged rests are
a proposition failure, not a line-adhesion failure, so row-exact
erasure cannot recover them. Wiring stays reverted (production
`detect` untouched); fn + 2 unit tests kept for a future tight-box
proposer. Lesson: the DEL-mass fight moves to the proposer (learned
boxes), not preprocessing.

## Addendum 2026-11-05 (pm): learned proposer spike (PARKED, NOT WIRED)

Dataset built and reusable: `tmp-train/det-data/mkdet_data.py` —
symbox ds0001–ds0005 → 360 overlapping 1240px tiles (312 train +
48 held-out ds0005) + COCO JSON, 22,030 boxes in 7 classes (Note,
Rest, Beam, Hook, Accidental, NoteDot, Clef). Trainer
`train_det.py` (FasterRCNN-MobileNetV3, pretrained) + gate
`eval_det.py` (per-class recall @IoU 0.5).
Environment fix: venv shipped torchvision 0.29.1+cpu (no CUDA NMS);
installed matching `torchvision==0.29.1+cu126 --no-deps` from the
pytorch index (project .venv, NMS verified on CUDA).

Findings, all gated:
- Stock RPN (fg IoU 0.7) gives symbols ~zero positives → predicts
  background everywhere (loss falls, recall 0). Root-caused via
  anchor-GT geometry probe, not guessed.
- Fixed config: 6 sizes from 8px × 5 aspects (0.25–4) + fg 0.5 +
  low-quality matches (positives verified geometrically: 245–1730/tile,
  mean best-IoU 0.56) + backbone/head differential LR + warmup + clip.
- Best (30 epochs): train Note 45 / Rest 38 / Hook 38 / Clef 50 /
  Beam 14 / Accidental 9 / NoteDot 0; held-out ds0005 Note 25 /
  Hook 12 / Rest 3 / Beam 0.5 / rest ~0.

Verdict: real learning but far from production (train itself
underfits small classes; 4 training scores don't cover ds0005's
engraving). NOT WIRED — would regress the classical path. Next:
focal loss or class-balanced sampling, NoteDot needs higher-res
treatment (5px ≈ 1 FPN px), more training scores via symbox-extract,
or a heatmap proposer (fully-convolutional, ONNX-friendly — same
shape as the rownet win) instead of FasterRCNN (NMS export pain).

## Addendum 2026-11-05 (pm): key signatures (WIRED, flats + sharps)

Mapper ignored key: flat path existed but never fired on real boxes, and
sharps were unsupported ("Sharp keys are not detected"). Root causes,
both proven on symbox GT:
- Flat glyphs are stem-heavy (~2.5sp tall, all 89 GT flats exactly
  2.52sp): the box center sits ~1 half-step above the modified line, so
  center-based steps read treble Bb as C (0/8 GT flats detected). Fix:
  step from the bulb row (0.7 height fraction) for flat-tall boxes
  (h ≥ 2.0sp; shorter boxes keep center so clef-curl junk on C cannot
  promote to B — the junk-rejection guard). Validated: bulb reads B
  8/8, center 0/8.
- Sharp path added (order F,C,G,D,A,E,B; midi += 1), center-based
  (symmetric glyphs). Spelling stays flat-side (F# = Gb4), consistent
  with `midi_to_pitch`.
TDD: `voiced_offset_flat_bulb_still_flattens_degree` (RED B4 → GREEN
Bb4), `voiced_recurring_sharp_raises_degree` (RED F5 → GREEN Gb4);
old flat/junk tests still pass. Mapper 35 green, clippy errors 0.
GT probes (symbox boxes as primary+aux, oracle staves): ds0001-1 (Bb)
25 Bb out of 168 (ref: 21); ds0002-1 (F#) 52 Gb out of 305 (ref: 29
explicit F# — import only spells explicit accidentals, so hyp covers
all keyed F's). Mapper-only SER gate on ds0005 GT boxes: full SER
unchanged (~1.0, duration-dominated — every note already a substitution
on nominal durations), keyed-pitch matches 0 → 102/151 (68%), pitch-only
SER -0.003…-0.014. Full-chain SER proof waits on real durations
(beam evidence + learned proposer).

## Addendum 2026-11-05 (pm): beam association (WIRED, 4→6sp + tall split)

Duration F1 with perfect GT evidence was 0.77: only 123/370 heads saw
any beam level; 16ths ~0. Root causes on ds0005-1 GT: (1) the 4sp
association window truncates long stems (gap histogram: 68/46/35
heads at 2/3/4sp, then 8/10 at 5/6sp); (2) symbox merges 16th
double-beams into single 1.0–1.5sp boxes, so the same-side pair rule
never fires. Fixes: BEAM_ASSOC_SP 6.0sp (stays ~8sp+ clear of adjacent
staves) + split beam boxes h ≥ 1.25sp into quarter levels (1.0sp boxes
over-fire pairs across whole runs — gated). TDD:
`voiced_long_stem_beam_still_shortens` (RED 1.0 → GREEN 0.5),
`voiced_tall_beam_box_splits_into_sixteenth` (RED 0.5 → GREEN 0.25);
mapper 37 green. Gate: duration F1 0.768/0.769/0.761/0.765 →
0.782/0.797/0.781/0.778; 8ths 172/201/199/122 → 171/213/200/118;
16ths 2–3 → 13/3/11/11 (ref 8/13/21/15). Remaining: stems >6sp,
x-edge heads, dotted handling.

## Addendum 2026-11-05 (pm): photo head-to-head (ours SER 1.02; oemer blocked)

Full classical chain on warped photo ds0005-1_d0 (ingest deskew →
rownet-v3 neural layout → classical detector → voiced mapper with key
+ beams): SER 1.0165 (432 hyp / 425 ref), pitch-multiset P 0.37 R 0.45.
Same page with GT boxes: pitch F1 0.83. The 0.42 gap is the proposer:
mega-blobs and misassigned staves on real pages, exactly the parked
FasterRCNN item. Durations on photo: 265 quarters + 152 8ths (recall
still the bottleneck, not the mapper rules).
Oemer 0.1.8 (installed in .venv) cannot run here: its bundled model
fails shape inference on the installed onnxruntime
(`ConvTranspose ... pads must not contain negative values`), and no
py3.12-compatible older ORT exists to downgrade to. Head-to-head vs
oemer stays open pending an oemer-compatible runtime; the comparison
baseline for now is the project's own oracle/photo tracks above.
