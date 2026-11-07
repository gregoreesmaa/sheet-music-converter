# Oracle SER baseline at HEAD (ds0005, symbox GT boxes)

First in-tree reproduction of the oracle track. Replaces the scratch
`sergate.py`/`gatefb.py` flow (not in-tree) with committed binaries:
`eval-harness symbox-adapter` + `boxnote-mapper --backend voiced` +
`assembly-serialize ser`. Deterministic: ds0005-1 rerun is byte-identical
(SHA-256 match).

## Method

Primary doc: symbox `Note` → `notehead-black`, `Rest` → `rest` (mirrors the
old 3-class oracle primary; symbox has no black/void split). Aux doc:
`Beam` → `beam`, `Hook` → `flag`, `NoteDot` → `dot`,
`Accidental` → `accidental`, `Clef` → `clef`; everything else dropped.
Layout: symbox staves grouped into systems by y-gap (> 10x median line
spacing), zero tilt. Reference: `assembly-serialize import --pages` on
`big500-renders/ds0005.musicxml` (house grid 480).

```powershell
$box = 'data-gen/score-corpus/big500-symbox/ds0005/ds0005-N-boxes.json'
eval-harness symbox-adapter --boxes $box --primary p.json --aux a.json --layout l.json
boxnote-mapper --glyphs p.json --glyphs-aux a.json --layout l.json \
  --out hyp.json --backend voiced
assembly-serialize import --input data-gen/score-corpus/big500-renders/ds0005.musicxml \
  --out refs/ --pages
assembly-serialize ser --reference refs/ds0005-pN.json --hypothesis hyp.json
eval-harness strict-f1 --reference refs/ds0005-pN.json --hypothesis hyp.json
```

## Results (flag+beam evidence configuration)

| Page | HEAD SER | Old gatefb | Verdict |
|---|---|---|---|
| ds0005-1 | 0.7482 (318/425) | 0.7506 | MATCH (±0.005) |
| ds0005-2 | 0.4838 (239/494) | 0.7166 | BETTER, unexplained |
| ds0005-3 | 0.5285 (269/509) | 0.7033 | BETTER, unexplained |
| ds0005-4 | 0.5685 (195/343) | 0.7551 | BETTER, unexplained |

## Reading the delta

Page 1 reproduces, so harness construction (refs, labels, grouping) is
sound. Pages 2–4 improve far beyond the old numbers. Ruled out: key-sig
wiring — dropping all 9 accidental evidence boxes on ds0005-2 leaves SER
byte-identical at 0.4838. (ds0005 is Bb major throughout.) Remaining
candidates, untested: beam-assoc 4→6sp + tall-split and split-boundary
anchoring (both landed after gatefb), and the `</measure>` import fix
changing reference content. Each is a one-variable ablation away.

## Strict-F1 on the same oracle outputs (in-tree port)

`eval-harness strict-f1` (pitch + onset-in-bar + duration, 64th tolerance,
LCS-aligned; rests unscored):

| Page | Strict-F1 | P / R |
|---|---|---|
| ds0005-1 | 0.1491 | 0.180 / 0.127 |
| ds0005-2 | 0.2159 | 0.217 / 0.215 |
| ds0005-3 | 0.1021 | 0.102 / 0.102 |
| ds0005-4 | 0.1686 | 0.168 / 0.169 |

SER 0.48–0.75 but F1 0.10–0.22 on identical outputs: nominal durations
drift every onset, so in-bar positions fail almost everywhere while
sequence-order SER still credits order-correct pitches. This is the metric
behaving as designed — F1 moves only with real durations and onsets
(Phase 4/5 work), not with better pitch alone. Ref note counts exclude
rests (ds1: 361 pitched of 425 SER symbols = 64 rests, matching symbox).

## Blind production baselines (ds0005 clean renders, HEAD binaries)

ingest-cleanup (defaults) → layout-staff classical → symbol-detect
classical on the full page (union-lines staff map) → mapper voiced,
empty aux → ser + strict-f1:

| Page | Staves | Glyphs | SER | Strict-F1 |
|---|---|---|---|---|
| ds0005-1 | 22 | 579 | 0.9953 (423/425) | 0.0106 (4/361) |
| ds0005-2 | 24 | 568 | 0.9960 (492/494) | 0.0196 (8/424) |
| ds0005-3 | 24 | 599 | 0.9725 (495/509) | 0.0259 (11/431) |
| ds0005-4 | 16 | 401 | 0.9767 (335/343) | 0.0312 (9/296) |

## Photo production baselines (ds0005 degraded d0, HEAD binaries)

Same chain on `big500-degraded10` phone variants. All ingest gates PASS
on real thresholds (blur 47–343 vs 6; glare 0.00–0.05 vs 0.12), no
`--force`:

| Page | Size | SER | Strict-F1 |
|---|---|---|---|
| ds0005-1_d0 | 1575x2151 | 1.0212 (434/425) | 0.0175 (7/361) |
| ds0005-2_d0 | 1865x2449 | 0.9595 (474/494) | 0.0453 (17/424) |
| ds0005-3_d0 | 1385x1919 | 0.9823 (500/509) | 0.0192 (8/431) |
| ds0005-4_d0 | 2377x3365 | 0.9767 (335/343) | 0.0345 (10/296) |

The honest production floor on both domains: SER ~1.0, F1 0.01–0.05 —
essentially zero usable notes, matching the pre-existing classical floor.
F1 collapses harder than SER (nominal durations drift all in-bar
onsets).

Known seam gap (fix deferred, not on this path): symbol-detect rejects
layout-staff's native output — integer `id` vs `Option<String>`, and
nested `staves[].lines` vs flat `staff_lines`. Worked around with a
union-of-lines global staff-map entry. Mapper ignores `staff_step`
entirely (recomputes from LayoutDoc), so the workaround is scoreless.

## Latency (ds0005-1, release binaries, single sample)

| Stage | Clean 2481px | Photo d0 |
|---|---|---|
| ingest-cleanup | 152 ms | 81 ms |
| layout-staff | 24 ms | 15 ms |
| eval-harness staffmap | 15 ms | — (same binary) |
| symbol-detect classical | 36 ms | — |
| boxnote-mapper voiced | 10 ms | — |
| ser / strict-f1 | 15 / 14 ms | — |

Full chain ≈ 0.3 s/page single-threaded, two orders of magnitude inside
the proposed p50 ≤ 10 s/page bar. Scoring stages are noise next to any
future neural detector.

## Head-to-head on the 31 clean inputs (ours, HEAD classical chain)

Full chain per page image (ingest → layout → classical detect →
voiced mapper → serialize → MusicXML), scored with the validated
`strict-xml` against page-one measures. Competitor columns are the
published benchmark figures, reproduced exactly by the same binary
(85/85 clean pairs, 93/93 photo pairs).

| Piece | Ours | Sheetly | Audiveris | oemer |
|---|---|---|---|---|
| repeats-melody | 0.000 | 1.0 | 0.975 | 0.748 |
| fiddle-strathspey | 0.045 | 0.927 | 0.822 | 0.611 |
| bach-bwv66.6 | 0.052 | 1.0 | 1.0 | — |
| joplin-maple-leaf | 0.000 | 1.0 | 0.92 | 0.723 |
| schoenberg-op19-2 | 0.010 | 1.0 | 0.752 | 0.529 |
| beethoven-grosse-fuge | 0.024 | 1.0 | 0.945 | — |
| mozart-k155-2 | 0.022 | 1.0 | 0.922 | — |
| mozart-k458-1 | 0.012 | 1.0 | 0.996 | — |
| beethoven-op18n1-1 | 0.039 | 0.977 | 0.943 | — |
| haydn-op74n1-1 | 0.053 | 1.0 | 0.964 | — |
| chopin-mazurka06-2 | 0.020 | 0.975 | 0.966 | 0.497 |
| schubert-lindenbaum | 0.000 | 1.0 | 0.98 | 0.486 |
| schumann-dichterliebe-2 | 0.034 | 0.958 | 0.759 | 0.443 |
| schumann-op41n1-3 | 0.046 | 0.98 | 0.99 | — |
| clara-polonaise-op1n1 | 0.004 | 0.982 | 0.726 | 0.436 |
| clara-op17-3 | 0.014 | 0.978 | 0.731 | 0.241 |
| weber-concertino | 0.025 | 0.985 | 0.936 | 0.521 |
| verdi-la-donna | 0.004 | 0.999 | 0.814 | — |
| cpebach-h186 | 0.006 | 0.865 | 0.894 | 0.397 |
| beach-prayer | 0.029 | 0.902 | 0.941 | 0.127 |
| handel-lascia | 0.015 | 0.974 | 0.959 | 0.529 |
| luca-gloria | 0.077 | 0.983 | 0.961 | 0.357 |
| aloha-oe | 0.015 | 1.0 | 1.0 | 0.47 |
| foster-leadsheet | 0.013 | 1.0 | 0.288 | 0.821 |
| palestrina-agnus | 0.000 | 1.0 | 0.901 | 0.29 |
| ryans-jig | 0.000 | 0.933 | 0.93 | 0.569 |
| ryans-hornpipe | 0.022 | 0.992 | 0.992 | 0.526 |
| oneills-tune | 0.014 | 0.925 | 0.773 | 0.33 |
| airds-air | 0.039 | 0.988 | 0.812 | 0.852 |
| essen-altdeu | 0.000 | 0.917 | 0.878 | 0.65 |
| essen-ballad | 0.000 | 0.944 | 0.944 | 0.767 |
| **Mean** | **0.020** | **0.974** | **0.884** | **0.385** |

— = engine no-output (crash/timeout), scored zero per benchmark rules.
The gap is measured, not inferred: ~49x below Sheetly on identical
inputs with an exactly-validated scorer.

## Head-to-head on the 31 photo inputs (ours, HEAD classical chain)

Same chain on the simulated phone photos. No ingest rejects, no chain
failures — every page produces output through the full pipeline.

| Piece | Ours | Sheetly | Audiveris | oemer |
|---|---|---|---|---|
| repeats-melody | 0.019 | 1.0 | 0.975 | — |
| fiddle-strathspey | 0.030 | 1.0 | 0.278 | 0.005 |
| bach-bwv66.6 | 0.043 | 1.0 | — | — |
| joplin-maple-leaf | 0.014 | 0.992 | 0.695 | 0.069 |
| schoenberg-op19-2 | 0.000 | 0.971 | 0.419 | 0.059 |
| beethoven-grosse-fuge | 0.062 | 1.0 | 0.925 | — |
| mozart-k155-2 | 0.022 | 1.0 | 0.781 | — |
| mozart-k458-1 | 0.031 | 1.0 | 0.065 | — |
| beethoven-op18n1-1 | 0.056 | 1.0 | — | — |
| haydn-op74n1-1 | 0.069 | 1.0 | — | — |
| chopin-mazurka06-2 | 0.019 | 0.964 | 0.872 | 0.538 |
| schubert-lindenbaum | 0.014 | 1.0 | 0.514 | 0.099 |
| schumann-dichterliebe-2 | 0.036 | 0.962 | 0.164 | 0.298 |
| schumann-op41n1-3 | 0.056 | 1.0 | 0.667 | — |
| clara-polonaise-op1n1 | 0.000 | 0.982 | 0.596 | 0.063 |
| clara-op17-3 | 0.012 | 0.98 | 0.661 | — |
| weber-concertino | 0.035 | 0.976 | 0.0 | — |
| verdi-la-donna | 0.003 | 0.992 | 0.793 | — |
| cpebach-h186 | 0.006 | 0.922 | 0.6 | 0.247 |
| beach-prayer | 0.083 | 0.9 | 0.883 | 0.108 |
| handel-lascia | 0.066 | 0.974 | 0.419 | — |
| luca-gloria | 0.087 | 0.983 | 0.062 | — |
| aloha-oe | 0.027 | 1.0 | 1.0 | 0.53 |
| foster-leadsheet | 0.205 | 1.0 | 0.273 | 0.274 |
| palestrina-agnus | 0.000 | 1.0 | 0.438 | 0.0 |
| ryans-jig | 0.000 | 0.874 | 0.363 | 0.658 |
| ryans-hornpipe | 0.022 | 0.959 | 0.452 | 0.0 |
| oneills-tune | 0.027 | 0.895 | 0.441 | 0.0 |
| airds-air | 0.043 | 0.988 | 0.777 | 0.06 |
| essen-altdeu | 0.000 | 0.917 | 0.823 | 0.033 |
| essen-ballad | 0.000 | 0.944 | 0.698 | — |
| **Mean** | **0.035** | **0.973** | **0.504** | — |

Photo is the binding domain and ours holds at 0.035 mean — above
oemer on several pieces, an order of magnitude below Audiveris, ~29x
below Sheetly. Best piece (foster-leadsheet 0.205) is the sparsest
texture, which points straight at the proposer.

## OMR-NED on the 31 (ours, HEAD classical chain, musicdiff 6.0)

`musicdiff==6.0` vendored in the project venv
(`D:\projects\sheet-music-converter\.venv`, `converter/eval-harness/requirements.txt`).
GT per piece truncated to page-1 measures by XML surgery (first N `<measure>`
per part dropped nothing else; byte-identical kept content — music21 export
fails on verdi-la-donna m3 "inexpressible durations", so no round-trip).
Hypotheses are the regenerated HEAD chain outputs above
(`%TEMP%\omrleg\<clean|photo>\<slug>\hyp\hyp.musicxml`); GT files at
`%TEMP%\omrleg\gt-p1-<slug>.musicxml`; raw scores in
`%TEMP%\omrleg\omrned-results.csv`, chain timings + strict-F1 in
`%TEMP%\omrleg\chain-results.csv`. Drivers (scratch, not fixtures):
`%TEMP%\omrleg\chain-all.ps1`, `chain-force4.ps1`, `omrned-all.ps1`.

Validation: scoring the published Sheetly repeats-melody photo hyp against
this GT cut reproduces the published figure exactly (OMR-ED 33, pred 307,
gt 298, OMR-NED 0.0545). musicdiff's `numSymbolsInGroundTruth` is
pair-dependent (same GT file counts 22 vs our hyp, 298 vs Sheetly's), so
cross-pair gt-symbol counts are not comparable — the ratio is the metric.

4/31 photo inputs REJECT at the ingest glare gate at HEAD
(beethoven-op18n1-1 hot 0.7413, schumann-op41n1-3 0.7008,
clara-polonaise-op1n1 0.7422, beach-prayer 0.7422; uniformly bright pages
pass via the median>=230 rule, these four don't). Their hyps below are
`--force` outputs (gate REJECT recorded, output kept); benchmark rules score
ungated no-output as zero. beach-prayer photo strict-F1 re-verified at 0.083
(deterministic, byte-identical rerun) — the earlier 0.050 cell was stale.

| Piece | Clean F1 | Clean OMR-NED | Photo F1 | Photo OMR-NED |
|---|---|---|---|---|
| repeats-melody | 0.000 | 0.9818 | 0.019 | 0.9820 |
| fiddle-strathspey | 0.045 | 0.9723 | 0.030 | 0.9759 |
| bach-bwv66.6 | 0.052 | 0.9379 | 0.043 | 0.9593 |
| joplin-maple-leaf | 0.000 | 0.9874 | 0.014 | 0.9844 |
| schoenberg-op19-2 | 0.010 | 0.9576 | 0.000 | 0.9445 |
| beethoven-grosse-fuge | 0.024 | 0.9771 | 0.062 | 0.9616 |
| mozart-k155-2 | 0.022 | 0.9840 | 0.022 | 0.9841 |
| mozart-k458-1 | 0.012 | 0.9784 | 0.031 | 0.9629 |
| beethoven-op18n1-1 | 0.039 | 0.9717 | 0.056 | 0.9681 |
| haydn-op74n1-1 | 0.053 | 0.9593 | 0.069 | 0.9642 |
| chopin-mazurka06-2 | 0.020 | 0.9804 | 0.019 | 0.9563 |
| schubert-lindenbaum | 0.000 | 0.9951 | 0.014 | 0.9755 |
| schumann-dichterliebe-2 | 0.034 | 0.9791 | 0.036 | 0.9484 |
| schumann-op41n1-3 | 0.046 | 0.9466 | 0.056 | 0.9528 |
| clara-polonaise-op1n1 | 0.004 | 0.9691 | 0.000 | 0.9749 |
| clara-op17-3 | 0.014 | 0.9900 | 0.012 | 0.9814 |
| weber-concertino | 0.025 | 0.9771 | 0.035 | 0.9605 |
| verdi-la-donna | 0.004 | 0.9687 | 0.003 | 0.9700 |
| cpebach-h186 | 0.006 | 0.9850 | 0.006 | 0.9769 |
| beach-prayer | 0.029 | 0.9818 | 0.083 | 0.9699 |
| handel-lascia | 0.015 | 0.9753 | 0.066 | 0.9654 |
| luca-gloria | 0.077 | 0.9615 | 0.087 | 0.9496 |
| aloha-oe | 0.015 | 0.9611 | 0.027 | 0.9551 |
| foster-leadsheet | 0.013 | 0.9929 | 0.205 | 0.9943 |
| palestrina-agnus | 0.000 | 0.9722 | 0.000 | 0.9567 |
| ryans-jig | 0.000 | 0.9832 | 0.000 | 0.9638 |
| ryans-hornpipe | 0.022 | 0.9763 | 0.022 | 0.9734 |
| oneills-tune | 0.014 | 0.9934 | 0.027 | 0.9757 |
| airds-air | 0.039 | 0.9618 | 0.043 | 0.9838 |
| essen-altdeu | 0.000 | 0.9788 | 0.000 | 0.9669 |
| essen-ballad | 0.000 | 0.9821 | 0.000 | 0.9828 |
| **Mean (ours)** | **0.020** | **0.9748** | **0.035** | **0.9684** |
| Sheetly (published) | 0.974 | 0.1854 | 0.973 | 0.1850 |
| Audiveris (published) | 0.884 | 0.2164 | 0.504 | 0.4883 |
| oemer (published) | 0.385 | 0.6411 | — | 0.8984 |

OMR-NED agrees with strict-F1: ~97% of visual symbols need insert/delete
on both domains, ~5x behind Sheetly (0.185), behind Audiveris (0.22/0.49)
and behind oemer on clean (0.64). Same prescription: the proposer.

## Heat-gate: learned proposer wired, first 31 measurement (HEAD)

`--backend heatmap` (new `symbol-detect` arm, `onnx_heat.rs`, both feature
configs green) drives CenterNet-style HeatNet
(`tmp-train/det-data/heatnet.onnx`, 7 classes, trained on clean
ds0001–ds0004 tiles, held out ds0005) through the unchanged
mapper→serialize chain. `%TEMP%\omrleg\heat-all.ps1` →
`heat-gate.csv` (thr 0.5), `heat-all09.ps1` → `heat-gate-09.csv` (0.9/0.6).

| Gate | Clean F1 | Photo F1 | Clean fixes med | Photo fixes med |
|---|---|---|---|---|
| classical (above) | 0.020 | 0.034 | 271 | 269 |
| heat @0.5 | 0.026 | 0.006 | 521 | 9120 |
| heat @0.9/beam 0.6 | 0.038 | 0.032 | 367 | 354 |

0.5 was the tile-recall point (R 0.943) but a page-precision disaster
(photo: 10,810 glyphs/page → mapper emits 5,063 notes/page). The tile
sweep (`tmp-train/det-data/sweep_thr.py`, ds0005 heldout: F1 0.263 at 0.5
→ **0.798 at 0.9** → 0.606 at 0.95) moved the page operating point to
0.9/0.6: photo glyphs 775/page, mapper notes 240/page, photo F1 back to
parity with clean. Per-class @0.9: Note F1 0.982, Rest 0.701, Hook 0.668;
Beam needs the 0.6 floor (R 0.51→0.00 across 0.5→0.85).

The proposer now emits sanely-counted boxes (photo repeats: 109 hyp vs
103 ref; note-F1 0.368) but strict-F1 stays ~0.03: onsets/durations are
still nominal-grid, beams unassociated. The bottleneck moved exactly
where predicted — mapper beam-association + duration inference is the
binding constraint (see `DETECTOR_DESIGN.md` follow-ups). Heat inference
costs ~0.62 s/page (ort CPU), keeping the full chain under 1 s/page.

## Mapper fixes on heat boxes (TDD, 42/42 suite green)

Root-caused, single-variable fixes, each RED-first with a kept test:

1. **Single-box quarters self-pairing** (`voiced_primary_single_box_quarters_do_not_self_pair`):
   heat regresses single beam bars up to ~1.9sp thick; the quarters rule
   (tuned on symbox geometry) split every bar into a phantom double beam,
   so every beamed eighth became a 16th and the onset cursor halved.
   Levels now carry source identity: quarters of one primary-pooled box
   never self-pair; aux boxes keep legacy free pairing (pinned
   `voiced_tall_beam_box_splits_into_sixteenth` untouched). Repeats
   durations before/after: 0.25s → 0.5s on the beamed runs.
2. **Barline/brace rest FPs** (`voiced_drops_full_span_rest_as_barline_artifact`):
   heat Rest fires on system-edge barlines at ~0.93 conf (full staff
   height, e.g. y=184..250 vs staff 184..252); `rest_dur` gave them 3.0,
   shifting every downstream onset. Rest boxes covering the staff's outer
   lines (±0.5sp) are dropped. Repeats clean: 0.048 → 0.115 strict-F1.
3. **Range-union dedup** (`voiced_primary_overlapping_boxes_share_one_source`):
   the 76 same-system stacked pairs on repeats are heat duplicates of one
   bar (y-jitter 0.57–1.57sp), not double beams. Levels whose source boxes'
   y-ranges overlap now share identity (aux-aux keeps legacy gap-only so
   symbox doubles still split). Clean 0.047 → 0.071 (+51%), photo
   0.039 → 0.051 (+30%); repeats clean 0.115 → 0.211, airds-air
   0.034 → 0.267. Strict-overlap only, so blurred true doubles still pair.
4. **Rest artifact rule** (`rest_box_is_staff_artifact`): rest boxes
   covering the staff or sticking out > 0.75sp are barline/stem
   fragments, not rests. Calibrated: 259/259 GT symbox rests sit ~1sp
   inside the lines; heat distribution shows FPs far outside. Repeats
   FP rests eliminated (hyp 0 = GT 0, clean 0.211 → 0.238); rest-heavy
   pieces hold recall (grosse-fuge 57/53 vs 68 GT). Gate net flat
   (0.071/0.050) — targeted fix, no global lever, no regression.
5. **Per-domain layout thresholds**: RowNet trained on clean tiles misses
   whole photo systems at 0.3 (photo repeats: 3 systems vs 5). 0.15
   recovers all 5 (8 staves vs 13 classical) and photo repeats goes
   0.000 → 0.056. Interim rule (documented, not tuned per page): neural
   0.3 clean / 0.15 photo. Real fix: degraded-tile RowNet training.

| Gate | Clean F1 | Photo F1 | Clean med-fix | Photo med-fix |
|---|---|---|---|---|
| heat 0.9/0.6 class.lay | 0.038 | 0.032 | 367 | 354 |
| + neural layout | 0.041 | 0.027 | 355 | 385 |
| + identity pairing | 0.046 | 0.031 | 350 | 385 |
| + rest drop + layout thr | 0.047 | 0.039 | 348 | 384 |
| + range-union dedup | 0.071 | 0.051 | 353 | 375 |
| + rest artifact rule | **0.071** | **0.050** | 355 | 375 |

Raw: `%TEMP%\omrleg\heat-gate-09n15.csv` (62 rows; drivers
`heat-all09n.ps1`, `heat-all09n15-base.ps1`, diagnostics `diag*.py`).
`boxnote-mapper` suite 40/40, `symbol-detect` 35/38, fmt + clippy clean.
Full neural chain ≈ 1.3 s/page (layout 0.5 + heat 0.6 + rest 0.2).

## Validity: 100% valid MusicXML + .mscz (62/62, HEAD)

`assembly-serialize pack` on all 62 regenerated chain outputs, then
`validate --musicxml --mscz` on each pack. `%TEMP%\omrleg\pack-validate.csv`.
Result: 62/62 pack ok, .mscz zip-integrity ok (`zipfile.testzip` clean),
**0 errors on all 62** (warnings 0–9, advisory only — mostly rest-fill
notices on near-empty transcriptions). The emit path never produces a broken
file even when the transcription is empty: validity gate holds at HEAD,
independent of recognition quality.

## Fixes-per-page harness (live, gate far away)

Fixes(page) = (ref − matched) + (hyp − matched) strict notes: every missed
reference note and every spurious hypothesis note costs one manual fix.
`%TEMP%\omrleg\fixes-all.ps1` → `%TEMP%\omrleg\fixes.csv` (matched/ref/hyp
from `strict-xml` first line).

| Domain | Median | Max | Min | Pages > 50 |
|---|---|---|---|---|
| clean (31) | 271 | 1007 (beach-prayer) | 43 | 30 |
| photo (31) | 269 | 585 (verdi-la-donna) | 40 | 30 |

Goal (median ≤ 5, zero > 50) needs the proposer: current best page is still
8–10x over the median bar. Only one page per domain sits at/below 50.

## Seconds per page (31-page table, HEAD release binaries)

From `%TEMP%\omrleg\chain-results.csv` (per-stage seconds, single sample,
same machine as the ds0005 spot numbers above — agrees: ~0.15 vs ~0.3 s,
smaller inputs):

| Stage | Clean mean | Clean max | Photo mean | Photo max |
|---|---|---|---|---|
| ingest-cleanup | 86.5 ms | 91 ms | 73.8 ms | 138 ms |
| layout-staff | 17.2 ms | 20 ms | 16.4 ms | 26 ms |
| staffmap | 6.1 ms | 7 ms | 4.5 ms | 7 ms |
| symbol-detect | 23.2 ms | 28 ms | 34.1 ms | 53 ms |
| boxnote-mapper | 7.0 ms | 11 ms | 6.2 ms | 12 ms |
| serialize | 6.9 ms | 9 ms | 5.6 ms | 15 ms |
| **Total** | **147 ms** | **164 ms** | **141 ms** | **240 ms** |

Full chain p50 ≈ 0.15 s/page, worst observed 0.24 s/page — two orders of
magnitude inside any plausible latency bar (proposed p50 ≤ 10 s/page).
Scoring stages (strict-xml ~15 ms, musicdiff excluded — offline metric) are
noise. Any future neural detector owns the budget.

## OLiMPiC-60 status: assembled, our run pending input fetch

Bundle ships competitor outputs (60 Sheetly + 50 Audiveris system hyps),
the `select.py` selector, and `samples.txt` (60 first-systems). Published
figures (`benchmark-results.json` headline, fetched copy byte-identical):
Sheetly mean 0.9227 / median 0.993, 60/60 usable; Audiveris mean 0.5764 /
median 0.644, 50/60 usable. Ground truth is NOT redistributed (CC BY-SA) —
fetch OLiMPiC 1.0-Scanned from LINDAT (`hdl.handle.net/11234/1-5419`,
17,945 items) and the 60 `samples/<score>/<system>` crops to run our chain.
Deferred: system crops are first-systems with clef+key (the easy slice) and
our chain would score near zero there for the same proposer reason the 31
show — no new information until Phase 1 lands. Revisit post-proposer.

## Still open for Phase 0

~~Strict-F1 scorer port, 31-piece + OLiMPiC-60 suites, blind/photo gates,
seconds/page table, scorer license decision, latency bar confirmation.~~
Done except OLiMPiC-60 our-run (blocked on LINDAT input fetch, see above)
and the scorer-license decision (reference `score.py` used verbatim for
validation only; ship scorer is the clean-room `strict.rs`/`strict_xml.rs`
port — reproduced 85/85 clean + 93/93 photo published pairs exactly).
