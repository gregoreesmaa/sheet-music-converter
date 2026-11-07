# Spike notes — MuseScore-native page-anchored ref derivation

## Objective

12/20 gate20 song pages lack refs because render pagination (MuseScore)
runs past the score-ordered MusicXML breaks (frozen `bekern --page`
needs `page-number` attributes). The Verovio second-engraver spike
returned NO-GO (0/3 exact page-span agreement — repagination is free).
Test whether the SAME engraver that made the renders (MuseScore 4.7.5
headless) can supply page-anchored splits: `--page N -o page.mscz`.

## Procedure (as run; dev-probe pages ONLY, test-probe never touched)

1. For each dev-song score, export each rendered dev page with
   `MuseScore4 --page N -o <id>-pN.mscz <score>.mscx` (per-process
   TEMP/TMP shard, `QT_QPA_PLATFORM` unset/removed, never offscreen;
   linger-check before every launch; stdout via pipe capture — `>`
   file redirect yields 0 bytes from this GUI-subsystem binary).
2. Convert each split to MusicXML (`MuseScore4 -o <id>-pN.musicxml`),
   strip standalone-reflow `new-page` prints (`s/ new-page="yes"//`,
   provenance copies kept in `xml/` vs `xml-stripped/`).
3. `bekern --page 1` on the stripped split (frozen
   `converter/assembly-serialize` binary). Zero-measure splits take
   the EMPTY-ref branch (0-byte `<id>-bekern.txt` + `-empty.json`
   sidecar) after visual confirmation — never a fabricated note ref.
4. Agreement checks: (a) split-vs-frozen byte identity where XML
   breaks exist; (b) frozen quartet bar counts (60/38/7 from the
   verovio-spike mirror of `page_breaks`); (c) visual bar counts off
   the rendered PNGs.

Rejected alternative: `--score-elements` JSON carries `measureIdx`
but NO page info — dead end for pagination (see
`ds0372-elements.json`).

## Results

- `--page` export splits by MuseScore's own pagination: measures AND
  text frames (VBox poem verses) are partitioned per page. p1 of
  ds0198 == full score measure-for-measure (63 `<Measure>`, 229
  `<Chord>`); p2 holds only the poem VBoxes.
- Scores WITH explicit breaks: render pagination == XML breaks.
  Split-p1 refs are SHA256-IDENTICAL to frozen-procedure ground-truth
  page-1 refs (ds0091-p1: 706 tokens/12 bars; ds0324-p1: 1839/16).
  Split spans equal XML spans exactly (ds0091-p3: 15 pos = mm26-40;
  ds0091-p5: 18 = mm55-72; ds0324-p7: 12 = mm65-76), triple-confirmed
  against visual system/measure labels on the rendered PNGs.
- Scores where render runs past XML breaks: `--page` extends coverage
  natively. ds0198-p1 parses (1196 tokens, 21 bars = all 21 score
  positions, visual: mm1-4/5-9/10-14/15-21); ds0367-p1 parses
  (698 tokens, 10/10 bars, visual mm1-10 + Fine); ds0372-p1 parses
  (500/9, prior visual mm1-9).
- Quartet agreement 3/3 exact: sq7070319-1 60 bars, sq7070781-3 38,
  sq8438915-5 7 — all parse, all equal the frozen spans.
- EMPTY branch 6/6: ds0198-2, ds0364-3, ds0366-3, ds0367-2, ds0372-2,
  ds0382-2 have 0 measures/0 chords at BOTH .mscx and .musicxml level
  (1-3 VBoxes each) AND are visually notation-free (verse-text pages).
  Refs are 0-byte `-bekern.txt` + `-empty.json` sidecars.
- Encoding-blocked 3/3 confirmed NOT alignment: ds0091-p3/p5 and
  ds0324-p7 splits reproduce the frozen gap errors at the fingerprinted
  offsets (split-m12 == score-m37, split-m5 == m59, split-m3 == m67;
  identical signature: gap/F4/staff(1,1)/tm-None and 0.065/Gb5/(2,1)).
  Spans are right; `bekern` needs gap-fill/stale-span work.
- Per-page dev results: 6 EMPTY refs + 3 parsed quartet refs emitted in
  `refs/`; 3 pages correctly yield NO ref (encoding-blocked, error
  recorded). 9/9 dev song pages + 3/3 dev quartet pages resolved to a
  disposition (ref or diagnosed blocker).

## Bulk recommendation: GO (with the strip step)

1. Cost is trivial: ~0.7 s per MuseScore launch, 2 launches/page
   (mscz + musicxml) + ms of bekern. Remaining bulk ≈ 25 song pages +
   11 quartet pages, single-threaded ≈ 2 min.
2. Protocol per page: export `--page N` → musicxml → strip
   `new-page` (standalone reflow artifact: ds0091-p5 reflows to 2 pages
   alone, break at split-m15 == score-m69 where the source has NO
   break) → `bekern --page 1`. Strip verified a safe no-op (8/8
   parsed refs hash-identical stripped vs unstripped).
3. EMPTY rule (all three must hold): 0 measures in split .mscx AND
   0 in split .musicxml AND visual notation-free. Emit 0-byte ref +
   sidecar; never fabricate.
4. Expected bulk yield: all 6 runs-past last pages EMPTY; mid-score
   pages parse except the 3 known encoding-blocked (need bekern
   gap-fill, orthogonal).
5. One transient MuseScore access-violation (0xC0000005) on a
   text-only split conversion; retry succeeded. Bulk should retry once
   per launch and linger-check every time.

## Open gaps

- Mid-score pages of runs-past scores untested here (only last pages
  exported for ds0364/ds0366/ds0382; only p1 for ds0367/ds0198/ds0372)
  — bulk covers them; partition-sums must equal score totals.
- Single-measure XML pages exist (ds0324-p2 = m17, p6 = m64); bulk
  must handle 1-bar refs.
- Repeats (ds0367 D.S./Fine) are score-order in refs, as frozen.
- Test-probe pages (8) untouched: no exports, no refs, no tuning.
- Frozen gate20 byte-untouched (this dir only; verify via git status).
- CPU-only; no training; no model involved.
- do_not_train honored (exclusion.json): these refs are eval
  references for held-out pages, never training inputs.
