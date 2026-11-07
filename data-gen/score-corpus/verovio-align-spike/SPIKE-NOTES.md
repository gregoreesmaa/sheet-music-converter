# Spike notes — Verovio SVG-bbox measure→page alignment

## Objective

Twelve of twenty gate20 pages have no `bekern` ref because the frozen
`bekern --page N` procedure needs `page-number` attributes the Lieder
MusicXML lacks (or render pagination runs past XML breaks). Test whether
a second engraver (Verovio, offline subprocess) can supply the
measure→page/system map used to slice score-ordered MusicXML into
page-anchored refs.

## Procedure (as run; see `run_spike.py`, `engrave_worker.py`)

1. `engrave_worker.py` (only file importing verovio; subprocess-only):
   load score MusicXML, `renderToSVG` per page, walk `<g class="system">`
   → `<g class="measure">` in document order, map xml ids to score-order
   ordinals via the exported MEI (`xmlIdChecksum=True`).
   Options: scale 100, pageWidth 2100, pageHeight 2970, no header/footer.
   Verovio 6.4.1. Output: `<score>.map.json` (beside gate20, tmp+rename).
2. H0: verovio page k == MuseScore render page k (exact span match).
3. H1 (system-anchored): verovio system breaks ⊇ render page breaks;
   rendered pages = consecutive verovio systems matched by bar count;
   rendered-page bar anchor attempted via `layout-staff` classical
   barlines on the render PNG (outputs quarantined to spike dir).
4. Slice MusicXML to predicted span (stdlib ElementTree, ordinals —
   bekern keys on per-part measure ordinal, not `@number`), run frozen
   `bekern --page 1`, count `bar` tokens.
5. Validation on dev-probe quartet pages ONLY
   (sq7070319-1, sq7070781-3, sq8438915-5; frozen spans mirrored from
   `page_breaks`). Test-probe stays sealed.

## Results

- **H0 exact page-span agreement: 0/3.** Verovio repaginates freely
  (7/6/8 pages vs render 3/4/7). A second engraver does not reproduce
  MuseScore pagination — expected in hindsight, measured here.
- **H1 boundary coincidence (non-trivial): 2/5 (40%).** Ends: 2/3
  (60 ✓, 96 ✗, 80 ✓); starts excl. score-start: 0/2 (59 ✗, 74 ✗).
  Only sq7070319-1 covers exactly (aided by the score start).
- **Rendered-page bar anchor FAILED.** `layout-staff` classical
  barlines overcount 7–25x on clean dev renders (409 vs frozen 60;
  200 vs 38; 75 vs 7; 118 vs 9; 114 vs 0 — stems/text counted as
  barlines; a lyrics-only page yields 2 "systems"/114 "barlines").
  Automated H1 segmentation is impossible with the current detector.
  (Side finding for system-crop: its `max(1, detected barlines)` stub
  inherits this overcount.)
- **One-song result (ds0372, dev page ds0372-2, zero XML breaks):**
  sliced span 1–9 → `bekern --page 1` **parses** (500 tokens, 9 bars,
  0 graces). Render page 1 holds mm 1–9 (visual: 9 bars) → **bars match**.
  Verovio systems [1–6],[7–9] vs render systems [1–5],[6–9] (off by one);
  verovio pages (1) vs render pages (2).
- **Dev gate page ds0372-2 is lyrics-only** (verses 7/8/10/11, no
  notation) → correct page-anchored ref is **EMPTY (0 bars)**. The
  slice procedure cannot emit this; it needs an empty-ref protocol
  branch, never a fabricated note ref.
- **Blocker taxonomy (9 dev-blocked songs):** 6 pagination-blocked
  (`no page N`: ds0198-2, ds0364-3, ds0366-3, ds0367-2, ds0372-2,
  ds0382-2) vs 3 encoding-blocked (untypeable rest gaps the frozen
  bekern rejects: ds0091-3/m37, ds0091-5/m59, ds0324-7/m67).
  Verovio alignment cannot help the 3 encoding-blocked pages.
- **Determinism:** ds0372 re-engraved byte-identical (spans+ids) for
  fixed version+options+input. Cross-version stability untested.
- Frozen-span mirror validated on dev: frozen bar counts == dev ref
  `bar` counts (60/38/7).

## Bulk recommendation: NO-GO for Verovio alignment over the 15 blocked pages

1. Agreement far below usability (0/3 pages, 2/5 boundaries) with no
   tuning knob in sight (single default options; engravers differ).
2. No automated rendered-page bar anchor exists (detector unusable).
3. A third of dev blockers are bekern encoding limits, not alignment.
4. Some blocked pages are notation-free (dev-verified) and need an
   empty-ref protocol, not pagination.
5. Same verdict for crop-supervision spans: the verovio
   measure→system map is exact *within its own engraving*, but mapping
   verovio systems onto *render* systems still needs the missing
   cross-engraver anchor.

Recommended instead (dev pages only): (a) visual triage protocol that
emits EMPTY refs for notation-free pages; (b) bekern gap-fill work for
the 3 encoding-blocked; (c) revisit alignment only with a reliable bar
anchor (manual dev-only anchoring, or fixed detector).

## Open gaps

- Verovio options sensitivity unexplored (one default; time-box).
- No cross-engraver anchor (render-system ↔ verovio-system).
- Barline detector unusable for supervision counts (see side finding).
- Test-probe pages (6 blocked songs + 2 quartets) untouched by design;
  bulk estimates above cover 9 dev pages only.
- Repeats/endings: ordinal mapping assumed 1:1 (held here).

## Protocol incident (disclosed)

ds0368 was first attempted without checking its split; ds0368-2 is
TEST-probe. All ds0368 artifacts were deleted (map, slice, layouts);
no ds0368-derived number is used above or in `spike_report.json`.
Additionally, an early bar-count listing touched frozen test ref files
(read-only, pre-existing artifacts); those counts are not used for any
tuning or claim. Validation and visuals rest on dev pages only.
