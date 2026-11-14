# S16b — Screen-shoot real-camera pairs: protocol (kit ready, capture pending)

Variant of S16 that needs NO printer and ONE phone. The hypothesis is
unchanged (real sensor/lens statistics beat simulations): photographing
a screen still exercises a genuine optical pipeline (lens blur,
sensor noise, auto-exposure/white-balance, moiré from the pixel grid,
viewing-angle falloff) that `photo-degrade` only approximates.
Provenance: user rejected the 300-page/3-phone print variant as too
costly; this variant tests the same bar at ~1% of the cost. If it
fails, S16 is marked DROP per the spike rules and S13 runs synthetic-only.

## 1. Display

- Open `tmp-train/mvd/s16b_slideshow.html` in a browser (102 slides,
  17 per font, 97 works, quarantine-clean like the S16 list).
- Press F11 (fullscreen), browser zoom 100%. Black background is
  built in; the page image is letterboxed, never cropped.
- Monitor brightness fixed for the whole session (note the % in the
  capture log); do all 102 slides in one sitting if possible.

## 2. Photograph (one phone, ~30–60 min)

- Phone on a stable support (stack of books), back camera, flash OFF,
  tap-focus on the staff lines for the first slide, then lock AE/AF
  if the camera allows it.
- Fill the frame with the screen (small dark margin is fine and
  expected — the aligner finds the page quad, not the screen edge).
- Advance with click/Space/→ (one slide = one photo, in order).
- Three lighting conditions, ~34 slides each (the HUD shows `n / 102`
  so splits are easy): (a) daylight room, (b) warm lamp only,
  (c) dim room (screen as main light).
- Naming: `<stem>_<font>-<page>__screen_<phone>_<light>.jpg`
  (e.g. `lc6583477_Bravura-1__screen_pixel6a_daylight.jpg`, stem/font/
  page shown in the HUD corner). Keep EXIF.
- Store under `data-gen/score-corpus/s16b-photos/` (git-ignored
  pixels; committed manifest only). Never copy `gate20/` or
  `suite31/` pages here (the list is already clean: 0 leaks).

## 3. Align (built after the first captures land)

- Same pipeline as S16: paper-quad homography + TPS refine from
  engraver staff tables, residual ≤ 2 px or the pair is rejected.
- Output per pair: aligned photo PNG + sidecar row + params JSON,
  reusing the `hybrid_staff.jsonl` schema so S13 ingests them unchanged.

## 4. Acceptance (feeds S13; same bar as S10)

- ≥ 80 accepted aligned pairs, ≥ 25 per lighting condition,
  quarantine re-check clean.
- 10k-step fine-tune from ckpt-100000 WITH screen variants vs
  identical 10k-step control WITHOUT (S10 runbook): PASS = photo F1
  **+0.02** over control. Else S16 is marked DROP with this evidence.

## Status

- DONE: screen list (`s16b_screen_list.json`, seed 16, byte-identical
  rerun) + slideshow (`s16b_slideshow.html`, 102/102 paths verified)
  + this protocol.
- PENDING (one phone + ~1 h of wall time): shoot, aligner build,
  aligned corpus, quarantine proof, gate fine-tune.
