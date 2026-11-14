# S16 — Real print-and-shoot pairs: protocol (kit ready, capture pending)

Source spec: `spikes.md` S16. Goal: 200–500 real-camera page pairs to close
the synthetic→real optical gap before S13. Print list
(`tmp-train/mvd/s16_print_list.json`, seed 16) is DONE and verified
(300 pages, 50 per font, 250 distinct stems, 0 missing PNGs, 0 `gate20`
leaks, 0 `suite31` overlaps). What remains is physical: print, photograph,
align. No training may touch these pages until quarantine re-check passes.

## 1. Print

- Print each of the 300 PNGs at 100% scale (t32 renders are 300-dpi page
  PNGs; fit-to-page OFF, one PNG per sheet, black on white office paper).
- First-article check: measure a printed staff space against the PNG's
  `space_px` (from the t32 sidecar tables where available); scaling error
  must be < 1%. If the printer rescales, fix the driver setting, never the
  file.

## 2. Photograph (capture matrix)

- 2–3 phones (e.g. flagship + mid-range + old sensor), each page shot with
  at least 2 devices → 600+ raw captures from 300 sheets.
- Desk lighting: overhead warm + window daylight + dim evening lamp; at
  least 100 pages under each. Handheld, natural perspective (15–45° yaw,
  slight pitch), page flat on a contrasting desk pad. No flash.
- Naming: `<stem>_<font>-<page>__<phone>_<light>.jpg`
  (e.g. `lc6583477_Bravura-1__pixel6_daylight.jpg`). Keep EXIF.
- Store under `data-gen/score-corpus/s16-photos/` (git-ignored pixels;
  committed manifest only). Never copy `gate20/` or `suite31/` pages here.

## 3. Align (to be built against the first real captures)

- Stage A (global): detect the paper quad → homography to the source PNG
  corners (desk-pad contrast makes this robust; `cv2` is in `.venv`).
- Stage B (local refine): thin-plate-spline fit from staff-line control
  points (engraver-exact staff tables from the t32 sidecars / symbox path)
  to the detected staff lines in the photo; residuals must be ≤ 2 px
  median or the pair is rejected.
- Output per pair: aligned photo PNG (same pixel frame as the source) +
  sidecar row (geometry table) + params JSON (device, lighting, homography
  + TPS coefficients, residual). Pairs reuse the `hybrid_staff.jsonl`
  sidecar schema so S13 can ingest them unchanged.

## 4. Acceptance (feeds S13)

- ≥ 200 accepted aligned pairs (target 300+), each with residual ≤ 2 px,
  quarantine re-check clean (`gate20_leaked == 0`, `suite31_leaked == 0`).
- Quota check: ≥ 30 accepted pairs per font, ≥ 2 phones and ≥ 2 lighting
  conditions represented per font.
- Even ~5% real captures in the S13 mix is the expected photo-F1 lever
  (spikes.md S16 rationale); report photo-F1 delta vs the S10 control
  exactly as S10 did (+0.029 over S8base).

## Status

- DONE: print list + this protocol.
- PENDING (needs hands + phones + printer): print, shoot, aligner build,
  aligned corpus, quarantine proof. S16 stays `[ ]` in `todo.md` until
  acceptance passes.
