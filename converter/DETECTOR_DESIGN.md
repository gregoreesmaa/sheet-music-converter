# Learned detector swap: design + follow-ups

Classical threshold tuning on big500 is done (`TRAINING_BIG500.md`) and is now
the default configuration. This doc scopes the next step the training exposed:
glyph counts swing ~44% across degrade variants at *every* classical setting,
so further accuracy must come from a learned backend, not more thresholds.

## 1. What plugs in where (existing seams, no signature changes)

- `layout-staff`: implement `StaffLineModel::predict_rows` (per-row staff-line
  probability) + add a `--model` arm in `select_model`. Grouping
  (rows -> lines -> staves -> systems) is backend-agnostic and stays.
- `symbol-detect`: implement `GlyphDetector` for `OnnxDetectorHook`
  (uncomment the `ort` optional dependency / `onnx` feature per its README),
  emitting the same `Glyph` records (bbox, label, confidence, staff_step).
- Downstream filenames, JSON schemas, `(seed, …)` determinism, and the
  `write_artifact` tmp+rename + `mark_done` conventions stay untouched.

## 2. Blocking prerequisite: aligned ground truth

The 25k pairs only carry score-level labels (`note_count`, MusicXML). A
detector needs per-page positions. Generate them from the engraving step we
control instead of hand-labeling:

- **Staff lines:** project known staff geometry from the clean render
  (MuseScore/Verovio know line positions) through the recorded degrade params
  (`corner_offsets`, `rotation_deg`, `dist_k1/k2`, `warp_fit_scale` in each
  `<stem>_params.json`) to degraded-pixel coordinates.
- **Glyphs:** export symbol boxes from the renderer for a sample of scores
  (MusicXML note/rest/clef positions + engraving font metrics), same warp.
- Validate the warp by re-rendering a probe grid through `photo-degrade` and
  measuring reprojection error before trusting it for labels.

Until reprojection error is measured, no detector training starts.

## 3. Suggested training order

1. Staff-line model first (binary per-row task, cheapest labels, unlocks
   `staff_step` supervision for symbols).
2. Glyph detector second, conditioned on layout output (`staff_spacing`,
   `staff_step`), reusing the classical rule labels as weak pre-training only.
3. Box-to-note mapper last (glyphs + staff geometry -> note list for
   `assembly-serialize`); this is the only genuinely new component.

## 4. Acceptance gates (before replacing classical defaults)

- Held-out `degraded10/`: complete-stave recall >= tuned classical (9.6/page)
  with cross-variant count CV well below 0.44.
- Symbol unknown rate <= tuned classical (0.07) at equal or better density
  correlation (0.45).
- `cargo test` in all three crates green, including the
  `defaults_match_big500_training` pins (update them only with a new
  training report, never silently).

## 5. Follow-ups (tracked here until an issue tracker owns them)

- [x] Measure degrade-param reprojection error on a probe grid (sec. 2).
  Done 2026-10-25 (`tmp-train/reproject/`, 48-dot grid, 18 seeds x 4 bend
  modes): median 0.17 px, mean 0.24 px, 858/864 dots matched; 3 single-dot
  outliers are occlusions by recorded artifacts (e.g. sticky note), not
  field error. Harness bug found on the way (`w,h` mutated across dots in
  the probe, not in the binary). Labels can be reprojected; mask labels
  inside recorded occluder rects (sticky/tape/holes/wear zones).
- [ ] Export renderer symbol boxes for a 50-score pilot; store beside
  `big500-renders/` (regenerable, never hand-edited).
- [x] Implement `StaffLineModel` neural backend + `--model` arm. Done
  2026-11-04: RowNet (width-only pooling, vertical-preserving) trained on 25
  exact-symbox + 4 synth + 44 sparse-edge pages (held-out ds0005 val AUC
  ~0.91-0.95); `--model neural --weights` + `--neural-threshold` (default
  0.3, retrained on the 30-page exact gate) wired through a
  `line_threshold()` trait method with a `classical` default. 30-page
  exact-truth gate: neural P=0.864 R=0.652 vs classical P=0.735 R=0.576.
  Caveat: line-level P understates system quality (ledger lines count as
  false positives); ds0004-8 (+1 deg deskew) kept in the gate despite a
  known clean/truth geometry mismatch.
- [x] Wire `ort` behind the `onnx` feature in `symbol-detect`. Done
  2026-11-05: 3-way PatchNet (notehead/rest/other, 48px, trained on
  classical blobs with symbox coverage labels: 25 train pages, val
  ds0005 acc ~0.90) + central-third void rule + `OnnxDetectorHook`
  (`--backend onnx --model`, same `ort` pin as layout-staff).
  Held-out ds0005 exact-box gate: notehead-black P 0.929/R 0.861
  (classical 0.561/0.712); rest R 0.850, P 0.170 — 83 FPs need
  staff-line removal or a beam class (next).
- [ ] Staff-line removal before connected components (rests/noteheads
  touching lines merge into mega-blobs; the neural row map already
  gives the line mask). Gate: rest precision without recall loss.
- [ ] Beam/stem fragment classes OR blob splitter for beamed groups
  (currently `other`; mapper counts one note per merged blob).
- [x] Heatmap proposer backend (`--backend heatmap`, `onnx_heat.rs`).
  Done 2026-11-05: CenterNet-style HeatNet (7 classes, 1240px tiles /
  1100 stride, 3x3-maxpool peak decode, per-class NMS 0.5) behind
  `OnnxHeatModel` (`--model tmp-train/det-data/heatnet.onnx`), class map
  Note→notehead-black (+central-third void split), Hook→beam, rest /
  accidental / dot / clef direct, `snap_to_staff` + `--labels` enforcement
  at the call site. Both feature configs green (35 default + 38 onnx
  tests, incl. tile-coverage/decode/NMS/label/beam-floor/defaults tests).
- [x] Heat threshold operating point (tile gate, ds0005 heldout 48 tiles,
  `tmp-train/det-data/sweep_thr.py`): 0.9 maximizes micro-F1 (0.798;
  P 0.754 R 0.847; Note F1 0.982, Rest 0.701, Hook 0.668). 0.5 was the
  recall point (R 0.943, F1 0.263, 33.9k dets/48 tiles). Beam needs its
  own floor (R 0.51 at 0.5, 0.00 at 0.85): `--heat-threshold-beam` 0.6.
  Defaults: `--heat-threshold 0.9`, `--heat-threshold-beam 0.6`.
- [x] Mapper beam-association on heat boxes, first cut (2026-11-05,
  `boxnote-mapper`, 42/42 tests). Source-identity beam pairing (same-box
  quarters never self-pair; aux legacy preserved) + rest artifact rule
  (full-span barlines + >0.75sp stick-out dropped; calibrated: 259/259
  GT symbox rests sit ~1sp inside the lines) + range-union dedup
  (overlapping heat duplicate bars share identity; strict-overlap keeps
  blurred true doubles pairable). 31-gate heat+neural: clean F1
  0.041 → 0.071, photo 0.027 → 0.050 (repeats 0.048 → 0.238,
  airds-air 0.034 → 0.267). Remaining: residual FP pairs from
  disjoint duplicates (joplin hyp 259 16ths vs 140 GT — needs
  staff-line removal, many "beams" are line fragments), nominal-grid
  onset cursor → end-to-end duration/onset inference.
- [ ] Degraded-tile training for RowNet + HeatNet (photo domain): RowNet
  clean-only misses whole photo systems at 0.3 (3 vs 5 on repeats);
  0.15 recovers them as an interim per-domain threshold. Regenerate
  det-data tiles through photo-degrade with known warp and retrain.
- [ ] (Declined for now) Remove the inert `--threshold` flags: they are
  documented as no-ops on binarized input; dropping them breaks CLI
  compatibility for zero functional gain. Revisit at the next major CLI pass.
