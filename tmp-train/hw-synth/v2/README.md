> [!IMPORTANT]
> **[STATUS: SUPERSEDED BY 2026-12-13 PM HANDOFF]** — Retained solely as an immutable historical record. Do **not** execute tasks or use thresholds from this file. For the active project charter, architecture specification, and task-by-task plan, start from [`../../../goal.md`](../../../goal.md), [`../../../docs/superpowers/specs/2026-12-13-practical-edge-omr-library-design.md`](../../../docs/superpowers/specs/2026-12-13-practical-edge-omr-library-design.md), and [`../../../docs/superpowers/plans/2026-12-13-practical-edge-omr-library-plan.md`](../../../docs/superpowers/plans/2026-12-13-practical-edge-omr-library-plan.md).

# hw-synth v2 — legible handwriting-style synthesis probe

Source crop (all routes): `ds0002-1.png` 768x768 band, `left=(w-768)/2`,
`top=0.18h` (same as v1 probe). Seed 1234, 20 steps, guidance 7.5,
sampler PNDMScheduler, fp16 on RTX 4080 SUPER. Prompts identical to v1.

## Files
- `v2_source_crop.png` — the exact input crop (ground truth reference)
- `v2_low_s015/020/025/030.png` + `*_params.json` — route 1, plain img2img
- `v2_cnny_s050_c10 / _s050_c07 / _s065_c10 / _s075_c10 / _s085_c10.png`
  + `*_params.json` — route 2, SD1.5 + ControlNet-canny, cv2.Canny(100,200)
- `v2_cnny_control_canny.png` — the control map (reused by all route-2 runs)
- `v2_ref_petaluma.png`, `v2_ref_musejazz.png` — read-only crops of the
  fontmatrix ceiling renders (different piece, sample01; NOT regenerated)
- `v2_detail_zoom.png` — src | low_s030 | cnny_s085, beamed-chord band
- `v2_metrics.json` — edge-IoU / dark-pixel-recall / MAD vs source crop
- `v2_compare_grid.png` — 4x4 labelled comparison grid (plain PNG)
- `v2_*.py` — the three generation scripts + metrics/grid script (tmp-only)

## Legibility check (how)
1. Viewed every output full-res: all noteheads, stems, beams, augmentation
   dots, barlines present at source positions; lyrics read
   "blowskeen and bit ter," character-perfect in ALL v2 outputs
   (v1 s040 garbles them: "didwaRtien cand woR ter"; v1 s060 worse).
2. Metrics vs source crop (`v2_metrics.json`): ControlNet holds edge-IoU
   0.71-0.77 (vs 0.49-0.56 route 1, 0.37-0.46 v1); dark-recall 0.77-0.90.

## Verdict
- Route 2 `v2_cnny_s085_c10` is the best SD synthesis: fully legible with
  visible ink/paper hand character. Eval-grade / augmentation-grade ONLY —
  not training-grade (strokes still neat, dark-recall 0.77 from ink thinning).
- Training-grade label-preserving handwriting = the engraving-font route
  (Petaluma/MuseJazz in `data-gen/score-corpus/renders-fontmatrix/`,
  rendered from ground-truth MusicXML). No SD route tested here matches it.
- Weights: `lllyasviel/sd-controlnet-canny` (Open RAIL-M, not GPL), cached in
  `../.hf-cache` (+1.4 GB). Lineart/softedge NOT tried (needs controlnet_aux
  + torchvision, absent from .venv); canny is the strictest anchor anyway.
