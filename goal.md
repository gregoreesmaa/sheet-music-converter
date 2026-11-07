# Session goal — System-level hybrid decoder to 10× lower error rate than Sheetly (active)

Earn our way from `0.00` held-out strict-F1 to **10× lower error rate and
correction effort than Sheetly** (`Strict-F1 >= 0.995` vs. Sheetly's `0.973`
[cutting note error rate from 2.7% to <0.3%], `OMR-NED < 0.02` vs. Sheetly's
`0.185`, and `<= 1–2` measure-atomic fixes/page), with 100% valid MusicXML
3.1 plus `.mscz` end-to-end and `< 2.0 s/page` published, gated strictly in
order on a frozen held-out benchmark the model never trains on.

## Gates (strictly in order — no skipping rungs)

1. **Gate 1 — Frozen Benchmark & Engraver-Exact System Data Lock:**
   - Frozen ≥20-page held-out gate (`data-gen/score-corpus/gate20/`,
     `dev-12` open / `test-8` sealed single pre-registered run).
   - System-level training pairs (`1 clean : 3 degraded`) and `gate20` dev
     system references derived **deterministically from engraver/renderer
     layout truth** (`big500-symbox` / layout XML or single-system renders;
     zero `STUB` spans, never classical barline guessing).
2. **Gate 2 — Passable System Grounding (Phase 1A Entry Gate):**
   - Held-out `gate20` degraded system **SER < 0.48 AND strict-F1 > 0.22**
     using `MvdNet` v2 (`H=256..384` system strips, anisotropic stride
     `8× vertical × 16× horizontal`, Apache-2.0 `timm` ConvNeXt-Tiny
     pretrained init, `batch_size >= 8`).
   - Must pass the **blank/shuffled image grounding probe** (blank input
     collapses F1 to ~0.00).
3. **Gate 3 — Credible System-to-Page Decoder (Phase 1B Stepping Stone):**
   - Held-out `gate20` degraded system **SER < 0.15 AND strict-F1 > 0.50**.
   - Stitched full-page median `proxy-fixes/page <= 50`, 100% valid
     MusicXML + `.mscz`, and `secs/page` published on `gate20`.
4. **Gate 4 — Parity with Classical/Commercial Baselines (Phase 2 Hybrid + Dewarp):**
   - Held-out degraded **strict-F1 > 0.90** (`proxy-fixes/page <= 15`) via:
     (a) **Canonical Staff-Line Rectification** (dewarping curved 5-line
     staves onto fixed `staff_space = 12 px` rows so vertical $y$ maps
     deterministically to pitch),
     (b) **Dual-Stream Keypoint Conditioning** (fusing `HeatNet`'s 0.982
     Note-F1 spatial heatmaps with raw pixels into the encoder), and
     (c) **Barline-Anchored Measure Decoding** (preventing onset drift
     across barlines).
5. **Gate 5 — Match/Beat Sheetly on Full Notation (Phase 3 Lossless `bekern+` at Scale):**
   - Held-out **strict-F1 > 0.975 AND OMR-NED < 0.08** on the 31-piece and
     `gate20` benchmarks by extending `bekern` to `bekern+` (mid-system
     clef/key/time changes, grace notes, slurs, articulations, dynamics,
     repeats) and scaling training across `mscx-5000` (~75k systems) with
     on-the-fly GPU augmentations.
6. **Gate 6 — 10× Lower Error Rate Than Sheetly (Phase 4 Closed-Loop Verifier):**
   - Held-out **strict-F1 >= 0.995** (`< 0.3%` note error rate vs.
     Sheetly's `2.7%`), **OMR-NED < 0.02** (vs. Sheetly's `0.185`), median
     **`<= 1–2` measure-atomic fixes/page** (zero pages > 10), and
     `< 2.0 s/page` via **Closed-Loop Render-and-Diff Measure Verification**
     + top-K measure lattice export.

## Standing rules for this goal

- **Version control first:** Maintain local Git version control (`git init`
  + `.gitignore`) and commit verified states before destructive edits or
  training runs.
- **Never guess synthetic labels with a detector:** System and measure
  supervision must come deterministically from the engraver/renderer, never
  from classical barline or staff heuristics.
- **No phase-skipping:** Do not build Phase 2–4 components until Phase 1
  passes Gate 2 (`strict-F1 > 0.22`) and Gate 3 (`strict-F1 > 0.50`).
- **Execution discipline:** Work done in subagents; one GPU subagent at a
  time (single RTX 4080 SUPER). Run 3-expert review subagents only at gate
  transitions or when a pre-registered kill criterion trips (never on a
  1-hour wall-clock timer).
- **Metric hygiene:** Gate on `strict-F1` + `OMR-NED` + `fixes/page` with
  bootstrap CIs; TER and SER are diagnostics only. Fixes numbers are
  `proxy-` labeled until the measure-atomic review UI exists. NOREF pages
  are excluded (never zero-filled); EMPTY refs use type-level
  `StrictOutcome`.
- **Checkpoint hygiene:** `ckpt-13000` is the frozen page-level baseline
  for paired statistical comparison only (never resume page-level training
  from it; `ckpt-17000` stays quarantined). System-level `MvdNet` v2
  initializes from Apache-2.0 `timm` ConvNeXt-Tiny weights.
- **Licenses stay permissive (MIT/BSD/Apache); no AGPL/GPL in the path.**

## Current position (2026-11-07 — gates unchanged, no rungs skipped)
- Phase 0 + T1.1–T1.5 done and committed. T1.6 in-flight: 5 training runs
  stopped (kill rules / crashes); free-run still garbage (beam F1 0–0.05).
- Diagnosis (measured, not projected): underfit (<1 epoch at kill points)
  + barline learning weakest (TF acc 46%); GT-prefix probes give zero
  benefit, so horizon-drift is out; blank-image baseline proves the model
  is nearly an unconditioned LM (image adds ~3pts).
- Path forward (reviewer re-check in flight as of this writing): C2
  training-code changes test-first → Phase A clean-only ~9h detached run
  with TF-accuracy kill gate → Phase B mixed ~4.5h Gate 2 shot; ~15h
  total. C1 beat-sums parked unless bars still lag; measure-rebuild and
  sampling-dose deferred/rejected on evidence. Antigravity consulted
  twice; next consult reserved for gate outcomes.
- Standing interpretation: `batch_size >= 8` in Gate 2 is met by effective
  batch (batch-4 × accum-2); micro-steps vs optimizer updates are stated
  jointly in every run spec.
