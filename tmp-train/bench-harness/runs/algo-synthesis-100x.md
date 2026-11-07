# 100x degrade-wall algorithm synthesis (9 pair-reports ranked)

Date: 2026-10-25. Baseline: GPU chain 3.50 s / 10 full pages. Shares used
below are that profile's (grain 15.0%, persp+chain1 13.1%, downscale 11.8%,
rotation 11.7%, aging 9.5%, ink 9.5%, capture 9.4%, noise+chain2 8.8%, wear
6.4%, jpeg 3.1%, load 2.4%, artifacts 1.9%, framing 1.6%). Each pair-report
lives in `tmp-train/bench-harness/runs/algo-*.md` with its own arithmetic,
parity gates, and explicit non-goals — this file only ranks and composes.

## Honest headline first

The nine crews found a real, stackable **~1.5–2x on the GPU path**
(~3.5 s → ~1.8–2.2 s), multiplicative with the already-shipped levers
(train-res ~5x where fidelity allows, N-way fanout, farm scale-out). Nobody
found a path to 100x *per-page wall*, and the reports collectively prove why:
an 8.7 MP f32 frame is 104 MB; at ~25 GB/s one full touch is ~4 ms, and ~10
touches remain even after every proposed fusion — a hard floor near
~40–80 ms/page vs today's ~350 ms/page, i.e. a ~4–8x ceiling for wall with
codecs already at ~1%. The todo.md 100x was always a *throughput* (pages/day)
product of fewer stages × fewer pixels × cheaper stages × parallel fan-out:
this stack is the "cheaper stages" factor, roughly doubling. The remaining
orders of magnitude live in `samples10`/farm fan-out, not in per-page ALU.

## Ranked implementation order (GPU-path wall impact)

| # | Proposal (report) | Est. wall | Risk | Notes |
|---|---|---|---|---|
| 1 | Coarse-grid smooth fields: aging/wear Swap 1 (`algo-aging-wear`) | −9–10% | low (analytic bound, stream-preserving) | biggest single item; stride-8 eval + bilinear upsample of 2–8-cycle fields |
| 2 | Composed bend∘perspective single pass, CPU + merged GPU kernel (`algo-bend-perspective` P1) | −6–7% CPU, −4–5% GPU | low (sharper output, gates untouched) | also deletes double-softening; needs golden re-baseline |
| 3 | Sliding-window ghost blur (`algo-ink-artifacts` P1) | −4.8–6.2% | low (≤1 LSB, sepblur precedent) | bit-identical modulo fp assoc order |
| 4 | Coarse mesh on composed warp (`algo-bend-perspective` P2, stacks with 2) | extra ~−5% | low (≤0.05 px analytic bound) | do not use stride 16 |
| 5 | Fused exposure+banding+noise into lighting apply (`algo-lighting-capture` Swap 1) | −3% | low (ulp reassoc + bit-exact noise) | CPU mirror of chain2's existing fusion |
| 6 | Motion-blur sliding window (`algo-lighting-capture` Swap 4) | −3% | low-medium (≤1 px tap quant, fuzz-gated) | largest capture sub-stage; clone disappears |
| 7 | Framing fusions F-A (bbox-in-warp) + F-B (frame⊂rotation) (`algo-framing-lens`) | −2.5–4% comb. | none–low (F-A bit-exact; F-B ≤1-px rim) | F-A CPU-only; keep standalone fallback at s≈0 |
| 8 | Rotate+downscale fused affine (`algo-rotation-downscale` A) | −8.7% train path | low (sharper; helps the wash) | full-res analog (rotation+maxwidth) unscoped but same shape — file as follow-up |
| 9 | Toner LUT + coarse blotch; clipped creases + coffee stamp (`algo-ink-artifacts` P2+P3) | −2–2.5% comb. | low / very low (bit-exact creases) | do with #3 (same files) |
| 10 | Wear bbox clipping + eraser snapshots (`algo-aging-wear` Swaps 2+4) | −2–2.5% comb. | none (bit-exact) | easiest first win; proves bbox-containment test pattern |
| 11 | Lighting coarse-grid vs row-incremental, pick winner (`algo-lighting-capture` Swaps 2/3) | −1–1.5% | bounded/near-zero | do NOT stack both |
| 12 | Raw-buffer training path + f32 sizing helper (`algo-jpeg-load` A+B) | −2.5–3% + warehouse→0 online | medium (API/contract work, not pixels) | biggest structural win; B first (shared helper) |
| 13 | CA single-channel + fuse-into-downscale; f32 box blur (`algo-focus-chromatic` Swaps 1–3) | ~−10% **CPU path only** | zero–low | GPU path already fuses these in chain2 — CPU/fallback benefit |
| 14 | Grain/noise de-modulo P1 + single-pass fusion P2 (`algo-grain-noise`) | −8–12%+ **banked-CPU path** | zero (bit-identical P1) | GPU path uses hash streams, not banks — CPU/farm-box benefit |

Stacking note (no double counting): multiplicative within a stage,
additive across stages. GPU-path realistic stack: 1 + 2 + 4 + 3 + 5 + 6 +
7 + 9 + 10 + 11 + 12 + (8-train only) + 14-CPU-only ≈ **~35–45% off** →
3.50 s → ~2.0 s / 10 pp (~1.7x). The 8 excluded-from-GPU items (13, 14 and
the CPU-only halves) are still worth landing: they speed the CPU fallback,
small farm shards (where thread-time converts to wall), and the
`--reduced`/train configs.

## Cross-cutting patterns (do these as policy)

1. **Coarse-grid + bilinear upsample** was independently rediscovered by
   three crews (aging/wear, ink blotch, lighting). Make it a shared helper
   with one analytic-bound test pattern, not three bespoke grids.
2. **Fuse, don't widen**: every crew's biggest win deletes a full-frame
   pass (grain+noise, exposure+banding+noise, bend∘persp, rotate+scale,
   frame⊂rotation). The CreaseField regression (419 → 663 ms) is the
   standing warning: never add a double buffer or second pass to fuse —
   fuse *in the existing loop* (in-register clamp, lazy windows).
3. **Dead code with proofs**: lens resample provably never fires (gate
   math in `algo-framing-lens` §1b) — delete with a `debug_assert!`
   tripwire, and keep the proof in the comment. Same treatment for any
   future gate (assert unreachability, don't just leave it).
4. **Bit-exact first**: P1-class swaps (de-modulo, bbox clipping, toner
   LUT, single-channel CA, snapshot cropping) need no params change and no
   re-baseline — land them before any bounded-error swap in the same file.
5. **Parity ladder**: max-abs (analytic) > u8-diff ≤ 1 (filter changes) >
   Otsu-F1 Δ < 0.005 (statistical) > detector parity (topology-adjacent:
   P4 noise, shared-luma). Match the gate to the risk class; never gate a
   topology change on ingest-PASS alone.

## Explicitly rejected (do not revisit without new evidence)

- Separable/low-rank grain or noise (white noise has no low-rank form).
- Forward-splatting warps (scatter + hole-fill ≥ pull cost; breaks the
  determinism contract).
- Distance-transform dropout (O(N) vs current O(stamps)).
- GPU offload of sparse ink/artifact work (launch dominates).
- libjpeg-turbo / pinned-buffer / params-cache micro-opts (sub-0.5%
  combined — evidence of codec exhaustion, not a roadmap).
- Direct-to-target-size decode (no PNG fast path exists; JPEG DCT-scale
  matches no used k).

## Recommended sequencing

Batch 1 (bit-exact, no params churn): grain P1, wear Swaps 2+4, ink P2a/P3,
CA Swap 1, lens dead-code removal, shared coarse-grid helper scaffold.
Batch 2 (bounded-error, one re-baseline): bend∘persp P1 (+GPU kernel),
ghost sliding window, aging/wear Swap 1, lighting winner, motion sliding
window, framing F-A/F-B. Batch 3 (structural): rotate+scale fusion (+GPU
port), raw-buffer path, sepblur-style GPU blur only if chain2 still shows.
Each batch: full suites green + 10-page bench + ingest gate before the next.
