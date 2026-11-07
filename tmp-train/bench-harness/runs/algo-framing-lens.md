# Algo research: framing + lens stages (`photo-degrade`)

Date: 2026-10-25. Scope: `data-gen/photo-degrade/src/main.rs` stages
**3a-frame** (photo framing: desk inset / tight crop, ~1.6–1.8% of wall)
and **3c-lens** (radial lens distortion resample, ~0% of wall).
Read-only study — no source changes. All line refs vs `main.rs` @ 2693 lines.

Baseline numbers used below: `tmp-train/bench-harness/BENCH.md` run B
(release, CPU, 3 pages 800×1100, seed 7, defaults → `s = 0.5`):
wall 414.5 ms / 3 pp ≈ **138 ms/pg**; `framing` 7.3 ms / 3 pp ≈ **2.43 ms/pg
(1.76% of wall)**; `lens` 0.3 ms / 3 pp ≈ **0.10 ms/pg (~0.07%)**.
Full-res scale factor for 2480×3508 (8.70 MP) vs bench (0.88 MP): **≈ 9.9×
pixels**; full-res wall ≈ 540–550 ms/pg (known best: fused GPU 4.3 s vs CPU
5.4–5.5 s per 10 pages). Per-pixel memory-bound stages scale ≈ linearly
with pixels, so framing is ≈ 24 ms/pg at full res (~4.4% of wall) — worth
killing even though it looks small on the bench.

Pipeline order around the two stages (the fusion constraint):

```
bend (resample, gated curl_px>0.25) → perspective (resample, gated)
  → [GPU: both fused in chain1] → 3a-frame (bbox scan + crop XOR pad)
  → rotation (resample, gated |deg|>0.05) → artifacts (sparse/pointwise)
  → wear (pointwise) → 3c-lens (resample, gated) → focus (blur)
  → lighting (pointwise) → CA (2-tap resample) → …
```

Framing sits between two resamples (perspective before, rotation after);
lens sits between pointwise stages with the nearest resamples 2 stages away
(rotation before, CA after). Any zero-marginal-pass fusion must respect the
intervening value-modifying stages — this rules out several "obvious"
fusions (see §5).

---

## 1. Current-code anatomy

### 1a. Framing (`degrade_file`, lines 837–891; helpers 1716–1830)

Per image, in order:

1. 2 RNG draws (`frame_roll`, then 4× pad *or* 4× cut amounts). Inset with
   p = 0.70 (`frame_roll < 0.70`), tight otherwise (line 847).
2. `frame_safe_px = max(round(0.002·min(W,H)), 3)` (line 855).
3. `notation_bbox[_thresh]` (lines 1716–1757): **full-frame scan** over the
   `f32` RGB buffer — per px: 3 loads (12 B), `(r+g+b)/3.0 < T` (the `/3.0`
   is a constant-divide → compiled to reciprocal multiply, but still a
   full streaming read of ~10.6 MB at bench size / ~104 MB at full res),
   threshold 128 (legacy) or 200 (train-res path, line 860–864 — catches
   pre-grayed/faded ink; see comment lines 1720–1727).
4. `quiet_margins` (1762): O(1) algebra from the bbox.
5. `clamp_cut_to_quiet` (1777): `cut[i] = min(desired[i], quiet[i]-safe)`.
   **This is the invariant: `cut[i] + safe ≤ quiet[i]` elementwise by
   construction.** Any swap must preserve it (see §4).
6. `apply_frame_cut` (1788): crop memmove, one read+write pass over kept
   pixels, exact-shift semantics (content `(x,y)` → `(x-cut_l, y-cut_t)`).
   Tight only, fires when clamped cuts are nonzero (~30% of images × P cut
   survives clamp).
7. `apply_frame_pad` (1810): allocate `(W+pad_l+pad_r)(H+pad_t+pad_b)`,
   memset DESK `[25,25,30]`, copy page at `(pad_l, pad_t)`. Same DESK tone
   the rotation stage uses (line 911) — relevant for swap F-B.

Estimated split of the measured 2.43 ms/pg (bench): bbox scan ~40–50%,
crop/pad copy ~30–35%, alloc+desk-fill ~15–20% (estimates — confirm with
finer `tick!` splits before implementing). No extra resample: framing is
pure integer-offset copies, so its cost is memory-bandwidth, not ALU.

### 1b. Lens (lines 1173–1234; `radial_factor` line 1699)

Per image: 2 draws (`dist_k1 = s·U(-0.18,0.30)`, `dist_k2 = s·U(-0.05,0.05)`),
fold of positive (pincushion) samples into negative (barrel) range
(lines 1187–1192), a ~34-iteration scalar `peak` scan to fit outward swell
to the `bleed = 0.004·min(W,H)` budget (`dist_fit_scale`, lines 1197–1212),
then the gated resample (lines 1213–1232: full-frame `buf.clone()` +
bilinear loop) firing only if
`dist_k1.abs() > 0.005 || dist_k2.abs() > 0.002`.

**Key finding: the gate provably never fires — the resample loop is dead
code on all inputs, seeds, strengths, and aspects.** Proof:

- Post-fold, `k1 ≤ 0, k2 ≤ 0`, so `f(r) = 1+k1·r²+k2·r⁴ ≤ 1` and decreasing
  in `r`; displacement `d(r) = (1/f_clamped(r)−1)·r·norm` is monotone
  increasing in `r` → peak is at corner `r_max = √((W/2)²+(H/2)²)/(min/2)`.
- For `f ≤ 1`, `1/f − 1 ≥ 1 − f` (difference = `(1−f)²/f ≥ 0`), and the
  `max(f, 0.2)` clamp preserves the lower bound (LHS = 4 ≥ 1−f for all
  reachable `f > −3`; reachable minimum ≈ +0.06). Hence
  `peak ≥ C1·|k1|` and `peak ≥ C2·|k2|` with `C1 = r_max³·norm`,
  `C2 = r_max⁵·norm` — in every regime, linear or clamped.
- Fitted values obey `|kᵢ'| = |kᵢ|·bleed/peak ≤ bleed/Cᵢ` when the fit
  engages, and `|kᵢ| ≤ bleed/Cᵢ` directly when it doesn't (peak ≤ bleed).
  With `bleed = 0.004·min`, `norm = min/2`: `bleed/C1 = 0.008/r_max³`,
  `bleed/C2 = 0.008/r_max⁵`. Since `r_max = √(1+(max/min)²) ≥ √2` for any
  rectangle: **`|k1'| ≤ 0.00283 < 0.005` and `|k2'| ≤ 0.00141 < 0.002`
  always.** Both gate arms fail unconditionally.
- Spot check (800×1100): `r_max = 680.1/400 = 1.700`, fitted `|k1'| ≤
  3.2/1966 = 0.00163`, fitted `|k2'| ≤ 3.2/5682 = 0.00056`. Same conclusion
  at 2480×3508 and at `s = 1.0` (bounds are strength-independent).

So the measured 0.10 ms/pg is just draws + the scalar fit scan; the
`buf.clone()` + bilinear loop never executes. This also looks like a
**product tuning bug, not just perf**: the 0.4%-of-min-dim bleed budget
plus the gate thresholds make the barrel look invisible by construction —
if the stage was meant to be visible, the budget (not the code speed) is
what needs revisiting.

---

## 2. Swap F-A — accumulate the framing bbox inside the last warp loop (no new pass, exact)

**Change.** The perspective warp loop (lines 747–757, CPU) already writes
every output pixel immediately before framing. Track the dark-pixel bbox
there: after computing `p`, compare `p[0]+p[1]+p[2] < 3.0*T` (threshold `T`
chosen by the same `rescale_k < 1.0` rule) and fold into running
`(x0,y0,x1,y1,found)`. Delete the standalone `notation_bbox[_thresh]` scan
at framing time. Fallback: keep the standalone scan for the rare path where
no warp loop ran (both bend `curl_px ≤ 0.25` and perspective gate off —
at `s = 0.5` both gates fire with P ≈ 1; the fallback matters at `s ≈ 0`).

- Which loop: perspective is the last writer before framing on CPU, so its
  output IS the framing-time buffer — the accumulated bbox is exactly what
  the standalone scan would return (same pixels, same threshold, up to
  ±1 ulp from replacing `/3.0 < T` with `sum < 3T`; use the latter form in
  both places or accept a possible ±1 px bbox difference on adversarial
  values — invariant-safe either way, §4).
- GPU path: needs a bbox reduction in/after chain1 (4-int device→host
  readback + a sync point). Cost/benefit there is worse; recommend CPU-only
  for F-A, or accept the CPU scan on the GPU path as-is (GPU framing tick
  is already 9.7 ms/3pp — dominated by other effects, out of scope).

**Expected gain.** Removes one full-frame streaming read (~10.6 MB bench /
~104 MB full-res) at the cost of ~1 predictable compare per px inside a
loop that already holds the pixel in registers (+~0.2–0.4 ms bench).
Net ≈ **0.6–1.0 ms/pg bench (~0.4–0.7% of wall)**,
≈ **6–10 ms/pg full-res (~1.1–1.8% of wall)**.

**Fidelity risk: NONE.** Bbox is bit-exact (same data, same threshold);
`quiet`/`cut`/`safe` downstream are untouched, so the `cut+safe ≤ quiet`
law holds exactly as today.

**Determinism: params bit-identical** (bbox consumes no RNG; no draw order
changes). No re-baseline needed. Cheapest swap to verify: assert fused bbox
== standalone bbox on the existing `frame_*` tests (lines 2260–2437).

## 3. Swap F-B — fold the crop/pad into the rotation resample (zero extra alloc + pass)

**Change.** Represent framing lazily as `(src_window, dst_offset, dst_size)`
and apply it inside the rotation loop (lines 904–937) instead of
materializing a cropped/padded buffer:

- Tight: rotation iterates over `rotate(cropped dims)` canvas; map
  dst → cropped-frame coords → add `(cut_l, cut_t)` → sample the original
  buffer. Canvas shrinks, so the rotation loop does *less* work than today.
- Inset: rotation canvas grows by the pad; sample the original buffer at
  `(x−pad_l, y−pad_t)` with the existing DESK fill outside — identical
  neighborhoods to rotating the padded buffer, since pad fill == rotation
  DESK fill (`[25,25,30]`, lines 911 / 1811).
- Rotation gate off (`|deg| ≤ 0.05`; P(fire) = 1−0.005/s, i.e. 0.99 at s = 0.5, 0 at s = 0):
  keep the legacy `apply_frame_*` path.

**Expected gain.** Removes one full read+write pass over the pre-frame
image plus one large alloc+fill (inset: up to +16% area at bench,
e.g. 36 px/side → 872×1172 vs 880k px). Net ≈ **0.7–1.2 ms/pg bench
(~0.5–0.9% of wall)**, ≈ **7–12 ms/pg full-res (~1.3–2.2% of wall)**;
tight pages additionally shrink the rotation loop itself.

**Fidelity risk: LOW.** One subtle non-identity: on tight pages the current
two-pass rotation blends a 1-px rim inside each cut edge against DESK
(sample_bilinear OOB of the cropped buffer), while the fused version blends
against the true neighboring page pixels. The fused output is arguably
*more* correct (no dark fringe inside cut edges); differences are confined
to a ≤1-px band inside cut edges on tight-rotated pages (~30% × ~99% ≈ 30%
of images). Inset pages are bit-identical. The `cut+safe ≤ quiet` invariant
is untouched — same cut values, applied lazily.

**Determinism: params bit-identical** (pad/cut/angle draws already precede
the rotation loop; the fused pixel pass consumes no RNG, so the ChaCha
stream is preserved). Pixels differ only in the rim band → re-baseline
outputs, keep params golden tests as-is.

## 4. Swap L-A — delete the dead lens resample (keep draws); conditional fusion recipe

**Change (primary).** Given the §1b proof, replace lines 1213–1232 with a
comment + `debug_assert!` documenting unreachability. Keep the draws and the
fit computation untouched (params `dist_k1/dist_k2/dist_fit_scale` and all
downstream stream positions identical). Optionally also drop the 34-step
scalar fit scan and record the closed-form bound — but that changes params
JSON, so prefer keeping it.

**Expected gain: ~0 ms.** The loop never runs; the 0.10 ms/pg residual
(draws + scalar scan) stays. Value is code clarity plus surfacing the
tuning question: if barrel distortion should be *visible*, the fix is a
product decision (raise the bleed budget ~10× and/or lower the gate), not
an optimization.

**Fidelity risk: NONE** (dead code removal; outputs bit-identical).
**Determinism: fully preserved** (stream + params unchanged).

**Re-enable recipe (only if product wants visible lens — do not implement
pre-emptively).** Fold the radial unwarp into an existing radial/planar
resample rather than a new pass: the CA loop (lines 1344–~1360) shares the
same center `(W/2, H/2)` and already pays 2 bilinear taps/px — adding the
luma tap at the radially-unwarped coordinate costs ~+50% of that loop vs a
standalone pass (clone + full read/write ≈ 20 ms bench / ~200 ms full-res
when the gate fires). Caveat: lens precedes focus+lighting while CA follows
them, so fusion across that gap reorders blur/lighting relative to the warp
(blur does not commute with warps; lighting is position-dependent) — the
honest version moves the *sampling* but evaluates lighting at source coords,
i.e. a small, review-sized semantic change with re-baselining, not a free
fusion. The alternative host — the rotation inverse map — has the same
reorder caveat against artifacts/wear placement (both are frame-coordinate
dependent). Either way: draws must be hoisted to preserve the current RNG
order, or the whole downstream stream shifts.

---

## 5. Swaps considered and rejected (do not implement)

1. **Stride/thumbnail bbox** (e.g. scan every 4th row, or bbox on a
   downsampled proxy): UNSAFE. A 1-px staff line at a non-sampled row, or a
   staccato/augmentation dot between sampled rows, would be missed → bbox
   shrinks → `quiet` overestimated → cuts can eat notation. Stride sampling
   can only shrink the bbox, i.e. exactly the wrong direction. A
   dark-preserving MIN-pyramid would be safe but still requires a full-res
   read pass, defeating the purpose. F-A dominates it (zero extra pass,
   exact).
2. **Pre-computing the bbox at load and propagating analytically through
   bend+perspective:** unsafe direction again — ink fade only removes dark
   pixels (safe, superset) but paper aging *adds* them (foxing clusters,
   water rims that read below threshold 200 per the line-1720 comment), and
   their extent is bounded only by large sampled radii (water radius up to
   0.45·min-dim). The required dilation would eat most of the tight-crop
   range. Rejected in favor of F-A, which measures post-aging pixels.
3. **Fusing lens into perspective/bend across framing+rotation+artifacts+wear:**
   changes artifact/wear placement coordinates (both are ink-aware /
   frame-coordinate dependent: `ink_grid` quiet cells, tear/stain siting).
   Would require moving those stages post-warp with new placement semantics
   — a product-level change, not an optimization. Same objection covers
   fusing framing's *bbox* anywhere pre-warp.

## 6. Combined arithmetic + verification plan

| swap | bench ms/pg saved (wall 138) | full-res ms/pg saved (wall ~545) | params change? | pixels change? |
|---|---|---|---|---|
| F-A bbox-in-warp | 0.6–1.0 (~0.5%) | 6–10 (~1.5%) | no | no |
| F-B framing⊂rotation | 0.7–1.2 (~0.7%) | 7–12 (~1.8%) | no | ≤1-px rim, ~30% imgs |
| L-A dead-loop removal | ~0 | ~0 | no | no |
| **Total** | **~1.3–2.2 (~1.0–1.6%)** | **~13–22 (~2.5–4%)** | — | — |

Residual framing cost after F-A+F-B: RNG draws + O(1) algebra + gate checks
≈ 0.3–0.5 ms/pg — i.e. framing converges to ~zero marginal passes *and* ~zero
marginal scans, which is the right end state for a 1.6% stage: two small,
exact, review-sized diffs.

Verification per swap:

- F-A: unit assert fused bbox == `notation_bbox[_thresh]` on existing frame
  tests + full-seed determinism check (params JSON diff empty across a
  10-page run); `PHOTO_DEGRADE_TIMING=1` before/after on bench inputs.
- F-B: pixel-diff harness — inset pages must be bit-identical; tight pages
  may differ only within 1 px inside cut edges (assert via diff mask); params
  JSON diff empty; invariant spot-check `cut+safe ≤ quiet` already covered
  by tests at lines 2337–2352 / 2648–2652.
- L-A: `cargo test -p photo-degrade` + binary diff of outputs/params on a
  multi-seed run (must be empty); keep a `debug_assert!(dist_k1.abs() <=
  0.005 && dist_k2.abs() <= 0.002)`-style tripwire so any future knob change
  that revives the stage fails loudly instead of silently adding a pass.
- Full-res confirmation on the canonical 10-page set at merge time
  (bench pages understate bandwidth stages ~10×).
