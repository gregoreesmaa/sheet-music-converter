/**
 * Browser-native Adaptive Two-Gear (`effective_sp >= 10.0 px`) high-resolution
 * band tiler & stitcher for UniOMR-v2 (pure ES module, zero external deps).
 *
 * Works identically in Web Workers and Node (`node --test`).
 * Mirrors `tmp-train/mvd/staff_space_norm.py` + `tmp-train/mvd/band_tiler.py`
 * and `docs/superpowers/specs/2026-12-18-20plus-staff-highres-architecture.md`:
 *   1. `estimateStaffSpacePx(rgba, width, height, opts)`
 *   2. `computeEffectiveSp(nativeH, gear1H, staffSpacePx, opts)`
 *   3. `planTwoGearBands(nativeW, nativeH, staffSpacePx, sysYNorms, opts)`
 *   4. `cropAndResizeBand(rgba, width, height, band)`
 *   5. `stitchTwoGearBandTokens(bandResults, opts)`
 *   6. `runTwoGearDecode(nativeImg, opts, encodeAndDecodeBandFn)`
 */

export type PixelBuffer = Uint8ClampedArray | Uint8Array;

export interface EstimateStaffSpaceOptions {
  fallbackStaffSpacePx?: number;
  minSp?: number;
  maxSp?: number;
  confThreshold?: number;
  numStrips?: number;
  stripW?: number;
}

export interface StaffSpaceEstimate {
  staffSpacePx: number;
  confidence: number;
  detectedStavesEst: number;
}

export interface ComputeEffectiveSpOptions {
  minEffectiveSp?: number;
  maxGear1Staves?: number;
  estStaves?: number;
  detectedStavesEst?: number;
  forceGear2?: boolean;
}

export interface EffectiveSpResult {
  effectiveSp: number;
  needsGear2: boolean;
  scale: number;
  minEffectiveSp: number;
  reason: string;
}

export type SysYSpanEntry =
  | number
  | readonly [number, number]
  | readonly number[]
  | { y0?: number; y1?: number; y0Norm?: number; y1Norm?: number };

export interface PlanTwoGearBandsOptions {
  maxBandW?: number;
  maxBandH?: number;
  overlapFrac?: number;
  minEffectiveSp?: number;
  targetSp?: number;
}

export type TwoGearBandMode = 'single' | 'mode_a' | 'mode_b' | 'uniform';

export interface TwoGearBandSpec {
  bandIdx: number;
  y0Px: number;
  y1Px: number;
  yRangeNorm: [number, number];
  targetW: number;
  targetH: number;
  mode: TwoGearBandMode;
  effectiveSp: number;
  isLast: boolean;
  sysIndices?: number[];
}

export interface CropBandInput {
  y0Px: number;
  y1Px: number;
  targetW: number;
  targetH: number;
  yRangeNorm?: [number, number];
  bandIdx?: number;
  mode?: string;
}

export interface CroppedBandImage {
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
  yRangeNorm: [number, number];
  bandIdx: number;
  mode: string;
}

export type BandResultInput =
  | { tokens: string[] | string; mode?: string; bandIdx?: number }
  | string[]
  | string;

export interface StitchTwoGearOptions {
  minSimilarity?: number;
  maxOverlapSystems?: number;
}

export interface StitchTwoGearStats {
  bandsRun: number;
  systemsStitched: number;
  overlapSysDeduped: number;
  mode: string;
}

export interface StitchTwoGearResult {
  tokens: string[];
  stats: StitchTwoGearStats;
}

export interface NativeImageInput {
  rgba?: PixelBuffer;
  data?: PixelBuffer;
  width: number;
  height: number;
}

export interface TwoGearBandImagePayload {
  rgba: PixelBuffer | undefined;
  width: number;
  height: number;
  yRangeNorm: [number, number];
  bandIdx: number;
  mode: string;
}

export interface TwoGearDecodeMeta {
  yRangeNorm: [number, number];
  scaleId: number;
  bandIdx: number;
  mode: string;
}

export interface TwoGearBandDecodeOutput {
  tokens: string[] | string;
}

export type TwoGearDecodeBandFn = (
  bandImg: TwoGearBandImagePayload,
  meta: TwoGearDecodeMeta,
) => Promise<TwoGearBandDecodeOutput | null | undefined>;

export interface TwoGearDecodeOptions
  extends EstimateStaffSpaceOptions,
    ComputeEffectiveSpOptions,
    PlanTwoGearBandsOptions,
    StitchTwoGearOptions {
  gear1H?: number;
  staffSpacePx?: number;
  sysYNorms?: readonly SysYSpanEntry[] | null;
}

export interface TwoGearDecodeStats extends StitchTwoGearStats {
  gear: 1 | 2;
  needsGear2: boolean;
  staffSpacePx: number;
  confidence: number;
  effectiveSp: number;
  detectedStavesEst: number;
  bands?: TwoGearBandSpec[];
}

export interface TwoGearDecodeResult {
  tokens: string[];
  stats: TwoGearDecodeStats;
}

export const DEFAULT_MIN_EFFECTIVE_SP = 10.0;
export const DEFAULT_TARGET_SP = 14.5;
export const DEFAULT_CONF_THRESHOLD = 0.25;
export const DEFAULT_MAX_BAND_W = 2048;
export const DEFAULT_MAX_BAND_H = 1024;
export const DEFAULT_OVERLAP_FRAC = 0.12;
export const DEFAULT_MIN_STITCH_SIM = 0.70;
export const DEFAULT_GEAR1_H = 1408;

const SPECIAL_DROP_TOKENS = new Set(['<pad>', '<bos>', '<eos>']);
const SYS_TOKEN = '<sys>';
const PAGE_TOKEN = '<page>';
const SCORE_META_OPEN = '<score_meta>';
const SCORE_META_CLOSE = '</score_meta>';
const STAFF_DEF_TOKEN = '<staff-def>';

// ---------------------------------------------------------------------------
// Internal Math / FFT Helpers
// ---------------------------------------------------------------------------

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function floor16(v: number): number {
  return Math.max(16, Math.floor(v / 16) * 16);
}

function ceil16(v: number): number {
  return Math.max(16, Math.ceil(v / 16) * 16);
}

function round16(v: number): number {
  return Math.max(16, Math.round(v / 16) * 16);
}

function clamp16(v: number, lo: number, hi: number): number {
  const lo16 = ceil16(lo);
  const hi16 = Math.max(lo16, floor16(hi));
  const r = round16(v);
  return clamp(r, lo16, hi16);
}

function nextPow2(n: number): number {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

/**
 * In-place radix-2 Cooley-Tukey FFT.
 */
function fftRadix2(re: Float64Array, im: Float64Array, inverse: boolean): void {
  const n = re.length;
  // Bit-reversal permutation
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) {
      j ^= bit;
    }
    j ^= bit;
    if (i < j) {
      let tmp = re[i];
      re[i] = re[j];
      re[j] = tmp;
      tmp = im[i];
      im[i] = im[j];
      im[j] = tmp;
    }
  }

  const sign = inverse ? 1 : -1;
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const ang = (sign * 2 * Math.PI) / len;
    const wStepRe = Math.cos(ang);
    const wStepIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let wRe = 1.0;
      let wIm = 0.0;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
        const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextWRe = wRe * wStepRe - wIm * wStepIm;
        wIm = wRe * wStepIm + wIm * wStepRe;
        wRe = nextWRe;
      }
    }
  }

  if (inverse) {
    const invN = 1.0 / n;
    for (let i = 0; i < n; i++) {
      re[i] *= invN;
      im[i] *= invN;
    }
  }
}

function interp1d(arr: Float64Array, x: number): number {
  const n = arr.length;
  if (n === 0) return 0;
  const xc = clamp(x, 0, n - 1);
  const lo = Math.floor(xc);
  const hi = lo + 1 < n ? lo + 1 : n - 1;
  const frac = xc - lo;
  return arr[lo] * (1 - frac) + arr[hi] * frac;
}

function percentileSorted(sorted: Float32Array, q: number): number {
  const n = sorted.length;
  if (n === 0) return 0;
  const pos = clamp(q, 0, 1) * (n - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(n - 1, lo + 1);
  const frac = pos - lo;
  return sorted[lo] * (1 - frac) + sorted[hi] * frac;
}

// ---------------------------------------------------------------------------
// 1. Staff-Space Estimator (Horizontal Projection + Vertical Autocorrelation)
// ---------------------------------------------------------------------------

/**
 * Lightweight horizontal projection + vertical autocorrelation + 5-line comb
 * staff-space estimator on RGBA (or RGB/L) pixel buffers.
 */
export function estimateStaffSpacePx(
  rgba: PixelBuffer | null | undefined,
  width: number,
  height: number,
  opts: EstimateStaffSpaceOptions = {},
): StaffSpaceEstimate {
  const fallbackSp = Number(opts.fallbackStaffSpacePx ?? DEFAULT_TARGET_SP);
  const minSp = Math.max(3.0, Number(opts.minSp ?? 4.0));
  const maxSp = Number(opts.maxSp ?? 60.0);
  const confThreshold = Number(opts.confThreshold ?? DEFAULT_CONF_THRESHOLD);
  const numStrips = Math.max(1, Number(opts.numStrips ?? 16));
  const stripWReq = Math.max(4, Number(opts.stripW ?? 8));

  const w = Math.floor(Number(width) || 0);
  const h = Math.floor(Number(height) || 0);
  if (!rgba || w < 16 || h < 32) {
    return { staffSpacePx: fallbackSp, confidence: 0, detectedStavesEst: 0 };
  }

  const effMaxSp = Math.min(maxSp, h / 5.5);
  if (effMaxSp <= minSp) {
    return { staffSpacePx: fallbackSp, confidence: 0, detectedStavesEst: 0 };
  }

  const pixels = w * h;
  const channels =
    rgba.length >= pixels * 4 ? 4 : rgba.length >= pixels * 3 ? 3 : 1;

  // Avoid outer 8% scanner/desk borders when page is wide enough.
  const margin = Math.round(0.08 * w);
  const x0 = w - 2 * margin >= 32 ? margin : 0;
  const x1 = x0 > 0 ? w - margin : w;
  const span = x1 - x0;

  const effStripW = Math.max(
    4,
    Math.min(stripWReq, span >= 32 ? Math.floor(span / 4) : span)
  );
  const k = Math.min(numStrips, Math.max(1, Math.floor(span / effStripW)));

  const starts = new Int32Array(k);
  if (k === 1) {
    starts[0] = x0 + Math.max(0, Math.floor((span - effStripW) / 2));
  } else {
    const step = (x1 - effStripW - x0) / (k - 1);
    for (let i = 0; i < k; i++) {
      starts[i] = Math.floor(x0 + i * step);
    }
  }

  // Extract (K, H) horizontal-mean darkness profiles from narrow vertical strips.
  const strips: Float32Array[] = new Array(k);
  const invScale =
    channels >= 3 ? 1.0 / (255.0 * 3.0 * effStripW) : 1.0 / (255.0 * effStripW);

  for (let s = 0; s < k; s++) {
    const prof = new Float32Array(h);
    const sx = starts[s];
    for (let y = 0; y < h; y++) {
      let sum = 0;
      let idx = (y * w + sx) * channels;
      if (channels >= 3) {
        for (let c = 0; c < effStripW; c++, idx += channels) {
          sum += rgba[idx] + rgba[idx + 1] + rgba[idx + 2];
        }
      } else {
        for (let c = 0; c < effStripW; c++, idx += 1) {
          sum += rgba[idx];
        }
      }
      const dark = 1.0 - sum * invScale;
      prof[y] = dark < 0 ? 0 : dark > 1 ? 1 : dark;
    }
    strips[s] = prof;
  }

  // Vertical high-pass ReLU (boxcar baseline subtraction via prefix sums).
  let bgWin = 11;
  if (bgWin >= h) bgWin = Math.max(3, Math.floor(h / 2) | 1);
  const pad = Math.floor(bgWin / 2);
  const invWin = 1.0 / bgWin;
  const csum = new Float64Array(h + 2 * pad + 1);

  const validHp: Float32Array[] = [];
  let maxP98 = 0;
  const scratch = new Float32Array(h);

  for (let s = 0; s < k; s++) {
    const src = strips[s];
    const hp = new Float32Array(h);
    csum[0] = 0;
    const firstVal = src[0];
    const lastVal = src[h - 1];
    for (let i = 0; i < pad; i++) {
      csum[i + 1] = csum[i] + firstVal;
    }
    for (let y = 0; y < h; y++) {
      csum[pad + y + 1] = csum[pad + y] + src[y];
    }
    for (let i = 0; i < pad; i++) {
      csum[pad + h + i + 1] = csum[pad + h + i] + lastVal;
    }

    for (let y = 0; y < h; y++) {
      const localMean = (csum[y + bgWin] - csum[y]) * invWin;
      const v = src[y] - localMean;
      hp[y] = v > 0 ? v : 0;
      scratch[y] = hp[y];
    }

    scratch.sort();
    const p98 = percentileSorted(scratch, 0.985);
    if (p98 > maxP98) maxP98 = p98;
    if (p98 < 0.05) continue;

    const clipHi = Math.max(p98, 0.05);
    const noiseFloor = Math.max(0.015, 0.12 * p98);
    let normSq = 0;
    for (let y = 0; y < h; y++) {
      let v = hp[y] > clipHi ? clipHi : hp[y];
      if (v < noiseFloor) v = 0;
      hp[y] = v;
      normSq += v * v;
    }
    const norm = Math.sqrt(normSq);
    if (norm <= 1e-3) continue;
    const invNorm = 1.0 / norm;
    for (let y = 0; y < h; y++) {
      hp[y] *= invNorm;
    }
    validHp.push(hp);
  }

  if (maxP98 < 0.06 || validHp.length === 0) {
    return { staffSpacePx: fallbackSp, confidence: 0, detectedStavesEst: 0 };
  }

  // Batch 1D autocorrelation across valid strips via radix-2 FFT.
  const maxLag = Math.min(Math.ceil(4.2 * effMaxSp) + 2, h - 1);
  const nFft = nextPow2(Math.max(64, h + maxLag));
  const re = new Float64Array(nFft);
  const im = new Float64Array(nFft);
  const powerSum = new Float64Array(nFft);

  for (let s = 0; s < validHp.length; s++) {
    const hp = validHp[s];
    re.fill(0);
    im.fill(0);
    for (let y = 0; y < h; y++) re[y] = hp[y];
    fftRadix2(re, im, false);
    for (let i = 0; i < nFft; i++) {
      powerSum[i] += re[i] * re[i] + im[i] * im[i];
    }
  }

  re.set(powerSum);
  im.fill(0);
  fftRadix2(re, im, true);

  const r0 = re[0];
  if (!(r0 > 1e-8) || !Number.isFinite(r0)) {
    return { staffSpacePx: fallbackSp, confidence: 0, detectedStavesEst: 0 };
  }

  const r = new Float64Array(maxLag + 1);
  for (let lag = 0; lag <= maxLag; lag++) {
    const v = re[lag] / r0;
    r[lag] = v > 0 ? v : 0;
  }

  // Evaluate 5-line comb filter on 0.5-px grid.
  const nGrid = Math.floor((effMaxSp - minSp) / 0.5) + 1;
  if (nGrid <= 0) {
    return { staffSpacePx: fallbackSp, confidence: 0, detectedStavesEst: 0 };
  }

  const comb = new Float64Array(nGrid);
  let bestIdx = -1;
  let bestScore = 0;

  for (let i = 0; i < nGrid; i++) {
    const sp = minSp + i * 0.5;
    const h1 = interp1d(r, 1.0 * sp);
    const h2 = interp1d(r, 2.0 * sp);
    const h3 = interp1d(r, 3.0 * sp);
    const h4 = interp1d(r, 4.0 * sp);

    const t0 = interp1d(r, 0.5 * sp);
    const t1 = interp1d(r, 1.5 * sp);
    const t2 = interp1d(r, 2.5 * sp);
    const t3 = interp1d(r, 3.5 * sp);

    const score =
      0.40 * (h1 - t0) +
      0.30 * (h2 - t1) +
      0.20 * (h3 - t2) +
      0.10 * (h4 - t3);
    comb[i] = score;

    if (h1 > t0 && h1 >= 0.55 * h2 && h2 > t1 && score > bestScore) {
      bestScore = score;
      bestIdx = i;
    }
  }

  if (bestIdx < 0 || bestScore <= 0) {
    return { staffSpacePx: fallbackSp, confidence: 0, detectedStavesEst: 0 };
  }

  // Parabolic sub-grid refinement.
  let bestSp = minSp + bestIdx * 0.5;
  if (bestIdx > 0 && bestIdx < nGrid - 1) {
    const ym = comb[bestIdx - 1];
    const y0 = comb[bestIdx];
    const yp = comb[bestIdx + 1];
    const denom = ym - 2.0 * y0 + yp;
    if (denom < -1e-9) {
      const delta = clamp((0.5 * (ym - yp)) / denom, -0.5, 0.5);
      bestSp = minSp + (bestIdx + delta) * 0.5;
    }
  }

  const confidence = clamp(bestScore / 0.55, 0, 1);
  if (confidence < confThreshold) {
    return { staffSpacePx: fallbackSp, confidence, detectedStavesEst: 0 };
  }

  // Estimate number of 5-line staves via 5-line matched comb filter on mean profile.
  const meanHp = new Float64Array(h);
  const invValid = 1.0 / validHp.length;
  for (let s = 0; s < validHp.length; s++) {
    const hp = validHp[s];
    for (let y = 0; y < h; y++) meanHp[y] += hp[y] * invValid;
  }

  const maxY = h - Math.ceil(4 * bestSp) - 1;
  let detectedStavesEst = 0;
  if (maxY > 0) {
    const resp = new Float64Array(maxY + 1);
    let maxResp = 0;
    for (let y = 0; y <= maxY; y++) {
      const lines =
        (interp1d(meanHp, y) +
          interp1d(meanHp, y + bestSp) +
          interp1d(meanHp, y + 2 * bestSp) +
          interp1d(meanHp, y + 3 * bestSp) +
          interp1d(meanHp, y + 4 * bestSp)) *
        0.2;
      const troughs =
        (interp1d(meanHp, y + 0.5 * bestSp) +
          interp1d(meanHp, y + 1.5 * bestSp) +
          interp1d(meanHp, y + 2.5 * bestSp) +
          interp1d(meanHp, y + 3.5 * bestSp)) *
        0.25;
      const v = lines - 0.5 * troughs;
      resp[y] = v > 0 ? v : 0;
      if (resp[y] > maxResp) maxResp = resp[y];
    }

    if (maxResp > 1e-6) {
      const thr = 0.28 * maxResp;
      const candidates: Array<{ y: number; v: number }> = [];
      for (let y = 1; y < maxY; y++) {
        const v = resp[y];
        if (v >= thr && v >= resp[y - 1] && v >= resp[y + 1]) {
          candidates.push({ y, v });
        }
      }
      if (resp[0] >= thr && resp[0] >= resp[1]) {
        candidates.push({ y: 0, v: resp[0] });
      }
      if (resp[maxY] >= thr && resp[maxY] >= resp[maxY - 1]) {
        candidates.push({ y: maxY, v: resp[maxY] });
      }
      candidates.sort((a, b) => b.v - a.v);
      const minSep = Math.max(4.5 * bestSp, 12);
      const accepted: number[] = [];
      for (let i = 0; i < candidates.length; i++) {
        const cy = candidates[i].y;
        let tooClose = false;
        for (let j = 0; j < accepted.length; j++) {
          if (Math.abs(cy - accepted[j]) < minSep) {
            tooClose = true;
            break;
          }
        }
        if (!tooClose) accepted.push(cy);
      }
      detectedStavesEst = accepted.length;
    }
  }

  return {
    staffSpacePx: bestSp,
    confidence,
    detectedStavesEst,
  };
}

// ---------------------------------------------------------------------------
// 2. Effective Staff-Space & Gear-2 Trigger
// ---------------------------------------------------------------------------

/**
 * Computes effective staff-space in pixels after Gear-1 resize and determines
 * whether Gear-2 high-resolution band tiling is required.
 */
export function computeEffectiveSp(
  nativeH: number,
  gear1H: number,
  staffSpacePx: number,
  opts: ComputeEffectiveSpOptions = {},
): EffectiveSpResult {
  const minEffectiveSp = Number(opts.minEffectiveSp ?? DEFAULT_MIN_EFFECTIVE_SP);
  const maxGear1Staves = Number(opts.maxGear1Staves ?? 12);
  const estStaves = Number(opts.estStaves ?? opts.detectedStavesEst ?? 0);
  const forceGear2 = Boolean(opts.forceGear2);

  const nh = Number(nativeH);
  const gh = Number(gear1H);
  const sp = Number(staffSpacePx);

  const scale = nh > 0 && gh > 0 ? gh / nh : 1.0;
  const effectiveSp = Number.isFinite(sp) && sp > 0 ? sp * scale : 0;

  let reason = 'gear1_ok';
  let needsGear2 = false;
  if (forceGear2) {
    needsGear2 = true;
    reason = 'force';
  } else if (effectiveSp < minEffectiveSp) {
    needsGear2 = true;
    reason = 'low_effective_sp';
  } else if (estStaves >= maxGear1Staves) {
    needsGear2 = true;
    reason = 'high_staff_count';
  }

  return {
    effectiveSp,
    needsGear2,
    scale,
    minEffectiveSp,
    reason,
  };
}

// ---------------------------------------------------------------------------
// 3. Adaptive Two-Gear Band Planner (Mode-A / Mode-B / Uniform Fallback)
// ---------------------------------------------------------------------------

function normalizeSystemSpans(
  sysYNorms: readonly SysYSpanEntry[] | null | undefined,
  nativeH: number,
): Array<{ sysIdx: number; y0Px: number; y1Px: number }> {
  if (!Array.isArray(sysYNorms) || sysYNorms.length === 0) return [];

  // Scalar center coordinates `[yc0, yc1, ...]`
  if (typeof sysYNorms[0] === 'number') {
    const centers = sysYNorms
      .map((v) => clamp(Number(v), 0, 1))
      .filter((v) => Number.isFinite(v))
      .sort((a, b) => a - b);
    if (centers.length === 0) return [];
    const spans: Array<{ sysIdx: number; y0Px: number; y1Px: number }> = [];
    for (let i = 0; i < centers.length; i++) {
      const y0Norm = i === 0 ? 0 : 0.5 * (centers[i - 1] + centers[i]);
      const y1Norm =
        i === centers.length - 1 ? 1 : 0.5 * (centers[i] + centers[i + 1]);
      const y0Px = clamp(Math.floor(y0Norm * nativeH), 0, nativeH - 1);
      const y1Px = clamp(Math.ceil(y1Norm * nativeH), y0Px + 1, nativeH);
      spans.push({ sysIdx: i, y0Px, y1Px });
    }
    return spans;
  }

  // Interval pairs `[[y0, y1], ...]` or objects `[{ y0, y1 }]` / `[{ y0Norm, y1Norm }]`
  const raw: Array<{ y0Px: number; y1Px: number }> = [];
  for (let i = 0; i < sysYNorms.length; i++) {
    const item = sysYNorms[i];
    let a: number;
    let b: number;
    if (Array.isArray(item) && item.length >= 2) {
      a = Number(item[0]);
      b = Number(item[1]);
    } else if (item && typeof item === 'object' && !Array.isArray(item)) {
      const obj = item as { y0?: number; y1?: number; y0Norm?: number; y1Norm?: number };
      a = Number(obj.y0Norm ?? obj.y0 ?? 0);
      b = Number(obj.y1Norm ?? obj.y1 ?? 1);
    } else {
      continue;
    }
    if (!Number.isFinite(a) || !Number.isFinite(b)) continue;
    const y0Norm = clamp(Math.min(a, b), 0, 1);
    const y1Norm = clamp(Math.max(a, b), 0, 1);
    const y0Px = clamp(Math.floor(y0Norm * nativeH), 0, nativeH - 1);
    const y1Px = clamp(Math.ceil(y1Norm * nativeH), y0Px + 1, nativeH);
    raw.push({ y0Px, y1Px });
  }

  raw.sort((p, q) => p.y0Px - q.y0Px || p.y1Px - q.y1Px);
  return raw.map((s, idx) => ({ sysIdx: idx, y0Px: s.y0Px, y1Px: s.y1Px }));
}

function computeBandTargetDims(
  nativeW: number,
  bandH: number,
  sp: number,
  capW: number,
  capH: number,
  minEffectiveSp: number,
  targetSp: number,
): { targetW: number; targetH: number } {
  const safeBandH = Math.max(1, bandH);
  const safeW = Math.max(1, nativeW);
  const minScaleY = minEffectiveSp / sp;
  const preferredScale = Math.max(
    minScaleY,
    Math.min(targetSp / sp, capW / safeW)
  );

  // Guarantee `sp * (targetH / safeBandH) >= minEffectiveSp` whenever `safeBandH <= maxNativeBandH`.
  const minTargetH = Math.min(capH, ceil16(safeBandH * minScaleY));
  const rawTargetH = round16(safeBandH * preferredScale);
  const targetH = clamp16(Math.max(minTargetH, rawTargetH), 16, capH);

  const actualScaleY = targetH / safeBandH;
  const targetW = clamp16(round16(safeW * actualScaleY), 16, capW);

  return { targetW, targetH };
}

function sliceRangeOverlapping(
  y0Bound: number,
  y1Bound: number,
  maxSliceH: number,
  overlapFrac: number,
): Array<{ y0Px: number; y1Px: number }> {
  const totalH = y1Bound - y0Bound;
  if (totalH <= maxSliceH) {
    return [{ y0Px: y0Bound, y1Px: y1Bound }];
  }
  const sliceH = Math.max(16, Math.min(totalH, maxSliceH));
  const overlapPx = clamp(
    Math.round(sliceH * overlapFrac),
    1,
    Math.max(1, Math.floor(sliceH / 2))
  );
  const stride = Math.max(1, sliceH - overlapPx);

  const ranges: Array<{ y0Px: number; y1Px: number }> = [];
  let y0 = y0Bound;
  while (true) {
    const y1 = y0 + sliceH;
    if (y1 >= y1Bound) {
      let finalY0 = Math.max(y0Bound, y1Bound - sliceH);
      if (ranges.length > 0 && finalY0 <= ranges[ranges.length - 1].y0Px) {
        finalY0 = Math.max(
          ranges[ranges.length - 1].y0Px + 1,
          Math.min(ranges[ranges.length - 1].y1Px - overlapPx, y1Bound - 1)
        );
        if (y1Bound - finalY0 > maxSliceH) {
          finalY0 = y1Bound - maxSliceH;
        }
      }
      ranges.push({ y0Px: Math.floor(finalY0), y1Px: Math.ceil(y1Bound) });
      break;
    }
    ranges.push({ y0Px: Math.floor(y0), y1Px: Math.ceil(y1) });
    y0 += stride;
  }
  return ranges;
}

/**
 * Plans overlapping vertical bands guaranteeing `effective_sp >= 10.0 px`
 * with multiple-of-16 target dimensions within `(maxBandW, maxBandH)`.
 *
 * - Mode-B (`mode: 'mode_b'`): groups contiguous systems without splitting mid-system.
 * - Mode-A (`mode: 'mode_a'`): slices giant `20+`-staff systems vertically when a
 *   single system exceeds the maximum native band height.
 * - Uniform (`mode: 'uniform'`): uniform overlapping horizontal bands when `sysYNorms`
 *   is absent or empty.
 */
export function planTwoGearBands(
  nativeW: number,
  nativeH: number,
  staffSpacePx: number,
  sysYNorms: readonly SysYSpanEntry[] | null = null,
  opts: PlanTwoGearBandsOptions = {},
): TwoGearBandSpec[] {
  const w = Math.floor(Number(nativeW) || 0);
  const h = Math.floor(Number(nativeH) || 0);
  if (w <= 0 || h <= 0) return [];

  const sp = Math.max(1.0, Number(staffSpacePx) || DEFAULT_TARGET_SP);
  const capW = floor16(Number(opts.maxBandW ?? DEFAULT_MAX_BAND_W));
  const capH = floor16(Number(opts.maxBandH ?? DEFAULT_MAX_BAND_H));
  const overlapFrac = clamp(
    Number(opts.overlapFrac ?? DEFAULT_OVERLAP_FRAC),
    0,
    0.45
  );
  const minEffectiveSp = Math.max(
    1.0,
    Number(opts.minEffectiveSp ?? DEFAULT_MIN_EFFECTIVE_SP)
  );
  const targetSp = Math.max(
    minEffectiveSp,
    Number(opts.targetSp ?? DEFAULT_TARGET_SP)
  );

  // Maximum native pixel height of a band that still guarantees `effective_sp >= minEffectiveSp`
  // when resized into `targetH <= capH`.
  const maxNativeBandH = Math.max(
    16,
    Math.floor((capH * sp) / minEffectiveSp)
  );

  const systems = normalizeSystemSpans(sysYNorms, h);
  const rawBands: Array<{ y0Px: number; y1Px: number; mode: TwoGearBandMode; sysIndices?: number[] }> = [];

  if (systems.length > 0) {
    let idx = 0;
    while (idx < systems.length) {
      const s = systems[idx];
      const sysH = s.y1Px - s.y0Px;
      if (sysH > maxNativeBandH) {
        // Mode-A: giant single system (e.g., 20-52 staff orchestral system) exceeds band height.
        const slices = sliceRangeOverlapping(
          s.y0Px,
          s.y1Px,
          maxNativeBandH,
          overlapFrac
        );
        for (let k = 0; k < slices.length; k++) {
          rawBands.push({
            y0Px: slices[k].y0Px,
            y1Px: slices[k].y1Px,
            mode: 'mode_a',
            sysIndices: [s.sysIdx],
          });
        }
        idx += 1;
      } else {
        // Mode-B: collect contiguous run of systems fitting individually within maxNativeBandH.
        let runEnd = idx;
        while (
          runEnd < systems.length &&
          systems[runEnd].y1Px - systems[runEnd].y0Px <= maxNativeBandH
        ) {
          runEnd += 1;
        }
        const run = systems.slice(idx, runEnd);
        let rPos = 0;
        while (rPos < run.length) {
          const y0Px = run[rPos].y0Px;
          let endR = rPos;
          for (let cand = rPos; cand < run.length; cand++) {
            if (cand === rPos || run[cand].y1Px - y0Px <= maxNativeBandH) {
              endR = cand;
            } else {
              break;
            }
          }
          const y1Px = run[endR].y1Px;
          const sysIndices: number[] = [];
          for (let k = rPos; k <= endR; k++) sysIndices.push(run[k].sysIdx);
          rawBands.push({
            y0Px,
            y1Px,
            mode: 'mode_b',
            sysIndices,
          });
          if (endR >= run.length - 1) break;
          // Preserve >= 1 whole shared system overlap when band holds >= 2 systems.
          rPos = endR > rPos ? endR : endR + 1;
        }
        idx = runEnd;
      }
    }
  } else {
    // Uniform overlapping horizontal bands fallback.
    const slices = sliceRangeOverlapping(0, h, maxNativeBandH, overlapFrac);
    for (let k = 0; k < slices.length; k++) {
      rawBands.push({
        y0Px: slices[k].y0Px,
        y1Px: slices[k].y1Px,
        mode: 'uniform',
      });
    }
  }

  const total = rawBands.length;
  return rawBands.map((b, bandIdx) => {
    const y0Px = clamp(Math.floor(b.y0Px), 0, h - 1);
    const y1Px = clamp(Math.ceil(b.y1Px), y0Px + 1, h);
    const bandH = y1Px - y0Px;
    const { targetW, targetH } = computeBandTargetDims(
      w,
      bandH,
      sp,
      capW,
      capH,
      minEffectiveSp,
      targetSp
    );
    const entry: TwoGearBandSpec = {
      bandIdx,
      y0Px,
      y1Px,
      yRangeNorm: [y0Px / h, y1Px / h],
      targetW,
      targetH,
      mode: b.mode,
      effectiveSp: sp * (targetH / bandH),
      isLast: bandIdx === total - 1,
    };
    if (b.sysIndices) entry.sysIndices = b.sysIndices;
    return entry;
  });
}

// ---------------------------------------------------------------------------
// 4. Area-Safe / Bilinear RGBA Band Crop & Resize
// ---------------------------------------------------------------------------

/**
 * Crops `[0, width) x [band.y0Px, band.y1Px)` from an RGBA buffer and resizes
 * to `(band.targetW, band.targetH)` using separable anti-aliased area averaging
 * (when downscaling) and bilinear interpolation (when upscaling).
 */
export function cropAndResizeBand(
  rgba: PixelBuffer | null | undefined,
  width: number,
  height: number,
  band: CropBandInput,
): CroppedBandImage {
  const srcW = Math.floor(Number(width) || 0);
  const srcH = Math.floor(Number(height) || 0);
  const y0 = clamp(Math.floor(Number(band.y0Px) || 0), 0, Math.max(0, srcH - 1));
  const y1 = clamp(Math.ceil(Number(band.y1Px) || srcH), y0 + 1, srcH);
  const cropH = y1 - y0;
  const dstW = Math.max(1, Math.floor(Number(band.targetW) || srcW));
  const dstH = Math.max(1, Math.floor(Number(band.targetH) || cropH));

  const out = new Uint8ClampedArray(dstW * dstH * 4);
  const yRangeNorm: [number, number] = band.yRangeNorm ?? [y0 / Math.max(1, srcH), y1 / Math.max(1, srcH)];

  if (!rgba || srcW <= 0 || srcH <= 0 || cropH <= 0) {
    return {
      rgba: out,
      width: dstW,
      height: dstH,
      yRangeNorm,
      bandIdx: band.bandIdx ?? 0,
      mode: band.mode ?? 'uniform',
    };
  }

  // Fast exact copy path when dimensions already match.
  if (dstW === srcW && dstH === cropH) {
    const startByte = y0 * srcW * 4;
    const endByte = y1 * srcW * 4;
    out.set(rgba.subarray(startByte, endByte));
    return {
      rgba: out,
      width: dstW,
      height: dstH,
      yRangeNorm,
      bandIdx: band.bandIdx ?? 0,
      mode: band.mode ?? 'uniform',
    };
  }

  // Pass 1: Horizontal resample `(srcW, cropH) -> (dstW, cropH)` into Float32 buffer.
  const tmp = new Float32Array(cropH * dstW * 4);
  const scaleX = srcW / dstW;

  if (dstW < srcW) {
    // Area (box) downscale along X.
    for (let dx = 0; dx < dstW; dx++) {
      const sx0 = dx * scaleX;
      const sx1 = (dx + 1) * scaleX;
      const ix0 = Math.floor(sx0);
      const ix1 = Math.min(srcW - 1, Math.ceil(sx1) - 1);
      const invArea = 1.0 / (sx1 - sx0);

      for (let ry = 0; ry < cropH; ry++) {
        const srcRowBase = (y0 + ry) * srcW * 4;
        let r = 0;
        let g = 0;
        let b = 0;
        let a = 0;
        for (let ix = ix0; ix <= ix1; ix++) {
          const left = ix < sx0 ? sx0 : ix;
          const right = ix + 1 > sx1 ? sx1 : ix + 1;
          const w = right - left;
          if (w <= 0) continue;
          const idx = srcRowBase + ix * 4;
          r += rgba[idx] * w;
          g += rgba[idx + 1] * w;
          b += rgba[idx + 2] * w;
          a += rgba[idx + 3] * w;
        }
        const dstIdx = (ry * dstW + dx) * 4;
        tmp[dstIdx] = r * invArea;
        tmp[dstIdx + 1] = g * invArea;
        tmp[dstIdx + 2] = b * invArea;
        tmp[dstIdx + 3] = a * invArea;
      }
    }
  } else {
    // Bilinear upscale (or 1:1) along X.
    for (let dx = 0; dx < dstW; dx++) {
      const fx = clamp((dx + 0.5) * scaleX - 0.5, 0, srcW - 1);
      const ix0 = Math.floor(fx);
      const ix1 = ix0 + 1 < srcW ? ix0 + 1 : srcW - 1;
      const t = fx - ix0;
      const omt = 1.0 - t;

      for (let ry = 0; ry < cropH; ry++) {
        const srcRowBase = (y0 + ry) * srcW * 4;
        const i0 = srcRowBase + ix0 * 4;
        const i1 = srcRowBase + ix1 * 4;
        const dstIdx = (ry * dstW + dx) * 4;
        tmp[dstIdx] = rgba[i0] * omt + rgba[i1] * t;
        tmp[dstIdx + 1] = rgba[i0 + 1] * omt + rgba[i1 + 1] * t;
        tmp[dstIdx + 2] = rgba[i0 + 2] * omt + rgba[i1 + 2] * t;
        tmp[dstIdx + 3] = rgba[i0 + 3] * omt + rgba[i1 + 3] * t;
      }
    }
  }

  // Pass 2: Vertical resample `(dstW, cropH) -> (dstW, dstH)` into Uint8ClampedArray.
  const scaleY = cropH / dstH;
  const rowStride = dstW * 4;

  if (dstH < cropH) {
    // Area (box) downscale along Y.
    for (let dy = 0; dy < dstH; dy++) {
      const sy0 = dy * scaleY;
      const sy1 = (dy + 1) * scaleY;
      const iy0 = Math.floor(sy0);
      const iy1 = Math.min(cropH - 1, Math.ceil(sy1) - 1);
      const invArea = 1.0 / (sy1 - sy0);
      const outRowBase = dy * rowStride;

      for (let dx = 0; dx < dstW; dx++) {
        const colOff = dx * 4;
        let r = 0;
        let g = 0;
        let b = 0;
        let a = 0;
        for (let iy = iy0; iy <= iy1; iy++) {
          const top = iy < sy0 ? sy0 : iy;
          const bot = iy + 1 > sy1 ? sy1 : iy + 1;
          const w = bot - top;
          if (w <= 0) continue;
          const idx = iy * rowStride + colOff;
          r += tmp[idx] * w;
          g += tmp[idx + 1] * w;
          b += tmp[idx + 2] * w;
          a += tmp[idx + 3] * w;
        }
        const dstIdx = outRowBase + colOff;
        out[dstIdx] = Math.round(r * invArea);
        out[dstIdx + 1] = Math.round(g * invArea);
        out[dstIdx + 2] = Math.round(b * invArea);
        out[dstIdx + 3] = Math.round(a * invArea);
      }
    }
  } else {
    // Bilinear upscale (or 1:1) along Y.
    for (let dy = 0; dy < dstH; dy++) {
      const fy = clamp((dy + 0.5) * scaleY - 0.5, 0, cropH - 1);
      const iy0 = Math.floor(fy);
      const iy1 = iy0 + 1 < cropH ? iy0 + 1 : cropH - 1;
      const t = fy - iy0;
      const omt = 1.0 - t;
      const r0 = iy0 * rowStride;
      const r1 = iy1 * rowStride;
      const outRowBase = dy * rowStride;

      for (let c = 0; c < rowStride; c++) {
        out[outRowBase + c] = Math.round(tmp[r0 + c] * omt + tmp[r1 + c] * t);
      }
    }
  }

  return {
    rgba: out,
    width: dstW,
    height: dstH,
    yRangeNorm,
    bandIdx: band.bandIdx ?? 0,
    mode: band.mode ?? 'uniform',
  };
}

// ---------------------------------------------------------------------------
// 5. Two-Gear Band Token Stitcher & Overlap Deduplicator
// ---------------------------------------------------------------------------

function isSchemaToken(tok: string): boolean {
  return tok.startsWith('<schema:') && tok.endsWith('>');
}

function isStaffDefHeaderToken(tok: string): boolean {
  return (
    tok === STAFF_DEF_TOKEN ||
    tok === '<part>' ||
    tok === '<group>' ||
    tok === 'brace' ||
    tok === 'bracket' ||
    tok === 'barline' ||
    tok.startsWith('lines-') ||
    tok.startsWith('clef-') ||
    tok.startsWith('key') ||
    tok.startsWith('time-')
  );
}

function normalizeBandTokens(raw: BandResultInput | null | undefined): string[] {
  let list: string[];
  if (typeof raw === 'string') {
    list = raw.trim() ? raw.trim().split(/\s+/) : [];
  } else if (Array.isArray(raw)) {
    list = raw.map(String);
  } else if (raw && typeof raw === 'object' && Array.isArray(raw.tokens)) {
    list = raw.tokens.map(String);
  } else if (raw && typeof raw === 'object' && typeof raw.tokens === 'string') {
    list = raw.tokens.trim() ? raw.tokens.trim().split(/\s+/) : [];
  } else {
    return [];
  }

  const out: string[] = [];
  for (let i = 0; i < list.length; i++) {
    const tok = list[i];
    if (!tok) continue;
    if (tok === '<eos>') break;
    if (SPECIAL_DROP_TOKENS.has(tok)) continue;
    out.push(tok);
  }
  return out;
}

/**
 * Splits a cleaned band token list into `(pageHeader, systems, hadLeadingSys)`.
 * Page headers include `<page>`, `<schema:*>`, `<score_meta>...</score_meta>`,
 * and any leading `<staff-def>` declaration preamble before `<sys>`.
 */
function extractHeaderAndSystems(toks: readonly string[]): {
  header: string[];
  systems: string[][];
  hadLeadingSys: boolean;
} {
  const n = toks.length;
  let i = 0;
  const header: string[] = [];

  // Leading page-level wrappers
  while (i < n) {
    const t = toks[i];
    if (t === PAGE_TOKEN || isSchemaToken(t)) {
      header.push(t);
      i += 1;
    } else if (t === SCORE_META_OPEN) {
      const endMeta = toks.indexOf(SCORE_META_CLOSE, i + 1);
      if (endMeta >= 0) {
        for (let k = i; k <= endMeta; k++) header.push(toks[k]);
        i = endMeta + 1;
      } else {
        const firstSys = toks.indexOf(SYS_TOKEN, i + 1);
        const stop = firstSys >= 0 ? firstSys : n;
        for (let k = i; k < stop; k++) header.push(toks[k]);
        i = stop;
      }
    } else {
      break;
    }
  }

  // Leading `<staff-def>` preamble before first `<sys>` (if `<sys>` follows it)
  if (i < n && toks[i] === STAFF_DEF_TOKEN) {
    let j = i;
    while (j < n && isStaffDefHeaderToken(toks[j])) {
      j += 1;
    }
    if (j < n && toks[j] === SYS_TOKEN) {
      for (let k = i; k < j; k++) header.push(toks[k]);
      i = j;
    }
  }

  const hadLeadingSys = i < n && toks[i] === SYS_TOKEN;

  const systems: string[][] = [];
  let cur: string[] = [];
  while (i < n) {
    const t = toks[i];
    if (t === SYS_TOKEN) {
      if (cur.length > 0) {
        systems.push(cur);
        cur = [];
      }
      i += 1;
      continue;
    }
    if (t === PAGE_TOKEN || isSchemaToken(t)) {
      i += 1;
      continue;
    }
    if (t === SCORE_META_OPEN) {
      const endMeta = toks.indexOf(SCORE_META_CLOSE, i + 1);
      i = endMeta >= 0 ? endMeta + 1 : i + 1;
      continue;
    }
    cur.push(t);
    i += 1;
  }
  if (cur.length > 0) systems.push(cur);

  return { header, systems, hadLeadingSys };
}

function lcsLength(a: readonly string[], b: readonly string[]): number {
  if (a.length === 0 || b.length === 0) return 0;
  let longArr = a;
  let shortArr = b;
  if (longArr.length < shortArr.length) {
    longArr = b;
    shortArr = a;
  }
  if (longArr.length * shortArr.length > 250_000) {
    return multisetIntersectionSize(longArr, shortArr);
  }
  let prev = new Int32Array(shortArr.length + 1);
  let curr = new Int32Array(shortArr.length + 1);
  for (let i = 0; i < longArr.length; i++) {
    const x = longArr[i];
    for (let j = 1; j <= shortArr.length; j++) {
      if (x === shortArr[j - 1]) {
        curr[j] = prev[j - 1] + 1;
      } else {
        curr[j] = curr[j - 1] >= prev[j] ? curr[j - 1] : prev[j];
      }
    }
    const tmp = prev;
    prev = curr;
    curr = tmp;
    curr.fill(0);
  }
  return prev[shortArr.length];
}

function multisetIntersectionSize(a: readonly string[], b: readonly string[]): number {
  const counts = new Map<string, number>();
  for (let i = 0; i < a.length; i++) {
    counts.set(a[i], (counts.get(a[i]) || 0) + 1);
  }
  let inter = 0;
  for (let i = 0; i < b.length; i++) {
    const c = counts.get(b[i]) || 0;
    if (c > 0) {
      inter += 1;
      counts.set(b[i], c - 1);
    }
  }
  return inter;
}

function tokenJaccardSim(a: readonly string[], b: readonly string[]): number {
  if (a.length === 0 && b.length === 0) return 1.0;
  if (a.length === 0 || b.length === 0) return 0.0;
  const inter = multisetIntersectionSize(a, b);
  const union = a.length + b.length - inter;
  return union > 0 ? inter / union : 0.0;
}

function tokenLcsSim(a: readonly string[], b: readonly string[]): number {
  if (a.length === 0 && b.length === 0) return 1.0;
  if (a.length === 0 || b.length === 0) return 0.0;
  const lcs = lcsLength(a, b);
  return (2.0 * lcs) / (a.length + b.length);
}

function systemSimilarity(a: readonly string[], b: readonly string[]): number {
  return Math.max(tokenLcsSim(a, b), tokenJaccardSim(a, b));
}

function partialContainment(a: readonly string[], b: readonly string[]): number {
  if (a.length === 0 || b.length === 0) return 0.0;
  const shortArr = a.length <= b.length ? a : b;
  const longArr = a.length <= b.length ? b : a;
  if (shortArr.length < 4) return 0.0;
  return lcsLength(shortArr, longArr) / shortArr.length;
}

function findSystemOverlap(
  accumSystems: readonly string[][],
  nextSystems: readonly string[][],
  minSim: number,
  maxOverlap: number,
): number {
  const maxK = Math.min(maxOverlap, accumSystems.length, nextSystems.length);
  for (let k = maxK; k >= 1; k--) {
    let sumSim = 0;
    let minPair = Infinity;
    for (let j = 0; j < k; j++) {
      const sa = accumSystems[accumSystems.length - k + j];
      const sb = nextSystems[j];
      let sim = systemSimilarity(sa, sb);
      if (sim < minSim && k === 1) {
        const contain = partialContainment(sa, sb);
        if (contain >= Math.max(0.85, minSim)) {
          sim = contain;
        }
      }
      sumSim += sim;
      if (sim < minPair) minPair = sim;
    }
    const meanSim = sumSim / k;
    if (meanSim >= minSim && minPair >= minSim * 0.75) {
      return k;
    }
  }
  return 0;
}

/**
 * Strips leading duplicate `<staff-def>` prefix from a continuation band's
 * first system if it exactly duplicates the page header's `<staff-def>` block.
 */
function stripDuplicateLeadingStaffDef(sysToks: string[], pageStaffDefPrefix: readonly string[]): string[] {
  if (!pageStaffDefPrefix || pageStaffDefPrefix.length === 0) return sysToks;
  if (sysToks.length <= pageStaffDefPrefix.length) return sysToks;
  for (let i = 0; i < pageStaffDefPrefix.length; i++) {
    if (sysToks[i] !== pageStaffDefPrefix[i]) return sysToks;
  }
  return sysToks.slice(pageStaffDefPrefix.length);
}

function extractStaffDefPrefix(header: readonly string[]): string[] {
  const idx = header.indexOf(STAFF_DEF_TOKEN);
  if (idx < 0) return [];
  const out: string[] = [];
  for (let i = idx; i < header.length && isStaffDefHeaderToken(header[i]); i++) {
    out.push(header[i]);
  }
  return out;
}

/**
 * Stitches per-band `beKern` token arrays cleanly in top-to-bottom order.
 *
 * - Strips redundant `<bos>`, `<page>`, `<schema:*>`, `<score_meta>...</score_meta>`,
 *   and duplicate `<staff-def>` headers on bands `> 0`.
 * - Deduplicates overlapping boundary `<sys>` blocks between consecutive bands
 *   using combined token Jaccard/LCS similarity (`>= 0.70` by default).
 * - Re-wraps cleanly with `<bos> ... <eos>`.
 */
export function stitchTwoGearBandTokens(
  bandResults: readonly BandResultInput[],
  opts: StitchTwoGearOptions = {},
): StitchTwoGearResult {
  const minSimilarity = Number(opts.minSimilarity ?? DEFAULT_MIN_STITCH_SIM);
  const maxOverlapSystems = Math.max(1, Number(opts.maxOverlapSystems ?? 4));

  if (!Array.isArray(bandResults) || bandResults.length === 0) {
    return {
      tokens: ['<bos>', '<eos>'],
      stats: {
        bandsRun: 0,
        systemsStitched: 0,
        overlapSysDeduped: 0,
        mode: 'single',
      },
    };
  }

  let preservedHeader: string[] = [];
  let preservedLeadingSys = false;
  let pageStaffDefPrefix: string[] = [];
  let sawFirstNonEmpty = false;
  const accumSystems: string[][] = [];
  let overlapSysDeduped = 0;
  const seenModes = new Set<string>();

  for (let bIdx = 0; bIdx < bandResults.length; bIdx++) {
    const item = bandResults[bIdx];
    if (item && typeof item === 'object' && !Array.isArray(item) && item.mode) {
      seenModes.add(String(item.mode));
    }

    const cleaned = normalizeBandTokens(item);
    if (cleaned.length === 0) continue;

    const { header, systems, hadLeadingSys } = extractHeaderAndSystems(cleaned);

    if (!sawFirstNonEmpty) {
      preservedHeader = header;
      preservedLeadingSys = hadLeadingSys;
      pageStaffDefPrefix = extractStaffDefPrefix(header);
      sawFirstNonEmpty = true;
    } else if (systems.length > 0 && pageStaffDefPrefix.length > 0) {
      systems[0] = stripDuplicateLeadingStaffDef(systems[0], pageStaffDefPrefix);
    }

    if (systems.length === 0) continue;

    if (accumSystems.length === 0) {
      for (let i = 0; i < systems.length; i++) accumSystems.push(systems[i]);
      continue;
    }

    const k = findSystemOverlap(
      accumSystems,
      systems,
      minSimilarity,
      maxOverlapSystems
    );

    if (k <= 0) {
      for (let i = 0; i < systems.length; i++) accumSystems.push(systems[i]);
    } else if (k === 1) {
      overlapSysDeduped += 1;
      if (systems[0].length > accumSystems[accumSystems.length - 1].length) {
        accumSystems[accumSystems.length - 1] = systems[0];
      }
      for (let i = 1; i < systems.length; i++) accumSystems.push(systems[i]);
    } else {
      overlapSysDeduped += k;
      const keepFromPrev = Math.floor(k / 2);
      const dropFromPrev = k - keepFromPrev;
      if (dropFromPrev > 0) {
        accumSystems.splice(accumSystems.length - dropFromPrev, dropFromPrev);
      }
      for (let i = keepFromPrev; i < systems.length; i++) {
        accumSystems.push(systems[i]);
      }
    }
  }

  const outTokens = ['<bos>'];
  for (let i = 0; i < preservedHeader.length; i++) {
    outTokens.push(preservedHeader[i]);
  }
  for (let s = 0; s < accumSystems.length; s++) {
    if (s > 0 || preservedLeadingSys) {
      outTokens.push(SYS_TOKEN);
    }
    const sys = accumSystems[s];
    for (let j = 0; j < sys.length; j++) outTokens.push(sys[j]);
  }
  outTokens.push('<eos>');

  let mode = 'single';
  if (seenModes.size === 1) {
    mode = [...seenModes][0];
  } else if (seenModes.size > 1) {
    mode = 'mixed';
  } else if (bandResults.length > 1) {
    mode = 'uniform';
  }

  return {
    tokens: outTokens,
    stats: {
      bandsRun: bandResults.length,
      systemsStitched: accumSystems.length,
      overlapSysDeduped,
      mode,
    },
  };
}

// ---------------------------------------------------------------------------
// 6. End-to-End Two-Gear Orchestrator
// ---------------------------------------------------------------------------

/**
 * Full Adaptive Two-Gear decode orchestrator.
 */
export function runTwoGearDecode(
  nativeImg: NativeImageInput,
  encodeAndDecodeBandFn: TwoGearDecodeBandFn,
): Promise<TwoGearDecodeResult>;
export function runTwoGearDecode(
  nativeImg: NativeImageInput,
  opts: TwoGearDecodeOptions,
  encodeAndDecodeBandFn: TwoGearDecodeBandFn,
): Promise<TwoGearDecodeResult>;
export async function runTwoGearDecode(
  nativeImg: NativeImageInput,
  opts: TwoGearDecodeOptions | TwoGearDecodeBandFn,
  encodeAndDecodeBandFn?: TwoGearDecodeBandFn,
): Promise<TwoGearDecodeResult> {
  let effectiveOpts: TwoGearDecodeOptions =
    typeof opts === 'function' ? {} : (opts || {});
  let decodeFn: TwoGearDecodeBandFn | undefined = encodeAndDecodeBandFn;
  if (typeof opts === 'function' && encodeAndDecodeBandFn === undefined) {
    decodeFn = opts;
    effectiveOpts = {};
  }
  if (typeof decodeFn !== 'function') {
    throw new TypeError('runTwoGearDecode requires an encodeAndDecodeBandFn callback');
  }

  const rgba = nativeImg.rgba ?? nativeImg.data;
  const width = Math.floor(Number(nativeImg.width) || 0);
  const height = Math.floor(Number(nativeImg.height) || 0);
  const gear1H = Number(effectiveOpts.gear1H ?? DEFAULT_GEAR1_H);

  let staffSpacePx = effectiveOpts.staffSpacePx;
  let confidence = 1.0;
  let detectedStavesEst = Number(effectiveOpts.estStaves ?? 0);

  if (!(typeof staffSpacePx === 'number' && Number.isFinite(staffSpacePx) && staffSpacePx > 0)) {
    const est = estimateStaffSpacePx(rgba, width, height, effectiveOpts);
    staffSpacePx = est.staffSpacePx;
    confidence = est.confidence;
    if (effectiveOpts.estStaves == null) {
      detectedStavesEst = est.detectedStavesEst;
    }
  }

  const eff = computeEffectiveSp(height, gear1H, staffSpacePx, {
    minEffectiveSp: effectiveOpts.minEffectiveSp,
    maxGear1Staves: effectiveOpts.maxGear1Staves,
    estStaves: detectedStavesEst,
    forceGear2: effectiveOpts.forceGear2,
  });

  if (!eff.needsGear2) {
    const res = await decodeFn(
      { rgba, width, height, yRangeNorm: [0, 1], bandIdx: 0, mode: 'single' },
      { yRangeNorm: [0, 1], scaleId: 0, bandIdx: 0, mode: 'single' }
    );
    const stitched = stitchTwoGearBandTokens(
      [{ tokens: res?.tokens ?? [], mode: 'single', bandIdx: 0 }],
      effectiveOpts
    );
    return {
      tokens: stitched.tokens,
      stats: {
        ...stitched.stats,
        gear: 1,
        needsGear2: false,
        staffSpacePx,
        confidence,
        effectiveSp: eff.effectiveSp,
        detectedStavesEst,
      },
    };
  }

  const bands = planTwoGearBands(
    width,
    height,
    staffSpacePx,
    effectiveOpts.sysYNorms ?? null,
    effectiveOpts
  );

  const bandResults: BandResultInput[] = [];
  for (let i = 0; i < bands.length; i++) {
    const band = bands[i];
    const bandImg = cropAndResizeBand(rgba, width, height, band);
    const res = await decodeFn(bandImg, {
      yRangeNorm: band.yRangeNorm,
      scaleId: 1,
      bandIdx: band.bandIdx,
      mode: band.mode,
    });
    bandResults.push({
      tokens: res?.tokens ?? [],
      mode: band.mode,
      bandIdx: band.bandIdx,
    });
  }

  const stitched = stitchTwoGearBandTokens(bandResults, effectiveOpts);
  return {
    tokens: stitched.tokens,
    stats: {
      ...stitched.stats,
      gear: 2,
      needsGear2: true,
      staffSpacePx,
      confidence,
      effectiveSp: eff.effectiveSp,
      detectedStavesEst,
      bands,
    },
  };
}
