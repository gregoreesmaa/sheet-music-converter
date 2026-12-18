/**
 * Pure zero-dependency Sheet Music Orientation Detector & Multi-Page `bekern-full`
 * Stitcher (`web/orientation.js`).
 *
 * Works identically in Browser and Node.js:
 *  1. `detectStaffOrientation(gray, width, height)`: detects 90°-rotated sideways
 *     scans (vertical staff lines, e.g. landscape big-band scores scanned as
 *     portrait PDFs with no `/Rotate` metadata like `Partituur.pdf`) via
 *     high-frequency horizontal vs vertical ink-projection energy.
 *  2. `detectCanvasSideways(canvas)`: fast (~3 ms) downsampled wrapper for
 *     HTMLCanvasElement / OffscreenCanvas.
 *  3. `stitchBekernFullPages(pageBekerns)`: mirrors Python
 *     `stitch_bekern_full_pages()` — strips duplicate `<schema:full>` headers on
 *     pages `2..N` and splices cleanly at `<sys>`, while preserving legacy
 *     `pages.join(' <sys> ')` for non-`bekern-full` streams.
 */

import { verticalStaffDewarpGrayscale } from './decode_guards.js';

export { verticalStaffDewarpGrayscale };

export type GrayscaleBuffer = Uint8Array | Uint8ClampedArray | Float32Array;
export type RgbaBuffer = Uint8ClampedArray | Uint8Array;

export interface StaffOrientationResult {
  isSideways: boolean;
  suggestedRotationCw: 0 | 90;
  ratio: number;
  horizEnergy: number;
  vertEnergy: number;
  inkFrac: number;
}

export interface VerticalDewarpOptions {
  maxShiftFrac?: number;
  autoSkipPx?: number;
  proxyMaxDim?: number;
  maxDyGuardPx?: number | null;
  maxDyGuardFrac?: number;
  nStripes?: number;
}

export interface ApplyVerticalDewarpResult {
  rgba: RgbaBuffer;
  data?: Uint8Array | Uint8ClampedArray;
  width: number;
  height: number;
  skipped: boolean;
  peakToPeakPx: number;
  maxDyPx: number;
  guardTriggered: boolean;
  dewarpMs: number;
  colDy: Float32Array;
}

export interface DewarpCanvasResult {
  skipped: boolean;
  peakToPeakPx: number;
  maxDyPx: number;
  guardTriggered: boolean;
  dewarpMs: number;
  rgba?: RgbaBuffer;
  data?: Uint8Array | Uint8ClampedArray;
  width?: number;
  height?: number;
  colDy?: Float32Array;
}

/**
 * Detect whether a grayscale sheet music page has vertical (sideways) staff lines.
 *
 * @param gray - Grayscale luminance `[0..255]`, length `width * height`.
 */
export function detectStaffOrientation(
  gray: GrayscaleBuffer | null | undefined,
  width: number,
  height: number,
): StaffOrientationResult {
  const w = Math.max(1, width | 0);
  const h = Math.max(1, height | 0);
  const n = w * h;
  if (!gray || gray.length < n || w < 16 || h < 16) {
    return { isSideways: false, suggestedRotationCw: 0, ratio: 1.0, horizEnergy: 0, vertEnergy: 0, inkFrac: 0 };
  }

  // Compute mean & std of luminance for adaptive ink thresholding
  let sum = 0;
  for (let i = 0; i < n; i++) sum += gray[i];
  const mean = sum / n;
  let varSum = 0;
  for (let i = 0; i < n; i++) {
    const d = gray[i] - mean;
    varSum += d * d;
  }
  const std = Math.sqrt(varSum / n);
  const thresh = Math.max(110, Math.min(225, mean - 0.55 * std));

  // Ignore 4% border margin (scanner edges / black borders)
  const x0 = Math.floor(w * 0.04);
  const x1 = Math.ceil(w * 0.96);
  const y0 = Math.floor(h * 0.04);
  const y1 = Math.ceil(h * 0.96);
  const innerW = Math.max(1, x1 - x0);
  const innerH = Math.max(1, y1 - y0);

  const rowSum = new Float64Array(innerH);
  const colSum = new Float64Array(innerW);
  let inkCount = 0;

  for (let y = y0; y < y1; y++) {
    const rowOff = y * w;
    let r = 0;
    for (let x = x0; x < x1; x++) {
      if (gray[rowOff + x] < thresh) {
        r++;
        colSum[x - x0]++;
      }
    }
    rowSum[y - y0] = r;
    inkCount += r;
  }

  const inkFrac = inkCount / (innerW * innerH);
  if (inkFrac < 0.004 || inkFrac > 0.65) {
    return { isSideways: false, suggestedRotationCw: 0, ratio: 1.0, horizEnergy: 0, vertEnergy: 0, inkFrac };
  }

  // High-frequency first-difference energy of normalized projections:
  // Horizontal staff lines create sharp 5-line ripples along Y (high horizEnergy).
  // Sideways (vertical) staff lines create sharp 5-line ripples along X (high vertEnergy).
  let hDiff2 = 0;
  for (let y = 1; y < innerH; y++) {
    const d = (rowSum[y] - rowSum[y - 1]) / innerW;
    hDiff2 += d * d;
  }
  const horizEnergy = hDiff2 / Math.max(1, innerH - 1);

  let vDiff2 = 0;
  for (let x = 1; x < innerW; x++) {
    const d = (colSum[x] - colSum[x - 1]) / innerH;
    vDiff2 += d * d;
  }
  const vertEnergy = vDiff2 / Math.max(1, innerW - 1);

  const ratio = vertEnergy / Math.max(horizEnergy, 1e-12);
  const isSideways = ratio > 1.85 && vertEnergy > 1e-5;
  return {
    isSideways,
    suggestedRotationCw: isSideways ? 90 : 0,
    ratio,
    horizEnergy,
    vertEnergy,
    inkFrac,
  };
}

/**
 * Fast (~3 ms) browser helper: downsamples a rendered canvas to <= 420 px max
 * side and runs `detectStaffOrientation`.
 */
export function detectCanvasSideways(
  canvas: HTMLCanvasElement | null | undefined,
): StaffOrientationResult {
  const srcW = canvas?.width || 0;
  const srcH = canvas?.height || 0;
  if (!canvas || srcW < 32 || srcH < 32) {
    return { isSideways: false, suggestedRotationCw: 0, ratio: 1.0, horizEnergy: 0, vertEnergy: 0, inkFrac: 0 };
  }
  const maxSide = 420;
  const scale = Math.min(1.0, maxSide / Math.max(srcW, srcH));
  const w = Math.max(32, Math.round(srcW * scale));
  const h = Math.max(32, Math.round(srcH * scale));

  const tmp = document.createElement('canvas');
  tmp.width = w;
  tmp.height = h;
  const ctx = tmp.getContext('2d', { willReadFrequently: true });
  if (!ctx) {
    tmp.width = 0;
    tmp.height = 0;
    return { isSideways: false, suggestedRotationCw: 0, ratio: 1.0, horizEnergy: 0, vertEnergy: 0, inkFrac: 0 };
  }
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(canvas, 0, 0, w, h);
  const rgba = ctx.getImageData(0, 0, w, h).data;
  const gray = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) {
    const p = i * 4;
    gray[i] = (0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2]) | 0;
  }
  tmp.width = 0;
  tmp.height = 0;
  return detectStaffOrientation(gray, w, h);
}

/**
 * Pure RGBA wrapper around `verticalStaffDewarpGrayscale` (works identically in
 * Browser and Node.js). Auto-skips flat pages with zero pixel modification.
 *
 * @param rgba - Row-major RGBA pixels, length `width * height * 4`.
 */
export function applyVerticalDewarpToRgba(
  rgba: RgbaBuffer,
  width: number,
  height: number,
  opts: VerticalDewarpOptions = {},
): ApplyVerticalDewarpResult {
  const w = width | 0;
  const h = height | 0;
  const hw = w * h;
  if (!rgba || w < 128 || h < 128 || rgba.length < hw * 4) {
    return {
      rgba,
      width: w,
      height: h,
      skipped: true,
      peakToPeakPx: 0,
      maxDyPx: 0,
      guardTriggered: false,
      dewarpMs: 0,
      colDy: new Float32Array(Math.max(0, w)),
    };
  }

  const gray = new Uint8Array(hw);
  for (let i = 0; i < hw; i++) {
    const p = i * 4;
    gray[i] = (0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2]) | 0;
  }

  const res = verticalStaffDewarpGrayscale(gray, w, h, opts);
  if (res.skipped) {
    return { ...res, rgba };
  }

  // Apply the exact same vertical column displacement `res.colDy` to all RGB channels.
  const out = new Uint8ClampedArray(hw * 4);
  const colDy = res.colDy;
  const dyFloor = new Int32Array(w);
  const dyW1 = new Uint16Array(w);
  for (let x = 0; x < w; x++) {
    const dy = colDy[x];
    const fl = Math.floor(dy);
    dyFloor[x] = fl;
    dyW1[x] = Math.round((dy - fl) * 256);
  }

  const hMinus1 = h - 1;
  const rowStride = w * 4;
  for (let y = 0; y < h; y++) {
    const dstRow = y * rowStride;
    for (let x = 0; x < w; x++) {
      const dstIdx = dstRow + x * 4;
      const y0 = y + dyFloor[x];
      if (y0 < 0) {
        const srcIdx = x * 4;
        out[dstIdx] = rgba[srcIdx];
        out[dstIdx + 1] = rgba[srcIdx + 1];
        out[dstIdx + 2] = rgba[srcIdx + 2];
        out[dstIdx + 3] = 255;
      } else if (y0 >= hMinus1) {
        const srcIdx = hMinus1 * rowStride + x * 4;
        out[dstIdx] = rgba[srcIdx];
        out[dstIdx + 1] = rgba[srcIdx + 1];
        out[dstIdx + 2] = rgba[srcIdx + 2];
        out[dstIdx + 3] = 255;
      } else {
        const s0 = y0 * rowStride + x * 4;
        const s1 = s0 + rowStride;
        const w1 = dyW1[x];
        out[dstIdx] = ((rgba[s0] << 8) + (rgba[s1] - rgba[s0]) * w1 + 128) >> 8;
        out[dstIdx + 1] = ((rgba[s0 + 1] << 8) + (rgba[s1 + 1] - rgba[s0 + 1]) * w1 + 128) >> 8;
        out[dstIdx + 2] = ((rgba[s0 + 2] << 8) + (rgba[s1 + 2] - rgba[s0 + 2]) * w1 + 128) >> 8;
        out[dstIdx + 3] = 255;
      }
    }
  }

  return { ...res, rgba: out };
}

/**
 * Opt-in browser canvas helper: runs `verticalStaffDewarpGrayscale` on the
 * canvas in-place when curvature is detected; leaves flat canvases untouched.
 */
export function dewarpCanvasVerticalStaff(
  canvas: HTMLCanvasElement | null | undefined,
  opts: VerticalDewarpOptions = {},
): DewarpCanvasResult {
  const w = canvas?.width || 0;
  const h = canvas?.height || 0;
  if (!canvas || w < 128 || h < 128) {
    return { skipped: true, peakToPeakPx: 0, maxDyPx: 0, guardTriggered: false, dewarpMs: 0 };
  }
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) {
    return { skipped: true, peakToPeakPx: 0, maxDyPx: 0, guardTriggered: false, dewarpMs: 0 };
  }
  const imgData = ctx.getImageData(0, 0, w, h);
  const res = applyVerticalDewarpToRgba(imgData.data, w, h, opts);
  if (!res.skipped) {
    ctx.putImageData(new ImageData(res.rgba as ImageDataArray, w, h), 0, 0);
  }
  return res;
}

/**
 * Stitch multi-page `bekern+` / `bekern-full` token strings cleanly into one score.
 *
 * Mirrors `stitch_bekern_full_pages()` in PyTorch:
 * - For `<schema:full>` streams, page 1 is kept intact; pages `2..N` strip
 *   leading `<schema:full>` and any leading `<score_meta>...</score_meta>`
 *   header, emitting `<page>` between pages `2..N` (replacing any leading
 *   `<sys>`/`<page>`) so PDF/input page boundaries flow into `mscz-rs`, while
 *   preserving intra-page `<sys>` boundaries.
 * - For legacy v1/v2a streams, joins non-empty pages with `' <page> '`.
 */
export function stitchBekernFullPages(
  pageBekerns: readonly (string | null | undefined)[] | null | undefined,
): string {
  const nonEmpty = (pageBekerns || [])
    .map((s) => String(s || '').trim())
    .filter(Boolean);
  if (nonEmpty.length === 0) return '';
  if (nonEmpty.length === 1) return nonEmpty[0];

  const firstToks = nonEmpty[0].split(/\s+/);
  const combined = [...firstToks];
  for (let i = 1; i < nonEmpty.length; i++) {
    const toks = nonEmpty[i].split(/\s+/);
    let start = 0;
    if (toks[start] === '<schema:full>') start++;
    if (toks[start] === '<score_meta>') {
      const endMeta = toks.indexOf('</score_meta>', start + 1);
      if (endMeta >= 0) {
        start = endMeta + 1;
      } else {
        const nextSys = toks.indexOf('<sys>', start + 1);
        start = nextSys >= 0 ? nextSys : toks.length;
      }
    }
    if (toks[start] === '<page>') start++;
    if (toks[start] === '<sys>') start++;
    if (start < toks.length) {
      combined.push('<page>', ...toks.slice(start));
    }
  }
  return combined.join(' ');
}
