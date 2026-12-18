/**
 * Offline Browser-Native PP-OCR ONNX Engine & BeKern Span Injection.
 *
 * Pure ES module running 100% client-side on onnxruntime-web (`ort`) in
 * `web/worker.js` with zero external CDN or server dependencies.
 *
 * Product & Architecture Rules (AGENTS.md):
 * - One-Way OMR -> OCR Boundary: closed-set musical symbols (`dyn-*`,
 *   `hairpin-*`, `nav-*`) stay in OMR and are NEVER offloaded; OCR ONLY fills
 *   open-vocabulary text spans (`<part_name>`, `<dir>`, `<sys_lyr>`, `<title>`,
 *   `<composer>`, `<tempo>`, `<reh>`, `<harm>`, `<txt>`). Zero route-back
 *   wordlists.
 * - Lyrics-Free OMR (Always-OCR): if OCR finds no matching lyric text for a
 *   `<sys_lyr>` span, omit the lyric text cleanly (never invent words).
 */

import type {
  OrtInferenceSession,
  OrtNamespace,
  OrtTensor,
  OrtTensorData,
} from './types/ort.js';

export interface OcrImageView {
  format?: 'rgba' | 'nchw';
  data: ArrayLike<number>;
  width: number;
  height: number;
}

export interface CtcGreedyDecodeOptions {
  blankIdx?: number;
  batchOffset?: number;
}

export interface CtcDecodeResult {
  text: string;
  conf: number;
}

export interface PreprocessDetOptions {
  maxSideLen?: number;
  mean?: readonly [number, number, number];
  std?: readonly [number, number, number];
  colorOrder?: string;
}

export interface PreprocessedDetImage {
  data: Float32Array<ArrayBuffer>;
  dims: [number, number, number, number];
  detW: number;
  detH: number;
}

export interface PreprocessRecOptions {
  imgHeight?: number;
  minWidth?: number;
  maxWidth?: number;
  mean?: readonly [number, number, number];
  std?: readonly [number, number, number];
  colorOrder?: string;
}

export interface PreprocessedRecCrop {
  data: Float32Array<ArrayBuffer>;
  dims: [number, number, number, number];
  resizedW: number;
  paddedW: number;
}

export interface ExtractDbNetBoxesOptions {
  thresh?: number;
  boxThresh?: number;
  unclipRatio?: number;
  minSize?: number;
  maxCandidates?: number;
  useDilation?: boolean;
}

export interface DbNetBox {
  bbox: [number, number, number, number];
  normBbox: [number, number, number, number];
  detScore: number;
}

export interface OcrDetConfig {
  input_name?: string;
  output_name?: string;
  max_side_len?: number;
  mean?: readonly [number, number, number];
  std?: readonly [number, number, number];
  color_order?: string;
  thresh?: number;
  box_thresh?: number;
  unclip_ratio?: number;
  min_size?: number;
}

export interface OcrRecConfig {
  input_name?: string;
  output_name?: string;
  conf_thresh?: number;
  blank_idx?: number;
  img_height?: number;
  max_width?: number;
  mean?: readonly [number, number, number];
  std?: readonly [number, number, number];
  color_order?: string;
}

export interface RunPageOcrOptions {
  det?: OcrDetConfig;
  rec?: OcrRecConfig;
  maxBoxes?: number;
  recConfThresh?: number;
  rec_conf_thresh?: number;
  det_max_side?: number;
  rec_height?: number;
}

export interface OcrDetection {
  bbox: [number, number, number, number];
  normBbox: [number, number, number, number];
  detScore: number;
  text: string;
  conf: number;
}

export interface RunPageOcrResult {
  detections: OcrDetection[];
  detCount: number;
  recCount: number;
  ocrMs: number;
}

export interface OcrDetectionInput {
  bbox?: readonly number[];
  normBbox?: readonly number[];
  text?: unknown;
  conf?: number;
}

export interface RefineBekernOptions {
  detCount?: number;
  ocrMs?: number;
  systemBands?: ReadonlyArray<readonly [number, number]>;
  confThresh?: number;
}

export interface RefineBekernStats {
  ocrDetBoxes: number;
  ocrRecBoxes: number;
  spansFilled: number;
  spansTotal: number;
  lyricSpansOmitted: number;
  ocrMs: number;
}

export interface RefineBekernResult {
  tokens: string[];
  stats: RefineBekernStats;
}

interface NormalizedDetection {
  normBbox: [number, number, number, number];
  cx: number;
  cy: number;
  w: number;
  h: number;
  text: string;
  conf: number;
}

interface LyricAnchorSlot {
  anchor: string;
  preAffix: string[];
  postAffix: string[];
}

export const TEXT_SPAN_CLOSE_TOKEN = '</text_span>';

const NON_LYRIC_SPAN_TAGS = new Set<string>([
  '<part_name>',
  '<dir>',
  '<tempo>',
  '<reh>',
  '<harm>',
  '<title>',
  '<composer>',
  '<txt>',
]);

const LYRIC_AFFIX_TOKENS = new Set<string>(['lyr-beg', 'lyr-mid', 'lyr-end', 'lyr-ext']);
const ANCHOR_RE = /^@(\d+)$/;
const VERSE_RE = /^(?:v=\d+|v\d+)$/;

// Closed-set musical dynamics resolve natively in bekern (`dyn-*`) and must
// never be accepted into <dir>/<tempo> OCR spans.
const CLOSED_SET_DYNAMICS = new Set<string>([
  'p', 'pp', 'ppp', 'pppp',
  'f', 'ff', 'fff', 'ffff',
  'mp', 'mf', 'fp', 'pf',
  'sf', 'sfz', 'sfp', 'sfpp', 'sffz', 'fz', 'rf', 'rfz',
]);

const HARM_CHORD_RE =
  /^(?:[A-G][#b\u266f\u266d]?(?:maj|min|dim|aug|sus|add|dom|alt|mmaj|mM|m\u0394|m\u2206|m|M|\u0394|\u2206|\u00b0|\u00f8|\+|-)?(?:[0-9]{1,2}(?:sus[24]?|add[0-9]{1,2}|[#b\u266f\u266d][0-9]{1,2}|\/[0-9]{1,2})*)?(?:\([^)]{1,12}\))?(?:\/[A-G][#b\u266f\u266d]?)?|N\.?C\.?)$/;

export function normalizeHarmChordCandidate(text: unknown): string {
  const clean = sanitizeOcrText(text);
  if (!clean || clean.length > 20) return '';
  const compact = clean.replace(/\s+/g, '');
  if (!compact || compact.length > 16) return '';
  return compact;
}

const METRONOME_RE = /=\s*\d{2,3}\b/;
const BARE_MEASURE_NUM_RE = /^\d{1,3}\.?$/;
const FRETBOARD_RE = /^[xXoO0-9|\s-]{4,}$/;
const BOILERPLATE_RE =
  /(?:©|\bcopyright\b|\ball\s+rights\s+reserved\b|\bpublished\s+by\b|\bprinted\s+in\b|\bcomposed\s+by\b|\barranged\s+by\b|\barr\.\s*by\b|\bwords\s+by\b|\bmusic\s+by\b|\blyrics\s+by\b|\bedited\s+by\b|\btranscribed\s+by\b|\bengraved\s+by\b|\bpublic\s+domain\b|\bimslp\b|\bmusescore\b|\bhttps?:\/\/|\bwww\.|\bpage\s+\d+\b|\bp\.\s*\d+\b|\(\s*1[5-9]\d{2}\s*[-–—]\s*[12]\d{3}\s*\)|\b1[5-9]\d{2}\s*[-–—]\s*[12]\d{3}\b)/i;

function clamp(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo;
  return v < lo ? lo : v > hi ? hi : v;
}

function clamp01(v: number): number {
  return clamp(v, 0, 1);
}

export function isLyricOpenTag(tok: string): boolean {
  return tok === '<sys_lyr>' || (typeof tok === 'string' && tok.startsWith('<sys_lyr:') && tok.endsWith('>'));
}

export function isRefinableOpenTag(tok: string): boolean {
  return NON_LYRIC_SPAN_TAGS.has(tok) || isLyricOpenTag(tok);
}

export function canonicalOpenTag(tok: string): string {
  return isLyricOpenTag(tok) ? '<sys_lyr>' : tok;
}

/**
 * Sanitize OCR text to clean single-space UTF-8 NFC without control chars or
 * raw bekern delimiters.
 */
export function sanitizeOcrText(text: unknown): string {
  if (!text) return '';
  let s = String(text);
  if (typeof s.normalize === 'function') s = s.normalize('NFC');
  // Replace control chars & newlines with space
  s = s.replace(/[\u0000-\u001f\u007f-\u009f]/g, ' ');
  s = s.replaceAll(TEXT_SPAN_CLOSE_TOKEN, ' ');
  s = s.replace(/<[^>]*>/g, ' ');
  s = s.replace(/(^|\s)@\d+(?=\s|$)/g, ' ');
  s = s.replace(/\s+/g, ' ').trim();
  return s;
}

/**
 * Strict tag-specific precision validator for OCR text before injecting into a
 * bekern text span.
 */
export function validateOcrTextForTag(tag: string, text: unknown): boolean {
  const clean = sanitizeOcrText(text);
  if (!clean) return false;

  const canon = canonicalOpenTag(tag);

  if (canon === '<harm>') {
    const compact = normalizeHarmChordCandidate(clean);
    if (!compact) return false;
    return HARM_CHORD_RE.test(compact);
  }

  if (canon === '<reh>') {
    if (clean.length > 6) return false;
    if (CLOSED_SET_DYNAMICS.has(clean.toLowerCase())) return false;
    return /[\p{L}\p{N}]/u.test(clean);
  }

  if (canon === '<part_name>') {
    if (clean.length > 48) return false;
    if (BOILERPLATE_RE.test(clean)) return false;
    const alpha = (clean.match(/\p{L}/gu) || []).length;
    return alpha >= 2;
  }

  if (canon === '<title>' || canon === '<composer>') {
    if (clean.length > 96) return false;
    if (BOILERPLATE_RE.test(clean)) return false;
    const alpha = (clean.match(/\p{L}/gu) || []).length;
    return alpha >= 2;
  }

  if (canon === '<dir>' || canon === '<tempo>') {
    if (clean.length > 80) return false;
    if (BOILERPLATE_RE.test(clean)) return false;
    if (CLOSED_SET_DYNAMICS.has(clean.toLowerCase())) return false;
    if (canon === '<tempo>' && METRONOME_RE.test(clean)) return true;
    const alpha = (clean.match(/\p{L}/gu) || []).length;
    const alnum = (clean.match(/[\p{L}\p{N}]/gu) || []).length;
    return alpha >= 2 && alnum >= 2;
  }

  if (canon === '<sys_lyr>') {
    if (BOILERPLATE_RE.test(clean)) return false;
    if (BARE_MEASURE_NUM_RE.test(clean)) return false;
    if (FRETBOARD_RE.test(clean)) return false;
    return /\p{L}/u.test(clean);
  }

  return /[\p{L}\p{N}]/u.test(clean);
}

// ---------------------------------------------------------------------------
// 1. Dictionary & CTC Greedy Decoder
// ---------------------------------------------------------------------------

/**
 * Build RapidOCR-compatible CTC character table:
 * index 0 = 'blank', indices 1..N = dict lines, index N+1 = ' ' (space).
 */
export function buildCtcDict(dictText: string): string[] {
  const lines = String(dictText || '')
    .split(/\r?\n/)
    .filter((line) => line.length > 0);
  return ['blank', ...lines, ' '];
}

/**
 * Greedy CTC decode over `[T, C]` probabilities (or softmax output).
 * Collapses consecutive identical indices and skips `blankIdx` (default 0).
 */
export function ctcGreedyDecode(
  probs: ArrayLike<number>,
  T: number,
  C: number,
  charList: readonly string[],
  { blankIdx = 0, batchOffset = 0 }: CtcGreedyDecodeOptions = {},
): CtcDecodeResult {
  if (!probs || T <= 0 || C <= 0 || !Array.isArray(charList)) {
    return { text: '', conf: 0 };
  }
  const nChars = charList.length;
  let raw = '';
  let confSum = 0;
  let confCount = 0;
  let prevIdx = -1;

  for (let t = 0; t < T; t++) {
    const rowBase = batchOffset + t * C;
    let bestIdx = 0;
    let bestVal = probs[rowBase];
    for (let c = 1; c < C; c++) {
      const v = probs[rowBase + c];
      if (v > bestVal) {
        bestVal = v;
        bestIdx = c;
      }
    }
    if (bestIdx !== blankIdx && bestIdx !== prevIdx && bestIdx < nChars) {
      const ch = charList[bestIdx];
      if (ch !== undefined && ch !== null) {
        raw += ch;
        confSum += clamp01(bestVal);
        confCount += 1;
      }
    }
    prevIdx = bestIdx;
  }

  const text = sanitizeOcrText(raw);
  const conf = confCount > 0 ? confSum / confCount : 0;
  return { text, conf };
}

// ---------------------------------------------------------------------------
// 2. Image Sampling & Preprocessing (supports both RGBA Uint8 and NCHW Float32)
// ---------------------------------------------------------------------------

/**
 * Sample RGB `[0..1]` at integer pixel `(x, y)` from either:
 *  - `{ format: 'rgba', data: Uint8Array|Uint8ClampedArray, width, height }`
 *  - `{ format: 'nchw', data: Float32Array, width, height }` (RGB in [0, 1])
 */
function sampleRgb01(img: OcrImageView, x: number, y: number, out: [number, number, number]): void {
  const w = img.width;
  const h = img.height;
  const cx = x < 0 ? 0 : x >= w ? w - 1 : x;
  const cy = y < 0 ? 0 : y >= h ? h - 1 : y;
  if (img.format === 'nchw') {
    const hw = w * h;
    const idx = cy * w + cx;
    out[0] = img.data[idx];
    out[1] = img.data[hw + idx];
    out[2] = img.data[2 * hw + idx];
  } else {
    const p = (cy * w + cx) * 4;
    out[0] = img.data[p] * (1 / 255);
    out[1] = img.data[p + 1] * (1 / 255);
    out[2] = img.data[p + 2] * (1 / 255);
  }
}

/**
 * Compute DBNet detection dimensions (multiples of 32, max side <= maxSideLen).
 */
export function computeDetDims(srcW: number, srcH: number, maxSideLen = 1536): { detW: number; detH: number } {
  const maxDim = Math.max(srcW, srcH, 1);
  const ratio = maxDim > maxSideLen ? maxSideLen / maxDim : 1.0;
  const detW = Math.max(32, Math.round((srcW * ratio) / 32) * 32);
  const detH = Math.max(32, Math.round((srcH * ratio) / 32) * 32);
  return { detW, detH };
}

/**
 * Bilinear resize & normalize full page image into `[1, 3, detH, detW]` Float32Array
 * in BGR order matching RapidOCR / PaddleOCR DBNet.
 */
export function preprocessDetImage(
  imageView: OcrImageView,
  { maxSideLen = 1536, mean = [0.5, 0.5, 0.5], std = [0.5, 0.5, 0.5], colorOrder = 'BGR' }: PreprocessDetOptions = {},
): PreprocessedDetImage {
  const { width: srcW, height: srcH } = imageView;
  const { detW, detH } = computeDetDims(srcW, srcH, maxSideLen);
  const hw = detW * detH;
  const out = new Float32Array(3 * hw);
  const isBgr = String(colorOrder).toUpperCase() === 'BGR';
  const invStd0 = 1 / std[0];
  const invStd1 = 1 / std[1];
  const invStd2 = 1 / std[2];
  const m0 = mean[0];
  const m1 = mean[1];
  const m2 = mean[2];

  const scaleX = srcW / detW;
  const scaleY = srcH / detH;
  const p00: [number, number, number] = [0, 0, 0];
  const p10: [number, number, number] = [0, 0, 0];
  const p01: [number, number, number] = [0, 0, 0];
  const p11: [number, number, number] = [0, 0, 0];

  for (let dy = 0; dy < detH; dy++) {
    const sy = (dy + 0.5) * scaleY - 0.5;
    const y0 = Math.max(0, Math.min(srcH - 1, Math.floor(sy)));
    const y1 = Math.min(srcH - 1, y0 + 1);
    const fy = clamp(sy - y0, 0, 1);
    const iy = 1 - fy;
    const rowOff = dy * detW;

    for (let dx = 0; dx < detW; dx++) {
      const sx = (dx + 0.5) * scaleX - 0.5;
      const x0 = Math.max(0, Math.min(srcW - 1, Math.floor(sx)));
      const x1 = Math.min(srcW - 1, x0 + 1);
      const fx = clamp(sx - x0, 0, 1);
      const ix = 1 - fx;

      sampleRgb01(imageView, x0, y0, p00);
      sampleRgb01(imageView, x1, y0, p10);
      sampleRgb01(imageView, x0, y1, p01);
      sampleRgb01(imageView, x1, y1, p11);

      const w00 = ix * iy;
      const w10 = fx * iy;
      const w01 = ix * fy;
      const w11 = fx * fy;

      const r = p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11;
      const g = p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11;
      const b = p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11;

      const idx = rowOff + dx;
      const c0 = isBgr ? b : r;
      const c1 = g;
      const c2 = isBgr ? r : b;
      out[idx] = (c0 - m0) * invStd0;
      out[hw + idx] = (c1 - m1) * invStd1;
      out[2 * hw + idx] = (c2 - m2) * invStd2;
    }
  }

  return { data: out, dims: [1, 3, detH, detW], detW, detH };
}

/**
 * Crop `[x0, y0, x1, y1]` from source image, resize height to `imgHeight` (48),
 * preserve aspect ratio, pad width to multiple of 8, normalize `(v - 0.5) / 0.5` in BGR.
 */
export function preprocessRecCrop(
  imageView: OcrImageView,
  bbox: readonly number[],
  {
    imgHeight = 48,
    minWidth = 32,
    maxWidth = 1280,
    mean = [0.5, 0.5, 0.5],
    std = [0.5, 0.5, 0.5],
    colorOrder = 'BGR',
  }: PreprocessRecOptions = {},
): PreprocessedRecCrop {
  const { width: srcW, height: srcH } = imageView;
  const bx0 = clamp(Math.floor(bbox[0]), 0, Math.max(0, srcW - 1));
  const by0 = clamp(Math.floor(bbox[1]), 0, Math.max(0, srcH - 1));
  const bx1 = clamp(Math.ceil(bbox[2]), bx0 + 1, srcW);
  const by1 = clamp(Math.ceil(bbox[3]), by0 + 1, srcH);
  const cropW = Math.max(1, bx1 - bx0);
  const cropH = Math.max(1, by1 - by0);

  const ratio = cropW / cropH;
  const resizedW = clamp(Math.ceil(imgHeight * ratio), 8, maxWidth);
  const paddedW = Math.max(minWidth, Math.ceil(resizedW / 8) * 8);
  const hw = imgHeight * paddedW;
  const out = new Float32Array(3 * hw); // right-padding stays 0.0 (mid-gray after norm)

  const isBgr = String(colorOrder).toUpperCase() === 'BGR';
  const invStd0 = 1 / std[0];
  const invStd1 = 1 / std[1];
  const invStd2 = 1 / std[2];
  const m0 = mean[0];
  const m1 = mean[1];
  const m2 = mean[2];

  const scaleX = cropW / resizedW;
  const scaleY = cropH / imgHeight;
  const p00: [number, number, number] = [0, 0, 0];
  const p10: [number, number, number] = [0, 0, 0];
  const p01: [number, number, number] = [0, 0, 0];
  const p11: [number, number, number] = [0, 0, 0];

  for (let dy = 0; dy < imgHeight; dy++) {
    const sy = by0 + (dy + 0.5) * scaleY - 0.5;
    const y0 = clamp(Math.floor(sy), by0, by1 - 1);
    const y1 = Math.min(by1 - 1, y0 + 1);
    const fy = clamp(sy - y0, 0, 1);
    const iy = 1 - fy;
    const rowOff = dy * paddedW;

    for (let dx = 0; dx < resizedW; dx++) {
      const sx = bx0 + (dx + 0.5) * scaleX - 0.5;
      const x0 = clamp(Math.floor(sx), bx0, bx1 - 1);
      const x1 = Math.min(bx1 - 1, x0 + 1);
      const fx = clamp(sx - x0, 0, 1);
      const ix = 1 - fx;

      sampleRgb01(imageView, x0, y0, p00);
      sampleRgb01(imageView, x1, y0, p10);
      sampleRgb01(imageView, x0, y1, p01);
      sampleRgb01(imageView, x1, y1, p11);

      const w00 = ix * iy;
      const w10 = fx * iy;
      const w01 = ix * fy;
      const w11 = fx * fy;

      const r = p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11;
      const g = p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11;
      const b = p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11;

      const idx = rowOff + dx;
      const c0 = isBgr ? b : r;
      const c1 = g;
      const c2 = isBgr ? r : b;
      out[idx] = (c0 - m0) * invStd0;
      out[hw + idx] = (c1 - m1) * invStd1;
      out[2 * hw + idx] = (c2 - m2) * invStd2;
    }
  }

  return { data: out, dims: [1, 3, imgHeight, paddedW], resizedW, paddedW };
}

// ---------------------------------------------------------------------------
// 3. DBNet Connected-Component Box Extraction & Unclip Expansion
// ---------------------------------------------------------------------------

/**
 * Extract axis-aligned text bounding boxes from a DBNet probability map
 * (`Float32Array` of length `detW * detH`) with standard DBNet unclip expansion
 * and box-score filtering.
 */
export function extractDbNetBoxes(
  probMap: ArrayLike<number>,
  detW: number,
  detH: number,
  srcW: number,
  srcH: number,
  {
    thresh = 0.3,
    boxThresh = 0.40,
    unclipRatio = 1.6,
    minSize = 2,
    maxCandidates = 1000,
    useDilation = true,
  }: ExtractDbNetBoxesOptions = {},
): DbNetBox[] {
  const total = detW * detH;
  if (!probMap || probMap.length < total || detW <= 0 || detH <= 0) {
    return [];
  }

  const rawMask = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    if (probMap[i] > thresh) rawMask[i] = 1;
  }

  let mask = rawMask;
  if (useDilation) {
    mask = new Uint8Array(total);
    for (let y = 0; y < detH; y++) {
      const row = y * detW;
      const yUp = y > 0 ? row - detW : row;
      const yDn = y + 1 < detH ? row + detW : row;
      for (let x = 0; x < detW; x++) {
        if (
          rawMask[row + x] ||
          (x > 0 && rawMask[row + x - 1]) ||
          (x + 1 < detW && rawMask[row + x + 1]) ||
          rawMask[yUp + x] ||
          rawMask[yDn + x]
        ) {
          mask[row + x] = 1;
        }
      }
    }
  }

  const visited = new Uint8Array(total);
  const queue = new Int32Array(total);
  const scaleX = srcW / detW;
  const scaleY = srcH / detH;
  const boxes: DbNetBox[] = [];

  for (let start = 0; start < total; start++) {
    if (!mask[start] || visited[start]) continue;

    let qHead = 0;
    let qTail = 0;
    queue[qTail++] = start;
    visited[start] = 1;

    let minX = start % detW;
    let maxX = minX;
    let minY = (start / detW) | 0;
    let maxY = minY;
    let compPixels = 0;
    let compProbSum = 0;

    while (qHead < qTail) {
      const cur = queue[qHead++];
      const cx = cur % detW;
      const cy = (cur / detW) | 0;
      compPixels++;
      compProbSum += probMap[cur];
      if (cx < minX) minX = cx;
      if (cx > maxX) maxX = cx;
      if (cy < minY) minY = cy;
      if (cy > maxY) maxY = cy;

      if (cx > 0) {
        const nb = cur - 1;
        if (mask[nb] && !visited[nb]) {
          visited[nb] = 1;
          queue[qTail++] = nb;
        }
      }
      if (cx + 1 < detW) {
        const nb = cur + 1;
        if (mask[nb] && !visited[nb]) {
          visited[nb] = 1;
          queue[qTail++] = nb;
        }
      }
      if (cy > 0) {
        const nb = cur - detW;
        if (mask[nb] && !visited[nb]) {
          visited[nb] = 1;
          queue[qTail++] = nb;
        }
      }
      if (cy + 1 < detH) {
        const nb = cur + detW;
        if (mask[nb] && !visited[nb]) {
          visited[nb] = 1;
          queue[qTail++] = nb;
        }
      }
    }

    const compW = maxX - minX + 1;
    const compH = maxY - minY + 1;
    if (Math.min(compW, compH) < minSize) continue;

    // Fast DBNet box score: mean probability inside component (or bbox)
    const detScore = compPixels > 0 ? compProbSum / compPixels : 0;
    if (detScore < boxThresh) continue;

    // DBNet unclip expansion: dist = area * unclip_ratio / perimeter
    const boxArea = compW * compH;
    const perimeter = 2 * (compW + compH);
    const dist = (boxArea * unclipRatio) / Math.max(1, perimeter);
    // Keep vertical expansion slightly tighter than horizontal for closely stacked music text
    const distX = dist;
    const distY = dist * 0.85;

    const ex0 = clamp(minX - distX, 0, detW);
    const ey0 = clamp(minY - distY, 0, detH);
    const ex1 = clamp(maxX + 1 + distX, 0, detW);
    const ey1 = clamp(maxY + 1 + distY, 0, detH);

    const x0 = Math.round(ex0 * scaleX);
    const y0 = Math.round(ey0 * scaleY);
    const x1 = Math.round(ex1 * scaleX);
    const y1 = Math.round(ey1 * scaleY);
    if (x1 - x0 < 4 || y1 - y0 < 4) continue;

    boxes.push({
      bbox: [x0, y0, x1, y1],
      normBbox: [
        clamp01(x0 / Math.max(1, srcW)),
        clamp01(y0 / Math.max(1, srcH)),
        clamp01(x1 / Math.max(1, srcW)),
        clamp01(y1 / Math.max(1, srcH)),
      ],
      detScore,
    });
  }

  // Sort in reading order (top-to-bottom bands, left-to-right within band)
  boxes.sort((a, b) => {
    const ay = 0.5 * (a.normBbox[1] + a.normBbox[3]);
    const by = 0.5 * (b.normBbox[1] + b.normBbox[3]);
    const ah = Math.max(0.01, a.normBbox[3] - a.normBbox[1]);
    if (Math.abs(ay - by) > 0.55 * ah) return ay - by;
    return a.normBbox[0] - b.normBbox[0];
  });

  if (boxes.length > maxCandidates) {
    return boxes.slice(0, maxCandidates);
  }
  return boxes;
}

// ---------------------------------------------------------------------------
// 4. Full-Page ORT Execution (DBNet Det + CTC Rec)
// ---------------------------------------------------------------------------

function toNumericArray(data: OrtTensorData): ArrayLike<number> {
  if (ArrayBuffer.isView(data)) {
    if (data instanceof BigInt64Array || data instanceof BigUint64Array) {
      return Float32Array.from(data, (v) => Number(v));
    }
    return data;
  }
  return data.map((v) => Number(v));
}

/**
 * Run PP-OCR DBNet detection + CTC recognition on a full page image using
 * pre-initialized ORT sessions.
 */
export async function runPageOcr(
  ort: OrtNamespace,
  detSession: OrtInferenceSession,
  recSession: OrtInferenceSession,
  charList: readonly string[],
  imageView: OcrImageView,
  opts: RunPageOcrOptions = {},
): Promise<RunPageOcrResult> {
  const t0 = performance.now();
  const detCfg = opts.det || {};
  const recCfg = opts.rec || {};
  const maxBoxes = Number(opts.maxBoxes ?? 200);
  const recConfThresh = Number(opts.recConfThresh ?? opts.rec_conf_thresh ?? recCfg.conf_thresh ?? 0.35);

  const detInName = detCfg.input_name || (detSession.inputNames && detSession.inputNames[0]) || 'x';
  const detOutName = detCfg.output_name || (detSession.outputNames && detSession.outputNames[0]) || 'fetch_name_0';
  const recInName = recCfg.input_name || (recSession.inputNames && recSession.inputNames[0]) || 'x';
  const recOutName = recCfg.output_name || (recSession.outputNames && recSession.outputNames[0]) || 'fetch_name_0';

  const detPrep = preprocessDetImage(imageView, {
    maxSideLen: Number(detCfg.max_side_len ?? opts.det_max_side ?? 1536),
    mean: detCfg.mean || [0.5, 0.5, 0.5],
    std: detCfg.std || [0.5, 0.5, 0.5],
    colorOrder: detCfg.color_order || 'BGR',
  });

  let detTensor: OrtTensor | null = null;
  let detOut: Record<string, OrtTensor> | null = null;
  let rawBoxes: DbNetBox[] = [];
  try {
    detTensor = new ort.Tensor('float32', detPrep.data, detPrep.dims);
    detOut = await detSession.run({ [detInName]: detTensor });
    const probTensor = detOut[detOutName] || Object.values(detOut)[0];
    const probData = typeof probTensor.getData === 'function' ? await probTensor.getData() : probTensor.data;
    rawBoxes = extractDbNetBoxes(
      toNumericArray(probData),
      detPrep.detW,
      detPrep.detH,
      imageView.width,
      imageView.height,
      {
        thresh: Number(detCfg.thresh ?? 0.3),
        boxThresh: Number(detCfg.box_thresh ?? 0.40),
        unclipRatio: Number(detCfg.unclip_ratio ?? 1.6),
        minSize: Number(detCfg.min_size ?? 2),
        maxCandidates: maxBoxes,
      },
    );
  } finally {
    try { detTensor?.dispose?.(); } catch (_) {}
    if (detOut) {
      for (const t of Object.values(detOut)) {
        try { t?.dispose?.(); } catch (_) {}
      }
    }
  }

  const detections: OcrDetection[] = [];
  const blankIdx = Number(recCfg.blank_idx ?? 0);
  const imgHeight = Number(recCfg.img_height ?? opts.rec_height ?? 48);
  const maxWidth = Number(recCfg.max_width ?? 1280);

  for (let i = 0; i < rawBoxes.length; i++) {
    const box = rawBoxes[i];
    const cropPrep = preprocessRecCrop(imageView, box.bbox, {
      imgHeight,
      minWidth: 32,
      maxWidth,
      mean: recCfg.mean || [0.5, 0.5, 0.5],
      std: recCfg.std || [0.5, 0.5, 0.5],
      colorOrder: recCfg.color_order || 'BGR',
    });

    let recTensor: OrtTensor | null = null;
    let recOut: Record<string, OrtTensor> | null = null;
    try {
      recTensor = new ort.Tensor('float32', cropPrep.data, cropPrep.dims);
      recOut = await recSession.run({ [recInName]: recTensor });
      const logitsTensor = recOut[recOutName] || Object.values(recOut)[0];
      const dims = logitsTensor.dims || [];
      const T = dims.length >= 2 ? Number(dims[1]) : 0;
      const C = dims.length >= 3 ? Number(dims[2]) : charList.length;
      const probs = typeof logitsTensor.getData === 'function' ? await logitsTensor.getData() : logitsTensor.data;
      const decoded = ctcGreedyDecode(toNumericArray(probs), T, C, charList, { blankIdx });
      if (decoded.text && decoded.conf >= recConfThresh) {
        detections.push({
          bbox: box.bbox,
          normBbox: box.normBbox,
          detScore: box.detScore,
          text: decoded.text,
          conf: decoded.conf,
        });
      }
    } finally {
      try { recTensor?.dispose?.(); } catch (_) {}
      if (recOut) {
        for (const t of Object.values(recOut)) {
          try { t?.dispose?.(); } catch (_) {}
        }
      }
    }
  }

  return {
    detections,
    detCount: rawBoxes.length,
    recCount: detections.length,
    ocrMs: Math.round(performance.now() - t0),
  };
}

// ---------------------------------------------------------------------------
// 5. BeKern Span Injection (`refineBekernWithOcrJs`)
// ---------------------------------------------------------------------------

function normalizeDetection(d: OcrDetectionInput | null | undefined): NormalizedDetection | null {
  if (!d) return null;
  const rawNb = Array.isArray(d.normBbox) && d.normBbox.length >= 4
    ? d.normBbox
    : Array.isArray(d.bbox) && d.bbox.length >= 4 && d.bbox.every((v) => v <= 1.01)
      ? d.bbox
      : null;
  if (!rawNb) return null;
  const nb: [number, number, number, number] = [
    clamp01(rawNb[0]),
    clamp01(rawNb[1]),
    clamp01(rawNb[2]),
    clamp01(rawNb[3]),
  ];
  const text = sanitizeOcrText(d.text);
  if (!text) return null;
  return {
    normBbox: nb,
    cx: 0.5 * (nb[0] + nb[2]),
    cy: 0.5 * (nb[1] + nb[3]),
    w: Math.max(1e-4, nb[2] - nb[0]),
    h: Math.max(1e-4, nb[3] - nb[1]),
    text,
    conf: clamp01(Number(d.conf ?? 0.9)),
  };
}

/**
 * Count systems and pitched note events per system in `tokens`.
 */
function analyzeBekernSystems(tokens: readonly string[]): number[] {
  const sysNoteCounts: number[] = [];
  let curNotes = 0;
  let seenNonHeader = false;
  let inSpan = false;
  const durSet = new Set<string>(['breve', 'whole', 'half', 'quarter', 'eighth', '16th', '32nd', '64th', '128th']);

  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    if (tok === TEXT_SPAN_CLOSE_TOKEN) {
      inSpan = false;
      continue;
    }
    if (isRefinableOpenTag(tok)) {
      inSpan = true;
      continue;
    }
    if (inSpan) continue;
    if (tok.startsWith('<schema:')) continue;
    if (tok === '<sys>') {
      if (seenNonHeader) {
        sysNoteCounts.push(Math.max(1, curNotes));
        curNotes = 0;
      }
      continue;
    }
    seenNonHeader = true;
    if (durSet.has(tok)) {
      // Check if previous token was 'rest'
      if (i === 0 || tokens[i - 1] !== 'rest') {
        curNotes++;
      }
    }
  }
  if (seenNonHeader || sysNoteCounts.length === 0) {
    sysNoteCounts.push(Math.max(1, curNotes));
  }
  return sysNoteCounts;
}

/**
 * Compute uniform per-system vertical bands `[y0, y1]` in normalized page coords.
 */
function computeSystemBands(
  nSystems: number,
  detections: readonly NormalizedDetection[],
): Array<[number, number]> {
  const n = Math.max(1, nSystems);
  // Estimate top-of-music margin: if there are wide/centered header detections in top 16%, start music below them.
  let topMargin = 0.06;
  for (const d of detections) {
    if (d.normBbox[3] <= 0.17 && d.cx >= 0.22 && d.cx <= 0.78) {
      topMargin = Math.max(topMargin, Math.min(0.18, d.normBbox[3] + 0.005));
    }
  }
  const botMargin = 0.96;
  const span = Math.max(0.1, botMargin - topMargin);
  const step = span / n;
  const bands: Array<[number, number]> = [];
  for (let s = 0; s < n; s++) {
    bands.push([topMargin + s * step, topMargin + (s + 1) * step]);
  }
  return bands;
}

function replaceNonLyricBody(bodyTokens: readonly string[], ocrText: string): string[] {
  const prefix: string[] = [];
  const payload: string[] = [];
  for (const tok of bodyTokens) {
    if (ANCHOR_RE.test(tok) || VERSE_RE.test(tok)) {
      prefix.push(tok);
    } else {
      payload.push(tok);
    }
  }
  const words = sanitizeOcrText(ocrText).split(/\s+/).filter(Boolean);
  if (words.length === 0) return bodyTokens.slice();
  const useTxtPrefix = payload.length > 0 && payload.every((t) => t.startsWith('txt_'));
  const newPayload = useTxtPrefix ? words.map((w) => `txt_${w}`) : words;
  return [...prefix, ...newPayload];
}

function splitTextToSyllables(boxes: readonly NormalizedDetection[]): string[] {
  const out: string[] = [];
  for (const b of boxes) {
    const clean = sanitizeOcrText(b.text);
    if (!clean) continue;
    const rawWords = clean.split(/\s+/).filter(Boolean);
    for (const w of rawWords) {
      // Split hyphenated lyric syllables while keeping clean words intact
      const parts = w.split(/[-–—]+/).filter(Boolean);
      for (const p of parts) {
        if (/\p{L}/u.test(p)) out.push(p);
      }
    }
  }
  return out;
}

/**
 * Parse a `<sys_lyr>` span body into structural prefix + anchor slots.
 * Always strips any pre-existing OMR lyric text (Always-OCR rule).
 */
function parseLyricBody(bodyTokens: readonly string[]): { prefix: string[]; slots: LyricAnchorSlot[] } {
  const prefix: string[] = [];
  const slots: LyricAnchorSlot[] = [];
  let curSlot: LyricAnchorSlot | null = null;

  for (const tok of bodyTokens) {
    if (VERSE_RE.test(tok) && !curSlot) {
      prefix.push(tok);
      continue;
    }
    if (ANCHOR_RE.test(tok)) {
      curSlot = { anchor: tok, preAffix: [], postAffix: [] };
      slots.push(curSlot);
      continue;
    }
    if (LYRIC_AFFIX_TOKENS.has(tok)) {
      if (curSlot) curSlot.preAffix.push(tok);
      else prefix.push(tok);
      continue;
    }
    // Any other token is lyric text — stripped under Always-OCR
  }
  return { prefix, slots };
}

/**
 * Inject browser PP-OCR detections into decoded `beKern` tokens.
 *
 * - Fills `<title>`, `<composer>`, `<part_name>`, `<dir>`, `<tempo>`, `<reh>`,
 *   `<harm>`, `<txt>`, and `<sys_lyr>` / `<sys_lyr:*>` spans.
 * - Enforces One-Way OMR -> OCR Boundary (never touches closed-set `dyn-*`,
 *   `hairpin-*`, `nav-*`).
 * - Enforces Always-OCR for `<sys_lyr>`: if no valid OCR lyric boxes match,
 *   omits lyric text cleanly (never invents words).
 */
export function refineBekernWithOcrJs(
  tokens: readonly string[],
  ocrDetections: readonly OcrDetectionInput[],
  opts: RefineBekernOptions = {},
): RefineBekernResult {
  const t0 = performance.now();
  const tokList = Array.isArray(tokens) ? tokens : [];
  const dets = (Array.isArray(ocrDetections) ? ocrDetections : [])
    .map(normalizeDetection)
    .filter((d): d is NormalizedDetection => d !== null);

  const stats: RefineBekernStats = {
    ocrDetBoxes: Number(opts.detCount ?? dets.length),
    ocrRecBoxes: dets.length,
    spansFilled: 0,
    spansTotal: 0,
    lyricSpansOmitted: 0,
    ocrMs: Number(opts.ocrMs ?? 0),
  };

  if (tokList.length === 0) {
    return { tokens: [], stats };
  }

  const sysNoteCounts = analyzeBekernSystems(tokList);
  const sysBands = Array.isArray(opts.systemBands) && opts.systemBands.length > 0
    ? opts.systemBands
    : computeSystemBands(sysNoteCounts.length, dets);

  const confThresh = Number(opts.confThresh ?? 0.45);
  const usedDet = new Set<number>();

  const pickBestBox = (candidates: readonly number[], scoreFn: (d: NormalizedDetection) => number): number => {
    let bestIdx = -1;
    let bestScore = Infinity;
    for (const idx of candidates) {
      if (usedDet.has(idx)) continue;
      const sc = scoreFn(dets[idx]);
      if (sc < bestScore) {
        bestScore = sc;
        bestIdx = idx;
      }
    }
    if (bestIdx >= 0) usedDet.add(bestIdx);
    return bestIdx;
  };

  const out: string[] = [];
  let sysIdx = 0;
  let seenNonHeader = false;
  let i = 0;

  while (i < tokList.length) {
    const tok = tokList[i];
    if (tok.startsWith('<schema:')) {
      out.push(tok);
      i++;
      continue;
    }
    if (tok === '<sys>') {
      if (seenNonHeader) sysIdx++;
      out.push(tok);
      i++;
      continue;
    }
    seenNonHeader = true;

    if (!isRefinableOpenTag(tok)) {
      out.push(tok);
      i++;
      continue;
    }

    const openTok = tok;
    const canonTag = canonicalOpenTag(openTok);
    let j = i + 1;
    const body: string[] = [];
    while (j < tokList.length && tokList[j] !== TEXT_SPAN_CLOSE_TOKEN) {
      body.push(tokList[j]);
      j++;
    }
    const hasClose = j < tokList.length && tokList[j] === TEXT_SPAN_CLOSE_TOKEN;
    stats.spansTotal++;

    const band = sysBands[Math.min(sysIdx, sysBands.length - 1)] || [0.06, 0.96];
    const [bandY0, bandY1] = band;
    const bandPad = Math.max(0.03, 0.2 * (bandY1 - bandY0));

    if (canonTag === '<title>') {
      const cands: number[] = [];
      for (let k = 0; k < dets.length; k++) {
        const d = dets[k];
        if (d.conf < confThresh) continue;
        if (d.normBbox[3] <= 0.22 && validateOcrTextForTag('<title>', d.text)) {
          cands.push(k);
        }
      }
      const chosen = pickBestBox(cands, (d) => Math.abs(d.cx - 0.5) - d.h * 4.0 + d.cy * 0.5);
      if (chosen >= 0) {
        out.push(openTok, ...replaceNonLyricBody(body, dets[chosen].text));
        stats.spansFilled++;
      } else {
        out.push(openTok, ...body);
      }
    } else if (canonTag === '<composer>') {
      const cands: number[] = [];
      for (let k = 0; k < dets.length; k++) {
        const d = dets[k];
        if (d.conf < confThresh) continue;
        if (d.normBbox[3] <= 0.24 && validateOcrTextForTag('<composer>', d.text)) {
          cands.push(k);
        }
      }
      const chosen = pickBestBox(cands, (d) => (1.0 - d.cx) + d.cy * 0.5);
      if (chosen >= 0) {
        out.push(openTok, ...replaceNonLyricBody(body, dets[chosen].text));
        stats.spansFilled++;
      } else {
        out.push(openTok, ...body);
      }
    } else if (canonTag === '<part_name>') {
      const cands: number[] = [];
      for (let k = 0; k < dets.length; k++) {
        const d = dets[k];
        if (d.conf < confThresh) continue;
        if (
          d.normBbox[0] <= 0.25 &&
          d.cy >= bandY0 - bandPad &&
          d.cy <= bandY1 + bandPad &&
          validateOcrTextForTag('<part_name>', d.text)
        ) {
          cands.push(k);
        }
      }
      const bandMidY = 0.5 * (bandY0 + bandY1);
      const chosen = pickBestBox(cands, (d) => d.normBbox[0] * 2.0 + Math.abs(d.cy - bandMidY));
      if (chosen >= 0) {
        out.push(openTok, ...replaceNonLyricBody(body, dets[chosen].text));
        stats.spansFilled++;
      } else {
        out.push(openTok, ...body);
      }
    } else if (canonTag === '<sys_lyr>') {
      const { prefix, slots } = parseLyricBody(body);
      // Select lyric-corridor boxes in the lower half / below-staff region of this system
      const corrY0 = bandY0 + 0.2 * (bandY1 - bandY0);
      const corrY1 = Math.min(1.0, bandY1 + bandPad);
      const lyrCands: number[] = [];
      for (let k = 0; k < dets.length; k++) {
        if (usedDet.has(k)) continue;
        const d = dets[k];
        if (d.conf < confThresh) continue;
        if (d.normBbox[0] < 0.08 && d.normBbox[2] < 0.22) continue; // skip left-margin part labels
        if (d.cy >= corrY0 && d.cy <= corrY1 && validateOcrTextForTag('<sys_lyr>', d.text)) {
          lyrCands.push(k);
        }
      }
      lyrCands.sort((a, b) => dets[a].normBbox[0] - dets[b].normBbox[0]);
      const syllables = splitTextToSyllables(lyrCands.map((k) => dets[k]));

      if (slots.length > 0 && syllables.length > 0) {
        for (const k of lyrCands) usedDet.add(k);
        const newBody = [...prefix];
        const count = Math.min(slots.length, syllables.length);
        for (let s = 0; s < slots.length; s++) {
          const sl = slots[s];
          newBody.push(sl.anchor, ...sl.preAffix);
          if (s < count) {
            newBody.push(syllables[s]);
          }
          newBody.push(...sl.postAffix);
        }
        out.push(openTok, ...newBody);
        stats.spansFilled++;
      } else {
        // Always-OCR: cleanly omit lyric text (keep structural anchors only)
        const cleanBody = [...prefix];
        for (const sl of slots) {
          cleanBody.push(sl.anchor, ...sl.preAffix, ...sl.postAffix);
        }
        out.push(openTok, ...cleanBody);
        stats.lyricSpansOmitted++;
      }
    } else {
      // <dir>, <tempo>, <reh>, <harm>, <txt>
      let anchorIdx = -1;
      for (const bt of body) {
        const m = ANCHOR_RE.exec(bt);
        if (m) {
          anchorIdx = Number(m[1]);
          break;
        }
      }
      const nNotes = sysNoteCounts[Math.min(sysIdx, sysNoteCounts.length - 1)] || 1;
      const targetX = anchorIdx >= 0 ? clamp01(0.08 + 0.84 * ((anchorIdx + 0.5) / Math.max(1, nNotes))) : 0.2;

      const cands: number[] = [];
      for (let k = 0; k < dets.length; k++) {
        const d = dets[k];
        if (d.conf < confThresh) continue;
        if (
          d.cy >= bandY0 - bandPad &&
          d.cy <= bandY1 + bandPad &&
          validateOcrTextForTag(canonTag, d.text)
        ) {
          cands.push(k);
        }
      }
      const bandTopY = bandY0 + 0.25 * (bandY1 - bandY0);
      const chosen = pickBestBox(cands, (d) => Math.abs(d.cx - targetX) + 0.8 * Math.abs(d.cy - bandTopY));
      if (chosen >= 0) {
        const chosenText = canonTag === '<harm>'
          ? (normalizeHarmChordCandidate(dets[chosen].text) || dets[chosen].text)
          : dets[chosen].text;
        out.push(openTok, ...replaceNonLyricBody(body, chosenText));
        stats.spansFilled++;
      } else {
        out.push(openTok, ...body);
      }
    }

    if (hasClose) {
      out.push(TEXT_SPAN_CLOSE_TOKEN);
      i = j + 1;
    } else {
      i = j;
    }
  }

  if (!opts.ocrMs) {
    stats.ocrMs = Math.round(performance.now() - t0);
  }
  return { tokens: out, stats };
}
