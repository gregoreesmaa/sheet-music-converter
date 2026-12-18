/**
 * 11-class `ocr_regions[]` emitter and staff-safe upright OCR crop helper (JS).
 * Exact parity with `tmp-train/mvd/ocr_regions.py` (Spec §5.3.1).
 */

export type BBox = [number, number, number, number];

export type ProseClassName =
  | 'title'
  | 'subtitle'
  | 'composer'
  | 'lyricist_arranger'
  | 'part_label'
  | 'section_header'
  | 'tempo_prose'
  | 'verbal_directive_comment'
  | 'copyright_footer'
  | 'lyric_block'
  | 'page_number';

export interface ProseTensorLike {
  readonly data: ArrayLike<number | bigint | boolean | string>;
  readonly dims?: readonly number[];
  readonly shape?: readonly number[];
}

interface UnwrappedTensor {
  data: ArrayLike<number | bigint | boolean | string>;
  dims: readonly number[];
}

export interface DecodeProseLayoutOptions {
  scoreThresh?: number;
  topk?: number;
  batchIndex?: number;
  contentHwPx?: readonly [number, number] | null;
  stride?: number;
  sizeSpace?: 'grid' | 'px' | 'norm';
}

export interface DecodedProseDetection {
  cls: string;
  class_name: string;
  cls_idx: number;
  orientation_deg: number;
  bbox: BBox;
  conf: number;
  score: number;
  is_boilerplate: boolean;
}

export interface LyricSyllableAnchor {
  note_index: number;
  measure: number;
  beat_num: number;
  beat_den: number;
  x_norm: number;
  syllable_affix: string;
}

export interface LyricMusicalAnchor {
  system_index: number;
  staff_index: number;
  verse: number;
  syllables: LyricSyllableAnchor[];
}

export interface SpanMusicalAnchor {
  part_id: string;
  measure: number;
  beat_num: number;
  beat_den: number;
  tag: string;
}

export type MusicalAnchor = LyricMusicalAnchor | SpanMusicalAnchor | Record<string, unknown>;

export interface OcrRegion {
  cls: string;
  orientation_deg: number;
  bbox: BBox;
  conf: number;
  is_boilerplate: boolean;
  omr_draft?: string;
  musical_anchor?: MusicalAnchor;
}

export interface RawProseRegionInput {
  cls: string;
  orientation_deg?: number;
  bbox: readonly number[];
  conf?: number;
  _band_idx?: number | null;
  omr_draft?: string;
  musical_anchor?: MusicalAnchor;
}

export interface BandProseInput {
  boxes: readonly RawProseRegionInput[];
  y_range_norm: readonly [number, number];
}

export interface CaXyNoteStat {
  system_index?: number;
  staff_index?: number;
  measure?: number;
  beat_num?: number;
  beat_den?: number;
  E_x?: number;
  E_y?: number;
  part_id?: string;
}

export interface CaXySpanStat {
  norm_bbox?: readonly number[];
  conf?: number;
}

export interface CaXyStats {
  notes?: Record<string | number, CaXyNoteStat>;
  spans?: Record<string | number, CaXySpanStat>;
}

export interface EmitOcrRegionsOptions {
  seamXIou?: number;
  seamYGap?: number;
  nmsIou?: number;
  l3Iou?: number;
  l3Containment?: number;
}

export interface RgbaImageLike {
  data: Uint8Array | Uint8ClampedArray;
  width: number;
  height: number;
}

export interface ExtractCleanOcrCropOptions {
  orientationDeg?: number;
  inkThresh?: number;
  combConf?: number | null;
  expectedPreserveCoords?: ReadonlyArray<readonly [number, number]>;
}

export interface CleanOcrCropResult {
  data: Uint8ClampedArray;
  width: number;
  height: number;
  upright_deg: number;
  comb_conf: number;
  staff_lines_removed: boolean;
  crossbar_pixels_preserved: number;
  expected_crossbar_pixels: number;
}

interface FlattenedProseBox extends OcrRegion {
  _band_idx: number | null;
}

const BOILERPLATE_CLASSES = new Set<string>(['page_number']);

export const PROSE_CLASSES: ProseClassName[] = [
  'title',
  'subtitle',
  'composer',
  'lyricist_arranger',
  'part_label',
  'section_header',
  'tempo_prose',
  'verbal_directive_comment',
  'copyright_footer',
  'lyric_block',
  'page_number',
];

export const ORIENTATION_CLASSES: number[] = [0, 90, 270];

function sigmoid(x: number): number {
  if (x <= -80) return 0;
  if (x >= 80) return 1;
  return 1 / (1 + Math.exp(-x));
}

function unwrapTensor(t: ProseTensorLike | null | undefined): UnwrappedTensor | null {
  if (!t || typeof t !== 'object') return null;
  const data = t.data;
  const dims = Array.isArray(t.dims) ? t.dims : Array.isArray(t.shape) ? t.shape : null;
  if (!data || !dims || dims.length === 0) return null;
  return { data, dims };
}

/**
 * Read a channel value at (batchIdx, ch, cy, cx) from either NCHW
 * ([B, C, H, W] / [C, H, W]) or NHWC ([B, H, W, C] / [H, W, C]) layout.
 */
function readSpatialChannel(
  tensor: UnwrappedTensor,
  batchIdx: number,
  ch: number,
  cy: number,
  cx: number,
  h: number,
  w: number,
  expectedC: number,
): number {
  const { data, dims } = tensor;
  const hw = h * w;
  if (dims.length === 4) {
    const [, d1, d2, d3] = dims;
    if (d1 === expectedC && d2 === h && d3 === w) {
      // NCHW: [B, C, H, W]
      const base = batchIdx * expectedC * hw;
      return Number(data[base + ch * hw + cy * w + cx]);
    }
    if (d1 === h && d2 === w && d3 === expectedC) {
      // NHWC: [B, H, W, C]
      const base = batchIdx * hw * expectedC;
      return Number(data[base + (cy * w + cx) * expectedC + ch]);
    }
  } else if (dims.length === 3) {
    const [d0, d1, d2] = dims;
    if (d0 === expectedC && d1 === h && d2 === w) {
      return Number(data[ch * hw + cy * w + cx]);
    }
    if (d0 === h && d1 === w && d2 === expectedC) {
      return Number(data[(cy * w + cx) * expectedC + ch]);
    }
  }
  return 0;
}

/**
 * Decode ProseLayoutHead ONNX outputs via CenterNet 3x3 max-pool peak detection,
 * sigmoid scoring, top-k filtering, and box + orientation decoding.
 *
 * Exact JS parity with `tmp-train/mvd/prose_layout_head.py:decode_prose_boxes()`.
 * Supports both native `ProseLayoutHead` outputs (`prose_heatmap` + `prose_boxes_norm`
 * + `prose_orient`) and CenterNet `size`/`offset` outputs (`prose_heatmap` +
 * `prose_size` + `prose_offset` + `prose_orient`), in either NCHW or NHWC layout.
 */
export function decodeProseLayoutOutputs(
  outputs: Record<string, ProseTensorLike | null | undefined>,
  opts: DecodeProseLayoutOptions = {},
): DecodedProseDetection[] {
  if (!outputs || typeof outputs !== 'object') return [];
  const hmTensor = unwrapTensor(outputs.prose_heatmap ?? outputs.heatmap ?? null);
  if (!hmTensor) return [];

  const scoreThresh = Number(opts.scoreThresh ?? 0.35);
  const topk = Math.max(1, Number(opts.topk ?? 64) | 0);
  const batchIdx = Math.max(0, Number(opts.batchIndex ?? 0) | 0);
  const stride = Number(opts.stride ?? 8);
  const sizeSpace = opts.sizeSpace ?? 'grid';

  let numCls: number;
  let h8: number;
  let w8: number;
  let hmBase = 0;
  if (hmTensor.dims.length === 4) {
    const bsz = hmTensor.dims[0];
    if (batchIdx >= bsz) return [];
    numCls = hmTensor.dims[1];
    h8 = hmTensor.dims[2];
    w8 = hmTensor.dims[3];
    hmBase = batchIdx * numCls * h8 * w8;
  } else if (hmTensor.dims.length === 3) {
    numCls = hmTensor.dims[0];
    h8 = hmTensor.dims[1];
    w8 = hmTensor.dims[2];
  } else {
    return [];
  }

  const hw = h8 * w8;
  const totalCells = numCls * hw;
  if (totalCells <= 0) return [];

  // Sigmoid probabilities for the selected batch item
  const probs = new Float32Array(totalCells);
  const hmData = hmTensor.data;
  for (let i = 0; i < totalCells; i++) {
    probs[i] = sigmoid(Number(hmData[hmBase + i]));
  }

  // 3x3 max-pool peak detection (stride=1, padding=1 with 0-padding; ties kept)
  const peaks: Array<{ sc: number; clsIdx: number; cy: number; cx: number; flatIdx: number }> = [];
  for (let c = 0; c < numCls; c++) {
    const cOff = c * hw;
    for (let y = 0; y < h8; y++) {
      const yMin = y > 0 ? y - 1 : 0;
      const yMax = y + 1 < h8 ? y + 1 : h8 - 1;
      const rowOff = cOff + y * w8;
      for (let x = 0; x < w8; x++) {
        const p = probs[rowOff + x];
        if (p < scoreThresh) continue;
        const xMin = x > 0 ? x - 1 : 0;
        const xMax = x + 1 < w8 ? x + 1 : w8 - 1;
        let isPeak = true;
        for (let ny = yMin; ny <= yMax && isPeak; ny++) {
          const nRow = cOff + ny * w8;
          for (let nx = xMin; nx <= xMax; nx++) {
            if (probs[nRow + nx] > p) {
              isPeak = false;
              break;
            }
          }
        }
        if (isPeak) {
          peaks.push({
            sc: p,
            clsIdx: c,
            cy: y,
            cx: x,
            flatIdx: rowOff + x,
          });
        }
      }
    }
  }

  if (peaks.length === 0) return [];
  peaks.sort((a, b) => (b.sc - a.sc) || (a.flatIdx - b.flatIdx));
  const keepCount = Math.min(topk, peaks.length);

  const boxesNormTensor = unwrapTensor(
    outputs.prose_boxes_norm ?? outputs.boxes_norm ?? outputs.prose_boxes ?? null,
  );
  const sizeTensor = unwrapTensor(outputs.prose_size ?? outputs.size ?? null);
  const offsetTensor = unwrapTensor(outputs.prose_offset ?? outputs.offset ?? null);
  const orientTensor = unwrapTensor(
    outputs.prose_orient ?? outputs.prose_orient_logits ?? outputs.orient_logits ?? null,
  );

  const hContentPx = Math.max(1, Number(opts.contentHwPx?.[0] ?? h8 * stride));
  const wContentPx = Math.max(1, Number(opts.contentHwPx?.[1] ?? w8 * stride));

  const dets: DecodedProseDetection[] = [];
  for (let i = 0; i < keepCount; i++) {
    const pk = peaks[i];
    const clsName = PROSE_CLASSES[pk.clsIdx] ?? `class_${pk.clsIdx}`;

    // Orientation decoding ({0, 90, 270})
    let orientIdx = 0;
    if (orientTensor) {
      let bestVal = -Infinity;
      for (let k = 0; k < ORIENTATION_CLASSES.length; k++) {
        const v = readSpatialChannel(
          orientTensor,
          batchIdx,
          k,
          pk.cy,
          pk.cx,
          h8,
          w8,
          ORIENTATION_CLASSES.length,
        );
        if (v > bestVal) {
          bestVal = v;
          orientIdx = k;
        }
      }
    }
    const orientationDeg = ORIENTATION_CLASSES[orientIdx] ?? 0;

    // Box decoding -> content-normalized [x0, y0, x1, y1]
    let bbox: BBox;
    if (boxesNormTensor) {
      const x0 = readSpatialChannel(boxesNormTensor, batchIdx, 0, pk.cy, pk.cx, h8, w8, 4);
      const y0 = readSpatialChannel(boxesNormTensor, batchIdx, 1, pk.cy, pk.cx, h8, w8, 4);
      const x1 = readSpatialChannel(boxesNormTensor, batchIdx, 2, pk.cy, pk.cx, h8, w8, 4);
      const y1 = readSpatialChannel(boxesNormTensor, batchIdx, 3, pk.cy, pk.cx, h8, w8, 4);
      bbox = [clamp01(x0), clamp01(y0), clamp01(x1), clamp01(y1)];
    } else if (sizeTensor) {
      const dx = offsetTensor
        ? readSpatialChannel(offsetTensor, batchIdx, 0, pk.cy, pk.cx, h8, w8, 2)
        : 0;
      const dy = offsetTensor
        ? readSpatialChannel(offsetTensor, batchIdx, 1, pk.cy, pk.cx, h8, w8, 2)
        : 0;
      const bw = Math.max(0, readSpatialChannel(sizeTensor, batchIdx, 0, pk.cy, pk.cx, h8, w8, 2));
      const bh = Math.max(0, readSpatialChannel(sizeTensor, batchIdx, 1, pk.cy, pk.cx, h8, w8, 2));
      const cxPx = (pk.cx + 0.5 + dx) * stride;
      const cyPx = (pk.cy + 0.5 + dy) * stride;
      if (sizeSpace === 'norm') {
        const cxN = cxPx / wContentPx;
        const cyN = cyPx / hContentPx;
        bbox = [
          clamp01(cxN - bw * 0.5),
          clamp01(cyN - bh * 0.5),
          clamp01(cxN + bw * 0.5),
          clamp01(cyN + bh * 0.5),
        ];
      } else {
        const bwPx = sizeSpace === 'px' ? bw : bw * stride;
        const bhPx = sizeSpace === 'px' ? bh : bh * stride;
        bbox = [
          clamp01((cxPx - bwPx * 0.5) / wContentPx),
          clamp01((cyPx - bhPx * 0.5) / hContentPx),
          clamp01((cxPx + bwPx * 0.5) / wContentPx),
          clamp01((cyPx + bhPx * 0.5) / hContentPx),
        ];
      }
    } else {
      bbox = [
        clamp01((pk.cx * stride) / wContentPx),
        clamp01((pk.cy * stride) / hContentPx),
        clamp01(((pk.cx + 1) * stride) / wContentPx),
        clamp01(((pk.cy + 1) * stride) / hContentPx),
      ];
    }

    dets.push({
      cls: clsName,
      class_name: clsName,
      cls_idx: pk.clsIdx,
      orientation_deg: orientationDeg,
      bbox,
      conf: pk.sc,
      score: pk.sc,
      is_boilerplate: BOILERPLATE_CLASSES.has(clsName),
    });
  }
  return dets;
}

const L3_TAG_TO_CLS: Record<string, string> = {
  '<tempo>': 'tempo_prose',
  '<dir>': 'verbal_directive_comment',
  '<reh>': 'section_header',
  '<part_name>': 'part_label',
};

const LYR_AFFIX_MAP: Record<string, string> = {
  'lyr-beg': 'begin',
  'lyr-mid': 'middle',
  'lyr-end': 'end',
  'lyr-ext': 'single',
};

function isLyricOpenTag(tok: string): boolean {
  return tok === '<sys_lyr>' || (tok.startsWith('<sys_lyr:') && tok.endsWith('>'));
}

function parseLyricTagVerse(openTok: string): number | null {
  if (openTok.startsWith('<sys_lyr:') && openTok.endsWith('>')) {
    let inner = openTok.slice('<sys_lyr:'.length, -1).trim();
    if (inner.startsWith('v=')) inner = inner.slice(2);
    else if (inner.startsWith('v')) inner = inner.slice(1);
    if (/^\d+$/.test(inner) && Number(inner) >= 1) return Number(inner);
  }
  return null;
}

const L3_COMPAT_CLASSES: Record<string, Set<string>> = {
  tempo_prose: new Set(['tempo_prose', 'verbal_directive_comment']),
  verbal_directive_comment: new Set(['verbal_directive_comment', 'tempo_prose', 'section_header']),
  section_header: new Set(['section_header', 'verbal_directive_comment']),
  part_label: new Set(['part_label']),
  lyric_block: new Set(['lyric_block']),
};

function clamp01(v: number): number {
  const n = Number(v);
  if (n <= 0) return 0;
  if (n >= 1) return 1;
  return n;
}

function clampBbox(b: readonly number[]): BBox {
  return [clamp01(b[0]), clamp01(b[1]), clamp01(b[2]), clamp01(b[3])];
}

function boxArea(b: BBox): number {
  return Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
}

function boxInter(a: BBox, b: BBox): number {
  const ix0 = Math.max(a[0], b[0]);
  const iy0 = Math.max(a[1], b[1]);
  const ix1 = Math.min(a[2], b[2]);
  const iy1 = Math.min(a[3], b[3]);
  return Math.max(0, ix1 - ix0) * Math.max(0, iy1 - iy0);
}

function boxIou(a: BBox, b: BBox): number {
  const inter = boxInter(a, b);
  if (inter <= 0) return 0;
  const union = boxArea(a) + boxArea(b) - inter;
  return union > 1e-12 ? inter / union : 0;
}

function boxContainment(a: BBox, b: BBox): number {
  const inter = boxInter(a, b);
  if (inter <= 0) return 0;
  const minArea = Math.min(boxArea(a), boxArea(b));
  return minArea > 1e-12 ? inter / minArea : 0;
}

function xIou(a: BBox, b: BBox): number {
  const ix0 = Math.max(a[0], b[0]);
  const ix1 = Math.min(a[2], b[2]);
  const inter = Math.max(0, ix1 - ix0);
  if (inter <= 0) return 0;
  const ux0 = Math.min(a[0], b[0]);
  const ux1 = Math.max(a[2], b[2]);
  return inter / Math.max(1e-12, ux1 - ux0);
}

function yGap(a: BBox, b: BBox): number {
  if (a[3] < b[1]) return b[1] - a[3];
  if (b[3] < a[1]) return a[1] - b[3];
  return 0;
}

function isBandProseInput(item: BandProseInput | RawProseRegionInput): item is BandProseInput {
  return (
    typeof item === 'object' &&
    item !== null &&
    'boxes' in item &&
    Array.isArray(item.boxes) &&
    'y_range_norm' in item &&
    Array.isArray(item.y_range_norm)
  );
}

function flattenBandBoxes(
  bands: ReadonlyArray<BandProseInput | RawProseRegionInput>,
): FlattenedProseBox[] {
  const flat: FlattenedProseBox[] = [];
  if (!Array.isArray(bands)) return flat;
  for (let bandIdx = 0; bandIdx < bands.length; bandIdx++) {
    const item = bands[bandIdx];
    if (isBandProseInput(item)) {
      const by0 = Number(item.y_range_norm[0]);
      const by1 = Number(item.y_range_norm[1]);
      const spanY = by1 - by0;
      for (const raw of item.boxes) {
        const [bx0, ly0, bx1, ly1] = raw.bbox;
        const clsName = String(raw.cls);
        flat.push({
          cls: clsName,
          orientation_deg: Number(raw.orientation_deg ?? 0),
          bbox: [clamp01(bx0), clamp01(by0 + ly0 * spanY), clamp01(bx1), clamp01(by0 + ly1 * spanY)],
          conf: Number(raw.conf ?? 1.0),
          is_boilerplate: BOILERPLATE_CLASSES.has(clsName),
          _band_idx: bandIdx,
        });
      }
    } else if (item && Array.isArray(item.bbox)) {
      const clsName = String(item.cls);
      const entry: FlattenedProseBox = {
        cls: clsName,
        orientation_deg: Number(item.orientation_deg ?? 0),
        bbox: clampBbox(item.bbox),
        conf: Number(item.conf ?? 1.0),
        is_boilerplate: BOILERPLATE_CLASSES.has(clsName),
        _band_idx: item._band_idx ?? null,
      };
      if (item.omr_draft !== undefined && clsName !== 'lyric_block') entry.omr_draft = item.omr_draft;
      if (item.musical_anchor !== undefined) entry.musical_anchor = item.musical_anchor;
      flat.push(entry);
    }
  }
  return flat;
}

function seamUnionBoxes(
  boxes: readonly FlattenedProseBox[],
  seamXIou = 0.6,
  seamYGap = 0.02,
): FlattenedProseBox[] {
  let merged: FlattenedProseBox[] = boxes.map((b) => ({
    ...b,
    bbox: [b.bbox[0], b.bbox[1], b.bbox[2], b.bbox[3]] as BBox,
  }));
  let changed = true;
  while (changed) {
    changed = false;
    const out: FlattenedProseBox[] = [];
    const used = new Array<boolean>(merged.length).fill(false);
    for (let i = 0; i < merged.length; i++) {
      if (used[i]) continue;
      const cur = merged[i];
      used[i] = true;
      for (let j = i + 1; j < merged.length; j++) {
        if (used[j]) continue;
        const other = merged[j];
        if (cur.cls !== other.cls || cur.orientation_deg !== other.orientation_deg) continue;
        if (cur._band_idx !== null && other._band_idx !== null && cur._band_idx === other._band_idx) continue;
        if (xIou(cur.bbox, other.bbox) >= seamXIou && yGap(cur.bbox, other.bbox) <= seamYGap) {
          cur.bbox = [
            Math.min(cur.bbox[0], other.bbox[0]),
            Math.min(cur.bbox[1], other.bbox[1]),
            Math.max(cur.bbox[2], other.bbox[2]),
            Math.max(cur.bbox[3], other.bbox[3]),
          ];
          cur.conf = Math.max(cur.conf, other.conf);
          cur._band_idx = null;
          used[j] = true;
          changed = true;
        }
      }
      out.push(cur);
    }
    merged = out;
  }
  return merged;
}

function classAwareNms(boxes: readonly FlattenedProseBox[], nmsIou = 0.45): FlattenedProseBox[] {
  const byGroup = new Map<string, FlattenedProseBox[]>();
  for (const b of boxes) {
    const key = `${b.cls}:${b.orientation_deg}`;
    let grp = byGroup.get(key);
    if (!grp) {
      grp = [];
      byGroup.set(key, grp);
    }
    grp.push(b);
  }
  const kept: FlattenedProseBox[] = [];
  for (const group of byGroup.values()) {
    group.sort((a, b) => (b.conf - a.conf) || (a.bbox[1] - b.bbox[1]) || (a.bbox[0] - b.bbox[0]));
    const suppressed = new Array<boolean>(group.length).fill(false);
    for (let i = 0; i < group.length; i++) {
      if (suppressed[i]) continue;
      kept.push(group[i]);
      for (let j = i + 1; j < group.length; j++) {
        if (!suppressed[j] && boxIou(group[i].bbox, group[j].bbox) >= nmsIou) {
          suppressed[j] = true;
        }
      }
    }
  }
  return kept;
}

function lookupStat<T>(
  map: Record<string | number, T> | null | undefined,
  idx: number | null | undefined,
): T | null {
  if (!map || idx === null || idx === undefined) return null;
  if (Object.prototype.hasOwnProperty.call(map, idx)) return map[idx];
  const s = String(idx);
  if (Object.prototype.hasOwnProperty.call(map, s)) return map[s];
  return null;
}

function extractLayer3Regions(tokens: readonly string[], caXyStats: CaXyStats | null): OcrRegion[] {
  if (!Array.isArray(tokens) || tokens.length === 0) return [];
  const notesMap = caXyStats?.notes ?? {};
  const spansMap = caXyStats?.spans ?? {};
  const l3Regions: OcrRegion[] = [];
  let sysIdx = 0;
  let measure = 1;
  let spanIdx = 0;
  let i = 0;

  while (i < tokens.length) {
    const tok = tokens[i];
    if (tok === '<sys>') {
      sysIdx += 1;
      i += 1;
      continue;
    }
    if (tok.startsWith('bar') && tok !== 'bar-rest') {
      measure += 1;
      i += 1;
      continue;
    }

    if (Object.prototype.hasOwnProperty.call(L3_TAG_TO_CLS, tok) || isLyricOpenTag(tok)) {
      const openTok = tok;
      let j = i + 1;
      const body: string[] = [];
      while (j < tokens.length && tokens[j] !== '</text_span>') {
        body.push(tokens[j]);
        j += 1;
      }
      const spanStat = lookupStat(spansMap, spanIdx);
      spanIdx += 1;
      i = j < tokens.length ? j + 1 : tokens.length;

      if (isLyricOpenTag(openTok)) {
        let verse = parseLyricTagVerse(openTok) ?? 1;
        let k = 0;
        if (body.length > 0 && /^v=?\d+$/.test(body[0])) {
          verse = Number(body[0].replace(/^v=?/, ''));
          k = 1;
        }
        const partitions = new Map<
          string,
          { sSys: number; sStaff: number; verse: number; syls: LyricSyllableAnchor[] }
        >();

        while (k < body.length) {
          if (/^v=?\d+$/.test(body[k])) {
            verse = Number(body[k].replace(/^v=?/, ''));
            k += 1;
            continue;
          }
          if (/^@\d+$/.test(body[k])) {
            const nidx = Number(body[k].slice(1));
            k += 1;
            let affix: string | null = null;
            while (k < body.length && !/^@\d+$/.test(body[k]) && !/^v=?\d+$/.test(body[k])) {
              const pt = body[k];
              if (Object.prototype.hasOwnProperty.call(LYR_AFFIX_MAP, pt)) {
                if (pt !== 'lyr-ext' || affix === null) {
                  affix = LYR_AFFIX_MAP[pt];
                }
              }
              k += 1;
            }
            const nstat = lookupStat(notesMap, nidx) ?? {};
            const sSys = Number(nstat.system_index ?? sysIdx);
            const sStaff = Number(nstat.staff_index ?? 0);
            const pkey = `${sSys}:${sStaff}:${verse}`;

            let part = partitions.get(pkey);
            if (!part) {
              part = { sSys, sStaff, verse, syls: [] };
              partitions.set(pkey, part);
            }
            part.syls.push({
              note_index: nidx,
              measure: Number(nstat.measure ?? Math.max(1, measure - 1)),
              beat_num: Number(nstat.beat_num ?? 0),
              beat_den: Number(nstat.beat_den ?? 1),
              x_norm: Number(nstat.E_x ?? 0.0),
              syllable_affix: affix ?? 'single',
            });
          } else {
            k += 1;
          }
        }

        for (const { sSys, sStaff, verse: sVerse, syls } of partitions.values()) {
          let bbox: BBox;
          if (spanStat && Array.isArray(spanStat.norm_bbox)) {
            bbox = clampBbox(spanStat.norm_bbox);
          } else {
            const xs = syls.map((s) => s.x_norm);
            bbox = [
              xs.length ? clamp01(Math.min(...xs) - 0.02) : 0,
              0,
              xs.length ? clamp01(Math.max(...xs) + 0.05) : 1,
              0.05,
            ];
          }
          l3Regions.push({
            cls: 'lyric_block',
            orientation_deg: 0,
            bbox,
            conf: Number(spanStat?.conf ?? 0.9),
            is_boilerplate: false,
            musical_anchor: {
              system_index: sSys,
              staff_index: sStaff,
              verse: sVerse,
              syllables: syls,
            },
          });
        }
      } else {
        const clsName = L3_TAG_TO_CLS[openTok];
        let anchorNidx: number | null = null;
        const textParts: string[] = [];
        for (const bt of body) {
          if (/^@\d+$/.test(bt) && anchorNidx === null) {
            anchorNidx = Number(bt.slice(1));
          } else {
            textParts.push(bt);
          }
        }
        const draft = textParts.join(' ').trim();
        const nstat = anchorNidx !== null ? lookupStat(notesMap, anchorNidx) : null;
        let bbox: BBox;
        if (spanStat && Array.isArray(spanStat.norm_bbox)) {
          bbox = clampBbox(spanStat.norm_bbox);
        } else if (nstat) {
          const ex = Number(nstat.E_x ?? 0.1);
          const ey = Number(nstat.E_y ?? 0.1);
          bbox = [clamp01(ex - 0.05), clamp01(ey - 0.03), clamp01(ex + 0.1), clamp01(ey + 0.02)];
        } else {
          bbox = [0, 0, 0.1, 0.05];
        }
        l3Regions.push({
          cls: clsName,
          orientation_deg: 0,
          bbox,
          conf: Number(spanStat?.conf ?? 0.9),
          is_boilerplate: false,
          omr_draft: draft,
          musical_anchor: {
            part_id: String(nstat?.part_id ?? 'P1'),
            measure: Number(nstat?.measure ?? Math.max(1, measure - 1)),
            beat_num: Number(nstat?.beat_num ?? 0),
            beat_den: Number(nstat?.beat_den ?? 1),
            tag: openTok,
          },
        });
      }
      continue;
    }
    i += 1;
  }
  return l3Regions;
}

function dedupAgainstLayer3(
  headBoxes: readonly FlattenedProseBox[],
  l3Regions: readonly OcrRegion[],
  l3Iou = 0.35,
  l3Containment = 0.6,
): OcrRegion[] {
  const out: OcrRegion[] = [];
  const matchedL3 = new Array<boolean>(l3Regions.length).fill(false);

  for (const hb of headBoxes) {
    let bestJ = -1;
    let bestScore = 0;
    const compat = L3_COMPAT_CLASSES[hb.cls] ?? new Set<string>([hb.cls]);
    for (let j = 0; j < l3Regions.length; j++) {
      if (matchedL3[j] || !compat.has(l3Regions[j].cls)) continue;
      const iou = boxIou(hb.bbox, l3Regions[j].bbox);
      const cont = boxContainment(hb.bbox, l3Regions[j].bbox);
      if (iou >= l3Iou || cont >= l3Containment) {
        const score = Math.max(iou, cont);
        if (score > bestScore) {
          bestScore = score;
          bestJ = j;
        }
      }
    }
    const clean: OcrRegion = {
      cls: hb.cls,
      orientation_deg: hb.orientation_deg,
      bbox: hb.bbox,
      conf: hb.conf,
      is_boilerplate: hb.is_boilerplate,
    };
    if (hb.omr_draft !== undefined && hb.cls !== 'lyric_block') clean.omr_draft = hb.omr_draft;
    if (hb.musical_anchor !== undefined) clean.musical_anchor = hb.musical_anchor;
    if (bestJ >= 0) {
      matchedL3[bestJ] = true;
      const l3 = l3Regions[bestJ];
      clean.musical_anchor = l3.musical_anchor;
      if (l3.omr_draft !== undefined && clean.cls !== 'lyric_block') clean.omr_draft = l3.omr_draft;
      clean.conf = Math.max(clean.conf, l3.conf);
    }
    out.push(clean);
  }

  for (let j = 0; j < l3Regions.length; j++) {
    if (!matchedL3[j]) out.push(l3Regions[j]);
  }

  out.sort((a, b) => (a.bbox[1] - b.bbox[1]) || (a.bbox[0] - b.bbox[0]) || a.cls.localeCompare(b.cls));
  return out;
}

export function emitOcrRegions(
  bands: ReadonlyArray<BandProseInput | RawProseRegionInput>,
  tokens: readonly string[] = [],
  caXyStats: CaXyStats | null = null,
  contentHwPx: readonly [number, number] | null = null,
  opts: EmitOcrRegionsOptions = {},
): OcrRegion[] {
  void contentHwPx;
  const seamXIou = opts.seamXIou ?? 0.6;
  const seamYGap = opts.seamYGap ?? 0.02;
  const nmsIou = opts.nmsIou ?? 0.45;
  const l3Iou = opts.l3Iou ?? 0.35;
  const l3Containment = opts.l3Containment ?? 0.6;

  const flat = flattenBandBoxes(bands);
  const unioned = seamUnionBoxes(flat, seamXIou, seamYGap);
  const nmsKept = classAwareNms(unioned, nmsIou);
  const l3Regions = extractLayer3Regions(tokens, caXyStats);
  return dedupAgainstLayer3(nmsKept, l3Regions, l3Iou, l3Containment);
}

function cropRgba(
  image: RgbaImageLike,
  bbox: readonly number[] | null | undefined,
): { data: Uint8ClampedArray; width: number; height: number } {
  const { data, width, height } = image;
  if (!bbox) return { data: new Uint8ClampedArray(data), width, height };
  const x0 = Math.max(0, Math.min(width, Math.round(bbox[0] * width)));
  const y0 = Math.max(0, Math.min(height, Math.round(bbox[1] * height)));
  const x1 = Math.max(x0 + 1, Math.min(width, Math.round(bbox[2] * width)));
  const y1 = Math.max(y0 + 1, Math.min(height, Math.round(bbox[3] * height)));
  const cw = x1 - x0;
  const ch = y1 - y0;
  const out = new Uint8ClampedArray(cw * ch * 4);
  for (let y = 0; y < ch; y++) {
    const srcStart = ((y0 + y) * width + x0) * 4;
    out.set(data.subarray(srcStart, srcStart + cw * 4), y * cw * 4);
  }
  return { data: out, width: cw, height: ch };
}

function rotateRgbaUpright(
  img: { data: Uint8ClampedArray; width: number; height: number },
  orientationDeg: number,
): { data: Uint8ClampedArray; width: number; height: number } {
  const deg = ((Math.round(orientationDeg) % 360) + 360) % 360;
  const { data, width, height } = img;
  if (deg === 90) {
    // Inverse of 90 deg CW: rot90 CCW -> dstY = width - 1 - x, dstX = y
    const outW = height;
    const outH = width;
    const out = new Uint8ClampedArray(outW * outH * 4);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const dstY = width - 1 - x;
        const dstX = y;
        const s = (y * width + x) * 4;
        const d = (dstY * outW + dstX) * 4;
        out[d] = data[s];
        out[d + 1] = data[s + 1];
        out[d + 2] = data[s + 2];
        out[d + 3] = data[s + 3];
      }
    }
    return { data: out, width: outW, height: outH };
  }
  if (deg === 270) {
    // Inverse of 270 deg CW: rot90 CW -> dstY = x, dstX = height - 1 - y
    const outW = height;
    const outH = width;
    const out = new Uint8ClampedArray(outW * outH * 4);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const dstY = x;
        const dstX = height - 1 - y;
        const s = (y * width + x) * 4;
        const d = (dstY * outW + dstX) * 4;
        out[d] = data[s];
        out[d + 1] = data[s + 1];
        out[d + 2] = data[s + 2];
        out[d + 3] = data[s + 3];
      }
    }
    return { data: out, width: outW, height: outH };
  }
  return { data: new Uint8ClampedArray(data), width, height };
}

function estimate5LineCombConf(ink: Uint8Array, width: number, height: number, spPx: number): number {
  if (height < Math.round(4 * spPx) + 2 || width < 8 || spPx <= 1) return 0;
  const rowDensity = new Float32Array(height);
  for (let y = 0; y < height; y++) {
    let cnt = 0;
    const off = y * width;
    for (let x = 0; x < width; x++) cnt += ink[off + x];
    rowDensity[y] = cnt / width;
  }
  const maxY0 = height - 1 - Math.round(4 * spPx);
  let best = 0;
  for (let y0 = 0; y0 <= maxY0; y0++) {
    let lineSum = 0;
    let valleySum = 0;
    for (let k = 0; k < 5; k++) {
      const yr = Math.min(height - 1, Math.max(0, Math.round(y0 + k * spPx)));
      let peak = rowDensity[yr];
      if (yr > 0 && rowDensity[yr - 1] > peak) peak = rowDensity[yr - 1];
      if (yr + 1 < height && rowDensity[yr + 1] > peak) peak = rowDensity[yr + 1];
      lineSum += peak;
      if (k < 4) {
        const yv = Math.min(height - 1, Math.max(0, Math.round(y0 + (k + 0.5) * spPx)));
        valleySum += rowDensity[yv];
      }
    }
    const sc = lineSum / 5 - valleySum / 4;
    if (sc > best) best = sc;
  }
  return Math.max(0, Math.min(1, best));
}

export function extractCleanOcrCrop(
  image: RgbaImageLike,
  region: { bbox?: BBox | readonly number[] | null; orientation_deg?: number } | null = null,
  spPx = 12.0,
  opts: ExtractCleanOcrCropOptions = {},
): CleanOcrCropResult {
  const cropped = cropRgba(image, region?.bbox ?? null);
  const orient = opts.orientationDeg ?? region?.orientation_deg ?? 0;
  const upright = rotateRgbaUpright(cropped, orient);
  const { data, width, height } = upright;
  const inkThresh = opts.inkThresh ?? 160;

  const ink = new Uint8Array(width * height);
  let inkCount = 0;
  let bgSum = 0;
  let bgCount = 0;
  for (let i = 0; i < width * height; i++) {
    const p = i * 4;
    const g = (data[p] + data[p + 1] + data[p + 2]) / 3;
    if (g < inkThresh) {
      ink[i] = 1;
      inkCount += 1;
    } else {
      bgSum += g;
      bgCount += 1;
    }
  }

  const effCombConf = opts.combConf !== undefined && opts.combConf !== null
    ? Number(opts.combConf)
    : estimate5LineCombConf(ink, width, height, spPx);

  let staffLinesRemoved = false;
  if (effCombConf >= 0.25 && inkCount > 0) {
    const maxVRun = Math.max(2, Math.round(0.32 * spPx));
    const minHRun = Math.max(10, Math.round(2.0 * spPx));

    // 1D horizontal opening mask
    const hOpen = new Uint8Array(width * height);
    let anyH = false;
    for (let y = 0; y < height; y++) {
      const off = y * width;
      let x = 0;
      while (x < width) {
        if (!ink[off + x]) {
          x += 1;
          continue;
        }
        const s = x;
        while (x < width && ink[off + x]) x += 1;
        if (x - s >= minHRun) {
          hOpen.fill(1, off + s, off + x);
          anyH = true;
        }
      }
    }

    if (anyH) {
      const vRun = new Int32Array(width * height);
      for (let x = 0; x < width; x++) {
        let y = 0;
        while (y < height) {
          if (!ink[y * width + x]) {
            y += 1;
            continue;
          }
          const s = y;
          while (y < height && ink[y * width + x]) y += 1;
          const len = y - s;
          for (let yy = s; yy < y; yy++) vRun[yy * width + x] = len;
        }
      }

      const bgVal = bgCount > 0 ? Math.round(bgSum / bgCount) : 255;
      for (let i = 0; i < width * height; i++) {
        if (hOpen[i] && vRun[i] > 0 && vRun[i] <= maxVRun) {
          const p = i * 4;
          data[p] = bgVal;
          data[p + 1] = bgVal;
          data[p + 2] = bgVal;
          staffLinesRemoved = true;
        }
      }
    }
  }

  let preserved = 0;
  let expected = 0;
  if (Array.isArray(opts.expectedPreserveCoords)) {
    expected = opts.expectedPreserveCoords.length;
    for (const [y, x] of opts.expectedPreserveCoords) {
      const p = (y * width + x) * 4;
      const g = (data[p] + data[p + 1] + data[p + 2]) / 3;
      if (g < inkThresh) preserved += 1;
    }
  }

  return {
    data,
    width,
    height,
    upright_deg: 0,
    comb_conf: effCombConf,
    staff_lines_removed: staffLinesRemoved,
    crossbar_pixels_preserved: preserved,
    expected_crossbar_pixels: expected,
  };
}
