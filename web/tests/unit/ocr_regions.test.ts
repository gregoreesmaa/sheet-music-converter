import { describe, it, expect } from 'vitest';
import {
  PROSE_CLASSES,
  ORIENTATION_CLASSES,
  decodeProseLayoutOutputs,
  emitOcrRegions,
  extractCleanOcrCrop,
} from '../../ocr_regions.js';

interface ProsePeakSpec {
  clsIdx?: number;
  cls?: string;
  cy: number;
  cx: number;
  logit: number;
  neighborLogit?: number;
  bbox?: [number, number, number, number];
  size?: [number, number];
  offset?: [number, number];
  orientation_deg?: number;
}

function makeNativeOutputs({
  h8 = 8,
  w8 = 10,
  numCls = PROSE_CLASSES.length,
  peaks = [] as ProsePeakSpec[],
  layout = 'nhwc' as 'nhwc' | 'nchw',
  dims3d = false,
  batchSize = 1,
  batchIndex = 0,
  useShapeProp = false,
  aliasKeys = false,
  includeOrient = true,
  defaultFill = -6.0,
} = {}) {
  const hw = h8 * w8;
  const hm = new Float32Array(batchSize * numCls * hw).fill(defaultFill);
  const boxesNorm = new Float32Array(batchSize * hw * 4);
  const orientLogits = new Float32Array(batchSize * hw * 3);

  const hmBatchOff = batchIndex * numCls * hw;
  const boxBatchOff = batchIndex * hw * 4;
  const orientBatchOff = batchIndex * hw * 3;

  for (const pk of peaks) {
    const c = pk.clsIdx !== undefined ? pk.clsIdx : PROSE_CLASSES.indexOf(pk.cls ?? 'title');
    hm[hmBatchOff + c * hw + pk.cy * w8 + pk.cx] = pk.logit;
    if (pk.neighborLogit !== undefined && pk.cx + 1 < w8) {
      hm[hmBatchOff + c * hw + pk.cy * w8 + (pk.cx + 1)] = pk.neighborLogit;
    }

    const bbox = pk.bbox ?? [0.1, 0.2, 0.5, 0.4];
    const cell = pk.cy * w8 + pk.cx;
    if (layout === 'nhwc') {
      const bOff = boxBatchOff + cell * 4;
      boxesNorm[bOff] = bbox[0];
      boxesNorm[bOff + 1] = bbox[1];
      boxesNorm[bOff + 2] = bbox[2];
      boxesNorm[bOff + 3] = bbox[3];
    } else {
      for (let k = 0; k < 4; k++) {
        boxesNorm[boxBatchOff + k * hw + cell] = bbox[k];
      }
    }

    const oIdx = ORIENTATION_CLASSES.indexOf(pk.orientation_deg ?? 0);
    if (layout === 'nhwc') {
      const oOff = orientBatchOff + cell * 3;
      orientLogits[oOff] = -2.0;
      orientLogits[oOff + 1] = -2.0;
      orientLogits[oOff + 2] = -2.0;
      orientLogits[oOff + (oIdx >= 0 ? oIdx : 0)] = 4.0;
    } else {
      for (let k = 0; k < 3; k++) {
        orientLogits[orientBatchOff + k * hw + cell] = k === (oIdx >= 0 ? oIdx : 0) ? 4.0 : -2.0;
      }
    }
  }

  const wrap = (data: Float32Array, dims: number[]) =>
    useShapeProp ? { data, shape: dims } : { data, dims };

  const hmDims = dims3d ? [numCls, h8, w8] : [batchSize, numCls, h8, w8];
  const boxDims = dims3d
    ? (layout === 'nhwc' ? [h8, w8, 4] : [4, h8, w8])
    : (layout === 'nhwc' ? [batchSize, h8, w8, 4] : [batchSize, 4, h8, w8]);
  const orientDims = dims3d
    ? (layout === 'nhwc' ? [h8, w8, 3] : [3, h8, w8])
    : (layout === 'nhwc' ? [batchSize, h8, w8, 3] : [batchSize, 3, h8, w8]);

  const out: Record<string, { data: Float32Array; dims?: number[]; shape?: number[] }> = {};
  if (aliasKeys) {
    out.heatmap = wrap(hm, hmDims);
    out.boxes_norm = wrap(boxesNorm, boxDims);
    if (includeOrient) out.orient_logits = wrap(orientLogits, orientDims);
  } else {
    out.prose_heatmap = wrap(hm, hmDims);
    out.prose_boxes_norm = wrap(boxesNorm, boxDims);
    if (includeOrient) out.prose_orient = wrap(orientLogits, orientDims);
  }
  return out;
}

function makeSizeOffsetOutputs({
  h8 = 10,
  w8 = 10,
  peaks = [] as ProsePeakSpec[],
  includeOffset = true,
  includeOrient = true,
  aliasKeys = false,
  layout = 'nchw' as 'nchw' | 'nhwc',
} = {}) {
  const numCls = PROSE_CLASSES.length;
  const hw = h8 * w8;
  const hm = new Float32Array(numCls * hw).fill(-6.0);
  const size = new Float32Array(2 * hw);
  const offset = new Float32Array(2 * hw);
  const orient = new Float32Array(3 * hw);

  for (const pk of peaks) {
    const c = pk.clsIdx !== undefined ? pk.clsIdx : PROSE_CLASSES.indexOf(pk.cls ?? 'title');
    hm[c * hw + pk.cy * w8 + pk.cx] = pk.logit;
    const cell = pk.cy * w8 + pk.cx;
    const sz = pk.size ?? [2, 1];
    const off = pk.offset ?? [0, 0];
    if (layout === 'nchw') {
      size[cell] = sz[0];
      size[hw + cell] = sz[1];
      offset[cell] = off[0];
      offset[hw + cell] = off[1];
      const oIdx = ORIENTATION_CLASSES.indexOf(pk.orientation_deg ?? 0);
      for (let k = 0; k < 3; k++) {
        orient[k * hw + cell] = k === oIdx ? 3.5 : -1.0;
      }
    } else {
      size[cell * 2] = sz[0];
      size[cell * 2 + 1] = sz[1];
      offset[cell * 2] = off[0];
      offset[cell * 2 + 1] = off[1];
      const oIdx = ORIENTATION_CLASSES.indexOf(pk.orientation_deg ?? 0);
      for (let k = 0; k < 3; k++) {
        orient[cell * 3 + k] = k === oIdx ? 3.5 : -1.0;
      }
    }
  }

  const d2 = layout === 'nchw' ? [1, 2, h8, w8] : [1, h8, w8, 2];
  const d3 = layout === 'nchw' ? [1, 3, h8, w8] : [1, h8, w8, 3];

  const out: Record<string, { data: Float32Array; dims: number[] }> = {};
  if (aliasKeys) {
    out.heatmap = { data: hm, dims: [1, numCls, h8, w8] };
    out.size = { data: size, dims: d2 };
    if (includeOffset) out.offset = { data: offset, dims: d2 };
    if (includeOrient) out.prose_orient_logits = { data: orient, dims: d3 };
  } else {
    out.prose_heatmap = { data: hm, dims: [1, numCls, h8, w8] };
    out.prose_size = { data: size, dims: d2 };
    if (includeOffset) out.prose_offset = { data: offset, dims: d2 };
    if (includeOrient) out.prose_orient = { data: orient, dims: d3 };
  }
  return out;
}

function makeStaffImage(spPx = 12.0, { orientationDeg = 0, withCrossbar = true } = {}) {
  const h = 96;
  const w = 180;
  const upright = new Uint8ClampedArray(w * h * 4).fill(255);

  const setBlack = (y: number, x: number) => {
    const idx = (y * w + x) * 4;
    upright[idx] = 0;
    upright[idx + 1] = 0;
    upright[idx + 2] = 0;
    upright[idx + 3] = 255;
  };

  const baseY = 20;
  for (let k = 0; k < 5; k++) {
    const y0 = Math.round(baseY + k * spPx);
    for (let y = y0; y < y0 + 2; y++) {
      for (let x = 10; x < w - 10; x++) setBlack(y, x);
    }
  }

  for (let y = 14; y < 74; y++) {
    for (let x = 60; x < 63; x++) setBlack(y, x);
  }

  const preserveCoords: [number, number][] = [];
  if (withCrossbar) {
    for (let y = 28; y < 30; y++) {
      for (let x = 55; x < 68; x++) {
        setBlack(y, x);
        preserveCoords.push([y, x]);
      }
    }
  }

  const deg = ((orientationDeg % 360) + 360) % 360;
  if (deg === 0) {
    return { image: { data: upright, width: w, height: h }, preserveCoords };
  }

  if (deg === 90) {
    const rotW = h;
    const rotH = w;
    const rotData = new Uint8ClampedArray(rotW * rotH * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const dstY = x;
        const dstX = h - 1 - y;
        const s = (y * w + x) * 4;
        const d = (dstY * rotW + dstX) * 4;
        rotData[d] = upright[s];
        rotData[d + 1] = upright[s + 1];
        rotData[d + 2] = upright[s + 2];
        rotData[d + 3] = upright[s + 3];
      }
    }
    return { image: { data: rotData, width: rotW, height: rotH }, preserveCoords };
  }

  // 270 deg CW (so upright rotation rotates 90 deg CW: dstY = width - 1 - x, dstX = y -> inverse is dstY = h-1-x? Wait: rotateRgbaUpright(270) does dstY = x, dstX = height - 1 - y)
  // So forward 270 deg CW: (y, x) -> (rotY = w - 1 - x, rotX = y) into (rotW = h, rotH = w)
  const rotW = h;
  const rotH = w;
  const rotData = new Uint8ClampedArray(rotW * rotH * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const dstY = w - 1 - x;
      const dstX = y;
      const s = (y * w + x) * 4;
      const d = (dstY * rotW + dstX) * 4;
      rotData[d] = upright[s];
      rotData[d + 1] = upright[s + 1];
      rotData[d + 2] = upright[s + 2];
      rotData[d + 3] = upright[s + 3];
    }
  }
  return { image: { data: rotData, width: rotW, height: rotH }, preserveCoords };
}

describe('ocr_regions constants', () => {
  it('exposes all 11 PROSE_CLASSES and 3 ORIENTATION_CLASSES', () => {
    expect(PROSE_CLASSES).toEqual([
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
    ]);
    expect(ORIENTATION_CLASSES).toEqual([0, 90, 270]);
  });
});

describe('decodeProseLayoutOutputs', () => {
  it('returns [] for null, non-object, missing/empty/malformed tensors, or out-of-range batchIndex', () => {
    expect(decodeProseLayoutOutputs(null as unknown as Record<string, never>)).toEqual([]);
    expect(decodeProseLayoutOutputs('bad' as unknown as Record<string, never>)).toEqual([]);
    expect(decodeProseLayoutOutputs({})).toEqual([]);
    expect(decodeProseLayoutOutputs({ prose_heatmap: null as unknown as { data: Float32Array } })).toEqual([]);
    expect(decodeProseLayoutOutputs({ prose_heatmap: { data: new Float32Array(0), dims: [] } })).toEqual([]);
    expect(decodeProseLayoutOutputs({ prose_heatmap: { data: new Float32Array(4), dims: [2, 2] } })).toEqual([]);
    expect(decodeProseLayoutOutputs({ prose_heatmap: { data: new Float32Array(0), dims: [1, 11, 0, 4] } })).toEqual([]);
    expect(
      decodeProseLayoutOutputs(
        { prose_heatmap: { data: new Float32Array(11 * 4 * 4).fill(-10), dims: [1, 11, 4, 4] } },
        { batchIndex: 1 },
      ),
    ).toEqual([]);
    // All below threshold (sigmoid(-100) === 0, sigmoid(100) === 1 exercised too)
    expect(
      decodeProseLayoutOutputs({
        prose_heatmap: { data: new Float32Array(11 * 4 * 4).fill(-100), dims: [1, 11, 4, 4] },
      }),
    ).toEqual([]);
  });

  it('decodes all 11 prose classes, extreme sigmoid >=80, ties, topk truncation, and unknown class fallback', () => {
    const peaks: ProsePeakSpec[] = PROSE_CLASSES.map((cls: string, idx: number) => ({
      cls,
      cy: Math.floor(idx / 3) * 2,
      cx: (idx % 3) * 3,
      logit: idx === 0 ? 100 : 2.0 + idx * 0.1,
      bbox: [-0.1, 0.1 * idx, 1.2, 0.1 * idx + 0.08],
      orientation_deg: ORIENTATION_CLASSES[idx % 3],
    }));
    // Add an extra 12th class (clsIdx=11) and a tied-score neighbor on class 1
    peaks.push({ clsIdx: 11, cy: 7, cx: 7, logit: 1.5, bbox: [0.2, 0.8, 0.4, 0.9], orientation_deg: 90 });
    peaks.push({ clsIdx: 1, cy: 0, cx: 4, logit: 2.1, bbox: [0.2, 0.2, 0.3, 0.3], orientation_deg: 0 });

    const out = makeNativeOutputs({
      h8: 8,
      w8: 10,
      numCls: 12,
      peaks,
      layout: 'nhwc',
    });

    const allDets = decodeProseLayoutOutputs(out, { scoreThresh: 0.35, topk: 32 });
    expect(allDets.length).toBe(13);
    expect(allDets[0].cls).toBe('title');
    expect(allDets[0].conf).toBe(1); // sigmoid(100) === 1
    expect(allDets[0].bbox.map((v: number) => Number(v.toFixed(4)))).toEqual([0, 0, 1, 0.08]); // clamped [0,1]

    const pageNum = allDets.find((d: { cls: string; is_boilerplate: boolean }) => d.cls === 'page_number');
    expect(pageNum?.is_boilerplate).toBe(true);
    expect(allDets.filter((d: { is_boilerplate: boolean }) => d.is_boilerplate).length).toBe(1);

    const extra = allDets.find((d: { cls_idx: number }) => d.cls_idx === 11);
    expect(extra?.cls).toBe('class_11');
    expect(extra?.class_name).toBe('class_11');

    // Tied peaks at cls 1 (cx=3, cx=4) both kept and ordered by flatIdx ascending
    const cls1 = allDets.filter((d: { cls_idx: number }) => d.cls_idx === 1);
    expect(cls1.length).toBe(2);

    // Top-k truncation
    const top2 = decodeProseLayoutOutputs(out, { scoreThresh: 0.35, topk: 2 });
    expect(top2.length).toBe(2);
  });

  it('supports NCHW, 3D tensors, shape property, batchIndex > 0, alias keys, and missing orient/box tensors', () => {
    // 4D NCHW with batchSize=2, batchIndex=1, aliasKeys, shape prop
    const out4d = makeNativeOutputs({
      h8: 6,
      w8: 6,
      batchSize: 2,
      batchIndex: 1,
      layout: 'nchw',
      useShapeProp: true,
      aliasKeys: true,
      peaks: [
        { cls: 'composer', cy: 2, cx: 2, logit: 3.0, neighborLogit: 1.0, bbox: [0.5, 0.05, 0.9, 0.12], orientation_deg: 270 },
      ],
    });
    const d4 = decodeProseLayoutOutputs(out4d, { batchIndex: 1 });
    expect(d4.length).toBe(1);
    expect(d4[0].cls).toBe('composer');
    expect(d4[0].orientation_deg).toBe(270);
    expect(d4[0].bbox.map((v: number) => Number(v.toFixed(4)))).toEqual([0.5, 0.05, 0.9, 0.12]);

    // 3D [C, H, W] and [H, W, C] without orient tensor
    const out3d = makeNativeOutputs({
      h8: 6,
      w8: 6,
      dims3d: true,
      layout: 'nhwc',
      includeOrient: false,
      peaks: [
        { cls: 'subtitle', cy: 1, cx: 1, logit: 2.5, bbox: [0.2, 0.1, 0.8, 0.15] },
      ],
    });
    const d3 = decodeProseLayoutOutputs(out3d);
    expect(d3.length).toBe(1);
    expect(d3[0].orientation_deg).toBe(0);

    // 3D CHW boxes
    const out3dChw = makeNativeOutputs({
      h8: 6,
      w8: 6,
      dims3d: true,
      layout: 'nchw',
      peaks: [
        { cls: 'section_header', cy: 3, cx: 3, logit: 2.2, bbox: [0.1, 0.3, 0.4, 0.4], orientation_deg: 90 },
      ],
    });
    const d3c = decodeProseLayoutOutputs(out3dChw);
    expect(d3c[0].orientation_deg).toBe(90);
    expect(d3c[0].bbox.map((v: number) => Number(v.toFixed(4)))).toEqual([0.1, 0.3, 0.4, 0.4]);

    // Fallback when no boxesNorm / size tensor present, plus malformed spatial tensor shape fallback to 0
    const hm = new Float32Array(PROSE_CLASSES.length * 4 * 4).fill(-6.0);
    hm[0 * 16 + 1 * 4 + 2] = 4.0;
    const dFallback = decodeProseLayoutOutputs(
      {
        prose_heatmap: { data: hm, dims: [1, PROSE_CLASSES.length, 4, 4] },
        prose_orient: { data: new Float32Array(4), dims: [2, 2] }, // triggers readSpatialChannel return 0
      },
      { stride: 8, contentHwPx: [32, 32] },
    );
    expect(dFallback.length).toBe(1);
    expect(dFallback[0].bbox).toEqual([2 * 8 / 32, 1 * 8 / 32, 3 * 8 / 32, 2 * 8 / 32]);
    expect(dFallback[0].orientation_deg).toBe(0);

    // Alias prose_boxes
    const dAliasBox = decodeProseLayoutOutputs({
      prose_heatmap: { data: hm, dims: [1, PROSE_CLASSES.length, 4, 4] },
      prose_boxes: { data: new Float32Array(16 * 4).fill(0.25), dims: [1, 4, 4, 4] },
    });
    expect(dAliasBox[0].bbox).toEqual([0.25, 0.25, 0.25, 0.25]);
  });

  it('decodes size/offset in grid, px, and norm spaces with and without offset tensor', () => {
    const outGrid = makeSizeOffsetOutputs({
      h8: 10,
      w8: 10,
      aliasKeys: true,
      includeOffset: false,
      includeOrient: true,
      layout: 'nhwc',
      peaks: [{ cls: 'title', cy: 1, cx: 4, logit: 3.0, size: [4, 2], orientation_deg: 90 }],
    });
    const dGrid = decodeProseLayoutOutputs(outGrid, { sizeSpace: 'grid', stride: 8, contentHwPx: [80, 80] });
    // cxPx = (4 + 0.5) * 8 = 36, bwPx = 32 -> [20/80, 4/80, 52/80, 20/80] = [0.25, 0.05, 0.65, 0.25]
    expect(dGrid[0].bbox.map((v: number) => Number(v.toFixed(4)))).toEqual([0.25, 0.05, 0.65, 0.25]);
    expect(dGrid[0].orientation_deg).toBe(90);

    const outPx = makeSizeOffsetOutputs({
      h8: 10,
      w8: 10,
      includeOffset: true,
      layout: 'nchw',
      peaks: [{ cls: 'tempo_prose', cy: 2, cx: 3, logit: 2.5, size: [16, 8], offset: [0.5, -0.5], orientation_deg: 270 }],
    });
    const dPx = decodeProseLayoutOutputs(outPx, { sizeSpace: 'px', stride: 8, contentHwPx: [80, 80] });
    // cxPx = (3 + 0.5 + 0.5) * 8 = 32, cyPx = (2 + 0.5 - 0.5) * 8 = 16 -> [24/80, 12/80, 40/80, 20/80] = [0.3, 0.15, 0.5, 0.25]
    expect(dPx[0].bbox.map((v: number) => Number(v.toFixed(4)))).toEqual([0.3, 0.15, 0.5, 0.25]);

    const outNorm = makeSizeOffsetOutputs({
      h8: 10,
      w8: 10,
      includeOffset: true,
      peaks: [{ cls: 'lyric_block', cy: 4, cx: 4, logit: 2.0, size: [0.4, 0.2], offset: [0.5, 0.5] }],
    });
    const dNorm = decodeProseLayoutOutputs(outNorm, { sizeSpace: 'norm', stride: 8, contentHwPx: [80, 80] });
    // cxPx = 5 * 8 = 40 -> cxN = 0.5, cyN = 0.5 -> [0.3, 0.4, 0.7, 0.6]
    expect(dNorm[0].bbox.map((v: number) => Number(v.toFixed(4)))).toEqual([0.3, 0.4, 0.7, 0.6]);
  });
});

describe('emitOcrRegions', () => {
  it('handles non-array bands, band-wrapped boxes, seam union across bands vs same band, and class-aware NMS', () => {
    expect(emitOcrRegions(null as unknown as [], [])).toEqual([]);

    const bands = [
      {
        y_range_norm: [0.0, 0.5],
        boxes: [
          { cls: 'title', bbox: [0.2, 0.1, 0.8, 0.2], conf: 0.9, orientation_deg: 0 },
          // Same band, close in y and overlapping x -> must NOT seam-union because same _band_idx, but NMS keeps higher conf if IoU >= nmsIou
          { cls: 'title', bbox: [0.2, 0.11, 0.8, 0.21], conf: 0.85 },
          // Bottom edge of band 0 (y = 0.45..0.50 in global)
          { cls: 'lyric_block', bbox: [0.1, 0.9, 0.9, 1.0], conf: 0.8 },
        ],
      },
      {
        y_range_norm: [0.48, 1.0],
        boxes: [
          // Top edge of band 1 (global y = 0.48..0.54) -> seam-unions with band 0 lyric_block
          { cls: 'lyric_block', bbox: [0.11, 0.0, 0.89, 0.115], conf: 0.86 },
          { cls: 'page_number', bbox: [0.9, 0.92, 0.96, 0.98], conf: 0.95 },
        ],
      },
      // Flat item with omr_draft on lyric_block (stripped) and non-lyric (kept), plus musical_anchor & invalid item
      { cls: 'lyric_block', bbox: [0.1, 0.7, 0.4, 0.75], conf: 0.7, omr_draft: 'BAD', musical_anchor: { verse: 1 } },
      { cls: 'composer', bbox: [0.6, 0.1, 0.9, 0.16], conf: 0.88, omr_draft: 'Mozart', musical_anchor: { tag: '<composer>' } },
      // Different orientation should NOT NMS-suppress or seam-union
      { cls: 'composer', bbox: [0.6, 0.1, 0.9, 0.16], conf: 0.75, orientation_deg: 90 },
      null,
    ];

    const out = emitOcrRegions(bands as never, [], null, [1000, 800]);
    const titles = out.filter((r: { cls: string }) => r.cls === 'title');
    expect(titles.length).toBe(1);
    expect(titles[0].conf).toBe(0.9);

    const lyrics = out.filter((r: { cls: string }) => r.cls === 'lyric_block');
    expect(lyrics.length).toBe(2);
    expect(lyrics.every((l: Record<string, unknown>) => !('omr_draft' in l))).toBe(true);
    const unioned = lyrics.find((l: { bbox: number[] }) => l.bbox[1] < 0.5);
    expect(unioned?.conf).toBe(0.86);
    expect(unioned?.bbox[1]).toBeCloseTo(0.45, 4);

    const composers = out.filter((r: { cls: string }) => r.cls === 'composer');
    expect(composers.length).toBe(2);
    expect(composers.find((c: { orientation_deg: number }) => c.orientation_deg === 0)?.omr_draft).toBe('Mozart');
    expect(out.find((r: { cls: string }) => r.cls === 'page_number')?.is_boilerplate).toBe(true);
  });

  it('exercises NMS sort tie-breakers, zero-area boxes, yGap directions, and custom opts', () => {
    const boxes = [
      // Zero-area box and non-overlapping boxes with identical conf to exercise sort tie-breakers
      { cls: 'tempo_prose', bbox: [0.5, 0.3, 0.5, 0.3], conf: 0.8 },
      { cls: 'tempo_prose', bbox: [0.4, 0.2, 0.6, 0.25], conf: 0.8 },
      { cls: 'tempo_prose', bbox: [0.2, 0.2, 0.3, 0.25], conf: 0.8 },
      { cls: 'tempo_prose', bbox: [0.1, 0.1, 0.2, 0.15], conf: 0.8 },
      // Seam union where second box is ABOVE first box (b[3] < a[1]) and across 3 bands
      { cls: 'dir_test', bbox: [0.1, 0.4, 0.5, 0.45], conf: 0.5, _band_idx: 0 },
      { cls: 'dir_test', bbox: [0.1, 0.34, 0.5, 0.39], conf: 0.7, _band_idx: 1 },
      { cls: 'dir_test', bbox: [0.1, 0.46, 0.5, 0.50], conf: 0.6, _band_idx: 2 },
    ];
    const out = emitOcrRegions(boxes, [], null, null, {
      seamXIou: 0.5,
      seamYGap: 0.02,
      nmsIou: 0.45,
      l3Iou: 0.35,
      l3Containment: 0.6,
    });
    const dirTests = out.filter((r: { cls: string }) => r.cls === 'dir_test');
    expect(dirTests.length).toBe(1);
    expect(dirTests[0].conf).toBe(0.7);
    expect(dirTests[0].bbox[1]).toBeCloseTo(0.34, 4);
    expect(dirTests[0].bbox[3]).toBeCloseTo(0.5, 4);
  });

  it('extracts Layer-3 regions, handles bar-rest vs bar, <sys>, unclosed spans, containment dedup, and lyric partitions', () => {
    const tokens = [
      '<sys>',
      'quarter', 'C', '4',
      'bar-rest', // must NOT increment measure
      'bar', // increments measure -> 2
      // Non-lyric span matched via norm_bbox
      '<tempo>', '@0', 'Allegro', '</text_span>',
      // Non-lyric span matched via note E_x/E_y (with second @99 going to textParts)
      '<dir>', '@0', '@99', 'dolce', '</text_span>',
      // Non-lyric span with no spanStat and no noteStat -> fallback bbox [0,0,0.1,0.05]
      '<reh>', 'A', '</text_span>',
      // Part name span
      '<part_name>', 'Violin', '</text_span>',
      // <sys_lyr:v=2> with stray leading token, mid-body verse switch, multiple affixes, multi-staff partition, and unclosed trailing span
      '<sys_lyr:v=2>', 'StrayLead', '@0', 'lyr-beg', 'lyr-ext', '@1', 'lyr-ext', 'lyr-mid', 'v3', '@2', 'Ignored', 'v=0', '@0', '</text_span>',
      '<sys_lyr:bad>', 'v=1', '@0', 'lyr-end',
    ];

    const caXyStats = {
      notes: {
        0: { E_x: 0.25, E_y: 0.40, staff_index: 0, system_index: 1, measure: 2, beat_num: 1, beat_den: 4 },
        '1': { E_x: 0.50, E_y: 0.42, staff_index: 1, system_index: 1, measure: 2, beat_num: 2, beat_den: 4 },
        // Note 2 missing from notesMap -> uses sysIdx / measure fallback
      },
      spans: {
        0: { norm_bbox: [0.1, 0.1, 0.3, 0.15], conf: 0.95 },
        // Span 1 missing -> uses note 0 E_x/E_y
        // Span 4 (<sys_lyr:v=2>) has norm_bbox
        4: { norm_bbox: [0.15, 0.55, 0.65, 0.60], conf: 0.93 },
      },
    };

    const headBoxes = [
      // Compatible with tempo_prose via containment (small box inside large norm_bbox)
      { cls: 'verbal_directive_comment', orientation_deg: 0, bbox: [0.12, 0.11, 0.22, 0.14], conf: 0.8 },
      // Compatible with <dir>
      { cls: 'verbal_directive_comment', orientation_deg: 0, bbox: [0.20, 0.37, 0.35, 0.42], conf: 0.85 },
      // Custom class not in L3_COMPAT_CLASSES
      { cls: 'subtitle', orientation_deg: 0, bbox: [0.3, 0.08, 0.7, 0.11], conf: 0.9 },
    ];

    const out = emitOcrRegions(headBoxes, tokens, caXyStats);
    const tempoMerged = out.find((r: { musical_anchor?: { tag?: string } }) => r.musical_anchor?.tag === '<tempo>');
    expect(tempoMerged?.omr_draft).toBe('Allegro');
    expect(tempoMerged?.conf).toBe(0.95);

    const dirMerged = out.find((r: { musical_anchor?: { tag?: string } }) => r.musical_anchor?.tag === '<dir>');
    expect(dirMerged?.omr_draft).toBe('@99 dolce');
    expect(dirMerged?.musical_anchor?.measure).toBe(2);

    const reh = out.find((r: { cls: string }) => r.cls === 'section_header');
    expect(reh?.bbox).toEqual([0, 0, 0.1, 0.05]);
    expect(reh?.musical_anchor?.part_id).toBe('P1');

    const part = out.find((r: { cls: string }) => r.cls === 'part_label');
    expect(part?.omr_draft).toBe('Violin');

    const lyrBlocks = out.filter((r: { cls: string }) => r.cls === 'lyric_block');
    expect(lyrBlocks.length).toBeGreaterThanOrEqual(3);
    const v2Staff0 = lyrBlocks.find((l: { musical_anchor?: { verse?: number; staff_index?: number } }) => l.musical_anchor?.verse === 2 && l.musical_anchor?.staff_index === 0);
    expect(v2Staff0?.musical_anchor?.syllables[0].syllable_affix).toBe('begin'); // lyr-ext did not overwrite lyr-beg
    const v2Staff1 = lyrBlocks.find((l: { musical_anchor?: { verse?: number; staff_index?: number } }) => l.musical_anchor?.verse === 2 && l.musical_anchor?.staff_index === 1);
    expect(v2Staff1?.musical_anchor?.syllables[0].syllable_affix).toBe('middle'); // lyr-mid overwrote lyr-ext
  });
});

describe('extractCleanOcrCrop', () => {
  it('auto-detects 5-line comb confidence, erases staff lines, and preserves crossbars', () => {
    const { image, preserveCoords } = makeStaffImage(12.0, { orientationDeg: 0, withCrossbar: true });
    const cleaned = extractCleanOcrCrop(image, { bbox: [0, 0, 1, 1], orientation_deg: 0 }, 12.0, {
      expectedPreserveCoords: preserveCoords,
    });
    expect(cleaned.upright_deg).toBe(0);
    expect(cleaned.comb_conf).toBeGreaterThanOrEqual(0.25);
    expect(cleaned.staff_lines_removed).toBe(true);
    expect(cleaned.crossbar_pixels_preserved).toBe(cleaned.expected_crossbar_pixels);
    expect(cleaned.expected_crossbar_pixels).toBeGreaterThan(0);
  });

  it('rotates 90 and 270 degrees upright and supports cropping + orientation override', () => {
    const s90 = makeStaffImage(12.0, { orientationDeg: 90, withCrossbar: false });
    const c90 = extractCleanOcrCrop(s90.image, { orientation_deg: 90 }, 12.0, { combConf: 0.8 });
    expect(c90.width).toBe(180);
    expect(c90.height).toBe(96);
    expect(c90.staff_lines_removed).toBe(true);

    const s270 = makeStaffImage(12.0, { orientationDeg: 270, withCrossbar: false });
    const c270 = extractCleanOcrCrop(s270.image, { orientation_deg: 0 }, 12.0, {
      orientationDeg: -90,
      combConf: 0.8,
    });
    expect(c270.width).toBe(180);
    expect(c270.height).toBe(96);
    expect(c270.staff_lines_removed).toBe(true);

    // Sub-crop with inverted/zero-area bbox clamped to >= 1x1
    const tiny = extractCleanOcrCrop(s90.image, { bbox: [0.5, 0.5, 0.5, 0.5] }, 12.0);
    expect(tiny.width).toBe(1);
    expect(tiny.height).toBe(1);
    expect(tiny.comb_conf).toBe(0);
    expect(tiny.staff_lines_removed).toBe(false);
  });

  it('handles zero-ink, all-ink (bgCount=0), no-horizontal-runs, and failed preserve coords', () => {
    const w = 32;
    const h = 32;
    // Blank white image -> inkCount === 0
    const white = new Uint8ClampedArray(w * h * 4).fill(255);
    const cWhite = extractCleanOcrCrop({ data: white, width: w, height: h }, null, 6.0, { combConf: 0.9 });
    expect(cWhite.staff_lines_removed).toBe(false);

    // All black image -> bgCount === 0 -> bgVal falls back to 255
    const black = new Uint8ClampedArray(w * h * 4).fill(0);
    for (let i = 3; i < black.length; i += 4) black[i] = 255;
    const cBlack = extractCleanOcrCrop({ data: black, width: w, height: h }, null, 6.0, {
      combConf: 0.9,
      inkThresh: 150,
    });
    expect(cBlack.staff_lines_removed).toBe(false); // vertical runs are 32 > maxVRun

    // Short horizontal dots (anyH === false) even with forced combConf
    const dots = new Uint8ClampedArray(w * h * 4).fill(255);
    for (let x = 2; x < 6; x++) {
      const p = (10 * w + x) * 4;
      dots[p] = 0;
      dots[p + 1] = 0;
      dots[p + 2] = 0;
    }
    const cDots = extractCleanOcrCrop({ data: dots, width: w, height: h }, null, 12.0, {
      combConf: 0.9,
      expectedPreserveCoords: [[0, 0]], // white pixel -> preserved === 0
    });
    expect(cDots.staff_lines_removed).toBe(false);
    expect(cDots.crossbar_pixels_preserved).toBe(0);
    expect(cDots.expected_crossbar_pixels).toBe(1);
  });
});
