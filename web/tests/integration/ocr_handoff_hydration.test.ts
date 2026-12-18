import { describe, it, expect, vi, afterEach } from 'vitest';

import { extractProseAndOcrRegions } from '../../v2_runtime.js';
import {
  PROSE_CLASSES,
  decodeProseLayoutOutputs,
  emitOcrRegions,
  extractCleanOcrCrop,
} from '../../ocr_regions.js';
import {
  buildCtcDict,
  runPageOcr,
  refineBekernWithOcrJs,
} from '../../ocr_engine.js';
import { hydrateLayer3TextSpans } from '../../worker.js';
import {
  TEXT_BOS_ID,
  TEXT_EOS_ID,
  TEXT_VOCAB_SIZE,
  stripSysLyrText,
  SysLyrStructuralFsm,
} from '../../text_decoder_runtime.js';

interface MockTensor {
  type: string;
  data: Float32Array | BigInt64Array;
  dims: number[];
  getData: () => Promise<Float32Array | BigInt64Array>;
  dispose: () => void;
}

function makeMockOrt() {
  class Tensor implements MockTensor {
    type: string;
    data: Float32Array | BigInt64Array;
    dims: number[];
    constructor(type: string, data: Float32Array | BigInt64Array, dims: number[]) {
      this.type = type;
      this.data = data;
      this.dims = dims;
    }
    async getData() {
      return this.data;
    }
    dispose() {}
  }
  return { Tensor };
}

/**
 * Builds an RGBA image with optional 5-line horizontal staff lines and vertical crossbar text pixels.
 */
function makeRgbaWithStaffAndText(width: number, height: number, spPx = 10): {
  data: Uint8ClampedArray;
  width: number;
  height: number;
  crossbarCoords: [number, number][];
} {
  const data = new Uint8ClampedArray(width * height * 4);
  data.fill(245);
  for (let i = 3; i < data.length; i += 4) data[i] = 255;

  // Draw 5 horizontal staff lines across entire width (thickness 2px <= 0.32 * 10 = 3px)
  const y0 = 20;
  for (let line = 0; line < 5; line++) {
    const y = y0 + line * spPx;
    for (let dy = 0; dy < 2; dy++) {
      for (let x = 0; x < width; x++) {
        const p = ((y + dy) * width + x) * 4;
        data[p] = 20;
        data[p + 1] = 20;
        data[p + 2] = 20;
      }
    }
  }

  // Draw a tall vertical text stroke intersecting the staff (height 18px > maxVRun)
  const crossbarCoords: [number, number][] = [];
  for (let y = y0 + 2; y <= y0 + 20; y++) {
    for (let x = 40; x <= 42; x++) {
      const p = (y * width + x) * 4;
      data[p] = 15;
      data[p + 1] = 15;
      data[p + 2] = 15;
      if (x === 41) crossbarCoords.push([y, x]);
    }
  }

  return { data, width, height, crossbarCoords };
}

/**
 * Encodes a string into rapidocr CTC logits [1, T, C] where T = 2 * chars.length + 1.
 */
function encodeCtcLogitsForText(text: string, charList: string[], prob = 0.96): {
  probs: Float32Array;
  dims: [number, number, number];
} {
  const C = charList.length;
  const chars = Array.from(text);
  const T = chars.length * 2 + 1;
  const probs = new Float32Array(T * C).fill(0.001);

  for (let t = 0; t < T; t++) {
    const row = t * C;
    if (t % 2 === 0) {
      probs[row + 0] = prob; // blank
    } else {
      const ch = chars[(t - 1) >> 1];
      const idx = charList.indexOf(ch);
      probs[row + (idx >= 0 ? idx : 0)] = prob;
    }
  }
  return { probs, dims: [1, T, C] };
}

describe('Layer-3 OCR Handoff & Hydration Pipeline Integration', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('extracts 11-class ProseLayoutHead boxes, emits deduped ocr_regions, and cleans upright/rotated crops', async () => {
    const H8 = 16;
    const W8 = 16;
    const HW = H8 * W8;
    const nCls = PROSE_CLASSES.length; // 11

    const hm = new Float32Array(nCls * HW).fill(-10.0);
    const boxes = new Float32Array(4 * HW).fill(0);
    const orient = new Float32Array(3 * HW).fill(-5.0);

    const setPeak = (
      clsIdx: number,
      cy: number,
      cx: number,
      logit: number,
      bbox: [number, number, number, number],
      orientIdx: 0 | 1 | 2,
    ) => {
      hm[clsIdx * HW + cy * W8 + cx] = logit;
      boxes[0 * HW + cy * W8 + cx] = bbox[0];
      boxes[1 * HW + cy * W8 + cx] = bbox[1];
      boxes[2 * HW + cy * W8 + cx] = bbox[2];
      boxes[3 * HW + cy * W8 + cx] = bbox[3];
      orient[orientIdx * HW + cy * W8 + cx] = 8.0;
    };

    // cls 0: title (0 deg), cls 4: part_label (90 deg rotated!), cls 9: lyric_block (0 deg), cls 10: page_number (boilerplate)
    setPeak(0, 1, 8, 5.0, [0.25, 0.04, 0.75, 0.12], 0);
    setPeak(4, 5, 1, 4.5, [0.02, 0.28, 0.08, 0.56], 1); // 90 deg
    setPeak(9, 10, 8, 4.0, [0.15, 0.58, 0.65, 0.68], 0);
    setPeak(10, 15, 14, 4.2, [0.88, 0.92, 0.96, 0.98], 0);

    const encOutputs = {
      prose_heatmap: { data: hm, dims: [1, nCls, H8, W8], getData: async () => hm },
      prose_boxes_norm: { data: boxes, dims: [1, 4, H8, W8], getData: async () => boxes },
      prose_orient: { data: orient, dims: [1, 3, H8, W8], getData: async () => orient },
    };

    const directDecoded = decodeProseLayoutOutputs(
      {
        prose_heatmap: { data: hm, dims: [1, nCls, H8, W8] },
        prose_boxes_norm: { data: boxes, dims: [1, 4, H8, W8] },
        prose_orient: { data: orient, dims: [1, 3, H8, W8] },
      },
      { scoreThresh: 0.35, contentHwPx: [128, 128] },
    );
    expect(directDecoded.length).toBe(4);
    expect(directDecoded.find((b) => b.cls === 'part_label')?.orientation_deg).toBe(90);
    expect(directDecoded.find((b) => b.cls === 'page_number')?.is_boilerplate).toBe(true);

    // Pair with Layer-3 tokens containing an overlapping <sys_lyr> region
    const tokens = [
      '<schema:full>',
      'clef-G-2', 'key+0', 'time-4-4',
      'quarter', 'C', '4', 'quarter', 'D', '4', 'bar',
      '<sys_lyr>', 'v=1', '@0', '@1', '</text_span>',
    ];
    const caXyStats: [number, number, number, number][] = tokens.map((tok) => {
      if (tok === 'C' || tok === 'D') return [0.35, 0.48, 0.02, 0.04];
      if (tok === '<sys_lyr>') return [0.35, 0.62, 0.3, 0.06];
      return [0.2, 0.4, 0.02, 0.02];
    });

    const extracted = await extractProseAndOcrRegions(encOutputs, {
      tokens,
      caXyStats,
      contentHwPx: [128, 128],
    });
    expect(extracted.prose_boxes.length).toBe(4);

    // Verify emitOcrRegions explicitly merges Layer-3 <sys_lyr> anchor into the lyric_block region
    const mergedRegions = emitOcrRegions([extracted.prose_boxes], tokens, caXyStats, [128, 128]);
    const lyrRegion = mergedRegions.find((r: { cls: string }) => r.cls === 'lyric_block');
    expect(lyrRegion).toBeDefined();
    expect(lyrRegion?.musical_anchor?.syllables?.length).toBe(2);

    // Verify extractCleanOcrCrop:
    // (a) 90-degree rotated part_label crop swaps dimensions upright
    const srcImg = makeRgbaWithStaffAndText(120, 100, 10);
    const partCrop = extractCleanOcrCrop(srcImg, { bbox: [0.1, 0.2, 0.3, 0.8], orientation_deg: 90 }, 10);
    expect(partCrop.upright_deg).toBe(0);
    expect(partCrop.width).toBe(60); // rotated height 0.6*100
    expect(partCrop.height).toBe(24); // rotated width 0.2*120

    // (b) 0-degree staff-overlaid crop removes thin 5-line comb while preserving vertical text strokes
    const staffCrop = extractCleanOcrCrop(srcImg, null, 10, {
      expectedPreserveCoords: srcImg.crossbarCoords,
    });
    expect(staffCrop.comb_conf).toBeGreaterThanOrEqual(0.25);
    expect(staffCrop.staff_lines_removed).toBe(true);
    expect(staffCrop.crossbar_pixels_preserved).toBe(staffCrop.expected_crossbar_pixels);
  });

  it('enforces Always-OCR (Lyrics-Free OMR) & One-Way OMR->OCR boundary through runPageOcr -> refineBekernWithOcrJs', async () => {
    const ort = makeMockOrt();
    const charList = buildCtcDict('A\nC\nE\nF\nG\nN\na\nc\nd\ne\ng\ni\nl\nm\nf\nn\no\nr\nt\nu\n-');

    const srcW = 256;
    const srcH = 256;
    const rgba = new Uint8ClampedArray(srcW * srcH * 4).fill(240);
    for (let i = 3; i < rgba.length; i += 4) rgba[i] = 255;

    // Build DBNet probability map with 3 clear blobs:
    // 1. Title at top center: y in [10..26], x in [80..176] -> "Nocturne"
    // 2. Tempo upper-left: y in [50..64], x in [24..72] -> "Allegro"
    // 3. Closed-set dynamic in staff/expression zone (above lyric corridor): y in [52..64], x in [120..136] -> "mf" (MUST NOT leak into <dir>/<reh> or alter dyn-mf!)
    // Notice: NO lyric blob in the lyric corridor -> tests Always-OCR fallback suppression!
    const detProb = new Float32Array(srcW * srcH).fill(0);
    const fillBox = (x0: number, y0: number, x1: number, y1: number) => {
      for (let y = y0; y <= y1; y++) {
        for (let x = x0; x <= x1; x++) {
          detProb[y * srcW + x] = 0.92;
        }
      }
    };
    fillBox(80, 10, 176, 26);
    fillBox(24, 50, 72, 64);
    fillBox(120, 52, 136, 64);

    const detSession = {
      inputNames: ['x'],
      outputNames: ['prob'],
      run: vi.fn(async () => ({
        prob: new ort.Tensor('float32', detProb, [1, 1, srcH, srcW]),
      })),
    };

    const recTexts = ['Nocturne', 'Allegro', 'mf'];
    let recIdx = 0;
    const recSession = {
      inputNames: ['x'],
      outputNames: ['logits'],
      run: vi.fn(async () => {
        const txt = recTexts[recIdx++] ?? '';
        const { probs, dims } = encodeCtcLogitsForText(txt, charList, 0.96);
        return { logits: new ort.Tensor('float32', probs, dims) };
      }),
    };

    const ocrRes = await runPageOcr(
      ort,
      detSession,
      recSession,
      charList,
      { format: 'rgba', data: rgba, width: srcW, height: srcH },
      { recConfThresh: 0.35 },
    );

    expect(ocrRes.detCount).toBe(3);
    expect(ocrRes.detections.map((d) => d.text)).toEqual(['Nocturne', 'Allegro', 'mf']);

    // Token stream with:
    // - empty <title> and <tempo> to be filled by OCR
    // - empty <dir> (which MUST NOT accept closed-set "mf")
    // - closed-set dyn-mf and nav-dc-al-fine (MUST stay verbatim in bekern)
    // - <sys_lyr> carrying stale OMR lyric draft words ('phantom', 'words') that Always-OCR MUST strip cleanly!
    const tokens = [
      '<schema:full>',
      '<score_meta>', '<title>', '@0', '</text_span>', '</score_meta>',
      'clef-G-2', 'key+0', 'time-4-4',
      '<tempo>', '@0', '</text_span>',
      '<dir>', '@1', '</text_span>',
      'quarter', 'C', '4', 'dyn-mf', 'quarter', 'D', '4', 'nav-dc-al-fine', 'bar',
      '<sys_lyr>', 'v=1', '@0', 'phantom', '@1', 'words', '</text_span>',
    ];

    // Case A: OCR found NO lyric detections -> Always-OCR omits lyric text, keeps @0/@1 anchors ONLY
    const refinedNoLyr = refineBekernWithOcrJs(tokens, ocrRes.detections, {
      systemBands: [[0.18, 0.65]],
    });
    const outNoLyr = refinedNoLyr.tokens;
    expect(outNoLyr).toContain('Nocturne');
    expect(outNoLyr).toContain('Allegro');
    expect(outNoLyr).toContain('dyn-mf');
    expect(outNoLyr).toContain('nav-dc-al-fine');
    // Closed-set "mf" must NOT be injected into <dir>
    const dirIdx = outNoLyr.indexOf('<dir>');
    const dirEnd = outNoLyr.indexOf('</text_span>', dirIdx);
    expect(outNoLyr.slice(dirIdx, dirEnd + 1)).toEqual(['<dir>', '@1', '</text_span>']);

    // Always-OCR invariant: OMR lyric draft ('phantom', 'words') MUST be omitted cleanly
    const lyrIdx = outNoLyr.indexOf('<sys_lyr>');
    const lyrEnd = outNoLyr.indexOf('</text_span>', lyrIdx);
    expect(outNoLyr.slice(lyrIdx, lyrEnd + 1)).toEqual(['<sys_lyr>', 'v=1', '@0', '@1', '</text_span>']);
    expect(refinedNoLyr.stats.lyricSpansOmitted).toBe(1);

    // Case B: When OCR DOES provide lyric boxes in the lyric corridor (and <dir> has no stray match, or <dir> matches above-staff expression),
    // syllables fill the <sys_lyr> structural slots cleanly.
    const detectionsWithLyric = [
      ...ocrRes.detections,
      { normBbox: [0.60, 0.19, 0.78, 0.25], text: 'Dolce', conf: 0.92 },
      { normBbox: [0.22, 0.48, 0.55, 0.56], text: 'Al-le', conf: 0.94 },
    ];
    const refinedWithLyr = refineBekernWithOcrJs(tokens, detectionsWithLyric, {
      systemBands: [[0.18, 0.65]],
    });
    const lyrIdxB = refinedWithLyr.tokens.indexOf('<sys_lyr>');
    const lyrEndB = refinedWithLyr.tokens.indexOf('</text_span>', lyrIdxB);
    expect(refinedWithLyr.tokens.slice(lyrIdxB, lyrEndB + 1)).toEqual([
      '<sys_lyr>', 'v=1', '@0', 'Al', '@1', 'le', '</text_span>',
    ]);
    expect(refinedWithLyr.tokens).toContain('Dolce');
  });

  it('hydrates Layer-3 spans via worker.hydrateLayer3TextSpans while SysLyrStructuralFsm blocks non-structural lyric bytes', async () => {
    const ort = makeMockOrt();
    const nLayers = 1;
    const nKvHeads = 2;
    const headDim = 4;

    const makeKvTensor = (len = 1) =>
      new ort.Tensor('float32', new Float32Array(nKvHeads * len * headDim), [1, nKvHeads, len, headDim]);

    const encOutputs = {
      cross_k_0: makeKvTensor(2),
      cross_v_0: makeKvTensor(2),
    };

    const decoderSession = {
      inputNames: ['token_ids', 'step_pos', 'past_k_0', 'past_v_0', 'cross_k_0', 'cross_v_0'],
      run: vi.fn(async () => ({
        present_k_0: makeKvTensor(3),
        present_v_0: makeKvTensor(3),
      })),
    };

    // First span is <dir> -> Utf8ByteFsm emits "Dolce".
    // Second span is <sys_lyr> -> model tries to emit "hello" (high logit for 'h') on step 0,
    // then SysLyrStructuralFsm MUST mask 'h' out and force structural tokens "v=1 @0 lyr-beg"!
    const enc = new TextEncoder();
    const dirBytes = [...Array.from(enc.encode('Dolce')), TEXT_EOS_ID];
    const lyrTargetBytes = [...Array.from(enc.encode('v=1 @0 lyr-beg')), TEXT_EOS_ID];

    let spanCall = 0;
    let stepInSpan = 0;
    const textDecoderSession = {
      inputNames: ['text_tok_id', 'step_pos', 'past_k_0', 'past_v_0', 'cross_k_0', 'cross_v_0'],
      run: vi.fn(async (feeds: { text_tok_id: MockTensor }) => {
        const tokId = Number((feeds.text_tok_id.data as BigInt64Array)[0]);
        if (tokId === TEXT_BOS_ID) {
          spanCall += 1;
          stepInSpan = 0;
        } else {
          stepInSpan += 1;
        }

        const logits = new Float32Array(TEXT_VOCAB_SIZE).fill(-20.0);
        if (spanCall === 1) {
          const target = dirBytes[stepInSpan] ?? TEXT_EOS_ID;
          logits[target] = 10.0;
        } else {
          // Even if rogue lyric byte 'h' has a higher raw logit (15.0), SysLyrStructuralFsm
          // MUST block it and choose the structural byte (10.0).
          logits[0x68] = 15.0; // 'h'
          const target = lyrTargetBytes[stepInSpan] ?? TEXT_EOS_ID;
          logits[target] = 10.0;
        }

        return {
          text_logits: new ort.Tensor('float32', logits, [1, 1, TEXT_VOCAB_SIZE]),
          present_k_0: makeKvTensor(2),
          present_v_0: makeKvTensor(2),
        };
      }),
    };

    const tokens = [
      'clef-G-2', 'time-4-4', 'quarter', 'C', '4', 'bar',
      '<dir>', '</text_span>',
      '<sys_lyr>', '</text_span>',
    ];
    const tokenIds = [10, 11, 12, 13, 14, 15, 20, 21, 22, 21];

    const hydrated = await hydrateLayer3TextSpans({
      tokens,
      tokenIds,
      ort,
      decoderSession,
      getTextDecoderSession: async () => textDecoderSession,
      encOutputs,
      nLayers,
      nKvHeads,
      headDim,
    });

    expect(hydrated.hydratedSpans).toBe(2);
    expect(hydrated.tokens).toEqual([
      'clef-G-2', 'time-4-4', 'quarter', 'C', '4', 'bar',
      '<dir>', 'Dolce', '</text_span>',
      '<sys_lyr>', 'v=1', '@0', 'lyr-beg', '</text_span>',
    ]);

    // Direct sanity check on SysLyrStructuralFsm & stripSysLyrText
    const fsm = new SysLyrStructuralFsm();
    expect(fsm.isAllowed(0x68)).toBe(false); // 'h' forbidden at start
    expect(fsm.isAllowed(0x76)).toBe(true);  // 'v' allowed at start
    expect(fsm.isAllowed(0x40)).toBe(true);  // '@' allowed at start
    expect(stripSysLyrText('v=1 @0 Hello lyr-beg @1 world lyr-end')).toBe('v=1 @0 lyr-beg @1 lyr-end');
  });
});
