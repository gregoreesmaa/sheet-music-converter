import { describe, it, expect, vi } from 'vitest';
import {
  TEXT_SPAN_CLOSE_TOKEN,
  normalizeHarmChordCandidate,
  isLyricOpenTag,
  isRefinableOpenTag,
  canonicalOpenTag,
  sanitizeOcrText,
  validateOcrTextForTag,
  buildCtcDict,
  ctcGreedyDecode,
  computeDetDims,
  preprocessDetImage,
  preprocessRecCrop,
  extractDbNetBoxes,
  runPageOcr,
  refineBekernWithOcrJs,
} from '../../ocr_engine.js';

function makeSolidRgba(width: number, height: number, r: number, g: number, b: number, a = 255) {
  const data = new Uint8Array(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    data[i * 4] = r;
    data[i * 4 + 1] = g;
    data[i * 4 + 2] = b;
    data[i * 4 + 3] = a;
  }
  return { format: 'rgba' as const, data, width, height };
}

function makeSolidNchw(width: number, height: number, r01: number, g01: number, b01: number) {
  const hw = width * height;
  const data = new Float32Array(3 * hw);
  data.fill(r01, 0, hw);
  data.fill(g01, hw, 2 * hw);
  data.fill(b01, 2 * hw, 3 * hw);
  return { format: 'nchw' as const, data, width, height };
}

describe('ocr_engine tag helpers & sanitization', () => {
  it('identifies lyric, refinable, and canonical open tags', () => {
    expect(TEXT_SPAN_CLOSE_TOKEN).toBe('</text_span>');

    expect(isLyricOpenTag('<sys_lyr>')).toBe(true);
    expect(isLyricOpenTag('<sys_lyr:v=2>')).toBe(true);
    expect(isLyricOpenTag('<dir>')).toBe(false);
    expect(isLyricOpenTag(null as unknown as string)).toBe(false);

    for (const tag of ['<part_name>', '<dir>', '<tempo>', '<reh>', '<harm>', '<title>', '<composer>', '<txt>', '<sys_lyr>', '<sys_lyr:v=1>']) {
      expect(isRefinableOpenTag(tag)).toBe(true);
    }
    expect(isRefinableOpenTag('<fb>')).toBe(false);
    expect(isRefinableOpenTag('<sys>')).toBe(false);

    expect(canonicalOpenTag('<sys_lyr:v=3>')).toBe('<sys_lyr>');
    expect(canonicalOpenTag('<dir>')).toBe('<dir>');
  });

  it('sanitizes control chars, NFC normalization, bekern delimiters, and @onset tokens', () => {
    expect(sanitizeOcrText('')).toBe('');
    expect(sanitizeOcrText(null as unknown as string)).toBe('');
    expect(sanitizeOcrText('e\u0301\x01\x7f\x9f </text_span> <dir> @12  Allegro  @4 ')).toBe('\u00e9 Allegro');
  });

  it('normalizes <harm> chord candidates and enforces length limits', () => {
    expect(normalizeHarmChordCandidate('')).toBe('');
    expect(normalizeHarmChordCandidate('A'.repeat(21))).toBe('');
    expect(normalizeHarmChordCandidate('A'.repeat(17))).toBe('');
    expect(normalizeHarmChordCandidate('A B C D E F G H I J')).toBe('ABCDEFGHIJ'); // clean=19, compact=10
    expect(normalizeHarmChordCandidate('Bb 6')).toBe('Bb6');
    expect(normalizeHarmChordCandidate('Eb m(\u22067)')).toBe('Ebm(\u22067)');
  });

  it('validates OCR text per tag and enforces One-Way OMR->OCR boundary', () => {
    expect(validateOcrTextForTag('<dir>', '')).toBe(false);

    // <harm>
    for (const validChord of ['C', 'Bb\u22067', 'Ebm(\u22067)', 'C\u266d7', 'F\u266fm7', 'D\u00f87', 'C\u00b07', 'Fm7/Bb', 'N.C.']) {
      expect(validateOcrTextForTag('<harm>', validChord)).toBe(true);
    }
    expect(validateOcrTextForTag('<harm>', 'A'.repeat(25))).toBe(false);
    expect(validateOcrTextForTag('<harm>', 'C major')).toBe(false);
    expect(validateOcrTextForTag('<harm>', 'Allegro')).toBe(false);

    // <reh>
    expect(validateOcrTextForTag('<reh>', 'A')).toBe(true);
    expect(validateOcrTextForTag('<reh>', '12')).toBe(true);
    expect(validateOcrTextForTag('<reh>', 'Section1')).toBe(false); // > 6
    expect(validateOcrTextForTag('<reh>', 'mf')).toBe(false);
    expect(validateOcrTextForTag('<reh>', '---')).toBe(false);

    // <part_name>
    expect(validateOcrTextForTag('<part_name>', 'Violin I')).toBe(true);
    expect(validateOcrTextForTag('<part_name>', 'A'.repeat(49))).toBe(false);
    expect(validateOcrTextForTag('<part_name>', 'Copyright 2020')).toBe(false);
    expect(validateOcrTextForTag('<part_name>', '1A')).toBe(false);

    // <title> & <composer>
    expect(validateOcrTextForTag('<title>', 'Moonlight Sonata')).toBe(true);
    expect(validateOcrTextForTag('<composer>', 'J. S. Bach')).toBe(true);
    expect(validateOcrTextForTag('<title>', 'A'.repeat(97))).toBe(false);
    expect(validateOcrTextForTag('<composer>', 'Public Domain')).toBe(false);
    expect(validateOcrTextForTag('<title>', '9')).toBe(false);

    // <dir> & <tempo>
    expect(validateOcrTextForTag('<dir>', 'Allegro con brio')).toBe(true);
    expect(validateOcrTextForTag('<tempo>', '= 120')).toBe(true);
    expect(validateOcrTextForTag('<dir>', '= 120')).toBe(false); // only <tempo> accepts bare metronome
    expect(validateOcrTextForTag('<dir>', 'sfz')).toBe(false);
    expect(validateOcrTextForTag('<dir>', 'IMSLP edition')).toBe(false);
    expect(validateOcrTextForTag('<dir>', 'A'.repeat(81))).toBe(false);
    expect(validateOcrTextForTag('<dir>', '1a')).toBe(false);

    // <sys_lyr>
    expect(validateOcrTextForTag('<sys_lyr>', 'Morgen')).toBe(true);
    expect(validateOcrTextForTag('<sys_lyr:v=2>', 'All Rights Reserved')).toBe(false);
    expect(validateOcrTextForTag('<sys_lyr>', '12.')).toBe(false);
    expect(validateOcrTextForTag('<sys_lyr>', 'x02210')).toBe(false);
    expect(validateOcrTextForTag('<sys_lyr>', '1234')).toBe(false);

    // Fallback (<txt> / unknown)
    expect(validateOcrTextForTag('<txt>', 'Footnote 1')).toBe(true);
    expect(validateOcrTextForTag('<txt>', '...')).toBe(false);
  });
});

describe('CTC dictionary and greedy decoder', () => {
  it('builds RapidOCR dict with blank prefix and trailing space', () => {
    expect(buildCtcDict('')).toEqual(['blank', ' ']);
    expect(buildCtcDict(null as unknown as string)).toEqual(['blank', ' ']);
    expect(buildCtcDict('a\r\n\nb\nc\r\n')).toEqual(['blank', 'a', 'b', 'c', ' ']);
  });

  it('decodes CTC sequences, handles invalid inputs, batchOffset, custom blankIdx, and clamping', () => {
    expect(ctcGreedyDecode(null as unknown as Float32Array, 5, 3, ['blank', 'a', ' '])).toEqual({ text: '', conf: 0 });
    expect(ctcGreedyDecode(new Float32Array(4), 0, 3, ['blank', 'a', ' '])).toEqual({ text: '', conf: 0 });
    expect(ctcGreedyDecode(new Float32Array(4), 2, 0, ['blank', 'a', ' '])).toEqual({ text: '', conf: 0 });
    expect(ctcGreedyDecode(new Float32Array(4), 2, 2, null as unknown as string[])).toEqual({ text: '', conf: 0 });

    const charList = ['blank', 'A', 'l', 'e', 'g', 'r', 'o', ' '];
    const seq = [1, 1, 0, 2, 2, 0, 2, 3, 4, 5, 6];
    const T = seq.length;
    const C = charList.length;
    const probs = new Float32Array(2 * T * C).fill(0.01);
    const batchOffset = T * C;
    for (let t = 0; t < T; t++) {
      probs[batchOffset + t * C + seq[t]] = 1.4; // clamped to 1.0
    }
    const res = ctcGreedyDecode(probs, T, C, charList, { blankIdx: 0, batchOffset });
    expect(res.text).toBe('Allegro');
    expect(res.conf).toBeCloseTo(1.0, 5);

    // Custom blankIdx, out-of-range char index, null entry, and all-blank sequence
    const shortList = ['a', null as unknown as string, 'b'];
    const p2 = new Float32Array([
      0.1, 0.9, 0.0, 0.0, // idx 1 (null -> skipped)
      0.0, 0.0, 0.0, 0.8, // idx 3 (>= shortList.length -> skipped)
      0.0, 0.0, 0.9, 0.0, // idx 2 -> 'b' (custom blankIdx=0)
    ]);
    const r2 = ctcGreedyDecode(p2, 3, 4, shortList, { blankIdx: 0 });
    expect(r2.text).toBe('b');
    expect(r2.conf).toBeCloseTo(0.9, 5);

    const allBlank = new Float32Array([0.9, 0.1, 0.9, 0.1]);
    expect(ctcGreedyDecode(allBlank, 2, 2, ['blank', 'a'])).toEqual({ text: '', conf: 0 });
  });
});

describe('image preprocessing (RGBA & NCHW)', () => {
  it('computes multiples-of-32 detection dimensions', () => {
    expect(computeDetDims(10, 10, 1536)).toEqual({ detW: 32, detH: 32 });
    const d = computeDetDims(2000, 1000, 1024);
    expect(d.detW).toBe(1024);
    expect(d.detH).toBe(512);
  });

  it('preprocesses RGBA and NCHW images in BGR and RGB color orders', () => {
    // Pure red RGBA -> BGR normalized [-1, -1, +1]
    const redRgba = makeSolidRgba(64, 48, 255, 0, 0);
    const detBgr = preprocessDetImage(redRgba, { maxSideLen: 64 });
    expect(detBgr.dims).toEqual([1, 3, 64, 64]); // height 48 -> 64? No, 48/32=1.5 -> round(1.5)*32 = 64
    const hw = detBgr.detW * detBgr.detH;
    expect(detBgr.data[0]).toBeCloseTo(-1, 4);
    expect(detBgr.data[hw]).toBeCloseTo(-1, 4);
    expect(detBgr.data[2 * hw]).toBeCloseTo(1, 4);

    // NCHW pure blue with RGB order and custom mean/std and downscaling
    const blueNchw = makeSolidNchw(100, 80, 0, 0, 1);
    const detRgb = preprocessDetImage(blueNchw, {
      maxSideLen: 64,
      mean: [0, 0, 0],
      std: [1, 1, 1],
      colorOrder: 'RGB',
    });
    expect(detRgb.dims).toEqual([1, 3, 64, 64]);
    const hw2 = detRgb.detW * detRgb.detH;
    expect(detRgb.data[0]).toBeCloseTo(0, 4);
    expect(detRgb.data[hw2]).toBeCloseTo(0, 4);
    expect(detRgb.data[2 * hw2]).toBeCloseTo(1, 4);

    // preprocessRecCrop: narrow crop hits minWidth=32, wide crop clamps to maxWidth
    const recNarrow = preprocessRecCrop(redRgba, [0, 0, 4, 40], { imgHeight: 48, minWidth: 32, colorOrder: 'RGB' });
    expect(recNarrow.dims).toEqual([1, 3, 48, 32]);
    expect(recNarrow.resizedW).toBe(8);
    expect(recNarrow.paddedW).toBe(32);
    expect(recNarrow.data[0]).toBeCloseTo(1, 4); // R channel first in RGB

    const recWide = preprocessRecCrop(blueNchw, [-10, -5, 500, 10], {
      imgHeight: 48,
      maxWidth: 64,
      colorOrder: 'BGR',
    });
    expect(recWide.dims).toEqual([1, 3, 48, 64]);
    expect(recWide.resizedW).toBe(64);
    expect(recWide.data[0]).toBeCloseTo(1, 4); // B channel first in BGR
  });
});

describe('extractDbNetBoxes', () => {
  it('returns [] for invalid probMap or dimensions', () => {
    expect(extractDbNetBoxes(null as unknown as Float32Array, 10, 10, 100, 100)).toEqual([]);
    expect(extractDbNetBoxes(new Float32Array(5), 10, 10, 100, 100)).toEqual([]);
    expect(extractDbNetBoxes(new Float32Array(10), 0, 10, 100, 100)).toEqual([]);
    expect(extractDbNetBoxes(new Float32Array(10), 10, 0, 100, 100)).toEqual([]);
  });

  it('extracts 4-connected components with/without dilation, filters tiny/low-score boxes, sorts reading order, and caps maxCandidates', () => {
    const detW = 64;
    const detH = 64;
    const probMap = new Float32Array(detW * detH);

    // Band 1 right box (x=40..50, y=8..14)
    for (let y = 8; y <= 14; y++) {
      for (let x = 40; x <= 50; x++) probMap[y * detW + x] = 0.9;
    }
    // Band 1 left box (x=6..16, y=8..14) -> must sort BEFORE right box
    for (let y = 8; y <= 14; y++) {
      for (let x = 6; x <= 16; x++) probMap[y * detW + x] = 0.85;
    }
    // Band 2 U-shaped box so BFS encounters upward neighbor (cy > 0) when climbing right arm
    for (let y = 34; y <= 41; y++) {
      for (let x = 20; x <= 21; x++) probMap[y * detW + x] = 0.95; // left arm (top-down)
      for (let x = 25; x <= 27; x++) {
        if (y >= 36) probMap[y * detW + x] = 0.95; // right arm lower than left arm top -> climbs UP
      }
    }
    for (let y = 39; y <= 41; y++) {
      for (let x = 20; x <= 27; x++) probMap[y * detW + x] = 0.95; // bottom bar connecting arms
    }
    // 1x1 tiny component (< minSize=2)
    probMap[55 * detW + 5] = 0.95;
    // Low detScore component (< boxThresh=0.4)
    for (let y = 50; y <= 56; y++) {
      for (let x = 40; x <= 48; x++) probMap[y * detW + x] = 0.32;
    }

    const boxes = extractDbNetBoxes(probMap, detW, detH, 640, 640, {
      thresh: 0.3,
      boxThresh: 0.4,
      minSize: 2,
      useDilation: true,
    });
    expect(boxes.length).toBe(3);
    expect(boxes[0].normBbox[0]).toBeLessThan(boxes[1].normBbox[0]); // left before right on same band
    expect(boxes[1].normBbox[1]).toBeLessThan(boxes[2].normBbox[1]); // band 1 before band 2

    // Tiny output pixel size filter (x1 - x0 < 4) when srcW is tiny
    const tinyScale = extractDbNetBoxes(probMap, detW, detH, 10, 10, {
      thresh: 0.3,
      boxThresh: 0.5,
      useDilation: false,
    });
    expect(tinyScale).toEqual([]);

    // maxCandidates truncation
    const capped = extractDbNetBoxes(probMap, detW, detH, 640, 640, {
      thresh: 0.3,
      boxThresh: 0.4,
      maxCandidates: 2,
    });
    expect(capped.length).toBe(2);
  });
});

describe('runPageOcr', () => {
  it('runs det + rec ORT sessions, handles getData() and .data, filters by conf, and disposes tensors safely', async () => {
    const detW = 64;
    const detH = 64;
    const probMap = new Float32Array(detW * detH);
    for (let y = 6; y <= 14; y++) {
      for (let x = 10; x <= 30; x++) probMap[y * detW + x] = 0.9;
    }
    for (let y = 30; y <= 38; y++) {
      for (let x = 10; x <= 30; x++) probMap[y * detW + x] = 0.85;
    }

    const disposedInputs: boolean[] = [];
    const ort = {
      Tensor: class {
        type: string;
        data: Float32Array;
        dims: number[];
        constructor(type: string, data: Float32Array, dims: number[]) {
          this.type = type;
          this.data = data;
          this.dims = dims;
        }
        dispose() {
          disposedInputs.push(true);
        }
      },
    };

    const detOutDispose = vi.fn(() => {
      throw new Error('already disposed');
    });
    const detSession = {
      inputNames: ['img'],
      outputNames: ['prob'],
      async run() {
        return {
          prob: {
            dims: [1, 1, detH, detW],
            async getData() {
              return probMap;
            },
            dispose: detOutDispose,
          },
        };
      },
    };

    const charList = buildCtcDict('A\nB');
    let recCall = 0;
    const recOutDispose = vi.fn();
    const recSession = {
      // No inputNames/outputNames -> tests fallback 'x' / Object.values(out)[0]
      async run() {
        recCall++;
        const T = 2;
        const C = charList.length;
        const probs = new Float32Array(T * C).fill(0.01);
        if (recCall === 1) {
          probs[0 * C + 1] = 0.95; // 'A'
          probs[1 * C + 2] = 0.90; // 'B'
        } else {
          // Low confidence -> filtered out
          probs[0 * C + 1] = 0.2;
          probs[1 * C + 0] = 0.1;
        }
        return {
          custom_out: {
            dims: [1, T, C],
            data: probs, // plain .data without getData()
            dispose: recOutDispose,
          },
        };
      },
    };

    const img = makeSolidRgba(64, 64, 255, 255, 255);
    const res = await runPageOcr(ort as never, detSession as never, recSession as never, charList, img, {
      recConfThresh: 0.4,
      det: { max_side_len: 64, thresh: 0.3, box_thresh: 0.4 },
      rec: { blank_idx: 0, img_height: 48 },
    });

    expect(res.detCount).toBe(2);
    expect(res.recCount).toBe(1);
    expect(res.detections[0].text).toBe('AB');
    expect(res.detections[0].conf).toBeCloseTo(0.925, 3);
    expect(disposedInputs.length).toBe(3); // 1 det + 2 rec
    expect(detOutDispose).toHaveBeenCalledTimes(1);
    expect(recOutDispose).toHaveBeenCalledTimes(2);
  });

  it('handles missing rec dims fallback', async () => {
    const probMap = new Float32Array(32 * 32);
    for (let y = 4; y <= 12; y++) {
      for (let x = 4; x <= 20; x++) probMap[y * 32 + x] = 0.9;
    }
    const ort = {
      Tensor: class {
        type: string;
        data: Float32Array;
        dims: number[];
        constructor(type: string, data: Float32Array, dims: number[]) {
          this.type = type;
          this.data = data;
          this.dims = dims;
        }
      },
    };
    const detSession = {
      async run() {
        return { fetch_name_0: { data: probMap } };
      },
    };
    const recSession = {
      async run() {
        return { fetch_name_0: { data: new Float32Array(0) } };
      },
    };
    const res = await runPageOcr(ort as never, detSession as never, recSession as never, ['blank', 'A', ' '], makeSolidRgba(32, 32, 0, 0, 0));
    expect(res.detCount).toBe(1);
    expect(res.recCount).toBe(0);
  });
});

describe('refineBekernWithOcrJs', () => {
  it('returns empty tokens on empty/non-array input', () => {
    const r = refineBekernWithOcrJs([], []);
    expect(r.tokens).toEqual([]);
    expect(r.stats.spansTotal).toBe(0);
    const r2 = refineBekernWithOcrJs(null as unknown as string[], null as unknown as []);
    expect(r2.tokens).toEqual([]);
  });

  it('injects title, composer, part_name, tempo, dir, reh, harm, txt, and sys_lyr while preserving dyn-* and txt_* prefix', () => {
    const tokens = [
      '<schema:full>',
      '<sys>', // leading <sys> before seenNonHeader
      '<title>', 'OldTitle', '</text_span>',
      '<composer>', 'OldComp', '</text_span>',
      '<part_name>', 'P1', '</text_span>',
      '<tempo>', 'txt_Old', 'txt_Tempo', '</text_span>',
      '<reh>', '@0', 'X', '</text_span>',
      '<harm>', '@1', 'C', '</text_span>',
      '<dir>', 'oldDir', '</text_span>', // no @N anchor
      '<txt>', '@2', 'note', '</text_span>',
      'dyn-f', 'hairpin-cresc', 'nav-segno',
      'rest', 'quarter', // rest must not count as pitched note
      'quarter', 'C', '4', 'quarter', 'D', '4', 'half', 'E', '4', 'bar',
      '<sys_lyr:v=1>', 'v=1', 'lyr-ext', '@0', 'lyr-beg', 'oldWord', '@1', 'lyr-end', '@2', '</text_span>',
      '<sys>',
      '<part_name>', 'UnmatchedPart', '</text_span>',
      '<title>', 'UnclosedTitle',
    ];

    const detections = [
      null,
      { bbox: [0.1, 0.1, 0.2, 0.2], text: '   ', conf: 0.9 }, // empty text -> skipped
      { bbox: [100, 100, 200, 200], text: 'PixelBoxIgnored', conf: 0.9 }, // > 1.01 without normBbox -> skipped
      { bbox: [0.30, 0.03, 0.70, 0.09], text: 'Sonata No 1', conf: 0.95 }, // bbox in [0..1] accepted
      { normBbox: [0.72, 0.10, 0.94, 0.14], text: 'L. Beethoven', conf: 0.92 },
      { normBbox: [0.02, 0.25, 0.15, 0.30], text: 'Violin I', conf: 0.90 },
      { normBbox: [0.10, 0.20, 0.26, 0.24], text: 'Allegro vivace', conf: 0.91 },
      { normBbox: [0.22, 0.20, 0.26, 0.24], text: 'B', conf: 0.89 },
      { normBbox: [0.45, 0.20, 0.58, 0.24], text: 'Bb 6', conf: 0.94 },
      { normBbox: [0.18, 0.26, 0.30, 0.30], text: 'espressivo', conf: 0.88 },
      { normBbox: [0.75, 0.26, 0.90, 0.30], text: 'coda note', conf: 0.86 },
      // Left-margin box in lyric corridor -> skipped as part label
      { normBbox: [0.02, 0.40, 0.14, 0.45], text: 'Vln', conf: 0.99 },
      // Lyric boxes (with hyphen + multiple syllables + non-letter token)
      { normBbox: [0.18, 0.42, 0.45, 0.48], text: 'Mor-gen 123', conf: 0.93 },
      { normBbox: [0.50, 0.42, 0.70, 0.48], text: 'licht—hell', conf: 0.92 },
    ];

    const { tokens: out, stats } = refineBekernWithOcrJs(tokens, detections as never, {
      confThresh: 0.45,
      ocrMs: 42,
    });

    const joined = out.join(' ');
    expect(stats.ocrMs).toBe(42);
    expect(stats.spansFilled).toBe(9);
    expect(stats.spansTotal).toBe(11);
    expect(joined).toContain('<title> Sonata No 1 </text_span>');
    expect(joined).toContain('<composer> L. Beethoven </text_span>');
    expect(joined).toContain('<part_name> Violin I </text_span>');
    expect(joined).toContain('<tempo> txt_Allegro txt_vivace </text_span>');
    expect(joined).toContain('<reh> @0 B </text_span>');
    expect(joined).toContain('<harm> @1 Bb6 </text_span>');
    expect(joined).toContain('<dir> espressivo </text_span>');
    expect(joined).toContain('<txt> @2 coda note </text_span>');
    expect(joined).toContain('dyn-f hairpin-cresc nav-segno');
    expect(joined).toContain('<sys_lyr:v=1> v=1 lyr-ext @0 lyr-beg Mor @1 lyr-end gen @2 licht </text_span>');
    expect(joined).toContain('<part_name> UnmatchedPart </text_span>');
    expect(joined.endsWith('<title> UnclosedTitle')).toBe(true);
  });

  it('handles unmatched composer/dir/title, systemBands override, fewer syllables than slots, and Always-OCR omission', () => {
    const tokens = [
      '<title>', 'KeepTitle', '</text_span>',
      '<composer>', 'KeepComp', '</text_span>',
      '<dir>', 'KeepDir', '</text_span>',
      '<sys_lyr>', 'v=1', '@0', 'hallucinated', 'lyr-beg', '@1', 'word', '</text_span>',
      '<sys_lyr>', '@0', '@1', '@2', '</text_span>',
    ];

    // Low conf detection (0.2 < confThresh 0.45) and one single-syllable lyric box for second span
    const detections = [
      { normBbox: [0.3, 0.05, 0.7, 0.1], text: 'IgnoredLowConf', conf: 0.2 },
    ];
    const rEmpty = refineBekernWithOcrJs(tokens, detections, { systemBands: [[0.1, 0.9]] });
    const jEmpty = rEmpty.tokens.join(' ');
    expect(rEmpty.stats.spansFilled).toBe(0);
    expect(rEmpty.stats.lyricSpansOmitted).toBe(2);
    expect(jEmpty).toContain('<title> KeepTitle </text_span>');
    expect(jEmpty).toContain('<composer> KeepComp </text_span>');
    expect(jEmpty).toContain('<dir> KeepDir </text_span>');
    expect(jEmpty).toContain('<sys_lyr> v=1 @0 lyr-beg @1 </text_span>');
    expect(jEmpty).not.toContain('hallucinated');

    // Partial syllable fill (1 syllable for 2 slots)
    const rPartial = refineBekernWithOcrJs(
      ['<sys_lyr>', '@0', 'lyr-beg', '@1', 'lyr-end', '</text_span>'],
      [{ normBbox: [0.2, 0.5, 0.4, 0.6], text: 'Sing', conf: 0.9 }],
      { systemBands: [[0.1, 0.9]] },
    );
    expect(rPartial.tokens).toEqual(['<sys_lyr>', '@0', 'lyr-beg', 'Sing', '@1', 'lyr-end', '</text_span>']);
  });
});
