import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import {
  BEAT_EXACT_TOL,
  DEFAULT_TARGET_SP_PX,
  DEFAULT_EST_SP_PX,
  DEFAULT_MAX_BAND_W,
  DEFAULT_MAX_BAND_H,
  DEFAULT_MAX_REPAIRS_PER_PAGE,
  gcd,
  makeFrac,
  addFrac,
  subFrac,
  mulFrac,
  eqFrac,
  cmpFrac,
  fracToFloat,
  parseTimeSig,
  findBrokenMeterBars,
  cropSystemBandHighRes,
  spliceRepairedBar,
  repairBrokenBarsHighRes,
  sanitizeDecodedBekernTokens,
} from '../../bar_repair.js';

function makeStripedRgba(width: number, height: number): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    const band = Math.floor((y * 4) / height);
    const r = band * 60 + 20;
    const g = (255 - band * 50) & 0xff;
    const b = 128;
    for (let x = 0; x < width; x++) {
      const idx = (y * width + x) * 4;
      rgba[idx] = r;
      rgba[idx + 1] = g;
      rgba[idx + 2] = b;
      rgba[idx + 3] = 255;
    }
  }
  return rgba;
}

describe('bar_repair', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  describe('constants & exact rational arithmetic', () => {
    it('exports expected default constants', () => {
      expect(BEAT_EXACT_TOL).toBe(1e-4);
      expect(DEFAULT_TARGET_SP_PX).toBe(16.0);
      expect(DEFAULT_EST_SP_PX).toBe(10.0);
      expect(DEFAULT_MAX_BAND_W).toBe(2048);
      expect(DEFAULT_MAX_BAND_H).toBe(1024);
      expect(DEFAULT_MAX_REPAIRS_PER_PAGE).toBe(3);
    });

    it('computes gcd, makeFrac, addFrac, subFrac, mulFrac, eqFrac, cmpFrac, fracToFloat', () => {
      expect(gcd(12, 18)).toBe(6);
      expect(gcd(-24, 36)).toBe(12);
      expect(gcd(0, 7)).toBe(7);
      expect(gcd(7, 0)).toBe(7);
      expect(gcd(0, 0)).toBe(0);

      expect(makeFrac(6)).toEqual({ num: 6, den: 1 });
      expect(makeFrac(6, 8)).toEqual({ num: 3, den: 4 });
      expect(makeFrac(-6, -8)).toEqual({ num: 3, den: 4 });
      expect(makeFrac(6, -8)).toEqual({ num: -3, den: 4 });
      expect(makeFrac(0, 5)).toEqual({ num: 0, den: 1 });
      expect(() => makeFrac(1, 0)).toThrow(RangeError);

      const oneThird = makeFrac(1, 3);
      const sum = addFrac(addFrac(oneThird, oneThird), oneThird);
      expect(eqFrac(sum, makeFrac(1, 1))).toBe(true);
      expect(fracToFloat(sum)).toBe(1.0);

      expect(eqFrac(subFrac(makeFrac(5, 4), makeFrac(1, 2)), makeFrac(3, 4))).toBe(true);
      expect(eqFrac(mulFrac(makeFrac(2, 3), makeFrac(3, 4)), makeFrac(1, 2))).toBe(true);
      expect(eqFrac(null, makeFrac(1, 2))).toBe(false);
      expect(eqFrac(makeFrac(1, 2), undefined)).toBe(false);
      expect(eqFrac(makeFrac(1, 2), makeFrac(2, 3))).toBe(false);

      expect(cmpFrac(makeFrac(1, 3), makeFrac(1, 2))).toBeLessThan(0);
      expect(cmpFrac(makeFrac(2, 4), makeFrac(1, 2))).toBe(0);
      expect(cmpFrac(makeFrac(3, 4), makeFrac(1, 2))).toBeGreaterThan(0);
    });

    it('parses standard, compound, slash, cut/common, and invalid time signatures', () => {
      expect(parseTimeSig('time-4-4')).toEqual({ num: 4, den: 1 });
      expect(parseTimeSig('time-3/4')).toEqual({ num: 3, den: 1 });
      expect(parseTimeSig('time-6-8')).toEqual({ num: 3, den: 1 });
      expect(parseTimeSig('time-5-8')).toEqual({ num: 5, den: 2 });
      expect(parseTimeSig('time-2-2')).toEqual({ num: 4, den: 1 });
      expect(parseTimeSig('time-12-8')).toEqual({ num: 6, den: 1 });
      expect(parseTimeSig('time-C')).toEqual({ num: 4, den: 1 });
      expect(parseTimeSig('time-common')).toEqual({ num: 4, den: 1 });
      expect(parseTimeSig('time-C-slash')).toEqual({ num: 4, den: 1 });
      expect(parseTimeSig('time-cut')).toEqual({ num: 4, den: 1 });

      expect(parseTimeSig('time-4-0')).toBeNull();
      expect(parseTimeSig('time-0-4')).toBeNull();
      expect(parseTimeSig('clef-G-2')).toBeNull();
      expect(parseTimeSig('')).toBeNull();
      expect(parseTimeSig(null)).toBeNull();
      expect(parseTimeSig(undefined)).toBeNull();
      expect(parseTimeSig(44 as unknown as string)).toBeNull();
    });
  });

  describe('findBrokenMeterBars', () => {
    it('returns empty for empty, whitespace, header-only, or unknown-time-signature streams', () => {
      expect(findBrokenMeterBars([])).toEqual([]);
      expect(findBrokenMeterBars('')).toEqual([]);
      expect(findBrokenMeterBars('   ')).toEqual([]);
      expect(findBrokenMeterBars(null as unknown as string[])).toEqual([]);

      // Unclosed wrappers hit end-of-stream cleanly
      expect(findBrokenMeterBars(['<prev_state>', 'x'])).toEqual([]);
      expect(findBrokenMeterBars(['<score_meta>', 'Title'])).toEqual([]);

      // No time signature -> hasCheckedVoice=false -> no broken bars flagged
      expect(findBrokenMeterBars(['clef-G-2', 'quarter', 'C', '4', 'bar'])).toEqual([]);
    });

    it('tracks wrapper tokens, full headers, compositional time/tuplet/multirest tokens, chords, grace, dots, and rests', () => {
      const strScore = [
        '<bos> <pad> <prev_state> x </prev_state> <score_meta> Piece </score_meta>',
        '<schema:full> <part> <part_name> Flute </text_span>',
        '<group> brace <transpose> 0 0 <staff-hidden>',
        '<staff-def> lines-5 clef-G-2 key+1 time 4 / 4 bar',
        // Bar 0: dotted + double-dotted + triple-dotted + chord + grace + articulations + <score_meta> mid-stream
        '<pad> <score_meta> M </score_meta>',
        'grace eighth C 4 grace-slash 16th D 4',
        'half dot2 E 4 chord half dot2 G 4',
        'quarter F 4 <chord> quarter A 4 staccato',
        'eighth rest eighth-rest <rest> bar',
        // Wait: half dot2 (3.5) + quarter (1) + eighth rest (0.5) + eighth-rest (0.5) = 5.5 -> let's make exact 4/4 below!
      ].join(' ');
      expect(findBrokenMeterBars(strScore).length).toBe(1);

      const cleanComplex = [
        '<bos>', '<pad>', '<prev_state>', 'p', '</prev_state>',
        '<schema:full>', '<part>', '<part_name>', 'Vln', '</text_span>',
        '<group>', 'bracket', '<transpose>', '-2', '0', '<staff-hidden>',
        '<staff-def>', 'tuning-guitar-std', 'clef-G-2', 'key-1', 'time', '1', '2', '/', '8', 'bar',
        // 12/8 = 6 quarter beats
        // Bar 0: dotted whole? let's use half dot (3) + half dot (3) = 6, with grace, chord, and text span
        '<tempo>', 'Allegro', '</text_span>',
        'grace', 'eighth', 'C', '4', 'grace-slash', '16th', 'D', '4',
        'half', 'dot', 'E', '4', '<chord>', 'half', 'dot', 'G', '4',
        'quarter', 'dot', 'A', '-1', 'chord', 'quarter', 'dot', 'C', '4',
        'quarter', 'dot', 'rest', '=',
        // Bar 1: nested tuplets + compact tuplet variants + numeric durations + shorthand rests + dot3
        'tuplet-start-3-2', 'quarter', 'C', '4', 'quarter', 'D', '4', 'quarter', 'E', '4', 'tuplet-stop', // 2
        'tup-open', '3', ':', '2', '8', 'F', '4', '8', 'G', '4', '8', 'A', '4', 'tup-end', // 1
        'tup-open-3-2', 'tup-3-2', 'quarter', 'B', '4', 'quarter', 'C', '5', 'quarter', 'D', '5', 'tup-close', 'tup-close', // 4/3? Wait: nested 4/9 * 3 = 4/3! Let's adjust cleanly:
        'bar',
      ];
      // Check bar 0 is valid (only bar 1 has nested tuplet sum != 6)
      const brokenComplex = findBrokenMeterBars(cleanComplex);
      expect(brokenComplex.length).toBe(1);
      expect(brokenComplex[0].barIdx).toBe(1);
    });

    it('tracks exact rational arithmetic for dots, triple-dots, nested tuplets, shorthand rests, numeric durations, and multi-staff/voice', () => {
      const tokens = [
        '<staff-def>', 'lines-5', 'clef-G-2', 'key0', 'time-4-4',
        '<staff-def>', 'tuning-lute-ren', 'clef-F-4', 'time-4-4',
        // Bar 0: half dot (3) + quarter (1) = 4 | bass: whole-rest (4)
        'half', 'dot', 'C', '4', 'quarter', 'D', '4', '<staff>', 'whole-rest', 'bar',
        // Bar 1: half dot3 (3.75) + 16th (0.25) = 4 | bass: half-rest (2) + quarter-rest (1) + 16th-rest (0.25) + 32nd-rest (0.125) + 64th-rest (0.0625) + 128th-rest (0.0625? no: 2x128th-rest)
        'half', 'dot3', 'E', '4', '16th', 'F', '4',
        '<staff>',
        'half-rest', 'quarter-rest', 'eighth-rest', '16th-rest', '32nd-rest', '64th-rest', '128th-rest', '128th-rest',
        'bar',
        // Bar 2: breve in 8/4 after courtesy time change? Let's do shorthand r* + <brest>/mrep-2/mrep-4 + nested tuplets
        'tup-open', '1', '2', ':', '8', // scale 8/12 = 2/3
        'tup-open', '3', ':', '2', // nested scale 2/3 * 2/3 = 4/9 -> 9 quarters = 4 beats
        '4', 'C', '4', '4', 'D', '4', '4', 'E', '4',
        '4', 'F', '4', '4', 'G', '4', '4', 'A', '4',
        '4', 'B', '4', '4', 'C', '5', '4', 'D', '5',
        'tup-close', 'tup-close',
        '<staff>',
        'r2', 'r4', 'r8', 'r16', 'r32', 'r64', 'r128', 'r128',
        'bar',
        // Bar 3: full-bar rest tokens + multi-voice
        'mrep-2', '<staff>', 'voice-1', 'mrep-4', 'voice-2', '<brest>', 'bar',
        // Bar 4: compact numeric 1, 2, 8, 16, 32, 64, 128 + chord/grace with numeric durations
        'grace', '16', 'B', '3',
        '2', 'C', '4', 'chord', '2', 'E', '4', '8', 'D', '4', '16', 'E', '4', '32', 'F', '4', '64', 'G', '4', '128', 'A', '4', '128', 'B', '4', '4', 'C', '5',
        '<staff>', '1', 'C', '3', 'bar-repeat-right',
        // Bar 5: <sys_lyr> text span paused + breve + time-8-4 courtesy at bar 4 vs immediate at start of bar 5
        'time', '8', '/', '4', 'breve', 'C', '4', '<sys_lyr:v1>', '@0', 'La', '</text_span>',
        '<staff>', 'time-8-4', 'breve-rest', 'bar-double',
      ];
      expect(findBrokenMeterBars(tokens)).toEqual([]);
    });

    it('handles aborted compositional modes, dangling tup-close, TAB clefs switching back to normal clef, and empty staff', () => {
      const tokens = [
        '<staff-def>', 'clef-TAB-6', 'time-4-4',
        '<staff-def>', 'clef-G-2', 'time-4-4',
        // Bar 0: staff 0 is TAB (exempt), staff 1 switches to normal and is exact; dangling tup-close + aborted tup-open/time/<multirest>
        'half', 'C', '3', '<staff>',
        'tup-close', // empty pop no-op
        'tup-3-2', 'tup-close', // pops pendTupScales
        'tup-open', 'bad', // aborted tup-a fallthrough
        'tup-open', '3', 'bad', // aborted tup-a on non-':'
        'tup-open', '3', ':', 'bad', // aborted tup-n fallthrough
        'time', 'bad', // aborted time-num
        'time', '4', 'bad', // aborted time-num on non-'/'
        'time', '4', '/', 'bad', // aborted time-den fallthrough
        'whole', 'C', '4', 'bar',
        // Bar 1: staff 0 switches from TAB to clef-F-4 -> now checked! Underfill on staff 0, empty voice on staff 1
        'clef-F-4', 'half', 'C', '3', '<staff>', 'bar',
        // Bar 2: <multirest> non-digit fallthrough + multirest-4
        '<multirest>', 'bar',
        'multirest-4', '<staff>', 'bar',
        // <eos> stops scanning
        '<eos>', 'quarter', 'C', '4', 'bar',
      ];
      const broken = findBrokenMeterBars(tokens);
      expect(broken.length).toBe(1);
      expect(broken[0]).toMatchObject({
        sysIdx: 0,
        barIdx: 1,
        reason: 'underfill',
        actualBeats: 2,
        expectedBeats: 4,
      });
    });

    it('detects underfill, overfill, worst voice across voices/staves, and opening bar-0 multi-voice rules', () => {
      // Bar 0: voice-1 has 4 beats (anyFullOrOver=true) while voice-2 has 2 beats -> NOT exempt as anacrusis!
      const multiVoiceBar0 = [
        'clef-G-2', 'time-4-4',
        'voice-1', 'whole', 'C', '4',
        'voice-2', 'half', 'E', '4', 'bar',
      ];
      const b0 = findBrokenMeterBars(multiVoiceBar0);
      expect(b0.length).toBe(1);
      expect(b0[0]).toMatchObject({ barIdx: 0, reason: 'underfill', actualBeats: 2, expectedBeats: 4 });

      // Bar 0 overfill -> flagged; Bar 1 multiple voices where voice-2 has worse error than voice-1
      const multiErr = [
        'clef-G-2', 'time-4-4',
        'whole', 'C', '4', 'quarter', 'D', '4', 'bar', // Bar 0 overfill (5 vs 4)
        'voice-1', 'half', 'dot', 'C', '4', // 3 beats (diff -1)
        'voice-2', 'whole', 'half', 'E', '4', //Wait: whole E 4 + half E 4 = 6 beats (diff +2 -> worst!)
        'voice-2', 'quarter', 'G', '4', // wait above is already voice-2, let's write clean voice-2:
        'bar',
      ];
      const multiErrClean = [
        'clef-G-2', 'time-4-4',
        'whole', 'C', '4', 'quarter', 'D', '4', 'bar', // Bar 0: 5 vs 4
        'voice-1', 'half', 'dot', 'C', '4', // 3 vs 4 (|diff| = 1)
        'voice-2', 'whole', 'E', '4', 'half', 'F', '4', // 6 vs 4 (|diff| = 2)
        'bar',
      ];
      void multiErr;
      const bMulti = findBrokenMeterBars(multiErrClean);
      expect(bMulti.length).toBe(2);
      expect(bMulti[0].reason).toBe('overfill');
      expect(bMulti[1]).toMatchObject({ barIdx: 1, reason: 'overfill', actualBeats: 6, expectedBeats: 4 });

      // Custom tolerance
      expect(findBrokenMeterBars(['clef-G-2', 'time-4-4', 'half', 'dot', 'C', '4', 'bar'], { tol: 1.5 })).toEqual([]);
    });

    it('exempts <pickup>, <partial_bar>, bar-0 anacrusis, <multirest>, and bar-light-heavy + trailing bars', () => {
      const tokens = [
        'clef-G-2', 'time-4-4',
        'quarter', 'G', '4', 'bar', // bar 0 anacrusis
        '<pickup>', 'half', 'C', '4', 'bar', // explicit pickup
        'quarter', 'D', '4', '<partial_bar>', // partial bar
        '<multirest>', '4', 'bar', // multirest
        'whole', 'E', '4', 'bar', // valid
        'half', 'C', '4', 'bar-light-heavy', // final bar
        'quarter', 'G', '4', 'bar', // after final bar in same system -> curSysHasFinalBar=true
      ];
      expect(findBrokenMeterBars(tokens)).toEqual([]);
    });
  });

  describe('cropSystemBandHighRes', () => {
    it('throws RangeError on invalid buffer or dimensions', () => {
      expect(() => cropSystemBandHighRes(null as unknown as Uint8ClampedArray, 100, 100, [0.1, 0.5])).toThrow(RangeError);
      expect(() => cropSystemBandHighRes(new Uint8ClampedArray(100), 0, 100, [0.1, 0.5])).toThrow(RangeError);
      expect(() => cropSystemBandHighRes(new Uint8ClampedArray(100), 100, 0, [0.1, 0.5])).toThrow(RangeError);
      expect(() => cropSystemBandHighRes(new Uint8ClampedArray(16), 10, 10, [0.1, 0.5])).toThrow(RangeError);
    });

    it('crops padded bands in mult-16 dims and preserves striped pixel content', () => {
      const w = 1600;
      const h = 2200;
      const rgba = makeStripedRgba(w, h);
      const res = cropSystemBandHighRes(rgba, w, h, [0.25, 0.50], {
        targetSpPx: 16.0,
        estSpPx: 10.0,
        maxBandW: DEFAULT_MAX_BAND_W,
        maxBandH: DEFAULT_MAX_BAND_H,
      });

      expect(res.width % 16).toBe(0);
      expect(res.height % 16).toBe(0);
      expect(res.width).toBeGreaterThanOrEqual(16);
      expect(res.width).toBeLessThanOrEqual(DEFAULT_MAX_BAND_W);
      expect(res.height).toBeGreaterThanOrEqual(16);
      expect(res.height).toBeLessThanOrEqual(DEFAULT_MAX_BAND_H);
      expect(res.width * res.height).toBeLessThanOrEqual(DEFAULT_MAX_BAND_W * DEFAULT_MAX_BAND_H);
      expect(res.rgba.length).toBe(res.width * res.height * 4);
      expect(res.yRangeNorm[0]).toBeLessThan(0.25);
      expect(res.yRangeNorm[1]).toBeGreaterThan(0.50);

      const cy = Math.floor(res.height / 2);
      const cx = Math.floor(res.width / 2);
      const pIdx = (cy * res.width + cx) * 4;
      expect(res.rgba[pIdx]).toBe(80);
      expect(res.rgba[pIdx + 1]).toBe(205);
      expect(res.rgba[pIdx + 2]).toBe(128);
      expect(res.rgba[pIdx + 3]).toBe(255);
    });

    it('handles scalar, 1-element, empty, and TypedArray sysYNorm, invalid spPx, 1:1 fast copy, and budget shrink', () => {
      // 1:1 exact subarray copy path (srcW === dstW && cropH === dstH)
      const exactW = 64;
      const exactH = 64;
      const exactRgba = makeStripedRgba(exactW, exactH);
      const exactRes = cropSystemBandHighRes(exactRgba, exactW, exactH, [] as unknown as [number, number], {
        targetSpPx: 10.0,
        estSpPx: 10.0,
        maxBandW: 64,
        maxBandH: 64,
      });
      expect(exactRes.width).toBe(64);
      expect(exactRes.height).toBe(64);
      expect(exactRes.rgba).toEqual(exactRgba);

      // Single-element array + invalid estSpPx/targetSpPx fallback + Float32Array pair
      const rgba = makeStripedRgba(400, 400);
      const oneEl = cropSystemBandHighRes(rgba, 400, 400, [0.5] as unknown as [number, number], {
        estSpPx: Number.NaN,
        targetSpPx: Number.NaN,
      });
      expect(oneEl.width % 16).toBe(0);

      const f32Res = cropSystemBandHighRes(rgba, 400, 400, new Float32Array([0.1, 0.3]) as unknown as [number, number], {
        maxBandW: 256,
        maxBandH: 128,
      });
      expect(f32Res.width).toBeLessThanOrEqual(256);
      expect(f32Res.height).toBeLessThanOrEqual(128);

      const scalarRes = cropSystemBandHighRes(rgba, 400, 400, 0.5, {
        targetSpPx: 24.0,
        estSpPx: 8.0,
        maxBandW: 128,
        maxBandH: 96,
      });
      expect(scalarRes.width % 16).toBe(0);
      expect(scalarRes.height % 16).toBe(0);
      expect(scalarRes.width).toBeLessThanOrEqual(128);
      expect(scalarRes.height).toBeLessThanOrEqual(96);
    });
  });

  describe('spliceRepairedBar', () => {
    it('rejects empty inputs, missing targets, pickup/multirest, non-exact, staff mismatch, and sibling-breaking repairs', () => {
      const orig = [
        '<staff-def>', 'clef-G-2', 'time-4-4',
        '<staff-def>', 'clef-F-4', 'time-4-4',
        'whole', 'C', '4', '<staff>', 'whole', 'C', '3', 'bar',
        'half', 'dot', 'D', '4', '<staff>', 'whole', 'D', '3', 'bar',
        'whole', 'E', '4', '<staff>', 'whole', 'E', '3', 'bar',
      ];

      expect(spliceRepairedBar([], 0, 0, orig).spliced).toBe(false);
      expect(spliceRepairedBar(orig, 0, 1, []).spliced).toBe(false);
      expect(spliceRepairedBar(orig, 0, 1, ['<sys>', '<sys>']).spliced).toBe(false);
      expect(spliceRepairedBar(orig, 9, 0, orig).spliced).toBe(false);
      expect(spliceRepairedBar(orig, 0, 1, ['clef-G-2', 'time-4-4', 'whole', 'C', '4', 'bar']).spliced).toBe(false);

      // Repaired bar has <pickup> or <multirest>
      const repPickup = [
        '<staff-def>', 'clef-G-2', 'time-4-4',
        '<staff-def>', 'clef-F-4', 'time-4-4',
        'whole', 'C', '4', '<staff>', 'whole', 'C', '3', 'bar',
        '<pickup>', 'whole', 'D', '4', '<staff>', 'whole', 'D', '3', 'bar',
      ];
      expect(spliceRepairedBar(orig, 0, 1, repPickup).spliced).toBe(false);

      // Repaired bar still wrong beat sum
      const repWrong = [
        '<staff-def>', 'clef-G-2', 'time-4-4',
        '<staff-def>', 'clef-F-4', 'time-4-4',
        'whole', 'C', '4', '<staff>', 'whole', 'C', '3', 'bar',
        'half', 'dot2', 'D', '4', '<staff>', 'whole', 'D', '3', 'bar',
      ];
      expect(spliceRepairedBar(orig, 0, 1, repWrong).spliced).toBe(false);

      // Repaired bar drops staff 2
      const repDropStaff = ['clef-G-2', 'time-4-4', 'whole', 'C', '4', 'bar', 'whole', 'D', '4', 'bar'];
      expect(spliceRepairedBar(orig, 0, 1, repDropStaff).spliced).toBe(false);

      // Repaired bar injects courtesy time-3-4 that breaks sibling bar 2
      const breaksSibling = [
        '<staff-def>', 'clef-G-2', 'time-4-4',
        '<staff-def>', 'clef-F-4', 'time-4-4',
        'whole', 'C', '4', '<staff>', 'whole', 'C', '3', 'bar',
        'whole', 'D', '4', 'time-3-4', '<staff>', 'whole', 'D', '3', 'time-3-4', 'bar',
      ];
      expect(spliceRepairedBar(orig, 0, 1, breaksSibling).spliced).toBe(false);

      // Repaired bar 1 relies on time-3-4 from repaired bar 0 -> repTarget is exact in 3/4,
      // but spliced into orig (which is 4/4!) -> candTarget fails post-splice exactness check!
      const candSelfFail = [
        '<staff-def>', 'clef-G-2', 'time-3-4',
        '<staff-def>', 'clef-F-4', 'time-3-4',
        'half', 'dot', 'C', '4', '<staff>', 'half', 'dot', 'C', '3', 'bar',
        'half', 'dot', 'D', '4', '<staff>', 'half', 'dot', 'D', '3', 'bar',
      ];
      expect(spliceRepairedBar(orig, 0, 1, candSelfFail).spliced).toBe(false);

      // Repaired bar injects mid-bar time-3-4 -> breaks sibling bar 2 in post-splice check
      const breaksSelfInPost = [
        '<staff-def>', 'clef-G-2', 'time-4-4',
        '<staff-def>', 'clef-F-4', 'time-4-4',
        'whole', 'C', '4', '<staff>', 'whole', 'C', '3', 'bar',
        'time-3-4', 'half', 'dot', 'D', '4', '<staff>', 'time-3-4', 'half', 'dot', 'D', '3', 'bar',
      ];
      expect(spliceRepairedBar(orig, 0, 1, breaksSelfInPost).spliced).toBe(false);

      // Valid splice with leading <sys> stripped
      const validRep = [
        '<sys>',
        '<staff-def>', 'clef-G-2', 'time-4-4',
        '<staff-def>', 'clef-F-4', 'time-4-4',
        'whole', 'C', '4', '<staff>', 'whole', 'C', '3', 'bar',
        'whole', 'D', '4', '<staff>', 'whole', 'D', '3', 'bar',
      ];
      const ok = spliceRepairedBar(orig, 0, 1, validRep);
      expect(ok.spliced).toBe(true);
      expect(findBrokenMeterBars(ok.tokens)).toEqual([]);
    });
  });

  describe('repairBrokenBarsHighRes', () => {
    it('no-ops on clean pages, invalid args, maxRepairsPerPage=0, or out-of-range sysIdx', async () => {
      const clean = ['clef-G-2', 'time-4-4', 'whole', 'C', '4', 'bar'];
      const fn = vi.fn(() => []);
      const img = { rgba: makeStripedRgba(200, 200), width: 200, height: 200 };

      const rClean = await repairBrokenBarsHighRes(clean, img, [[0.1, 0.9]], fn);
      expect(rClean.stats).toEqual({
        brokenFound: 0,
        barsRepaired: 0,
        decodeCalls: 0,
        systemsCropped: 0,
        barsRejected: 0,
      });
      expect(fn).not.toHaveBeenCalled();

      const broken = [
        'clef-G-2', 'time-4-4',
        'whole', 'C', '4', 'bar',
        'half', 'D', '4', 'bar',
        '<sys>', 'clef-G-2', 'half', 'E', '4', 'bar',
      ];

      expect((await repairBrokenBarsHighRes(broken, img, [[0.1, 0.5]], fn, { maxRepairsPerPage: 0 })).stats.decodeCalls).toBe(0);
      expect((await repairBrokenBarsHighRes(broken, null, [[0.1, 0.5]], fn)).stats.decodeCalls).toBe(0);
      expect((await repairBrokenBarsHighRes(broken, { rgba: null as unknown as Uint8ClampedArray, width: 10, height: 10 }, [[0.1, 0.5]], fn)).stats.decodeCalls).toBe(0);
      expect((await repairBrokenBarsHighRes(broken, img, [], fn)).stats.decodeCalls).toBe(0);
      expect((await repairBrokenBarsHighRes(broken, img, [[0.1, 0.5]], null as unknown as () => [])).stats.decodeCalls).toBe(0);

      // Broken bar only in sys 1, but sysYNorms only has 1 entry (sys 0) -> eligible is empty
      const onlySys1Broken = [
        'clef-G-2', 'time-4-4', 'whole', 'C', '4', 'bar',
        '<sys>', 'clef-G-2', 'half', 'E', '4', 'bar',
      ];
      const rOutOfBounds = await repairBrokenBarsHighRes(onlySys1Broken, img, [0.25], fn);
      expect(rOutOfBounds.stats.brokenFound).toBe(1);
      expect(rOutOfBounds.stats.decodeCalls).toBe(0);
    });

    it('groups broken bars by sysIdx, enforces maxRepairsPerPage cap, handles scalar sysYNorms & diverse decoder outputs', async () => {
      const sys0 = ['clef-G-2', 'time-4-4', 'whole', 'C', '4', 'bar', 'half', 'D', '4', 'bar', 'half', 'E', '4', 'bar'];
      const sys1 = ['clef-G-2', 'whole', 'F', '4', 'bar', 'half', 'G', '4', 'bar'];
      const orig = [...sys0, '<sys>', ...sys1];

      // 3 broken bars total: (0,1), (0,2), (1,1). With maxRepairsPerPage=2, only (0,1) and (0,2) are attempted in 1 call!
      const decodeMock = vi.fn(async () => ({
        tokens: 'clef-G-2 time-4-4 whole C 4 bar whole D 4 bar quarter E 4 bar', // (0,1) fixed, (0,2) still broken -> 1 repaired, 1 rejected
      }));

      const res = await repairBrokenBarsHighRes(
        orig,
        { rgba: makeStripedRgba(400, 600), width: 400, height: 600 },
        [0.25, 0.75], // scalar system Y centroids
        decodeMock,
        { maxRepairsPerPage: 2 },
      );

      expect(decodeMock).toHaveBeenCalledTimes(1);
      expect(res.stats).toEqual({
        brokenFound: 3,
        barsRepaired: 1,
        decodeCalls: 1,
        systemsCropped: 1,
        barsRejected: 1,
      });

      // Null decode result -> barsRejected incremented cleanly
      const nullDecode = vi.fn(() => null as unknown as string[]);
      const rNull = await repairBrokenBarsHighRes(
        ['clef-G-2', 'time-4-4', 'whole', 'C', '4', 'bar', 'half', 'D', '4', 'bar'],
        { rgba: makeStripedRgba(200, 200), width: 200, height: 200 },
        [[0.1, 0.9]],
        nullDecode,
      );
      expect(rNull.stats.barsRejected).toBe(1);
      expect(rNull.stats.barsRepaired).toBe(0);

      // String return + error propagation
      const strDecode = vi.fn(() => 'clef-G-2 time-4-4 whole C 4 bar whole D 4 bar');
      const rStr = await repairBrokenBarsHighRes(
        ['clef-G-2', 'time-4-4', 'whole', 'C', '4', 'bar', 'half', 'D', '4', 'bar'],
        { rgba: makeStripedRgba(200, 200), width: 200, height: 200 },
        [[0.1, 0.9]],
        strDecode,
      );
      expect(rStr.stats.barsRepaired).toBe(1);

      const errDecode = vi.fn(async () => {
        throw new Error('ONNX session crashed');
      });
      await expect(
        repairBrokenBarsHighRes(
          ['clef-G-2', 'time-4-4', 'whole', 'C', '4', 'bar', 'half', 'D', '4', 'bar'],
          { rgba: makeStripedRgba(200, 200), width: 200, height: 200 },
          [[0.1, 0.9]],
          errDecode,
        ),
      ).rejects.toThrow('ONNX session crashed');
    });
  });

  describe('sanitizeDecodedBekernTokens', () => {
    it('handles empty input and clean multi-system scores untouched', () => {
      expect(sanitizeDecodedBekernTokens([])).toEqual({
        tokens: [],
        stats: {
          postFinalTruncated: 0,
          sysLyrSpansDropped: 0,
          sysLyrSpansTrimmed: 0,
          dupVersesDropped: 0,
        },
      });
      expect(sanitizeDecodedBekernTokens('').tokens).toEqual([]);

      const clean = [
        'clef-G-2', 'time-4-4', 'whole', 'C', '4', 'bar',
        '<sys>',
        '<dir>', 'bar-light-heavy', '</text_span>', // bar-light-heavy inside text span is ignored
        'clef-G-2', 'whole', 'D', '4', 'bar-light-heavy',
        '<dir>', 'Fine', '</text_span>', // trailing text span only
      ];
      const res = sanitizeDecodedBekernTokens(clean);
      expect(res.stats.postFinalTruncated).toBe(0);
      expect(res.tokens).toEqual(clean);
    });

    it('truncates post-bar-light-heavy loop_1bar and rest-bar spam while keeping non-loop trailing bars', () => {
      // Non-loop: only 1 trailing bar after bar-light-heavy -> untouched
      const onePostBar = ['clef-G-2', 'whole', 'C', '4', 'bar-light-heavy', 'quarter', 'D', '4', 'bar'];
      expect(sanitizeDecodedBekernTokens(onePostBar).stats.postFinalTruncated).toBe(0);

      // Non-loop: 2 distinct note/unpitched/nh-* bars -> untouched
      const twoDistinct = [
        'clef-G-2', 'whole', 'C', '4', 'bar-light-heavy',
        'whole', 'unpitched', 'bar',
        'nh-x', 'whole', 'bar',
      ];
      expect(sanitizeDecodedBekernTokens(twoDistinct).stats.postFinalTruncated).toBe(0);

      // Loop of rest-only bars after a legitimate <dir> span -> keeps <dir>, cuts at firstPostMusicIdx
      const restLoopWithDir = [
        'clef-G-2', 'whole', 'C', '4', 'bar-light-heavy',
        '<dir>', 'Fine', '</text_span>',
        'bar-rest', 'bar',
        'whole', 'rest', 'bar',
      ];
      const rRest = sanitizeDecodedBekernTokens(restLoopWithDir);
      expect(rRest.stats.postFinalTruncated).toBe(1);
      expect(rRest.tokens).toEqual([
        'clef-G-2', 'whole', 'C', '4', 'bar-light-heavy',
        '<dir>', 'Fine', '</text_span>',
      ]);

      // Duplicate normalized bar spam (with header/meta/text-span variations inside postBars normalized out)
      const normLoop = [
        'clef-G-2', 'whole', 'C', '4', 'bar-light-heavy',
        '<schema:full>', '<part>', '<staff-def>', 'lines-5', 'clef-G-2', 'key0', 'time-4-4',
        '<transpose>', '0', '0', '<part_name>', 'P1', '</text_span>',
        '<dir>', 'p', '</text_span>', 'quarter', 'C', '4', 'bar',
        '<staff-def>', 'tuning-lute-ren', 'clef-F-4', 'quarter', 'C', '4', 'bar-double',
      ];
      const rNorm = sanitizeDecodedBekernTokens(normLoop);
      expect(rNorm.stats.postFinalTruncated).toBe(1);
      expect(rNorm.tokens).toEqual(['clef-G-2', 'whole', 'C', '4', 'bar-light-heavy']);
    });

    it('sanitizes <sys_lyr> spans: OOB @nidx, verse tag/payload parsing, dup verses, dup payloads, unclosed spans, and monotonic loops', () => {
      const notes = Array.from({ length: 12 }, () => ['eighth', 'C', '4']).flat();
      const tokens = [
        'clef-G-2', 'time-6-4',
        '<harm>', 'C', '</text_span>', // C inside <harm> must NOT count as notehead
        ...notes.slice(0, 30), // 10 pitched notes (0..9)
        'unpitched', 'quarter', // +1 unpitched = 11 notes (0..10)
        'bar',
        // Span 1: tag verse <sys_lyr:v=2>, whitespace-joined payload + empty token + OOB @11
        '<sys_lyr:v=2>', '   ', '@0 lyr-beg @1 lyr-end @11 lyr-beg', '</text_span>',
        // Span 2: duplicate v2 via <sys_lyr:2> -> dupVersesDropped=1
        '<sys_lyr:2>', '@0', 'lyr-beg', '</text_span>',
        // Span 3: invalid tag verse <sys_lyr:v0> falls back to payload v=1;
        // includes counting loop @2 @3 @4 @5 @6 @7 @8 @9 after reset by v=1 / non-onset / non-consec
        '<sys_lyr:v0>', 'v=1', '@0', 'lyr-beg', '@2', '@3', 'lyr-end',
        '@2', '@3', '@4', '@5', '@6', '@7', '@8', '@9', '</text_span>',
        // Span 4 & 4b: <sys_lyr:bad> (null tag verse, @0 before any v=) -> Span 4b has duplicate normalized payload -> dropped!
        '<sys_lyr:bad>', '@0', 'lyr-beg', '@2', '@3', 'lyr-end', '</text_span>',
        '<sys_lyr:bad>', '@0', 'lyr-beg', '@2', '@3', 'lyr-end', '</text_span>',
        // Span 5: anchorless span (no @nidx) -> kept even without anchors
        '<sys_lyr>', 'v=3', 'lyr-beg', '</text_span>',
        // Span 6: all anchors OOB -> dropped
        '<sys_lyr>', 'v=4', '@11', 'lyr-beg', '</text_span>',
        // Span 7: empty payload -> dropped
        '<sys_lyr>', '   ', '</text_span>',
        // Next system: unclosed <sys_lyr> kept + unclosed dup/empty spans dropped
        '<sys>',
        'clef-G-2', 'quarter', 'C', '4', 'quarter', 'D', '4', 'bar',
        '<sys_lyr>', 'v=1', '@0', 'lyr-beg', '@1', 'lyr-end',
      ];

      const res = sanitizeDecodedBekernTokens(tokens);
      expect(res.stats.sysLyrSpansTrimmed).toBe(2); // Span 1 OOB + Span 3 monotonic
      expect(res.stats.dupVersesDropped).toBe(1); // Span 2
      expect(res.stats.sysLyrSpansDropped).toBe(4); // Span 2, Span 4b, Span 6, Span 7
      expect(res.tokens).toEqual([
        'clef-G-2', 'time-6-4',
        '<harm>', 'C', '</text_span>',
        ...notes.slice(0, 30),
        'unpitched', 'quarter', 'bar',
        '<sys_lyr:v=2>', '@0', 'lyr-beg', '@1', 'lyr-end', '</text_span>',
        '<sys_lyr:v0>', 'v=1', '@0', 'lyr-beg', '@2', '@3', 'lyr-end', '</text_span>',
        '<sys_lyr:bad>', '@0', 'lyr-beg', '@2', '@3', 'lyr-end', '</text_span>',
        '<sys_lyr>', 'v=3', 'lyr-beg', '</text_span>',
        '<sys>',
        'clef-G-2', 'quarter', 'C', '4', 'quarter', 'D', '4', 'bar',
        '<sys_lyr>', 'v=1', '@0', 'lyr-beg', '@1', 'lyr-end',
      ]);

      // Unclosed trailing <sys_lyr> spans dropped for dup verse, OOB, and dup payload, plus curSysNoteCount === 0
      expect(
        sanitizeDecodedBekernTokens([
          'clef-G-2', 'bar-rest', 'bar',
          '<sys_lyr>', 'v=1', '@0', 'lyr-beg', '</text_span>',
        ]).tokens,
      ).toEqual(['clef-G-2', 'bar-rest', 'bar', '<sys_lyr>', 'v=1', '@0', 'lyr-beg', '</text_span>']);
      expect(
        sanitizeDecodedBekernTokens([
          'clef-G-2', 'quarter', 'C', '4', 'bar',
          '<sys_lyr>', 'v=1', '@0', 'lyr-beg', '</text_span>',
          '<sys_lyr>', 'v=1', '@0', 'lyr-beg',
        ]).stats.dupVersesDropped,
      ).toBe(1);
      expect(
        sanitizeDecodedBekernTokens([
          'clef-G-2', 'quarter', 'C', '4', 'bar',
          '<sys_lyr>', '@5', 'lyr-beg',
        ]).stats.sysLyrSpansDropped,
      ).toBe(1);
      expect(
        sanitizeDecodedBekernTokens([
          'clef-G-2', 'quarter', 'C', '4', 'bar',
          '<sys_lyr>', '@0', 'lyr-beg', '</text_span>',
          '<sys_lyr>', '@0', 'lyr-beg',
        ]).stats.sysLyrSpansDropped,
      ).toBe(1);

      // maxBareMonotonicRun=0 disables monotonic loop trimming
      const rawRun = [
        'clef-G-2', ...notes, 'bar',
        '<sys_lyr>', 'v=1', '@0', '@1', '@2', '@3', '@4', '@5', '@6', '@7', '@8', '</text_span>',
      ];
      expect(sanitizeDecodedBekernTokens(rawRun, { maxBareMonotonicRun: 0 }).stats.sysLyrSpansTrimmed).toBe(0);
    });
  });
});
