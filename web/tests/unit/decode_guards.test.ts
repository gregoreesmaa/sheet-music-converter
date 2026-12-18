import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import {
  truncateDuplicateTrailingSystems,
  isBarlineToken,
  shouldSuppressEarlyEos,
  shouldEnterTextMode,
  filterAllRestSystems,
  morph1DHorizontal,
  verticalStaffDewarpGrayscale,
  stripSysLyrTextTokens,
} from '../../decode_guards.js';

function makeSyntheticCurvedStaffGray(
  w: number,
  h: number,
  {
    curveAmpPx = 0,
    nStaves = 5,
    lineThick = 2,
    borderPx = 0,
    transitionBorderPx = 0,
    tiltSlope = 0,
  }: {
    curveAmpPx?: number;
    nStaves?: number;
    lineThick?: number;
    borderPx?: number;
    transitionBorderPx?: number;
    tiltSlope?: number;
  } = {},
): Uint8Array {
  const gray = new Uint8Array(w * h).fill(245);
  const xStart = Math.floor(w * 0.06);
  const xEnd = Math.ceil(w * 0.94);
  const staffSpacing = Math.max(6, Math.round(h * 0.014));
  const sysPitch = Math.floor((h * 0.78) / nStaves);
  const yMargin = Math.floor(h * 0.11);

  for (let s = 0; s < nStaves; s++) {
    const yBase = yMargin + s * sysPitch;
    for (let x = xStart; x < xEnd; x++) {
      const u = (x - w * 0.5) / (w * 0.44);
      const dy = curveAmpPx * (u * u - 0.35) + tiltSlope * (x - w * 0.5);
      for (let line = 0; line < 5; line++) {
        const yCenter = Math.round(yBase + line * staffSpacing + dy);
        for (let t = 0; t < lineThick; t++) {
          const y = yCenter + t;
          if (y >= 0 && y < h) {
            gray[y * w + x] = 28;
          }
        }
      }
    }
  }

  if (transitionBorderPx > 0) {
    const total = borderPx + transitionBorderPx;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const dist = Math.min(x, w - 1 - x, y, h - 1 - y);
        if (dist < borderPx) {
          gray[y * w + x] = 20;
        } else if (dist < total) {
          gray[y * w + x] = 82; // >= 0.30*255 (76.5) and < 0.35*255 (89.25)
        }
      }
    }
  } else if (borderPx > 0) {
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (x < borderPx || x >= w - borderPx || y < borderPx || y >= h - borderPx) {
          gray[y * w + x] = 15;
        }
      }
    }
  }

  return gray;
}

function measureTopStaffDriftPx(gray: Uint8Array | Uint8ClampedArray, w: number, h: number): number {
  const y0 = Math.floor(h * 0.04);
  const y1 = Math.floor(h * 0.24);
  const x0 = Math.floor(w * 0.15);
  const x1 = Math.floor(w * 0.85);
  const step = Math.max(1, Math.floor((x1 - x0) / 32));
  let minY = Infinity;
  let maxY = -Infinity;

  for (let x = x0; x <= x1; x += step) {
    let wSum = 0;
    let ySum = 0;
    for (let y = y0; y < y1; y++) {
      const ink = 245 - gray[y * w + x];
      if (ink > 40) {
        wSum += ink;
        ySum += y * ink;
      }
    }
    if (wSum > 0) {
      const cy = ySum / wSum;
      if (cy < minY) minY = cy;
      if (cy > maxY) maxY = cy;
    }
  }
  return maxY - minY;
}

describe('decode_guards', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  describe('isBarlineToken', () => {
    it('identifies closing barlines and rejects non-closing or invalid tokens', () => {
      expect(isBarlineToken('bar')).toBe(true);
      expect(isBarlineToken('=')).toBe(true);
      expect(isBarlineToken('bar-light-heavy')).toBe(true);
      expect(isBarlineToken('bar-repeat-right')).toBe(true);
      expect(isBarlineToken('bar-double')).toBe(true);

      expect(isBarlineToken('bar-rest')).toBe(false);
      expect(isBarlineToken('bar-repeat-left')).toBe(false);
      expect(isBarlineToken('quarter')).toBe(false);
      expect(isBarlineToken('')).toBe(false);
      expect(isBarlineToken(null)).toBe(false);
      expect(isBarlineToken(undefined)).toBe(false);
      expect(isBarlineToken(123 as unknown as string)).toBe(false);
    });
  });

  describe('shouldSuppressEarlyEos', () => {
    it('suppresses early <eos> until Math.round(expectedSysCount) is reached', () => {
      for (const emitted of [1, 2, 3, 4]) {
        expect(shouldSuppressEarlyEos(emitted, 4.94, { isNegativeControl: false })).toBe(true);
      }
      expect(shouldSuppressEarlyEos(5, 4.94, { isNegativeControl: false })).toBe(false);
      expect(shouldSuppressEarlyEos(6, 4.94, { isNegativeControl: false })).toBe(false);
    });

    it('uses effMinGap=1 when targetSys >= 2 regardless of default eosMinSysGap', () => {
      expect(shouldSuppressEarlyEos(1, 1.89)).toBe(true);
      expect(shouldSuppressEarlyEos(2, 1.89)).toBe(false);
      expect(shouldSuppressEarlyEos(1, 3.0, { eosMinSysGap: 0 })).toBe(true);
      expect(shouldSuppressEarlyEos(1, 3.0, { eosMinSysGap: -2 })).toBe(true);
    });

    it('never suppresses on negative controls, invalid inputs, step-0, or safetyMaxTokens', () => {
      expect(shouldSuppressEarlyEos(1, 0.1, { isNegativeControl: false })).toBe(false);
      expect(shouldSuppressEarlyEos(1, 0.1, { isNegativeControl: true })).toBe(false);
      expect(shouldSuppressEarlyEos(1, 4.94, { isNegativeControl: true })).toBe(false);
      expect(shouldSuppressEarlyEos(1, 1.2, { isNegativeControl: false })).toBe(false);
      expect(shouldSuppressEarlyEos(1, 0.49)).toBe(false);
      expect(shouldSuppressEarlyEos(1, null)).toBe(false);
      expect(shouldSuppressEarlyEos(1, undefined)).toBe(false);
      expect(shouldSuppressEarlyEos(1, Number.NaN)).toBe(false);
      expect(shouldSuppressEarlyEos(1, Number.POSITIVE_INFINITY)).toBe(false);

      expect(shouldSuppressEarlyEos(0, 4.94)).toBe(false);
      expect(shouldSuppressEarlyEos(-1, 4.94)).toBe(false);
      expect(shouldSuppressEarlyEos(Number.NaN, 4.94)).toBe(false);
      expect(shouldSuppressEarlyEos('1' as unknown as number, 4.94)).toBe(false);

      expect(shouldSuppressEarlyEos(1, 4.94, { nTokens: 0 })).toBe(false);
      expect(shouldSuppressEarlyEos(1, 4.94, { nTokens: -5 })).toBe(false);
      expect(shouldSuppressEarlyEos(1, 4.94, { nTokens: 1 })).toBe(true);
      expect(shouldSuppressEarlyEos(1, 4.94, { nTokens: 3968, safetyMaxTokens: 3968 })).toBe(false);
      expect(shouldSuppressEarlyEos(1, 4.94, { nTokens: 4000, safetyMaxTokens: 3968 })).toBe(false);
      expect(shouldSuppressEarlyEos(1, 4.94, { nTokens: 100, safetyMaxTokens: 3968 })).toBe(true);
    });
  });

  describe('shouldEnterTextMode', () => {
    it('evaluates threshold and guards non-finite or missing probabilities', () => {
      expect(shouldEnterTextMode(0.75)).toBe(true);
      expect(shouldEnterTextMode(0.95)).toBe(true);
      expect(shouldEnterTextMode(0.749)).toBe(false);
      expect(shouldEnterTextMode(0.0)).toBe(false);
      expect(shouldEnterTextMode(null)).toBe(false);
      expect(shouldEnterTextMode(undefined)).toBe(false);
      expect(shouldEnterTextMode(Number.NaN)).toBe(false);
      expect(shouldEnterTextMode(Number.POSITIVE_INFINITY)).toBe(false);
      expect(shouldEnterTextMode('0.9' as unknown as number)).toBe(false);
      expect(shouldEnterTextMode(0.6, 0.5)).toBe(true);
      expect(shouldEnterTextMode(0.49, 0.5)).toBe(false);
    });
  });

  describe('filterAllRestSystems', () => {
    it('handles empty inputs and single/under-target system counts', () => {
      expect(filterAllRestSystems([])).toEqual({ tokens: [], droppedSystems: 0 });
      expect(filterAllRestSystems(null as unknown as string[], { entropies: [] })).toEqual({
        tokens: [],
        droppedSystems: 0,
        entropies: [],
      });

      const single = ['clef-G-2', 'bar-rest', 'bar', 'bar-rest', 'bar'];
      expect(filterAllRestSystems(single)).toEqual({ tokens: single, droppedSystems: 0 });

      const singleEnts = [0.1, 0.2];
      const rSingleEnt = filterAllRestSystems(single, { entropies: singleEnts });
      expect(rSingleEnt).toEqual({
        tokens: single,
        droppedSystems: 0,
        entropies: [0.1, 0.2, 0, 0, 0],
      });
    });

    it('supports numeric optsOrExpected, null opts, and preserves <schema:*> + <score_meta> + entropies', () => {
      const restSys0 = [
        '<schema:full>',
        '<score_meta>',
        'Op1',
        '</score_meta>',
        'clef-G-2',
        'bar-rest',
        'bar',
        'bar-rest',
        'bar',
        '<sys>',
        'clef-G-2',
        'quarter',
        'C',
        '4',
        'bar',
      ];
      const ents = restSys0.map((_, idx) => Number(((idx + 1) * 0.02).toFixed(4)));
      const res = filterAllRestSystems(restSys0, { entropies: ents });
      expect(res.droppedSystems).toBe(1);
      expect(res.tokens).toEqual([
        '<schema:full>',
        '<score_meta>',
        'Op1',
        '</score_meta>',
        'clef-G-2',
        'quarter',
        'C',
        '4',
        'bar',
      ]);
      expect(res.entropies).toEqual([...ents.slice(0, 4), ...ents.slice(10)]);

      // Also without entropies and with null optsOrExpected
      const resNoEnt = filterAllRestSystems(restSys0, null as unknown as undefined);
      expect(resNoEnt.droppedSystems).toBe(1);
      expect(resNoEnt.entropies).toBeUndefined();

      // Numeric optsOrExpected = 2 -> systems.length <= 2 -> keeps both
      expect(filterAllRestSystems(restSys0, 2).droppedSystems).toBe(0);
    });

    it('preserves systems with exempt tokens, pitches, fewer rests than minRestBars, empty systems, or bar-double/bar-final', () => {
      const exemptToks = [
        '<multirest>',
        'multirest-4',
        'mrep-1',
        'nh-slash',
        'unpitched',
        '<reh>',
        '<tempo>',
        'volta-1',
        'bar-repeat-left',
      ];
      for (const tok of exemptToks) {
        const toks = [
          'clef-G-2', 'quarter', 'C', '4', 'bar',
          '<sys>',
          'clef-G-2', tok, 'bar-rest', 'bar', 'bar-rest', 'bar',
        ];
        expect(filterAllRestSystems(toks).droppedSystems).toBe(0);
      }

      // Fewer rests than minRestBars (only 1 rest vs minRestBars=2)
      const oneRest = ['clef-G-2', 'quarter', 'C', '4', 'bar', '<sys>', 'clef-G-2', 'bar-rest', 'bar'];
      expect(filterAllRestSystems(oneRest).droppedSystems).toBe(0);

      // Empty trailing system + bar-final rest system + text span after bar-double
      const preserved = [
        'clef-G-2', 'quarter', 'C', '4', 'bar',
        '<sys>',
        '<sys>', 'clef-G-2', 'bar-rest', 'bar', 'bar-rest', 'bar-final', '<dir>', 'Fine', '</text_span>',
        '<sys>', 'clef-G-2', 'bar-rest', 'bar', 'bar-rest', 'bar-double',
      ];
      const ents = preserved.map(() => 0.5);
      const rPres = filterAllRestSystems(preserved, { entropies: ents });
      expect(rPres.droppedSystems).toBe(0);
      expect(rPres.tokens).toEqual(preserved);
      expect(rPres.entropies).toEqual(ents);

      // dropped === 0 with shorter entropies array
      const shortEntsRes = filterAllRestSystems(preserved, { entropies: [0.5] });
      expect(shortEntsRes.droppedSystems).toBe(0);
      expect(shortEntsRes.entropies?.length).toBe(preserved.length);

      // dropped === 0 without entropies
      expect(filterAllRestSystems(preserved).droppedSystems).toBe(0);

      // dropped > 0 with >= 2 kept systems and entropies -> exercises kept[i].sepEnt copy
      const dropWithTwoKept = [
        'clef-G-2', 'quarter', 'C', '4', 'bar',
        '<sys>', 'clef-G-2', 'quarter', 'D', '4', 'bar',
        '<sys>', 'clef-G-2', 'bar-rest', 'bar', 'bar-rest', 'bar',
      ];
      const entsTwoKept = dropWithTwoKept.map((_, i) => i * 0.1);
      const rTwoKept = filterAllRestSystems(dropWithTwoKept, { entropies: entsTwoKept });
      expect(rTwoKept.droppedSystems).toBe(1);
      expect(rTwoKept.entropies?.length).toBe(rTwoKept.tokens.length);
    });

    it('stops dropping once targetSysCount is reached by scanning trailing systems backward', () => {
      const sysRestSimple = ['clef-G-2', 'key+0', 'bar-rest', 'bar', 'bar-rest', 'bar'];
      const makeMusicSys = (step: string) => ['clef-G-2', 'key+0', 'quarter', step, '4', 'bar'];
      const sevenSys = [
        ...sysRestSimple,
        '<sys>', ...makeMusicSys('C'),
        '<sys>', ...makeMusicSys('D'),
        '<sys>', ...makeMusicSys('E'),
        '<sys>', ...makeMusicSys('F'),
        '<sys>', ...makeMusicSys('G'),
        '<sys>', ...makeMusicSys('A'),
      ];
      const hallucinatedTail = ['clef-G-2', 'rest', 'bar', 'rest', 'bar'];
      const eightSys = [...sevenSys, '<sys>', ...hallucinatedTail];
      const res = filterAllRestSystems(eightSys, { expectedSysCount: 7.01 });
      expect(res.droppedSystems).toBe(1);
      expect(res.tokens).toEqual(sevenSys);
    });

    it('merges missing <schema:*> and <score_meta> when system 0 is dropped, without duplicating existing prefix', () => {
      // System 0 has schema + unclosed/closed score_meta; System 1 already has schema only
      const toks = [
        '<schema:full>', '<score_meta>', 'Title', '</score_meta>', 'bar-rest', 'bar', 'bar-rest', 'bar',
        '<sys>',
        '<schema:full>', 'quarter', 'C', '4', 'bar',
      ];
      const ents = toks.map((_, i) => i + 1);
      const res = filterAllRestSystems(toks, { entropies: ents });
      expect(res.droppedSystems).toBe(1);
      expect(res.tokens).toEqual([
        '<score_meta>', 'Title', '</score_meta>', '<schema:full>', 'quarter', 'C', '4', 'bar',
      ]);
      expect(res.entropies).toEqual([2, 3, 4, 10, 11, 12, 13, 14]);

      // System 1 already has both schema and score_meta -> nothing prepended
      const bothHave = [
        '<schema:full>', '<score_meta>', 'Op2', '</score_meta>', 'bar-rest', 'bar', 'bar-rest', 'bar',
        '<sys>',
        '<schema:full>', '<score_meta>', 'Op3', '</score_meta>', 'quarter', 'D', '4', 'bar',
      ];
      const resBoth = filterAllRestSystems(bothHave);
      expect(resBoth.droppedSystems).toBe(1);
      expect(resBoth.tokens).toEqual([
        '<schema:full>', '<score_meta>', 'Op3', '</score_meta>', 'quarter', 'D', '4', 'bar',
      ]);

      // System 0 has unclosed score_meta -> prefix only includes <schema:full>
      const unclosedMeta = [
        '<schema:full>', '<score_meta>', 'Unclosed', 'bar-rest', 'bar', 'bar-rest', 'bar',
        '<sys>',
        'quarter', 'E', '4', 'bar',
      ];
      const resUnclosed = filterAllRestSystems(unclosedMeta);
      expect(resUnclosed.droppedSystems).toBe(1);
      expect(resUnclosed.tokens).toEqual(['<schema:full>', 'quarter', 'E', '4', 'bar']);
    });
  });

  describe('truncateDuplicateTrailingSystems', () => {
    const s1Body = [
      'voice-1',
      'quarter', 'C', '4', 'quarter', 'D', '4', 'quarter', 'E', '4', 'quarter', 'F', '4', 'bar',
      'quarter', 'G', '4', 'quarter', 'A', '4', 'quarter', 'B', '4', 'quarter', 'C', '5', 'bar',
    ];

    it('handles empty input and single system with and without entropies', () => {
      expect(truncateDuplicateTrailingSystems([])).toEqual({ tokens: [], droppedSystems: 0 });
      expect(truncateDuplicateTrailingSystems(null as unknown as string[], { entropies: [] })).toEqual({
        tokens: [],
        droppedSystems: 0,
        entropies: [],
      });

      const single = ['<sys>', 'clef-G-2', ...s1Body];
      expect(truncateDuplicateTrailingSystems(single)).toEqual({ tokens: single, droppedSystems: 0 });
      const resEnt = truncateDuplicateTrailingSystems(single, { entropies: [0.1, 0.2] });
      expect(resEnt.droppedSystems).toBe(0);
      expect(resEnt.entropies?.length).toBe(single.length);
      expect(resEnt.entropies?.slice(0, 3)).toEqual([0.1, 0.2, 0]);
    });

    it('handles Case 1 (near-verbatim + cosmetic/text_span stripping), Case 2 (truncated tail), and Case 3 (longer trailing)', () => {
      // Case 1 with cosmetic tokens and text spans stripped from canonical body (after voice-1)
      const case1 = [
        '<schema:full>', '<part>', '<part_name>', '@0', '</text_span>', '<staff-def>', 'clef-G-2', 'key+0', 'time-4-4',
        ...s1Body,
        '<sys_lyr>', '@0', 'La', '</text_span>',
        '<sys>',
        '<part>', '<staff-def>', 'clef-G-2', 'key+0', 'time-4-4',
        s1Body[0],
        '', 'accent', 'dyn-f', 'slur-start', 'hairpin-cresc', 'ped-down', 'oct-8va', 'orn-trill',
        ...s1Body.slice(1),
      ];
      const r1 = truncateDuplicateTrailingSystems(case1);
      expect(r1.droppedSystems).toBe(1);
      expect(r1.tokens.includes('<sys>')).toBe(false);
      expect(r1.tokens[0]).toBe('<schema:full>');

      // Case 2: truncated trailing repeat
      const case2 = [
        '<schema:compact>', 'clef-G-2', 'key+0', 'time-4-4',
        ...s1Body,
        '<sys>',
        'clef-G-2', 'key+0', 'time-4-4',
        ...s1Body.slice(0, 14),
      ];
      const r2 = truncateDuplicateTrailingSystems(case2);
      expect(r2.droppedSystems).toBe(1);
      expect(r2.tokens.includes('<sys>')).toBe(false);

      // Case 3: longer S2 drops shorter S1 (matchIdx === 0) and preserves <schema:full> + <score_meta> + entropies
      const s2Longer = [...s1Body, 'half', 'D', '5', 'half', 'C', '5', 'bar-light-heavy'];
      const case3 = [
        '<schema:full>', '<score_meta>', 'Title', '</score_meta>', 'clef-G-2', ...s1Body,
        '<sys>',
        'clef-G-2', ...s2Longer,
      ];
      const ents3 = case3.map((_, idx) => Number(((idx + 1) * 0.01).toFixed(4)));
      const r3 = truncateDuplicateTrailingSystems(case3, { entropies: ents3 });
      expect(r3.droppedSystems).toBe(1);
      expect(r3.tokens.slice(0, 4)).toEqual(['<schema:full>', '<score_meta>', 'Title', '</score_meta>']);
      expect(r3.entropies?.length).toBe(r3.tokens.length);
      expect(r3.entropies?.slice(0, 4)).toEqual(ents3.slice(0, 4));
    });

    it('supports Case 3 dropping a middle system (matchIdx > 0) and Case 3 without score prefix', () => {
      const s0 = ['clef-G-2', 'quarter', 'A', '3', 'quarter', 'B', '3', 'quarter', 'C', '4', 'quarter', 'D', '4', 'bar'];
      const s2Longer = [...s1Body, 'half', 'E', '5', 'half', 'F', '5', 'bar'];
      const tokens = [
        ...s0,
        '<sys>', 'clef-G-2', ...s1Body,
        '<sys>', 'clef-G-2', ...s2Longer,
      ];
      const res = truncateDuplicateTrailingSystems(tokens);
      expect(res.droppedSystems).toBe(1);
      expect(res.tokens).toEqual([...s0, '<sys>', 'clef-G-2', ...s2Longer]);

      // matchIdx === 0 without <schema:*> or <score_meta>
      const noPrefix = ['clef-G-2', ...s1Body, '<sys>', 'clef-G-2', ...s2Longer];
      const resNoPref = truncateDuplicateTrailingSystems(noPrefix);
      expect(resNoPref.droppedSystems).toBe(1);
      expect(resNoPref.tokens).toEqual(['clef-G-2', ...s2Longer]);
    });

    it('respects non-barline prev, short body (<8), non-pitched body, short earlier body, expectedSysCount, and sysYCentroids', () => {
      // Prev does not end on closing barline
      const noBarPrev = ['clef-G-2', ...s1Body.slice(0, -1), '<sys>', 'clef-G-2', ...s1Body];
      expect(truncateDuplicateTrailingSystems(noBarPrev).droppedSystems).toBe(0);

      // Last body < 8 tokens
      const shortLast = ['clef-G-2', ...s1Body, '<sys>', 'clef-G-2', 'quarter', 'C', '4', 'bar'];
      expect(truncateDuplicateTrailingSystems(shortLast).droppedSystems).toBe(0);

      // Last body >= 8 tokens but no pitch steps
      const noPitchLast = [
        'clef-G-2', ...s1Body,
        '<sys>', 'clef-G-2', 'quarter', 'rest', 'quarter', 'rest', 'quarter', 'rest', 'quarter', 'rest', 'bar',
      ];
      expect(truncateDuplicateTrailingSystems(noPitchLast).droppedSystems).toBe(0);

      // Earlier short system (<8 tokens) skipped, matches even earlier system (also exercises sepEnt on kept <sys>)
      const shortMiddleMatchEarlier = [
        'clef-G-2', 'quarter', 'A', '3', 'quarter', 'B', '3', 'quarter', 'C', '4', 'quarter', 'D', '4', 'bar',
        '<sys>', 'clef-G-2', ...s1Body,
        '<sys>', 'clef-G-2', 'whole', 'C', '4', 'bar',
        '<sys>', 'clef-G-2', ...s1Body,
      ];
      const skipEnts = shortMiddleMatchEarlier.map((_, i) => i * 0.01);
      const resSkipShort = truncateDuplicateTrailingSystems(shortMiddleMatchEarlier, {
        entropies: skipEnts,
      });
      expect(resSkipShort.droppedSystems).toBe(1);
      expect(resSkipShort.entropies?.length).toBe(resSkipShort.tokens.length);

      // expectedSysCount guard blocks dropping when chunks.length <= round(expectedSysCount)
      const strophic = ['clef-G-2', ...s1Body, '<sys>', 'clef-G-2', ...s1Body];
      type TruncOpts = Parameters<typeof truncateDuplicateTrailingSystems>[1] & {
        expectedSysCount?: number;
        sysYCentroids?: number[];
      };
      expect(truncateDuplicateTrailingSystems(strophic, { expectedSysCount: 2 } as TruncOpts).droppedSystems).toBe(0);
      // expectedSysCount < 1.5 does NOT guard
      expect(truncateDuplicateTrailingSystems(strophic, { expectedSysCount: 1.2 } as TruncOpts).droppedSystems).toBe(1);

      // sysYCentroids separation guard
      expect(truncateDuplicateTrailingSystems(strophic, { sysYCentroids: [0.2, 0.6] } as TruncOpts).droppedSystems).toBe(0);
      // Close sysYCentroids (or NaN) allows drop
      expect(truncateDuplicateTrailingSystems(strophic, { sysYCentroids: [0.2, 0.22] } as TruncOpts).droppedSystems).toBe(1);
      expect(truncateDuplicateTrailingSystems(strophic, { sysYCentroids: [Number.NaN, 0.5] } as TruncOpts).droppedSystems).toBe(1);

      // Case 3 with sysYCentroids splice
      const s2Longer = [...s1Body, 'half', 'D', '5', 'half', 'C', '5', 'bar'];
      const case3Centroids = ['clef-G-2', ...s1Body, '<sys>', 'clef-G-2', ...s2Longer];
      expect(
        truncateDuplicateTrailingSystems(case3Centroids, { sysYCentroids: [0.2, 0.21] } as TruncOpts).droppedSystems,
      ).toBe(1);
    });

    it('handles sequenceSimilarityRatio with different lengths, equal-length mismatches, and low-similarity fallback', () => {
      // Same length but completely different pitches -> lo/hi === 1 >= 0.90, but similarity < 0.90 and < 0.80
      const distinctSameLen = [
        'clef-G-2', ...s1Body,
        '<sys>',
        'clef-G-2', 'voice-2',
        'half', 'A', '2', 'half', 'B', '2', 'bar',
        'half', 'E', '3', 'half', 'F', '3', 'bar',
        'eighth', 'G', '3', 'eighth', 'A', '3', 'bar',
      ];
      const ents = distinctSameLen.map((_, i) => i * 0.1);
      const resDistinct = truncateDuplicateTrailingSystems(distinctSameLen, { entropies: ents.slice(0, 5) });
      expect(resDistinct.droppedSystems).toBe(0);
      expect(resDistinct.entropies?.length).toBe(distinctSameLen.length);

      // Different lengths (la < lb vs la > lb) with lo/hi >= 0.90 but low similarity -> covers both DP orderings
      const longerBody = [...s1Body, 'quarter', 'D', '5', 'bar']; // 29 vs 27 -> 27/29 = 0.931 >= 0.90
      const shorterDistinct = [
        'clef-G-2', ...longerBody,
        '<sys>',
        'clef-G-2', 'voice-2',
        ...Array.from({ length: 8 }, () => ['eighth', 'A', '2', 'bar']).flat().slice(0, 26), 'bar',
      ];
      expect(truncateDuplicateTrailingSystems(shorterDistinct).droppedSystems).toBe(0);

      // Longer lastBody that is NOT similar to prevBody (exercises Case 3 fail path)
      const longerDistinct = [
        'clef-G-2', 'quarter', 'C', '4', 'quarter', 'D', '4', 'quarter', 'E', '4', 'bar',
        '<sys>',
        'clef-G-2', 'half', 'A', '2', 'half', 'B', '2', 'half', 'F', '5', 'half', 'G', '5', 'quarter', 'A', '5', 'bar',
      ];
      expect(truncateDuplicateTrailingSystems(longerDistinct).droppedSystems).toBe(0);
    });
  });

  describe('morph1DHorizontal', () => {
    it('matches brute-force min and max across arbitrary lengths, kernels, block boundaries, and offsets', () => {
      for (const len of [3, 5, 7, 13, 19, 32]) {
        const srcOff = 4;
        const dstOff = 3;
        const src = new Float32Array(srcOff + len + 2);
        for (let i = 0; i < len; i++) {
          src[srcOff + i] = Math.sin(i * 1.7 + len) * 10 + (i % 3 === 0 ? 5 : -2);
        }
        const prefix = new Float32Array(len);
        const suffix = new Float32Array(len);
        const dst = new Float32Array(dstOff + len + 2);

        for (const kLen of [3, 5, 9, 15]) {
          const half = kLen >> 1;
          for (const isMax of [true, false]) {
            morph1DHorizontal(src, srcOff, len, kLen, isMax, dst, dstOff, prefix, suffix);
            for (let i = 0; i < len; i++) {
              const lo = Math.max(0, i - half);
              const hi = Math.min(len - 1, i + half);
              let expected = src[srcOff + lo];
              for (let j = lo + 1; j <= hi; j++) {
                expected = isMax
                  ? Math.max(expected, src[srcOff + j])
                  : Math.min(expected, src[srcOff + j]);
              }
              expect(Math.abs(dst[dstOff + i] - expected)).toBeLessThan(1e-6);
            }
          }
        }
      }
    });
  });

  describe('verticalStaffDewarpGrayscale', () => {
    it('returns early and skipped=true for invalid or too-small buffers', () => {
      const small = new Uint8Array(100 * 200).fill(240);
      expect(verticalStaffDewarpGrayscale(small, 100, 200).skipped).toBe(true);
      expect(verticalStaffDewarpGrayscale(small, 200, 100).skipped).toBe(true);
      expect(verticalStaffDewarpGrayscale(new Uint8Array(10), 200, 200).skipped).toBe(true);
      const nullRes = verticalStaffDewarpGrayscale(null as unknown as Uint8Array, -5, 200);
      expect(nullRes.skipped).toBe(true);
      expect(nullRes.colDy.length).toBe(0);
    });

    it('auto-skips blank and flat pages with zero buffer mutation', () => {
      const blank = new Uint8Array(256 * 256).fill(250);
      const blankRes = verticalStaffDewarpGrayscale(blank, 256, 256);
      expect(blankRes.skipped).toBe(true);
      expect(blankRes.data).toBe(blank);
      expect(blankRes.peakToPeakPx).toBe(0);

      const flat = makeSyntheticCurvedStaffGray(512, 384, { curveAmpPx: 0 });
      const flatRes = verticalStaffDewarpGrayscale(flat, 512, 384);
      expect(flatRes.skipped).toBe(true);
      expect(flatRes.data).toBe(flat);
      expect(flatRes.guardTriggered).toBe(false);
    });

    it('straightens curved staves across proxy downsampling, direct-copy proxy, dark borders, and Uint8ClampedArray', () => {
      // Landscape downsampled (>384) with dark + transition scanner borders
      const w = 768;
      const h = 576;
      const curved = makeSyntheticCurvedStaffGray(w, h, {
        curveAmpPx: 15,
        borderPx: 12,
        transitionBorderPx: 4,
      });
      const driftBefore = measureTopStaffDriftPx(curved, w, h);
      expect(driftBefore).toBeGreaterThan(8.0);

      const res = verticalStaffDewarpGrayscale(curved, w, h, { maxShiftFrac: 0.03 });
      expect(res.skipped).toBe(false);
      expect(res.guardTriggered).toBe(false);
      expect(res.data.length).toBe(w * h);
      expect(measureTopStaffDriftPx(res.data, w, h)).toBeLessThan(driftBefore * 0.4);

      // Portrait direct-copy proxy (w <= 384 && h <= 384, w < h) with Uint8ClampedArray and odd nStripes
      const pw = 240;
      const ph = 320;
      const portraitCurved = new Uint8ClampedArray(
        makeSyntheticCurvedStaffGray(pw, ph, { curveAmpPx: 12, nStaves: 4 }),
      );
      const portraitRes = verticalStaffDewarpGrayscale(portraitCurved, pw, ph, {
        nStripes: 9,
        maxShiftFrac: 0.05,
        maxDyGuardPx: null as unknown as undefined,
      });
      expect(portraitRes.skipped).toBe(false);
      expect(portraitRes.data.length).toBe(pw * ph);
    });

    it('handles extreme curvature guard, clamping, proxyMaxDim=0, and missing performance global', () => {
      const w = 400;
      const h = 400;
      const curved = makeSyntheticCurvedStaffGray(w, h, { curveAmpPx: 18, lineThick: 3 });

      // Trigger guard with tight maxDyGuardPx <= 40
      const guarded = verticalStaffDewarpGrayscale(curved, w, h, {
        maxDyGuardPx: 4.0,
        maxDyGuardFrac: 0.05,
        maxShiftFrac: 0.06,
      });
      expect(guarded.skipped).toBe(true);
      expect(guarded.guardTriggered).toBe(true);
      expect(guarded.data).toBe(curved);

      // maxDyGuardPx > 40 branch + tight clamp ±maxShiftFrac * h + proxyMaxDim=0
      const clamped = verticalStaffDewarpGrayscale(curved, w, h, {
        proxyMaxDim: 0,
        maxShiftFrac: 0.001,
        maxDyGuardPx: 50.0,
        nStripes: 2, // clamped to 4
      });
      expect(clamped.guardTriggered).toBe(false);
      expect(clamped.maxDyPx).toBeLessThanOrEqual(w * 0.001 + 0.02);

      // Inverted curvature hits negative clamp (-maxDyClamp)
      const negCurved = makeSyntheticCurvedStaffGray(w, h, { curveAmpPx: -20, lineThick: 3 });
      const negClamped = verticalStaffDewarpGrayscale(negCurved, w, h, {
        proxyMaxDim: 0,
        maxShiftFrac: 0.001,
        maxDyGuardPx: 50.0,
      });
      expect(negClamped.maxDyPx).toBeLessThanOrEqual(w * 0.001 + 0.02);

      // Disjoint stripe ridges trigger bestV <= 0.15 in bestShift
      const disjoint = new Uint8Array(256 * 256).fill(245);
      for (let x = 20; x < 236; x++) {
        const stripe = Math.floor((x * 8) / 256);
        const yBase = stripe % 2 === 0 ? 40 : 120;
        for (let k = 0; k < 3; k++) {
          for (let t = 0; t < 2; t++) {
            disjoint[(yBase + k * 14 + t) * 256 + x] = 20;
          }
        }
      }
      const disjointRes = verticalStaffDewarpGrayscale(disjoint, 256, 256, { nStripes: 8 });
      expect(disjointRes.skipped).toBe(true);

      // Thick uniform band creates plateau in cross-correlation (denom ~ 0) + uncorrelated stripe
      const plateau = new Uint8Array(256 * 256).fill(245);
      for (let y = 80; y < 140; y++) {
        for (let x = 30; x < 220; x++) {
          plateau[y * 256 + x] = 20;
        }
      }
      // Make one side stripe have totally different vertical pattern to trigger bestV <= 0.15
      for (let y = 10; y < 240; y += 20) {
        for (let x = 200; x < 230; x++) {
          plateau[y * 256 + x] = 20;
        }
      }
      const plateauRes = verticalStaffDewarpGrayscale(plateau, 256, 256, { nStripes: 8 });
      expect(plateauRes.width).toBe(256);

      // Steep tilt hits bestS === ±maxStep boundary in bestShift
      const steep = makeSyntheticCurvedStaffGray(256, 256, { tiltSlope: 0.35, lineThick: 2 });
      const steepRes = verticalStaffDewarpGrayscale(steep, 256, 256, { maxShiftFrac: 0.15, maxDyGuardPx: 100 });
      expect(steepRes.width).toBe(256);

      // Fallback to Date.now() when global performance is undefined
      vi.stubGlobal('performance', undefined);
      const noPerf = verticalStaffDewarpGrayscale(new Uint8Array(64), 64, 64);
      expect(noPerf.skipped).toBe(true);
      const noPerfFlat = verticalStaffDewarpGrayscale(
        makeSyntheticCurvedStaffGray(256, 256, { curveAmpPx: 0 }),
        256,
        256,
      );
      expect(noPerfFlat.skipped).toBe(true);
      const noPerfCurved = verticalStaffDewarpGrayscale(
        makeSyntheticCurvedStaffGray(256, 256, { curveAmpPx: 10 }),
        256,
        256,
        { maxShiftFrac: 0.05 },
      );
      expect(noPerfCurved.skipped).toBe(false);
      const noPerfGuarded = verticalStaffDewarpGrayscale(
        makeSyntheticCurvedStaffGray(256, 256, { curveAmpPx: 16 }),
        256,
        256,
        { maxDyGuardPx: 2.0, maxShiftFrac: 0.08 },
      );
      expect(noPerfGuarded.guardTriggered).toBe(true);
    });
  });

  describe('stripSysLyrTextTokens', () => {
    it('strips open-vocab lyric text inside <sys_lyr> spans while keeping structural markers and other spans', () => {
      expect(stripSysLyrTextTokens([])).toEqual([]);
      expect(stripSysLyrTextTokens(null as unknown as string[])).toEqual([]);

      const input = [
        '<schema:full>',
        '<part>',
        'clef-G-2',
        '<dir>', 'Allegro', 'ma', 'non', 'troppo', '</text_span>',
        '<sys_lyr>', 'v=1', '@0', 'Come', 'lyr-beg', '@1', 'all', 'lyr-mid', '@2', 'ye', 'lyr-end', '@3', 'ä', 'lyr-ext', '</text_span>',
        '<sys_lyr:v2>', 'v2', '@0', 'Glo-', 'lyr-beg', '@1', 'ria', 'lyr-end', '<sys>',
        '<sys_lyr>', '@0', 'EndPage', '<page>',
        '<harm>', '@0', 'Cmaj7', '</text_span>',
        'bar',
      ];
      expect(stripSysLyrTextTokens(input)).toEqual([
        '<schema:full>',
        '<part>',
        'clef-G-2',
        '<dir>', 'Allegro', 'ma', 'non', 'troppo', '</text_span>',
        '<sys_lyr>', 'v=1', '@0', 'lyr-beg', '@1', 'lyr-mid', '@2', 'lyr-end', '@3', 'lyr-ext', '</text_span>',
        '<sys_lyr:v2>', 'v2', '@0', 'lyr-beg', '@1', 'lyr-end', '<sys>',
        '<sys_lyr>', '@0', '<page>',
        '<harm>', '@0', 'Cmaj7', '</text_span>',
        'bar',
      ]);
    });
  });
});
