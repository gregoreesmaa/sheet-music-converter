import { describe, it, expect } from 'vitest';
import {
  DEFAULT_AMBER_ENTROPY,
  DEFAULT_RED_ENTROPY,
  computeTokenEntropy,
  aggregateMeasureConfidence,
  formatConfidenceSummary,
} from '../../confidence_overlay.js';

describe('confidence_overlay.js', () => {
  it('exports default entropy thresholds', () => {
    expect(DEFAULT_AMBER_ENTROPY).toBe(0.15);
    expect(DEFAULT_RED_ENTROPY).toBe(0.45);
  });

  describe('computeTokenEntropy', () => {
    it('computes ~0 for strongly peaked logits and exact ln(K) for uniform logits', () => {
      const peaked = new Float32Array([25.0, -5.0, -5.0, -5.0]);
      expect(computeTokenEntropy(peaked, 4, 0)).toBeLessThan(1e-6);

      const unif2 = new Float32Array([3.0, 3.0, -Infinity, -Infinity]);
      expect(Math.abs(computeTokenEntropy(unif2, 4, 0) - Math.LN2)).toBeLessThan(1e-6);

      const buf = new Float32Array([99, 99, 99, 99, 1.5, 1.5, 1.5, 1.5]);
      expect(Math.abs(computeTokenEntropy(buf, 4, 4) - Math.log(4))).toBeLessThan(1e-6);
    });

    it('handles default offset, d < -40 cutoff, and NaN/+Infinity mixing', () => {
      // One dominant logit >40 above the rest -> second loop hits `d < -40` and `h === 0`
      const extreme = new Float32Array([100.0, 0.0, NaN, -Infinity]);
      expect(computeTokenEntropy(extreme, 4)).toBe(0);

      // Finite pair mixed with NaN and +Infinity
      const mixed = new Float32Array([2.0, NaN, 2.0, Infinity]);
      expect(Math.abs(computeTokenEntropy(mixed, 4) - Math.LN2)).toBeLessThan(1e-6);
    });

    it('returns 0 for degenerate, null, single-element, or all-non-finite inputs', () => {
      expect(computeTokenEntropy(null as unknown as Float32Array, 4, 0)).toBe(0);
      expect(computeTokenEntropy(undefined as unknown as Float32Array, 4, 0)).toBe(0);
      expect(computeTokenEntropy(new Float32Array([]), 0, 0)).toBe(0);
      expect(computeTokenEntropy(new Float32Array([5.0]), 1, 0)).toBe(0);
      expect(computeTokenEntropy(new Float32Array([5.0, 5.0]), 0, 0)).toBe(0);
      expect(computeTokenEntropy(new Float32Array([5.0, 5.0]), NaN, 0)).toBe(0);
      expect(computeTokenEntropy(new Float32Array([5.0, 5.0]), 4, 2)).toBe(0);
      expect(computeTokenEntropy(new Float32Array([-Infinity, -Infinity]), 2, 0)).toBe(0);
      expect(computeTokenEntropy(new Float32Array([5.0, -Infinity, NaN]), 3, 0)).toBe(0);
    });
  });

  describe('aggregateMeasureConfidence', () => {
    it('returns empty structure for null, undefined, or empty tokens', () => {
      const expected = {
        measures: [],
        flagged: [],
        summary: {
          totalMeasures: 0,
          cleanCount: 0,
          amberCount: 0,
          redCount: 0,
          meanEntropy: 0,
        },
      };
      expect(aggregateMeasureConfidence(null as unknown as string[], [])).toEqual(expected);
      expect(aggregateMeasureConfidence(undefined as unknown as string[], [])).toEqual(expected);
      expect(aggregateMeasureConfidence([])).toEqual(expected);
    });

    it('groups measures by (sys, bar), classifies clean/amber/red, and sets optional pageIndex', () => {
      const tokens = [
        'quarter', 'C', '4', 'bar',
        'quarter', 'D', '4', 'bar',
        '<sys>',
        'half', 'E', '4', 'bar',
        'half', 'F', '4', 'bar-light-heavy',
      ];
      const entropies = [
        0.05, 0.05, 0.05, 0.05,
        0.25, 0.25, 0.25, 0.25,
        0.0,
        0.60, 0.60, 0.60, 0.60,
        0.02, 0.02, 0.02, 0.02,
      ];
      const res = aggregateMeasureConfidence(tokens, entropies, {
        guardTriggeredBars: new Set(['2:2']),
        pageIndex: 0,
      });

      expect(res.measures).toHaveLength(4);
      expect(res.measures.map((m: any) => [m.sys, m.bar, m.level, m.guardTriggered, m.page])).toEqual([
        [1, 1, 'clean', false, 0],
        [1, 2, 'amber', false, 0],
        [2, 1, 'red', false, 0],
        [2, 2, 'red', true, 0],
      ]);
      expect(res.flagged).toHaveLength(3);
      expect(res.summary).toEqual({
        totalMeasures: 4,
        cleanCount: 1,
        amberCount: 1,
        redCount: 2,
        meanEntropy: 0.23,
      });
    });

    it('respects custom amberThresh and redThresh boundaries', () => {
      const tokens = ['a', 'bar', 'b', 'bar', 'c', 'bar'];
      const entropies = [0.2, 0.2, 0.3, 0.3, 0.5, 0.5];
      const res = aggregateMeasureConfidence(tokens, entropies, {
        amberThresh: 0.3,
        redThresh: 0.5,
      });
      expect(res.measures.map((m: any) => m.level)).toEqual(['clean', 'amber', 'red']);
      expect(res.measures[0].page).toBeUndefined();
    });

    it('does not split on bar-repeat-left or bar-rest and flushes trailing tokens without final barline', () => {
      const tokens = [
        'bar-repeat-left', 'quarter', 'C', '4', 'bar',
        'bar-rest', '=',
        'quarter', 'D', '4',
      ];
      const entropies = [0.05, 0.05, 0.05, 0.05, 0.05, 0.2, 0.2, 0.5, 0.9, 0.1];
      const res = aggregateMeasureConfidence(tokens, entropies);

      expect(res.measures.map((m: any) => [m.sys, m.bar, m.tokenCount, m.level, m.maxEntropy])).toEqual([
        [1, 1, 5, 'clean', 0.05],
        [1, 2, 2, 'amber', 0.2],
        [1, 3, 3, 'red', 0.9],
      ]);
    });

    it('skips <schema:*>, <prev_state>, </prev_state>, <score_meta>, and all text-span blocks while tracking pickup, partial_bar, and multirest', () => {
      const tokens = [
        '<schema:full>',
        '<score_meta>', 'Title', 'Composer', '</score_meta>',
        '<prev_state>', '</prev_state>',
        '</text_span>', // stray close outside span
        '<sys>', // leading <sys> when tokCnt === 0
        '<pickup>', 'quarter', 'C', '4', 'bar',
        '<partial_bar>', 'quarter', 'D', '4', 'bar',
        'multirest-4', 'bar',
        'multirest-1', 'bar', // n <= 1 ignored -> advances by 1
        'multirest-bad', 'bar', // NaN ignored -> advances by 1
        '<sys_lyr>', '@0', 'La', '</text_span>',
        '<harm>', 'Cmaj7', '</text_span>',
        '<tempo>', 'Allegro', '</text_span>',
        '<dir>', 'cresc.', '</text_span>',
        '<reh>', 'A', '</text_span>',
        '<fb>', '6/4', '</text_span>',
        '<part_name>', 'Violin', '</text_span>',
        'quarter', 'E', '4', 'bar',
      ];
      const entropies = tokens.map((t) => (t === 'Title' || t === 'La' || t === 'Cmaj7' ? 0.99 : 0.05));
      const res = aggregateMeasureConfidence(tokens, entropies);

      expect(res.measures.map((m: any) => m.measure)).toEqual([0, 1, 1, 5, 6, 7]);
      expect(res.measures.every((m: any) => m.sys === 2)).toBe(true);
      expect(res.measures.every((m: any) => m.level === 'clean')).toBe(true);
    });

    it('handles missing/negative/non-finite entropies, non-string tokens, and all-skipped streams', () => {
      const res = aggregateMeasureConfidence(
        ['quarter', 42 as unknown as string, 'bar'],
        [-0.5, NaN], // shorter than tokens and invalid values -> clamped to 0
      );
      expect(res.measures).toHaveLength(1);
      expect(res.measures[0].meanEntropy).toBe(0);
      expect(res.measures[0].maxEntropy).toBe(0);

      const allSkipped = aggregateMeasureConfidence(
        ['<schema:full>', '<score_meta>', 'Meta', '</score_meta>', '<tempo>', 'Fast', '</text_span>'],
        [0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9],
      );
      expect(allSkipped.measures).toEqual([]);
      expect(allSkipped.summary).toEqual({
        totalMeasures: 0,
        cleanCount: 0,
        amberCount: 0,
        redCount: 0,
        meanEntropy: 0,
      });
    });
  });

  describe('formatConfidenceSummary', () => {
    it('formats empty/null, all-clean, amber-only, and red summaries', () => {
      expect(formatConfidenceSummary(null as any)).toEqual({
        text: 'No measures',
        level: 'clean',
        flaggedCount: 0,
      });
      expect(formatConfidenceSummary({ totalMeasures: 0, cleanCount: 0, amberCount: 0, redCount: 0 })).toEqual({
        text: 'No measures',
        level: 'clean',
        flaggedCount: 0,
      });

      expect(formatConfidenceSummary({ totalMeasures: 5 })).toEqual({
        text: 'All 5 bar(s) clean',
        level: 'clean',
        flaggedCount: 0,
      });

      expect(formatConfidenceSummary({ totalMeasures: 4, amberCount: 2, redCount: 0 })).toEqual({
        text: 'Review 2 / 4 flagged bar(s)',
        level: 'amber',
        flaggedCount: 2,
      });

      expect(formatConfidenceSummary({ totalMeasures: 4, amberCount: 1, redCount: 2 })).toEqual({
        text: 'Review 3 / 4 flagged bar(s)',
        level: 'red',
        flaggedCount: 3,
      });
    });
  });
});
