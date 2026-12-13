import test from 'node:test';
import assert from 'node:assert/strict';
import {
  computeTokenEntropy,
  aggregateMeasureConfidence,
  formatConfidenceSummary,
} from './confidence_overlay.js';

test('computeTokenEntropy: peaked, uniform-2, uniform-4, masked -Infinity, and offset', () => {
  // 1. Strongly peaked logit -> H ~ 0
  const peaked = new Float32Array([25.0, -5.0, -5.0, -5.0]);
  assert.ok(computeTokenEntropy(peaked, 4, 0) < 1e-6);

  // 2. Uniform over 2 finite logits, 2 masked -Infinity -> H == ln(2)
  const unif2 = new Float32Array([3.0, 3.0, -Infinity, -Infinity]);
  assert.ok(Math.abs(computeTokenEntropy(unif2, 4, 0) - Math.LN2) < 1e-6);

  // 3. Uniform over 4 logits at offset 4 -> H == ln(4)
  const buf = new Float32Array([99, 99, 99, 99, 1.5, 1.5, 1.5, 1.5]);
  assert.ok(Math.abs(computeTokenEntropy(buf, 4, 4) - Math.log(4)) < 1e-6);

  // 4. Degenerate / empty -> 0
  assert.equal(computeTokenEntropy(new Float32Array([]), 0, 0), 0);
  assert.equal(computeTokenEntropy(new Float32Array([-Infinity, -Infinity]), 2, 0), 0);
});

test('aggregateMeasureConfidence: (sys, bar) grouping and clean/amber/red thresholds', () => {
  const tokens = [
    // Sys 1, Bar 1: clean (mean H = 0.05 < 0.15)
    'quarter', 'C', '4', 'bar',
    // Sys 1, Bar 2: amber (mean H = 0.25 in [0.15, 0.45))
    'quarter', 'D', '4', 'bar',
    '<sys>',
    // Sys 2, Bar 1: red by entropy (mean H = 0.60 >= 0.45)
    'half', 'E', '4', 'bar',
    // Sys 2, Bar 2: red by guardTriggered despite low entropy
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
  });

  assert.equal(res.measures.length, 4);
  assert.deepEqual(
    res.measures.map((m) => [m.sys, m.bar, m.level, m.guardTriggered]),
    [
      [1, 1, 'clean', false],
      [1, 2, 'amber', false],
      [2, 1, 'red', false],
      [2, 2, 'red', true],
    ],
  );
  assert.equal(res.flagged.length, 3);
  assert.equal(res.summary.totalMeasures, 4);
  assert.equal(res.summary.cleanCount, 1);
  assert.equal(res.summary.amberCount, 1);
  assert.equal(res.summary.redCount, 2);

  const fmt = formatConfidenceSummary(res.summary);
  assert.equal(fmt.level, 'red');
  assert.equal(fmt.flaggedCount, 3);
  assert.match(fmt.text, /Review 3 \/ 4 flagged/);
});

test('aggregateMeasureConfidence: 0-token NC empty-array safety', () => {
  const res = aggregateMeasureConfidence([], []);
  assert.deepEqual(res.measures, []);
  assert.deepEqual(res.flagged, []);
  assert.deepEqual(res.summary, {
    totalMeasures: 0,
    cleanCount: 0,
    amberCount: 0,
    redCount: 0,
    meanEntropy: 0,
  });
  const fmt = formatConfidenceSummary(res.summary);
  assert.equal(fmt.level, 'clean');
  assert.equal(fmt.flaggedCount, 0);
});

test('aggregateMeasureConfidence: bar-repeat-left does not split measure or increment bar', () => {
  const tokens = [
    'bar-repeat-left', 'quarter', 'C', '4', 'bar',
    'quarter', 'D', '4', 'bar-repeat-right',
  ];
  const entropies = [0.05, 0.05, 0.05, 0.05, 0.05, 0.30, 0.30, 0.30, 0.30];
  const res = aggregateMeasureConfidence(tokens, entropies);
  assert.equal(res.measures.length, 2);
  assert.deepEqual(
    res.measures.map((m) => [m.sys, m.bar, m.tokenCount, m.level]),
    [
      [1, 1, 5, 'clean'],
      [1, 2, 4, 'amber'],
    ],
  );
});

test('Task 2: aggregateMeasureConfidence skips <schema:*>, <score_meta>...</score_meta>, <open_tok>...</text_span> & tracks doc-global measure', () => {
  const tokens = [
    '<schema:full>', '<score_meta>', 'Title', '</score_meta>',
    '<pickup>', 'quarter', 'C', '4', 'bar',
    'quarter', 'D', '4', 'bar',
    '<multirest>', 'multirest-4', 'bar',
    'quarter', 'E', '4', 'bar',
    '<sys_lyr>', '@0', 'La', '</text_span>',
  ];
  const entropies = tokens.map((t) => (t === 'Title' || t === 'La' ? 0.99 : 0.05));
  const res = aggregateMeasureConfidence(tokens, entropies);
  // 4 measures: pickup (measure=0), bar 1 (measure=1), multirest-4 (measure=2, advances by 4), bar 6 (measure=6)
  // High-entropy <score_meta> and <sys_lyr> tokens must NOT pollute measure entropy or create phantom measure!
  assert.equal(res.measures.length, 4);
  assert.deepEqual(res.measures.map((m) => m.measure), [0, 1, 2, 6]);
  assert.ok(res.measures.every((m) => m.level === 'clean'), 'skipped metadata/text spans must not turn measures red');
});
