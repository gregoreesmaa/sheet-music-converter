import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import {
  BEAT_EXACT_TOL,
  DEFAULT_MAX_BAND_W,
  DEFAULT_MAX_BAND_H,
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
} from './bar_repair.js';

function makeStripedRgba(width, height) {
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    const band = Math.floor((y * 4) / height); // 0..3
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

describe('Exact rational arithmetic & parseTimeSig', () => {
  it('computes gcd, makeFrac, addFrac, subFrac, mulFrac, eqFrac, cmpFrac', () => {
    assert.equal(gcd(12, 18), 6);
    assert.equal(gcd(-24, 36), 12);
    assert.equal(gcd(0, 7), 7);

    assert.deepEqual(makeFrac(6, 8), { num: 3, den: 4 });
    assert.deepEqual(makeFrac(-6, -8), { num: 3, den: 4 });
    assert.deepEqual(makeFrac(6, -8), { num: -3, den: 4 });
    assert.deepEqual(makeFrac(0, 5), { num: 0, den: 1 });

    // 1/3 + 1/3 + 1/3 === 1/1 exactly (no float drift)
    const oneThird = makeFrac(1, 3);
    const sum = addFrac(addFrac(oneThird, oneThird), oneThird);
    assert.equal(eqFrac(sum, makeFrac(1, 1)), true);
    assert.equal(fracToFloat(sum), 1.0);

    assert.equal(eqFrac(subFrac(makeFrac(5, 4), makeFrac(1, 2)), makeFrac(3, 4)), true);
    assert.equal(eqFrac(mulFrac(makeFrac(2, 3), makeFrac(3, 4)), makeFrac(1, 2)), true);
    assert.ok(cmpFrac(makeFrac(1, 3), makeFrac(1, 2)) < 0);
    assert.equal(cmpFrac(makeFrac(2, 4), makeFrac(1, 2)), 0);
  });

  it('parses standard, compound, cut/common, and invalid time signatures', () => {
    assert.deepEqual(parseTimeSig('time-4-4'), { num: 4, den: 1 });
    assert.deepEqual(parseTimeSig('time-3-4'), { num: 3, den: 1 });
    assert.deepEqual(parseTimeSig('time-6-8'), { num: 3, den: 1 });
    assert.deepEqual(parseTimeSig('time-5-8'), { num: 5, den: 2 });
    assert.deepEqual(parseTimeSig('time-2-2'), { num: 4, den: 1 });
    assert.deepEqual(parseTimeSig('time-12-8'), { num: 6, den: 1 });
    assert.deepEqual(parseTimeSig('time-C'), { num: 4, den: 1 });
    assert.deepEqual(parseTimeSig('time-C-slash'), { num: 4, den: 1 });
    assert.equal(parseTimeSig('time-4-0'), null);
    assert.equal(parseTimeSig('clef-G-2'), null);
    assert.equal(parseTimeSig(''), null);
  });
});

describe('findBrokenMeterBars: exact rational meter tracking & exemptions', () => {
  it('tracks dotted notes, double-dots, chords, rests, full-bar rests, tuplets, and multi-staff', () => {
    // 4/4 score with:
    // Bar 0: dotted half (3) + quarter (1) = 4
    // Bar 1: double-dotted half (3.5) + eighth (0.5) = 4, with simultaneous <chord> notes
    // Bar 2: triplet of quarters (3 * 2/3 = 2) + half rest (2) = 4
    // Bar 3: multi-staff (staff 0: bar-rest, staff 1: voice-1 whole + voice-2 4 quarters) = 4
    const tokens = [
      '<schema:full>', 'clef-G-2', 'key0', 'time-4-4',
      // Bar 0
      'half', 'dot', 'C', '4', 'quarter', 'D', '4', 'bar',
      // Bar 1
      'half', 'dot2', 'E', '4', '<chord>', 'half', 'dot2', 'G', '4', 'eighth', 'F', '4', 'bar',
      // Bar 2 (triplet via tup-3-2)
      'tup-3-2', 'quarter', 'C', '4', 'quarter', 'D', '4', 'quarter', 'E', '4', 'tup-close',
      'half', 'rest', 'bar',
      // Bar 3 (multi-staff + multi-voice)
      'bar-rest', '<staff>',
      'voice-1', 'whole', 'C', '3',
      'voice-2', 'quarter', 'G', '2', 'quarter', 'G', '2', 'quarter', 'G', '2', 'quarter', 'G', '2',
      'bar',
    ];
    assert.deepEqual(findBrokenMeterBars(tokens), []);
  });

  it('tracks compact numeric durations, shorthand rests r*, <brest>/mrep-1, and tup-open A : N', () => {
    const tokens = [
      'clef-G-2', 'time-3-4',
      // Bar 0: 4 + 4 + 8 + r8 = 3 beats
      '4', 'C', '4', '4', 'D', '4', '8', 'E', '4', 'r8', 'bar',
      // Bar 1: tup-open 3 : 2 of 8th notes (3 * 0.5 * 2/3 = 1) + 2 = 3 beats
      'tup-open', '3', ':', '2', '8', 'C', '4', '8', 'D', '4', '8', 'E', '4', 'tup-close',
      '2', 'F', '4', 'bar',
      // Bar 2: <brest>
      '<brest>', 'bar',
      // Bar 3: mrep-1
      'mrep-1', 'bar',
    ];
    assert.deepEqual(findBrokenMeterBars(tokens), []);
  });

  it('detects underfill and overfill accurately', () => {
    const tokens = [
      'clef-G-2', 'time-4-4',
      // Bar 0: valid 4 beats
      'quarter', 'C', '4', 'quarter', 'D', '4', 'quarter', 'E', '4', 'quarter', 'F', '4', 'bar',
      // Bar 1: underfill (3 beats)
      'quarter', 'C', '4', 'quarter', 'D', '4', 'quarter', 'E', '4', 'bar',
      // Bar 2: overfill (5 beats)
      'half', 'C', '4', 'half', 'D', '4', 'quarter', 'E', '4', 'bar',
    ];
    const broken = findBrokenMeterBars(tokens);
    assert.equal(broken.length, 2);
    assert.equal(broken[0].sysIdx, 0);
    assert.equal(broken[0].barIdx, 1);
    assert.equal(broken[0].reason, 'underfill');
    assert.equal(broken[0].actualBeats, 3);
    assert.equal(broken[0].expectedBeats, 4);

    assert.equal(broken[1].sysIdx, 0);
    assert.equal(broken[1].barIdx, 2);
    assert.equal(broken[1].reason, 'overfill');
    assert.equal(broken[1].actualBeats, 5);
    assert.equal(broken[1].expectedBeats, 4);
  });

  it('exempts <pickup>, <partial_bar>, opening bar-0 anacrusis, <multirest>, and bar-light-heavy final bar', () => {
    const tokens = [
      'clef-G-2', 'time-4-4',
      // Bar 0: opening anacrusis (1 beat underfill -> exempt)
      'quarter', 'G', '4', 'bar',
      // Bar 1: explicit <pickup> underfill -> exempt
      '<pickup>', 'half', 'C', '4', 'bar',
      // Bar 2: <partial_bar> -> exempt
      'quarter', 'D', '4', '<partial_bar>',
      // Bar 3: <multirest> -> exempt
      '<multirest>', '4', 'bar',
      // Bar 4: valid full bar
      'whole', 'E', '4', 'bar',
      // Bar 5: final partial bar with bar-light-heavy -> exempt
      'half', 'C', '4', 'bar-light-heavy',
    ];
    assert.deepEqual(findBrokenMeterBars(tokens), []);
  });

  it('still flags opening bar-0 OVERFILL (only underfill is anacrusis)', () => {
    const tokens = [
      'clef-G-2', 'time-4-4',
      'whole', 'C', '4', 'quarter', 'D', '4', 'bar',
    ];
    const broken = findBrokenMeterBars(tokens);
    assert.equal(broken.length, 1);
    assert.equal(broken[0].barIdx, 0);
    assert.equal(broken[0].reason, 'overfill');
  });

  it('exempts TAB staves while still checking non-TAB staves', () => {
    const tokens = [
      '<staff-def>', 'clef-G-2', 'time-4-4',
      '<staff-def>', 'clef-TAB-6', 'time-4-4',
      // Bar 0: staff 0 valid (4 beats), staff 1 TAB (2 beats -> exempt)
      'whole', 'C', '4', '<staff>', 'half', 'C', '3', 'bar',
    ];
    assert.deepEqual(findBrokenMeterBars(tokens), []);
  });
});

describe('cropSystemBandHighRes', () => {
  it('crops padded band, outputs mult-16 dims within budget, and preserves pixel band content', () => {
    const w = 1600;
    const h = 2200;
    const rgba = makeStripedRgba(w, h);

    const res = cropSystemBandHighRes(rgba, w, h, [0.25, 0.50], {
      targetSpPx: 16.0,
      estSpPx: 10.0,
      maxBandW: DEFAULT_MAX_BAND_W,
      maxBandH: DEFAULT_MAX_BAND_H,
    });

    assert.equal(res.width % 16, 0);
    assert.equal(res.height % 16, 0);
    assert.ok(res.width >= 16 && res.width <= DEFAULT_MAX_BAND_W);
    assert.ok(res.height >= 16 && res.height <= DEFAULT_MAX_BAND_H);
    assert.ok(res.width * res.height <= DEFAULT_MAX_BAND_W * DEFAULT_MAX_BAND_H);
    assert.equal(res.rgba.length, res.width * res.height * 4);
    assert.ok(res.yRangeNorm[0] < 0.25 && res.yRangeNorm[0] >= 0);
    assert.ok(res.yRangeNorm[1] > 0.50 && res.yRangeNorm[1] <= 1);

    // Center pixel of crop should come from band 1 (r=80, g=205, b=128, a=255)
    const cy = Math.floor(res.height / 2);
    const cx = Math.floor(res.width / 2);
    const pIdx = (cy * res.width + cx) * 4;
    assert.equal(res.rgba[pIdx], 80);
    assert.equal(res.rgba[pIdx + 1], 205);
    assert.equal(res.rgba[pIdx + 2], 128);
    assert.equal(res.rgba[pIdx + 3], 255);
  });

  it('respects tight custom maxBandW/maxBandH caps', () => {
    const w = 1000;
    const h = 1000;
    const rgba = makeStripedRgba(w, h);
    const res = cropSystemBandHighRes(rgba, w, h, 0.5, {
      targetSpPx: 24.0,
      estSpPx: 8.0,
      maxBandW: 512,
      maxBandH: 256,
    });
    assert.equal(res.width % 16, 0);
    assert.equal(res.height % 16, 0);
    assert.ok(res.width <= 512);
    assert.ok(res.height <= 256);
    assert.ok(res.width * res.height <= 512 * 256);
  });
});

describe('spliceRepairedBar & repairBrokenBarsHighRes', () => {
  it('fast no-op when 0 broken bars (zero crops, zero decode calls)', async () => {
    const clean = [
      'clef-G-2', 'time-4-4',
      'whole', 'C', '4', 'bar',
      'half', 'D', '4', 'half', 'E', '4', 'bar-light-heavy',
    ];
    let called = 0;
    const { tokens, stats } = await repairBrokenBarsHighRes(
      clean,
      { rgba: makeStripedRgba(200, 200), width: 200, height: 200 },
      [[0.1, 0.4]],
      () => {
        called += 1;
        return [];
      },
    );
    assert.equal(called, 0);
    assert.equal(stats.brokenFound, 0);
    assert.equal(stats.barsRepaired, 0);
    assert.equal(stats.decodeCalls, 0);
    assert.deepEqual(tokens, clean);
  });

  it('repairs single broken bar with bit-for-bit sibling preservation and inherited time sig across <sys>', async () => {
    // Sys 0: time-3-4, 2 valid bars
    // Sys 1: inherits time-3-4 (no time-3-4 repeated), bar 0 valid, bar 1 broken (2 beats), bar 2 valid
    const sys0 = [
      'clef-G-2', 'time-3-4',
      'half', 'dot', 'C', '4', 'bar',
      'quarter', 'D', '4', 'half', 'E', '4', 'bar',
    ];
    const sys1Bar0 = ['quarter', 'F', '4', 'quarter', 'G', '4', 'quarter', 'A', '4', 'bar'];
    const sys1Bar1Broken = ['quarter', 'B', '4', 'quarter', 'C', '5', 'bar']; // 2 beats != 3
    const sys1Bar2 = ['half', 'dot', 'G', '4', 'bar'];
    const orig = [...sys0, '<sys>', 'clef-G-2', ...sys1Bar0, ...sys1Bar1Broken, ...sys1Bar2];

    const repairedBand = [
      'clef-G-2',
      // Band decodes bar 0 slightly differently — must NOT overwrite orig bar 0!
      'half', 'dot', 'A', '4', 'bar',
      // Repaired bar 1 (exact 3 beats)
      'quarter', 'B', '4', 'half', 'C', '5', 'bar',
      // Band decodes bar 2 differently — must NOT overwrite orig bar 2!
      'quarter', 'G', '4', 'quarter', 'G', '4', 'quarter', 'G', '4', 'bar',
    ];

    let decodeMeta = null;
    const { tokens, stats } = await repairBrokenBarsHighRes(
      orig,
      { rgba: makeStripedRgba(400, 600), width: 400, height: 600 },
      [[0.05, 0.40], [0.55, 0.90]],
      (band, meta) => {
        decodeMeta = { band, meta };
        return repairedBand;
      },
    );

    assert.equal(stats.brokenFound, 1);
    assert.equal(stats.barsRepaired, 1);
    assert.equal(stats.decodeCalls, 1);
    assert.equal(decodeMeta.meta.sysIdx, 1);
    assert.equal(decodeMeta.meta.scaleId, 1);
    assert.deepEqual(findBrokenMeterBars(tokens), []);

    // Verify bit-for-bit sibling preservation (sys0, sys1Bar0, sys1Bar2 untouched)
    const expected = [
      ...sys0, '<sys>', 'clef-G-2',
      ...sys1Bar0,
      'quarter', 'B', '4', 'half', 'C', '5', 'bar',
      ...sys1Bar2,
    ];
    assert.deepEqual(tokens, expected);
  });

  it('groups multiple broken bars in the same system into 1 crop + 1 decodeBandFn call', async () => {
    const orig = [
      'clef-G-2', 'time-4-4',
      'whole', 'C', '4', 'bar', // bar 0 valid
      'half', 'D', '4', 'bar', // bar 1 broken (2 != 4)
      'whole', 'E', '4', 'bar', // bar 2 valid
      'half', 'F', '4', 'quarter', 'G', '4', 'bar', // bar 3 broken (3 != 4)
    ];
    const repairedBand = [
      'clef-G-2', 'time-4-4',
      'whole', 'C', '4', 'bar',
      'whole', 'D', '4', 'bar',
      'whole', 'E', '4', 'bar',
      'half', 'F', '4', 'half', 'G', '4', 'bar',
    ];

    let calls = 0;
    const { tokens, stats } = await repairBrokenBarsHighRes(
      orig,
      { rgba: makeStripedRgba(400, 300), width: 400, height: 300 },
      [[0.1, 0.9]],
      async () => {
        calls += 1;
        return { tokens: repairedBand };
      },
    );

    assert.equal(calls, 1);
    assert.equal(stats.brokenFound, 2);
    assert.equal(stats.barsRepaired, 2);
    assert.equal(stats.decodeCalls, 1);
    assert.equal(stats.systemsCropped, 1);
    assert.deepEqual(findBrokenMeterBars(tokens), []);
  });

  it('rejects bad/mismatched repairs (wrong beat sum, staff mismatch, or breaking a sibling bar)', () => {
    const orig = [
      '<staff-def>', 'clef-G-2', 'time-4-4',
      '<staff-def>', 'clef-F-4', 'time-4-4',
      // Bar 0: valid 2 staves
      'whole', 'C', '4', '<staff>', 'whole', 'C', '3', 'bar',
      // Bar 1: broken staff 0 (3 beats), staff 1 valid (4 beats)
      'half', 'dot', 'D', '4', '<staff>', 'whole', 'D', '3', 'bar',
      // Bar 2: valid 2 staves
      'whole', 'E', '4', '<staff>', 'whole', 'E', '3', 'bar',
    ];

    // Case A: repaired bar 1 still has wrong beat sum (3.5 beats)
    const badMeter = [
      '<staff-def>', 'clef-G-2', 'time-4-4',
      '<staff-def>', 'clef-F-4', 'time-4-4',
      'whole', 'C', '4', '<staff>', 'whole', 'C', '3', 'bar',
      'half', 'dot2', 'D', '4', '<staff>', 'whole', 'D', '3', 'bar',
    ];
    const rA = spliceRepairedBar(orig, 0, 1, badMeter);
    assert.equal(rA.spliced, false);
    assert.deepEqual(rA.tokens, orig);

    // Case B: repaired bar 1 drops staff 2 (staff count mismatch: 1 != 2)
    const badStaves = [
      'clef-G-2', 'time-4-4',
      'whole', 'C', '4', 'bar',
      'whole', 'D', '4', 'bar',
    ];
    const rB = spliceRepairedBar(orig, 0, 1, badStaves);
    assert.equal(rB.spliced, false);
    assert.deepEqual(rB.tokens, orig);

    // Case C: repaired bar 1 injects a courtesy time-3-4 at bar end that breaks valid sibling bar 2!
    const breaksSibling = [
      '<staff-def>', 'clef-G-2', 'time-4-4',
      '<staff-def>', 'clef-F-4', 'time-4-4',
      'whole', 'C', '4', '<staff>', 'whole', 'C', '3', 'bar',
      'whole', 'D', '4', 'time-3-4', '<staff>', 'whole', 'D', '3', 'time-3-4', 'bar',
    ];
    const rC = spliceRepairedBar(orig, 0, 1, breaksSibling);
    assert.equal(rC.spliced, false);
    assert.deepEqual(rC.tokens, orig);
  });
});

describe('sanitizeDecodedBekernTokens', () => {
  it('truncates post-bar-light-heavy loop_1bar and rest-bar spam', () => {
    const tokens = [
      'clef-G-2', 'time-4-4',
      'whole', 'C', '4', 'bar',
      'whole', 'G', '4', 'bar-light-heavy',
      // Hallucinated loop_1bar spam after final barline:
      'quarter', 'C', '4', 'quarter', 'C', '4', 'quarter', 'C', '4', 'quarter', 'C', '4', 'bar',
      'quarter', 'C', '4', 'quarter', 'C', '4', 'quarter', 'C', '4', 'quarter', 'C', '4', 'bar',
      'quarter', 'C', '4', 'quarter', 'C', '4', 'quarter', 'C', '4', 'quarter', 'C', '4', 'bar',
    ];
    const { tokens: cleaned, stats } = sanitizeDecodedBekernTokens(tokens);
    assert.equal(stats.postFinalTruncated, 1);
    assert.deepEqual(cleaned, [
      'clef-G-2', 'time-4-4',
      'whole', 'C', '4', 'bar',
      'whole', 'G', '4', 'bar-light-heavy',
    ]);
  });

  it('truncates post-bar-light-heavy rest-bar spam while keeping clean systems intact', () => {
    const tokens = [
      'clef-G-2', 'time-4-4',
      'whole', 'C', '4', 'bar-light-heavy',
      'bar-rest', 'bar',
      'bar-rest', 'bar',
    ];
    const { tokens: cleaned, stats } = sanitizeDecodedBekernTokens(tokens);
    assert.equal(stats.postFinalTruncated, 1);
    assert.deepEqual(cleaned, ['clef-G-2', 'time-4-4', 'whole', 'C', '4', 'bar-light-heavy']);
  });

  it('trims <sys_lyr> OOB @nidx >= curSysNoteCount and deduplicates same-system v=N verses', () => {
    // System 0 has 3 notes (indices 0, 1, 2)
    const tokens = [
      'clef-G-2', 'time-3-4',
      'quarter', 'C', '4', 'quarter', 'D', '4', 'quarter', 'E', '4', 'bar',
      // Valid v=1 with OOB @3 and @4 at end -> trimmed to @0..@2
      '<sys_lyr>', 'v=1', '@0', 'lyr-beg', '@1', 'lyr-mid', '@2', 'lyr-end', '@3', 'lyr-beg', '@4', 'lyr-end', '</text_span>',
      // Duplicate v=1 in same system -> dropped completely
      '<sys_lyr>', 'v=1', '@0', 'lyr-beg', '@1', 'lyr-end', '</text_span>',
      // Distinct v=2 in same system -> kept
      '<sys_lyr>', 'v=2', '@0', 'lyr-beg', '@1', 'lyr-end', '</text_span>',
      // Next system: v=1 is allowed again!
      '<sys>',
      'clef-G-2', 'quarter', 'F', '4', 'quarter', 'G', '4', 'quarter', 'A', '4', 'bar',
      '<sys_lyr>', 'v=1', '@0', 'lyr-beg', '@1', 'lyr-end', '</text_span>',
    ];

    const { tokens: cleaned, stats } = sanitizeDecodedBekernTokens(tokens);
    assert.equal(stats.sysLyrSpansTrimmed, 1);
    assert.equal(stats.dupVersesDropped, 1);
    assert.equal(stats.sysLyrSpansDropped, 1);
    assert.deepEqual(cleaned, [
      'clef-G-2', 'time-3-4',
      'quarter', 'C', '4', 'quarter', 'D', '4', 'quarter', 'E', '4', 'bar',
      '<sys_lyr>', 'v=1', '@0', 'lyr-beg', '@1', 'lyr-mid', '@2', 'lyr-end', '</text_span>',
      '<sys_lyr>', 'v=2', '@0', 'lyr-beg', '@1', 'lyr-end', '</text_span>',
      '<sys>',
      'clef-G-2', 'quarter', 'F', '4', 'quarter', 'G', '4', 'quarter', 'A', '4', 'bar',
      '<sys_lyr>', 'v=1', '@0', 'lyr-beg', '@1', 'lyr-end', '</text_span>',
    ]);
  });

  it('trims bare monotonic @0 @1 @2 ... counting loops and drops spans stripped of all anchors', () => {
    // 12 notes in system so @0..@11 are all in-bounds, but @2..@9 is an 8-long bare monotonic run
    const notes = [];
    for (let i = 0; i < 12; i++) {
      notes.push('eighth', 'C', '4');
    }
    const tokens = [
      'clef-G-2', 'time-6-4',
      ...notes, 'bar',
      // Span 1: valid prefix @0 lyr-beg @1 lyr-end followed by bare counting loop @2 @3 ... @9
      '<sys_lyr>', 'v=1', '@0', 'lyr-beg', '@1', 'lyr-end',
      '@2', '@3', '@4', '@5', '@6', '@7', '@8', '@9', '</text_span>',
      // Span 2: pure bare counting loop from start -> all anchors stripped -> entire span dropped
      '<sys_lyr>', 'v=2', '@0', '@1', '@2', '@3', '@4', '@5', '@6', '@7', '</text_span>',
    ];

    const { tokens: cleaned, stats } = sanitizeDecodedBekernTokens(tokens);
    assert.equal(stats.sysLyrSpansTrimmed, 1);
    assert.equal(stats.sysLyrSpansDropped, 1);
    assert.deepEqual(cleaned, [
      'clef-G-2', 'time-6-4',
      ...notes, 'bar',
      '<sys_lyr>', 'v=1', '@0', 'lyr-beg', '@1', 'lyr-end', '</text_span>',
    ]);
  });
});
