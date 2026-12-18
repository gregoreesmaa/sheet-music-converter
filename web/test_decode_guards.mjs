import test from 'node:test';
import assert from 'node:assert/strict';
import {
  shouldSuppressEarlyEos,
  shouldEnterTextMode,
  verticalStaffDewarpGrayscale,
  isBarlineToken,
  filterAllRestSystems,
  truncateDuplicateTrailingSystems,
  stripSysLyrTextTokens,
  morph1DHorizontal,
} from './decode_guards.js';

/**
 * Generate a synthetic grayscale sheet-music page with 5-line staves.
 * `curveAmpPx = 0` yields flat horizontal staves; `curveAmpPx > 0` bows the
 * staves smoothly downward near the edges and upward in the center (book-spine curl).
 */
function makeSyntheticCurvedStaffGray(w, h, { curveAmpPx = 0, nStaves = 5, lineThick = 2 } = {}) {
  const gray = new Uint8Array(w * h).fill(245);
  const xStart = Math.floor(w * 0.06);
  const xEnd = Math.ceil(w * 0.94);
  const staffSpacing = Math.max(6, Math.round(h * 0.014));
  const sysPitch = Math.floor((h * 0.78) / nStaves);
  const yMargin = Math.floor(h * 0.11);

  for (let s = 0; s < nStaves; s++) {
    const yBase = yMargin + s * sysPitch;
    for (let x = xStart; x < xEnd; x++) {
      const u = (x - w * 0.5) / (w * 0.44); // [-1, +1]
      const dy = curveAmpPx * (u * u - 0.35);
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
  return gray;
}

/**
 * Measure vertical peak-to-peak drift of the top staff's ink centroid across
 * interior columns [0.15*w, 0.85*w].
 */
function measureTopStaffDriftPx(gray, w, h) {
  const y0 = Math.floor(h * 0.04);
  const y1 = Math.floor(h * 0.22);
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

// ---------------------------------------------------------------------------
// 1. shouldSuppressEarlyEos
// ---------------------------------------------------------------------------

test('shouldSuppressEarlyEos: scp=4.94 (5-sys) suppresses through 4 systems and stops at 5', () => {
  for (const emitted of [1, 2, 3, 4]) {
    assert.equal(
      shouldSuppressEarlyEos(emitted, 4.94, { isNegativeControl: false }),
      true,
      `Expected suppress=true at emitted=${emitted} for scp=4.94`,
    );
  }
  assert.equal(shouldSuppressEarlyEos(5, 4.94, { isNegativeControl: false }), false);
  assert.equal(shouldSuppressEarlyEos(6, 4.94, { isNegativeControl: false }), false);
});

test('shouldSuppressEarlyEos: scp=1.89 (2-sys) uses eff_min_gap=1 for round(expected)>=2', () => {
  assert.equal(shouldSuppressEarlyEos(1, 1.89, { isNegativeControl: false }), true);
  assert.equal(shouldSuppressEarlyEos(2, 1.89, { isNegativeControl: false }), false);
});

test('shouldSuppressEarlyEos: negative control (scp=0.1 or isNegativeControl=true) never suppresses', () => {
  assert.equal(shouldSuppressEarlyEos(1, 0.1, { isNegativeControl: false }), false);
  assert.equal(shouldSuppressEarlyEos(1, 0.1, { isNegativeControl: true }), false);
  assert.equal(shouldSuppressEarlyEos(1, 4.94, { isNegativeControl: true }), false);
  assert.equal(shouldSuppressEarlyEos(1, 1.2, { isNegativeControl: false }), false);
  assert.equal(shouldSuppressEarlyEos(0, 4.94, { isNegativeControl: false }), false);
  assert.equal(
    shouldSuppressEarlyEos(1, 4.94, { isNegativeControl: false, nTokens: 3968, safetyMaxTokens: 3968 }),
    false,
  );
});

// ---------------------------------------------------------------------------
// 2. shouldEnterTextMode
// ---------------------------------------------------------------------------

test('shouldEnterTextMode: respects default 0.75 threshold and null/NaN safety', () => {
  assert.equal(shouldEnterTextMode(0.75), true);
  assert.equal(shouldEnterTextMode(0.95), true);
  assert.equal(shouldEnterTextMode(0.749), false);
  assert.equal(shouldEnterTextMode(0.0), false);
  assert.equal(shouldEnterTextMode(null), false);
  assert.equal(shouldEnterTextMode(undefined), false);
  assert.equal(shouldEnterTextMode(Number.NaN), false);
  assert.equal(shouldEnterTextMode(0.6, 0.5), true);
});

// ---------------------------------------------------------------------------
// 3. Helpers (isBarlineToken, filterAllRestSystems)
// ---------------------------------------------------------------------------

test('helpers: isBarlineToken and filterAllRestSystems parity', () => {
  assert.equal(isBarlineToken('bar'), true);
  assert.equal(isBarlineToken('='), true);
  assert.equal(isBarlineToken('bar-light-heavy'), true);
  assert.equal(isBarlineToken('bar-rest'), false);

  const toks = ['quarter', 'C', '4', 'bar', '<sys>', 'bar-rest', 'bar', 'bar-rest', 'bar'];
  const filtered = filterAllRestSystems(toks);
  assert.equal(filtered.droppedSystems, 1);
  assert.deepEqual(filtered.tokens, ['quarter', 'C', '4', 'bar']);
});

// ---------------------------------------------------------------------------
// 5. verticalStaffDewarpGrayscale
// ---------------------------------------------------------------------------

test('verticalStaffDewarpGrayscale: auto-skips flat page with bit-identical zero drift', () => {
  const w = 512;
  const h = 384;
  const flat = makeSyntheticCurvedStaffGray(w, h, { curveAmpPx: 0 });
  const res = verticalStaffDewarpGrayscale(flat, w, h);
  assert.equal(res.skipped, true, `Expected flat page skipped=true, got peakToPeak=${res.peakToPeakPx}`);
  assert.equal(res.data, flat, 'Flat page must return original buffer untouched');
  assert.equal(res.guardTriggered, false);
});

test('verticalStaffDewarpGrayscale: straightens curved synthetic staff lines', () => {
  const w = 768;
  const h = 576;
  const curved = makeSyntheticCurvedStaffGray(w, h, { curveAmpPx: 15 });
  const driftBefore = measureTopStaffDriftPx(curved, w, h);
  assert.ok(driftBefore > 8.0, `Expected curved input drift > 8 px, got ${driftBefore.toFixed(2)}`);

  const res = verticalStaffDewarpGrayscale(curved, w, h, { maxShiftFrac: 0.03 });
  assert.equal(res.skipped, false, `Expected curved page dewarped, got skipped (peakToPeak=${res.peakToPeakPx})`);
  assert.equal(res.guardTriggered, false);
  assert.equal(res.data.length, w * h);

  const driftAfter = measureTopStaffDriftPx(res.data, w, h);
  assert.ok(
    driftAfter < driftBefore * 0.4,
    `Expected dewarp to cut staff drift by >60% (before=${driftBefore.toFixed(2)}px, after=${driftAfter.toFixed(2)}px)`,
  );
});

test('verticalStaffDewarpGrayscale: <15 ms on 1536px curved page in JS', () => {
  const w = 1536;
  const h = 1152;
  const curved = makeSyntheticCurvedStaffGray(w, h, { curveAmpPx: 18, lineThick: 3 });
  const driftBefore = measureTopStaffDriftPx(curved, w, h);

  // Warm up V8 JIT once, then measure median of 3 runs.
  verticalStaffDewarpGrayscale(curved, w, h, { maxShiftFrac: 0.03 });
  const times = [];
  let lastRes = null;
  for (let i = 0; i < 3; i++) {
    lastRes = verticalStaffDewarpGrayscale(curved, w, h, { maxShiftFrac: 0.03 });
    times.push(lastRes.dewarpMs);
  }
  times.sort((a, b) => a - b);
  const medianMs = times[1];
  assert.equal(lastRes.skipped, false, 'Expected 1536px curved page to dewarp (not skip)');
  const driftAfter = measureTopStaffDriftPx(lastRes.data, w, h);
  assert.ok(
    driftAfter < driftBefore * 0.4,
    `Expected 1536px dewarp to cut staff drift by >60% (before=${driftBefore.toFixed(2)}px, after=${driftAfter.toFixed(2)}px)`,
  );
  assert.ok(
    medianMs < 15.0,
    `Expected 1536px verticalStaffDewarpGrayscale median < 15 ms, got ${medianMs.toFixed(2)} ms (all: ${times.join(', ')})`,
  );
});

test('truncateDuplicateTrailingSystems: 833cf55 parity (verbatim+header noise, truncated tail, longer S2)', () => {
  const s1Body = [
    'voice-1',
    'quarter', 'C', '4', 'quarter', 'D', '4', 'quarter', 'E', '4', 'quarter', 'F', '4', 'bar',
    'quarter', 'G', '4', 'quarter', 'A', '4', 'quarter', 'B', '4', 'quarter', 'C', '5', 'bar',
  ];

  // Case 1: near-verbatim repeat with <part_name> header noise -> drop trailing
  const case1 = [
    '<schema:full>', '<part>', '<part_name>', '@0', '</text_span>', '<staff-def>', 'clef-G-2', 'key+0', 'time-4-4',
    ...s1Body,
    '<sys>',
    '<part>', '<staff-def>', 'clef-G-2', 'key+0', 'time-4-4',
    ...s1Body,
  ];
  const r1 = truncateDuplicateTrailingSystems(case1);
  assert.equal(r1.droppedSystems, 1);
  assert.equal(r1.tokens.includes('<sys>'), false);
  assert.equal(r1.tokens[0], '<schema:full>');

  // Case 2: truncated trailing repeat (cut off mid-bar) -> drop trailing
  const case2 = [
    '<schema:full>', 'clef-G-2', 'key+0', 'time-4-4',
    ...s1Body,
    '<sys>',
    'clef-G-2', 'key+0', 'time-4-4',
    ...s1Body.slice(0, 14),
  ];
  const r2 = truncateDuplicateTrailingSystems(case2);
  assert.equal(r2.droppedSystems, 1);
  assert.equal(r2.tokens.includes('<sys>'), false);

  // Case 3: longer S2 repeat of shorter S1 -> drop S1, keep longer S2, preserve <schema:full>
  const s2Longer = [
    ...s1Body,
    'half', 'D', '5', 'half', 'C', '5', 'bar-light-heavy',
  ];
  const case3 = [
    '<schema:full>', 'clef-G-2', 'key+0', 'time-4-4',
    ...s1Body,
    '<sys>',
    'clef-G-2', 'key+0', 'time-4-4',
    ...s2Longer,
  ];
  const r3 = truncateDuplicateTrailingSystems(case3);
  assert.equal(r3.droppedSystems, 1);
  assert.equal(r3.tokens.includes('<sys>'), false);
  assert.equal(r3.tokens[0], '<schema:full>');
  assert.equal(r3.tokens[r3.tokens.length - 1], 'bar-light-heavy');

  // Distinct systems -> untouched
  const distinct = [
    '<schema:full>', 'clef-G-2', ...s1Body,
    '<sys>',
    'clef-G-2', 'voice-1', 'half', 'A', '3', 'half', 'B', '3', 'bar', 'whole', 'C', '4', 'bar',
  ];
  const r4 = truncateDuplicateTrailingSystems(distinct);
  assert.equal(r4.droppedSystems, 0);
  assert.deepEqual(r4.tokens, distinct);
});

test('Round-1 fixes: bar-repeat-left excluded, morph1DHorizontal border parity, trailing text_span dedup, score_meta + entropy preservation', () => {
  // 1. bar-repeat-left is a measure-opening token, NOT a closing barline
  assert.equal(isBarlineToken('bar-repeat-left'), false);
  assert.equal(isBarlineToken('bar-rest'), false);
  assert.equal(isBarlineToken('bar'), true);
  assert.equal(isBarlineToken('bar-repeat-right'), true);
  assert.equal(isBarlineToken('bar-light-heavy'), true);

  // 2. morph1DHorizontal exact parity vs brute-force across left/right borders and block boundaries
  for (const len of [5, 7, 13, 19, 32]) {
    const src = new Float32Array(len);
    for (let i = 0; i < len; i++) {
      src[i] = Math.sin(i * 1.7 + len) * 10 + (i % 3 === 0 ? 5 : -2);
    }
    const prefix = new Float32Array(len);
    const suffix = new Float32Array(len);
    const dst = new Float32Array(len);
    for (const kLen of [3, 5, 9, 15]) {
      const half = kLen >> 1;
      for (const isMax of [true, false]) {
        morph1DHorizontal(src, 0, len, kLen, isMax, dst, 0, prefix, suffix);
        for (let i = 0; i < len; i++) {
          const lo = Math.max(0, i - half);
          const hi = Math.min(len - 1, i + half);
          let expected = src[lo];
          for (let j = lo + 1; j <= hi; j++) {
            expected = isMax ? Math.max(expected, src[j]) : Math.min(expected, src[j]);
          }
          assert.ok(
            Math.abs(dst[i] - expected) < 1e-6,
            `morph1DHorizontal mismatch (len=${len}, kLen=${kLen}, isMax=${isMax}, i=${i}): got ${dst[i]}, want ${expected}`,
          );
        }
      }
    }
  }

  // 3. Trailing <sys_lyr> ... </text_span> after bar in prev does NOT disable dedup
  const sBody = [
    'voice-1',
    'quarter', 'C', '4', 'quarter', 'D', '4', 'quarter', 'E', '4', 'quarter', 'F', '4', 'bar',
    'quarter', 'G', '4', 'quarter', 'A', '4', 'quarter', 'B', '4', 'quarter', 'C', '5', 'bar',
  ];
  const withTrailingLyr = [
    '<schema:full>', 'clef-G-2', ...sBody, '<sys_lyr>', '@0', 'La', '</text_span>',
    '<sys>',
    'clef-G-2', ...sBody,
  ];
  const lyrRes = truncateDuplicateTrailingSystems(withTrailingLyr);
  assert.equal(lyrRes.droppedSystems, 1);
  assert.equal(lyrRes.tokens.includes('<sys>'), false);

  // 4. Case 3 preserves <schema:full> + <score_meta>...</score_meta> AND 1:1 entropies
  const s2Longer = [...sBody, 'half', 'D', '5', 'half', 'C', '5', 'bar-light-heavy'];
  const case3Meta = [
    '<schema:full>', '<score_meta>', 'Title', '</score_meta>', 'clef-G-2', ...sBody,
    '<sys>',
    'clef-G-2', ...s2Longer,
  ];
  const case3Ents = case3Meta.map((_, idx) => Number(((idx + 1) * 0.01).toFixed(4)));
  const rMeta3 = truncateDuplicateTrailingSystems(case3Meta, { entropies: case3Ents });
  assert.equal(rMeta3.droppedSystems, 1);
  assert.deepEqual(rMeta3.tokens.slice(0, 4), ['<schema:full>', '<score_meta>', 'Title', '</score_meta>']);
  assert.equal(rMeta3.entropies.length, rMeta3.tokens.length);
  assert.deepEqual(rMeta3.entropies.slice(0, 4), case3Ents.slice(0, 4));

  // 5. filterAllRestSystems preserves <schema:full> + <score_meta>...</score_meta> AND 1:1 entropies when system 0 dropped
  const restSys0 = [
    '<schema:full>', '<score_meta>', 'Op1', '</score_meta>', 'clef-G-2', 'bar-rest', 'bar', 'bar-rest', 'bar',
    '<sys>',
    'clef-G-2', 'quarter', 'C', '4', 'bar',
  ];
  const restEnts = restSys0.map((_, idx) => Number(((idx + 1) * 0.02).toFixed(4)));
  const rRest = filterAllRestSystems(restSys0, { entropies: restEnts });
  assert.equal(rRest.droppedSystems, 1);
  assert.deepEqual(rRest.tokens, ['<schema:full>', '<score_meta>', 'Op1', '</score_meta>', 'clef-G-2', 'quarter', 'C', '4', 'bar']);
  assert.equal(rRest.entropies.length, rRest.tokens.length);
  assert.deepEqual(rRest.entropies.slice(0, 4), restEnts.slice(0, 4));
  assert.deepEqual(rRest.entropies.slice(4), restEnts.slice(10));
});

test('Task 2: filterAllRestSystems exemptions & truncateDuplicateTrailingSystems caXyStats/expectedSysCount guard', () => {
  // 1. Systems with <multirest>, mrep-*, unpitched, <reh>, <tempo>, volta-*, bar-repeat-* must NOT be dropped
  for (const exemptTok of ['<multirest>', 'multirest-4', 'mrep-1', 'nh-slash', 'unpitched', '<reh>', '<tempo>', 'volta-1', 'bar-repeat-left']) {
    const toks = ['clef-G-2', exemptTok, 'bar-rest', 'bar', 'bar-rest', 'bar'];
    const res = filterAllRestSystems(toks);
    assert.equal(res.droppedSystems, 0, `filterAllRestSystems must exempt system containing ${exemptTok}`);
  }

  // 2. truncateDuplicateTrailingSystems respects expectedSysCount & caXyStats vertical separation (no strophic deletion)
  const body = [
    'voice-1',
    'quarter', 'C', '4', 'quarter', 'D', '4', 'quarter', 'E', '4', 'quarter', 'F', '4', 'bar',
    'quarter', 'G', '4', 'quarter', 'A', '4', 'quarter', 'B', '4', 'quarter', 'C', '5', 'bar',
  ];
  const strophic = ['clef-G-2', ...body, '<sys>', 'clef-G-2', ...body];
  const resExp = truncateDuplicateTrailingSystems(strophic, { expectedSysCount: 2 });
  assert.equal(resExp.droppedSystems, 0, 'must not drop legitimate 2nd system when expectedSysCount=2');

  const resCa = truncateDuplicateTrailingSystems(strophic, {
    sysYCentroids: [0.25, 0.65],
  });
  assert.equal(resCa.droppedSystems, 0, 'must not drop vertically separated strophic system');
});

test('S6 #7 parity: nTokens===0 step-0 EOS suppression & closing-barline semantics', () => {
  // Matches decode_flags.py:308,327 (nTokens === 0 must never suppress step-0 <eos>, even if emittedSystems=1)
  assert.equal(
    shouldSuppressEarlyEos(1, 4.94, { isNegativeControl: false, nTokens: 0 }),
    false,
  );
  assert.equal(
    shouldSuppressEarlyEos(1, 4.94, { isNegativeControl: false, nTokens: 1 }),
    true,
  );
  // bar-repeat-left is measure-opening (not closing), tested by test_bekern_fsa & test_confidence_overlay
  assert.equal(isBarlineToken('bar-repeat-left'), false);
  assert.equal(isBarlineToken('bar-repeat-right'), true);
  assert.equal(isBarlineToken('bar-rest'), false);
});

test('Lyrics-Free Always-OCR: stripSysLyrTextTokens keeps structural markers and preserves other spans', () => {
  const input = [
    '<schema:full>', '<part>', 'clef-G-2',
    '<dir>', 'Allegro', 'ma', 'non', 'troppo', '</text_span>',
    '<sys_lyr>', 'v=1', '@0', 'Come', 'lyr-beg', '@1', 'all', 'lyr-end', '@2', 'ä', 'lyr-ext', '</text_span>',
    '<sys_lyr:v2>', '@0', 'Glo-', 'lyr-beg', '@1', 'ria', 'lyr-end', '</text_span>',
    '<harm>', '@0', 'Cmaj7', '</text_span>',
    'bar',
  ];
  assert.deepEqual(stripSysLyrTextTokens(input), [
    '<schema:full>', '<part>', 'clef-G-2',
    '<dir>', 'Allegro', 'ma', 'non', 'troppo', '</text_span>',
    '<sys_lyr>', 'v=1', '@0', 'lyr-beg', '@1', 'lyr-end', '@2', 'lyr-ext', '</text_span>',
    '<sys_lyr:v2>', '@0', 'lyr-beg', '@1', 'lyr-end', '</text_span>',
    '<harm>', '@0', 'Cmaj7', '</text_span>',
    'bar',
  ]);
});

test('filterAllRestSystems: expectedSysCount guards Page 2 System 1 ([C] rests + bar-double) while dropping 8th hallucinated tail', () => {
  const sysRestDouble = [
    'clef-G-2', 'key+0',
    'bar-rest', 'bar', 'bar-rest', 'bar', 'bar-rest', 'bar', 'bar-rest', 'bar-double',
  ];
  const sysRestSimple = [
    'clef-G-2', 'key+0',
    'bar-rest', 'bar', 'bar-rest', 'bar', 'bar-rest', 'bar', 'bar-rest', 'bar',
  ];
  const makeMusicSys = (step) => ['clef-G-2', 'key+0', 'quarter', step, '4', 'bar'];

  // Case 1: 7 systems total with expectedSysCount = 7.01 (Page 2 System 1 is all-rest + bar-double).
  // Even without bar-double exemption, decoded count (7) <= round(7.01) = 7 so NO system is dropped.
  const sevenSysTokens = [
    ...sysRestDouble,
    '<sys>', ...makeMusicSys('C'),
    '<sys>', ...makeMusicSys('D'),
    '<sys>', ...makeMusicSys('E'),
    '<sys>', ...makeMusicSys('F'),
    '<sys>', ...makeMusicSys('G'),
    '<sys>', ...makeMusicSys('A'),
  ];
  const rKeep7 = filterAllRestSystems(sevenSysTokens, { expectedSysCount: 7.01 });
  assert.equal(rKeep7.droppedSystems, 0);
  assert.deepEqual(rKeep7.tokens, sevenSysTokens);

  // Even when System 0 ends with plain `bar` instead of `bar-double`, expectedSysCount=7.01 protects it when 7 systems exist.
  const sevenSysSimpleTokens = [
    ...sysRestSimple,
    '<sys>', ...makeMusicSys('C'),
    '<sys>', ...makeMusicSys('D'),
    '<sys>', ...makeMusicSys('E'),
    '<sys>', ...makeMusicSys('F'),
    '<sys>', ...makeMusicSys('G'),
    '<sys>', ...makeMusicSys('A'),
  ];
  assert.equal(filterAllRestSystems(sevenSysSimpleTokens, { expectedSysCount: 7.01 }).droppedSystems, 0);
  assert.equal(filterAllRestSystems(sevenSysSimpleTokens, 7.01).droppedSystems, 0);

  // Case 2: 8 systems total with expectedSysCount = 7.01 -> System 0 (bar-rest x4 + bar-double) MUST be preserved,
  // while the 8th hallucinated all-rest tail system IS dropped!
  const hallucinatedTail = ['clef-G-2', 'bar-rest', 'bar', 'bar-rest', 'bar'];
  const eightSysTokens = [...sevenSysTokens, '<sys>', ...hallucinatedTail];
  const eightSysEnts = eightSysTokens.map((_, idx) => Number(((idx + 1) * 0.005).toFixed(4)));
  const rDrop8 = filterAllRestSystems(eightSysTokens, {
    entropies: eightSysEnts,
    expectedSysCount: 7.01,
  });
  assert.equal(rDrop8.droppedSystems, 1);
  assert.deepEqual(rDrop8.tokens, sevenSysTokens);
  assert.equal(rDrop8.entropies.length, rDrop8.tokens.length);

  // Also when System 0 is plain all-rest (no bar-double) AND an 8th trailing all-rest system exists:
  // backward scan drops only the trailing 8th system and stops once remaining === round(7.01) = 7.
  const eightSysSimpleTokens = [...sevenSysSimpleTokens, '<sys>', ...hallucinatedTail];
  const rDrop8Simple = filterAllRestSystems(eightSysSimpleTokens, { expectedSysCount: 7.01 });
  assert.equal(rDrop8Simple.droppedSystems, 1);
  assert.deepEqual(rDrop8Simple.tokens, sevenSysSimpleTokens);

  // Case 3: expectedSysCount === null never drops ONLY system on page or bar-double/bar-final all-rest systems
  assert.equal(filterAllRestSystems(sysRestSimple).droppedSystems, 0, 'must never drop the only system on page');
  const twoSysWithBarDouble = [...sysRestDouble, '<sys>', ...makeMusicSys('C')];
  assert.equal(filterAllRestSystems(twoSysWithBarDouble).droppedSystems, 0, 'must preserve bar-double all-rest system when expectedSysCount=null');
});
