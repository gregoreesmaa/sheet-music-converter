import { describe, it, expect } from 'vitest';
import {
  stitchBandBekernStreams,
  partitionSystemsByGutter,
  planTwoModeBands,
  slicePrevStateForBand,
  stitchModeABands,
  stitchModeBBands,
} from '../../band_tiler.js';

describe('stitchBandBekernStreams', () => {
  it('returns empty array for null/undefined/empty input', () => {
    expect(stitchBandBekernStreams(null as unknown as string[])).toEqual([]);
    expect(stitchBandBekernStreams([])).toEqual([]);
  });

  it('returns empty string or array when bands contain only special drop tokens', () => {
    expect(stitchBandBekernStreams(['<bos> <pad> <eos>', '   '])).toBe('');
    expect(stitchBandBekernStreams([['<bos>', '<pad>', '<eos>']])).toEqual([]);
  });

  it('preserves header variants and handles header-only / embedded metadata bands', () => {
    // Closed <score_meta> + <schema:*> + consecutive <sys> + embedded <schema>/<score_meta>
    const b0 = '<bos> <schema:full> <score_meta> title Foo </score_meta> <sys> <sys> quarter C 4 bar <eos> trailing_ignored';
    const b1 = '<schema:full> <score_meta> title Bar </score_meta>'; // header-only, no systems
    const b2 = '<schema:full> <sys> <schema:ignored> <score_meta> mid </score_meta> half D 4 bar';
    const res = stitchBandBekernStreams([b0, b1, b2]);
    expect(res).toBe(
      '<schema:full> <score_meta> title Foo </score_meta> quarter C 4 bar <sys> half D 4 bar'
    );

    // Unclosed <score_meta> inside body
    const resBodyUnclosed = stitchBandBekernStreams([
      '<schema:full> quarter C 4 bar',
      '<score_meta> body_unclosed',
    ]);
    expect(resBodyUnclosed).toBe('<schema:full> quarter C 4 bar');

    // Unclosed <score_meta> in header without any <sys>
    const resMetaOnly = stitchBandBekernStreams(['<score_meta> orphan_key']);
    expect(resMetaOnly).toBe('<score_meta> orphan_key');

    // Unclosed <score_meta> in header followed by <sys>
    const resMetaThenSys = stitchBandBekernStreams(['<score_meta> title Baz <sys> quarter E 4 bar']);
    expect(resMetaThenSys).toBe('<score_meta> title Baz quarter E 4 bar');
  });

  it('handles array-of-tokens inputs and k=1 overlap replacement vs retention', () => {
    const sys1 = ['clef-G-2', 'quarter', 'C', '4', 'bar'];
    const sys2Short = ['clef-G-2', 'quarter', 'D', '4', 'bar'];
    const sys2Long = ['clef-G-2', 'quarter', 'D', '4', 'quarter', 'E', '4', 'bar'];
    const sys3 = ['clef-G-2', 'whole', 'F', '4', 'bar'];

    // Longer replacement
    const resLonger = stitchBandBekernStreams([
      ['<bos>', '<schema:full>', ...sys1, '<sys>', ...sys2Short, '<eos>'],
      ['<bos>', '<schema:full>', ...sys2Long, '<sys>', ...sys3, '<eos>'],
    ]);
    expect(Array.isArray(resLonger)).toBe(true);
    expect(resLonger).toEqual(['<schema:full>', ...sys1, '<sys>', ...sys2Long, '<sys>', ...sys3]);

    // Shorter candidate does not overwrite longer existing system
    const resShorter = stitchBandBekernStreams([
      ['<schema:full>', ...sys1, '<sys>', ...sys2Long],
      ['<schema:full>', ...sys2Short, '<sys>', ...sys3],
    ]);
    expect(resShorter).toEqual(['<schema:full>', ...sys1, '<sys>', ...sys2Long, '<sys>', ...sys3]);
  });

  it('handles k>=2 multi-system overlap midpoint handoff and disjoint k=0 concatenation', () => {
    const s1 = ['quarter', 'C', '4', 'quarter', 'D', '4', 'bar'];
    const s2 = ['quarter', 'E', '4', 'quarter', 'F', '4', 'bar'];
    const s3 = ['quarter', 'G', '4', 'quarter', 'A', '4', 'bar'];
    const s4 = ['quarter', 'B', '4', 'quarter', 'C', '5', 'bar'];
    const s5 = ['whole', 'D', '5', 'bar'];

    // k = 3 overlap -> keepFromPrev = 1, dropFromPrev = 2
    const resK3 = stitchBandBekernStreams([
      [...s1, '<sys>', ...s2, '<sys>', ...s3, '<sys>', ...s4].join(' '),
      [...s2, '<sys>', ...s3, '<sys>', ...s4, '<sys>', ...s5].join(' '),
    ]);
    expect(resK3).toBe([...s1, '<sys>', ...s2, '<sys>', ...s3, '<sys>', ...s4, '<sys>', ...s5].join(' '));

    // Disjoint k = 0 concatenation
    const resDisjoint = stitchBandBekernStreams([
      'quarter C 4 bar',
      'whole G 5 bar-light-heavy',
    ]);
    expect(resDisjoint).toBe('quarter C 4 bar <sys> whole G 5 bar-light-heavy');
  });

  it('triggers k=1 partialSubsequenceMatch when >= 4 tokens match at >= 0.85 containment, and skips < 4', () => {
    const longSys = [
      'clef-G-2', 'key0', 'time-4-4',
      'quarter', 'C', '4', 'quarter', 'D', '4', 'quarter', 'E', '4', 'quarter', 'F', '4', 'bar',
      'whole', 'G', '4', 'bar',
    ];
    const partialMatch = ['quarter', 'C', '4', 'quarter', 'D', '4', 'quarter', 'E', '4', 'quarter', 'F', '4', 'bar'];
    const resContain = stitchBandBekernStreams([
      longSys.join(' '),
      [...partialMatch, '<sys>', 'whole', 'A', '4', 'bar'].join(' '),
    ]) as string;
    expect(resContain.split('<sys>').length).toBe(2);

    // Too short (< 4 tokens) does not trigger partialSubsequenceMatch
    const resShort = stitchBandBekernStreams([
      longSys.join(' '),
      'C 4 bar <sys> whole A 4 bar',
    ]) as string;
    expect(resShort.split('<sys>').length).toBe(3);
  });

  it('uses measure-less LCS fallback and approxMultisetOverlap on very large systems', () => {
    // Measure-less systems (no barlines)
    const noBarA = 'quarter C 4 quarter D 4 quarter E 4';
    const noBarB = 'quarter C 4 quarter D 4 quarter E 4';
    expect(stitchBandBekernStreams([noBarA, noBarB])).toBe(noBarA);

    // Systems > 501 tokens each (a.length * b.length > 250000) to hit approxMultisetOverlap
    const bigA = Array.from({ length: 510 }, (_, i) => `tok${i % 50}`);
    const bigB = Array.from({ length: 510 }, (_, i) => `tok${i % 50}`);
    const resBig = stitchBandBekernStreams([bigA, bigB]);
    expect(resBig.includes('<sys>')).toBe(false);
  });
});

describe('partitionSystemsByGutter', () => {
  it('returns empty array on degenerate imgH or empty/out-of-bounds staffCenters', () => {
    expect(partitionSystemsByGutter(0, [100], 10)).toEqual([]);
    expect(partitionSystemsByGutter(1000, [], 10)).toEqual([]);
    expect(partitionSystemsByGutter(1000, [-5, 1000, 1200], 10)).toEqual([]);
  });

  it('handles single staff center and top/bottom margin clamping branches', () => {
    // Close to top and bottom -> clamps y0=0, y1=imgH
    const regTight = partitionSystemsByGutter(180, [50], 12);
    expect(regTight).toEqual([
      { sysIdx: 0, staffStart: 0, staffEnd: 1, y0: 0, y1: 180, mode: 'mode_b' },
    ]);

    // Far from top and bottom -> pads around center
    const regWide = partitionSystemsByGutter(1000, [500], 10);
    expect(regWide[0].y0).toBeGreaterThan(0);
    expect(regWide[0].y1).toBeLessThan(1000);
    expect(regWide[0].mode).toBe('mode_b');
  });

  it('respects leftBarlineInk true/false/null overrides and classifies mode_a vs mode_b', () => {
    // Unsorted centers, explicit left_barline_ink snake_case alias:
    // centers = [100, 200, 450, 550, 900], sp=10
    // pitch[0]=100 (ink=false -> split), pitch[1]=250 (ink=null, >1.65*100 -> split),
    // pitch[2]=100 (ink=false -> split), pitch[3]=350 (ink=true -> kept together!)
    const regions = partitionSystemsByGutter(1200, [900, 200, 100, 550, 450], 10, {
      maxBandH: 400,
      left_barline_ink: [false, null, false, true],
    });
    expect(regions.length).toBe(4);
    expect(regions[0]).toMatchObject({ sysIdx: 0, staffStart: 0, staffEnd: 1, mode: 'mode_b' });
    expect(regions[1]).toMatchObject({ sysIdx: 1, staffStart: 1, staffEnd: 2, mode: 'mode_b' });
    expect(regions[2]).toMatchObject({ sysIdx: 2, staffStart: 2, staffEnd: 3, mode: 'mode_b' });
    // System 3 covers [550, 900] -> span > 400 -> mode_a
    expect(regions[3]).toMatchObject({ sysIdx: 3, staffStart: 3, staffEnd: 5, mode: 'mode_a' });
  });
});

describe('planTwoModeBands', () => {
  it('returns empty bands when imgH <= 0 and single band when imgH <= maxBandH or no systems', () => {
    const emptyPlan = planTwoModeBands({ height: 0, width: 1000 }, [100], 10);
    expect(emptyPlan.bands).toEqual([]);
    expect(emptyPlan.systems).toEqual([]);

    const singleWithSys = planTwoModeBands({ img_h: 1000, img_w: 800 }, [200, 600], 10, { maxBandH: 1280 });
    expect(singleWithSys.bands).toHaveLength(1);
    expect(singleWithSys.bands[0]).toMatchObject({
      bandIdx: 0,
      y0: 0,
      y1: 1000,
      mode: 'single',
      staffStart: 0,
      staffEnd: 2,
      isLast: true,
      y0Norm: 0,
      y1Norm: 1,
    });

    const singleNoSys = planTwoModeBands({ height: 1000, width: 800 }, [], 10, { maxBandH: 1280 });
    expect(singleNoSys.bands).toHaveLength(1);
    expect(singleNoSys.bands[0].sysIndices).toEqual([]);
    expect(singleNoSys.bands[0].staffStart).toBe(0);
    expect(singleNoSys.bands[0].staffEnd).toBe(0);
  });

  it('plans Mode-A vertical staff-group slices for 20+ staff systems including tight maxBandH clamp', () => {
    const centers24 = Array.from({ length: 24 }, (_, i) => 120 + i * 110);
    const plan = planTwoModeBands(
      { height: 2800, width: 2000, left_barline_ink: Array(23).fill(true) },
      centers24,
      10,
      { maxBandH: 700, stavesPerBand: 8, overlapStaves: 2 }
    );
    expect(plan.systems).toHaveLength(1);
    expect(plan.systems[0].mode).toBe('mode_a');
    expect(plan.bands.length).toBeGreaterThanOrEqual(4);
    expect(plan.bands[0].staffStart).toBe(0);
    expect(plan.bands[plan.bands.length - 1].staffEnd).toBe(24);
    expect(plan.bands[plan.bands.length - 1].isLast).toBe(true);
    for (const b of plan.bands) {
      expect(b.mode).toBe('mode_a');
      expect(Number(b.y1) - Number(b.y0)).toBeLessThanOrEqual(700);
    }

    // Extreme tight maxBandH where even 1 staff + pad exceeds maxBandH -> triggers y1 clamp
    const tightPlan = planTwoModeBands(
      { height: 1000, width: 800, leftBarlineInk: [true, true] },
      [200, 500, 800],
      10,
      { maxBandH: 150, stavesPerBand: 3, overlapStaves: 1 }
    );
    expect(tightPlan.bands.every((b) => Number(b.y1) - Number(b.y0) <= 150)).toBe(true);
  });

  it('plans Mode-B multi-system packing and handles mixed Mode-A + Mode-B pages', () => {
    // Mixed: giant system 0 (staves 0..9, pitch 110, ink=true) + system 1 (staff 10 at 1500) + system 2 (staff 11 at 1900)
    const centers = [
      ...Array.from({ length: 10 }, (_, i) => 80 + i * 100), // 80..980 -> spans > 900
      1400,
      1800,
      2200,
    ];
    const ink = [...Array(9).fill(true), false, false, false];
    const plan = planTwoModeBands(
      { height: 2400, width: 1800, leftBarlineInk: ink },
      centers,
      10,
      { maxBandH: 900, stavesPerBand: 6, overlapStaves: 1 }
    );
    const modes = plan.bands.map((b) => b.mode);
    expect(modes).toContain('mode_a');
    expect(modes).toContain('mode_b');

    // Mode-B single-system band (endR === rPos) when a mode_b system barely fits maxBandH alone
    const modeBSinglePlan = planTwoModeBands(
      { height: 2000, width: 1500, leftBarlineInk: [false, false] },
      [350, 1000, 1650],
      10,
      { maxBandH: 700 }
    );
    expect(modeBSinglePlan.bands.length).toBe(3);
    expect(modeBSinglePlan.bands.every((b) => b.mode === 'mode_b')).toBe(true);
  });
});

describe('slicePrevStateForBand', () => {
  it('returns empty string for empty input and handles wrapper variations', () => {
    expect(slicePrevStateForBand('', 0, 2)).toBe('');
    expect(slicePrevStateForBand([], 0, 2)).toBe('');

    const noWrap = ['clef-G-2', 'key0', 'time-4-4', '<staff>', 'clef-F-4', 'key0'];
    const sliced = slicePrevStateForBand(noWrap, 1, 2);
    expect(sliced).toBe('<prev_state> clef-F-4 key0 time-4-4 </prev_state>');
  });

  it('handles activeTime as string, array, compound auto-extract, existing time, and out-of-range fallback', () => {
    const ps = '<prev_state> clef-G-2 time-3-4 time-4-4 <staff> clef-F-4 <staff> clef-C-3 time-2-4 </prev_state>';
    // Auto-extract compound time (2 distinct time tokens)
    const sAuto = slicePrevStateForBand(ps, 1, 2, null);
    expect(sAuto).toBe('<prev_state> clef-F-4 time-3-4 time-4-4 </prev_state>');

    // Explicit array activeTime when sliced[0] already has time-*
    const sAlreadyHas = slicePrevStateForBand(ps, 2, 3, ['time-6-8'] as unknown as null);
    expect(sAlreadyHas).toBe('<prev_state> clef-C-3 time-2-4 </prev_state>');

    // Out-of-bounds slice falls back to last staff
    const sOob = slicePrevStateForBand(ps, 10, 12, 'time-6-8' as unknown as null);
    expect(sOob).toBe('<prev_state> clef-C-3 time-2-4 </prev_state>');

    // No time token anywhere
    const sNoTime = slicePrevStateForBand('<prev_state> clef-G-2 <staff> clef-F-4 </prev_state>', 1, 2);
    expect(sNoTime).toBe('<prev_state> clef-F-4 </prev_state>');
  });
});

describe('stitchModeABands', () => {
  it('returns empty string for empty input', () => {
    expect(stitchModeABands([])).toBe('');
    expect(stitchModeABands(null as unknown as [])).toBe('');
  });

  it('parses complex system headers, <transpose>, time signatures, bisected braces, and non-overlapping bands', () => {
    const b0 = {
      bekern: [
        '<schema:full>',
        '<score_meta>', 'composer', 'Bach', '</score_meta>',
        '<group>', 'brace', '<part>', '<part_name>', 'Pno', '</text_span>', '<staff-def>', 'lines-5', 'clef-G-2', 'key-2', 'time-C-cut', '<transpose>', '+0', '-2',
        '<group>', 'clef-F-4', 'key-2', 'time-3/4',
        'quarter', 'C', '4', 'dot', 'art-stacc', '<staff>', 'bar-rest', 'bar-double',
      ],
      staff_start: 0,
      staff_end: 2,
    };
    // Non-overlapping band (ov === 0, staff_start = 2) + bisected brace + unclosed part_name/staff-def without lines
    const b1 = {
      bekern: [
        '<schema:full>',
        '<part>', '<staff-def>', 'clef-C-3', 'key0', 'time-invalid',
        'whole', 'G', '3', 'bar-double',
      ],
      staff_start: 2,
      staff_end: 3,
      bisected_brace: true,
    };

    const out = stitchModeABands([b0, b1]);
    expect(out).toContain('<score_meta> composer Bach </score_meta>');
    expect(out).toContain('<part_name> Pno </text_span>');
    expect(out).toContain('<transpose> +0 -2');
    expect(out).toContain('bar-double');
    // Bisected brace on b1 dropped <part> before <staff-def> if prev had brace, wait: prevBlk on b0 is staff 1 (clef-F-4) without brace,
    // because b1.bisectedBrace is true, wait: `if ((p.bisectedBrace || prevHasBrace) && blk.includes("<part>") ...)`
    // Because b1.bisectedBrace is true, <part> on b1's first kept staff IS spliced out!
    const afterDef = out.split('clef-F-4 key-2 time-3/4 ')[1];
    expect(afterDef.startsWith('<staff-def> clef-C-3')).toBe(true);
  });

  it('handles unclosed <score_meta>, <part_name> fallback, and bisectedBrace triggered by prevHasBrace', () => {
    const b0 = {
      tokens: [
        '<schema:full>', '<score_meta>', 'unclosed',
      ],
      staffStart: 0,
      staffEnd: 0,
    };
    expect(stitchModeABands([b0])).toBe('<schema:full> <score_meta> unclosed');

    // Overlapping bisected brace detected via prevHasBrace without bisectedBrace flag
    // ov=2 (p0 has staves 0..3, p1 has staves 1..4) -> keepUpper=1 -> keepHi[0]=2, keepLo[1]=1
    // p0's staff 1 has <group> brace, so prevBlk in stitchedHeaders has brace -> strips <part> from p1's staff 2!
    const p0 = {
      tokens: [
        '<schema:full>',
        '<part>', '<staff-def>', 'lines-5', 'clef-G-2', 'key0', 'time-C',
        '<group>', 'brace', '<part>', '<staff-def>', 'lines-5', 'clef-F-4', 'key0', 'time-C',
        '<part>', '<staff-def>', 'lines-5', 'clef-C-3', 'key0', 'time-C',
        'whole', 'C', '4', '<staff>', 'whole', 'C', '3', '<staff>', 'whole', 'G', '3', 'bar',
      ],
      staffStart: 0,
      staffEnd: 3,
    };
    const p1 = {
      tokens: [
        '<schema:full>',
        '<part>', '<staff-def>', 'lines-5', 'clef-F-4', 'key0', 'time-C',
        '<part>', '<staff-def>', 'lines-5', 'clef-C-3', 'key0', 'time-C',
        '<part>', '<staff-def>', 'lines-5', 'clef-F-4', 'key0', 'time-C',
        'whole', 'C', '3', '<staff>', 'whole', 'G', '3', '<staff>', 'whole', 'E', '3', 'bar',
      ],
      staffStart: 1,
      staffEnd: 4,
    };
    const stitched = stitchModeABands([p0, p1]);
    expect(stitched).toContain('clef-F-4 key0 time-C <staff-def> lines-5 clef-C-3');
  });

  it('exercises DP 2->1 split (notes, chords, grace, unpitched, rests, voice switches, multirest), 1->2 merge, and 1->0 deletion', () => {
    // Part A: 2->1 split + 1->0 deletion
    const b0 = {
      tokens: (
        '<schema:full> ' +
        '<part> <staff-def> lines-5 clef-G-2 key0 time-4-4 ' +
        '<part> <staff-def> lines-5 clef-F-4 key0 time-4-4 ' +
        'whole C 4 <staff> whole A 3 bar ' +
        'whole E 4 <staff> whole C 3 bar ' +
        'whole F 4 <staff> whole D 3 bar ' +
        'whole G 4 <staff> whole E 3 bar'
      ).split(/\s+/),
      caXyStats: Array(60).fill([0.2, 0.5, 0.01, 0.01]),
      staffStart: 0,
      staffEnd: 2,
    };

    const b1Toks = (
      '<schema:full> ' +
      '<part> <staff-def> lines-5 clef-F-4 key0 time-4-4 ' +
      '<part> <staff-def> lines-5 clef-C-3 key0 time-4-4 ' +
      '<part> <staff-def> lines-5 clef-F-4 key0 time-4-4 ' +
      // m0 (1->1)
      'whole A 3 <staff> whole A 3 <staff> whole A 2 bar ' +
      // misses b0's m1 (1->0 deletion)
      // m1 covers b0's m2 + m3 (2->1 split at beat 4.0):
      'whole D 3 whole E 3 ' +
      '<staff> ' +
      'voice-1 <transpose> 0 0 <multirest> 2 dyn-f quarter C 4 dot xstaff-up rest half dyn-p grace chord unpitched eighth D 4 whole E 4 tie-start fing-1 quarter F 4 dyn-pp ' +
      '<staff> ' +
      'dyn-mf'
    ).split(/\s+/);

    const b1 = {
      tokens: b1Toks,
      caXyStats: b1Toks.map(() => [0.5, 0.5, 0.01, 0.01]),
      staffStart: 1,
      staffEnd: 4,
    };

    const out = stitchModeABands([b0, b1]);
    expect(out).toContain('tie-start');
    expect(out).toContain('tie-stop');
    expect(out).toContain('bar-rest');
    expect(out).toContain('dyn-mf');
    expect(out).toContain('dyn-pp');

    // Part B: explicit 1->2 merge (b0 has 1 measure, b1 has 2 measures)
    const m0 = {
      tokens: (
        '<schema:full> ' +
        '<part> <staff-def> lines-5 clef-G-2 key0 time-4-4 ' +
        '<part> <staff-def> lines-5 clef-F-4 key0 time-4-4 ' +
        'whole D 4 <staff> quarter A 3 quarter B 3 bar'
      ).split(/\s+/),
      staffStart: 0,
      staffEnd: 2,
    };
    const m1 = {
      tokens: (
        '<schema:full> ' +
        '<part> <staff-def> lines-5 clef-F-4 key0 time-4-4 ' +
        '<part> <staff-def> lines-5 clef-C-3 key0 time-4-4 ' +
        'quarter A 3 <staff> quarter C 4 bar ' +
        'quarter B 3 <staff> quarter D 4 bar'
      ).split(/\s+/),
      staffStart: 1,
      staffEnd: 3,
    };
    const outMerge = stitchModeABands([m0, m1]);
    expect(outMerge).toContain('quarter C 4 quarter D 4');

    // Part C: explicit 1->0 deletion (m0 matches 1.0; m1 is very long so 1->1 + del (0.50) beats 2->1 merge (<0.40))
    const longNoise = Array.from({ length: 12 }, () => '16th E 5').join(' ');
    const d0 = {
      tokens: (
        '<schema:full> ' +
        '<part> <staff-def> lines-5 clef-G-2 key0 time-4-4 ' +
        '<part> <staff-def> lines-5 clef-F-4 key0 time-4-4 ' +
        `whole C 4 <staff> whole A 3 bar ` +
        `whole D 4 <staff> ${longNoise} bar`
      ).split(/\s+/),
      staffStart: 0,
      staffEnd: 2,
    };
    const d1 = {
      tokens: (
        '<schema:full> ' +
        '<part> <staff-def> lines-5 clef-F-4 key0 time-4-4 ' +
        '<part> <staff-def> lines-5 clef-C-3 key0 time-4-4 ' +
        'whole A 3 <staff> whole E 3 bar'
      ).split(/\s+/),
      staffStart: 1,
      staffEnd: 3,
    };
    const outDel = stitchModeABands([d0, d1]);
    expect(outDel).toContain('bar-rest bar');
  });

  it('exercises splitStaffMeasureAtBeat rest splitting, note-only after split, and L3 span dedup/pruning/remapping', () => {
    const b0Toks = (
      '<schema:full> ' +
      '<part> <staff-def> lines-5 clef-G-2 key0 time-4-4 ' +
      '<part> <staff-def> lines-5 clef-F-4 key0 time-4-4 ' +
      // m0
      'whole C 4 <staff> whole A 3 bar ' +
      // m1
      'whole D 4 <staff> whole B 3 bar ' +
      // L3 spans on b0:
      '<tempo> Allegro @0 </text_span> ' +
      '<reh> A @0 </text_span> ' +
      '<tempo> Rit @2 </text_span> ' +
      '<tempo> GlobalMark </text_span> ' +
      '<sys_lyr> v=2 Hello @0 </text_span> ' +
      '<sys_lyr> NoVerse @0 </text_span> ' +
      '<harm> @0 Cmaj7 </text_span> ' +
      '<dir> espressivo </text_span>'
    ).split(/\s+/);
    const b0 = {
      tokens: b0Toks,
      caXyStats: b0Toks.map((t) => [t === 'Allegro' || t === 'A' || t === 'whole' ? 0.15 : 0.45, 0.5, 0.01, 0.01]),
      staffStart: 0,
      staffEnd: 2,
    };

    const b1Toks = (
      '<schema:full> ' +
      '<part> <staff-def> lines-5 clef-F-4 key0 time-4-4 ' +
      '<part> <staff-def> lines-5 clef-C-3 key0 time-4-4 ' +
      'whole A 3 whole B 3 ' +
      '<staff> ' +
      'rest half rest half dot rest quarter quarter F 4 whole G 4 bar ' +
      '<tempo> Allegro @0 </text_span> ' +
      '<sys_lyr> v=1 Ghost @0 </text_span> ' +
      '<sys_lyr> v=1 Kept @2 </text_span> ' +
      '<sys_lyr> v=1 NoAnc </text_span> ' +
      '<harm> G7 @2 </text_span> ' +
      '<harm> G7 @2 </text_span> ' +
      '<fb> 6 4'
    ).split(/\s+/);

    const b1 = {
      tokens: b1Toks,
      caXyStats: b1Toks.map((t) => [t === 'Allegro' || t === 'whole' ? 0.15 : 0.45, 0.5, 0.01, 0.01]),
      staffStart: 1,
      staffEnd: 3,
    };

    const out = stitchModeABands([b0, b1], { sysStartMeasure: 5 });
    expect(out.split('Allegro').length - 1).toBe(1);
    expect(out).toContain('<tempo> Allegro </text_span>');
    expect(out).toContain('<tempo> GlobalMark </text_span>');
    expect(out).toContain('<tempo> Rit @');
    expect(out).toContain('<reh> A </text_span>');
    expect(out).not.toContain('Ghost');
    expect(out).toContain('Kept @');
    expect(out).toContain('<sys_lyr> v=1');
    expect(out).toContain('<sys_lyr> v=2');
    expect(out).toContain('<harm> Cmaj7 @');
    expect(out).toContain('<dir> espressivo </text_span>');
    expect(out).toContain('<fb> 6 4 </text_span>');

    // Fallback L3 without caXyStats: beat-0 tempo without caXy + unmapped anchor @99
    const noXy = stitchModeABands([
      {
        tokens: '<schema:full> <part> <staff-def> lines-5 clef-G-2 key0 time-4-4 whole C 4 bar <tempo> Adagio @0 </text_span> <tempo> Orphan @99 </text_span>'.split(/\s+/),
        staffStart: 0,
        staffEnd: 1,
      },
    ]);
    expect(noXy).toContain('<tempo> Adagio </text_span>');
    expect(noXy).toContain('<tempo> Orphan </text_span>');
  });
});

describe('stitchModeBBands', () => {
  it('returns empty string for empty input and delegates string/array inputs', () => {
    expect(stitchModeBBands([])).toBe('');
    expect(stitchModeBBands(null as unknown as [])).toBe('');
    expect(stitchModeBBands(['quarter C 4 bar', 'quarter C 4 bar'])).toBe('quarter C 4 bar');
    expect(stitchModeBBands([['quarter', 'C', '4', 'bar']])).toBe('quarter C 4 bar');
  });

  it('uses explicit sysYRanges / sys_y_ranges and handles kGeom=0, Y-interval mismatch, and k>=2 handoff', () => {
    const s1 = 'clef-G-2 quarter C 4 quarter D 4 bar'.split(/\s+/);
    const s2 = 'clef-G-2 quarter E 4 quarter F 4 bar'.split(/\s+/);
    const s3 = 'clef-G-2 quarter G 4 quarter A 4 bar'.split(/\s+/);
    const s4 = 'clef-G-2 quarter B 4 quarter C 5 bar'.split(/\s+/);

    // kGeom === 0 (non-overlapping Y ranges inside overlap window) -> keeps both even if identical tokens!
    const resKGeom0 = stitchModeBBands([
      {
        bekern: ['<schema:full>', ...s1, '<sys>', ...s2],
        y0: 0,
        y1: 1000,
        sys_y_ranges: [[100, 300], [500, 700]],
      },
      {
        bekern: ['<schema:full>', ...s2, '<sys>', ...s3],
        y0: 900,
        y1: 2000,
        sys_y_ranges: [[1100, 1300], [1500, 1700]],
      },
    ]);
    expect(resKGeom0.split('<sys>').length).toBe(4);

    // kGeom > 0 with Y-interval mismatch -> ok=false -> k=0
    const resYMismatch = stitchModeBBands([
      {
        tokens: ['<schema:full>', ...s1, '<sys>', ...s2],
        y0: 0,
        y1: 1000,
        sysYRanges: [[100, 200], [800, 950]],
      },
      {
        tokens: ['<schema:full>', ...s2, '<sys>', ...s3],
        y0: 800,
        y1: 2000,
        // Overlaps ovWin=[800,1000] ONLY via y=990, far outside tol from [800,950]? Wait tol=20, so make ya=[800,820], yb=[960,990]
        sysYRanges: [[960, 990], [1400, 1600]],
      },
    ]);
    // wait: [800,950] vs [960,990] is within tol=20, let's verify kGeom=1 with [800,820] vs [960,990]
    expect(resYMismatch.split('<sys>').length).toBeGreaterThanOrEqual(3);

    const resYMismatchStrict = stitchModeBBands([
      {
        tokens: ['<schema:full>', ...s1, '<sys>', ...s2],
        y0: 0,
        y1: 1000,
        sysYRanges: [[100, 200], [800, 820]],
      },
      {
        tokens: ['<schema:full>', ...s2, '<sys>', ...s3],
        y0: 800,
        y1: 2000,
        sysYRanges: [[970, 990], [1400, 1600]],
      },
    ]);
    expect(resYMismatchStrict.split('<sys>').length).toBe(4);

    // k >= 2 handoff with sysYRanges and caXyStats + <score_meta>
    const resK2 = stitchModeBBands([
      {
        tokens: ['<schema:full>', '<score_meta>', 't', '</score_meta>', ...s1, '<sys>', ...s2, '<sys>', ...s3],
        y0: 0,
        y1: 1200,
        sysYRanges: [[100, 300], [500, 700], [900, 1100]],
      },
      {
        tokens: ['<schema:full>', ...s2, '<sys>', ...s3, '<sys>', ...s4],
        y0: 450,
        y1: 1800,
        sysYRanges: [[510, 690], [910, 1090], [1300, 1500]],
      },
    ]);
    expect(resK2.split('<sys>').length).toBe(4);
    expect(resK2).toContain('<score_meta> t </score_meta>');
  });

  it('handles k=1 replacement/retention, missing caXy fallback, empty/header-only bands, and unclosed <score_meta>', () => {
    const s1 = 'clef-G-2 quarter C 4 bar'.split(/\s+/);
    const s1Long = 'clef-G-2 quarter C 4 quarter D 4 bar'.split(/\s+/);
    const s2 = 'clef-G-2 half E 4 bar'.split(/\s+/);

    // No geometry / no caXyStats -> fallback to findSystemOverlap, k=1 shorter vs longer
    const resFallback = stitchModeBBands([
      { tokens: ['<schema:full>', '<score_meta>', 'unclosed'] }, // header-only -> skipped systems
      { tokens: [] }, // empty -> skipped
      { tokens: ['<schema:full>', ...s1], y0: 0, y1: 0 },
      { tokens: ['<schema:full>', ...s1Long, '<sys>', ...s2], y0: 0, y1: 0 },
    ]);
    expect(resFallback).toContain('quarter D 4');
    expect(resFallback.split('<sys>').length).toBe(2);

    // Geometry present, caXyStats absent -> hasYStats=false -> findSystemOverlap fallback
    const resNoYStats = stitchModeBBands([
      { tokens: ['<schema:full>', ...s1Long], y0: 0, y1: 1000 },
      { tokens: ['<schema:full>', ...s1, '<sys>', ...s2], y0: 500, y1: 1500 },
    ]);
    expect(resNoYStats).toContain('quarter D 4');
    expect(resNoYStats.split('<sys>').length).toBe(2);

    // caXyStats with <score_meta> closed & page_h scaling
    const toksA = ['<schema:full>', '<score_meta>', 'x', '</score_meta>', ...s1];
    const toksB = ['<schema:full>', ...s1, '<sys>', ...s2];
    const resCaXy = stitchModeBBands([
      { tokens: toksA, y0: 0, y1: 1000, page_h: 2000, ca_xy_stats: toksA.map(() => [0.5, 0.25, 0.01, 0.01]) },
      { tokens: toksB, y0: 400, y1: 1500, page_h: 2000, ca_xy_stats: toksB.map(() => [0.5, 0.26, 0.01, 0.01]) },
    ]);
    expect(resCaXy.split('<sys>').length).toBe(2);

    // All empty systems returns ""
    expect(stitchModeBBands([{ tokens: ['<pad>', '<eos>'] }])).toBe('');
  });
});
