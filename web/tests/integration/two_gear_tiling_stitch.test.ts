import { describe, it, expect, vi, afterEach } from 'vitest';

import {
  estimateStaffSpacePx,
  computeEffectiveSp,
  planTwoGearBands,
  runTwoGearDecode,
} from '../../two_gear.js';
import {
  partitionSystemsByGutter,
  planTwoModeBands,
  stitchModeABands,
  stitchModeBBands,
  stitchBandBekernStreams,
} from '../../band_tiler.js';
import {
  BarAnchorMonitor,
  runBarKvRewind,
} from '../../bar_kv_rewind.js';
import {
  computeTokenEntropy,
  aggregateMeasureConfidence,
  formatConfidenceSummary,
} from '../../confidence_overlay.js';
import { splitAndStitchPacketPages } from '../../packet_splitter.js';

/**
 * Draws a synthetic multi-staff RGBA page with crisp 5-line staves spaced by `spPx`.
 */
function makeMultiStaffRgba(
  width: number,
  height: number,
  staffTops: number[],
  spPx: number,
): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(width * height * 4);
  rgba.fill(245);
  for (let i = 3; i < rgba.length; i += 4) rgba[i] = 255;

  const x0 = Math.floor(width * 0.08);
  const x1 = Math.ceil(width * 0.92);
  for (const top of staffTops) {
    for (let line = 0; line < 5; line++) {
      const y = Math.round(top + line * spPx);
      if (y < 0 || y >= height) continue;
      for (let x = x0; x < x1; x++) {
        const p = (y * width + x) * 4;
        rgba[p] = 15;
        rgba[p + 1] = 15;
        rgba[p + 2] = 15;
      }
    }
  }
  return rgba;
}

function countStavesInStream(stream: string): number {
  const toks = stream.trim().split(/\s+/).filter(Boolean);
  let count = 0;
  for (const t of toks) {
    if (['bar', 'bar-double', 'bar-light-heavy', 'bar-repeat-right', '<staff>'].includes(t)) {
      break;
    }
    if (t.startsWith('clef-')) count += 1;
  }
  return count;
}

function makeUnitVec(seed: number, dim = 32): Float32Array {
  let s = seed >>> 0;
  const arr = new Float32Array(dim);
  let normSq = 0;
  for (let i = 0; i < dim; i++) {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    arr[i] = (s / 4294967296) * 2 - 1;
    normSq += arr[i] * arr[i];
  }
  const norm = Math.sqrt(normSq) + 1e-8;
  for (let i = 0; i < dim; i++) arr[i] /= norm;
  return arr;
}

function perturbUnitVec(base: Float32Array, noise = 0.08, seed = 42): Float32Array {
  const n = makeUnitVec(seed, base.length);
  const out = new Float32Array(base.length);
  let normSq = 0;
  for (let i = 0; i < base.length; i++) {
    out[i] = base[i] + noise * n[i];
    normSq += out[i] * out[i];
  }
  const norm = Math.sqrt(normSq) + 1e-8;
  for (let i = 0; i < base.length; i++) out[i] /= norm;
  return out;
}

describe('Two-Gear Adaptive Tiling, Band Stitching, KV Rewind, Confidence & Packet Splitting', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('triggers Gear-2 band planning & decode when effective_sp < 10px on a 24-staff orchestral page', async () => {
    const width = 512;
    const height = 3200;
    const trueSp = 12;
    const staffTops = Array.from({ length: 24 }, (_, i) => 120 + i * 125);
    const rgba = makeMultiStaffRgba(width, height, staffTops, trueSp);

    // 1. Estimate staff-space px & check Gear-2 trigger
    const est = estimateStaffSpacePx(rgba, width, height);
    expect(est.confidence).toBeGreaterThan(0.25);
    expect(Math.abs(est.staffSpacePx - trueSp)).toBeLessThanOrEqual(2.5);

    const eff = computeEffectiveSp(height, 1408, est.staffSpacePx, {
      minEffectiveSp: 10.0,
      estStaves: est.detectedStavesEst,
    });
    expect(eff.effectiveSp).toBeLessThan(10.0);
    expect(eff.needsGear2).toBe(true);

    // 2. Plan Two-Gear bands and verify EVERY band meets effective_sp >= 10.0 px
    const sysYNorms = [[0.03, 0.97]]; // single giant 24-staff system -> Mode-A slicing
    const planned = planTwoGearBands(width, height, est.staffSpacePx, sysYNorms, {
      maxBandW: 1024,
      maxBandH: 1024,
      minEffectiveSp: 10.0,
    });
    expect(planned.length).toBeGreaterThanOrEqual(3);
    expect(planned.every((b) => b.mode === 'mode_a')).toBe(true);
    expect(planned.every((b) => b.effectiveSp >= 9.95)).toBe(true);

    // 3. Run full Two-Gear decode and stitch overlapping band tokens
    const bandDecodeSpy = vi.fn(async (_bandImg: unknown, meta: { bandIdx: number; scaleId: number }) => {
      expect(meta.scaleId).toBe(1);
      return {
        tokens: [
          'clef-G-2', 'key+0', 'time-4-4',
          'quarter', 'C', '4', 'quarter', 'D', '4', 'quarter', 'E', '4', 'quarter', 'F', '4', 'bar',
        ],
      };
    });

    const decoded = await runTwoGearDecode(
      { rgba, width, height },
      { staffSpacePx: est.staffSpacePx, sysYNorms, maxBandW: 1024, maxBandH: 1024 },
      bandDecodeSpy,
    );
    expect(decoded.stats.gear).toBe(2);
    expect(decoded.stats.needsGear2).toBe(true);
    expect(bandDecodeSpy).toHaveBeenCalledTimes(planned.length);
    expect(decoded.tokens.length).toBeGreaterThan(0);
  });

  it('partitions and stitches both Mode-A (20+ staff conductor) and Mode-B (multi-system) bands', () => {
    // --- Mode-A: 20-staff giant system ---
    const centers20 = Array.from({ length: 20 }, (_, i) => 120 + i * 130);
    const regionsA = partitionSystemsByGutter(2800, centers20, 10.0, {
      maxBandH: 1280,
      leftBarlineInk: Array(19).fill(true),
    });
    expect(regionsA.length).toBe(1);
    expect(regionsA[0].mode).toBe('mode_a');

    const planA = planTwoModeBands(
      { width: 1600, height: 2800, leftBarlineInk: Array(19).fill(true) },
      centers20,
      10.0,
      { maxBandH: 1280, stavesPerBand: 8, overlapStaves: 2 },
    );
    expect(planA.bands.length).toBeGreaterThanOrEqual(3);
    expect(planA.bands[0].staffStart).toBe(0);
    expect(planA.bands[planA.bands.length - 1].staffEnd).toBe(20);

    const makeModeABand = (staffStart: number, staffEnd: number, bisectedBrace = false) => {
      const nSt = staffEnd - staffStart;
      const toks: string[] = ['<schema:full>'];
      for (let sLoc = 0; sLoc < nSt; sLoc++) {
        const sGlob = staffStart + sLoc;
        if (sGlob === 6) {
          toks.push('<group>', 'brace', '<part>', '<staff-def>', 'lines-5', 'clef-G-2', 'key0', 'time-4-4');
        } else if (sGlob === 7 && bisectedBrace) {
          toks.push('<part>', '<staff-def>', 'lines-5', 'clef-F-4', 'key0', 'time-4-4');
        } else {
          toks.push('<part>', '<staff-def>', 'lines-5', 'clef-G-2', 'key0', 'time-4-4');
        }
      }
      const caXy: [number, number, number, number][] = toks.map(() => [0.05, 0.5, 0.01, 0.01]);
      for (let sLoc = 0; sLoc < nSt; sLoc++) {
        if (sLoc > 0) {
          toks.push('<staff>');
          caXy.push([0.3, 0.5, 0.01, 0.01]);
        }
        toks.push('whole', (staffStart + sLoc) % 2 === 0 ? 'C' : 'G', '4');
        for (let k = 0; k < 3; k++) caXy.push([0.3, 0.5, 0.01, 0.01]);
      }
      toks.push('bar');
      caXy.push([0.7, 0.5, 0.01, 0.01]);
      return { tokens: toks, caXyStats: caXy, staffStart, staffEnd, bisectedBrace };
    };

    const stitchedA = stitchModeABands([
      makeModeABand(0, 8, false),
      makeModeABand(6, 14, true),
      makeModeABand(12, 20, false),
    ]);
    expect(countStavesInStream(stitchedA)).toBe(20);

    // --- Mode-B: 4 distinct systems on tall page ---
    const centers4 = [220, 920, 1620, 2320];
    const planB = planTwoModeBands(
      { width: 1600, height: 2700, leftBarlineInk: [false, false, false] },
      centers4,
      12.0,
      { maxBandH: 1500 },
    );
    expect(planB.systems.length).toBe(4);
    expect(planB.bands.every((b) => b.mode === 'mode_b')).toBe(true);

    const sysTok = (pitch: string) =>
      `<part> <staff-def> lines-5 clef-G-2 key0 time-4-4 whole ${pitch} 4 bar`;
    const stitchedB = stitchModeBBands([
      {
        tokens: `<schema:full> ${sysTok('C')} <sys> ${sysTok('D')}`,
        y0: 0,
        y1: 1300,
        sysYRanges: [[100, 350], [800, 1050]],
      },
      {
        tokens: `<schema:full> ${sysTok('D')} <sys> ${sysTok('E')} <sys> ${sysTok('F')}`,
        y0: 700,
        y1: 2700,
        sysYRanges: [[800, 1050], [1500, 1750], [2200, 2450]],
      },
    ]);
    expect(stitchedB.split('<sys>').length).toBe(4);

    // Generic stitchBandBekernStreams also deduplicates overlapping system streams
    const distinctSys = (toks: string) => `<part> <staff-def> lines-5 clef-G-2 key0 time-4-4 ${toks} bar`;
    const sys1 = distinctSys('whole C 4');
    const sys2 = distinctSys('half D 4 quarter E 4 quarter F 4 bar quarter G 4 quarter A 4 half B 4');
    const sys3 = distinctSys('eighth C 5 eighth D 5 eighth E 5 eighth F 5 half G 5');
    const genericStitched = stitchBandBekernStreams([
      `<schema:full> ${sys1} <sys> ${sys2}`,
      `<schema:full> ${sys2} <sys> ${sys3}`,
    ]);
    expect(typeof genericStitched).toBe('string');
    expect((genericStitched as string).split('<sys>').length).toBe(3);
  });

  it('tracks meter errors in BarAnchorMonitor, runs Bar-KV rewind, and feeds token-entropy measure confidence', async () => {
    const idToToken = [
      '<pad>', '<bos>', '<eos>', '<sys>',
      'clef-G-2', 'key+0', 'time-4-4',
      'quarter', 'half', 'whole',
      'C', 'D', 'E', 'F', 'G', 'A', 'B', '4', 'bar',
    ];
    const tokToId = Object.fromEntries(idToToken.map((t, i) => [t, i]));
    const monitor = new BarAnchorMonitor({ idToToken });

    const feed = (tok: string, kvLen: number, margin = 5.0, secondTok = 'C') =>
      monitor.update(tokToId[tok], tok, kvLen, {
        margin,
        secondId: tokToId[secondTok],
      });

    feed('<bos>', 1);
    feed('clef-G-2', 2);
    feed('key+0', 3);
    feed('time-4-4', 4);
    expect(monitor.anchor?.kvLen).toBe(4);

    // Bar 0: valid 4 beats
    for (const [idx, t] of ['quarter', 'C', '4', 'quarter', 'D', '4', 'quarter', 'E', '4', 'quarter', 'F', '4'].entries()) {
      expect(feed(t, 5 + idx)).toBe('normal');
    }
    expect(feed('bar', 17)).toBe('bar_close');
    expect(monitor.evaluateTriggerA('bar').reason).toBeNull();
    monitor.commitBarClose('bar', { kvLen: 17, triggerId: tokToId['bar'] });

    // Bar 1: underfilled (3 beats in 4/4) -> triggers 'meter'
    const bar1Toks = ['quarter', 'G', '4', 'quarter', 'A', '4', 'quarter', 'B', '4', 'bar'];
    const bar1Ids = bar1Toks.map((t) => tokToId[t]);
    for (let i = 0; i < bar1Toks.length - 1; i++) {
      feed(bar1Toks[i], 18 + i, i === 6 ? 0.05 : 4.0, 'half');
    }
    expect(feed('bar', 27)).toBe('bar_close');
    const trig = monitor.evaluateTriggerA('bar');
    expect(trig.reason).toBe('meter');
    expect(trig.errs.meterErr).toBeCloseTo(1.0, 3);

    // Case A: Rewind succeeds on Rollout #2 (force top-2 margin 'half' -> 4 beats) and clears pendingDrafts
    const pendingDrafts = [1, 2, 3];
    const kvRestoreSpy = vi.fn(async () => {});
    const fixedBarIds = ['quarter', 'G', '4', 'quarter', 'A', '4', 'half', 'B', '4', 'bar'].map((t) => tokToId[t]);

    const rewindAccepted = await runBarKvRewind({
      monitor,
      anchor: monitor.anchor,
      failedBarIds: bar1Ids,
      failedRawLp: -2.0,
      failedErrs: trig.errs,
      pendingDrafts,
      kvRestorePrefillFn: kvRestoreSpy,
      rolloutFn: async ({ mode }: { mode: string }) => {
        if (mode === 'ban_failed') {
          return { ids: bar1Ids, rawLp: -9.0, errs: { meterErr: 1.0, staffErr: 0, maxRegJump: 0 } };
        }
        return { ids: fixedBarIds, rawLp: -2.4, errs: { meterErr: 0, staffErr: 0, maxRegJump: 2 } };
      },
    });
    expect(rewindAccepted.accepted).toBe(true);
    expect(rewindAccepted.tokens).toEqual(fixedBarIds);
    expect(pendingDrafts).toEqual([]); // MTP drafts flushed!

    // Case B: Both rollouts fail -> preserves literal printed errata and flags 'printed_meter_mismatch'
    const rewindRejected = await runBarKvRewind({
      monitor,
      anchor: monitor.anchor,
      failedBarIds: bar1Ids,
      failedRawLp: -2.0,
      failedErrs: trig.errs,
      kvRestorePrefillFn: kvRestoreSpy,
      rolloutFn: async () => ({ ids: bar1Ids, rawLp: -5.0, errs: { meterErr: 1.0, staffErr: 0, maxRegJump: 0 } }),
    });
    expect(rewindRejected.accepted).toBe(false);
    expect(rewindRejected.tokens).toEqual(bar1Ids);
    expect(rewindRejected.flaggedMeasures[0].flags).toContain('printed_meter_mismatch');

    // Feed token-entropy logits + rewind-flagged bar into confidence_overlay
    const V = 6;
    const lowH = computeTokenEntropy(new Float32Array([10, -5, -5, -5, -5, -5]), V);
    const midH = computeTokenEntropy(new Float32Array([3.0, 0.5, -2, -3, -4, -5]), V);
    const highH = computeTokenEntropy(new Float32Array([1, 1, 1, 1, -5, -5]), V);
    expect(lowH).toBeLessThan(0.15);
    expect(midH).toBeGreaterThanOrEqual(0.15);
    expect(midH).toBeLessThan(0.45);
    expect(highH).toBeGreaterThanOrEqual(0.45);

    const scoreToks = [
      'clef-G-2', 'time-4-4', 'whole', 'C', '4', 'bar',
      'whole', 'D', '4', 'bar',
      'whole', 'E', '4', 'bar',
    ];
    const scoreEnts = [
      lowH, lowH, lowH, lowH, lowH, lowH, // bar 1: clean
      midH, midH, midH, midH,             // bar 2: amber by entropy, escalated to red via guardTriggeredBars!
      midH, midH, midH, midH,             // bar 3: amber
    ];
    const guardSet = new Set<string>([
      `${rewindRejected.flaggedMeasures[0].system_index + 1}:${rewindRejected.flaggedMeasures[0].bar_in_system + 1}`,
    ]);
    const agg = aggregateMeasureConfidence(scoreToks, scoreEnts, {
      guardTriggeredBars: guardSet,
      pageIndex: 0,
    });
    expect(agg.summary).toMatchObject({
      totalMeasures: 3,
      cleanCount: 1,
      amberCount: 1,
      redCount: 1,
    });
    const pill = formatConfidenceSummary(agg.summary);
    expect(pill.level).toBe('red');
    expect(pill.flaggedCount).toBe(2);
    expect(pill.text).toBe('Review 2 / 3 flagged bar(s)');
  });

  it('splits and stitches a multi-work / multi-part / tacet / cover / back-matter packet via splitAndStitchPacketPages', async () => {
    const work1Title = makeUnitVec(101);
    const work1Part2Title = perturbUnitVec(work1Title, 0.08, 102);
    const work2Title = makeUnitVec(999); // orthogonal -> distinct work_group_id

    const pages = [
      // Page 0: Work 1 cover page
      {
        staff_count: 0,
        prose_boxes: [{ cls: 'title', bbox: [0.2, 0.2, 0.8, 0.3], conf: 0.95, orientation_deg: 0 }],
        title_feature: work1Title,
        part_label_text: 'Flute 1',
      },
      // Page 1: Work 1, Flute 1 music
      {
        staff_count: 2,
        prose_boxes: [{ cls: 'part_label', bbox: [0.05, 0.04, 0.2, 0.08], conf: 0.92, orientation_deg: 0, text: 'Flute 1' }],
        title_feature: work1Title,
        part_label_text: 'Flute 1',
        has_opening_bar1_time: true,
        last_bar: 'bar-light-heavy',
        measure_count: 16,
      },
      // Page 2: Standalone tacet page for Clarinet 1
      {
        staff_count: 0,
        prose_boxes: [
          { cls: 'part_label', bbox: [0.05, 0.04, 0.2, 0.08], conf: 0.91, orientation_deg: 0, text: 'Clarinet 1' },
          { cls: 'verbal_directive_comment', bbox: [0.35, 0.45, 0.65, 0.55], conf: 0.9, orientation_deg: 0, text: 'TACET' },
        ],
        pdf_text_lines: ['Clarinet 1', 'TACET'],
        title_feature: work1Title,
        part_label_text: 'Clarinet 1',
      },
      // Page 3: Work 1, Trumpet 1 (same work title ROI -> new_part, same work_group_id)
      {
        staff_count: 2,
        prose_boxes: [
          { cls: 'title', bbox: [0.22, 0.04, 0.78, 0.11], conf: 0.9, orientation_deg: 0 },
          { cls: 'part_label', bbox: [0.05, 0.04, 0.22, 0.08], conf: 0.93, orientation_deg: 0, text: 'Trumpet 1' },
        ],
        title_feature: work1Part2Title,
        part_label_text: 'Trumpet 1',
        has_opening_bar1_time: true,
        last_bar: 'bar-light-heavy',
        measure_count: 16,
      },
      // Page 4: Work 2, Oboe 1 (different title ROI -> new_work, new work_group_id)
      {
        staff_count: 2,
        prose_boxes: [
          { cls: 'title', bbox: [0.22, 0.04, 0.78, 0.11], conf: 0.94, orientation_deg: 0 },
          { cls: 'part_label', bbox: [0.05, 0.04, 0.2, 0.08], conf: 0.92, orientation_deg: 0, text: 'Oboe 1' },
        ],
        title_feature: work2Title,
        part_label_text: 'Oboe 1',
        has_opening_bar1_time: true,
        last_bar: 'bar-light-heavy',
        measure_count: 24,
      },
      // Page 5: Trailing back matter
      {
        staff_count: 0,
        prose_boxes: [{ cls: 'copyright_footer', bbox: [0.1, 0.88, 0.9, 0.96], conf: 0.85, orientation_deg: 0 }],
      },
    ];

    const res = await splitAndStitchPacketPages(pages);
    expect(res.documents.length).toBe(4);
    expect(res.documents[0]).toMatchObject({
      split_reason: 'first_document',
      part_label: 'Flute 1',
      cover_pages: [0],
      page_range: [1, 1],
      is_music_score: true,
    });
    expect(res.documents[1]).toMatchObject({
      split_reason: 'tacet_part',
      part_label: 'Clarinet 1',
      is_music_score: false,
      work_group_id: res.documents[0].work_group_id,
    });
    expect(res.documents[2]).toMatchObject({
      split_reason: 'new_part',
      part_label: 'Trumpet 1',
      work_group_id: res.documents[0].work_group_id,
    });
    expect(res.documents[3]).toMatchObject({
      split_reason: 'new_work',
      part_label: 'Oboe 1',
      back_matter_pages: [5],
    });
    expect(res.documents[3].work_group_id).toBeGreaterThan(res.documents[0].work_group_id);
  });
});
