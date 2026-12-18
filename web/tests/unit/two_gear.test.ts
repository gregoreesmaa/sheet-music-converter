import { describe, it, expect, vi } from 'vitest';
import {
  DEFAULT_MIN_EFFECTIVE_SP,
  DEFAULT_TARGET_SP,
  DEFAULT_CONF_THRESHOLD,
  DEFAULT_MAX_BAND_W,
  DEFAULT_MAX_BAND_H,
  DEFAULT_OVERLAP_FRAC,
  DEFAULT_MIN_STITCH_SIM,
  DEFAULT_GEAR1_H,
  estimateStaffSpacePx,
  computeEffectiveSp,
  planTwoGearBands,
  cropAndResizeBand,
  stitchTwoGearBandTokens,
  runTwoGearDecode,
} from '../../two_gear.js';

function makeSyntheticStaffImage({
  width = 800,
  height = 1200,
  spPx = 12,
  numStaves = 6,
  topMargin = 80,
  staffPitchPx = 160,
  lineThickness = 2,
  leftMarginFrac = 0.08,
  rightMarginFrac = 0.08,
  channels = 4,
} = {}) {
  const buf = new Uint8ClampedArray(width * height * channels);
  buf.fill(255);

  const x0 = Math.floor(width * leftMarginFrac);
  const x1 = Math.ceil(width * (1 - rightMarginFrac));

  for (let s = 0; s < numStaves; s++) {
    const baseY = topMargin + s * staffPitchPx;
    for (let line = 0; line < 5; line++) {
      const ly = Math.round(baseY + line * spPx);
      for (let t = 0; t < lineThickness; t++) {
        const y = ly + t;
        if (y < 0 || y >= height) continue;
        for (let x = x0; x < x1; x++) {
          const idx = (y * width + x) * channels;
          if (channels >= 3) {
            buf[idx] = 20;
            buf[idx + 1] = 20;
            buf[idx + 2] = 20;
            if (channels === 4) buf[idx + 3] = 255;
          } else {
            buf[idx] = 20;
          }
        }
      }
    }
  }
  return { rgba: buf, width, height };
}

describe('two_gear constants', () => {
  it('exports expected default constants', () => {
    expect(DEFAULT_MIN_EFFECTIVE_SP).toBe(10.0);
    expect(DEFAULT_TARGET_SP).toBe(14.5);
    expect(DEFAULT_CONF_THRESHOLD).toBe(0.25);
    expect(DEFAULT_MAX_BAND_W).toBe(2048);
    expect(DEFAULT_MAX_BAND_H).toBe(1024);
    expect(DEFAULT_OVERLAP_FRAC).toBe(0.12);
    expect(DEFAULT_MIN_STITCH_SIM).toBe(0.70);
    expect(DEFAULT_GEAR1_H).toBe(1408);
  });
});

describe('estimateStaffSpacePx', () => {
  it('handles null, tiny, and invalid sp-range inputs gracefully', () => {
    expect(estimateStaffSpacePx(null as unknown as Uint8ClampedArray, 800, 1200)).toEqual({
      staffSpacePx: DEFAULT_TARGET_SP,
      confidence: 0,
      detectedStavesEst: 0,
    });
    expect(estimateStaffSpacePx(new Uint8ClampedArray(16), 10, 100)).toEqual({
      staffSpacePx: DEFAULT_TARGET_SP,
      confidence: 0,
      detectedStavesEst: 0,
    });
    expect(estimateStaffSpacePx(new Uint8ClampedArray(30 * 30 * 4), 30, 30)).toEqual({
      staffSpacePx: DEFAULT_TARGET_SP,
      confidence: 0,
      detectedStavesEst: 0,
    });
    // effMaxSp <= minSp (h=32 => effMaxSp=5.81 <= minSp=6)
    expect(
      estimateStaffSpacePx(new Uint8ClampedArray(40 * 32 * 4).fill(255), 40, 32, {
        minSp: 6,
        fallbackStaffSpacePx: 11,
      })
    ).toEqual({
      staffSpacePx: 11,
      confidence: 0,
      detectedStavesEst: 0,
    });
  });

  it('recovers staff-space and staff count across 4ch RGBA, 3ch RGB, and 1ch grayscale buffers', () => {
    for (const channels of [4, 3, 1]) {
      const { rgba, width, height } = makeSyntheticStaffImage({
        width: 600,
        height: 900,
        spPx: 12,
        numStaves: 5,
        topMargin: 60,
        staffPitchPx: 160,
        lineThickness: 2,
        channels,
      });
      const res = estimateStaffSpacePx(rgba, width, height);
      expect(Math.abs(res.staffSpacePx - 12)).toBeLessThanOrEqual(0.6);
      expect(res.confidence).toBeGreaterThanOrEqual(0.5);
      expect(res.detectedStavesEst).toBe(5);
    }
  });

  it('handles narrow images (no 8% border margin) and numStrips=1', () => {
    const { rgba, width, height } = makeSyntheticStaffImage({
      width: 24,
      height: 500,
      spPx: 10,
      numStaves: 3,
      topMargin: 40,
      staffPitchPx: 140,
      lineThickness: 1,
      leftMarginFrac: 0,
      rightMarginFrac: 0,
    });
    const res = estimateStaffSpacePx(rgba, width, height, { numStrips: 1, stripW: 8 });
    expect(Math.abs(res.staffSpacePx - 10)).toBeLessThanOrEqual(0.8);
    expect(res.detectedStavesEst).toBe(3);
  });

  it('handles blank, solid-black, non-periodic, and high-confThreshold fallback paths', () => {
    // Blank white
    const blank = new Uint8ClampedArray(200 * 300 * 4).fill(255);
    expect(estimateStaffSpacePx(blank, 200, 300).confidence).toBe(0);

    // Solid black (uniform darkness -> hp is 0)
    const black = new Uint8ClampedArray(200 * 300 * 4).fill(0);
    for (let i = 3; i < black.length; i += 4) black[i] = 255;
    expect(estimateStaffSpacePx(black, 200, 300).confidence).toBe(0);

    // Thick non-periodic black block (p985 >= 0.06, validHp non-empty, but no 5-line comb -> bestIdx < 0)
    const thickBar = new Uint8ClampedArray(200 * 300 * 4).fill(255);
    for (let y = 140; y < 148; y++) {
      for (let x = 20; x < 180; x++) {
        const idx = (y * 200 + x) * 4;
        thickBar[idx] = 0;
        thickBar[idx + 1] = 0;
        thickBar[idx + 2] = 0;
      }
    }
    const resBar = estimateStaffSpacePx(thickBar, 200, 300);
    expect(resBar.confidence).toBeLessThan(0.01);
    expect(resBar.detectedStavesEst).toBe(0);

    // Wide horizontal band (score <= 0 across comb grid -> hits bestIdx < 0)
    const wideBand = new Uint8ClampedArray(200 * 300 * 4).fill(255);
    for (let y = 100; y < 220; y++) {
      for (let x = 20; x < 180; x++) {
        const idx = (y * 200 + x) * 4;
        wideBand[idx] = 0;
        wideBand[idx + 1] = 0;
        wideBand[idx + 2] = 0;
      }
    }
    const resWideBand = estimateStaffSpacePx(wideBand, 200, 300, { minSp: 4, maxSp: 10 });
    expect(resWideBand.confidence).toBe(0);
    expect(resWideBand.detectedStavesEst).toBe(0);

    // Valid staves but impossibly strict confThreshold -> returns fallbackSp with confidence preserved
    const { rgba, width, height } = makeSyntheticStaffImage({
      width: 400,
      height: 500,
      spPx: 10,
      numStaves: 3,
      topMargin: 50,
      staffPitchPx: 140,
      lineThickness: 1,
    });
    const resLowConf = estimateStaffSpacePx(rgba, width, height, {
      confThreshold: 1.5,
      fallbackStaffSpacePx: 13.5,
    });
    expect(resLowConf.staffSpacePx).toBe(13.5);
    expect(resLowConf.detectedStavesEst).toBe(0);
    expect(resLowConf.confidence).toBeGreaterThan(0);
  });

  it('handles edge-aligned staves at y=0 and y=maxY as well as grid boundary bestIdx', () => {
    // Staff starting at y=0 and another ending right near bottom
    const width = 300;
    const height = 200;
    const sp = 10;
    const rgba = new Uint8ClampedArray(width * height * 4).fill(255);
    const drawStaff = (baseY: number) => {
      for (let l = 0; l < 5; l++) {
        const y = Math.round(baseY + l * sp);
        for (let x = 30; x < 270; x++) {
          const idx = (y * width + x) * 4;
          rgba[idx] = 0;
          rgba[idx + 1] = 0;
          rgba[idx + 2] = 0;
        }
      }
    };
    drawStaff(0);
    drawStaff(height - 1 - 4 * sp);

    const res = estimateStaffSpacePx(rgba, width, height, { minSp: 10, maxSp: 12 });
    expect(res.detectedStavesEst).toBeGreaterThanOrEqual(1);
    expect(res.staffSpacePx).toBeGreaterThanOrEqual(10);
  });
});

describe('computeEffectiveSp', () => {
  it('evaluates all trigger reasons and degenerate dimensions', () => {
    expect(computeEffectiveSp(1408, 1408, 14, { estStaves: 6 })).toMatchObject({
      effectiveSp: 14,
      needsGear2: false,
      scale: 1,
      reason: 'gear1_ok',
    });

    expect(computeEffectiveSp(3500, 1408, 14, { detectedStavesEst: 8 })).toMatchObject({
      needsGear2: true,
      reason: 'low_effective_sp',
    });

    expect(computeEffectiveSp(1408, 1408, 12, { detectedStavesEst: 12 })).toMatchObject({
      needsGear2: true,
      reason: 'high_staff_count',
    });

    expect(computeEffectiveSp(1000, 1408, 15, { forceGear2: true })).toMatchObject({
      needsGear2: true,
      reason: 'force',
    });

    // Zero / negative dimensions & invalid sp
    expect(computeEffectiveSp(0, 1408, -5)).toMatchObject({
      effectiveSp: 0,
      scale: 1,
      needsGear2: true,
      reason: 'low_effective_sp',
    });
  });
});

describe('planTwoGearBands', () => {
  it('returns empty array on degenerate width or height', () => {
    expect(planTwoGearBands(0, 1000, 10)).toEqual([]);
    expect(planTwoGearBands(1000, 0, 10)).toEqual([]);
  });

  it('supports scalar centers, interval pairs, object spans, and uniform fallback', () => {
    // Scalar centers -> Mode-B (y1_0 = 0.325 * 2800 = 910 <= 1024)
    const scalarBands = planTwoGearBands(2000, 2800, 10, [0.15, 0.5, 0.85], {
      maxBandW: 2048,
      maxBandH: 1024,
    });
    expect(scalarBands.length).toBeGreaterThanOrEqual(2);
    expect(scalarBands.every((b) => b.mode === 'mode_b')).toBe(true);
    expect(scalarBands[scalarBands.length - 1].isLast).toBe(true);

    // Object spans (including missing y0/y1 defaults) + reversed interval + invalid items mixed in
    const objBands = planTwoGearBands(
      2000,
      3000,
      10,
      [
        { y0: 0.25, y1: 0.05 }, // reversed
        { y0Norm: 0.35, y1Norm: 0.55 },
        { y0Norm: 0.70 }, // defaults y1=1
        'bad_item',
        null,
        [NaN, 0.8],
        [0.65, 0.90],
      ] as unknown as number[][],
      { maxBandW: 2048, maxBandH: 1024 }
    );
    expect(objBands.length).toBeGreaterThanOrEqual(2);
    expect(objBands.every((b) => b.mode === 'mode_b')).toBe(true);

    // Uniform fallback when totalH <= maxNativeBandH (hits sliceRangeOverlapping early return)
    const uniformSmall = planTwoGearBands(800, 600, 12, null, { maxBandH: 1024 });
    expect(uniformSmall).toHaveLength(1);
    expect(uniformSmall[0].mode).toBe('uniform');

    // Array of NaN scalar centers falls back to uniform
    const nanFallback = planTwoGearBands(2000, 3000, 10, [NaN]);
    expect(nanFallback.every((b) => b.mode === 'uniform')).toBe(true);
  });

  it('handles Mode-A giant system slicing including large-overlap finalY0 clamp and mixed Mode-A/Mode-B pages', () => {
    // Giant system slightly larger than maxNativeBandH with overlapFrac=0.45 triggers finalY0 <= prev.y0Px clamp
    const tinyExceed = planTwoGearBands(2000, 2000, 10, [[0.0, 0.55]], {
      maxBandW: 2048,
      maxBandH: 1024,
      overlapFrac: 0.45,
    });
    expect(tinyExceed.length).toBe(2);
    expect(tinyExceed.every((b) => b.mode === 'mode_a')).toBe(true);
    expect(tinyExceed[1].y0Px).toBeGreaterThan(tinyExceed[0].y0Px);

    // Mixed Mode-A (giant system) + Mode-B (two normal systems) + single-system Mode-B
    const mixed = planTwoGearBands(
      2200,
      4000,
      10,
      [
        [0.02, 0.42], // 1600px > maxNativeBandH=1024 -> mode_a
        [0.46, 0.60], // 560px -> mode_b
        [0.62, 0.85], // 920px (combined 0.46..0.85 = 1560px > 1024 -> each alone -> endR === rPos)
      ],
      { maxBandW: 2048, maxBandH: 1024 }
    );
    expect(mixed.some((b) => b.mode === 'mode_a')).toBe(true);
    expect(mixed.some((b) => b.mode === 'mode_b')).toBe(true);
  });
});

describe('cropAndResizeBand', () => {
  it('handles degenerate inputs and omitted optional band properties', () => {
    const emptyRes = cropAndResizeBand(null as unknown as Uint8ClampedArray, 0, 0, {
      y0Px: 0,
      y1Px: 10,
      targetW: 16,
      targetH: 16,
    });
    expect(emptyRes.rgba.length).toBe(16 * 16 * 4);
    expect(emptyRes.bandIdx).toBe(0);
    expect(emptyRes.mode).toBe('uniform');
    expect(emptyRes.yRangeNorm).toEqual([0, 0]);
  });

  it('covers 1:1 copy, area downscale (X & Y), bilinear upscale (X & Y), and mixed X/Y resampling', () => {
    const srcW = 64;
    const srcH = 64;
    const rgba = new Uint8ClampedArray(srcW * srcH * 4);
    for (let y = 0; y < srcH; y++) {
      for (let x = 0; x < srcW; x++) {
        const idx = (y * srcW + x) * 4;
        rgba[idx] = (x * 4) & 255;
        rgba[idx + 1] = (y * 4) & 255;
        rgba[idx + 2] = 100;
        rgba[idx + 3] = 255;
      }
    }

    // 1:1 exact copy
    const exact = cropAndResizeBand(rgba, srcW, srcH, {
      y0Px: 16,
      y1Px: 48,
      targetW: 64,
      targetH: 32,
    });
    expect(exact.rgba[0]).toBe(rgba[16 * srcW * 4]);

    // Area downscale X + Area downscale Y
    const downBoth = cropAndResizeBand(rgba, srcW, srcH, {
      y0Px: 0,
      y1Px: 64,
      targetW: 32,
      targetH: 32,
      bandIdx: 1,
      mode: 'mode_a',
    });
    expect(downBoth.width).toBe(32);
    expect(downBoth.height).toBe(32);
    expect(downBoth.bandIdx).toBe(1);
    expect(downBoth.mode).toBe('mode_a');

    // Bilinear upscale X + Area downscale Y
    const upXDownY = cropAndResizeBand(rgba, srcW, srcH, {
      y0Px: 0,
      y1Px: 64,
      targetW: 96,
      targetH: 32,
    });
    expect(upXDownY.width).toBe(96);
    expect(upXDownY.height).toBe(32);

    // Area downscale X + Bilinear upscale Y
    const downXUpY = cropAndResizeBand(rgba, srcW, srcH, {
      y0Px: 16,
      y1Px: 32,
      targetW: 32,
      targetH: 48,
    });
    expect(downXUpY.width).toBe(32);
    expect(downXUpY.height).toBe(48);
  });
});

describe('stitchTwoGearBandTokens', () => {
  it('returns default <bos> <eos> on empty/null bandResults', () => {
    expect(stitchTwoGearBandTokens([])).toEqual({
      tokens: ['<bos>', '<eos>'],
      stats: { bandsRun: 0, systemsStitched: 0, overlapSysDeduped: 0, mode: 'single' },
    });
    expect(stitchTwoGearBandTokens(null as unknown as [])).toEqual({
      tokens: ['<bos>', '<eos>'],
      stats: { bandsRun: 0, systemsStitched: 0, overlapSysDeduped: 0, mode: 'single' },
    });
  });

  it('normalizes string, string[], {tokens: string}, and invalid items, and handles complex headers', () => {
    const res = stitchTwoGearBandTokens([
      null as unknown as string,
      '<bos> <pad> <eos>', // empty after clean
      // Band 0: <page> + <schema:full> + closed <score_meta> + <staff-def> preamble before <sys>
      {
        tokens: '<bos> <page> <schema:full> <score_meta> t A </score_meta> <staff-def> lines-5 clef-G2 key0 time-4/4 <sys> 4c 4d 4e 4f bar <eos>',
        mode: 'mode_b',
      },
      // Band 1: continuation with duplicate <staff-def> prefix stripped, embedded <schema>/<score_meta> stripped, unclosed <score_meta> skipped
      [
        '<page>', '<schema:full>', '<staff-def>', 'lines-5', 'clef-G2', 'key0', 'time-4/4',
        '4g', '4a', '4b', '4c5', 'bar',
        '<sys>', '<page>', '<schema:ignored>', '<score_meta>', 'mid', '</score_meta>', '2d5', 'bar',
        '<score_meta>', 'tail_unclosed',
      ],
      // Band 2: header-only band with unclosed <score_meta>
      { tokens: ['<score_meta>', 'orphan'], mode: 'mode_a' },
    ]);

    expect(res.stats.mode).toBe('mixed');
    expect(res.stats.systemsStitched).toBe(3);
    expect(res.tokens.filter((t) => t === '<staff-def>')).toHaveLength(1);
    expect(res.tokens.filter((t) => t === '<score_meta>')).toHaveLength(1);
    expect(res.tokens).not.toContain('mid');
    expect(res.tokens).toContain('tail_unclosed');
  });

  it('handles unclosed <score_meta> header, non-<sys> after <staff-def>, partialContainment, k>=2, and uniform mode', () => {
    // Unclosed <score_meta> in header with <sys> and without <sys>
    const h1 = stitchTwoGearBandTokens([
      '<score_meta> k v <sys> 4c 4d 4e 4f bar',
    ]);
    expect(h1.tokens).toEqual(['<bos>', '<score_meta>', 'k', 'v', '<sys>', '4c', '4d', '4e', '4f', 'bar', '<eos>']);

    const h2 = stitchTwoGearBandTokens([
      '<score_meta> k v',
    ]);
    expect(h2.tokens).toEqual(['<bos>', '<score_meta>', 'k', 'v', '<eos>']);

    // <staff-def> NOT followed by <sys> stays in system body
    const h3 = stitchTwoGearBandTokens([
      ['<staff-def>', 'lines-5', '4c', 'bar'],
      ['<staff-def>', 'lines-5', '4c', 'bar'], // same -> deduped k=1
    ]);
    expect(h3.stats.mode).toBe('uniform');
    expect(h3.stats.systemsStitched).toBe(1);
    expect(h3.stats.overlapSysDeduped).toBe(1);

    // partialContainment (>= 4 tokens & >= 0.85 containment) vs short (< 4 tokens -> disjoint)
    const longSys = ['clef-G2', 'key0', 'time-4/4', '4c', '4d', '4e', '4f', 'bar', '4g', '4a', 'bar'];
    const containSys = ['4c', '4d', '4e', '4f', 'bar'];
    const resContain = stitchTwoGearBandTokens([
      { tokens: ['<bos>', ...longSys, '<eos>'], mode: 'uniform' },
      { tokens: ['<bos>', ...containSys, '<sys>', '2c5', 'bar', '<eos>'], mode: 'uniform' },
    ]);
    expect(resContain.stats.overlapSysDeduped).toBe(1);
    expect(resContain.stats.systemsStitched).toBe(2);

    const resShort = stitchTwoGearBandTokens([
      { tokens: ['<bos>', ...longSys, '<eos>'], mode: 'uniform' },
      { tokens: ['<bos>', '4e', 'bar', '<sys>', '2c5', 'bar', '<eos>'], mode: 'uniform' },
    ]);
    expect(resShort.stats.overlapSysDeduped).toBe(0);
    expect(resShort.stats.systemsStitched).toBe(3);

    // Huge token systems (> 250000 products) triggering multisetIntersectionSize inside lcsLength
    const big = Array.from({ length: 510 }, (_, i) => `t${i % 40}`);
    const resBig = stitchTwoGearBandTokens([
      { tokens: big, mode: 'uniform' },
      { tokens: big, mode: 'uniform' },
    ]);
    expect(resBig.stats.systemsStitched).toBe(1);
    expect(resBig.stats.overlapSysDeduped).toBe(1);

    // k = 1 longer replacement AND k >= 2 multi-system midpoint handoff
    const s1 = ['4c', '4d', '4e', '4f', 'bar'];
    const s2 = ['4g', '4a', '4b', '4c5', 'bar'];
    const s2Long = ['4g', '4a', '4b', '4c5', '4d5', 'bar'];
    const s3 = ['2e5', '2f5', 'bar'];
    const resK1Replace = stitchTwoGearBandTokens([
      { tokens: ['<bos>', ...s1, '<sys>', ...s2, '<eos>'], mode: 'mode_b' },
      { tokens: ['<bos>', ...s2Long, '<sys>', ...s3, '<eos>'], mode: 'mode_b' },
    ]);
    expect(resK1Replace.tokens).toContain('4d5');
    expect(resK1Replace.stats.overlapSysDeduped).toBe(1);

    const resK2 = stitchTwoGearBandTokens([
      { tokens: ['<bos>', ...s1, '<sys>', ...s2, '<sys>', ...s3, '<eos>'], mode: 'uniform' },
      { tokens: ['<bos>', ...s2, '<sys>', ...s3, '<sys>', '2g5', 'bar', '<eos>'], mode: 'uniform' },
    ]);
    expect(resK2.stats.overlapSysDeduped).toBe(2);
    expect(resK2.stats.systemsStitched).toBe(4);

    // Shorter duplicate in k=1 does not replace longer existing system; stripDuplicateLeadingStaffDef skipped when <= prefix
    const resKeepLonger = stitchTwoGearBandTokens([
      ['<staff-def>', 'lines-5', '<sys>', '4c', '4d', '4e', '4f', '4g', 'bar'],
      ['<staff-def>', 'lines-5', '<sys>', '<staff-def>', 'lines-5'], // <= prefix length -> not stripped, disjoint
    ]);
    expect(resKeepLonger.stats.systemsStitched).toBe(2);
  });
});

describe('runTwoGearDecode', () => {
  it('supports 2-arg signature and validates callback', async () => {
    const runTwoArg = runTwoGearDecode as unknown as (
      img: unknown,
      cb: unknown
    ) => Promise<{ tokens: string[]; stats: Record<string, unknown> }>;

    await expect(
      runTwoArg({ rgba: new Uint8ClampedArray(16), width: 2, height: 2 }, null)
    ).rejects.toThrow(TypeError);

    const img = makeSyntheticStaffImage({ width: 400, height: 600, spPx: 14, numStaves: 3 });
    const res = await runTwoArg(img, async () => ({
      tokens: ['<bos>', '<sys>', '4c', 'bar', '<eos>'],
    }));
    expect(res.stats.gear).toBe(1);
    expect(res.stats.needsGear2).toBe(false);
    expect(res.tokens).toEqual(['<bos>', '<sys>', '4c', 'bar', '<eos>']);
  });

  it('uses explicit staffSpacePx & estStaves, supports .data buffer alias, handles empty tokens, and propagates callback errors', async () => {
    const imgData = makeSyntheticStaffImage({ width: 400, height: 2000, spPx: 8, numStaves: 4 });
    const resGear2 = await runTwoGearDecode(
      { data: imgData.rgba, width: imgData.width, height: imgData.height },
      { staffSpacePx: 8, estStaves: 14, maxBandW: 1024, maxBandH: 512 },
      async (_bandImg, meta) => {
        if (meta.bandIdx === 0) return {} as { tokens: string[] };
        return { tokens: ['<bos>', `m${meta.bandIdx}`, 'bar', '<eos>'] };
      }
    );
    const gear2Stats = resGear2.stats as Record<string, unknown>;
    expect(gear2Stats.gear).toBe(2);
    expect(gear2Stats.staffSpacePx).toBe(8);
    expect(gear2Stats.detectedStavesEst).toBe(14);
    expect(gear2Stats.confidence).toBe(1.0);

    // Gear-1 undefined tokens fallback
    const sparse = makeSyntheticStaffImage({ width: 400, height: 500, spPx: 14, numStaves: 2 });
    const resEmpty = await runTwoGearDecode(sparse, { staffSpacePx: 14 }, async () => undefined as unknown as { tokens: string[] });
    expect(resEmpty.tokens).toEqual(['<bos>', '<eos>']);

    // Callback error propagation
    const errSpy = vi.fn().mockRejectedValue(new Error('decode failed'));
    await expect(
      runTwoGearDecode(sparse, { staffSpacePx: 14 }, errSpy)
    ).rejects.toThrow('decode failed');
    expect(errSpy).toHaveBeenCalledTimes(1);
  });
});
