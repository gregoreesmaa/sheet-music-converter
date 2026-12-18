import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import {
  estimateStaffSpacePx,
  computeEffectiveSp,
  planTwoGearBands,
  cropAndResizeBand,
  stitchTwoGearBandTokens,
  runTwoGearDecode,
} from './two_gear.js';

/**
 * Helper: renders a synthetic white RGBA sheet-music page with `numStaves`
 * 5-line black staves spaced at `spPx` inter-line pitch.
 */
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
} = {}) {
  const rgba = new Uint8ClampedArray(width * height * 4);
  rgba.fill(255); // opaque white background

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
          const idx = (y * width + x) * 4;
          rgba[idx] = 20;
          rgba[idx + 1] = 20;
          rgba[idx + 2] = 20;
          rgba[idx + 3] = 255;
        }
      }
    }
  }
  return { rgba, width, height };
}

describe('estimateStaffSpacePx', () => {
  it('recovers exact staff-space and staff count on synthetic 5-line staves (sp=12, 6 staves)', () => {
    const { rgba, width, height } = makeSyntheticStaffImage({
      width: 900,
      height: 1200,
      spPx: 12,
      numStaves: 6,
      topMargin: 80,
      staffPitchPx: 170,
      lineThickness: 2,
    });
    const res = estimateStaffSpacePx(rgba, width, height);
    assert.ok(
      Math.abs(res.staffSpacePx - 12) <= 0.6,
      `expected ~12 px, got ${res.staffSpacePx}`
    );
    assert.ok(res.confidence >= 0.5, `expected high conf, got ${res.confidence}`);
    assert.equal(res.detectedStavesEst, 6);
  });

  it('recovers staff-space on dense 20-staff orchestral synthetic page (sp=8)', () => {
    const { rgba, width, height } = makeSyntheticStaffImage({
      width: 1000,
      height: 2200,
      spPx: 8,
      numStaves: 20,
      topMargin: 60,
      staffPitchPx: 100,
      lineThickness: 1,
    });
    const res = estimateStaffSpacePx(rgba, width, height);
    assert.ok(
      Math.abs(res.staffSpacePx - 8) <= 0.6,
      `expected ~8 px, got ${res.staffSpacePx}`
    );
    assert.ok(res.confidence >= 0.45, `expected high conf, got ${res.confidence}`);
    assert.ok(
      Math.abs(res.detectedStavesEst - 20) <= 1,
      `expected ~20 staves, got ${res.detectedStavesEst}`
    );
  });

  it('falls back gracefully on blank white pages and degenerate inputs', () => {
    const blank = new Uint8ClampedArray(400 * 600 * 4).fill(255);
    const resBlank = estimateStaffSpacePx(blank, 400, 600);
    assert.equal(resBlank.confidence, 0);
    assert.equal(resBlank.detectedStavesEst, 0);
    assert.ok(Number.isFinite(resBlank.staffSpacePx) && resBlank.staffSpacePx > 0);

    const resTiny = estimateStaffSpacePx(new Uint8ClampedArray(16), 2, 2);
    assert.equal(resTiny.confidence, 0);
    assert.equal(resTiny.detectedStavesEst, 0);
    assert.ok(resTiny.staffSpacePx > 0);
  });
});

describe('computeEffectiveSp', () => {
  it('keeps Gear-1 when effectiveSp >= 10.0 and staff count < 12', () => {
    const r = computeEffectiveSp(1408, 1408, 14.0, { estStaves: 6 });
    assert.equal(r.effectiveSp, 14.0);
    assert.equal(r.needsGear2, false);
    assert.equal(r.reason, 'gear1_ok');
  });

  it('triggers Gear-2 when effectiveSp < 10.0 px', () => {
    // 3500px tall score with 14px native sp resized to 1408px -> 5.63 px/sp < 10.0
    const r = computeEffectiveSp(3500, 1408, 14.0, { estStaves: 8 });
    assert.ok(r.effectiveSp < 10.0);
    assert.equal(r.needsGear2, true);
    assert.equal(r.reason, 'low_effective_sp');
  });

  it('triggers Gear-2 when estStaves >= 12 even if effectiveSp >= 10.0', () => {
    const r = computeEffectiveSp(1408, 1408, 12.0, { estStaves: 12 });
    assert.equal(r.effectiveSp, 12.0);
    assert.equal(r.needsGear2, true);
    assert.equal(r.reason, 'high_staff_count');
  });

  it('triggers Gear-2 when forceGear2 is explicitly set', () => {
    const r = computeEffectiveSp(1000, 1408, 15.0, { forceGear2: true });
    assert.equal(r.needsGear2, true);
    assert.equal(r.reason, 'force');
  });
});

describe('planTwoGearBands', () => {
  it('plans Mode-B whole-system bands with zero mid-system cuts and >=10px effectiveSp', () => {
    const nativeW = 2400;
    const nativeH = 3600;
    const sp = 11.0;
    // 6 systems across the page, each ~480 px tall (fits inside maxNativeBandH = floor(1024*11/10) = 1126 px)
    const sysYNorms = [
      [0.02, 0.15],
      [0.18, 0.31],
      [0.34, 0.47],
      [0.50, 0.63],
      [0.66, 0.79],
      [0.82, 0.95],
    ];
    const bands = planTwoGearBands(nativeW, nativeH, sp, sysYNorms, {
      maxBandW: 2048,
      maxBandH: 1024,
    });
    assert.ok(bands.length >= 3, `expected >= 3 Mode-B bands, got ${bands.length}`);

    for (const b of bands) {
      assert.equal(b.mode, 'mode_b');
      assert.equal(b.targetW % 16, 0);
      assert.equal(b.targetH % 16, 0);
      assert.ok(b.targetW <= 2048 && b.targetH <= 1024);
      assert.ok(
        b.effectiveSp >= 10.0 - 1e-6,
        `band ${b.bandIdx} effectiveSp ${b.effectiveSp} < 10.0`
      );
      // Zero mid-system cuts: band boundary must never land strictly inside any system
      for (const [sy0, sy1] of sysYNorms) {
        const py0 = Math.floor(sy0 * nativeH);
        const py1 = Math.ceil(sy1 * nativeH);
        assert.ok(
          !(b.y0Px > py0 && b.y0Px < py1),
          `band ${b.bandIdx} y0Px=${b.y0Px} cuts system [${py0},${py1}]`
        );
        assert.ok(
          !(b.y1Px > py0 && b.y1Px < py1),
          `band ${b.bandIdx} y1Px=${b.y1Px} cuts system [${py0},${py1}]`
        );
      }
    }

    // Every system must be covered by at least one band
    for (let s = 0; s < sysYNorms.length; s++) {
      assert.ok(
        bands.some((b) => b.sysIndices && b.sysIndices.includes(s)),
        `system ${s} missing from Mode-B bands`
      );
    }

    // Consecutive multi-system Mode-B bands share >= 1 whole system
    for (let i = 0; i < bands.length - 1; i++) {
      if (bands[i].sysIndices.length >= 2) {
        const shared = bands[i].sysIndices.filter((s) =>
          bands[i + 1].sysIndices.includes(s)
        );
        assert.ok(shared.length >= 1, `bands ${i} and ${i + 1} lack shared overlap system`);
      }
    }
  });

  it('plans Mode-A vertical staff-group slices for a giant 24-staff single system', () => {
    const nativeW = 2480;
    const nativeH = 3508;
    const sp = 9.0; // 24-staff orchestral page
    // One giant system occupying [0.05, 0.95] (~3157 px > maxNativeBandH = floor(1024*9/10) = 921 px)
    const bands = planTwoGearBands(nativeW, nativeH, sp, [[0.05, 0.95]], {
      maxBandW: 2048,
      maxBandH: 1024,
      overlapFrac: 0.12,
    });
    assert.ok(bands.length >= 4, `expected >= 4 Mode-A slices, got ${bands.length}`);
    for (let i = 0; i < bands.length; i++) {
      const b = bands[i];
      assert.equal(b.mode, 'mode_a');
      assert.equal(b.targetW % 16, 0);
      assert.equal(b.targetH % 16, 0);
      assert.ok(b.effectiveSp >= 10.0 - 1e-6, `slice ${i} effectiveSp=${b.effectiveSp} < 10.0`);
      if (i > 0) {
        assert.ok(
          bands[i - 1].y1Px > b.y0Px,
          `slices ${i - 1} and ${i} must overlap`
        );
      }
    }
    assert.equal(bands[0].y0Px, Math.floor(0.05 * nativeH));
    assert.equal(bands[bands.length - 1].y1Px, Math.ceil(0.95 * nativeH));
  });

  it('falls back cleanly to uniform overlapping bands when sysYNorms is absent', () => {
    const bands = planTwoGearBands(2200, 3200, 10.0, null, {
      maxBandW: 2048,
      maxBandH: 1024,
      overlapFrac: 0.12,
    });
    assert.ok(bands.length >= 3);
    assert.equal(bands[0].y0Px, 0);
    assert.equal(bands[bands.length - 1].y1Px, 3200);
    for (let i = 0; i < bands.length; i++) {
      const b = bands[i];
      assert.equal(b.mode, 'uniform');
      assert.equal(b.targetW % 16, 0);
      assert.equal(b.targetH % 16, 0);
      assert.ok(b.effectiveSp >= 10.0 - 1e-6);
      assert.ok(b.yRangeNorm[0] >= 0 && b.yRangeNorm[1] <= 1 && b.yRangeNorm[0] < b.yRangeNorm[1]);
      if (i > 0) {
        const overlap = bands[i - 1].y1Px - b.y0Px;
        assert.ok(overlap > 0, `uniform bands ${i - 1} and ${i} must overlap`);
      }
    }
  });
});

describe('cropAndResizeBand', () => {
  it('produces exact mult-16 dimensions and preserves thin staff lines when downscaling', () => {
    const { rgba, width, height } = makeSyntheticStaffImage({
      width: 640,
      height: 800,
      spPx: 12,
      numStaves: 4,
      topMargin: 40,
      staffPitchPx: 180,
      lineThickness: 1,
    });
    const band = {
      bandIdx: 0,
      y0Px: 0,
      y1Px: 400,
      yRangeNorm: [0, 0.5],
      targetW: 320,
      targetH: 208,
      mode: 'uniform',
    };
    const out = cropAndResizeBand(rgba, width, height, band);
    assert.equal(out.width, 320);
    assert.equal(out.height, 208);
    assert.equal(out.width % 16, 0);
    assert.equal(out.height % 16, 0);
    assert.equal(out.rgba.length, 320 * 208 * 4);

    // Ensure dark staff ink survived anti-aliased area downscale (not dropped to pure 255)
    let minLuma = 255;
    for (let i = 0; i < out.rgba.length; i += 4) {
      if (out.rgba[i] < minLuma) minLuma = out.rgba[i];
    }
    assert.ok(minLuma < 200, `expected preserved dark staff ink, minLuma=${minLuma}`);
  });

  it('handles bilinear upscaling and 1:1 exact copy paths', () => {
    const srcW = 64;
    const srcH = 64;
    const rgba = new Uint8ClampedArray(srcW * srcH * 4);
    for (let y = 0; y < srcH; y++) {
      for (let x = 0; x < srcW; x++) {
        const idx = (y * srcW + x) * 4;
        rgba[idx] = x * 4;
        rgba[idx + 1] = y * 4;
        rgba[idx + 2] = 128;
        rgba[idx + 3] = 255;
      }
    }

    const exact = cropAndResizeBand(rgba, srcW, srcH, {
      bandIdx: 0,
      y0Px: 16,
      y1Px: 48,
      targetW: 64,
      targetH: 32,
      mode: 'mode_b',
    });
    assert.equal(exact.width, 64);
    assert.equal(exact.height, 32);
    assert.equal(exact.rgba[0], rgba[16 * srcW * 4]);
    assert.equal(exact.rgba[1], rgba[16 * srcW * 4 + 1]);

    const up = cropAndResizeBand(rgba, srcW, srcH, {
      bandIdx: 1,
      y0Px: 0,
      y1Px: 32,
      targetW: 128,
      targetH: 64,
      mode: 'mode_a',
    });
    assert.equal(up.width, 128);
    assert.equal(up.height, 64);
    assert.equal(up.rgba.length, 128 * 64 * 4);
    assert.equal(up.rgba[3], 255);
  });
});

describe('stitchTwoGearBandTokens', () => {
  it('strips redundant page/staff-def headers on bands > 0 and deduplicates overlapping systems', () => {
    const sys1 = ['clef-G2', 'key0', 'time-4/4', '4c', '4d', '4e', '4f', 'bar'];
    const sys2 = ['clef-G2', '4g', '4a', '4b', '4c5', 'bar'];
    const sys2Noisy = ['clef-G2', '4g', '4a', '4b', '4c5', '4d5', 'bar']; // >0.70 sim, slightly longer
    const sys3 = ['clef-G2', '2e5', '2d5', 'bar-light-heavy'];

    const band0 = {
      mode: 'mode_b',
      tokens: [
        '<bos>',
        '<page>',
        '<schema:full>',
        '<staff-def>',
        'lines-5',
        '<sys>',
        ...sys1,
        '<sys>',
        ...sys2,
        '<eos>',
      ],
    };
    const band1 = {
      mode: 'mode_b',
      tokens: [
        '<bos>',
        '<page>',
        '<schema:full>',
        '<staff-def>',
        'lines-5',
        '<sys>',
        ...sys2Noisy,
        '<sys>',
        ...sys3,
        '<eos>',
      ],
    };

    const { tokens, stats } = stitchTwoGearBandTokens([band0, band1]);
    assert.equal(tokens[0], '<bos>');
    assert.equal(tokens[tokens.length - 1], '<eos>');
    assert.equal(stats.bandsRun, 2);
    assert.equal(stats.systemsStitched, 3);
    assert.equal(stats.overlapSysDeduped, 1);
    assert.equal(stats.mode, 'mode_b');

    // Page header tokens appear exactly once
    assert.equal(tokens.filter((t) => t === '<page>').length, 1);
    assert.equal(tokens.filter((t) => t === '<schema:full>').length, 1);
    assert.equal(tokens.filter((t) => t === '<staff-def>').length, 1);
    // Longer version of overlapping sys2 is kept
    assert.ok(tokens.includes('4d5'));
    assert.ok(tokens.includes('bar-light-heavy'));
  });

  it('handles 2-system overlap with midpoint handoff and never falsely dedupes distinct systems', () => {
    const s1 = ['4c', '4d', '4e', '4f', 'bar'];
    const s2 = ['4g', '4a', '4b', '4c5', 'bar'];
    const s3 = ['4d5', '4e5', '4f5', '4g5', 'bar'];
    const s4 = ['2a5', '2b5', 'bar'];

    const res = stitchTwoGearBandTokens([
      { tokens: ['<bos>', ...s1, '<sys>', ...s2, '<sys>', ...s3, '<eos>'], mode: 'uniform' },
      { tokens: ['<bos>', ...s2, '<sys>', ...s3, '<sys>', ...s4, '<eos>'], mode: 'uniform' },
    ]);
    assert.equal(res.stats.systemsStitched, 4);
    assert.equal(res.stats.overlapSysDeduped, 2);
    assert.equal(res.tokens.filter((t) => t === '<sys>').length, 3);
  });
});

describe('runTwoGearDecode', () => {
  it('orchestrates end-to-end Gear-2 decode on dense high-res score and stitches overlapping mock outputs', async () => {
    const nativeImg = makeSyntheticStaffImage({
      width: 900,
      height: 2400,
      spPx: 8,
      numStaves: 20,
      topMargin: 50,
      staffPitchPx: 112,
      lineThickness: 1,
    });

    const calls = [];
    const mockDecode = async (bandImg, meta) => {
      calls.push({
        w: bandImg.width,
        h: bandImg.height,
        scaleId: meta.scaleId,
        bandIdx: meta.bandIdx,
        yRangeNorm: meta.yRangeNorm,
      });
      // Emit two distinct systems per band where consecutive bands share the boundary system
      const sysFor = (id) => [
        `clef-G2`,
        `m${id}_n1`,
        `m${id}_n2`,
        `m${id}_n3`,
        `m${id}_n4`,
        `m${id}_n5`,
        `bar`,
      ];
      const sA = sysFor(meta.bandIdx);
      const sB = sysFor(meta.bandIdx + 1);
      return {
        tokens: ['<bos>', '<page>', '<sys>', ...sA, '<sys>', ...sB, '<eos>'],
      };
    };

    const result = await runTwoGearDecode(
      nativeImg,
      { gear1H: 1408, maxBandW: 2048, maxBandH: 1024 },
      mockDecode
    );

    assert.equal(result.stats.gear, 2);
    assert.equal(result.stats.needsGear2, true);
    assert.ok(calls.length >= 3, `expected >= 3 Gear-2 bands, got ${calls.length}`);
    for (const c of calls) {
      assert.equal(c.scaleId, 1);
      assert.equal(c.w % 16, 0);
      assert.equal(c.h % 16, 0);
      assert.ok(c.w <= 2048 && c.h <= 1024);
    }
    assert.equal(result.tokens[0], '<bos>');
    assert.equal(result.tokens[result.tokens.length - 1], '<eos>');
    assert.equal(result.stats.overlapSysDeduped, calls.length - 1);
    assert.equal(result.stats.systemsStitched, calls.length + 1);
  });

  it('stays in Gear-1 (single pass, scaleId=0) for sparse pages with effectiveSp >= 10.0', async () => {
    const nativeImg = makeSyntheticStaffImage({
      width: 800,
      height: 1200,
      spPx: 14,
      numStaves: 5,
      topMargin: 80,
      staffPitchPx: 200,
      lineThickness: 2,
    });

    const calls = [];
    const result = await runTwoGearDecode(
      nativeImg,
      { gear1H: 1408 },
      async (bandImg, meta) => {
        calls.push(meta);
        return { tokens: ['<bos>', '<page>', '<sys>', 'clef-G2', '4c', 'bar', '<eos>'] };
      }
    );

    assert.equal(result.stats.gear, 1);
    assert.equal(result.stats.needsGear2, false);
    assert.equal(calls.length, 1);
    assert.equal(calls[0].scaleId, 0);
    assert.deepEqual(calls[0].yRangeNorm, [0, 1]);
    assert.equal(result.stats.systemsStitched, 1);
  });
});
