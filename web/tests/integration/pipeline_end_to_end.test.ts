import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';

import {
  detectStaffOrientation,
  applyVerticalDewarpToRgba,
  stitchBekernFullPages,
} from '../../orientation.js';
import {
  truncateDuplicateTrailingSystems,
  filterAllRestSystems,
  stripSysLyrTextTokens,
} from '../../decode_guards.js';
import {
  findBrokenMeterBars,
  repairBrokenBarsHighRes,
  sanitizeDecodedBekernTokens,
} from '../../bar_repair.js';
import {
  sanitizeBekernForMscz,
  compileBekernWithFallback,
} from '../../worker.js';
import { combineMusicXmlParts } from '../../score_combiner.js';
import {
  initMsczWasm,
  bekernToMsczAndMusicXml,
  musicXmlToMscz,
  validateBekernSyntax,
} from '../../wasm/mscz_wasm.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WASM_PATH = path.resolve(__dirname, '../../wasm/mscz_wasm.wasm');

interface SyntheticPageOpts {
  width: number;
  height: number;
  nStaves?: number;
  curveAmpPx?: number;
  sideways?: boolean;
}

/**
 * Generates an RGBA page with 5-line staves (optionally bowed vertically or rotated 90 deg).
 */
function makeSyntheticScorePage({
  width,
  height,
  nStaves = 2,
  curveAmpPx = 0,
  sideways = false,
}: SyntheticPageOpts): { rgba: Uint8ClampedArray; gray: Uint8Array } {
  const rgba = new Uint8ClampedArray(width * height * 4);
  rgba.fill(245);
  for (let i = 3; i < rgba.length; i += 4) rgba[i] = 255;

  const setPixel = (x: number, y: number, val: number) => {
    if (x < 0 || x >= width || y < 0 || y >= height) return;
    const p = (y * width + x) * 4;
    rgba[p] = val;
    rgba[p + 1] = val;
    rgba[p + 2] = val;
    rgba[p + 3] = 255;
  };

  if (sideways) {
    const yStart = Math.floor(height * 0.08);
    const yEnd = Math.ceil(height * 0.92);
    const sp = Math.max(6, Math.round(width * 0.02));
    const sysPitch = Math.floor((width * 0.72) / nStaves);
    const xMargin = Math.floor(width * 0.14);
    for (let s = 0; s < nStaves; s++) {
      const xBase = xMargin + s * sysPitch;
      for (let y = yStart; y < yEnd; y++) {
        for (let line = 0; line < 5; line++) {
          const xCenter = Math.round(xBase + line * sp);
          setPixel(xCenter, y, 25);
          setPixel(xCenter + 1, y, 25);
        }
      }
    }
  } else {
    const xStart = Math.floor(width * 0.06);
    const xEnd = Math.ceil(width * 0.94);
    const sp = Math.max(6, Math.round(height * 0.018));
    const sysPitch = Math.floor((height * 0.72) / nStaves);
    const yMargin = Math.floor(height * 0.14);
    for (let s = 0; s < nStaves; s++) {
      const yBase = yMargin + s * sysPitch;
      for (let x = xStart; x < xEnd; x++) {
        const u = (x - width * 0.5) / (width * 0.44);
        const dy = curveAmpPx * (u * u - 0.35);
        for (let line = 0; line < 5; line++) {
          const yCenter = Math.round(yBase + line * sp + dy);
          setPixel(x, yCenter, 25);
          setPixel(x, yCenter + 1, 25);
        }
      }
    }
  }

  const gray = new Uint8Array(width * height);
  for (let i = 0; i < width * height; i++) {
    const p = i * 4;
    gray[i] = (0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2]) | 0;
  }
  return { rgba, gray };
}

function assertValidMsczZip(bytes: Uint8Array): void {
  expect(bytes).toBeInstanceOf(Uint8Array);
  expect(bytes.byteLength).toBeGreaterThan(100);
  // ZIP magic 'PK\x03\x04'
  expect(bytes[0]).toBe(0x50);
  expect(bytes[1]).toBe(0x4b);
  expect(bytes[2]).toBe(0x03);
  expect(bytes[3]).toBe(0x04);
}

describe('End-to-End OMR Pipeline Integration (orientation -> guards -> repair -> WASM -> combiner)', () => {
  beforeEach(async () => {
    const wasmBytes = fs.readFileSync(WASM_PATH);
    await initMsczWasm(wasmBytes);
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('executes full page orientation/dewarp -> multi-page stitch -> decode guards -> bar repair -> real mscz-rs WASM compilation', async () => {
    // 1. Orientation check (upright vs sideways) + Vertical Staff Dewarp
    const sidewaysPage = makeSyntheticScorePage({ width: 256, height: 320, nStaves: 2, sideways: true });
    const sidewaysRes = detectStaffOrientation(sidewaysPage.gray, 256, 320);
    expect(sidewaysRes.isSideways).toBe(true);
    expect(sidewaysRes.suggestedRotationCw).toBe(90);

    const uprightCurved = makeSyntheticScorePage({
      width: 320,
      height: 320,
      nStaves: 2,
      curveAmpPx: 8,
      sideways: false,
    });
    const uprightRes = detectStaffOrientation(uprightCurved.gray, 320, 320);
    expect(uprightRes.isSideways).toBe(false);
    expect(uprightRes.suggestedRotationCw).toBe(0);

    const dewarped = applyVerticalDewarpToRgba(uprightCurved.rgba, 320, 320);
    expect(dewarped.skipped).toBe(false);
    expect(dewarped.peakToPeakPx).toBeGreaterThan(1);
    expect(dewarped.rgba.length).toBe(320 * 320 * 4);

    // Flat page auto-skips with zero pixel mutation
    const flatPage = makeSyntheticScorePage({ width: 256, height: 256, nStaves: 2, curveAmpPx: 0 });
    const flatDewarp = applyVerticalDewarpToRgba(flatPage.rgba, 256, 256);
    expect(flatDewarp.skipped).toBe(true);
    expect(flatDewarp.rgba).toBe(flatPage.rgba);

    // 2. Multi-page full-schema stitch + Decode Guards
    // Page 1 has 2 systems (System 1 Bar 1 is underfilled: 3 beats in 4/4, plus hallucinated trailing duplicate & all-rest tail)
    // Page 2 repeats <schema:full> and <score_meta> which stitchBekernFullPages must strip.
    const page1Raw = [
      '<schema:full>',
      '<score_meta>', '<title>', 'Etude', '</text_span>', '</score_meta>',
      'clef-G-2', 'key+0', 'time-4-4',
      'quarter', 'C', '4', 'quarter', 'D', '4', 'quarter', 'E', '4', 'quarter', 'F', '4', 'bar',
      'quarter', 'G', '4', 'quarter', 'A', '4', 'quarter', 'B', '4', 'quarter', 'C', '5', 'bar',
      '<sys_lyr>', 'v=1', '@0', 'invented', '@1', 'lyric', '</text_span>',
      '<sys>',
      'clef-G-2', 'key+0', 'time-4-4',
      'half', 'E', '4', 'half', 'F', '4', 'bar',
      // Broken bar (3 beats in 4/4 -> underfill!)
      'quarter', 'G', '4', 'quarter', 'A', '4', 'quarter', 'B', '4', 'bar',
      // Hallucinated duplicate trailing copy of system 1
      '<sys>',
      'clef-G-2', 'key+0', 'time-4-4',
      'half', 'E', '4', 'half', 'F', '4', 'bar',
      'quarter', 'G', '4', 'quarter', 'A', '4', 'quarter', 'B', '4', 'bar',
      // Hallucinated trailing all-rest system
      '<sys>',
      'clef-G-2', 'key+0', 'time-4-4',
      'whole', 'rest', 'bar',
      'whole', 'rest', 'bar',
    ].join(' ');

    const page2Raw = [
      '<schema:full>',
      '<score_meta>', '<title>', 'Etude', '</text_span>', '</score_meta>',
      'clef-G-2', 'key+0', 'time-4-4',
      'whole', 'C', '5', 'bar-light-heavy',
      // Post-final loop (>= 2 duplicate/rest bars after bar-light-heavy) to be truncated
      'whole', 'rest', 'bar',
      'whole', 'rest', 'bar',
    ].join(' ');

    const stitchedStr = stitchBekernFullPages([page1Raw, page2Raw]);
    expect(stitchedStr).toContain('<page>');
    // Page 2 duplicate <schema:full> and <score_meta> stripped
    expect(stitchedStr.match(/<schema:full>/g)?.length).toBe(1);
    expect(stitchedStr.match(/<score_meta>/g)?.length).toBe(1);

    // Strip OMR lyric text while keeping structural anchors (<sys_lyr> v=1 @0 @1 </text_span>)
    const afterLyrStrip = stripSysLyrTextTokens(stitchedStr.split(/\s+/));
    expect(afterLyrStrip).not.toContain('invented');
    expect(afterLyrStrip).not.toContain('lyric');
    expect(afterLyrStrip).toContain('v=1');
    expect(afterLyrStrip).toContain('@0');
    expect(afterLyrStrip).toContain('@1');

    // Run guards on Page 1 separately before page-level repair (expected 2 systems on Page 1)
    const p1Toks = stripSysLyrTextTokens(page1Raw.split(/\s+/));
    const afterRestFilter = filterAllRestSystems(p1Toks, { expectedSysCount: 3 });
    expect(afterRestFilter.droppedSystems).toBe(1);

    const afterDupGuard = truncateDuplicateTrailingSystems(afterRestFilter.tokens, {
      expectedSysCount: 2,
    });
    expect(afterDupGuard.droppedSystems).toBe(1);

    // 3. Broken meter detection + High-Res System-Band Repair on dewarped RGBA
    const brokenBefore = findBrokenMeterBars(afterDupGuard.tokens);
    expect(brokenBefore.length).toBe(1);
    expect(brokenBefore[0]).toMatchObject({
      sysIdx: 1,
      barIdx: 1,
      reason: 'underfill',
      actualBeats: 3,
      expectedBeats: 4,
    });

    const decodeBandSpy = vi.fn(async (band: { width: number; height: number; rgba: Uint8ClampedArray }) => {
      expect(band.width).toBeGreaterThan(0);
      expect(band.height).toBeGreaterThan(0);
      expect(band.rgba.length).toBe(band.width * band.height * 4);
      // High-res re-decode recovers the missing 4th quarter note in bar 1
      return [
        'clef-G-2', 'key+0', 'time-4-4',
        'half', 'E', '4', 'half', 'F', '4', 'bar',
        'quarter', 'G', '4', 'quarter', 'A', '4', 'quarter', 'B', '4', 'quarter', 'C', '5', 'bar',
      ];
    });

    const repaired = await repairBrokenBarsHighRes(
      afterDupGuard.tokens,
      { rgba: dewarped.rgba, width: dewarped.width, height: dewarped.height },
      [[0.10, 0.45], [0.50, 0.88]],
      decodeBandSpy,
      { estSpPx: 8, targetSpPx: 16 },
    );
    expect(decodeBandSpy).toHaveBeenCalledTimes(1);
    expect(repaired.stats.brokenFound).toBe(1);
    expect(repaired.stats.barsRepaired).toBe(1);
    expect(findBrokenMeterBars(repaired.tokens)).toEqual([]);

    // 4. Post-decode sanitize (truncates post-final loop on page 2) + stitch
    const p2San = sanitizeDecodedBekernTokens(page2Raw.split(/\s+/));
    expect(p2San.stats.postFinalTruncated).toBe(1);
    expect(p2San.tokens[p2San.tokens.length - 1]).toBe('bar-light-heavy');

    const finalStitched = stitchBekernFullPages([
      repaired.tokens.join(' '),
      p2San.tokens.join(' '),
    ]);

    // 5. Compile through worker.sanitizeBekernForMscz + compileBekernWithFallback using REAL mscz_wasm
    const sanitizedForMscz = sanitizeBekernForMscz(finalStitched, { bekernFull: false });
    expect(sanitizedForMscz).not.toContain('<schema:full>');
    expect(sanitizedForMscz).not.toContain('<score_meta>');
    expect(sanitizedForMscz).not.toContain('<sys_lyr>');
    expect(validateBekernSyntax(sanitizedForMscz)).toBe(true);

    const compiled = compileBekernWithFallback(finalStitched, 'Etude in C', {
      validateSyntax: validateBekernSyntax,
      toMsczAndMusicXml: bekernToMsczAndMusicXml,
    });
    expect(compiled.usedFallback).toBe(false);
    expect(compiled.droppedMeasures).toBe(0);
    assertValidMsczZip(compiled.msczBytes);
    expect(compiled.musicXml).toContain('<score-partwise version="3.1">');
    expect(compiled.musicXml).toContain('Etude in C');
  });

  it('recovers via compileBekernWithFallback and combines multi-part WASM MusicXML into a single .mscz full score', () => {
    // Part 1 (Flute): System 0 valid, System 1 intentionally malformed so fallback drops System 1
    const fluteRaw = [
      '<bos>',
      'clef-G-2', 'key+0', 'time-4-4',
      'quarter', 'C', '5', 'quarter', 'D', '5', 'quarter', 'E', '5', 'quarter', 'F', '5', 'bar',
      'half', 'G', '5', 'half', 'E', '5', 'bar',
      '<sys>',
      'clef-G-2', 'key+0', 'time-4-4', 'tup-open', '3', ':', '2', 'quarter', 'C', '5', 'bar',
      '<eos>',
    ].join(' ');

    const warnSpy = vi.fn();
    const fluteCompiled = compileBekernWithFallback(fluteRaw, 'Flute', {
      onWarn: warnSpy,
      validateSyntax: validateBekernSyntax,
      toMsczAndMusicXml: bekernToMsczAndMusicXml,
    });
    expect(warnSpy).toHaveBeenCalled();
    expect(fluteCompiled.usedFallback).toBe(true);
    expect(fluteCompiled.droppedMeasures).toBeGreaterThanOrEqual(1);
    assertValidMsczZip(fluteCompiled.msczBytes);

    // Part 2 (Cello): 1 valid measure (4/4) -> combiner pads it to match Flute's 2 measures
    const celloRaw = 'clef-F-4 key+0 time-4-4 whole C 3 bar';
    const celloCompiled = compileBekernWithFallback(celloRaw, 'Cello', {
      validateSyntax: validateBekernSyntax,
      toMsczAndMusicXml: bekernToMsczAndMusicXml,
    });
    expect(celloCompiled.usedFallback).toBe(false);

    // Combine MusicXML parts & compile combined score back to .mscz via REAL WASM
    const combined = combineMusicXmlParts(
      [
        { name: 'Flute', musicXml: fluteCompiled.musicXml },
        { name: 'Cello', musicXml: celloCompiled.musicXml },
      ],
      { title: 'Chamber Duo' },
    );

    expect(combined.partCount).toBe(2);
    expect(combined.totalStaves).toBe(2);
    expect(combined.maxMeasures).toBe(2);
    expect(combined.partSummaries[0]).toMatchObject({ id: 'P1', name: 'Flute', paddedMeasures: 0 });
    expect(combined.partSummaries[1]).toMatchObject({ id: 'P2', name: 'Cello', paddedMeasures: 1 });
    expect(combined.musicXml).toContain('<work-title>Chamber Duo</work-title>');
    expect(combined.musicXml).toContain('<part-name>Flute</part-name>');
    expect(combined.musicXml).toContain('<part-name>Cello</part-name>');

    const fullScoreMscz = musicXmlToMscz(combined.musicXml, 'Chamber Duo');
    assertValidMsczZip(fullScoreMscz);
  });

  it('preserves distinct strophic systems when sysYCentroids separate them during duplicate guard', () => {
    const sys = ['clef-G-2', 'key+0', 'time-4-4', 'quarter', 'C', '4', 'quarter', 'D', '4', 'quarter', 'E', '4', 'quarter', 'F', '4', 'bar'];
    const tokens = [...sys, '<sys>', ...sys];
    const guarded = truncateDuplicateTrailingSystems(tokens, {
      sysYCentroids: [0.25, 0.72],
      minSysYGap: 0.06,
    });
    expect(guarded.droppedSystems).toBe(0);
    expect(guarded.tokens).toEqual(tokens);
  });
});
