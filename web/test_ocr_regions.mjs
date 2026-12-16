import test from 'node:test';
import assert from 'node:assert/strict';
import {
  emitOcrRegions,
  extractCleanOcrCrop,
} from './ocr_regions.js';

function mock90DegPartLabelOverStaff(spPx = 15.0) {
  const h = 120;
  const w = 240;
  const upright = new Uint8ClampedArray(w * h * 4);
  upright.fill(255);

  const setBlack = (y, x) => {
    const idx = (y * w + x) * 4;
    upright[idx] = 0;
    upright[idx + 1] = 0;
    upright[idx + 2] = 0;
    upright[idx + 3] = 255;
  };

  // 5 horizontal staff lines spaced by spPx
  const baseY = 25;
  for (let k = 0; k < 5; k++) {
    const y0 = Math.round(baseY + k * spPx);
    for (let y = y0; y < y0 + 2; y++) {
      for (let x = 10; x < w - 10; x++) setBlack(y, x);
    }
  }

  // Vertical stem of 't' crossing staff lines (x=80..82, y=18..74)
  for (let y = 18; y < 75; y++) {
    for (let x = 80; x < 83; x++) setBlack(y, x);
  }

  // Crossbar + hyphen mask
  const preserveCoords = [];
  for (let y = 34; y < 36; y++) {
    for (let x = 75; x < 88; x++) {
      setBlack(y, x);
      preserveCoords.push([y, x]);
    }
  }
  for (let y = 50; y < 52; y++) {
    for (let x = 115; x < 124; x++) {
      setBlack(y, x);
      preserveCoords.push([y, x]);
    }
  }

  // Rotate 90 deg CW: (y, x) -> (x, h - 1 - y) into (rotH = w, rotW = h)
  const rotW = h;
  const rotH = w;
  const rotData = new Uint8ClampedArray(rotW * rotH * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const dstY = x;
      const dstX = h - 1 - y;
      const srcIdx = (y * w + x) * 4;
      const dstIdx = (dstY * rotW + dstX) * 4;
      rotData[dstIdx] = upright[srcIdx];
      rotData[dstIdx + 1] = upright[srcIdx + 1];
      rotData[dstIdx + 2] = upright[srcIdx + 2];
      rotData[dstIdx + 3] = upright[srcIdx + 3];
    }
  }

  return {
    image: { data: rotData, width: rotW, height: rotH },
    preserveCoords,
  };
}

test('emitOcrRegions: Gear-2 seam union before class-aware NMS', () => {
  const b1 = { cls: 'lyric_block', orientation_deg: 0, bbox: [0.1, 0.45, 0.8, 0.51], conf: 0.88 };
  const b2 = { cls: 'lyric_block', orientation_deg: 0, bbox: [0.12, 0.49, 0.79, 0.56], conf: 0.85 };
  const regions = emitOcrRegions([b1, b2], [], null);
  assert.equal(regions.length, 1);
  assert.deepEqual(
    regions[0].bbox.map((v) => Number(v.toFixed(6))),
    [0.1, 0.45, 0.8, 0.56],
  );
  assert.equal(regions[0].conf, 0.88);
});

test('extractCleanOcrCrop: rotates 90 deg upright, strips staff lines, preserves crossbars & stems', () => {
  const { image, preserveCoords } = mock90DegPartLabelOverStaff(15.0);
  const cleaned = extractCleanOcrCrop(image, { orientation_deg: 90 }, 15.0, {
    combConf: 0.8,
    expectedPreserveCoords: preserveCoords,
  });
  assert.equal(cleaned.upright_deg, 0);
  assert.equal(cleaned.staff_lines_removed, true);
  assert.equal(cleaned.width, 240);
  assert.equal(cleaned.height, 120);
  assert.equal(cleaned.crossbar_pixels_preserved, cleaned.expected_crossbar_pixels);
  assert.ok(cleaned.expected_crossbar_pixels > 0);

  // Staff line at y=25, x=150..199 should be erased (white)
  let sumStaff = 0;
  for (let x = 150; x < 200; x++) {
    sumStaff += cleaned.data[(25 * cleaned.width + x) * 4];
  }
  assert.ok(sumStaff / 50 > 240);

  // Stem crossing staff line at y=25, x=80..82 should remain dark
  let sumStem = 0;
  for (let x = 80; x < 83; x++) {
    sumStem += cleaned.data[(25 * cleaned.width + x) * 4];
  }
  assert.ok(sumStem / 3 < 50);
});

test('emitOcrRegions: Layer-3 dedup & lyrics-free lyric_block verse partitioning', () => {
  const tokens = [
    'clef-G-2', 'time-4-4',
    'quarter', 'C', '4',
    'quarter', 'D', '4',
    'half', 'E', '4',
    'bar',
    '<tempo>', 'Allegro', '</text_span>',
    '<dir>', '@0', 'con sord.', '</text_span>',
    '<sys_lyr>', 'v1', '@0', 'lyr-beg', '@1', 'lyr-mid', '@2', 'lyr-end', '</text_span>',
    '<sys_lyr>', 'v=2', '@0', 'IgnoredWord', 'lyr-beg', '@1', 'lyr-ext', '@2', 'Stray', '</text_span>',
  ];
  const caXyStats = {
    notes: {
      0: { E_x: 0.20, E_y: 0.30, staff_index: 0, system_index: 0, measure: 1, beat_num: 0, beat_den: 1 },
      1: { E_x: 0.35, E_y: 0.30, staff_index: 0, system_index: 0, measure: 1, beat_num: 1, beat_den: 1 },
      2: { E_x: 0.55, E_y: 0.30, staff_index: 0, system_index: 0, measure: 1, beat_num: 2, beat_den: 1 },
    },
    spans: {
      0: { norm_bbox: [0.15, 0.18, 0.32, 0.23] },
      1: { norm_bbox: [0.18, 0.24, 0.34, 0.28] },
      2: { norm_bbox: [0.18, 0.34, 0.60, 0.38] },
      3: { norm_bbox: [0.18, 0.39, 0.60, 0.43] },
    },
  };
  const headBoxes = [
    { cls: 'verbal_directive_comment', orientation_deg: 0, bbox: [0.17, 0.235, 0.35, 0.285], conf: 0.91 },
    { cls: 'lyric_block', orientation_deg: 0, bbox: [0.18, 0.34, 0.60, 0.38], conf: 0.92, omr_draft: 'ForbiddenDraft' },
    { cls: 'page_number', orientation_deg: 0, bbox: [0.90, 0.02, 0.95, 0.05], conf: 0.96 },
  ];

  const regions = emitOcrRegions(headBoxes, tokens, caXyStats);
  assert.equal(regions.length, 5);
  const dirs = regions.filter((r) => r.cls === 'verbal_directive_comment');
  assert.equal(dirs.length, 1);
  assert.equal(dirs[0].omr_draft, 'con sord.');

  const lyrics = regions.filter((r) => r.cls === 'lyric_block');
  assert.equal(lyrics.length, 2);
  for (const lyr of lyrics) {
    assert.equal('omr_draft' in lyr, false, 'lyric_block must never emit omr_draft');
    for (const syl of lyr.musical_anchor.syllables) {
      assert.equal('omr_draft' in syl, false, 'lyric_block syllable must never emit omr_draft');
    }
  }
  const v1 = lyrics.find((r) => r.musical_anchor.verse === 1);
  assert.deepEqual(
    v1.musical_anchor.syllables.map((s) => s.syllable_affix),
    ['begin', 'middle', 'end'],
  );
  const v2 = lyrics.find((r) => r.musical_anchor.verse === 2);
  assert.deepEqual(
    v2.musical_anchor.syllables.map((s) => s.syllable_affix),
    ['begin', 'single', 'single'],
  );
  const pageNums = regions.filter((r) => r.cls === 'page_number');
  assert.equal(pageNums.length, 1);
  assert.equal(pageNums[0].is_boilerplate, true);
});
