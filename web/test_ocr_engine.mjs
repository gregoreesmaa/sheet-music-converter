import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  buildCtcDict,
  ctcGreedyDecode,
  computeDetDims,
  preprocessDetImage,
  preprocessRecCrop,
  extractDbNetBoxes,
  normalizeHarmChordCandidate,
  validateOcrTextForTag,
  refineBekernWithOcrJs,
} from './ocr_engine.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

test('buildCtcDict builds RapidOCR blank + dict + space table', () => {
  const dict = buildCtcDict('A\nB\nC\n');
  assert.deepEqual(dict, ['blank', 'A', 'B', 'C', ' ']);

  // Verify staged web/models/ocr/dict.txt and manifest.json match PP-OCRv6_small (18710 classes)
  const stagedDir = path.join(__dirname, 'models', 'ocr');
  const manifest = JSON.parse(fs.readFileSync(path.join(stagedDir, 'manifest.json'), 'utf8'));
  assert.equal(manifest.det_model, 'PP-OCRv6_det_small');
  assert.equal(manifest.rec_model, 'PP-OCRv6_rec_small');
  assert.equal(manifest.det_max_side, 1536);
  assert.equal(manifest.rec_height, 48);
  assert.equal(manifest.det.output_name, 'fetch_name_0');
  assert.equal(manifest.det.max_side_len, 1536);
  assert.equal(manifest.det.box_thresh, 0.4);
  assert.equal(manifest.det.min_size, 2);
  assert.equal(manifest.rec.num_classes, 18710);

  const stagedPath = path.join(stagedDir, manifest.rec.dict_file || 'dict.txt');
  const stagedDict = buildCtcDict(fs.readFileSync(stagedPath, 'utf8'));
  assert.equal(stagedDict.length, 18710);
  assert.equal(stagedDict[0], 'blank');
  assert.equal(stagedDict[18709], ' ');
  assert.ok(stagedDict.includes('\u2206'), 'PP-OCRv6 dict must contain U+2206 (∆)');
  assert.ok(stagedDict.includes('\u0394'), 'PP-OCRv6 dict must contain U+0394 (Δ)');
});

test('ctcGreedyDecode collapses repeats, respects blank separation, and averages conf', () => {
  const charList = ['blank', 'A', 'l', 'e', 'g', 'r', 'o', ' '];
  // Sequence: A A blank l l blank l e g r o  -> "Allegro"
  const seq = [1, 1, 0, 2, 2, 0, 2, 3, 4, 5, 6];
  const T = seq.length;
  const C = charList.length;
  const probs = new Float32Array(T * C).fill(0.01);
  for (let t = 0; t < T; t++) {
    probs[t * C + seq[t]] = 0.9;
  }
  const res = ctcGreedyDecode(probs, T, C, charList);
  assert.equal(res.text, 'Allegro');
  assert.ok(Math.abs(res.conf - 0.9) < 1e-5, `expected conf ~0.9, got ${res.conf}`);
});

test('extractDbNetBoxes detects multiple text blobs, expands unclip, and filters low scores', () => {
  const detW = 64;
  const detH = 64;
  const probMap = new Float32Array(detW * detH);

  // Blob 1: high-confidence title at top (x=20..44, y=6..12)
  for (let y = 6; y <= 12; y++) {
    for (let x = 20; x <= 44; x++) {
      probMap[y * detW + x] = 0.92;
    }
  }
  // Blob 2: high-confidence part name at left (x=4..16, y=28..34)
  for (let y = 28; y <= 34; y++) {
    for (let x = 4; x <= 16; x++) {
      probMap[y * detW + x] = 0.85;
    }
  }
  // Blob 3: low-score noise blob (prob=0.35 > thresh=0.3 but < boxThresh=0.5)
  for (let y = 48; y <= 54; y++) {
    for (let x = 30; x <= 42; x++) {
      probMap[y * detW + x] = 0.35;
    }
  }

  const boxes = extractDbNetBoxes(probMap, detW, detH, 640, 640, {
    thresh: 0.3,
    boxThresh: 0.5,
    unclipRatio: 1.6,
    useDilation: false,
  });

  assert.equal(boxes.length, 2, 'should keep 2 high-score boxes and drop low-score noise');
  // Reading order: top blob first, then lower blob
  assert.ok(boxes[0].normBbox[1] < boxes[1].normBbox[1]);
  // Unclip expansion should expand beyond raw [200, 60, 450, 130]
  assert.ok(boxes[0].bbox[0] < 200);
  assert.ok(boxes[0].bbox[2] > 450);
  assert.ok(boxes[0].detScore >= 0.9);
  assert.ok(boxes[1].detScore >= 0.8);
});

test('preprocessDetImage and preprocessRecCrop produce valid BGR normalized tensors', () => {
  const { detW, detH } = computeDetDims(1500, 2000);
  assert.equal(detW % 32, 0);
  assert.equal(detH % 32, 0);
  assert.ok(Math.max(detW, detH) <= 1536);
  assert.ok(Math.max(detW, detH) >= 1472);

  // Solid red pixel RGBA image (R=255, G=0, B=0) -> BGR normalized [-1, -1, +1]
  const w = 64;
  const h = 64;
  const rgba = new Uint8Array(w * h * 4);
  for (let i = 0; i < w * h; i++) {
    rgba[i * 4] = 255;
    rgba[i * 4 + 1] = 0;
    rgba[i * 4 + 2] = 0;
    rgba[i * 4 + 3] = 255;
  }
  const det = preprocessDetImage({ format: 'rgba', data: rgba, width: w, height: h }, { maxSideLen: 64 });
  assert.deepEqual(det.dims, [1, 3, 64, 64]);
  const hw = 64 * 64;
  assert.ok(Math.abs(det.data[0] - -1.0) < 1e-4, 'B channel should be -1');
  assert.ok(Math.abs(det.data[hw] - -1.0) < 1e-4, 'G channel should be -1');
  assert.ok(Math.abs(det.data[2 * hw] - 1.0) < 1e-4, 'R channel should be +1');

  const rec = preprocessRecCrop({ format: 'rgba', data: rgba, width: w, height: h }, [0, 0, 32, 16]);
  assert.equal(rec.dims[1], 3);
  assert.equal(rec.dims[2], 48);
  assert.equal(rec.dims[3] % 8, 0);
});

test('validateOcrTextForTag enforces One-Way OMR->OCR boundary and rejects noise', () => {
  assert.equal(validateOcrTextForTag('<dir>', 'Allegro'), true);
  assert.equal(validateOcrTextForTag('<dir>', 'mf'), false);
  assert.equal(validateOcrTextForTag('<dir>', 'sfz'), false);
  assert.equal(validateOcrTextForTag('<reh>', 'mf'), false);
  assert.equal(validateOcrTextForTag('<reh>', 'A'), true);
  assert.equal(validateOcrTextForTag('<tempo>', '= 120'), true);
  assert.equal(validateOcrTextForTag('<part_name>', 'Flute'), true);
  assert.equal(validateOcrTextForTag('<part_name>', 'Copyright 1998'), false);
  assert.equal(validateOcrTextForTag('<sys_lyr>', '12.'), false);
  assert.equal(validateOcrTextForTag('<sys_lyr>', 'x02210'), false);
  assert.equal(validateOcrTextForTag('<sys_lyr>', 'Morgen'), true);

  // Jazz chords: U+2206 (∆), U+0394 (Δ), ♭/♯/ø/°, and whitespace-collapsed short candidates
  for (const chord of ['Bb\u22067', 'Ebm(\u22067)', 'Eb\u22069', 'Bb 6', 'Eb m(\u22067)', 'C\u266d7', 'F\u266fm7', 'D\u00f87', 'C\u00b07', 'Fm7/Bb']) {
    assert.equal(validateOcrTextForTag('<harm>', chord), true, `expected valid <harm>: ${chord}`);
  }
  assert.equal(normalizeHarmChordCandidate('Bb 6'), 'Bb6');
  assert.equal(normalizeHarmChordCandidate('Eb m(\u22067)'), 'Ebm(\u22067)');
  assert.equal(validateOcrTextForTag('<harm>', 'C major'), false);
  assert.equal(validateOcrTextForTag('<harm>', 'Allegro'), false);
});

test('refineBekernWithOcrJs collapses whitespace in <harm> chords and preserves U+2206', () => {
  const tokens = [
    '<schema:full>',
    'clef-G-2', 'key+0', 'time-4-4',
    '<harm>', '@0', 'Bb', '</text_span>',
    '<harm>', '@2', 'Eb', '</text_span>',
    'quarter', 'C', '4', 'quarter', 'D', '4', 'quarter', 'E', '4', 'quarter', 'F', '4', 'bar',
  ];
  const detections = [
    { normBbox: [0.14, 0.18, 0.24, 0.24], text: 'Bb 6', conf: 0.95 },
    { normBbox: [0.56, 0.18, 0.70, 0.24], text: 'Eb m(\u22067)', conf: 0.94 },
  ];
  const { tokens: out, stats } = refineBekernWithOcrJs(tokens, detections);
  const joined = out.join(' ');
  assert.equal(stats.spansFilled, 2);
  assert.ok(joined.includes('<harm> @0 Bb6 </text_span>'), joined);
  assert.ok(joined.includes('<harm> @2 Ebm(\u22067) </text_span>'), joined);
});

test('refineBekernWithOcrJs fills <title>, <part_name>, <dir>, <sys_lyr> and preserves closed-set dyn-*', () => {
  const tokens = [
    '<schema:full>',
    '<title>', '</text_span>',
    '<part_name>', '</text_span>',
    'clef-G-2', 'key+0', 'time-4-4',
    '<dir>', '@0', '</text_span>',
    'dyn-f', 'quarter', 'C', '4', 'quarter', 'D', '4', 'quarter', 'E', '4', 'quarter', 'F', '4', 'bar',
    '<sys_lyr>', 'v=1', '@0', 'lyr-beg', '@1', 'lyr-end', '@2', '@3', '</text_span>',
  ];

  const detections = [
    { normBbox: [0.35, 0.04, 0.65, 0.09], text: 'Partita Study', conf: 0.96 },
    { normBbox: [0.03, 0.28, 0.14, 0.34], text: 'Flute', conf: 0.94 },
    { normBbox: [0.16, 0.22, 0.30, 0.27], text: 'Allegro', conf: 0.93 },
    { normBbox: [0.12, 0.50, 0.14, 0.53], text: '12', conf: 0.99 }, // bare measure num -> ignored
    { normBbox: [0.18, 0.55, 0.42, 0.61], text: 'Mor-gen', conf: 0.92 },
    { normBbox: [0.46, 0.55, 0.72, 0.61], text: 'licht schön', conf: 0.91 },
  ];

  const { tokens: out, stats } = refineBekernWithOcrJs(tokens, detections);
  const joined = out.join(' ');

  assert.equal(stats.spansFilled, 4);
  assert.equal(stats.lyricSpansOmitted, 0);
  assert.ok(joined.includes('<title> Partita Study </text_span>'), joined);
  assert.ok(joined.includes('<part_name> Flute </text_span>'), joined);
  assert.ok(joined.includes('<dir> @0 Allegro </text_span>'), joined);
  assert.ok(joined.includes('dyn-f'), 'closed-set dyn-f must remain untouched');
  assert.ok(
    joined.includes('<sys_lyr> v=1 @0 lyr-beg Mor @1 lyr-end gen @2 licht @3 schön </text_span>'),
    joined,
  );
});

test('refineBekernWithOcrJs omits lyric text cleanly when OCR finds no lyrics (Always-OCR)', () => {
  const tokens = [
    '<schema:full>',
    'clef-G-2', 'quarter', 'C', '4', 'quarter', 'D', '4', 'bar',
    '<sys_lyr>', 'v=1', '@0', 'hallucinated', '@1', 'word', '</text_span>',
  ];

  const { tokens: out, stats } = refineBekernWithOcrJs(tokens, []);
  const joined = out.join(' ');
  assert.equal(stats.spansFilled, 0);
  assert.equal(stats.lyricSpansOmitted, 1);
  assert.ok(joined.includes('<sys_lyr> v=1 @0 @1 </text_span>'), joined);
  assert.ok(!joined.includes('hallucinated'));
  assert.ok(!joined.includes('word'));
});
