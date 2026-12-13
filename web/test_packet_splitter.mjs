import test from 'node:test';
import assert from 'node:assert/strict';
import {
  splitAndStitchPacketPages,
  computeSplitF1,
} from './packet_splitter.js';

function makeFeature(seed, dim = 64) {
  let s = seed >>> 0;
  const next = () => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    return (s / 4294967296) * 2 - 1;
  };
  const arr = new Float32Array(dim);
  let norm = 0;
  for (let i = 0; i < dim; i++) {
    arr[i] = next();
    norm += arr[i] * arr[i];
  }
  norm = Math.sqrt(norm) + 1e-8;
  for (let i = 0; i < dim; i++) arr[i] /= norm;
  return arr;
}

function makePerturbedFeature(base, noise = 0.12, seed = 99) {
  const n = makeFeature(seed, base.length);
  const arr = new Float32Array(base.length);
  let norm = 0;
  for (let i = 0; i < base.length; i++) {
    arr[i] = base[i] + noise * n[i];
    norm += arr[i] * arr[i];
  }
  norm = Math.sqrt(norm) + 1e-8;
  for (let i = 0; i < base.length; i++) arr[i] /= norm;
  return arr;
}

test('splitAndStitchPacketPages: Review Focus #2 multi-movement internal TACET + standalone tacet_sheet', async () => {
  const workTitle = makeFeature(100);
  const workTitleMvt3 = makePerturbedFeature(workTitle, 0.12, 101);
  const workTitleCl2 = makePerturbedFeature(workTitle, 0.10, 102);

  const packetPages = [
    // Page 0: Flute 1 Mvt I
    {
      staff_count: 4, sp_px: 12.0, sys1_y0: 0.22,
      prose_boxes: [
        { cls: 'title', bbox: [0.25, 0.04, 0.75, 0.11], conf: 0.92, orientation_deg: 0 },
        { cls: 'part_label', bbox: [0.04, 0.04, 0.18, 0.08], conf: 0.94, orientation_deg: 0, text: 'Flute 1' },
      ],
      title_feature: workTitle,
      part_label_text: 'Flute 1',
      has_opening_bar1_time: true,
      last_bar: 'bar-light-heavy',
      measure_count: 32,
    },
    // Page 1: Internal TACET (Flute 1)
    {
      staff_count: 0, sp_px: 12.0,
      prose_boxes: [
        { cls: 'part_label', bbox: [0.04, 0.04, 0.18, 0.08], conf: 0.90, orientation_deg: 0, text: 'Flute 1' },
        { cls: 'verbal_directive_comment', bbox: [0.35, 0.45, 0.65, 0.55], conf: 0.88, orientation_deg: 0, text: 'TACET' },
      ],
      pdf_text_lines: ['Flute 1', 'II. Adagio', 'TACET'],
      part_label_text: 'Flute 1',
    },
    // Page 2: Flute 1 Mvt III (Movement header + same part_label + title ROI cos >= 0.70 -> MUST NOT SPLIT)
    {
      staff_count: 4, sp_px: 12.0, sys1_y0: 0.20,
      prose_boxes: [
        { cls: 'title', bbox: [0.28, 0.05, 0.72, 0.11], conf: 0.85, orientation_deg: 0 },
        { cls: 'part_label', bbox: [0.04, 0.04, 0.18, 0.08], conf: 0.91, orientation_deg: 0, text: 'Flute 1' },
      ],
      title_feature: workTitleMvt3,
      part_label_text: 'Flute 1',
      has_opening_bar1_time: true,
      last_bar: 'bar-light-heavy',
      measure_count: 28,
    },
    // Page 3: Clarinet 1 standalone scanned tacet_sheet
    {
      staff_count: 0, sp_px: 12.0,
      prose_boxes: [
        { cls: 'part_label', bbox: [0.04, 0.04, 0.22, 0.08], conf: 0.93, orientation_deg: 0, text: 'Clarinet 1' },
        { cls: 'verbal_directive_comment', bbox: [0.36, 0.44, 0.64, 0.54], conf: 0.86, orientation_deg: 0 },
      ],
      title_feature: workTitle,
      part_label_text: 'Clarinet 1',
    },
    // Page 4: Clarinet 2 cover page
    {
      staff_count: 0, sp_px: 12.0,
      prose_boxes: [
        { cls: 'title', bbox: [0.22, 0.18, 0.78, 0.28], conf: 0.91, orientation_deg: 0 },
        { cls: 'part_label', bbox: [0.35, 0.35, 0.65, 0.41], conf: 0.89, orientation_deg: 0, text: 'Clarinet 2' },
      ],
      title_feature: workTitleCl2,
      part_label_text: 'Clarinet 2',
    },
    // Page 5: Clarinet 2 music page
    {
      staff_count: 4, sp_px: 12.0, sys1_y0: 0.10,
      prose_boxes: [],
      has_opening_bar1_time: true,
      last_bar: 'bar-light-heavy',
      measure_count: 40,
    },
    // Page 6: trailing EOF ads
    {
      staff_count: 0, sp_px: 12.0,
      prose_boxes: [
        { cls: 'copyright_footer', bbox: [0.1, 0.85, 0.9, 0.95], conf: 0.80, orientation_deg: 0 },
      ],
    },
  ];

  const resp = await splitAndStitchPacketPages(packetPages);
  const docs = resp.documents;
  assert.equal(docs.length, 3);
  assert.deepEqual(docs[0].interior_prose_pages, [1]);
  assert.deepEqual(docs[0].page_range, [0, 2]);
  assert.equal(docs[1].split_reason, 'tacet_part');
  assert.equal(docs[1].is_music_score, false);
  assert.deepEqual(docs[2].cover_pages, [4]);
  assert.deepEqual(docs[2].back_matter_pages, [6]);
  assert.equal(docs[2].work_group_id, docs[0].work_group_id);
  assert.equal(docs[2].split_reason, 'new_part');
});

test('splitAndStitchPacketPages: speculative <prev_state> suppression re-runs decoder ONLY when split is declined', async () => {
  const workTitle = makeFeature(300);
  const pages = [
    {
      staff_count: 2, sp_px: 12.0, sys1_y0: 0.2,
      prose_boxes: [
        { cls: 'part_label', bbox: [0.05, 0.04, 0.2, 0.08], conf: 0.9, orientation_deg: 0, text: 'Oboe 1' },
      ],
      part_label_text: 'Oboe 1',
      title_feature: workTitle,
      has_opening_bar1_time: true,
      last_bar: 'bar',
      outgoing_prev_state: { clef: 'clef-G-2' },
      measure_count: 16,
    },
    {
      staff_count: 2, sp_px: 12.0, sys1_y0: 0.2,
      prose_boxes: [
        { cls: 'title', bbox: [0.25, 0.04, 0.75, 0.11], conf: 0.85, orientation_deg: 0 },
        { cls: 'part_label', bbox: [0.05, 0.04, 0.2, 0.08], conf: 0.9, orientation_deg: 0, text: 'Oboe 1' },
      ],
      part_label_text: 'Oboe 1',
      title_feature: workTitle,
      has_opening_bar1_time: false,
      last_bar: 'bar-light-heavy',
      measure_count: 16,
    },
  ];

  let encoderCallsP1 = 0;
  let decoderCallsP1 = 0;
  const p1PrevStates = [];

  const encoderFn = (page, idx) => {
    if (idx === 1) encoderCallsP1 += 1;
    return { ...page };
  };
  const decoderFn = (page, idx, enc, prevState) => {
    if (idx === 1) {
      decoderCallsP1 += 1;
      p1PrevStates.push(prevState);
    }
    return { ...page };
  };

  const resp = await splitAndStitchPacketPages(pages, encoderFn, decoderFn);
  assert.equal(resp.documents.length, 1);
  assert.equal(encoderCallsP1, 1);
  assert.equal(decoderCallsP1, 2);
  assert.deepEqual(p1PrevStates, [null, { clef: 'clef-G-2' }]);
});

test('splitAndStitchPacketPages: synthetic 25-packet benchmark Split F1 >= 0.98', async () => {
  const pred = [];
  const gt = [];
  let offset = 0;

  for (let i = 0; i < 25; i++) {
    const workA = makeFeature(1000 + i * 2);
    const workB = makeFeature(1001 + i * 2);
    const pages = [
      {
        staff_count: 4, sp_px: 12.0, sys1_y0: 0.22,
        prose_boxes: [
          { cls: 'title', bbox: [0.2, 0.04, 0.8, 0.11], conf: 0.92, orientation_deg: 0 },
          { cls: 'part_label', bbox: [0.04, 0.04, 0.2, 0.08], conf: 0.93, orientation_deg: 0, text: 'Trumpet 1' },
        ],
        title_feature: workA, part_label_text: 'Trumpet 1',
        has_opening_bar1_time: true, last_bar: 'bar-light-heavy', measure_count: 24,
      },
      {
        staff_count: 4, sp_px: 12.0, sys1_y0: 0.22,
        prose_boxes: [
          { cls: 'title', bbox: [0.2, 0.04, 0.8, 0.11], conf: 0.91, orientation_deg: 0 },
          { cls: 'part_label', bbox: [0.04, 0.04, 0.2, 0.08], conf: 0.94, orientation_deg: 0, text: 'Trumpet 2' },
        ],
        title_feature: makePerturbedFeature(workA, 0.1, 2000 + i), part_label_text: 'Trumpet 2',
        has_opening_bar1_time: true, last_bar: 'bar-light-heavy', measure_count: 24,
      },
      {
        staff_count: 4, sp_px: 12.0, sys1_y0: 0.24,
        prose_boxes: [
          { cls: 'title', bbox: [0.2, 0.04, 0.8, 0.12], conf: 0.95, orientation_deg: 0 },
          { cls: 'part_label', bbox: [0.04, 0.04, 0.2, 0.08], conf: 0.92, orientation_deg: 0, text: 'Trombone 1' },
        ],
        title_feature: workB, part_label_text: 'Trombone 1',
        has_opening_bar1_time: true, last_bar: 'bar-light-heavy', measure_count: 30,
      },
    ];
    const resp = await splitAndStitchPacketPages(pages);
    for (const d of resp.documents.slice(1)) {
      const s = d.cover_pages.length ? d.cover_pages[0] : d.page_range[0];
      pred.push(offset + s);
    }
    gt.push(offset + 1, offset + 2);
    offset += pages.length;
  }

  const f1 = computeSplitF1(pred, gt);
  assert.ok(f1 >= 0.98, `Expected Split F1 >= 0.98, got ${f1}`);
});
