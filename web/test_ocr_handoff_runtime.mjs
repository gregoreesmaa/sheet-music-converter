import test from 'node:test';
import assert from 'node:assert/strict';
import {
  PROSE_CLASSES,
  ORIENTATION_CLASSES,
  decodeProseLayoutOutputs,
  emitOcrRegions,
} from './ocr_regions.js';
import {
  extractProseAndOcrRegions,
  runV2DynamicDecodeLoop,
  runV2NpuStaticDecodeLoop,
} from './v2_runtime.js';
import { splitAndStitchPacketPages } from './packet_splitter.js';

function makeMockOrt() {
  class MockTensor {
    constructor(type, data, dims) {
      this.type = type;
      this.data = data;
      this.dims = dims;
      this.disposed = false;
    }
    async getData() {
      return this.data;
    }
    dispose() {
      this.disposed = true;
    }
  }
  return { Tensor: MockTensor };
}

function makeProseTensorsNative({ h8 = 8, w8 = 10, peaks = [] } = {}) {
  const numCls = PROSE_CLASSES.length;
  const hw = h8 * w8;
  const hm = new Float32Array(numCls * hw).fill(-6.0);
  // Pad bottom row & rightmost col with -1e4 (matching ProseLayoutHead valid_mask)
  for (let c = 0; c < numCls; c++) {
    for (let x = 0; x < w8; x++) hm[c * hw + (h8 - 1) * w8 + x] = -1e4;
    for (let y = 0; y < h8; y++) hm[c * hw + y * w8 + (w8 - 1)] = -1e4;
  }

  const boxesNorm = new Float32Array(hw * 4);
  const orientLogits = new Float32Array(hw * 3);

  for (const pk of peaks) {
    const c = PROSE_CLASSES.indexOf(pk.cls);
    assert.ok(c >= 0, `Unknown prose class: ${pk.cls}`);
    hm[c * hw + pk.cy * w8 + pk.cx] = pk.logit;
    if (pk.neighborLogit !== undefined && pk.cx + 1 < w8 - 1) {
      // Lower adjacent neighbor that must be suppressed by 3x3 max-pool
      hm[c * hw + pk.cy * w8 + (pk.cx + 1)] = pk.neighborLogit;
    }
    const bOff = (pk.cy * w8 + pk.cx) * 4;
    boxesNorm[bOff] = pk.bbox[0];
    boxesNorm[bOff + 1] = pk.bbox[1];
    boxesNorm[bOff + 2] = pk.bbox[2];
    boxesNorm[bOff + 3] = pk.bbox[3];

    const oOff = (pk.cy * w8 + pk.cx) * 3;
    const oIdx = ORIENTATION_CLASSES.indexOf(pk.orientation_deg ?? 0);
    assert.ok(oIdx >= 0, `Unknown orientation: ${pk.orientation_deg}`);
    orientLogits[oOff] = -2.0;
    orientLogits[oOff + 1] = -2.0;
    orientLogits[oOff + 2] = -2.0;
    orientLogits[oOff + oIdx] = 4.0;
  }

  return {
    prose_heatmap: { data: hm, dims: [1, numCls, h8, w8], async getData() { return hm; } },
    prose_boxes_norm: { data: boxesNorm, dims: [1, h8, w8, 4], async getData() { return boxesNorm; } },
    prose_orient: { data: orientLogits, dims: [1, h8, w8, 3], async getData() { return orientLogits; } },
  };
}

function makeProseTensorsSizeOffset({ h8 = 10, w8 = 10, peaks = [] } = {}) {
  const numCls = PROSE_CLASSES.length;
  const hw = h8 * w8;
  const hm = new Float32Array(numCls * hw).fill(-6.0);
  const size = new Float32Array(2 * hw);
  const offset = new Float32Array(2 * hw);
  const orient = new Float32Array(3 * hw);

  for (const pk of peaks) {
    const c = PROSE_CLASSES.indexOf(pk.cls);
    assert.ok(c >= 0, `Unknown prose class: ${pk.cls}`);
    hm[c * hw + pk.cy * w8 + pk.cx] = pk.logit;
    if (pk.neighborLogit !== undefined && pk.cx + 1 < w8) {
      hm[c * hw + pk.cy * w8 + (pk.cx + 1)] = pk.neighborLogit;
    }
    const cell = pk.cy * w8 + pk.cx;
    size[0 * hw + cell] = pk.size[0];
    size[1 * hw + cell] = pk.size[1];
    offset[0 * hw + cell] = pk.offset[0];
    offset[1 * hw + cell] = pk.offset[1];

    const oIdx = ORIENTATION_CLASSES.indexOf(pk.orientation_deg ?? 0);
    orient[0 * hw + cell] = -1.0;
    orient[1 * hw + cell] = -1.0;
    orient[2 * hw + cell] = -1.0;
    orient[oIdx * hw + cell] = 3.5;
  }

  return {
    prose_heatmap: { data: hm, dims: [1, numCls, h8, w8], async getData() { return hm; } },
    prose_size: { data: size, dims: [1, 2, h8, w8], async getData() { return size; } },
    prose_offset: { data: offset, dims: [1, 2, h8, w8], async getData() { return offset; } },
    prose_orient: { data: orient, dims: [1, 3, h8, w8], async getData() { return orient; } },
  };
}

test('decodeProseLayoutOutputs: exact parity with prose_layout_head.py (0/90/270 deg + 3x3 NMS + -1e4 mask)', () => {
  const tensors = makeProseTensorsNative({
    h8: 8,
    w8: 10,
    peaks: [
      { cls: 'title', cy: 1, cx: 4, logit: 3.0, neighborLogit: 2.2, bbox: [0.25, 0.04, 0.75, 0.11], orientation_deg: 0 },
      { cls: 'part_label', cy: 2, cx: 1, logit: 2.4, neighborLogit: 1.5, bbox: [0.02, 0.03, 0.16, 0.08], orientation_deg: 90 },
      { cls: 'verbal_directive_comment', cy: 4, cx: 6, logit: 1.8, bbox: [0.55, 0.42, 0.78, 0.48], orientation_deg: 270 },
      { cls: 'page_number', cy: 0, cx: 8, logit: 2.8, bbox: [0.90, 0.01, 0.96, 0.05], orientation_deg: 0 },
      // Below scoreThresh (sigmoid(-1.0) = 0.2689 < 0.35) -> must be excluded
      { cls: 'composer', cy: 3, cx: 7, logit: -1.0, bbox: [0.65, 0.12, 0.92, 0.16], orientation_deg: 0 },
    ],
  });

  const dets = decodeProseLayoutOutputs(tensors, { scoreThresh: 0.35, topk: 16 });
  assert.equal(dets.length, 4, 'Expected 4 above-threshold peaks (neighbor & low-score filtered)');

  // Sorted descending by sigmoid(logit): title (3.0) > page_number (2.8) > part_label (2.4) > verbal_directive_comment (1.8)
  assert.deepEqual(
    dets.map((d) => d.cls),
    ['title', 'page_number', 'part_label', 'verbal_directive_comment'],
  );
  assert.deepEqual(
    dets.map((d) => d.class_name),
    ['title', 'page_number', 'part_label', 'verbal_directive_comment'],
  );
  assert.deepEqual(
    dets.map((d) => d.orientation_deg),
    [0, 0, 90, 270],
  );
  assert.equal(dets[1].is_boilerplate, true);
  assert.equal(dets[0].is_boilerplate, false);

  const expectedTitleScore = 1 / (1 + Math.exp(-3.0));
  assert.ok(Math.abs(dets[0].conf - expectedTitleScore) < 1e-6);
  assert.equal(dets[0].score, dets[0].conf);
  assert.deepEqual(
    dets[0].bbox.map((v) => Number(v.toFixed(4))),
    [0.25, 0.04, 0.75, 0.11],
  );
});

test('decodeProseLayoutOutputs: CenterNet prose_size + prose_offset + NCHW prose_orient (0/90/270 deg)', () => {
  // Grid 10x10 at stride=8 -> contentHwPx = [80, 80]
  const tensors = makeProseTensorsSizeOffset({
    h8: 10,
    w8: 10,
    peaks: [
      { cls: 'title', cy: 1, cx: 4, logit: 3.2, neighborLogit: 2.0, size: [4.0, 1.0], offset: [0.5, 0.0], orientation_deg: 0 },
      { cls: 'part_label', cy: 2, cx: 2, logit: 2.5, size: [2.0, 1.0], offset: [0.0, 0.0], orientation_deg: 90 },
      { cls: 'copyright_footer', cy: 8, cx: 5, logit: 1.5, size: [6.0, 1.0], offset: [0.0, 0.0], orientation_deg: 270 },
    ],
  });

  const dets = decodeProseLayoutOutputs(tensors, {
    scoreThresh: 0.35,
    topk: 16,
    contentHwPx: [80, 80],
    stride: 8,
  });

  assert.equal(dets.length, 3);
  assert.deepEqual(dets.map((d) => d.class_name), ['title', 'part_label', 'copyright_footer']);
  assert.deepEqual(dets.map((d) => d.orientation_deg), [0, 90, 270]);

  // Title: cx=4, offset_x=0.5 => cxPx = (4+0.5+0.5)*8 = 40; bwPx = 4*8 = 32 => [24/80, 8/80, 56/80, 16/80] = [0.3, 0.1, 0.7, 0.2]
  assert.deepEqual(
    dets[0].bbox.map((v) => Number(v.toFixed(4))),
    [0.3, 0.1, 0.7, 0.2],
  );
});

test('v2_runtime + emitOcrRegions + splitAndStitchPacketPages end-to-end (dynamic & static decode)', async () => {
  const ort = makeMockOrt();
  const idToToken = [
    '<pad>', '<bos>', '<eos>', 'clef-G-2', 'time-4-4', 'quarter', 'C', '4', 'bar', 'bar-light-heavy',
    '<tempo>', 'Allegro', '</text_span>',
  ];
  const tokId = (s) => idToToken.indexOf(s);
  const vocabSize = idToToken.length;

  function makeMockDecoder(seqTokens) {
    let idx = 0;
    return {
      async run(feeds) {
        const nextTok = idx < seqTokens.length ? tokId(seqTokens[idx++]) : tokId('<eos>');
        const logits = new Float32Array(vocabSize).fill(-5.0);
        logits[nextTok] = 5.0;
        const pastK0 = feeds.past_k_0;
        const pastV0 = feeds.past_v_0;
        return {
          logits: new ort.Tensor('float32', logits, [1, 1, vocabSize]),
          present_k_0: pastK0,
          present_v_0: pastV0,
        };
      },
    };
  }

  function makeCrossKvWithProse(proseTensors) {
    return {
      cross_k_0: new ort.Tensor('float32', new Float32Array(1 * 2 * 4 * 8), [1, 2, 4, 8]),
      cross_v_0: new ort.Tensor('float32', new Float32Array(1 * 2 * 4 * 8), [1, 2, 4, 8]),
      ...proseTensors,
    };
  }

  // Page 0: Part 1 ("Violin 1") with title + part_label + Layer-3 <tempo> Allegro </text_span>
  const p0CrossKv = makeCrossKvWithProse(
    makeProseTensorsSizeOffset({
      h8: 10,
      w8: 10,
      peaks: [
        { cls: 'title', cy: 1, cx: 5, logit: 3.5, size: [4.0, 1.0], offset: [0, 0], orientation_deg: 0 },
        { cls: 'part_label', cy: 0, cx: 1, logit: 3.0, size: [2.0, 0.8], offset: [0, 0], orientation_deg: 0 },
      ],
    }),
  );
  const p0Seq = ['clef-G-2', 'time-4-4', '<tempo>', 'Allegro', '</text_span>', 'quarter', 'C', '4', 'bar-light-heavy'];
  const p0Res = await runV2DynamicDecodeLoop({
    decoderSession: makeMockDecoder(p0Seq),
    crossKv: p0CrossKv,
    bosId: tokId('<bos>'),
    eosId: tokId('<eos>'),
    maxTokens: 32,
    mtpK: 1,
    ort,
    vocabSize,
    idToToken,
    contentHwPx: [80, 80],
    detectLoop: false,
  });

  assert.equal(p0Res.prose_boxes.length, 2);
  assert.equal(p0Res.ocr_regions.length, 3, 'Expected title + part_label + Layer-3 tempo_prose');
  assert.ok(p0Res.ocr_regions.some((r) => r.cls === 'tempo_prose' && r.omr_draft === 'Allegro'));

  // Page 1: Part 2 ("Violin 2") decoded via static NPU loop with same-work title + new part_label
  const p1CrossKv = makeCrossKvWithProse(
    makeProseTensorsNative({
      h8: 8,
      w8: 10,
      peaks: [
        { cls: 'title', cy: 1, cx: 4, logit: 3.4, bbox: [0.3, 0.05, 0.7, 0.14], orientation_deg: 0 },
        { cls: 'part_label', cy: 0, cx: 1, logit: 2.9, bbox: [0.02, 0.02, 0.18, 0.07], orientation_deg: 90 },
      ],
    }),
  );
  const p1Seq = ['clef-G-2', 'time-4-4', 'quarter', 'C', '4', 'bar-light-heavy'];
  const p1Res = await runV2NpuStaticDecodeLoop({
    decoderSession: makeMockDecoder(p1Seq),
    crossKv: p1CrossKv,
    kvMaxLen: 32,
    nKvHeads: 2,
    headDim: 8,
    nDecLayers: 1,
    bosId: tokId('<bos>'),
    eosId: tokId('<eos>'),
    maxTokens: 32,
    ort,
    vocabSize,
    idToToken,
    contentHwPx: [64, 80],
    detectLoop: false,
  });

  assert.equal(p1Res.prose_boxes.length, 2);
  assert.equal(p1Res.ocr_regions.length, 2);
  assert.ok(p1Res.ocr_regions.some((r) => r.cls === 'part_label' && r.orientation_deg === 90));

  // Feed both decoded pages into splitAndStitchPacketPages
  const sharedTitleFeat = new Float32Array([1, 0, 0, 0]);
  const packetPages = [
    {
      staff_count: 1,
      tokens: p0Seq,
      prose_boxes: p0Res.prose_boxes.map((b) => (b.cls === 'part_label' ? { ...b, text: 'Violin 1' } : b)),
      ocr_regions: p0Res.ocr_regions,
      title_feature: sharedTitleFeat,
      page_height_px: 1000,
      measure_count: 1,
      last_bar: 'bar-light-heavy',
    },
    {
      staff_count: 1,
      tokens: p1Seq,
      prose_boxes: p1Res.prose_boxes.map((b) => (b.cls === 'part_label' ? { ...b, text: 'Violin 2' } : b)),
      ocr_regions: p1Res.ocr_regions,
      title_feature: sharedTitleFeat,
      page_height_px: 1000,
      measure_count: 1,
      last_bar: 'bar-light-heavy',
    },
  ];

  const splitOut = await splitAndStitchPacketPages(packetPages);
  assert.equal(splitOut.documents.length, 2, 'Expected Violin 1 and Violin 2 to split into 2 ScoreConversionDocuments');
  assert.equal(splitOut.documents[0].split_reason, 'first_document');
  assert.equal(splitOut.documents[0].part_label, 'Violin 1');
  assert.equal(splitOut.documents[0].ocr_regions.length, 3);
  assert.equal(splitOut.documents[0].ocr_regions[0].page_index, 0);

  assert.equal(splitOut.documents[1].split_reason, 'new_part');
  assert.equal(splitOut.documents[1].work_group_id, splitOut.documents[0].work_group_id);
  assert.equal(splitOut.documents[1].part_label, 'Violin 2');
  assert.equal(splitOut.documents[1].ocr_regions.length, 2);
  assert.equal(splitOut.documents[1].ocr_regions[0].page_index, 1);
});

test('graceful fallback when prose tensors are absent (legacy iter27 checkpoint compatibility)', async () => {
  const ort = makeMockOrt();
  assert.deepEqual(decodeProseLayoutOutputs({}), []);
  assert.deepEqual(decodeProseLayoutOutputs(null), []);

  const legacyCrossKv = {
    cross_k_0: new ort.Tensor('float32', new Float32Array(1 * 2 * 4 * 8), [1, 2, 4, 8]),
    cross_v_0: new ort.Tensor('float32', new Float32Array(1 * 2 * 4 * 8), [1, 2, 4, 8]),
  };

  const direct = await extractProseAndOcrRegions(legacyCrossKv, {
    tokens: ['clef-G-2', 'time-4-4', 'quarter', 'C', '4', 'bar'],
    contentHwPx: [1000, 800],
  });
  assert.deepEqual(direct.prose_boxes, []);
  assert.deepEqual(direct.ocr_regions, []);

  const idToToken = ['<pad>', '<bos>', '<eos>', 'clef-G-2', 'quarter', 'C', '4', 'bar'];
  const vocabSize = idToToken.length;
  let step = 0;
  const mockDecoder = {
    async run(feeds) {
      const tok = step++ === 0 ? 3 : 2;
      const logits = new Float32Array(vocabSize).fill(-5.0);
      logits[tok] = 5.0;
      return {
        logits: new ort.Tensor('float32', logits, [1, 1, vocabSize]),
        present_k_0: feeds.past_k_0,
        present_v_0: feeds.past_v_0,
      };
    },
  };

  const dynRes = await runV2DynamicDecodeLoop({
    decoderSession: mockDecoder,
    crossKv: legacyCrossKv,
    bosId: 1,
    eosId: 2,
    maxTokens: 16,
    mtpK: 1,
    ort,
    vocabSize,
    idToToken,
    detectLoop: false,
  });
  assert.deepEqual(dynRes.prose_boxes, []);
  assert.deepEqual(dynRes.ocr_regions, []);
});
