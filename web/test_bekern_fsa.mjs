import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { performance } from 'node:perf_hooks';

// Polyfill file:// fetch so web/wasm/mscz_wasm.js loads web/wasm/mscz_wasm.wasm natively in Node
const origFetch = globalThis.fetch;
globalThis.fetch = async (url, opts) => {
  const u = typeof url === 'string' ? url : url.href;
  if (u.startsWith('file://')) {
    const buf = await fs.readFile(fileURLToPath(u));
    return {
      ok: true,
      status: 200,
      clone() { return this; },
      async arrayBuffer() { return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength); },
    };
  }
  return origFetch(url, opts);
};
// Disable instantiateStreaming in Node file:// shim so arrayBuffer fallback runs cleanly
const origInstantiateStreaming = WebAssembly.instantiateStreaming;
WebAssembly.instantiateStreaming = undefined;

import {
  initMsczWasm,
  bekernToMscz,
  bekernToMusicXml,
} from './wasm/mscz_wasm.js';
import {
  BekernFsa,
  BekernFullSyntaxFsa,
  draftMtpTokens,
  verifyMtpBatch,
  sanitizeBekernForMscz,
  compileBekernWithFallback,
  formatOrtError,
  extractPageTailState,
  applyCrossPageHeaderCarryover,
  prefillPrevStateKv,
  trimToCleanBoundary,
  hydrateLayer3TextSpans,
} from './worker.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const vocabJson = JSON.parse(await fs.readFile(path.join(__dirname, 'models', 'vocab.json'), 'utf8'));
const idToToken = vocabJson.vocab;
const tokenToId = Object.fromEntries(idToToken.map((t, i) => [t, i]));
const vocabSize = idToToken.length;

function makeLogits(overrides) {
  const arr = new Float32Array(vocabSize).fill(-10.0);
  for (const [tok, val] of Object.entries(overrides)) {
    const id = tokenToId[tok];
    assert.notEqual(id, undefined, `Unknown vocab token: ${tok}`);
    arr[id] = val;
  }
  return arr;
}

function assertValidZip(bytes, label) {
  assert.ok(bytes instanceof Uint8Array && bytes.length > 100, `${label}: expected non-empty .mscz bytes`);
  assert.equal(bytes[0], 0x50, `${label}: ZIP magic[0] should be 'P'`);
  assert.equal(bytes[1], 0x4b, `${label}: ZIP magic[1] should be 'K'`);
  assert.equal(bytes[2], 0x03, `${label}: ZIP magic[2] should be 0x03`);
  assert.equal(bytes[3], 0x04, `${label}: ZIP magic[3] should be 0x04`);
}

// ---------------------------------------------------------------------------
// 1. BekernFsa grammar mask tests + latency check
// ---------------------------------------------------------------------------
{
  const fsa = new BekernFsa(idToToken);

  // At HEADER/BODY: bare 'F', bare '4', orphan 'a1', orphan 'dot', orphan 'chord', '<pad>' are forbidden
  const id0 = fsa.selectNextToken(
    makeLogits({ F: 100, '4': 99, a1: 98, dot: 97, chord: 96, '<pad>': 95, 'clef-G-2': 5 }),
    vocabSize,
  );
  assert.equal(idToToken[id0], 'clef-G-2');
  fsa.step(id0);

  // Transition to BODY on quarter -> must pick a pitch step A..G next (even if '4', 'bar', '<eos>' have higher logits)
  fsa.step(tokenToId['key+0']);
  fsa.step(tokenToId['time-4-4']);
  fsa.step(tokenToId['quarter']);
  const stepId = fsa.selectNextToken(
    makeLogits({ '4': 100, bar: 99, '<eos>': 98, dot: 97, F: 3 }),
    vocabSize,
  );
  assert.equal(idToToken[stepId], 'F');
  fsa.step(stepId);

  // NEED_OCT: immediately after 'F', ONLY octave allowed
  const octId = fsa.selectNextToken(
    makeLogits({ F: 100, bar: 99, '<eos>': 98, a1: 97, '4': 2 }),
    vocabSize,
  );
  assert.equal(idToToken[octId], '4');
  fsa.step(octId);

  // PITCH_TAIL: dot is allowed; once dot is emitted, alter (a1) is forbidden
  fsa.step(tokenToId['dot']);
  const afterDotId = fsa.selectNextToken(
    makeLogits({ a1: 100, stacc: 4 }),
    vocabSize,
  );
  assert.equal(idToToken[afterDotId], 'stacc');
  fsa.step(afterDotId);

  // Once mod (stacc) is emitted, dot is forbidden
  const afterModId = fsa.selectNextToken(
    makeLogits({ dot: 100, a1: 99, chord: 4 }),
    vocabSize,
  );
  assert.equal(idToToken[afterModId], 'chord');
  fsa.step(afterModId);

  // After chord, ONLY duration is allowed
  const chordDurId = fsa.selectNextToken(
    makeLogits({ A: 100, bar: 99, '<eos>': 98, quarter: 3 }),
    vocabSize,
  );
  assert.equal(idToToken[chordDurId], 'quarter');
  fsa.step(chordDurId);
  fsa.step(tokenToId['A']);
  fsa.step(tokenToId['4']);

  // Consecutive duplicate voice-1 is forbidden
  fsa.step(tokenToId['voice-1']);
  const dupVoiceId = fsa.selectNextToken(
    makeLogits({ 'voice-1': 100, 'voice-2': 5 }),
    vocabSize,
  );
  assert.equal(idToToken[dupVoiceId], 'voice-2');
  fsa.step(dupVoiceId);

  // Chord chain cap <= 8
  fsa.step(tokenToId['bar']);
  fsa.step(tokenToId['quarter']);
  fsa.step(tokenToId['C']);
  fsa.step(tokenToId['4']);
  for (let c = 0; c < 8; c++) {
    fsa.step(tokenToId['chord']);
    fsa.step(tokenToId['quarter']);
    fsa.step(tokenToId['E']);
    fsa.step(tokenToId['4']);
  }
  const cappedChordId = fsa.selectNextToken(makeLogits({ chord: 100, bar: 1 }), vocabSize);
  assert.equal(idToToken[cappedChordId], 'bar', 'chord chain should cap at 8');

  // Reset on <sys>
  fsa.step(tokenToId['<sys>']);
  const afterSysId = fsa.selectNextToken(makeLogits({ chord: 100, F: 99, 'clef-G-2': 1 }), vocabSize);
  assert.equal(idToToken[afterSysId], 'clef-G-2', '<sys> must reset FSA state cleanly');

  // Speed benchmark: 3072 steps
  fsa.reset();
  const benchLogits = new Float32Array(vocabSize);
  for (let i = 0; i < vocabSize; i++) benchLogits[i] = Math.sin(i * 1.3);
  const t0 = performance.now();
  for (let s = 0; s < 3072; s++) {
    const id = fsa.selectNextToken(benchLogits, vocabSize);
    fsa.step(id);
  }
  const elapsedMs = performance.now() - t0;
  const msPerStep = elapsedMs / 3072;
  assert.ok(msPerStep < 0.1, `BekernFsa too slow: ${msPerStep.toFixed(4)} ms/step`);
  console.log(`[PASS] BekernFsa rules & speed (${msPerStep.toFixed(4)} ms/step over 3072 steps)`);
}

// ---------------------------------------------------------------------------
// 2. Real mscz-rs WASM integration tests
// ---------------------------------------------------------------------------
await initMsczWasm(pathToFileURL(path.join(__dirname, 'wasm', 'mscz_wasm.wasm')));
WebAssembly.instantiateStreaming = origInstantiateStreaming;

// (a) 76-measure score with bare "F" injected in measure 76 (exact production repro!)
{
  const barToks = 'quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar';
  const measures = Array.from({ length: 76 }, () => barToks);
  const bad76 = `clef-G-2 key+0 time-4-4 ${measures.join(' ')} F quarter G 4 quarter A 4 half B 4 bar-light-heavy`;

  // Confirm raw mscz-rs rejects it with the exact production error
  assert.throws(
    () => bekernToMscz(bad76, 'Repro 76'),
    /unexpected token "F" in measure 76/,
    'Raw bekernToMscz should reproduce the exact measure-76 error',
  );

  const res = compileBekernWithFallback(bad76, 'Repro 76');
  assertValidZip(res.msczBytes, '76-measure bare-F repro');
  assert.ok(res.musicXml.includes('<score-partwise'), '76-measure MusicXML should be valid');
  assert.equal(res.usedFallback, false, 'Sanitizer should clean bare F before fallback');
  console.log(`[PASS] (a) 76-measure bare "F" repro -> valid .mscz (${res.msczBytes.length} B) + MusicXML (${res.musicXml.length} chars)`);
}

// (b) Mid-note truncated sequences ending in "quarter F", "chord", "grace", "rest"
{
  const prefix = 'clef-G-2 key+1 time-4-4 quarter G 4 quarter A 4 eighth B 4 eighth C 5 quarter D 5 bar half E 5';
  for (const tail of ['quarter F', 'chord', 'chord quarter', 'chord quarter G', 'grace', 'grace eighth F', 'rest']) {
    const truncated = `${prefix} ${tail}`;
    assert.throws(() => bekernToMscz(truncated, 'Truncated'), `Raw bekernToMscz should reject dangling tail "${tail}"`);
    const res = compileBekernWithFallback(truncated, 'Truncated');
    assertValidZip(res.msczBytes, `truncated tail "${tail}"`);
    assert.ok(res.musicXml.includes('<score-partwise'));
  }
  console.log('[PASS] (b) Mid-note truncated tails (quarter F, chord, grace, rest) -> all compile to valid .mscz ZIP');
}

// (c) Normal multi-system repeats-melody sequence -> preserved identically & compiles identically
{
  const repeatsMelody =
    'clef-G-2 key+1 time-4-4 bar-repeat-left quarter G 4 quarter A 4 eighth B 4 eighth C 5 quarter D 5 bar ' +
    'half E 5 dot quarter D 5 bar-repeat-right <sys> ' +
    'clef-G-2 key+1 time-4-4 quarter C 5 stacc quarter B 4 accent quarter A 4 tenuto quarter G 4 fermata bar ' +
    'rest quarter quarter G 4 chord quarter B 4 chord quarter D 5 half G 4 bar-light-heavy';

  const sanitized = sanitizeBekernForMscz(repeatsMelody);
  assert.equal(sanitized, repeatsMelody, 'Valid multi-system repeats-melody should be unchanged by sanitizer');

  const rawMscz = bekernToMscz(repeatsMelody, 'Repeats Melody');
  const rawXml = bekernToMusicXml(repeatsMelody, 'Repeats Melody');
  const res = compileBekernWithFallback(repeatsMelody, 'Repeats Melody');
  assertValidZip(res.msczBytes, 'repeats-melody');
  assert.deepEqual(res.msczBytes, rawMscz, 'Compiled .mscz bytes must be identical');
  assert.equal(res.musicXml, rawXml, 'Compiled MusicXML must be identical');
  console.log(`[PASS] (c) Multi-system repeats-melody preserved & compiled identically (${res.msczBytes.length} B)`);
}

// (d) Measure-by-measure fallback drops only the single malformed measure and logs a warning
{
  const score =
    'clef-G-2 key+0 time-4-4 quarter C 4 half D 4 quarter E 4 bar ' +
    'quarter F 4 half G 4 quarter A 4 bar ' +
    'quarter B 4 half C 5 quarter D 5 bar-light-heavy';
  const warnings = [];
  const res = compileBekernWithFallback(score, 'Fallback Test', {
    toMscz: (txt, title) => {
      // Simulate an edge-case compiler failure on measure 2 only
      if (txt.includes('quarter F 4 half G 4')) {
        throw new Error('simulated edge-case error in measure 2');
      }
      return bekernToMscz(txt, title);
    },
    toMusicXml: bekernToMusicXml,
    onWarn: (m) => warnings.push(m),
  });
  assertValidZip(res.msczBytes, 'measure-by-measure fallback');
  assert.equal(res.usedFallback, true);
  assert.equal(res.droppedMeasures, 1);
  assert.ok(!res.bekern.includes('quarter F 4 half G 4'));
  assert.ok(res.bekern.includes('quarter C 4 half D 4'));
  assert.ok(res.bekern.includes('quarter B 4 half C 5'));
  assert.ok(warnings.length >= 2, 'Expected warning logs on fallback');
  console.log(`[PASS] (d) Measure-by-measure fallback dropped 1 malformed measure, kept 2 valid measures (${res.msczBytes.length} B)`);
}

// (e) formatOrtError formats numeric Emscripten C++ exception pointers with stage/dims/step context
{
  const msg1 = formatOrtError(75852400, { stage: 'encoding', width: 912, height: 1280, step: -1, backend: 'wasm', numThreads: 8 });
  assert.ok(msg1.includes('WASM runtime exception (likely out-of-memory, ptr=75852400)'), msg1);
  assert.ok(msg1.includes('stage=encoding') && msg1.includes('image=912x1280') && msg1.includes('backend=wasm(8T)'), msg1);

  const msg2 = formatOrtError(new Error('36622584'), { stage: 'decoding', width: 912, height: 1280, nMem: 14729, step: 42 });
  assert.ok(msg2.includes('WASM runtime exception (likely out-of-memory, ptr=36622584)'), msg2);
  assert.ok(msg2.includes('stage=decoding') && msg2.includes('n_mem=14729') && msg2.includes('step=42'), msg2);

  const msg3 = formatOrtError(new Error('invalid tensor shape'), { stage: 'encoding', width: 512, height: 256 });
  assert.ok(msg3.includes('invalid tensor shape') && msg3.includes('stage=encoding'), msg3);
  console.log('[PASS] (e) formatOrtError handles numeric WASM exception pointers and normal errors');
}

// ---------------------------------------------------------------------------
// 3. BekernFsa.clone() & MTP-4 speculative drafting / verification tests
// ---------------------------------------------------------------------------
{
  const eosId = vocabJson.eos_id;

  // (a) BekernFsa.clone() deep-copies mutable state without mutating the parent
  const fsa = new BekernFsa(idToToken);
  fsa.step(tokenToId['clef-G-2']);
  fsa.step(tokenToId['key+0']);
  fsa.step(tokenToId['time-4-4']);
  fsa.step(tokenToId['quarter']); // now in FSA_NEED_STEP

  const cloned = fsa.clone();
  cloned.step(tokenToId['C']);
  cloned.step(tokenToId['4']);
  cloned.step(tokenToId['chord']);
  cloned.step(tokenToId['quarter']);
  cloned.step(tokenToId['E']);
  cloned.step(tokenToId['4']);

  // Parent must still require a pitch step (A..G), not octave/chord
  const parentNext = fsa.selectNextToken(makeLogits({ '4': 100, bar: 99, G: 2 }), vocabSize);
  assert.equal(idToToken[parentNext], 'G', 'clone() must not mutate parent FSA state');

  // (b) draftMtpTokens drafts 3 FSA-valid tokens without mutating committed FSA
  const drafts = draftMtpTokens(
    fsa,
    [
      makeLogits({ '4': 100, C: 5 }), // FSA_NEED_STEP -> must pick 'C', not '4'
      makeLogits({ C: 100, '4': 5 }), // FSA_NEED_OCT -> must pick '4', not 'C'
      makeLogits({ F: 100, quarter: 5 }), // FSA_PITCH_TAIL -> must pick 'quarter', not bare 'F'
    ],
    vocabSize,
  );
  assert.deepEqual(
    drafts.map((id) => idToToken[id]),
    ['C', '4', 'quarter'],
    'draftMtpTokens must enforce FSA grammar across all 3 draft heads',
  );
  // Committed FSA must still be untouched (still in FSA_NEED_STEP)
  const stillStep = fsa.selectNextToken(makeLogits({ '4': 100, D: 2 }), vocabSize);
  assert.equal(idToToken[stillStep], 'D');

  // Helper to concat 4 logit slices into [1, 4, vocabSize]
  const concat4 = (a, b, c, d) => {
    const out = new Float32Array(4 * vocabSize);
    out.set(a, 0);
    out.set(b, vocabSize);
    out.set(c, 2 * vocabSize);
    out.set(d, 3 * vocabSize);
    return out;
  };

  // (c) All-4 accept case: drafts [C, 4, quarter] all match, bonus token 'D' emitted!
  const fsaAll = fsa.clone();
  const verAll = verifyMtpBatch(
    fsaAll,
    concat4(
      makeLogits({ '4': 100, C: 5 }), // j=0 -> 'C' (matches d1)
      makeLogits({ C: 100, '4': 5 }), // j=1 -> '4' (matches d2)
      makeLogits({ F: 100, quarter: 5 }), // j=2 -> 'quarter' (matches d3)
      makeLogits({ '4': 100, D: 5 }), // j=3 -> 'D' (bonus token after 'quarter')
    ),
    vocabSize,
    drafts,
    eosId,
  );
  assert.equal(verAll.allMatched, true);
  assert.equal(verAll.hitEos, false);
  assert.equal(verAll.acceptedCount, 4);
  assert.deepEqual(verAll.acceptedIds.map((id) => idToToken[id]), ['C', '4', 'quarter', 'D']);
  // FSA should now expect an octave for 'D'
  assert.equal(idToToken[fsaAll.selectNextToken(makeLogits({ bar: 100, '5': 1 }), vocabSize)], '5');

  // (d) Partial accept (2/4): d1='C' matches, d2='4' mismatches -> corrected to '5', stops at 2!
  const fsaPart = fsa.clone();
  const verPart = verifyMtpBatch(
    fsaPart,
    concat4(
      makeLogits({ C: 5 }), // j=0 -> 'C' (matches d1)
      makeLogits({ '5': 5 }), // j=1 -> '5' (mismatches d2='4'!)
      makeLogits({ quarter: 5 }), // j=2 (ignored)
      makeLogits({ D: 5 }), // j=3 (ignored)
    ),
    vocabSize,
    drafts,
    eosId,
  );
  assert.equal(verPart.allMatched, false);
  assert.equal(verPart.hitEos, false);
  assert.equal(verPart.acceptedCount, 2);
  assert.deepEqual(verPart.acceptedIds.map((id) => idToToken[id]), ['C', '5']);

  // (e) Mid-batch EOS: accepts up to and including EOS and sets hitEos=true
  const fsaEos = fsa.clone();
  const verEos = verifyMtpBatch(
    fsaEos,
    concat4(
      makeLogits({ C: 5 }), // j=0 -> 'C' (matches d1)
      makeLogits({ '4': 5 }), // j=1 -> '4' (matches d2)
      makeLogits({ '<eos>': 10 }), // j=2 -> '<eos>' (allowed in PITCH_TAIL!)
      makeLogits({ D: 5 }), // j=3 (ignored)
    ),
    vocabSize,
    drafts,
    eosId,
  );
  assert.equal(verEos.hitEos, true);
  assert.equal(verEos.allMatched, false);
  assert.equal(verEos.acceptedCount, 3);
  assert.deepEqual(verEos.acceptedIds.map((id) => idToToken[id]), ['C', '4', '<eos>']);

  console.log('[PASS] (f) BekernFsa.clone() + MTP-4 speculative drafting & verification (4/4, partial, EOS)');
}

// ---------------------------------------------------------------------------
// 4. Multi-Page Streaming Symbolic State Prefix & Cross-Page Header Carryover
// ---------------------------------------------------------------------------
{
  // (a) Single-staff multi-system tail state extraction (inherits time-*, tracks key change)
  const page1 =
    'clef-G-2 key+1 time-3-4 quarter G 4 quarter A 4 quarter B 4 bar <sys> ' +
    'clef-G-2 key-2 half B 4 quarter C 5 bar';
  assert.deepEqual(extractPageTailState(page1), ['clef-G-2', 'key-2', 'time-3-4']);

  // (b) Grand-staff tail state extraction
  const grandPage1 =
    'clef-G-2 key-1 time-4-4 quarter F 4 quarter G 4 half A 4 bar <sys> ' +
    'clef-F-4 key-1 time-4-4 whole F 2 bar <sys> ' +
    'clef-G-2 key-1 whole A 4 bar <sys> ' +
    'clef-F-4 key-1 half F 2 half C 3 bar';
  const grandTail = extractPageTailState(grandPage1);
  assert.deepEqual(grandTail, ['clef-G-2', 'key-1', 'time-4-4', '<staff>', 'clef-F-4', 'key-1', 'time-4-4']);

  // (c) Open tie, slur, hairpin, repeat, and split bar (<partial_bar>)
  const openTailPage =
    'clef-G-2 key+0 time-6-8 bar-repeat-left hairpin-cresc-start ' +
    'eighth C 4 slur-start eighth D 4 tie-start';
  assert.deepEqual(extractPageTailState(openTailPage), [
    'clef-G-2',
    'key+0',
    'time-6-8',
    'tie-start',
    'D',
    '4',
    'slur-start',
    'hairpin-cresc-start',
    'bar-repeat-left',
    '<partial_bar>',
  ]);

  // (d) Cross-page header carryover: Page 2 omits time-3-4 (and Page 2 sys 2 omits key & time)
  const page2Omitted =
    'clef-G-2 key-2 quarter D 5 half E 5 bar <sys> ' +
    'clef-G-2 quarter F 5 half G 5 bar-light-heavy';
  const carried = applyCrossPageHeaderCarryover(page2Omitted, extractPageTailState(page1));
  assert.equal(
    carried,
    'clef-G-2 key-2 time-3-4 quarter D 5 half E 5 bar <sys> ' +
      'clef-G-2 key-2 time-3-4 quarter F 5 half G 5 bar-light-heavy',
  );
  // Carried-over Page 2 compiles cleanly through real mscz-rs WASM!
  const compiledP2 = compileBekernWithFallback(carried, 'Page 2 Carried');
  assertValidZip(compiledP2.msczBytes, 'carried Page 2');
  assert.ok(compiledP2.musicXml.includes('<beats>3</beats>'), 'Page 2 MusicXML must inherit 3/4 meter');

  // (e) Grand-staff cross-page carryover: Page 2 omits time-4-4 on both staves
  const grandPage2 =
    'clef-G-2 key-1 whole G 4 bar <sys> ' +
    'clef-F-4 key-1 whole C 3 bar';
  assert.equal(
    applyCrossPageHeaderCarryover(grandPage2, grandTail),
    'clef-G-2 key-1 time-4-4 whole G 4 bar <sys> clef-F-4 key-1 time-4-4 whole C 3 bar',
  );

  // (f) prefillPrevStateKv: complete no-op when prevStateIds omitted OR <prev_state> not in vocab
  let runCalls = 0;
  const mockOrt = {
    Tensor: class MockTensor {
      constructor(type, data, dims) {
        this.type = type;
        this.data = data;
        this.dims = dims;
        this.disposed = false;
      }
      dispose() {
        this.disposed = true;
      }
    },
  };
  const mockSession = {
    async run(feeds) {
      runCalls += 1;
      const L = feeds.token_ids.dims[1];
      return {
        logits: new mockOrt.Tensor('float32', new Float32Array(0), [1, L, 10]),
        present_k_0: new mockOrt.Tensor('float32', new Float32Array(0), [1, 6, L, 64]),
        present_v_0: new mockOrt.Tensor('float32', new Float32Array(0), [1, 6, L, 64]),
      };
    },
  };
  const initK = [new mockOrt.Tensor('float32', new Float32Array(0), [1, 6, 0, 64])];
  const initV = [new mockOrt.Tensor('float32', new Float32Array(0), [1, 6, 0, 64])];
  const encOut = { cross_k_0: initK[0], cross_v_0: initV[0] };

  // No-op when prevStateIds is null
  const noop1 = await prefillPrevStateKv({
    ort: mockOrt,
    decoderSession: mockSession,
    encOutputs: encOut,
    pastK: initK,
    pastV: initV,
    nLayers: 1,
    prevStateIds: null,
    tokenToId: { ...tokenToId, '<prev_state>': 237 },
    useMtp: true,
  });
  assert.equal(noop1.prefilledLen, 0);
  assert.equal(runCalls, 0);

  // No-op when <prev_state> is absent from vocab.json (existing checkpoints)
  const noop2 = await prefillPrevStateKv({
    ort: mockOrt,
    decoderSession: mockSession,
    encOutputs: encOut,
    pastK: initK,
    pastV: initV,
    nLayers: 1,
    prevStateIds: [237, 33, 55, 63, 238],
    tokenToId,
    useMtp: true,
  });
  assert.equal(noop2.prefilledLen, 0);
  assert.equal(runCalls, 0);

  // Active 1-shot [1, L] WebGPU prefill when <prev_state> exists and prevStateIds provided
  const active = await prefillPrevStateKv({
    ort: mockOrt,
    decoderSession: mockSession,
    encOutputs: encOut,
    pastK: initK,
    pastV: initV,
    nLayers: 1,
    prevStateIds: [237, 33, 55, 63, 238],
    tokenToId: { ...tokenToId, '<prev_state>': 237, '</prev_state>': 238 },
    useMtp: true,
  });
  assert.equal(active.prefilledLen, 5);
  assert.equal(runCalls, 1, 'WebGPU prefill must execute in a single [1, L] call');
  assert.equal(active.pastK[0].dims[2], 5);
  assert.equal(active.pastV[0].dims[2], 5);

  console.log('[PASS] (g) Multi-page tail state extraction, cross-page header carryover & 1-shot KV prefill');
}

// ---------------------------------------------------------------------------
// 5. bekern v2 Hybrid Compositional Grammar + Uint16Array LUT Speed Benchmark
// ---------------------------------------------------------------------------
{
  // Build a v2 vocab by extending the existing v1 vocab.json with v2 compositional tokens
  const v2Extra = ['time', 'tuplet-start', '/', 'multi-rest', '9'];
  const v2IdToToken = [...idToToken];
  for (const tok of v2Extra) {
    if (!v2IdToToken.includes(tok)) v2IdToToken.push(tok);
  }
  const v2TokenToId = Object.fromEntries(v2IdToToken.map((t, i) => [t, i]));
  const v2VocabSize = v2IdToToken.length;

  function makeV2Logits(overrides) {
    const arr = new Float32Array(v2VocabSize).fill(-10.0);
    for (const [tok, val] of Object.entries(overrides)) {
      const id = v2TokenToId[tok];
      assert.notEqual(id, undefined, `Unknown v2 vocab token: ${tok}`);
      arr[id] = val;
    }
    return arr;
  }

  // Verify v1 backward compatibility: v1 vocab has empty v2 LUTs (lutSlash empty)
  const fsaV1 = new BekernFsa(idToToken);
  assert.equal(fsaV1.lutSlash.length, 0, 'v1 vocab without "/" should have empty lutSlash');
  assert.ok(fsaV1.lutStep.length === 7, 'lutStep should have 7 pitch steps');
  assert.ok(fsaV1.lutDur.length === 9, 'lutDur should have 9 durations');
  assert.ok(fsaV1.lutOct.length >= 9, 'lutOct should have octave tokens');

  // Verify v2 LUT construction
  const fsaV2 = new BekernFsa(v2IdToToken);
  assert.equal(fsaV2.lutSlash.length, 1, 'v2 vocab should have 1 slash token in lutSlash');
  assert.equal(fsaV2.lutDigit.length, 10, 'v2 vocab should have 10 digits 0..9 in lutDigit');
  assert.equal(fsaV2.lutTimeDenDigit.length, 6, 'v2 vocab should have 6 time-denom digits {1,2,3,4,6,8}');

  // (a) Compositional time signature: `time 7 / 8` + hybrid fast-path `time-4-4`
  fsaV2.step(v2TokenToId['clef-G-2']);
  fsaV2.step(v2TokenToId['key+0']);
  fsaV2.step(v2TokenToId['time']);
  // After 'time': only non-zero digits allowed (not '/', not '0', not 'quarter', not 'C')
  const tNum = fsaV2.selectNextToken(
    makeV2Logits({ '/': 100, '0': 99, quarter: 98, C: 97, '7': 5 }),
    v2VocabSize,
  );
  assert.equal(v2IdToToken[tNum], '7');
  fsaV2.step(tNum);
  // After 'time 7': digits or '/' allowed (not 'quarter', not 'C')
  const tSlash = fsaV2.selectNextToken(
    makeV2Logits({ quarter: 100, C: 99, bar: 98, '/': 5 }),
    v2VocabSize,
  );
  assert.equal(v2IdToToken[tSlash], '/');
  fsaV2.step(tSlash);
  // After 'time 7 /': only time-denom digits {1,2,3,4,6,8} allowed (not '5', '7', '9', '0', '/')
  const tDen = fsaV2.selectNextToken(
    makeV2Logits({ '5': 100, '7': 99, '9': 98, '0': 97, '/': 96, quarter: 95, '8': 5 }),
    v2VocabSize,
  );
  assert.equal(v2IdToToken[tDen], '8');
  fsaV2.step(tDen);
  // After 'time 7 / 8': back to boundary, 'quarter' allowed (and bare '4' forbidden)
  const afterTime = fsaV2.selectNextToken(
    makeV2Logits({ '4': 100, '/': 99, quarter: 5 }),
    v2VocabSize,
  );
  assert.equal(v2IdToToken[afterTime], 'quarter');

  // (b) Compositional tuplet: `tuplet-start 5 / 4` -> note -> `tuplet-stop`
  fsaV2.step(v2TokenToId['tuplet-start']);
  const tupA = fsaV2.selectNextToken(
    makeV2Logits({ '/': 100, '0': 99, quarter: 98, '5': 5 }),
    v2VocabSize,
  );
  assert.equal(v2IdToToken[tupA], '5');
  fsaV2.step(tupA);
  const tupSlash = fsaV2.selectNextToken(
    makeV2Logits({ quarter: 100, bar: 99, '/': 5 }),
    v2VocabSize,
  );
  assert.equal(v2IdToToken[tupSlash], '/');
  fsaV2.step(tupSlash);

  // Test clone() fidelity mid-compositional state!
  const clonedMidTup = fsaV2.clone();
  assert.equal(clonedMidTup.compState, fsaV2.compState);
  assert.equal(clonedMidTup.compDigits, fsaV2.compDigits);
  assert.equal(clonedMidTup.compVal, fsaV2.compVal);
  // Mutate clone: finish tuplet-start 5 / 4 and emit a note
  clonedMidTup.step(v2TokenToId['4']);
  clonedMidTup.step(v2TokenToId['eighth']);
  clonedMidTup.step(v2TokenToId['C']);
  clonedMidTup.step(v2TokenToId['4']);
  assert.equal(clonedMidTup.tupletDepth[0], 1, 'Clone should have drained compositional tuplet into depth=1');
  // Parent must still be right after `tuplet-start 5 /` expecting a non-zero digit!
  assert.equal(fsaV2.tupletDepth[0], 0, 'Parent tupletDepth must remain 0 after clone mutation');
  const tupN = fsaV2.selectNextToken(
    makeV2Logits({ quarter: 100, '/': 99, '0': 98, '4': 5 }),
    v2VocabSize,
  );
  assert.equal(v2IdToToken[tupN], '4');
  fsaV2.step(tupN);
  // After `tuplet-start 5 / 4`, boundary token 'eighth' commits tuplet and drains into tupletDepth
  const tupNoteDur = fsaV2.selectNextToken(
    makeV2Logits({ '/': 100, C: 99, eighth: 5 }),
    v2VocabSize,
  );
  assert.equal(v2IdToToken[tupNoteDur], 'eighth');
  fsaV2.step(tupNoteDur);
  fsaV2.step(v2TokenToId['C']);
  fsaV2.step(v2TokenToId['4']);
  // tuplet-stop must now be allowed!
  const tupStop = fsaV2.selectNextToken(
    makeV2Logits({ '/': 100, 'tuplet-stop': 5 }),
    v2VocabSize,
  );
  assert.equal(v2IdToToken[tupStop], 'tuplet-stop');
  fsaV2.step(tupStop);
  fsaV2.step(v2TokenToId['bar']);

  // (c) Compositional multi-rest: `multi-rest 1 6 bar`
  fsaV2.step(v2TokenToId['multi-rest']);
  const mr1 = fsaV2.selectNextToken(
    makeV2Logits({ bar: 100, '0': 99, quarter: 98, '1': 5 }),
    v2VocabSize,
  );
  assert.equal(v2IdToToken[mr1], '1');
  fsaV2.step(mr1);
  const mr2 = fsaV2.selectNextToken(
    makeV2Logits({ quarter: 100, '/': 99, '6': 5 }),
    v2VocabSize,
  );
  assert.equal(v2IdToToken[mr2], '6');
  fsaV2.step(mr2);
  const mrBar = fsaV2.selectNextToken(
    makeV2Logits({ quarter: 100, '/': 99, bar: 5 }),
    v2VocabSize,
  );
  assert.equal(v2IdToToken[mrBar], 'bar');
  fsaV2.step(mrBar);
  // After `multi-rest 1 6 bar`: back to boundary, 'quarter' allowed and bare '4' forbidden
  const afterMr = fsaV2.selectNextToken(
    makeV2Logits({ '4': 100, '/': 99, quarter: 5 }),
    v2VocabSize,
  );
  assert.equal(v2IdToToken[afterMr], 'quarter');

  // (d) V8 throughput micro-benchmark: 3,000 realistic decode steps (mixed narrow + broad states)
  const benchFsa = new BekernFsa(v2IdToToken);
  const benchLogits = new Float32Array(v2VocabSize);
  for (let i = 0; i < v2VocabSize; i++) benchLogits[i] = Math.sin(i * 1.3);
  // Bias note sequence tokens slightly so the stream exercises boundary -> dur -> step -> oct -> tail
  benchLogits[v2TokenToId['quarter']] = 2.0;
  benchLogits[v2TokenToId['C']] = 2.0;
  benchLogits[v2TokenToId['4']] = 2.0;

  // Warmup V8 JIT (500 steps)
  for (let s = 0; s < 500; s++) {
    const id = benchFsa.selectNextToken(benchLogits, v2VocabSize, 0);
    benchFsa.step(id);
  }
  benchFsa.reset();

  const N_STEPS = 3000;
  const t0 = performance.now();
  for (let s = 0; s < N_STEPS; s++) {
    const id = benchFsa.selectNextToken(benchLogits, v2VocabSize, 0);
    benchFsa.step(id);
  }
  const elapsedMs = performance.now() - t0;
  const msPerStep = elapsedMs / N_STEPS;
  assert.ok(msPerStep < 0.05, `BekernFsa v2 LUT throughput too slow: ${msPerStep.toFixed(6)} ms/step`);
  console.log(
    `[PASS] (h) bekern v2 compositional grammar (time 7 / 8, tuplet-start 5 / 4, multi-rest 1 6 bar, clone()) + V8 LUT bench: ${msPerStep.toFixed(6)} ms/step (${elapsedMs.toFixed(3)} ms / ${N_STEPS} steps)`,
  );
}

// ---------------------------------------------------------------------------
// bekern+ vocab-265 extension (Iter14/Iter15 token set): post-237 dynamics,
// articulations, ottava/volta, tup-open/tup-close, <staff> must classify,
// decode, and stitch losslessly.
// ---------------------------------------------------------------------------
{
  const v14 = JSON.parse(await fs.readFile(path.join(__dirname, 'models', 'iter14', 'vocab.json'), 'utf8'));
  const idToToken265 = v14.vocab;
  assert.equal(idToToken265.length, 265, 'iter14 vocab must hold 265 tokens');
  const t2id = Object.fromEntries(idToToken265.map((t, i) => [t, i]));
  const mkLogits265 = (overrides) => {
    const arr = new Float32Array(265).fill(-10.0);
    for (const [tok, val] of Object.entries(overrides)) {
      assert.notEqual(t2id[tok], undefined, `Unknown 265-vocab token: ${tok}`);
      arr[t2id[tok]] = val;
    }
    return arr;
  };
  const NEW_CONTENT_TOKENS = [
    'dyn-sfp', 'dyn-fz', 'dyn-rfz', 'dyn-sffz', 'dyn-ppp', 'dyn-fff', 'dyn-fp', 'dyn-sf',
    'art-arpeggiate', 'art-trill', 'art-tremolo', 'art-mordent', 'art-turn',
    'art-staccatissimo', 'art-up-bow', 'art-down-bow', 'art-soft-accent',
    'ottava-8va', 'ottava-8vb', 'ottava-stop', 'volta-1', 'volta-2',
    'tup-open', 'tup-close', '<staff>', 'cue', 'xstaff-up', 'xstaff-down',
  ];
  assert.equal(NEW_CONTENT_TOKENS.length, 28);

  // 1. Every new content token classifies to a non-zero FSA class
  {
    const fsa = new BekernFsa(idToToken265);
    for (const tok of NEW_CONTENT_TOKENS) {
      assert.notEqual(fsa.tokenClass[t2id[tok]], 0, `${tok} must classify non-zero`);
    }
    console.log('[PASS] (v265-a) all 28 bekern+ extension tokens classify non-zero');
  }

  // 2. Boundary families are selectable in BODY; tail modifiers after a note
  {
    for (const tok of ['dyn-sfp', 'volta-1', 'ottava-8va', 'tup-open', '<staff>']) {
      const fsa = new BekernFsa(idToToken265);
      fsa.step(t2id['clef-G-2']);
      fsa.step(t2id['key+0']);
      fsa.step(t2id['time-4-4']);
      const id = fsa.selectNextToken(mkLogits265({ [tok]: 100, bar: 1 }), 265);
      assert.equal(idToToken265[id], tok, `${tok} must be selectable in BODY`);
    }
    for (const tok of ['art-trill', 'cue', 'xstaff-up']) {
      const fsa = new BekernFsa(idToToken265);
      fsa.step(t2id['clef-G-2']);
      fsa.step(t2id['key+0']);
      fsa.step(t2id['time-4-4']);
      fsa.step(t2id['quarter']);
      fsa.step(t2id['C']);
      fsa.step(t2id['4']);
      const id = fsa.selectNextToken(mkLogits265({ [tok]: 100, bar: 1 }), 265);
      assert.equal(idToToken265[id], tok, `${tok} must be selectable in pitch tail`);
    }
    console.log('[PASS] (v265-b) boundary families in BODY, modifiers in pitch tail');
  }

  // 3. tup-open composes (actual digit, normal digit), commits depth, tup-close releases it
  // (no-slash vocab form, mirroring Python tup-open-a/n without SLASH in vocab_map)
  {
    const fsa = new BekernFsa(idToToken265);
    fsa.step(t2id['clef-G-2']);
    fsa.step(t2id['key+0']);
    fsa.step(t2id['time-4-4']);
    fsa.step(t2id['tup-open']);
    fsa.step(t2id['3']);
    fsa.step(t2id['2']);
    fsa.step(t2id['quarter']); // duration onset drains pending -> depth 1
    fsa.step(t2id['D']);
    fsa.step(t2id['4']); // note complete -> pitch tail, tup-close allowed
    const closeId = fsa.selectNextToken(mkLogits265({ 'tup-close': 100, bar: 1 }), 265);
    assert.equal(idToToken265[closeId], 'tup-close', 'tup-close must be allowed at depth 1');
    fsa.step(closeId);
    const staffId = fsa.selectNextToken(mkLogits265({ '<staff>': 100, bar: 1 }), 265);
    assert.equal(idToToken265[staffId], '<staff>', '<staff> allowed once tuplet closed');
    console.log('[PASS] (v265-c) tup-open digit composition + tup-close depth accounting');
  }

  // 4. <staff> is forbidden while a tuplet is open
  {
    const fsa = new BekernFsa(idToToken265);
    fsa.step(t2id['clef-G-2']);
    fsa.step(t2id['key+0']);
    fsa.step(t2id['time-4-4']);
    fsa.step(t2id['tup-open']);
    fsa.step(t2id['3']);
    fsa.step(t2id['2']);
    fsa.step(t2id['quarter']);
    fsa.step(t2id['D']);
    fsa.step(t2id['4']); // depth 1 now (bracket open across the note)
    const id = fsa.selectNextToken(mkLogits265({ '<staff>': 100, bar: 50 }), 265);
    assert.notEqual(idToToken265[id], '<staff>', '<staff> must be forbidden inside open tuplet');
    console.log('[PASS] (v265-d) <staff> forbidden inside open tuplet');
  }

  // 5. Stitch preserves the new tokens (no silent drops)
  {
    const src = 'clef-G-2 key+0 time-4-4 <staff> quarter C 4 dyn-sfp art-trill bar volta-1 ottava-8va tup-open 3 2 quarter D 4 tup-close bar';
    const clean = sanitizeBekernForMscz(src);
    const kept = new Set(clean.split(/\s+/));
    for (const t of ['<staff>', 'dyn-sfp', 'art-trill', 'volta-1', 'ottava-8va', 'tup-open', '3', '2', 'tup-close']) {
      assert.ok(kept.has(t), `stitch must preserve ${t}`);
    }
    console.log('[PASS] (v265-e) stitch preserves extension + tup-open digits + <staff>');
  }
}

// ---------------------------------------------------------------------------
// Python-grammar parity for the browser FSA (grammar.py PrefixState guards):
// tup-open digit range, identity ban, tuplet depth cap, direction-run cap,
// consecutive-identical direction block, <staff> per-bar cap.
// ---------------------------------------------------------------------------
{
  const v14 = JSON.parse(await fs.readFile(path.join(__dirname, 'models', 'iter14', 'vocab.json'), 'utf8'));
  const V = v14.vocab;
  const t2id = Object.fromEntries(V.map((t, i) => [t, i]));
  const mk = (vocab, overrides) => {
    const ids = Object.fromEntries(vocab.map((t, i) => [t, i]));
    const arr = new Float32Array(vocab.length).fill(-10.0);
    for (const [tok, val] of Object.entries(overrides)) {
      assert.notEqual(ids[tok], undefined, `Unknown token: ${tok}`);
      arr[ids[tok]] = val;
    }
    return arr;
  };
  const pick = (fsa, vocab, overrides) => vocab[fsa.selectNextToken(mk(vocab, overrides), vocab.length)];
  const feed = (fsa, vocab, toks) => {
    const ids = Object.fromEntries(vocab.map((t, i) => [t, i]));
    for (const t of toks) {
      assert.notEqual(ids[t], undefined, `Unknown token: ${t}`);
      fsa.step(ids[t]);
    }
  };
  const HDR = ['clef-G-2', 'key+0', 'time-4-4'];

  // (par-a) tup-open digits are 1..8 only (no '0'; '9' only when the vocab has it)
  {
    const fsa = new BekernFsa(V);
    feed(fsa, V, [...HDR, 'tup-open']);
    assert.equal(pick(fsa, V, { '0': 100, '3': 1 }), '3', "tup-open actual must reject '0'");
    feed(fsa, V, ['3']);
    assert.equal(pick(fsa, V, { '0': 100, '2': 1 }), '2', "tup-open normal must reject '0'");
    const V9 = [...V, '9'];
    const f9 = new BekernFsa(V9);
    feed(f9, V9, [...HDR, 'tup-open']);
    assert.equal(pick(f9, V9, { '9': 100, '3': 1 }), '9', "'9' allowed as tup-open actual when in vocab");
    console.log('[PASS] (par-a) tup-open digit range 1..8 (+9 if in vocab)');
  }

  // (par-b) identity-tuplet ban mirrors Python: only when max depth > 1 or vocab has '9'
  {
    const f1 = new BekernFsa(V);
    feed(f1, V, [...HDR, 'tup-open', '3']);
    assert.equal(pick(f1, V, { '3': 100, '2': 1 }), '3', 'default (depth 1, no 9): identity allowed like Python');
    const f2 = new BekernFsa(V, { maxTupletDepth: 2 });
    feed(f2, V, [...HDR, 'tup-open', '3']);
    assert.equal(pick(f2, V, { '3': 100, '2': 1 }), '2', 'depth>1: identity 3:3 banned');
    const V9 = [...V, '9'];
    const f3 = new BekernFsa(V9);
    feed(f3, V9, [...HDR, 'tup-open', '3']);
    assert.equal(pick(f3, V9, { '3': 100, '2': 1 }), '2', "vocab with '9': identity 3:3 banned");
    console.log('[PASS] (par-b) identity tuplet ban parity');
  }

  // (par-c) tuplet depth cap: pending/open tuplet blocks another opener (default depth 1)
  {
    const f = new BekernFsa(V);
    feed(f, V, [...HDR, 'tup-open', '3', '2']);
    for (const opener of ['tup-open', 'tuplet-start-3-2']) {
      const got = pick(f, V, { [opener]: 100, quarter: 1 });
      assert.equal(got, 'quarter', `${opener} blocked at depth cap`);
    }
    feed(f, V, ['quarter', 'D', '4']);
    assert.equal(pick(f, V, { 'tup-open': 100, 'tup-close': 50 }), 'tup-close', 'open tuplet blocks nested tup-open');
    const f2 = new BekernFsa(V, { maxTupletDepth: 2 });
    feed(f2, V, [...HDR, 'tup-open', '3', '2']);
    assert.equal(pick(f2, V, { 'tup-open': 100, quarter: 1 }), 'tup-open', 'depth 2 allows a second opener');
    console.log('[PASS] (par-c) tuplet depth cap parity');
  }

  // (par-d) direction-run cap (3) + consecutive identical direction block
  {
    const f = new BekernFsa(V);
    feed(f, V, HDR);
    assert.equal(pick(f, V, { 'dyn-p': 100, bar: 1 }), 'dyn-p');
    feed(f, V, ['dyn-p']);
    assert.notEqual(pick(f, V, { 'dyn-p': 100, 'dyn-f': 50 }), 'dyn-p', 'identical consecutive direction blocked');
    feed(f, V, ['dyn-f', 'dyn-mf']);
    const got = pick(f, V, { 'dyn-mp': 100, 'hairpin-stop': 90, 'ottava-8va': 80, quarter: 1 });
    assert.equal(got, 'quarter', 'MAX_CONSEC_DIR_TOKENS=3 reached: no 4th direction token');
    // a note resets the run
    feed(f, V, ['quarter', 'D', '4']);
    assert.equal(pick(f, V, { 'dyn-mp': 100, bar: 1 }), 'dyn-mp', 'note resets direction run');
    // clone() carries the guard state
    const g = f.clone();
    feed(g, V, ['dyn-mp']);
    assert.notEqual(pick(g, V, { 'dyn-mp': 100, bar: 1 }), 'dyn-mp');
    assert.equal(pick(f, V, { 'dyn-mp': 100, bar: 1 }), 'dyn-mp', 'clone must not alias parent state');
    console.log('[PASS] (par-d) direction-run cap + identical-direction block');
  }

  // (par-e) <staff> per-bar cap (24); barline resets it
  {
    const f = new BekernFsa(V);
    feed(f, V, HDR);
    for (let i = 0; i < 24; i++) feed(f, V, ['<staff>']);
    assert.notEqual(pick(f, V, { '<staff>': 100, quarter: 1 }), '<staff>', '25th <staff> in a bar blocked');
    feed(f, V, ['bar']);
    assert.equal(pick(f, V, { '<staff>': 100, quarter: 1 }), '<staff>', 'bar resets the staff counter');
    console.log('[PASS] (par-e) MAX_STAVES_PER_BAR cap');
  }
}

// ---------------------------------------------------------------------------
// Vocab drift guard: every token in the shipped web vocabs AND in the Python
// training vocab (data.VOCAB) must classify non-zero in the JS FSA, and each
// token family must share one class - new tokens can never be silently
// masked out (the dyn-ppp/fff/fp/sf bug).
// ---------------------------------------------------------------------------
{
  const checkVocab = (label, vocab) => {
    const fsa = new BekernFsa(vocab);
    const missing = vocab.filter((t, i) => fsa.tokenClass[i] === 0);
    assert.deepEqual(missing, [], `${label}: tokens unclassified by the JS FSA (would be masked out): ${missing.join(' ')}`);
    const cls = (t) => fsa.tokenClass[vocab.indexOf(t)];
    const families = [['dyn-', 'dyn-p'], ['hairpin-', 'hairpin-stop'], ['ottava-', 'ottava-stop'],
      ['volta-', 'volta-1'], ['art-', 'art-trill'], ['tie-', 'tie-start'], ['slur-', 'slur-start'], ['voice-', 'voice-1']];
    for (const [prefix, ref] of families) {
      if (!vocab.includes(ref)) continue;
      for (const t of vocab) {
        if (!t.startsWith(prefix)) continue;
        const sameFamily = prefix === 'dyn-' || prefix === 'hairpin-' || prefix === 'ottava-' || prefix === 'volta-'
          ? ((fsa.tokenClass[vocab.indexOf(t)] & cls('dyn-p')) !== 0)
          : cls(t) === cls(ref);
        assert.ok(sameFamily, `${label}: ${t} must share the class of ${ref}`);
      }
    }
  };
  for (const rel of ['models/vocab.json', 'models/iter14/vocab.json', 'models/iter15/vocab.json']) {
    const vocab = JSON.parse(await fs.readFile(path.join(__dirname, rel), 'utf8')).vocab;
    checkVocab(rel, vocab);
  }
  // Python training vocab (single source of truth) when a Python interpreter is available.
  const { spawnSync } = await import('node:child_process');
  const repo = path.join(__dirname, '..');
  const code = "import sys,json;sys.path.insert(0,'tmp-train/mvd');import data;print(json.dumps(list(data.VOCAB)))";
  const pys = [path.join(repo, '.venv', 'Scripts', 'python.exe'), path.join(repo, '.venv', 'bin', 'python'), 'python3', 'python'];
  let pyVocab = null;
  for (const py of pys) {
    const r = spawnSync(py, ['-c', code], { cwd: repo, encoding: 'utf8', env: { ...process.env, CUDA_VISIBLE_DEVICES: '' } });
    if (r.status === 0) {
      try { pyVocab = JSON.parse(r.stdout.trim().split('\n').pop()); break; } catch { /* next */ }
    }
  }
  if (pyVocab) {
    assert.ok(pyVocab.length > 200, 'python VOCAB looks truncated');
    checkVocab('python data.VOCAB', pyVocab);
    console.log(`[PASS] (vocab-drift) JS FSA classifies all ${pyVocab.length} Python VOCAB tokens + web vocabs`);
  } else {
    console.log('[SKIP] (vocab-drift) no python interpreter; web vocabs checked only');
  }
}
// Model-dir hygiene: every artifact URL must resolve under the picked model root
// (a dir without a v2 manifest must not silently fall back to the shipped student).
{
  const src = await fs.readFile(path.join(__dirname, 'worker.js'), 'utf8');
  const hits = src.split('\n').filter((l) => l.includes('./models') && !l.trim().startsWith('//'));
  assert.equal(hits.length, 1, `only the modelRoot default may hardcode ./models, got: ${hits.join(' | ')}`);
  assert.ok(hits[0].includes('state.modelRoot ='), 'the single ./models literal is the modelRoot default');
  console.log('[PASS] (models-root) no hardcoded ./models outside the modelRoot default');
}

// ---------------------------------------------------------------------------
// Compositional v2 sanitizer handlers (time, tuplet-start, multi-rest, /)
// and bekern_full bypass in sanitizeBekernForMscz
// ---------------------------------------------------------------------------
{
  const compSrc =
    'clef-G-2 key+0 time 1 2 / 8 tuplet-start 3 / 2 eighth C 4 eighth D 4 eighth E 4 tuplet-stop bar multi-rest 1 2 bar';
  const compClean = sanitizeBekernForMscz(compSrc);
  assert.equal(compClean, compSrc, 'Compositional v2 tokens (time, tuplet-start, multi-rest, /) must be preserved');

  // Dangling/malformed compositional prefixes are dropped cleanly
  const badComp = 'clef-G-2 key+0 time 3 bar quarter C 4 bar tuplet-start 3 bar multi-rest bar';
  const badCompClean = sanitizeBekernForMscz(badComp);
  assert.equal(badCompClean, 'clef-G-2 key+0 bar quarter C 4 bar bar bar');

  // bekernFull preserves tokens 265..746 while stripping lyric words inside <sys_lyr> (Lyrics-Free Always-OCR)
  const fullSrc = '<schema:full> <part> clef-G-2 key+0 time-4-4 quarter C 4 stem-up <sys_lyr> v=1 @0 hello lyr-beg </text_span> bar';
  const fullExpected = '<schema:full> <part> clef-G-2 key+0 time-4-4 quarter C 4 stem-up <sys_lyr> v=1 @0 lyr-beg </text_span> bar';
  assert.equal(sanitizeBekernForMscz(fullSrc, { bekernFull: true }), fullExpected);

  // compileBekernWithFallback forwards { bekernFull } to sanitizeBekernForMscz
  let seenByCompiler = null;
  const fullCompRes = compileBekernWithFallback(fullSrc, 'Bekern Full Test', {
    bekernFull: true,
    toMsczAndMusicXml: (txt, title) => {
      seenByCompiler = txt;
      return {
        msczBytes: bekernToMscz(txt, title),
        musicXml: bekernToMusicXml(txt, title),
      };
    },
  });
  assert.equal(seenByCompiler, fullExpected, 'compileBekernWithFallback({ bekernFull: true }) must preserve bekern-full tokens & strip lyric words');
  assert.equal(fullCompRes.bekern, fullExpected);
  assertValidZip(fullCompRes.msczBytes, 'bekern-full compileBekernWithFallback');
  assert.ok(fullCompRes.musicXml.includes('<score-partwise'));
  console.log('[PASS] (v2-comp + bekern-full) compositional sanitizer handlers + bekern_full bypass + compileBekernWithFallback');
}

// ---------------------------------------------------------------------------
// BekernFullSyntaxFsa pure-syntax parity tests (B5)
// ---------------------------------------------------------------------------
{
  const bfVocab = [
    ...idToToken,
    '<schema:full>', '<part>', '<staff-def>', 'stem-up', 'beam-start',
    '<chord>', 'grace-slash', 'unpitched', 'marcato', 'slur-1-open', 'slur-1-close',
    '<sys_lyr>', '<harm>', '<tempo>', '<dir>', '<reh>', '<fb>', '<part_name>',
    '</text_span>', 'lyr-beg', 'lyr-mid', 'lyr-end', 'lyr-ext', '@0', '@1', 'v=1',
  ];
  const bfTokToId = Object.fromEntries(bfVocab.map((t, i) => [t, i]));
  const bfSize = bfVocab.length;
  const makeBfLogits = (overrides) => {
    const arr = new Float32Array(bfSize).fill(-10.0);
    for (const [tok, val] of Object.entries(overrides)) {
      const id = bfTokToId[tok];
      assert.notEqual(id, undefined, `Unknown bfVocab token: ${tok}`);
      arr[id] = val;
    }
    return arr;
  };

  const bf = new BekernFullSyntaxFsa(bfVocab);

  // 1. At boundary: Layer 0/1/2 tokens (>=265) are allowed; <pad>, <bos>, </text_span>, @0, lyr-beg, bare 'F' are forbidden
  const pick0 = bf.selectNextToken(
    makeBfLogits({ '<pad>': 100, '<bos>': 99, '</text_span>': 98, '@0': 97, 'lyr-beg': 96, F: 95, '<schema:full>': 5 }),
    bfSize,
  );
  assert.equal(bfVocab[pick0], '<schema:full>');
  bf.step(pick0);

  // Layer 0/1/2 tokens like stem-up, marcato, slur-1-open are allowed at boundary
  const pickExt = bf.selectNextToken(makeBfLogits({ 'stem-up': 8, bar: 1 }), bfSize);
  assert.equal(bfVocab[pickExt], 'stem-up');
  bf.step(pickExt);

  // 2. Balanced text-span open/close: inside <sys_lyr>, <eos>, <sys>, nested <harm>, and music tokens are forbidden;
  //    only Layer-3 body tokens (@0, v=1, lyr-beg) and </text_span> are allowed.
  bf.step(bfTokToId['<sys_lyr>']);
  assert.equal(bf.inTextSpan, true);
  const inSpan1 = bf.selectNextToken(
    makeBfLogits({ '<eos>': 100, '<sys>': 99, '<harm>': 98, quarter: 97, bar: 96, '@0': 4 }),
    bfSize,
  );
  assert.equal(bfVocab[inSpan1], '@0');
  bf.step(inSpan1);

  const inSpanClose = bf.selectNextToken(
    makeBfLogits({ '<eos>': 100, '<sys>': 99, '<part_name>': 98, '</text_span>': 2 }),
    bfSize,
  );
  assert.equal(bfVocab[inSpanClose], '</text_span>');
  bf.step(inSpanClose);
  assert.equal(bf.inTextSpan, false);

  // After </text_span>, </text_span> is forbidden again and <eos> is allowed
  const afterClose = bf.selectNextToken(
    makeBfLogits({ '</text_span>': 100, '@1': 99, '<eos>': 3 }),
    bfSize,
  );
  assert.equal(bfVocab[afterClose], '<eos>');

  // 3. No illegal trailing partial tokens: quarter -> step -> oct; rest -> dur; <chord>/grace-slash -> dur|unpitched
  bf.step(bfTokToId['quarter']);
  assert.equal(
    bfVocab[bf.selectNextToken(makeBfLogits({ '<eos>': 100, bar: 99, '4': 98, '<sys_lyr>': 97, C: 2 }), bfSize)],
    'C',
  );
  bf.step(bfTokToId['C']);
  assert.equal(
    bfVocab[bf.selectNextToken(makeBfLogits({ '<eos>': 100, bar: 99, C: 98, '4': 2 }), bfSize)],
    '4',
  );
  bf.step(bfTokToId['4']);

  // rest -> only duration allowed
  bf.step(bfTokToId['rest']);
  assert.equal(
    bfVocab[bf.selectNextToken(makeBfLogits({ '<eos>': 100, bar: 99, C: 98, eighth: 2 }), bfSize)],
    'eighth',
  );
  bf.step(bfTokToId['eighth']);

  // <chord> -> dur or unpitched; unpitched -> dur -> step -> oct
  bf.step(bfTokToId['<chord>']);
  assert.equal(
    bfVocab[bf.selectNextToken(makeBfLogits({ '<eos>': 100, bar: 99, unpitched: 4 }), bfSize)],
    'unpitched',
  );
  bf.step(bfTokToId['unpitched']);
  assert.equal(
    bfVocab[bf.selectNextToken(makeBfLogits({ '<eos>': 100, unpitched: 99, quarter: 3 }), bfSize)],
    'quarter',
  );
  bf.step(bfTokToId['quarter']);
  bf.step(bfTokToId['G']);
  bf.step(bfTokToId['4']);

  // 4. clone() preserves independent state (MTP drafting parity)
  bf.step(bfTokToId['<harm>']);
  const bfClone = bf.clone();
  bfClone.step(bfTokToId['</text_span>']);
  assert.equal(bf.inTextSpan, true, 'clone() must not mutate original FSA');
  assert.equal(bfClone.inTextSpan, false);

  // 5. Speed check (< 0.1 ms/step)
  bf.reset();
  const bfBench = new Float32Array(bfSize);
  for (let i = 0; i < bfSize; i++) bfBench[i] = Math.sin(i * 1.1);
  const tBf0 = performance.now();
  for (let s = 0; s < 3072; s++) {
    const id = bf.selectNextToken(bfBench, bfSize);
    bf.step(id);
  }
  const bfMsPerStep = (performance.now() - tBf0) / 3072;
  assert.ok(bfMsPerStep < 0.1, `BekernFullSyntaxFsa too slow: ${bfMsPerStep.toFixed(4)} ms/step`);
  console.log(`[PASS] (B5 bekern-full-fsa) BekernFullSyntaxFsa pure-syntax parity & speed (${bfMsPerStep.toFixed(4)} ms/step)`);
}

// ---------------------------------------------------------------------------
// 9. Regression: bekern-full dangling prefix before <staff> & fallback header
// ---------------------------------------------------------------------------
{
  // (a) Dangling `chord` / `<chord>` / `grace` before `<staff>` would otherwise
  // trigger `unexpected token "<staff>" in measure 0` in mscz-rs WASM.
  const badStaff =
    '<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 ' +
    '<staff-def> clef-F-4 key+0 time-4-4 ' +
    'voice-1 quarter C 4 chord <staff> voice-1 quarter C 3 bar';
  assert.throws(
    () => bekernToMscz(badStaff, 'Bad Staff'),
    /unexpected token "<staff>" in measure 0/,
    'Raw mscz-rs must reject dangling chord before <staff>',
  );
  const sanStaff = sanitizeBekernForMscz(badStaff, { bekernFull: true });
  assert.ok(!sanStaff.includes('chord <staff>'), 'Sanitizer must strip dangling chord before <staff>');
  const resStaff = compileBekernWithFallback(badStaff, 'Bad Staff', { bekernFull: true });
  assertValidZip(resStaff.msczBytes, 'bekern-full dangling chord before <staff>');
  assert.equal(resStaff.usedFallback, false, 'Sanitizer should fix dangling chord before fallback');

  // (b) Measure-by-measure fallback on a multi-staff bekern-full score MUST
  // preserve `<schema:full> <part> <staff-def> ...` on every measure probe
  // (previously splitSystemIntoHeaderAndMeasures returned header=[] and dropped
  // all subsequent measures!).
  const bfScore =
    '<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 ' +
    '<staff-def> clef-F-4 key+0 time-4-4 ' +
    'voice-1 quarter C 4 quarter D 4 half E 4 <staff> voice-1 whole C 3 bar ' +
    'voice-1 quarter F 4 quarter G 4 half A 4 <staff> voice-1 whole F 3 bar ' +
    'voice-1 whole G 4 <staff> voice-1 whole G 3 bar-light-heavy';
  const bfWarnings = [];
  const resBf = compileBekernWithFallback(bfScore, 'BF Fallback', {
    bekernFull: true,
    toMscz: (txt, title) => {
      if (txt.includes('quarter F 4 quarter G 4')) {
        throw new Error('simulated malformed measure 2');
      }
      return bekernToMscz(txt, title);
    },
    toMusicXml: bekernToMusicXml,
    onWarn: (m) => bfWarnings.push(m),
  });
  assertValidZip(resBf.msczBytes, 'bekern-full measure-by-measure fallback');
  assert.equal(resBf.usedFallback, true);
  assert.equal(resBf.droppedMeasures, 1, 'Should drop ONLY the 1 bad measure, not all subsequent measures');
  assert.ok(resBf.bekern.includes('whole G 4'), 'Valid measure 3 must survive bekern-full fallback');
  console.log('[PASS] (telemetry-reg) bekern-full dangling-prefix sanitizer + multi-staff fallback header preservation');
}

// ---------------------------------------------------------------------------
// 10. Regression: bekern-full tup-open FSA + sanitizer recomposition + text_span
//     auto-close + <multirest> recomposition (Partituur_rotated.pdf telemetry)
// ---------------------------------------------------------------------------
{
  const bfVocab = [
    '<pad>', '<bos>', '<eos>', '<sys>', '<schema:full>', '<part>', '<staff-def>',
    'clef-G-2', 'key+0', 'time-4-4', '<staff>', 'bar', 'bar-light-heavy',
    'voice-1', 'quarter', 'eighth', 'C', 'D', 'E', '4', '3', '2', '1', '6', ':',
    'tup-open', 'tup-close', '<multirest>', '<tempo>', '@65', '@108', '</text_span>',
  ];
  const bfId = Object.fromEntries(bfVocab.map((t, i) => [t, i]));
  const mkBfLogits = (overrides) => {
    const arr = new Float32Array(bfVocab.length).fill(-10.0);
    for (const [tok, val] of Object.entries(overrides)) {
      arr[bfId[tok]] = val;
    }
    return arr;
  };

  // (a) BekernFullSyntaxFsa enforces tup-open -> digit (1..9) -> ':' or digit -> digit (1..9)
  const fsa = new BekernFullSyntaxFsa(bfVocab);
  fsa.step(bfId['tup-open']);
  const aId = fsa.selectNextToken(mkBfLogits({ quarter: 100, '<staff>': 90, '3': 1 }), bfVocab.length);
  assert.equal(bfVocab[aId], '3', 'after tup-open, FSA must force positive digit, not quarter/<staff>');
  fsa.step(aId);
  const sepId = fsa.selectNextToken(mkBfLogits({ quarter: 100, ':': 5, '2': 1 }), bfVocab.length);
  assert.equal(bfVocab[sepId], ':', 'after tup-open A, FSA must allow ":" separator');
  fsa.step(sepId);
  const nId = fsa.selectNextToken(mkBfLogits({ quarter: 100, '2': 1 }), bfVocab.length);
  assert.equal(bfVocab[nId], '2', 'after tup-open A ":", FSA must force positive digit N');
  fsa.step(nId);
  const nextId = fsa.selectNextToken(mkBfLogits({ eighth: 50, '2': 1 }), bfVocab.length);
  assert.equal(bfVocab[nextId], 'eighth', 'after tup-open A : N, FSA returns to boundary');

  // (b) Sanitizer recomposes `tup-open 3 : 2` -> `tup-open-3:2`, recomposes
  //     `<multirest> 1 6` -> `<multirest> multirest-16`, and auto-closes unclosed text spans
  const rawCompose =
    '<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 ' +
    '<tempo> @65 @108 <sys> ' +
    'voice-1 tup-open 3 : 2 eighth C 4 eighth D 4 eighth E 4 tup-close quarter C 4 quarter D 4 bar ' +
    '<multirest> 1 6 bar-light-heavy <tempo> @65';
  const sanCompose = sanitizeBekernForMscz(rawCompose, { bekernFull: true });
  assert.ok(sanCompose.includes('tup-open-3:2'), `expected tup-open-3:2 in: ${sanCompose}`);
  assert.ok(sanCompose.includes('<multirest> multirest-16'), `expected <multirest> multirest-16 in: ${sanCompose}`);
  assert.ok(sanCompose.includes('@108 </text_span> <sys>'), `expected auto-closed text_span before <sys> in: ${sanCompose}`);
  assert.ok(sanCompose.endsWith('</text_span>'), `expected auto-closed text_span at EOS in: ${sanCompose}`);

  // (c) Malformed `tup-open` (missing A N) previously threw `bad tup-open in measure 0: expected A N`
  //     and dropped measures in WASM; sanitizer MUST strip it so mscz-rs compiles with 0 dropped measures.
  const badTup =
    '<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 ' +
    'voice-1 tup-open quarter C 4 quarter D 4 half E 4 tup-close bar-light-heavy';
  assert.throws(
    () => bekernToMscz(badTup, 'Bad Tup'),
    /bad tup-open in measure 0/,
    'Raw mscz-rs must reject malformed tup-open without A N',
  );
  const resTup = compileBekernWithFallback(badTup, 'Bad Tup', { bekernFull: true });
  assertValidZip(resTup.msczBytes, 'bekern-full malformed tup-open sanitized');
  assert.equal(resTup.usedFallback, false, 'Sanitizer must fix malformed tup-open before fallback');
  assert.equal(resTup.droppedMeasures, 0, 'Zero measures should be dropped after tup-open sanitization');

  // (d) Valid recomposed `tup-open 3 : 2` compiles cleanly through WASM
  const goodTup =
    '<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 ' +
    'voice-1 tup-open 3 : 2 eighth C 4 eighth D 4 eighth E 4 tup-close half G 4 quarter C 4 bar-light-heavy';
  const resGoodTup = compileBekernWithFallback(goodTup, 'Good Tup', { bekernFull: true });
  assertValidZip(resGoodTup.msczBytes, 'bekern-full recomposed tup-open-3:2');
  assert.equal(resGoodTup.usedFallback, false, 'Recomposed tup-open-3:2 must compile without fallback');

  console.log('[PASS] (tup-open-reg) bekern-full tup-open FSA + sanitizer recomposition + text_span auto-close + WASM compile');
}

// ---------------------------------------------------------------------------
// 833cf55 Parity: BekernFullSyntaxFsa <sys_lyr> 3x n-gram & @onset repeat cap
// ---------------------------------------------------------------------------
{
  const miniVocab = [
    '<pad>', '<bos>', '<eos>', '<schema:full>', '<sys>',
    'clef-G-2', 'quarter', 'C', '4', 'bar',
    '<sys_lyr>', '</text_span>', 'lyr-beg', 'lyr-mid', 'lyr-end', 'lyr-ext', 'v=1',
    ...Array.from({ length: 50 }, (_, i) => `@${i}`),
  ];
  const idOf = (tok) => {
    const idx = miniVocab.indexOf(tok);
    assert.ok(idx >= 0, `missing ${tok}`);
    return idx;
  };
  const fsa = new BekernFullSyntaxFsa(miniVocab);
  const logitsFavorBody = new Float32Array(miniVocab.length).fill(-10);
  logitsFavorBody[idOf('lyr-beg')] = 5.0;
  logitsFavorBody[idOf('</text_span>')] = -2.0;

  // 1. Consecutive 3x 2-gram loop (ignoring incrementing @idx) forces </text_span>
  fsa.reset();
  fsa.step(idOf('<sys_lyr>'));
  const loopSeq = [
    '@0', 'lyr-beg', 'lyr-end',
    '@1', 'lyr-beg', 'lyr-end',
    '@2', 'lyr-beg', 'lyr-end',
  ];
  for (const t of loopSeq) fsa.step(idOf(t));
  assert.equal(
    fsa.selectNextToken(logitsFavorBody, miniVocab.length, 0),
    idOf('</text_span>'),
    '<sys_lyr> 3x consecutive 2-gram must force </text_span>',
  );

  // Clone preserves state and stays isolated
  const cloned = fsa.clone();
  assert.equal(
    cloned.selectNextToken(logitsFavorBody, miniVocab.length, 0),
    idOf('</text_span>'),
  );
  cloned.step(idOf('</text_span>'));
  assert.equal(cloned.inTextSpan, false);
  assert.equal(fsa.inTextSpan, true);

  // 2. @idx onset cap >= max(40, 2 * sysNoteCount) forces </text_span>
  fsa.reset();
  fsa.step(idOf('quarter'));
  fsa.step(idOf('C'));
  fsa.step(idOf('4'));
  fsa.step(idOf('<sys_lyr>'));
  fsa.step(idOf('@40'));
  assert.equal(
    fsa.selectNextToken(logitsFavorBody, miniVocab.length, 0),
    idOf('</text_span>'),
    '<sys_lyr> @40 >= max(40, 2*1) must force </text_span>',
  );

  console.log('[PASS] (833cf55-sys-lyr) BekernFullSyntaxFsa <sys_lyr> 3x n-gram & @onset repeat cap + clone isolation');
}

// ---------------------------------------------------------------------------
// Round-1 worker.js fixes: pendingTuplets reset, trimToCleanBoundary,
// compileBekernWithFallback <schema:full>+<score_meta>, hydrateLayer3TextSpans entropies
// ---------------------------------------------------------------------------
{
  // 1. BekernFsa resets pendingTuplets on CLS_BAR_CLOSE
  const fsaTup = new BekernFsa(idToToken);
  const tupStartTok = idToToken.find((t) => t.startsWith('tuplet-start-'));
  assert.ok(tupStartTok, 'expected a tuplet-start-* token in vocab');
  fsaTup.step(tokenToId['clef-G-2']);
  fsaTup.step(tokenToId[tupStartTok]);
  assert.equal(fsaTup.pendingTuplets, 1);
  fsaTup.step(tokenToId['bar']);
  assert.equal(fsaTup.pendingTuplets, 0, 'BekernFsa must reset pendingTuplets to 0 on bar');

  // sanitizeBekernForMscz resets pendingTuplets across barlines (stray tuplet-stop in next bar is dropped)
  const sanTup = sanitizeBekernForMscz(`clef-G-2 ${tupStartTok} bar quarter C 4 tuplet-stop bar`);
  assert.equal(sanTup.includes('tuplet-stop'), false, 'stray tuplet-stop after barline must be dropped');

  // 2. trimToCleanBoundary excludes bar-rest and bar-repeat-left, and strips trailing <sys>
  assert.deepEqual(
    trimToCleanBoundary(['quarter', 'C', '4', 'bar', 'bar-repeat-left', 'quarter', 'D']),
    ['quarter', 'C', '4', 'bar'],
  );
  assert.deepEqual(
    trimToCleanBoundary(['quarter', 'C', '4', 'bar', 'bar-rest', 'quarter']),
    ['quarter', 'C', '4', 'bar'],
  );
  assert.deepEqual(
    trimToCleanBoundary(['quarter', 'C', '4', '<sys>', 'quarter', 'D']),
    ['quarter', 'C', '4'],
  );

  // 3. compileBekernWithFallback preserves <schema:full> + <score_meta>...</score_meta> and prepends <schema:full> to probes
  const fullWithMeta =
    '<schema:full> <score_meta> Title </score_meta> <part> <staff-def> clef-G-2 key+0 time-4-4 quarter C 4 bar BAD_MEASURE bar <sys> <part> <staff-def> clef-G-2 key+0 time-4-4 quarter D 4 bar';
  const seenProbes = [];
  let finalCompiled = null;
  let compileAttempts = 0;
  const fbRes = compileBekernWithFallback(fullWithMeta, 'Meta Fallback Test', {
    bekernFull: true,
    toMsczAndMusicXml: (txt) => {
      compileAttempts += 1;
      if (compileAttempts === 1) throw new Error('simulated first compile failure');
      finalCompiled = txt;
      return { msczBytes: new Uint8Array([0x50, 0x4b, 0x03, 0x04]), musicXml: '<score-partwise/>' };
    },
    validateSyntax: (probe) => {
      seenProbes.push(probe);
      return !probe.includes('BAD_MEASURE');
    },
  });
  assert.equal(fbRes.usedFallback, true);
  assert.equal(fbRes.droppedMeasures, 1);
  assert.ok(seenProbes.length >= 3, 'expected all 3 measures to be probed');
  for (const p of seenProbes) {
    assert.ok(p.startsWith('<schema:full> '), `probe must start with <schema:full>: ${p}`);
  }
  assert.ok(
    finalCompiled.startsWith('<schema:full> <score_meta> Title </score_meta> '),
    `recovered must preserve <schema:full> + <score_meta>: ${finalCompiled}`,
  );
  assert.ok(!finalCompiled.includes('BAD_MEASURE'));

  // 4. hydrateLayer3TextSpans maintains 1:1 token-entropy alignment
  const mockOrtHyd = {
    Tensor: class {
      constructor(type, data, dims) {
        this.type = type;
        this.data = data;
        this.dims = dims;
      }
      dispose() {}
    },
  };
  const textScript = [...new TextEncoder().encode('Violin I'), 257];
  let stepIdx = 0;
  const mockTextSess = {
    async run() {
      const b = stepIdx < textScript.length ? textScript[stepIdx++] : 257;
      const logits = new Float32Array(259).fill(-10);
      logits[b] = 10;
      return {
        text_logits: {
          dims: [1, 1, 259],
          async getData() { return logits; },
          dispose() {},
        },
        next_text_emb: { dispose() {} },
        present_k_0: { dispose() {} },
        present_v_0: { dispose() {} },
      };
    },
  };
  const hydTokens = ['<part_name>', '</text_span>', 'quarter', 'C', '4', 'bar'];
  const hydEnts = [0.11, 0.22, 0.33, 0.44, 0.55, 0.66];
  const hydRes = await hydrateLayer3TextSpans({
    tokens: hydTokens,
    tokenIds: [10, 11, 12, 13, 14, 15],
    entropies: hydEnts,
    bosId: 1,
    ort: mockOrtHyd,
    decoderSession: null,
    getTextDecoderSession: async () => mockTextSess,
    encOutputs: { cross_k_0: {}, cross_v_0: {} },
    nLayers: 1,
    nKvHeads: 2,
    headDim: 8,
  });
  assert.equal(hydRes.hydratedSpans, 1);
  assert.deepEqual(hydRes.tokens, ['<part_name>', 'Violin', 'I', '</text_span>', 'quarter', 'C', '4', 'bar']);
  assert.deepEqual(hydRes.entropies, [0.11, 0, 0, 0.22, 0.33, 0.44, 0.55, 0.66]);

  console.log('[PASS] (round1-worker) pendingTuplets reset, trimToCleanBoundary, <schema:full>+<score_meta> fallback, hydrateLayer3TextSpans entropies');
}

// ---------------------------------------------------------------------------
// Task 2: atomic 1..24 tuplet FSA, sanitizeBekernFullTokens <prev_state> &
//         break-after-atomic, dual-meter <prev_state> + <staff> delimiter,
//         and web/bar_kv_rewind.js parity
// ---------------------------------------------------------------------------
{
  const {
    BarAnchorMonitor,
    remainingBeatForbiddenIds,
  } = await import('./bar_kv_rewind.js');

  const task2Vocab = [
    '<pad>', '<bos>', '<eos>', '<sys>', '<schema:full>',
    '<prev_state>', '</prev_state>', '<partial_bar>',
    '<group>', '<part>', '<staff-def>', '<staff>', '<part_name>', '</text_span>',
    '<dir>', '<multirest>', 'multirest-4',
    'clef-G-2', 'clef-F-4', 'key+0', 'time-4-4', 'time-3-4', 'time-2-4',
    'tup-open', 'tup-close', ':', '0', '1', '2', '3', '11', '12', '24',
    'whole', 'half', 'quarter', 'eighth', '16th', 'rest', 'bar-rest', 'unpitched',
    'C', 'D', 'E', 'F', '4', 'bar', 'bar-light-heavy', 'cue',
  ];
  const t2i = Object.fromEntries(task2Vocab.map((t, i) => [t, i]));

  // 1. sanitizeBekernFullTokens strips <prev_state>...</prev_state> and breaks after atomic "10".."24"
  const sanArr = sanitizeBekernForMscz(
    '<prev_state> clef-G-2 </prev_state> tup-open 12 : 11 eighth C 4 tup-close bar',
    { bekernFull: true },
  );
  assert.ok(!sanArr.includes('<prev_state>'), 'must strip <prev_state>');
  assert.ok(sanArr.includes('tup-open-12:11'), `expected tup-open-12:11, got: ${sanArr}`);

  // Break immediately after atomic "12" so adjacent octave "4" never concatenates into "124"
  const sanNoConcat = sanitizeBekernForMscz(
    'tup-open 12 4 eighth C 4 tup-close bar',
    { bekernFull: true },
  );
  assert.ok(!sanNoConcat.includes('124'), `must not concatenate atomic 12 with 4: ${sanNoConcat}`);

  // 2. BekernFullSyntaxFsa: reject leading "0" after tup-open; accept can_legacy_n `tup-open 3 2`
  const fsaAccepts = (seq) => {
    const f = new BekernFullSyntaxFsa(task2Vocab);
    for (const tok of seq) {
      const id = t2i[tok];
      assert.notEqual(id, undefined, `missing tok ${tok}`);
      const logits = new Float32Array(task2Vocab.length).fill(-100);
      logits[id] = 10;
      const picked = f.selectNextToken(logits, task2Vocab.length);
      if (picked !== id) return false;
      f.step(id);
    }
    return true;
  };
  assert.strictEqual(
    fsaAccepts(['<schema:full>', 'clef-G-2', 'time-4-4', 'tup-open', '0', 'eighth', 'C', '4']),
    false,
    'FSA must reject leading 0 after tup-open',
  );
  assert.strictEqual(
    fsaAccepts(['<schema:full>', 'clef-G-2', 'time-4-4', 'tup-open', '3', '2', 'eighth', 'C', '4', 'tup-close']),
    true,
    'FSA must accept legacy space-separated tup-open 3 2',
  );
  assert.strictEqual(
    fsaAccepts(['<schema:full>', 'clef-G-2', 'time-4-4', 'tup-open', '12', ':', '11', 'eighth', 'C', '4', 'tup-close']),
    true,
    'FSA must accept atomic tup-open 12 : 11',
  );

  // 3. BarAnchorMonitor leading header + remainingBeatForbiddenIds rest/unpitched guard
  const mon = new BarAnchorMonitor({ idToToken: task2Vocab });
  const hdrSeq = ['<bos>', '<schema:full>', '<part_name>', '</text_span>', 'clef-G-2', 'time-4-4'];
  for (let j = 0; j < hdrSeq.length; j++) {
    mon.update(t2i[hdrSeq[j]], hdrSeq[j], j + 1);
  }
  assert.strictEqual(mon.inLeadingBarHeader, true);
  assert.strictEqual(mon.anchor.kvLen, 6);
  assert.strictEqual(mon.anchor.triggerId, t2i['time-4-4']);
  mon.update(t2i['whole'], 'whole', 7);
  assert.strictEqual(mon.inLeadingBarHeader, false);

  const forbRest = remainingBeatForbiddenIds({ msMode: 'rest', rem: 0.01, tokenToId: t2i });
  assert.strictEqual(forbRest.has(t2i['rest']), false);
  assert.strictEqual(forbRest.has(t2i['unpitched']), false);

  // 4. Dual-meter altMeterParity + post-barline L3 <dir> ignored for hasBarContent
  const altTail = extractPageTailState('clef-G-2 key+0 time-3-4 time-2-4 half C 4 quarter D 4 bar <dir> p </text_span>');
  assert.deepEqual(altTail, ['clef-G-2', 'key+0', 'time-2-4', 'time-3-4']);

  console.log('[PASS] (task2-parity) atomic 1..24 tuplet FSA, <prev_state> strip, dual-meter parity & bar_kv_rewind.js');
}

console.log('ALL TESTS PASSED');
