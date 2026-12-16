import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import {
  TEXT_BOS_ID,
  TEXT_EOS_ID,
  TEXT_PAD_ID,
  TEXT_VOCAB_SIZE,
  TEXT_SPAN_OPEN_TOKENS,
  TEXT_SPAN_CLOSE_TOKEN,
  DEFAULT_TEXT_SPAN_MAX_LEN,
  SYS_LYR_MAX_LEN,
  isTextSpanOpenToken,
  resolveTextSpanMaxLen,
  Utf8ByteFsm,
  SysLyrStructuralFsm,
  stripSysLyrText,
  decodeTextSpanBytes,
  sanitizeDecodedTextSpan,
  dedupOnsetSpanText,
  detectTextSpanLoop,
  formatTextSpanForBekern,
  runTextSpanDecodeLoop,
} from './text_decoder_runtime.js';

// ---------------------------------------------------------------------------
// Mock ORT Tensor & Session (tracks GPU-resident KV isolation & leak-free dispose)
// ---------------------------------------------------------------------------

class MockTensor {
  constructor(type, data, dims, { gpuResident = false, label = '' } = {}) {
    this.type = type;
    this.dims = dims.slice();
    this._data = data;
    this.gpuResident = gpuResident;
    this.label = label;
    this.disposed = false;
  }

  get data() {
    if (this.gpuResident) {
      throw new Error(`Forbidden sync .data read on GPU-resident tensor ${this.label}`);
    }
    return this._data;
  }

  async getData() {
    if (this.gpuResident) {
      throw new Error(`Forbidden getData() read on GPU-resident tensor ${this.label}`);
    }
    return this._data;
  }

  dispose() {
    this.disposed = true;
  }
}

function makeMockOrt() {
  const created = [];
  const ort = {
    Tensor: class extends MockTensor {
      constructor(type, data, dims) {
        super(type, data, dims, { gpuResident: false, label: 'input' });
        created.push(this);
      }
    },
  };
  return { ort, created };
}

/**
 * Create a scripted mock `text_decoder_step.onnx` session that emits a fixed
 * sequence of logit overrides (either byte IDs or custom Float32Array logits).
 */
function makeScriptedTextSession(scriptSteps, { nLayers = 2, dModel = 64 } = {}) {
  let callIdx = 0;
  const producedTensors = [];
  const seenFeeds = [];

  const session = {
    async run(feeds) {
      // Snapshot fed token ID and step_pos before caller disposes them.
      const tokVal = Number(feeds.text_tok_id._data[0]);
      const posVal = Number(feeds.step_pos._data[0]);
      seenFeeds.push({ tokVal, posVal });

      const stepSpec = callIdx < scriptSteps.length ? scriptSteps[callIdx] : TEXT_EOS_ID;
      callIdx += 1;

      let logitsArr;
      if (stepSpec instanceof Float32Array) {
        logitsArr = stepSpec;
      } else {
        logitsArr = new Float32Array(TEXT_VOCAB_SIZE);
        logitsArr.fill(-10.0);
        logitsArr[stepSpec] = 10.0;
      }

      const out = {
        text_logits: new MockTensor('float32', logitsArr, [1, 1, TEXT_VOCAB_SIZE], { label: `logits_${callIdx}` }),
        next_text_emb: new MockTensor('float32', new Float32Array(dModel), [1, 1, dModel], { label: `emb_${callIdx}` }),
      };
      producedTensors.push(out.text_logits, out.next_text_emb);

      for (let i = 0; i < nLayers; i++) {
        const pk = new MockTensor('float32', new Float32Array(0), [1, 2, posVal + 1, 16], {
          gpuResident: true,
          label: `present_k_${i}_step${callIdx}`,
        });
        const pv = new MockTensor('float32', new Float32Array(0), [1, 2, posVal + 1, 16], {
          gpuResident: true,
          label: `present_v_${i}_step${callIdx}`,
        });
        out[`present_k_${i}`] = pk;
        out[`present_v_${i}`] = pv;
        producedTensors.push(pk, pv);
      }
      return out;
    },
  };

  return { session, producedTensors, seenFeeds };
}

function makeCallerKvs(nLayers = 2, pastLen = 5) {
  const pastK = [];
  const pastV = [];
  const crossK = [];
  const crossV = [];
  for (let i = 0; i < nLayers; i++) {
    pastK.push(new MockTensor('float32', new Float32Array(0), [1, 2, pastLen, 16], { gpuResident: true, label: `caller_past_k_${i}` }));
    pastV.push(new MockTensor('float32', new Float32Array(0), [1, 2, pastLen, 16], { gpuResident: true, label: `caller_past_v_${i}` }));
    crossK.push(new MockTensor('float32', new Float32Array(0), [1, 2, 16, 16], { gpuResident: true, label: `caller_cross_k_${i}` }));
    crossV.push(new MockTensor('float32', new Float32Array(0), [1, 2, 16, 16], { gpuResident: true, label: `caller_cross_v_${i}` }));
  }
  return { pastK, pastV, crossK, crossV };
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

describe('Layer-3 constants & span helpers', () => {
  it('matches bekern_full.py constants and span open tokens', () => {
    assert.equal(TEXT_BOS_ID, 256);
    assert.equal(TEXT_EOS_ID, 257);
    assert.equal(TEXT_PAD_ID, 258);
    assert.equal(TEXT_VOCAB_SIZE, 259);
    assert.equal(TEXT_SPAN_CLOSE_TOKEN, '</text_span>');

    for (const tok of ['<part_name>', '<harm>', '<dir>', '<tempo>', '<reh>', '<fb>', '<sys_lyr>']) {
      assert.equal(isTextSpanOpenToken(tok), true, `expected ${tok} to be an open token`);
      assert.ok(TEXT_SPAN_OPEN_TOKENS.includes(tok));
    }
    assert.equal(isTextSpanOpenToken('<sys>'), false);
    assert.equal(resolveTextSpanMaxLen('<sys_lyr>'), SYS_LYR_MAX_LEN);
    assert.equal(resolveTextSpanMaxLen('<dir>'), DEFAULT_TEXT_SPAN_MAX_LEN);
  });
});

describe('Utf8ByteFsm (RFC 3629 continuation masking)', () => {
  it('blocks BOS, PAD, stray continuations, overlong leads, and >0xF4 at char boundary', () => {
    const fsm = new Utf8ByteFsm();
    const mask = fsm.allowedMask();
    assert.equal(mask[TEXT_BOS_ID], 0);
    assert.equal(mask[TEXT_PAD_ID], 0);
    assert.equal(mask[TEXT_EOS_ID], 1);
    assert.equal(mask[0x41], 1); // 'A'
    assert.equal(mask[0x80], 0); // stray continuation
    assert.equal(mask[0xbf], 0); // stray continuation
    assert.equal(mask[0xc0], 0); // overlong 2-byte
    assert.equal(mask[0xc1], 0); // overlong 2-byte
    assert.equal(mask[0xc2], 1); // valid 2-byte lead
    assert.equal(mask[0xf4], 1); // valid 4-byte lead
    assert.equal(mask[0xf5], 0); // > U+10FFFF
    assert.equal(mask[0xff], 0);
  });

  it('enforces exact continuation ranges and blocks EOS mid-multibyte character', () => {
    const fsm = new Utf8ByteFsm();

    // 2-byte char 'ö' = [0xC3, 0xB6]
    fsm.step(0xc3);
    assert.equal(fsm.isAtCharBoundary(), false);
    assert.equal(fsm.isAllowed(TEXT_EOS_ID), false);
    assert.equal(fsm.isAllowed(0x41), false);
    assert.equal(fsm.isAllowed(0x80), true);
    assert.equal(fsm.isAllowed(0xb6), true);
    fsm.step(0xb6);
    assert.equal(fsm.isAtCharBoundary(), true);
    assert.equal(fsm.isAllowed(TEXT_EOS_ID), true);

    // 3-byte overlong guard: 0xE0 requires first continuation in 0xA0..0xBF
    fsm.step(0xe0);
    assert.equal(fsm.isAllowed(0x80), false);
    assert.equal(fsm.isAllowed(0x9f), false);
    assert.equal(fsm.isAllowed(0xa0), true);
    fsm.step(0xa4);
    assert.equal(fsm.isAllowed(0x80), true);
    fsm.step(0x85);
    assert.equal(fsm.isAtCharBoundary(), true);

    // 3-byte surrogate guard: 0xED requires first continuation in 0x80..0x9F
    fsm.step(0xed);
    assert.equal(fsm.isAllowed(0x9f), true);
    assert.equal(fsm.isAllowed(0xa0), false);
    fsm.step(0x9f);
    fsm.step(0xbf);
    assert.equal(fsm.isAtCharBoundary(), true);

    // 4-byte guards: 0xF0 -> 0x90..0xBF; 0xF4 -> 0x80..0x8F
    fsm.step(0xf0);
    assert.equal(fsm.isAllowed(0x8f), false);
    assert.equal(fsm.isAllowed(0x90), true);
    fsm.step(0x9d);
    fsm.step(0x84);
    fsm.step(0x9e); // U+1D11E (G clef)
    assert.equal(fsm.isAtCharBoundary(), true);

    fsm.step(0xf4);
    assert.equal(fsm.isAllowed(0x8f), true);
    assert.equal(fsm.isAllowed(0x90), false);
  });

  it('selectNextToken masks invalid logits and picks best valid continuation', () => {
    const fsm = new Utf8ByteFsm();
    fsm.step(0xc3); // expecting 0x80..0xBF
    const logits = new Float32Array(TEXT_VOCAB_SIZE).fill(-5.0);
    logits[TEXT_EOS_ID] = 100.0; // forbidden mid-char!
    logits[0x20] = 50.0; // ASCII space forbidden mid-char!
    logits[0xa4] = 3.5; // valid continuation ('ä')
    assert.equal(fsm.selectNextToken(logits), 0xa4);
  });
});

describe('Anti-loop & @onset dedup guards', () => {
  const enc = (s) => [TEXT_BOS_ID, ...new TextEncoder().encode(s)];

  it('detects byte-level cyclic loops (period 1..8)', () => {
    const res = detectTextSpanLoop(enc('Allegro @ @ @ @ @ @'));
    assert.equal(res.looped, true);
    assert.match(res.reason, /^byte_cycle_p/);
    assert.equal(decodeTextSpanBytes(res.trimmedBytes).trim(), 'Allegro @');
  });

  it('detects 1-word x3 and 2-word x3 repetition loops at word boundary without mid-token false aborts', () => {
    // Mid-token prefix (no trailing whitespace) must NOT falsely trigger on 'la la land'
    assert.equal(detectTextSpanLoop(enc('dolce la la la')).looped, false);

    const r1 = detectTextSpanLoop(enc('dolce la la la '));
    assert.equal(r1.looped, true);
    assert.equal(r1.reason, 'word_ngram_1x3');
    assert.equal(decodeTextSpanBytes(r1.trimmedBytes), 'dolce la');

    const r2 = detectTextSpanLoop(enc('Son nen Son nen Son nen '));
    assert.equal(r2.looped, true);
    assert.equal(r2.reason, 'word_ngram_2x3');
    assert.equal(decodeTextSpanBytes(r2.trimmedBytes), 'Son nen');
  });

  it('detects 3..8-word n-gram x2 repetition loops', () => {
    const r3 = detectTextSpanLoop(enc('in the beams in the beams '));
    assert.equal(r3.looped, true);
    assert.equal(r3.reason, 'word_ngram_3x2');
    assert.equal(decodeTextSpanBytes(r3.trimmedBytes), 'in the beams');

    const r5 = detectTextSpanLoop(
      enc('Allegro ma non troppo e Allegro ma non troppo e '),
    );
    assert.equal(r5.looped, true);
    assert.equal(r5.reason, 'word_ngram_5x2');
    assert.equal(decodeTextSpanBytes(r5.trimmedBytes), 'Allegro ma non troppo e');

    const phrase8 = 'one two three four five six seven eight';
    const r8 = detectTextSpanLoop(enc(`${phrase8} ${phrase8} `));
    assert.equal(r8.looped, true);
    assert.equal(r8.reason, 'word_ngram_8x2');
    assert.equal(decodeTextSpanBytes(r8.trimmedBytes), phrase8);
  });

  it('triggers @onset dedup loop guard on repeated @10 while preserving multi-verse v=1/v=2 and @1->@10', () => {
    // Mid-token '@1' prefix of '@10' must NOT trigger @onset dedup!
    assert.equal(detectTextSpanLoop(enc('@1 C @1')).looped, false);

    const rSpam = detectTextSpanLoop(enc('@0 C @4 G @10 Bb @10 '));
    assert.equal(rSpam.looped, true);
    assert.equal(rSpam.reason, 'onset_dedup_@10');
    assert.equal(decodeTextSpanBytes(rSpam.trimmedBytes), '@0 C @4 G @10 Bb');

    // Different verses at the same @0/@4 onsets must NOT be flagged!
    const rMultiVerse = detectTextSpanLoop(enc('v=1 @0 La @4 Mi v=2 @0 Do @4 Re '));
    assert.equal(rMultiVerse.looped, false);

    assert.equal(
      dedupOnsetSpanText('@0 C @4 G @10 Bb @10 Bb @10 F'),
      '@0 C @4 G @10 Bb',
    );
    assert.equal(
      dedupOnsetSpanText('v=1 @0 La @4 Mi v=2 @0 Do @4 Re'),
      'v=1 @0 La @4 Mi v=2 @0 Do @4 Re',
    );
  });

  it('restricts Utf8ByteFsm to XML-1.0-valid ASCII and strips illegal control chars in sanitizeDecodedTextSpan', () => {
    const fsm = new Utf8ByteFsm();
    const mask = fsm.allowedMask();
    for (const bad of [0x00, 0x01, 0x07, 0x08, 0x0b, 0x0c, 0x0e, 0x1f, 0x7f]) {
      assert.equal(fsm.isAllowed(bad), false, `expected 0x${bad.toString(16)} to be blocked`);
      assert.equal(mask[bad], 0, `expected mask[0x${bad.toString(16)}] === 0`);
    }
    for (const ok of [0x09, 0x0a, 0x20, 0x41, 0x7e]) {
      assert.equal(fsm.isAllowed(ok), true, `expected 0x${ok.toString(16)} to be allowed`);
      assert.equal(mask[ok], 1, `expected mask[0x${ok.toString(16)}] === 1`);
    }
    const logits = new Float32Array(TEXT_VOCAB_SIZE).fill(-5.0);
    logits[0x00] = 100.0;
    logits[0x1b] = 90.0;
    logits[0x7f] = 80.0;
    logits[0x41] = 2.0;
    assert.equal(fsm.selectNextToken(logits), 0x41);

    assert.equal(
      sanitizeDecodedTextSpan('Allegro\x00\x07\x0b\x1f ma\x7f non'),
      'Allegro ma non',
    );
  });

  it('sanitizes hallucinated control tokens and blocked replacement chars', () => {
    assert.equal(
      sanitizeDecodedTextSpan('Allegro <sys> </text_span> ma \ufffd non \u26a0 troppo'),
      'Allegro ma non troppo',
    );
    assert.equal(
      formatTextSpanForBekern('<part_name>', 'Violin I'),
      '<part_name> Violin I </text_span>',
    );
  });
});

describe('runTextSpanDecodeLoop (browser runtime integration)', () => {
  it('decodes Unicode UTF-8 <dir> with zero KV leaks and preserves caller GPU-resident KVs', async () => {
    const text = 'Über Õhtu espressivo';
    const script = [...new TextEncoder().encode(text), TEXT_EOS_ID];
    const { ort, created } = makeMockOrt();
    const { session, producedTensors, seenFeeds } = makeScriptedTextSession(script, { nLayers: 2 });
    const { pastK, pastV, crossK, crossV } = makeCallerKvs(2, 7);

    const res = await runTextSpanDecodeLoop({
      ort,
      textDecoderSession: session,
      openToken: '<dir>',
      pastK,
      pastV,
      crossK,
      crossV,
      stepPos: 7,
    });

    assert.equal(res.hitEos, true);
    assert.equal(res.stoppedByLoopGuard, false);
    assert.equal(res.text, text);
    assert.equal(res.formatted, `<dir> ${text} </text_span>`);
    assert.equal(seenFeeds[0].tokVal, TEXT_BOS_ID);
    assert.equal(seenFeeds[0].posVal, 7);
    assert.equal(seenFeeds[1].posVal, 8);

    // Caller's live music-stream KVs & encoder cross KVs must NEVER be disposed!
    for (const t of [...pastK, ...pastV, ...crossK, ...crossV]) {
      assert.equal(t.disposed, false, `caller tensor ${t.label} was unexpectedly disposed`);
    }
    // All input tensors and intermediate text-decoder output tensors MUST be disposed!
    for (const t of created) {
      assert.equal(t.disposed, true, 'input tensor leaked');
    }
    for (const t of producedTensors) {
      assert.equal(t.disposed, true, `produced tensor ${t.label} leaked`);
    }
  });

  it('enforces UTF-8 masking mid-character even when model tries to emit EOS early', async () => {
    // Emit lead byte 0xC3 ('ö' = 0xC3 0xB6), then logits try to emit EOS=100 vs 0xB6=2, then EOS.
    const badStep = new Float32Array(TEXT_VOCAB_SIZE).fill(-10.0);
    badStep[TEXT_EOS_ID] = 100.0; // must be masked!
    badStep[0xb6] = 2.0; // valid continuation

    const script = [0xc3, badStep, TEXT_EOS_ID];
    const { ort } = makeMockOrt();
    const { session } = makeScriptedTextSession(script, { nLayers: 2 });
    const { pastK, pastV, crossK, crossV } = makeCallerKvs(2, 3);

    const res = await runTextSpanDecodeLoop({
      ort,
      textDecoderSession: session,
      openToken: '<part_name>',
      pastK,
      pastV,
      crossK,
      crossV,
      stepPos: 3,
      enableUtf8Mask: true,
    });

    assert.equal(res.text, 'ö');
    assert.equal(res.hitEos, true);
  });

  it('breaks early on runaway 3-word n-gram loop and @onset spam inside decode loop', async () => {
    const runaway = 'in the beams in the beams in the beams forever';
    const script = [...new TextEncoder().encode(runaway), TEXT_EOS_ID];
    const { ort } = makeMockOrt();
    const { session, producedTensors } = makeScriptedTextSession(script, { nLayers: 2 });
    const { pastK, pastV, crossK, crossV } = makeCallerKvs(2, 4);

    const res = await runTextSpanDecodeLoop({
      ort,
      textDecoderSession: session,
      openToken: '<dir>',
      pastK,
      pastV,
      crossK,
      crossV,
      stepPos: 4,
    });

    assert.equal(res.stoppedByLoopGuard, true);
    assert.equal(res.loopReason, 'word_ngram_3x2');
    assert.equal(res.text, 'in the beams');
    assert.ok(res.steps < script.length, 'should stop before running full runaway script');
    for (const t of producedTensors) {
      assert.equal(t.disposed, true, `produced tensor ${t.label} leaked on early break`);
    }

    // Also test @onset spam live break in <harm>
    const harmSpam = '@0 C @4 G @10 Bb @10 Bb @10 Bb';
    const script2 = [...new TextEncoder().encode(harmSpam), TEXT_EOS_ID];
    const { ort: ort2 } = makeMockOrt();
    const { session: sess2 } = makeScriptedTextSession(script2, { nLayers: 2 });
    const kvs2 = makeCallerKvs(2, 4);

    const res2 = await runTextSpanDecodeLoop({
      ort: ort2,
      textDecoderSession: sess2,
      openToken: '<harm>',
      ...kvs2,
      stepPos: 4,
    });

    assert.equal(res2.stoppedByLoopGuard, true);
    assert.equal(res2.loopReason, 'onset_dedup_@10');
    assert.equal(res2.text, '@0 C @4 G @10 Bb');
    assert.equal(res2.formatted, '<harm> @0 C @4 G @10 Bb </text_span>');
  });

  it('decodes "@1 C @10 D" and "la la land" completely without mid-token false aborts', async () => {
    for (const phrase of ['@1 C @10 D', 'la la land']) {
      const script = [...new TextEncoder().encode(phrase), TEXT_EOS_ID];
      const { ort } = makeMockOrt();
      const { session } = makeScriptedTextSession(script, { nLayers: 2 });
      const kvs = makeCallerKvs(2, 4);

      const res = await runTextSpanDecodeLoop({
        ort,
        textDecoderSession: session,
        openToken: '<harm>',
        ...kvs,
        stepPos: 4,
      });

      assert.equal(res.hitEos, true, `expected full decode for "${phrase}"`);
      assert.equal(res.stoppedByLoopGuard, false, `must not false-abort "${phrase}"`);
      assert.equal(res.text, phrase);
    }
  });

  it('enforces SysLyrStructuralFsm on <sys_lyr> by default (Lyrics-Free Always-OCR)', async () => {
    const fsm = new SysLyrStructuralFsm();
    const valid = 'v=1 @0 lyr-beg @1 lyr-end @2 lyr-ext';
    // Before any @<digits>, 'l' must be forbidden, 'C'/'o'/'ä' lead byte forbidden.
    assert.equal(fsm.isAllowed(0x6c), false); // 'l'
    assert.equal(fsm.isAllowed(0x43), false); // 'C'
    assert.equal(fsm.isAllowed(0x6f), false); // 'o'
    assert.equal(fsm.isAllowed(0xc3), false); // 'ä' UTF-8 lead
    assert.equal(fsm.isAllowed(TEXT_EOS_ID), true);

    for (const b of new TextEncoder().encode(valid)) {
      assert.equal(fsm.isAllowed(b), true, `expected byte 0x${b.toString(16)} allowed`);
      assert.equal(fsm.isAllowed(0x43), false); // 'C'
      assert.equal(fsm.isAllowed(0x6f), false); // 'o'
      assert.equal(fsm.isAllowed(0xc3), false); // 'ä'
      fsm.step(b);
    }
    assert.equal(fsm.isAllowed(TEXT_EOS_ID), true);

    // stripSysLyrText & formatTextSpanForBekern
    assert.equal(
      stripSysLyrText('v=1 @0 Come lyr-beg @1 all lyr-end @2 ä lyr-ext'),
      'v=1 @0 lyr-beg @1 lyr-end @2 lyr-ext',
    );
    assert.equal(
      formatTextSpanForBekern('<sys_lyr>', 'v=1 @0 Come lyr-beg @1 all'),
      '<sys_lyr> v=1 @0 lyr-beg @1 </text_span>',
    );
    assert.equal(
      formatTextSpanForBekern('<dir>', 'Come allegro ä'),
      '<dir> Come allegro ä </text_span>',
    );

    // runTextSpanDecodeLoop unconditionally enforces SysLyrStructuralFsm and blocks 'C'/'o'/'ä' even with logit +100
    const targetBytes = [...new TextEncoder().encode(valid)];
    const script = targetBytes.map((b) => {
      const logits = new Float32Array(TEXT_VOCAB_SIZE).fill(-10.0);
      logits[0x43] = 100.0; // 'C'
      logits[0x6f] = 95.0;  // 'o'
      logits[0xc3] = 90.0;  // 'ä'
      logits[b] = 5.0;
      return logits;
    });
    const eosLogits = new Float32Array(TEXT_VOCAB_SIZE).fill(-10.0);
    eosLogits[0x43] = 100.0;
    eosLogits[TEXT_EOS_ID] = 5.0;
    script.push(eosLogits);

    const { ort } = makeMockOrt();
    const { session } = makeScriptedTextSession(script, { nLayers: 2 });
    const kvs = makeCallerKvs(2, 4);
    const res = await runTextSpanDecodeLoop({
      ort,
      textDecoderSession: session,
      openToken: '<sys_lyr>',
      ...kvs,
      stepPos: 4,
    });
    assert.equal(res.hitEos, true);
    assert.equal(res.text, valid);
    assert.equal(res.formatted, `<sys_lyr> ${valid} </text_span>`);
  });

  it('enforces SysLyrStructuralFsm on <sys_lyr> even when enableUtf8Mask is false', async () => {
    const valid = 'v=1 @0 lyr-beg @1 lyr-end';
    const targetBytes = [...new TextEncoder().encode(valid)];
    const script = targetBytes.map((b) => {
      const logits = new Float32Array(TEXT_VOCAB_SIZE).fill(-10.0);
      logits[0x43] = 100.0; // 'C' — must be blocked even with enableUtf8Mask: false
      logits[0x6f] = 95.0;  // 'o'
      logits[0xc3] = 90.0;  // 'ä' UTF-8 lead
      logits[b] = 5.0;
      return logits;
    });
    const eosLogits = new Float32Array(TEXT_VOCAB_SIZE).fill(-10.0);
    eosLogits[0x43] = 100.0;
    eosLogits[TEXT_EOS_ID] = 5.0;
    script.push(eosLogits);

    const { ort } = makeMockOrt();
    const { session } = makeScriptedTextSession(script, { nLayers: 2 });
    const kvs = makeCallerKvs(2, 4);
    const res = await runTextSpanDecodeLoop({
      ort,
      textDecoderSession: session,
      openToken: '<sys_lyr>',
      ...kvs,
      stepPos: 4,
      enableUtf8Mask: false,
    });
    assert.equal(res.hitEos, true);
    assert.equal(res.text, valid);
    assert.equal(res.formatted, `<sys_lyr> ${valid} </text_span>`);
  });
});
