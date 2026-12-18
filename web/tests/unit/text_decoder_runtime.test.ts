import { describe, it, expect } from 'vitest';
import {
  TEXT_BOS_ID,
  TEXT_EOS_ID,
  TEXT_PAD_ID,
  TEXT_VOCAB_SIZE,
  TEXT_SPAN_OPEN_TOKENS,
  TEXT_SPAN_OPEN_SET,
  TEXT_SPAN_CLOSE_TOKEN,
  DEFAULT_TEXT_SPAN_MAX_LEN,
  SYS_LYR_MAX_LEN,
  isTextSpanOpenToken,
  resolveTextSpanMaxLen,
  Utf8ByteFsm,
  stripSysLyrText,
  SysLyrStructuralFsm,
  decodeTextSpanBytes,
  sanitizeDecodedTextSpan,
  dedupOnsetSpanText,
  detectTextSpanLoop,
  formatTextSpanForBekern,
  runTextSpanDecodeLoop,
} from '../../text_decoder_runtime.js';

class MockTensor {
  type: string;
  dims: number[];
  _data: ArrayLike<number | bigint>;
  gpuResident: boolean;
  label: string;
  disposed = false;
  throwOnDispose: boolean;

  constructor(
    type: string,
    data: ArrayLike<number | bigint>,
    dims: number[],
    { gpuResident = false, label = '', throwOnDispose = false } = {},
  ) {
    this.type = type;
    this.dims = dims.slice();
    this._data = data;
    this.gpuResident = gpuResident;
    this.label = label;
    this.throwOnDispose = throwOnDispose;
  }

  get data() {
    if (this.gpuResident) throw new Error(`Forbidden sync .data on GPU tensor ${this.label}`);
    return this._data;
  }

  async getData() {
    if (this.gpuResident) throw new Error(`Forbidden getData() on GPU tensor ${this.label}`);
    return this._data;
  }

  dispose() {
    if (this.throwOnDispose) throw new Error(`dispose failed on ${this.label}`);
    this.disposed = true;
  }
}

function makeMockOrt() {
  const created: MockTensor[] = [];
  const ort = {
    Tensor: class extends MockTensor {
      constructor(type: string, data: ArrayLike<number | bigint>, dims: number[]) {
        super(type, data, dims, { label: 'input' });
        created.push(this);
      }
    },
  };
  return { ort, created };
}

function makeCallerKvs(nLayers = 2, pastLen = 4) {
  const pastK: MockTensor[] = [];
  const pastV: MockTensor[] = [];
  const crossK: MockTensor[] = [];
  const crossV: MockTensor[] = [];
  for (let i = 0; i < nLayers; i++) {
    pastK.push(new MockTensor('float32', new Float32Array(0), [1, 2, pastLen, 8], { gpuResident: true, label: `pk${i}` }));
    pastV.push(new MockTensor('float32', new Float32Array(0), [1, 2, pastLen, 8], { gpuResident: true, label: `pv${i}` }));
    crossK.push(new MockTensor('float32', new Float32Array(0), [1, 2, 8, 8], { gpuResident: true, label: `ck${i}` }));
    crossV.push(new MockTensor('float32', new Float32Array(0), [1, 2, 8, 8], { gpuResident: true, label: `cv${i}` }));
  }
  return { pastK, pastV, crossK, crossV };
}

function makeScriptedSession(
  scriptSteps: Array<number | Float32Array>,
  {
    nLayers = 2,
    inputNames = undefined as string[] | undefined,
    omitDims = false,
    throwDisposeOnOut = false,
  } = {},
) {
  let callIdx = 0;
  const produced: MockTensor[] = [];
  const seenFeeds: Array<{ tokVal: number; posVal: number; hasMemY: boolean }> = [];

  const session = {
    ...(inputNames ? { inputNames } : {}),
    async run(feeds: Record<string, MockTensor>) {
      seenFeeds.push({
        tokVal: Number(feeds.text_tok_id._data[0]),
        posVal: Number(feeds.step_pos._data[0]),
        hasMemY: 'mem_y_norm' in feeds,
      });

      const spec = callIdx < scriptSteps.length ? scriptSteps[callIdx] : TEXT_EOS_ID;
      callIdx++;

      const logitsArr =
        spec instanceof Float32Array
          ? spec
          : (() => {
              const a = new Float32Array(TEXT_VOCAB_SIZE).fill(-10);
              a[spec] = 10;
              return a;
            })();

      const logitsTensor = new MockTensor('float32', logitsArr, omitDims ? [] : [1, 1, TEXT_VOCAB_SIZE], {
        label: `logits_${callIdx}`,
        throwOnDispose: throwDisposeOnOut,
      });
      if (omitDims) {
        (logitsTensor as unknown as { dims?: number[] }).dims = undefined;
      }
      const embTensor = new MockTensor('float32', new Float32Array(4), [1, 1, 4], { label: `emb_${callIdx}` });

      const out: Record<string, MockTensor> = {
        text_logits: logitsTensor,
        next_text_emb: embTensor,
      };
      produced.push(logitsTensor, embTensor);

      for (let i = 0; i < nLayers; i++) {
        const pk = new MockTensor('float32', new Float32Array(0), [1, 2, 1, 8], { gpuResident: true, label: `pk_${i}_${callIdx}` });
        const pv = new MockTensor('float32', new Float32Array(0), [1, 2, 1, 8], { gpuResident: true, label: `pv_${i}_${callIdx}` });
        out[`present_k_${i}`] = pk;
        out[`present_v_${i}`] = pv;
        produced.push(pk, pv);
      }
      return out;
    },
  };
  return { session, produced, seenFeeds };
}

describe('constants & span helpers', () => {
  it('exposes exact constants, open token set, and max length resolver', () => {
    expect(TEXT_BOS_ID).toBe(256);
    expect(TEXT_EOS_ID).toBe(257);
    expect(TEXT_PAD_ID).toBe(258);
    expect(TEXT_VOCAB_SIZE).toBe(259);
    expect(TEXT_SPAN_CLOSE_TOKEN).toBe('</text_span>');
    expect(DEFAULT_TEXT_SPAN_MAX_LEN).toBe(512);
    expect(SYS_LYR_MAX_LEN).toBe(640);
    expect(Object.isFrozen(TEXT_SPAN_OPEN_TOKENS)).toBe(true);
    expect(TEXT_SPAN_OPEN_SET.size).toBe(7);

    for (const tok of ['<sys_lyr>', '<harm>', '<tempo>', '<dir>', '<reh>', '<fb>', '<part_name>']) {
      expect(isTextSpanOpenToken(tok)).toBe(true);
    }
    expect(isTextSpanOpenToken('<title>')).toBe(false);
    expect(resolveTextSpanMaxLen('<sys_lyr>')).toBe(640);
    expect(resolveTextSpanMaxLen('<dir>')).toBe(512);
    expect(resolveTextSpanMaxLen('<sys_lyr>', { sysLyrMaxLen: 700, defaultMaxLen: 100 })).toBe(700);
    expect(resolveTextSpanMaxLen('<dir>', { sysLyrMaxLen: 700, defaultMaxLen: 100 })).toBe(100);
  });
});

describe('Utf8ByteFsm', () => {
  it('handles 1, 2, 3, 4-byte UTF-8 sequences, overlong/surrogate/out-of-range guards, and fallback reset', () => {
    const fsm = new Utf8ByteFsm();
    expect(fsm.isAtCharBoundary()).toBe(true);

    // Boundary checks
    expect(fsm.isAllowed(TEXT_BOS_ID)).toBe(false);
    expect(fsm.isAllowed(TEXT_PAD_ID)).toBe(false);
    expect(fsm.isAllowed(TEXT_EOS_ID)).toBe(true);
    expect(fsm.isAllowed(0x09)).toBe(true);
    expect(fsm.isAllowed(0x0a)).toBe(true);
    expect(fsm.isAllowed(0x00)).toBe(false);
    expect(fsm.isAllowed(0x80)).toBe(false);
    expect(fsm.isAllowed(0xc1)).toBe(false);
    expect(fsm.isAllowed(0xf5)).toBe(false);

    // ASCII <= 0x7f
    fsm.step(0x41);
    expect(fsm.isAtCharBoundary()).toBe(true);

    // 2-byte (0xC2..0xDF)
    fsm.step(0xc3);
    expect(fsm.isAtCharBoundary()).toBe(false);
    expect(fsm.isAllowed(0x80)).toBe(true);
    expect(fsm.isAllowed(0xbf)).toBe(true);
    expect(fsm.isAllowed(TEXT_EOS_ID)).toBe(false);
    fsm.step(0xa4);
    expect(fsm.isAtCharBoundary()).toBe(true);

    // 3-byte 0xE0 (overlong guard: 0xA0..0xBF)
    fsm.step(0xe0);
    expect(fsm.isAllowed(0x9f)).toBe(false);
    expect(fsm.isAllowed(0xa0)).toBe(true);
    fsm.step(0xa4);
    expect(fsm.isAllowed(0x80)).toBe(true);
    fsm.step(0x85);
    expect(fsm.isAtCharBoundary()).toBe(true);

    // 3-byte 0xED (surrogate guard: 0x80..0x9F)
    fsm.step(0xed);
    expect(fsm.isAllowed(0x9f)).toBe(true);
    expect(fsm.isAllowed(0xa0)).toBe(false);
    fsm.step(0x9f);
    fsm.step(0xbf);
    expect(fsm.isAtCharBoundary()).toBe(true);

    // 3-byte 0xE1..0xEC and 0xEE..0xEF
    fsm.step(0xe2);
    expect(fsm.isAllowed(0x80)).toBe(true);
    expect(fsm.isAllowed(0xbf)).toBe(true);
    fsm.step(0x82);
    fsm.step(0xac);
    expect(fsm.isAtCharBoundary()).toBe(true);

    fsm.step(0xef);
    fsm.step(0xbb);
    fsm.step(0xbf);
    expect(fsm.isAtCharBoundary()).toBe(true);

    // 4-byte 0xF0 (0x90..0xBF), 0xF1..0xF3 (0x80..0xBF), 0xF4 (0x80..0x8F)
    fsm.step(0xf0);
    expect(fsm.isAllowed(0x8f)).toBe(false);
    expect(fsm.isAllowed(0x90)).toBe(true);
    fsm.step(0x9d);
    fsm.step(0x84);
    fsm.step(0x9e);
    expect(fsm.isAtCharBoundary()).toBe(true);

    fsm.step(0xf1);
    expect(fsm.isAllowed(0xbf)).toBe(true);
    fsm.step(0x80);
    fsm.step(0x80);
    fsm.step(0x80);
    expect(fsm.isAtCharBoundary()).toBe(true);

    fsm.step(0xf4);
    expect(fsm.isAllowed(0x8f)).toBe(true);
    expect(fsm.isAllowed(0x90)).toBe(false);
    // EOS/BOS/PAD resets state
    fsm.step(TEXT_EOS_ID);
    expect(fsm.isAtCharBoundary()).toBe(true);

    // Unmasked invalid byte triggers reset()
    fsm.step(0xf5);
    expect(fsm.isAtCharBoundary()).toBe(true);
  });

  it('builds allowedMask for custom vocabSize and handles selectNextToken edge cases', () => {
    const fsm = new Utf8ByteFsm();
    const smallMask = fsm.allowedMask(0x50);
    expect(smallMask.length).toBe(0x50);
    expect(smallMask[0x09]).toBe(1);
    expect(smallMask[0x41]).toBe(1);
    const tinyMask = fsm.allowedMask(5);
    expect(Array.from(tinyMask)).toEqual([0, 0, 0, 0, 0]);

    // selectNextToken with offset, small vocabSize, and all -Infinity fallback
    const logits = new Float32Array(TEXT_VOCAB_SIZE * 2).fill(-Infinity);
    expect(fsm.selectNextToken(logits, 0, 5)).toBe(TEXT_EOS_ID);
    logits[TEXT_VOCAB_SIZE + 0x0a] = 5.0; // newline wins at offset=TEXT_VOCAB_SIZE
    expect(fsm.selectNextToken(logits, TEXT_VOCAB_SIZE)).toBe(0x0a);
    logits[TEXT_VOCAB_SIZE + 0xc2] = 9.0; // valid lead byte wins
    expect(fsm.selectNextToken(logits, TEXT_VOCAB_SIZE)).toBe(0xc2);
    logits[TEXT_VOCAB_SIZE + TEXT_EOS_ID] = 12.0; // EOS wins
    expect(fsm.selectNextToken(logits, TEXT_VOCAB_SIZE)).toBe(TEXT_EOS_ID);

    // Continuation state: selects valid continuation byte and falls back to minNext on all -Infinity
    fsm.step(0xe0);
    const maskCont = fsm.allowedMask();
    expect(maskCont[0xa0]).toBe(1);
    expect(maskCont[0x9f]).toBe(0);
    const contLogits = new Float32Array(TEXT_VOCAB_SIZE).fill(-5.0);
    contLogits[0x20] = 99.0; // invalid continuation
    contLogits[0xa8] = 4.0; // valid continuation in 0xA0..0xBF
    expect(fsm.selectNextToken(contLogits)).toBe(0xa8);
    const negInf = new Float32Array(TEXT_VOCAB_SIZE).fill(-Infinity);
    expect(fsm.selectNextToken(negInf)).toBe(0xa0);
  });
});

describe('stripSysLyrText & SysLyrStructuralFsm', () => {
  it('strips non-structural words from <sys_lyr> spans', () => {
    expect(stripSysLyrText(null as unknown as string)).toBe('');
    expect(stripSysLyrText('v=1 @0 Hello lyr-beg @1 world lyr-mid @2 foo lyr-end @3 lyr-ext v2')).toBe(
      'v=1 @0 lyr-beg @1 lyr-mid @2 lyr-end @3 lyr-ext v2',
    );
  });

  it('constrains every state transition in SysLyrStructuralFsm', () => {
    const fsm = new SysLyrStructuralFsm();
    expect(fsm.isAtCharBoundary()).toBe(true);
    expect(fsm.isAllowed(-1)).toBe(false);
    expect(fsm.isAllowed(TEXT_VOCAB_SIZE)).toBe(false);

    // Empty state: allows 'v', '@', EOS; forbids 'l'
    expect(fsm.isAllowed(0x76)).toBe(true);
    expect(fsm.isAllowed(0x40)).toBe(true);
    expect(fsm.isAllowed(TEXT_EOS_ID)).toBe(true);
    expect(fsm.isAllowed(0x6c)).toBe(false);

    // 'v' -> '=', digits
    fsm.step(0x76);
    expect(fsm.isAllowed(0x3d)).toBe(true);
    expect(fsm.isAllowed(0x31)).toBe(true);
    expect(fsm.isAllowed(0x20)).toBe(false);

    // 'v=' -> digits only
    fsm.step(0x3d);
    expect(fsm.isAllowed(0x32)).toBe(true);
    expect(fsm.isAllowed(0x20)).toBe(false);

    // 'v=2' -> digits, space, EOS
    fsm.step(0x32);
    expect(fsm.isAllowed(0x30)).toBe(true);
    expect(fsm.isAllowed(0x20)).toBe(true);
    expect(fsm.isAllowed(TEXT_EOS_ID)).toBe(true);

    // After 'v=2 ': no @onset yet, so 'l' still forbidden and EOS forbidden after trailing space
    fsm.step(0x20);
    expect(fsm.isAllowed(0x6c)).toBe(false);
    expect(fsm.isAllowed(TEXT_EOS_ID)).toBe(false);

    // '@' -> digits only
    fsm.step(0x40);
    expect(fsm.isAllowed(0x30)).toBe(true);
    expect(fsm.isAllowed(0x20)).toBe(false);

    // '@0' -> digits, space, EOS
    fsm.step(0x30);
    expect(fsm.isAllowed(0x31)).toBe(true);
    expect(fsm.isAllowed(0x20)).toBe(true);
    expect(fsm.isAllowed(TEXT_EOS_ID)).toBe(true);

    // '@0 ' -> now has onset anchor, so 'l' IS allowed!
    fsm.step(0x20);
    expect(fsm.isAllowed(0x6c)).toBe(true);

    // Walk 'lyr-e' -> allows 'n' (lyr-end) and 'x' (lyr-ext), forbids 'g'
    for (const ch of 'lyr-e') {
      fsm.step(ch.charCodeAt(0));
    }
    expect(fsm.isAllowed('n'.charCodeAt(0))).toBe(true);
    expect(fsm.isAllowed('x'.charCodeAt(0))).toBe(true);
    expect(fsm.isAllowed('g'.charCodeAt(0))).toBe(false);

    // Complete 'lyr-ext' -> allows space and EOS
    fsm.step('x'.charCodeAt(0));
    fsm.step('t'.charCodeAt(0));
    expect(fsm.isAllowed(0x20)).toBe(true);
    expect(fsm.isAllowed(TEXT_EOS_ID)).toBe(true);

    // selectNextToken picks valid byte and falls back to eosId on all -Infinity
    const lyrLogits = new Float32Array(TEXT_VOCAB_SIZE).fill(-5.0);
    lyrLogits[0x43] = 100.0; // forbidden 'C'
    lyrLogits[0x20] = 3.0; // valid ' '
    expect(fsm.selectNextToken(lyrLogits)).toBe(0x20);
    const negInf = new Float32Array(TEXT_VOCAB_SIZE).fill(-Infinity);
    expect(fsm.selectNextToken(negInf)).toBe(TEXT_EOS_ID);

    // Unmasked '@a ' (tokLen >= 2 starting with '@' but non-digit) -> 'l' forbidden, '@' allowed
    fsm.reset();
    for (const ch of '@a ') fsm.step(ch.charCodeAt(0));
    expect(fsm.isAllowed(0x6c)).toBe(false);
    expect(fsm.isAllowed(TEXT_EOS_ID)).toBe(false);
    expect(fsm.isAllowed(0x40)).toBe(true);

    // Unmasked corrupted states: 'va', '@a', 'v=a', 'xyz' -> fallback EOS only
    for (const corrupt of ['va', '@a', 'v=a', 'xyz']) {
      fsm.reset();
      for (const ch of corrupt) fsm.step(ch.charCodeAt(0));
      const mask = fsm.allowedMask();
      expect(mask[TEXT_EOS_ID]).toBe(1);
    }

    // step() ignores out-of-range bytes >= 256 (except BOS/PAD/EOS which reset)
    fsm.step(999);
    fsm.step(TEXT_PAD_ID);
    expect(fsm.emittedBytes).toEqual([]);
    expect(fsm.allowedMask(0).length).toBe(0);
  });
});

describe('decodeTextSpanBytes, sanitizeDecodedTextSpan, dedupOnsetSpanText, detectTextSpanLoop, formatTextSpanForBekern', () => {
  it('decodes UTF-8 bytes, normalizes NFC, and strips blocked chars', () => {
    // 'e' + combining acute + replacement/warning chars + PAD + out-of-range + EOS + trailing ignored bytes
    const bytes = [TEXT_BOS_ID, TEXT_PAD_ID, 0x65, 0xcc, 0x81, 0xe2, 0x9a, 0xa0, 0xff, 999, TEXT_EOS_ID, 0x41];
    expect(decodeTextSpanBytes(bytes)).toBe('\u00e9');
  });

  it('sanitizes control tokens, XML control chars, and whitespace', () => {
    expect(sanitizeDecodedTextSpan(null as unknown as string)).toBe('');
    expect(
      sanitizeDecodedTextSpan(' <sys_lyr v=2> <schema:full> <bos> Allegro\x00\x0b\x7f \ufffd \u26a0 </text_span> '),
    ).toBe('Allegro');
  });

  it('deduplicates (verse, @onset) spans while preserving multi-verse and leading tokens', () => {
    expect(dedupOnsetSpanText('')).toBe('');
    expect(dedupOnsetSpanText('Allegro  ma   non')).toBe('Allegro ma non');
    expect(dedupOnsetSpanText('v=1 dolce @0 C @0 D')).toBe('v=1 dolce @0 C');
    expect(dedupOnsetSpanText('v=1 v=2 @0 C @0 D v=3 @0 E')).toBe('v=2 @0 C v=3 @0 E');
    expect(dedupOnsetSpanText('intro @0 A @0 B')).toBe('intro @0 A');
    // Non-onset token after leading verse with later @onset
    expect(dedupOnsetSpanText('v=1 lead1 @0 A')).toBe('v=1 lead1 @0 A');
    // Edge case: v=N inside second loop followed by non-onset token
    expect(dedupOnsetSpanText('@0 A v=2 trailing')).toBe('@0 A v=2 trailing');
  });

  it('detects byte cycles, 1..8-word n-gram loops, and onset dedup loops', () => {
    const enc = (s: string) => [TEXT_BOS_ID, ...new TextEncoder().encode(s)];

    expect(detectTextSpanLoop(enc('abc')).looped).toBe(false); // bodyLen < 4
    expect(detectTextSpanLoop(enc('Allegro')).looped).toBe(false); // not at word boundary

    // Period-3 byte cycle x4
    const p3 = detectTextSpanLoop(enc('Xabcabcabcabc'));
    expect(p3.looped).toBe(true);
    expect(p3.reason).toBe('byte_cycle_p3');
    expect(decodeTextSpanBytes(p3.trimmedBytes!)).toBe('Xabc');

    // Word boundary via \t, \n, \r, and TEXT_EOS_ID
    const rTab = detectTextSpanLoop(enc('a a a\t'));
    expect(rTab.looped).toBe(true);
    expect(rTab.reason).toBe('word_ngram_1x3');

    const r2x3 = detectTextSpanLoop(enc('a b a b a b\n'));
    expect(r2x3.looped).toBe(true);
    expect(r2x3.reason).toBe('word_ngram_2x3');

    const r3x2 = detectTextSpanLoop(enc('one two three one two three\r'));
    expect(r3x2.looped).toBe(true);
    expect(r3x2.reason).toBe('word_ngram_3x2');

    // @onset dedup triggered at EOS boundary, and disabled when maxOnsetRepeats < 2
    const onsetEos = [...enc('v=1 @0 A v=1 @0 B'), TEXT_EOS_ID];
    const rOnset = detectTextSpanLoop(onsetEos, { maxOnsetRepeats: 2 });
    expect(rOnset.looped).toBe(true);
    expect(rOnset.reason).toBe('onset_dedup_@0');
    expect(detectTextSpanLoop(onsetEos, { maxOnsetRepeats: 1 }).looped).toBe(false);

    // Clean text at word boundary
    expect(detectTextSpanLoop(enc('Allegro ma non troppo ')).looped).toBe(false);
  });

  it('formats Layer-3 spans including empty spans and <sys_lyr> stripping', () => {
    expect(formatTextSpanForBekern('<dir>', 'dolce')).toBe('<dir> dolce </text_span>');
    expect(formatTextSpanForBekern('<dir>', '<sys>')).toBe('<dir> </text_span>');
    expect(formatTextSpanForBekern('<sys_lyr>', 'v=1 @0 word lyr-beg')).toBe('<sys_lyr> v=1 @0 lyr-beg </text_span>');
  });
});

describe('runTextSpanDecodeLoop', () => {
  it('decodes text cleanly, passes memYNorm conditionally, and disposes intermediate KVs', async () => {
    const { ort, created } = makeMockOrt();
    const { session, produced, seenFeeds } = makeScriptedSession([...new TextEncoder().encode('Vivace'), TEXT_EOS_ID], {
      nLayers: 2,
      inputNames: ['text_tok_id', 'step_pos', 'mem_y_norm'],
    });
    const kvs = makeCallerKvs(2, 5);
    const memYNorm = new MockTensor('float32', new Float32Array(4), [1, 2, 2], { gpuResident: true, label: 'memY' });

    const res = await runTextSpanDecodeLoop({
      ort,
      textDecoderSession: session,
      openToken: '<tempo>',
      ...kvs,
      memYNorm,
      stepPos: 5,
    });

    expect(res.hitEos).toBe(true);
    expect(res.text).toBe('Vivace');
    expect(seenFeeds.every((f) => f.hasMemY)).toBe(true);
    expect(created.every((t) => t.disposed)).toBe(true);
    expect(produced.every((t) => t.disposed)).toBe(true);
    expect([...kvs.pastK, ...kvs.pastV, ...kvs.crossK, ...kvs.crossV, memYNorm].every((t) => !t.disposed)).toBe(true);

    // When inputNames omits mem_y_norm, memYNorm must NOT be passed
    const { ort: ort2 } = makeMockOrt();
    const { session: sess2, seenFeeds: feeds2 } = makeScriptedSession([TEXT_EOS_ID], {
      nLayers: 1,
      inputNames: ['text_tok_id', 'step_pos'],
      omitDims: true,
      throwDisposeOnOut: true,
    });
    const kvs2 = makeCallerKvs(1, 2);
    const res2 = await runTextSpanDecodeLoop({
      ort: ort2,
      textDecoderSession: sess2,
      openToken: '<dir>',
      ...kvs2,
      memYNorm,
      stepPos: 2,
    });
    expect(feeds2[0].hasMemY).toBe(false);
    expect(res2.text).toBe('');
  });

  it('handles cancellation, maxLen truncation, final-check loop trim, unmasked mode, and error cleanup', async () => {
    // 1. Immediate cancellation via shouldCancel
    const { ort } = makeMockOrt();
    const { session } = makeScriptedSession([0x41, 0x42], { nLayers: 1 });
    const kvs = makeCallerKvs(1, 1);
    let cancelStep = 0;
    const resCancel = await runTextSpanDecodeLoop({
      ort,
      textDecoderSession: session,
      openToken: '<dir>',
      ...kvs,
      stepPos: 1,
      shouldCancel: () => cancelStep++ >= 1,
    });
    expect(resCancel.cancelled).toBe(true);
    expect(resCancel.steps).toBe(1);
    expect(resCancel.hitEos).toBe(false);

    // 2. In-loop word n-gram break stops before reading trailing tokens
    const runaway = 'in the beams in the beams forever';
    const { ort: ortLoop } = makeMockOrt();
    const { session: sessLoop, produced: prodLoop } = makeScriptedSession(
      [...new TextEncoder().encode(runaway), TEXT_EOS_ID],
      { nLayers: 1 },
    );
    const kvsLoop = makeCallerKvs(1, 1);
    const resLoop = await runTextSpanDecodeLoop({
      ort: ortLoop,
      textDecoderSession: sessLoop,
      openToken: '<dir>',
      ...kvsLoop,
      stepPos: 1,
    });
    expect(resLoop.stoppedByLoopGuard).toBe(true);
    expect(resLoop.loopReason).toBe('word_ngram_3x2');
    expect(resLoop.text).toBe('in the beams');
    expect(resLoop.steps).toBeLessThan(runaway.length);
    expect(prodLoop.every((t) => t.disposed)).toBe(true);

    // 2b. maxLen reached right on '@0' (no trailing space) -> finalCheck triggers onset dedup + appends EOS
    const partialOnset = '@0 C @0';
    const { ort: ort2 } = makeMockOrt();
    const { session: sess2 } = makeScriptedSession([...new TextEncoder().encode(partialOnset)], { nLayers: 1 });
    const kvs2 = makeCallerKvs(1, 1);
    const resMax = await runTextSpanDecodeLoop({
      ort: ort2,
      textDecoderSession: sess2,
      openToken: '<harm>',
      ...kvs2,
      stepPos: 1,
      maxLen: partialOnset.length,
      dedupOnsetsOnFinalize: false,
    });
    expect(resMax.hitEos).toBe(false);
    expect(resMax.stoppedByLoopGuard).toBe(true);
    expect(resMax.loopReason).toBe('onset_dedup_@0');
    expect(resMax.text).toBe('@0 C');

    // 2b. <sys_lyr> enforces SysLyrStructuralFsm & stripSysLyrText even with enableUtf8Mask=false
    const { ort: ortLyr } = makeMockOrt();
    const lyrValid = 'v=1 @0 lyr-beg';
    const lyrScript: Array<number | Float32Array> = [...new TextEncoder().encode(lyrValid)].map((b) => {
      const a = new Float32Array(TEXT_VOCAB_SIZE).fill(-10);
      a[0x43] = 100; // 'C' blocked by SysLyrStructuralFsm
      a[b] = 5;
      return a;
    });
    lyrScript.push(TEXT_EOS_ID);
    const { session: sessLyr } = makeScriptedSession(lyrScript, { nLayers: 1 });
    const kvsLyr = makeCallerKvs(1, 1);
    const resLyr = await runTextSpanDecodeLoop({
      ort: ortLyr,
      textDecoderSession: sessLyr,
      openToken: '<sys_lyr>',
      ...kvsLyr,
      stepPos: 1,
      enableUtf8Mask: false,
    });
    expect(resLyr.hitEos).toBe(true);
    expect(resLyr.text).toBe(lyrValid);
    expect(resLyr.formatted).toBe(`<sys_lyr> ${lyrValid} </text_span>`);

    // 3. enableUtf8Mask: false & enableLoopGuard: false on <dir> (unmasked argmax skips BOS/PAD)
    const { ort: ort3 } = makeMockOrt();
    const bosLogits = new Float32Array(TEXT_VOCAB_SIZE).fill(-10);
    bosLogits[TEXT_BOS_ID] = 100; // skipped
    bosLogits[TEXT_PAD_ID] = 90; // skipped
    bosLogits[0x41] = 5; // 'A'
    const { session: sess3 } = makeScriptedSession([bosLogits, 0x41, 0x41, TEXT_EOS_ID], { nLayers: 1 });
    const kvs3 = makeCallerKvs(1, 1);
    const resUnmasked = await runTextSpanDecodeLoop({
      ort: ort3,
      textDecoderSession: sess3,
      openToken: '<dir>',
      ...kvs3,
      stepPos: 1,
      enableUtf8Mask: false,
      enableLoopGuard: false,
    });
    expect(resUnmasked.text).toBe('AAA');

    // 4. Mid-run error on step 2 (after ownsKv=true) and getData() throw (kvSwapped=false) both dispose all KVs cleanly
    const { ort: ort4 } = makeMockOrt();
    const kvs4 = makeCallerKvs(1, 1);
    const pkStep1 = new MockTensor('float32', new Float32Array(0), [1, 2, 1, 8], { gpuResident: true, label: 'pk1' });
    const pvStep1 = new MockTensor('float32', new Float32Array(0), [1, 2, 1, 8], { gpuResident: true, label: 'pv1' });
    const pkStep2 = new MockTensor('float32', new Float32Array(0), [1, 2, 1, 8], { gpuResident: true, label: 'pk2' });
    const pvStep2 = new MockTensor('float32', new Float32Array(0), [1, 2, 1, 8], { gpuResident: true, label: 'pv2' });
    let errCall = 0;
    const errSession = {
      async run() {
        errCall++;
        if (errCall === 1) {
          return {
            text_logits: new MockTensor('float32', (() => { const a = new Float32Array(TEXT_VOCAB_SIZE).fill(-10); a[0x41] = 10; return a; })(), [1, 1, TEXT_VOCAB_SIZE]),
            present_k_0: pkStep1,
            present_v_0: pvStep1,
          };
        }
        return {
          text_logits: {
            dims: [1, 1, TEXT_VOCAB_SIZE],
            async getData() {
              throw new Error('GPU readback failed');
            },
            dispose() {},
          },
          present_k_0: pkStep2,
          present_v_0: pvStep2,
        };
      },
    };
    await expect(
      runTextSpanDecodeLoop({
        ort: ort4,
        textDecoderSession: errSession as never,
        openToken: '<dir>',
        ...kvs4,
        stepPos: 1,
      }),
    ).rejects.toThrow('GPU readback failed');
    expect(pkStep1.disposed).toBe(true);
    expect(pvStep1.disposed).toBe(true);
    expect(pkStep2.disposed).toBe(true);
    expect(pvStep2.disposed).toBe(true);
    expect(kvs4.pastK[0].disposed).toBe(false);
  });
});
