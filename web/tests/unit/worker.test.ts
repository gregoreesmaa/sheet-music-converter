import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import {
  BekernFsa,
  BekernFullSyntaxFsa,
  sanitizeBekernForMscz,
  extractPageTailState,
  applyCrossPageHeaderCarryover,
  shouldTriggerPageRescue,
  applyBlankIlmsPenalty,
  prefillPrevStateKv,
  compileBekernWithFallback,
  draftMtpTokens,
  verifyMtpBatch,
  resolveManifestTextDecoderFile,
  hydrateLayer3TextSpans,
  detectWebNnNpu,
  buildOrtExecutionProvider,
  trimToCleanBoundary,
  formatOrtError,
  // Re-exports from worker.js
  decodeProseLayoutOutputs,
  emitOcrRegions,
  extractCleanOcrCrop,
  splitAndStitchPacketPages,
  planTwoModeBands,
  slicePrevStateForBand,
  stitchModeABands,
  stitchModeBBands,
  npuHostRouteAndPool,
  BarAnchorMonitor,
  runBarKvRewind,
  remainingBeatForbiddenIds,
} from '../../worker.js';

// ---------------------------------------------------------------------------
// Shared vocab & logit helpers
// ---------------------------------------------------------------------------

const V1_V2_VOCAB = [
  '<pad>', '<bos>', '<eos>', '<sys>',
  'clef-G-2', 'clef-F-4', 'clef-C-3', 'clef-G-2-8vb', 'clef-F-4-8va',
  'key+0', 'key+1', 'key-1', 'key-2',
  'time-4-4', 'time-3-4', 'time-2-4', 'time-6-8',
  'bar', 'bar-light-heavy', 'bar-repeat-right', 'bar-double', 'bar-repeat-left',
  'voice-1', 'voice-2', 'voice-3',
  'tuplet-start-3-2', 'tuplet-stop',
  'tup-open', 'tup-close', '<staff>',
  'dyn-p', 'dyn-mp', 'dyn-mf', 'dyn-f', 'dyn-sfp',
  'hairpin-cresc-start', 'hairpin-dim-start', 'hairpin-stop',
  'ottava-8va', 'ottava-8vb', 'ottava-stop', 'volta-1', 'volta-2',
  'grace', 'chord', 'rest', 'bar-rest',
  'breve', 'whole', 'half', 'quarter', 'eighth', '16th', '32nd', '64th', '128th',
  'A', 'B', 'C', 'D', 'E', 'F', 'G',
  '-1', '0', '1', '2', '3', '4', '5', '6', '7', '8',
  'a-2', 'a-1', 'a1', 'a2',
  'dot', 'stacc', 'accent', 'tenuto', 'fermata', 'slur-start', 'slur-stop',
  'art-trill', 'cue', 'xstaff-up', 'xstaff-down',
  'tie-start', 'tie-stop',
  'time', 'tuplet-start', '/', 'multi-rest',
];

const V2_WITH_9_VOCAB = [...V1_V2_VOCAB, '9'];

const FULL_VOCAB = [
  ...V2_WITH_9_VOCAB,
  '<prev_state>', '</prev_state>', '<partial_bar>',
  '<schema:full>', '<score_meta>', '</score_meta>', '<group>', '<part>', '<staff-def>', '<transpose>',
  'stem-up', 'beam-start', '<chord>', 'grace-slash', 'unpitched', 'marcato',
  '<sys_lyr>', '<harm>', '<tempo>', '<dir>', '<reh>', '<fb>', '<part_name>', '</text_span>',
  'lyr-beg', 'lyr-mid', 'lyr-end', 'lyr-ext', 'lyr-single',
  'v=1', 'v=2', ':', '10', '11', '12', '24', '<multirest>',
  ...Array.from({ length: 45 }, (_, i) => `@${i}`),
];

function makeTokenMap(vocab: string[]): Record<string, number> {
  return Object.fromEntries(vocab.map((t, i) => [t, i]));
}

function makeLogits(vocab: string[], overrides: Record<string, number>): Float32Array {
  const t2i = makeTokenMap(vocab);
  const arr = new Float32Array(vocab.length).fill(-10);
  for (const [tok, val] of Object.entries(overrides)) {
    const id = t2i[tok];
    if (id === undefined) throw new Error(`Unknown test vocab token: ${tok}`);
    arr[id] = val;
  }
  return arr;
}

interface FsaLike {
  selectNextToken: (l: Float32Array, n: number, o?: number | null) => number;
}

const prefillKv = prefillPrevStateKv as unknown as (opts: Record<string, unknown>) => Promise<{
  pastK: MockTensor[];
  pastV: MockTensor[];
  prefilledLen: number;
}>;

const compileWithFallback = compileBekernWithFallback as (
  raw: string,
  title: string,
  opts?: Record<string, unknown>,
) => {
  msczBytes: Uint8Array;
  musicXml: string;
  bekern: string;
  usedFallback: boolean;
  droppedMeasures: number;
  usedLenient?: boolean;
};

const resolveTdFile = resolveManifestTextDecoderFile as (m: unknown, t?: unknown) => string | null;

const hydrateSpans = hydrateLayer3TextSpans as unknown as (opts: Record<string, unknown>) => Promise<{
  tokens: string[];
  hydratedSpans: number;
  entropies?: number[];
}>;

const triggerRescue = shouldTriggerPageRescue as unknown as (opts?: {
  emittedSystems?: number;
  expectedSysCount?: number | null;
  usedDewarp?: boolean;
}) => { retryNoDewarp: boolean; escalateStripFallback: boolean };

function pickTok(
  fsa: unknown,
  vocab: string[],
  overrides: Record<string, number>,
  offset: number | null = null,
): string {
  const f = fsa as FsaLike;
  const logits = makeLogits(vocab, overrides);
  if (offset && offset > 0) {
    const padded = new Float32Array(offset + vocab.length).fill(-50);
    padded.set(logits, offset);
    return vocab[f.selectNextToken(padded, vocab.length, offset)];
  }
  return vocab[f.selectNextToken(logits, vocab.length, offset)];
}

function feedToks(fsa: { step: (id: number) => void }, vocab: string[], toks: string[]): void {
  const t2i = makeTokenMap(vocab);
  for (const tok of toks) {
    const id = t2i[tok];
    if (id === undefined) throw new Error(`Unknown test vocab token: ${tok}`);
    fsa.step(id);
  }
}

interface MockTensor {
  type: string;
  data: unknown;
  dims: number[];
  disposed: boolean;
  dispose: () => void;
  getData: () => Promise<unknown>;
}

function createMockOrt() {
  class Tensor implements MockTensor {
    type: string;
    data: unknown;
    dims: number[];
    disposed = false;
    constructor(type: string, data: unknown, dims: number[]) {
      this.type = type;
      this.data = data;
      this.dims = dims;
    }
    dispose() {
      this.disposed = true;
    }
    async getData() {
      return this.data;
    }
  }
  return { Tensor };
}

// ---------------------------------------------------------------------------
// Re-exports sanity check
// ---------------------------------------------------------------------------

describe('worker.js re-exports', () => {
  it('re-exports all 12 companion runtime/guard symbols', () => {
    expect(typeof decodeProseLayoutOutputs).toBe('function');
    expect(typeof emitOcrRegions).toBe('function');
    expect(typeof extractCleanOcrCrop).toBe('function');
    expect(typeof splitAndStitchPacketPages).toBe('function');
    expect(typeof planTwoModeBands).toBe('function');
    expect(typeof slicePrevStateForBand).toBe('function');
    expect(typeof stitchModeABands).toBe('function');
    expect(typeof stitchModeBBands).toBe('function');
    expect(typeof npuHostRouteAndPool).toBe('function');
    expect(typeof BarAnchorMonitor).toBe('function');
    expect(typeof runBarKvRewind).toBe('function');
    expect(typeof remainingBeatForbiddenIds).toBe('function');
  });
});

// ---------------------------------------------------------------------------
// 1. BekernFsa
// ---------------------------------------------------------------------------

describe('BekernFsa', () => {
  it('classifies valid/invalid header & musical tokens and ignores unknown tokens', () => {
    const weirdVocab = [
      ...V1_V2_VOCAB,
      'unknown-tok',
      'clef-G',
      'clef-GG-2',
      'clef-G-x',
      'clef-G-2-16va',
      'clef-G-2-3-4',
      'key+abc',
      'time-0-4',
      'time-4-0',
      'time-a-4',
      'voice-0',
      'voice-abc',
      'tuplet-start-0-2',
      'tuplet-start-3-0',
    ];
    const fsa = new BekernFsa(weirdVocab);
    const t2i = makeTokenMap(weirdVocab);
    for (const bad of [
      'unknown-tok',
      'clef-G',
      'clef-GG-2',
      'clef-G-x',
      'clef-G-2-16va',
      'clef-G-2-3-4',
      'key+abc',
      'time-0-4',
      'time-4-0',
      'time-a-4',
      'voice-0',
      'voice-abc',
      'tuplet-start-0-2',
      'tuplet-start-3-0',
    ]) {
      expect(fsa.tokenClass[t2i[bad]]).toBe(0);
    }
    expect(fsa.tokenClass[t2i['clef-G-2-8vb']]).not.toBe(0);
    expect(fsa.tokenClass[t2i['clef-F-4-8va']]).not.toBe(0);
    expect(fsa.tokenClass[t2i['-1']]).not.toBe(0);
    expect(fsa.digitVal[t2i['-1']]).toBe(-1);
    expect(fsa.digitVal[t2i['4']]).toBe(4);
  });

  it('enforces header -> dur -> step -> oct -> pitch tail (alter/dot/mod/tie) -> chord/grace/rest/bar-rest rules', () => {
    const fsa = new BekernFsa(V1_V2_VOCAB);
    // Out-of-bounds & special tokens are safe no-ops
    fsa.step(-1);
    fsa.step(V1_V2_VOCAB.length + 10);
    feedToks(fsa, V1_V2_VOCAB, ['<pad>', '<bos>']);

    // In HEADER: bare step, octave, alter, dot, chord are forbidden
    expect(
      pickTok(fsa, V1_V2_VOCAB, { F: 100, '4': 99, a1: 98, dot: 97, chord: 96, '<pad>': 95, 'clef-G-2': 5 }),
    ).toBe('clef-G-2');
    feedToks(fsa, V1_V2_VOCAB, ['clef-G-2', 'key+0', 'time-4-4']);

    // Explicit offset selection
    expect(pickTok(fsa, V1_V2_VOCAB, { quarter: 5, F: 99 }, 12)).toBe('quarter');
    feedToks(fsa, V1_V2_VOCAB, ['quarter']);

    // NEED_STEP -> only A..G
    expect(pickTok(fsa, V1_V2_VOCAB, { '4': 100, bar: 99, '<eos>': 98, F: 3 })).toBe('F');
    feedToks(fsa, V1_V2_VOCAB, ['F']);

    // NEED_OCT -> only -1..9
    expect(pickTok(fsa, V1_V2_VOCAB, { F: 100, bar: 99, a1: 98, '-1': 4 })).toBe('-1');
    feedToks(fsa, V1_V2_VOCAB, ['-1']);

    // PITCH_TAIL: alter allowed first, then up to 3 dots, then mod/tie
    expect(pickTok(fsa, V1_V2_VOCAB, { a1: 10 })).toBe('a1');
    feedToks(fsa, V1_V2_VOCAB, ['a1', 'dot', 'dot', 'dot']);
    // 4th dot is blocked (MAX_DOTS_PER_EVENT = 3) and alter is blocked after alter/dot
    expect(pickTok(fsa, V1_V2_VOCAB, { dot: 100, 'a-1': 99, 'a2': 98, stacc: 5 })).toBe('stacc');
    feedToks(fsa, V1_V2_VOCAB, ['stacc']);
    // After mod, dot and alter are blocked; tie or chord allowed
    expect(pickTok(fsa, V1_V2_VOCAB, { dot: 100, a1: 99, 'tie-start': 5 })).toBe('tie-start');
    feedToks(fsa, V1_V2_VOCAB, ['tie-start']);

    // Boundary token from PITCH_TAIL transitions cleanly into BODY
    feedToks(fsa, V1_V2_VOCAB, ['clef-G-2']); // header token in BODY keeps BODY

    // Rest -> NEED_DUR_REST -> REST_TAIL (dots <= 3, mod, no alter/chord)
    feedToks(fsa, V1_V2_VOCAB, ['rest']);
    expect(pickTok(fsa, V1_V2_VOCAB, { C: 100, bar: 99, eighth: 3 })).toBe('eighth');
    feedToks(fsa, V1_V2_VOCAB, ['eighth', 'dot']);
    expect(pickTok(fsa, V1_V2_VOCAB, { a1: 100, chord: 99, fermata: 5 })).toBe('fermata');
    feedToks(fsa, V1_V2_VOCAB, ['fermata']);
    // Boundary token from REST_TAIL (e.g. bar-rest clears segLast so chord is disallowed)
    feedToks(fsa, V1_V2_VOCAB, ['bar-rest']);
    expect(pickTok(fsa, V1_V2_VOCAB, { chord: 100, quarter: 5 })).toBe('quarter');
  });

  it('enforces voice growth/dedup, chord cap (8), grace cap (8), dirRun cap (3), <staff> cap (24), and <eos>/<sys>', () => {
    const fsa = new BekernFsa(V1_V2_VOCAB);
    feedToks(fsa, V1_V2_VOCAB, ['clef-G-2', 'key+0', 'time-4-4']);

    // Voice 2 grows segLast/tupletDepth, duplicate voice-2 blocked
    feedToks(fsa, V1_V2_VOCAB, ['voice-2']);
    expect(fsa.seg).toBe(1);
    expect(fsa.segLast?.length).toBe(2);
    expect(pickTok(fsa, V1_V2_VOCAB, { 'voice-2': 100, 'voice-1': 5 })).toBe('voice-1');
    feedToks(fsa, V1_V2_VOCAB, ['voice-1']);

    // Grace cap = 8
    for (let g = 0; g < 8; g++) {
      feedToks(fsa, V1_V2_VOCAB, ['grace', '16th', 'C', '4']);
    }
    expect(pickTok(fsa, V1_V2_VOCAB, { grace: 100, quarter: 2 })).toBe('quarter');
    feedToks(fsa, V1_V2_VOCAB, ['quarter', 'D', '4']);

    // Chord cap = 8
    for (let c = 0; c < 8; c++) {
      feedToks(fsa, V1_V2_VOCAB, ['chord', 'quarter', 'E', '4']);
    }
    expect(pickTok(fsa, V1_V2_VOCAB, { chord: 100, bar: 2 })).toBe('bar');
    feedToks(fsa, V1_V2_VOCAB, ['bar']);

    // Direction run cap = 3 & identical consecutive direction blocked
    feedToks(fsa, V1_V2_VOCAB, ['dyn-p']);
    expect(pickTok(fsa, V1_V2_VOCAB, { 'dyn-p': 100, 'dyn-f': 5 })).toBe('dyn-f');
    feedToks(fsa, V1_V2_VOCAB, ['dyn-f', 'ottava-8va']);
    expect(pickTok(fsa, V1_V2_VOCAB, { 'dyn-mp': 100, 'bar-repeat-left': 99, quarter: 1 })).toBe('quarter');
    feedToks(fsa, V1_V2_VOCAB, ['quarter', 'C', '4', 'bar']);

    // MAX_STAVES_PER_BAR = 24
    for (let s = 0; s < 24; s++) {
      feedToks(fsa, V1_V2_VOCAB, ['<staff>']);
    }
    expect(pickTok(fsa, V1_V2_VOCAB, { '<staff>': 100, bar: 5 })).toBe('bar');
    feedToks(fsa, V1_V2_VOCAB, ['bar']);
    expect(pickTok(fsa, V1_V2_VOCAB, { '<staff>': 100, bar: 5 })).toBe('<staff>');

    // <eos> is no-op in boundary, <sys> resets everything
    feedToks(fsa, V1_V2_VOCAB, ['<eos>', '<sys>']);
    expect(fsa.mode).toBe(0);
    expect(fsa.staffCount).toBe(0);
  });

  it('handles compositional time, tuplet-start, tup-open (with & without 9 / maxTupletDepth), and multi-rest', () => {
    const fsa = new BekernFsa(V2_WITH_9_VOCAB, { maxTupletDepth: 2 });
    const t2i = makeTokenMap(V2_WITH_9_VOCAB);

    // 1. Compositional time with 2-digit numerator and 1-digit '1' -> boundary or '6'
    feedToks(fsa, V2_WITH_9_VOCAB, ['clef-G-2', 'key+0', 'time']);
    expect(pickTok(fsa, V2_WITH_9_VOCAB, { '0': 100, '/': 99, '1': 5 })).toBe('1');
    feedToks(fsa, V2_WITH_9_VOCAB, ['1']);
    expect(pickTok(fsa, V2_WITH_9_VOCAB, { quarter: 100, '2': 5 })).toBe('2');
    feedToks(fsa, V2_WITH_9_VOCAB, ['2']);
    // After 2 numerator digits, only '/' is allowed
    expect(pickTok(fsa, V2_WITH_9_VOCAB, { '4': 100, '/': 2 })).toBe('/');
    feedToks(fsa, V2_WITH_9_VOCAB, ['/']);
    // Denominator '1' allows '6' or boundary token (e.g. quarter)
    feedToks(fsa, V2_WITH_9_VOCAB, ['1']);
    expect(pickTok(fsa, V2_WITH_9_VOCAB, { '4': 100, '6': 5 })).toBe('6');
    feedToks(fsa, V2_WITH_9_VOCAB, ['6']);
    expect(fsa.compState).toBe(0);

    // Denominator '1' followed immediately by boundary token dispatches _stepBoundary
    feedToks(fsa, V2_WITH_9_VOCAB, ['time', '4', '/', '1']);
    expect(pickTok(fsa, V2_WITH_9_VOCAB, { '2': 100, quarter: 5 })).toBe('quarter');
    feedToks(fsa, V2_WITH_9_VOCAB, ['quarter', 'C', '4']);

    // Denominator '3' -> forces '2' (32), '6' -> forces '4' (64)
    feedToks(fsa, V2_WITH_9_VOCAB, ['time', '5', '/', '3']);
    expect(pickTok(fsa, V2_WITH_9_VOCAB, { '4': 100, '2': 2 })).toBe('2');
    feedToks(fsa, V2_WITH_9_VOCAB, ['2']);
    feedToks(fsa, V2_WITH_9_VOCAB, ['time', '7', '/', '6']);
    expect(pickTok(fsa, V2_WITH_9_VOCAB, { '8': 100, '4': 2 })).toBe('4');
    feedToks(fsa, V2_WITH_9_VOCAB, ['4']);

    // 2. Compositional tuplet-start: 2-digit A and 2-digit N vs 1-digit N + boundary
    feedToks(fsa, V2_WITH_9_VOCAB, ['tuplet-start', '1', '1', '/', '1', '0']);
    expect(fsa.pendingTuplets).toBe(1);
    // 2nd tuplet allowed at maxTupletDepth=2; 1-digit N followed by boundary token
    feedToks(fsa, V2_WITH_9_VOCAB, ['tuplet-start', '3', '/', '2']);
    expect(pickTok(fsa, V2_WITH_9_VOCAB, { eighth: 5 })).toBe('eighth');
    feedToks(fsa, V2_WITH_9_VOCAB, ['eighth', 'C', '4']);
    expect(fsa.tupletDepth?.[0]).toBe(2);
    // Now at depth cap=2: openers blocked, tuplet-stop allowed
    expect(pickTok(fsa, V2_WITH_9_VOCAB, { 'tup-open': 100, 'tuplet-start': 99, 'tuplet-start-3-2': 98, 'tuplet-stop': 5 })).toBe('tuplet-stop');
    feedToks(fsa, V2_WITH_9_VOCAB, ['tuplet-stop', 'tuplet-stop']);
    expect(fsa.tupletDepth?.[0]).toBe(0);

    // 3. tup-open with identity ban active (maxTupletDepth=2 and '9' in vocab)
    feedToks(fsa, V2_WITH_9_VOCAB, ['tup-open', '3']);
    expect(pickTok(fsa, V2_WITH_9_VOCAB, { '3': 100, '2': 5 })).toBe('2');
    feedToks(fsa, V2_WITH_9_VOCAB, ['2', 'quarter', 'D', '4']);
    // <staff> blocked while tuplet open
    expect(pickTok(fsa, V2_WITH_9_VOCAB, { '<staff>': 100, 'tup-close': 5 })).toBe('tup-close');
    feedToks(fsa, V2_WITH_9_VOCAB, ['tup-close']);
    expect(fsa.tupletDepth?.[0]).toBe(0);

    // 4. multi-rest up to 3 digits then bar close
    feedToks(fsa, V2_WITH_9_VOCAB, ['multi-rest', '1', '2', '3']);
    expect(pickTok(fsa, V2_WITH_9_VOCAB, { '4': 100, quarter: 99, bar: 5 })).toBe('bar');
    feedToks(fsa, V2_WITH_9_VOCAB, ['bar']);

    // 5. Legacy tuplet-start-3-2 cleared on bar close
    feedToks(fsa, V2_WITH_9_VOCAB, ['tuplet-start-3-2']);
    expect(fsa.pendingTuplets).toBe(1);
    feedToks(fsa, V2_WITH_9_VOCAB, ['bar']);
    expect(fsa.pendingTuplets).toBe(0);

    // 6. Clone preserves independent compState & tupletDepth
    feedToks(fsa, V2_WITH_9_VOCAB, ['tuplet-start', '5', '/']);
    const clone = fsa.clone();
    feedToks(clone, V2_WITH_9_VOCAB, ['4', 'eighth', 'E', '4']);
    expect(clone.tupletDepth[0]).toBe(1);
    expect(fsa.tupletDepth?.[0]).toBe(0);
    expect(fsa.compState).toBe(4); // COMP_TUPLET_N

    // 7. Fallback when all logits are -Infinity or vocabSize smaller than this.vocabSize
    const negInfLogits = new Float32Array(V2_WITH_9_VOCAB.length).fill(-Infinity);
    const fbIdx = fsa.selectNextToken(negInfLogits, 10);
    expect(fbIdx).toBeGreaterThanOrEqual(0);

    // 8. Default compState fallback safety if compState corrupted
    fsa.reset();
    fsa.mode = 8; // FSA_COMP
    fsa.compState = 99;
    expect(fsa._getNarrowLut()).toBeNull();
    expect(fsa.getAllowedMask()).toBeGreaterThan(0);
    fsa.step(t2i['bar']);
    expect(fsa.compState).toBe(0);

    // Also cover unknown mode fallback in getAllowedMask
    fsa.mode = 99;
    expect(fsa.getAllowedMask()).toBeGreaterThan(0);
    fsa.step(t2i['bar']);
    expect(fsa.mode).toBe(99);
  });
});

// ---------------------------------------------------------------------------
// 2. BekernFullSyntaxFsa
// ---------------------------------------------------------------------------

describe('BekernFullSyntaxFsa', () => {
  it('enforces Layer 0-3 syntax, text spans, tuplets (atomic & legacy), clone, reset, and fallbacks', () => {
    const fsa = new BekernFullSyntaxFsa(FULL_VOCAB);
    const t2i = makeTokenMap(FULL_VOCAB);

    // Out-of-bounds and special tokens ignored
    fsa.step(-1);
    fsa.step(FULL_VOCAB.length + 5);
    feedToks(fsa, FULL_VOCAB, ['<pad>', '<bos>', '<prev_state>', '</prev_state>']);
    expect(fsa.mode).toBe(0);

    // Boundary forbids specials, </text_span>, Layer-3 body tokens, bare steps
    expect(
      pickTok(fsa, FULL_VOCAB, {
        '<pad>': 100,
        '<bos>': 99,
        '</text_span>': 98,
        '@0': 97,
        'lyr-beg': 96,
        'v=1': 95,
        C: 94,
        '<schema:full>': 5,
      }),
    ).toBe('<schema:full>');
    feedToks(fsa, FULL_VOCAB, ['<schema:full>', 'stem-up']);

    // Note prefix -> dur or unpitched; unpitched -> dur -> step -> oct
    feedToks(fsa, FULL_VOCAB, ['<chord>']);
    expect(pickTok(fsa, FULL_VOCAB, { C: 100, bar: 99, unpitched: 5 })).toBe('unpitched');
    feedToks(fsa, FULL_VOCAB, ['unpitched']);
    expect(pickTok(fsa, FULL_VOCAB, { C: 100, quarter: 4 })).toBe('quarter');
    feedToks(fsa, FULL_VOCAB, ['quarter']);
    expect(pickTok(fsa, FULL_VOCAB, { '4': 100, C: 4 })).toBe('C');
    feedToks(fsa, FULL_VOCAB, ['C']);
    expect(pickTok(fsa, FULL_VOCAB, { C: 100, '4': 4 })).toBe('4');
    feedToks(fsa, FULL_VOCAB, ['4']);
    expect(fsa.sysNoteCount).toBe(1);

    // Grace-slash -> dur -> step -> oct
    feedToks(fsa, FULL_VOCAB, ['grace-slash', '16th', 'D', '4']);
    // Rest -> dur -> boundary
    feedToks(fsa, FULL_VOCAB, ['rest', 'quarter']);

    // Tuplets:
    // (a) atomic 12 : 11
    feedToks(fsa, FULL_VOCAB, ['tup-open']);
    expect(pickTok(fsa, FULL_VOCAB, { '0': 100, quarter: 99, '12': 5 })).toBe('12');
    feedToks(fsa, FULL_VOCAB, ['12']);
    expect(pickTok(fsa, FULL_VOCAB, { quarter: 100, ':': 5 })).toBe(':');
    feedToks(fsa, FULL_VOCAB, [':']);
    feedToks(fsa, FULL_VOCAB, ['11']);
    expect(fsa.mode).toBe(0);

    // (b) 2-digit A composed from '1' + '2' -> ':' -> '1' + '1' (BF_NEED_TUP_N_MORE with '1')
    feedToks(fsa, FULL_VOCAB, ['tup-open', '1', '2', ':', '1', '1']);
    expect(fsa.mode).toBe(0);

    // (c) '2' + '4' -> legacy N '2' + boundary re-dispatch (BF_NEED_TUP_N_MORE with '2' + non-digit)
    feedToks(fsa, FULL_VOCAB, ['tup-open', '2', '4', '2']);
    expect(pickTok(fsa, FULL_VOCAB, { quarter: 5, '0': 2 })).toBe('quarter');
    feedToks(fsa, FULL_VOCAB, ['quarter', 'E', '4']);

    // (d) '1' + '3' is a 2-digit A (13), so FSA enters BF_NEED_TUP_SEP_OR_N (8);
    //     '2' + '5' (>24) exits to BF_BOUNDARY (0).
    feedToks(fsa, FULL_VOCAB, ['tup-open', '1', '3']);
    expect(fsa.mode).toBe(8);
    feedToks(fsa, FULL_VOCAB, ['bar']);
    feedToks(fsa, FULL_VOCAB, ['tup-open', '2', '5']);
    expect(fsa.mode).toBe(0);

    // (e) Atomic '3' + legacy N '4' exits to BF_BOUNDARY (0); '3' + '2' enters BF_NEED_TUP_N_MORE (10)
    feedToks(fsa, FULL_VOCAB, ['tup-open', '3', '2']);
    expect(fsa.mode).toBe(10);
    feedToks(fsa, FULL_VOCAB, ['quarter', 'F', '4']);
    expect(fsa.mode).toBe(0);
    feedToks(fsa, FULL_VOCAB, ['tup-open', '3', '4']);
    expect(fsa.mode).toBe(0);

    // (f) Non-digit recovery in tup states
    feedToks(fsa, FULL_VOCAB, ['tup-open', 'quarter', 'tup-open', '1', 'bar', 'tup-open', '3', 'bar']);
    expect(fsa.mode).toBe(0);

    // Non-matching recovery in note states
    feedToks(fsa, FULL_VOCAB, ['chord', 'bar', 'unpitched', 'bar', 'quarter', 'bar']);
    expect(fsa.mode).toBe(0);

    // Text span open -> body -> close -> clone independence
    feedToks(fsa, FULL_VOCAB, ['<harm>']);
    const cloned = fsa.clone();
    feedToks(cloned, FULL_VOCAB, ['</text_span>']);
    expect(cloned.inTextSpan).toBe(false);
    expect(fsa.inTextSpan).toBe(true);
    feedToks(fsa, FULL_VOCAB, ['</text_span>']);

    // <sys> resets state
    feedToks(fsa, FULL_VOCAB, ['<sys>']);
    expect(fsa.sysNoteCount).toBe(0);

    // All -Infinity logits fallback
    const negInf = new Float32Array(FULL_VOCAB.length).fill(-Infinity);
    expect((fsa as unknown as FsaLike).selectNextToken(negInf, FULL_VOCAB.length, 0)).toBeGreaterThanOrEqual(0);
    // Corrupt mode default fallback
    fsa.mode = 99;
    fsa.step(t2i['bar']);
    expect(fsa.mode).toBe(0);
  });

  it('forces </text_span> inside <sys_lyr> on n-gram repeat, onset cap, and max span length 128', () => {
    const fsa = new BekernFullSyntaxFsa(FULL_VOCAB);
    const t2i = makeTokenMap(FULL_VOCAB);

    // 1. 3x 3-gram repeat
    feedToks(fsa, FULL_VOCAB, [
      '<sys_lyr>',
      '@0', 'v=1', 'lyr-beg', 'lyr-end',
      '@1', 'v=1', 'lyr-beg', 'lyr-end',
      '@2', 'v=1', 'lyr-beg', 'lyr-end',
    ]);
    expect(pickTok(fsa, FULL_VOCAB, { 'lyr-beg': 100, '</text_span>': -5 })).toBe('</text_span>');

    // 2. @40 onset cap
    fsa.reset();
    feedToks(fsa, FULL_VOCAB, ['<sys_lyr>', '@40']);
    expect(pickTok(fsa, FULL_VOCAB, { 'lyr-beg': 100, '</text_span>': -5 })).toBe('</text_span>');

    // 3. sysLyrOnsetCount >= 40
    fsa.reset();
    feedToks(fsa, FULL_VOCAB, ['<sys_lyr>']);
    for (let i = 0; i < 40; i++) {
      fsa.step(t2i['lyr-single']);
    }
    expect(pickTok(fsa, FULL_VOCAB, { 'lyr-beg': 100, '</text_span>': -5 })).toBe('</text_span>');

    // 4. BF_MAX_LAYER3_SPAN_TOKENS = 128 in non-<sys_lyr> span
    fsa.reset();
    feedToks(fsa, FULL_VOCAB, ['<dir>']);
    for (let i = 0; i < 128; i++) {
      fsa.step(t2i['@0']);
    }
    expect(pickTok(fsa, FULL_VOCAB, { '@1': 100, '</text_span>': -5 })).toBe('</text_span>');
  });
});

// ---------------------------------------------------------------------------
// 3. sanitizeBekernForMscz
// ---------------------------------------------------------------------------

describe('sanitizeBekernForMscz', () => {
  it('handles empty/null inputs and preserves valid v1/v2 multi-system scores', () => {
    expect(sanitizeBekernForMscz('')).toBe('');
    expect(sanitizeBekernForMscz(null as unknown as string)).toBe('');
    expect(sanitizeBekernForMscz('   ')).toBe('');

    const valid =
      'clef-G-2 key+1 time-4-4 bar-repeat-left dyn-f stacc quarter G 4 a1 dot fermata ' +
      'chord quarter B 4 rest quarter dot stacc bar-rest bar <sys> ' +
      'clef-G-2 time 7 / 8 tuplet-start 3 / 2 eighth C 4 eighth D 4 eighth E 4 tuplet-stop bar multi-rest 1 6 bar-light-heavy';
    expect(sanitizeBekernForMscz(valid)).toBe(valid);
  });

  it('drops stray tokens, dangling prefixes, duplicate voices, unmatched tuplets, and merges <page>/<sys>', () => {
    const dirty =
      '<pad> <bos> clef-G-2 key+0 time 3 bar voice-1 voice-1 quarter F quarter G 4 ' +
      'chord rest bar tuplet-start 3 bar tuplet-stop <staff> tup-open 3 2 <staff> ' +
      'quarter C 4 tup-close multi-rest bar <page> <pad> <sys> clef-F-4 whole C 3 <eos>';
    const cleaned = sanitizeBekernForMscz(dirty);
    expect(cleaned).not.toContain('<pad>');
    expect(cleaned).not.toContain('<bos>');
    expect(cleaned).not.toContain('<eos>');
    expect(cleaned).not.toContain('voice-1 voice-1');
    expect(cleaned).not.toContain('tuplet-stop');
    // <staff> before tup-open is kept, <staff> inside open tup-open is dropped
    expect(cleaned).toContain('<staff> tup-open 3 2 quarter C 4 tup-close');
    expect(cleaned).not.toContain('tup-open 3 2 <staff>');
    // <page> takes precedence over subsequent <sys> when system is empty
    expect(cleaned).toContain('<page> clef-F-4');

    // Leading <sys> before first valid system, trailing dangling chord/grace/rest
    const trailing = '<sys> <pad> <sys> clef-G-2 quarter C 4 chord quarter D';
    expect(sanitizeBekernForMscz(trailing)).toBe('clef-G-2 quarter C 4');

    // Valid tup-open 3 / 2 form + voice-2 strips invalid chord prefix while keeping note
    const tupSlash = 'clef-G-2 tup-open 3 / 2 voice-2 chord quarter C 4 quarter D 4 tup-close bar';
    expect(sanitizeBekernForMscz(tupSlash)).toBe('clef-G-2 tup-open 3 / 2 voice-2 quarter C 4 quarter D 4 tup-close bar');
  });

  it('sanitizes bekernFull streams: <prev_state>, text spans, dangling prefixes, tup-open, <multirest>, and Lyrics-Free <sys_lyr>', () => {
    const raw =
      '<bos> <prev_state> clef-G-2 key+0 </prev_state> <schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 ' +
      '</text_span> <dir> Allegretto <tempo> @120 <sys> ' +
      'voice-1 tup-open 12 : 11 eighth C 4 tup-close tup-open 12 4 quarter D 4 tup-close ' +
      'tup-open 3 2 eighth E 4 eighth F 4 tup-close tup-close ' +
      'tup-open 3 : 0 tup-open 3 bar <multirest> 1 6 <multirest> 12 ' +
      'tuplet-start-3-2 eighth G 4 tuplet-stop ' +
      '<sys_lyr> v=1 @0 hello world lyr-beg </text_span> ' +
      'chord <staff> grace rest <tempo> @88';
    const out = sanitizeBekernForMscz(raw, { bekernFull: true });

    expect(out).not.toContain('<prev_state>');
    expect(out).not.toContain('<bos>');
    expect(out).toContain('<dir> Allegretto </text_span> <tempo> @120 </text_span> <sys>');
    expect(out).toContain('tup-open-12:11');
    // Atomic 12 must NOT concatenate with adjacent octave '4' into 124
    expect(out).not.toContain('124');
    expect(out).toContain('tup-open 3 2 eighth E 4 eighth F 4 tup-close');
    expect(out).not.toContain('tup-close tup-close');
    expect(out).not.toContain('3 : 0');
    expect(out).toContain('<multirest> multirest-16 <multirest> multirest-12');
    expect(out).toContain('tuplet-start-3-2 eighth G 4 tuplet-stop');
    // Lyrics-Free <sys_lyr> drops lyric words "hello world", retains v=1 @0 lyr-beg
    expect(out).toContain('<sys_lyr> v=1 @0 lyr-beg </text_span>');
    expect(out).not.toContain('hello');
    // Dangling chord before <staff> stripped, trailing dangling prefixes stripped, trailing <tempo> closed
    expect(out).not.toContain('chord <staff>');
    expect(out.endsWith('<tempo> @88 </text_span>')).toBe(true);

    // Also test trailing dangling prefix at EOF without trailing text span
    expect(sanitizeBekernForMscz('<schema:full> quarter C 4 rest', { bekernFull: true })).toBe('<schema:full> quarter C 4');
    // Also test text span auto-closed right before <page>
    expect(sanitizeBekernForMscz('<dir> Dolce <page> quarter C 4', { bekernFull: true })).toBe(
      '<dir> Dolce </text_span> <page> quarter C 4',
    );
  });
});

// ---------------------------------------------------------------------------
// 4. extractPageTailState & applyCrossPageHeaderCarryover
// ---------------------------------------------------------------------------

describe('extractPageTailState & applyCrossPageHeaderCarryover', () => {
  it('returns [] for empty or metadata-only pages and extracts single/multi-staff tail states', () => {
    expect(extractPageTailState('')).toEqual([]);
    expect(extractPageTailState(null as unknown as string)).toEqual([]);
    expect(extractPageTailState('<prev_state> clef-G-2 </prev_state> <pad>')).toEqual([]);
    expect(extractPageTailState('<schema:full> <score_meta> Title </score_meta> <bos>')).toEqual([
      '<score_meta>',
      'Title',
      '</score_meta>',
    ]);

    // Single staff with ties, tie-stop, slur, hairpin, repeat, partial_bar, and ignored text span
    const page =
      'clef-G-2 key+1 time-4-4 bar-repeat-left hairpin-cresc-start slur-start ' +
      'quarter C 4 a1 tie-start quarter D 4 tie-start quarter C 4 tie-stop ' +
      'hairpin-dim-start hairpin-stop slur-stop <dir> espressivo </text_span>';
    expect(extractPageTailState(page)).toEqual([
      'clef-G-2',
      'key+1',
      'time-4-4',
      'tie-start',
      'D',
      '4',
      'bar-repeat-left',
      '<partial_bar>',
    ]);
  });

  it('infers staff counts across multi-system pages and measure-local <staff> layouts', () => {
    // 1. inferStaffCount via periodic distinct clefs (p=2)
    const grandTwoStaves =
      'clef-G-2 key+0 time-3-4 whole C 4 bar <sys> ' +
      'clef-F-4 key+0 time-3-4 whole G 2 bar <sys> ' +
      'clef-G-2 whole D 4 bar <sys> ' +
      'clef-F-4 whole A 2 bar';
    expect(extractPageTailState(grandTwoStaves)).toEqual([
      'clef-G-2', 'key+0', 'time-3-4', '<staff>', 'clef-F-4', 'key+0', 'time-3-4',
    ]);

    // 2. inferStaffCount fallback m when clefs are distinct and non-periodic
    const irregular = 'clef-G-2 whole C 4 bar <sys> clef-C-3 whole C 4 bar <sys> clef-F-4 whole C 3 bar';
    expect(extractPageTailState(irregular)).toEqual([
      'clef-G-2', '<staff>', 'clef-C-3', '<staff>', 'clef-F-4',
    ]);

    // 3. Measure-local <staff> with <schema:full>, <score_meta>, <part_name>, <group>, <transpose>, dual meter
    const fullLocal =
      '<schema:full> <score_meta> Symphony </score_meta> ' +
      '<group> brace <part> <part_name> Flute </text_span> <staff-def> lines-5 clef-G-2 key-1 time-3-4 time-2-4 <transpose> diat-0 chrom-0 ' +
      '<staff-def> lines-5 clef-F-4 key-1 time-3-4 ' +
      'quarter C 4 <staff> quarter C 3 bar';
    const tail = extractPageTailState(fullLocal);
    expect(tail).toEqual([
      '<score_meta>', 'Symphony', '</score_meta>',
      'clef-G-2', 'key-1', 'time-2-4', 'time-3-4',
      '<staff>',
      'clef-F-4', 'key-1', 'time-3-4',
    ]);
  });

  it('carries over headers, <score_meta>, dual-meter altParity, and full-schema blocks across pages', () => {
    expect(applyCrossPageHeaderCarryover('', ['clef-G-2'])).toBe('');
    expect(applyCrossPageHeaderCarryover('quarter C 4 bar', [])).toBe('quarter C 4 bar');

    // <schema:full> with prevScoreMeta only and empty body
    expect(
      applyCrossPageHeaderCarryover('<schema:full> <sys>', ['<score_meta>', 'Work', '</score_meta>']),
    ).toBe('<schema:full> <score_meta> Work </score_meta> <sys>');

    // <schema:full> page already having its own <score_meta>, plus structural header carryover + altParity
    const p1Tail = [
      '<score_meta>', 'Work', '</score_meta>',
      'clef-G-2', 'key-1', 'time-3-4', 'time-2-4',
      '<staff>',
      'clef-F-4', 'key-1', 'time-4-4',
    ];
    const p2Full =
      '<schema:full> <sys> <group> brace <part> <part_name> P1 </text_span> <staff-def> lines-5 clef-G-2 ' +
      '<staff-def> clef-F-4 ' +
      'quarter C 4 <staff> whole C 3 bar <sys> ' +
      'clef-F-4 whole C 3 bar <sys> ' +
      'clef-G-2 whole D 4 bar';
    const carriedFull = applyCrossPageHeaderCarryover(p2Full, p1Tail);
    expect(carriedFull).toContain('<schema:full> <score_meta> Work </score_meta> <sys>');
    expect(carriedFull).toContain('clef-G-2 key-1 time-3-4 time-2-4');
    expect(carriedFull).toContain('clef-F-4 key-1 time-4-4');
    // Odd barCount in system 1 toggles altParity for staff 0 on idx=2!
    expect(carriedFull).toContain('<sys> clef-G-2 key-1 time-2-4 time-3-4 whole D 4 bar');

    // Page 2 system already having complete header stays intact while updating running state
    const p2FullHdr = 'clef-C-3 key+2 time-6-8 quarter C 4 bar <sys> quarter D 4 bar';
    expect(applyCrossPageHeaderCarryover(p2FullHdr, 'clef-G-2 key+0 time-4-4')).toBe(
      'clef-C-3 key+2 time-6-8 quarter C 4 bar <sys> clef-C-3 key+2 time-6-8 quarter D 4 bar',
    );
  });
});

// ---------------------------------------------------------------------------
// 5. shouldTriggerPageRescue & applyBlankIlmsPenalty
// ---------------------------------------------------------------------------

describe('shouldTriggerPageRescue & applyBlankIlmsPenalty', () => {
  it('evaluates under-emission and dewarp retry thresholds accurately', () => {
    expect(triggerRescue()).toEqual({ retryNoDewarp: false, escalateStripFallback: false });
    expect(triggerRescue({ emittedSystems: 0, expectedSysCount: NaN, usedDewarp: true })).toEqual({
      retryNoDewarp: false,
      escalateStripFallback: false,
    });
    expect(triggerRescue({ emittedSystems: 0, expectedSysCount: 1.4, usedDewarp: true })).toEqual({
      retryNoDewarp: false,
      escalateStripFallback: false,
    });
    expect(triggerRescue({ emittedSystems: 2, expectedSysCount: 2.0, usedDewarp: true })).toEqual({
      retryNoDewarp: false,
      escalateStripFallback: false,
    });
    expect(triggerRescue({ emittedSystems: 1, expectedSysCount: 2.0, usedDewarp: false })).toEqual({
      retryNoDewarp: false,
      escalateStripFallback: true,
    });
    expect(triggerRescue({ emittedSystems: 1, expectedSysCount: 1.6, usedDewarp: true })).toEqual({
      retryNoDewarp: true,
      escalateStripFallback: true,
    });
  });

  it('applies Blank-ILMS penalty only when alpha > 0 and top softmax probability >= confThr', () => {
    const img = new Float32Array([10, 0, 0]);
    const blank = new Float32Array([4, 1, NaN]);

    expect(applyBlankIlmsPenalty(null as unknown as Float32Array, blank, { alpha: 0.5 })).toBeNull();
    expect(applyBlankIlmsPenalty(img, null as unknown as Float32Array, { alpha: 0.5 })).toBe(img);
    expect(applyBlankIlmsPenalty(img, blank, { alpha: 0 })).toBe(img);

    // Non-finite img logits -> untouched
    const nanImg = new Float32Array([NaN, -Infinity]);
    expect(applyBlankIlmsPenalty(nanImg, new Float32Array([1, 1]), { alpha: 0.5 })).toBe(nanImg);

    // Low confidence (< 0.85) -> returns original reference untouched
    const lowConf = new Float32Array([1.0, 0.9, 0.8]);
    expect(applyBlankIlmsPenalty(lowConf, blank, { alpha: 0.5, confThr: 0.85 })).toBe(lowConf);

    // High confidence (>= 0.85) -> subtracts alpha * blank where finite
    const out = applyBlankIlmsPenalty(img, blank, { alpha: 0.5, confThr: 0.85 }) as Float32Array;
    expect(out).not.toBe(img);
    expect(out[0]).toBeCloseTo(8.0);
    expect(out[1]).toBeCloseTo(-0.5);
    expect(out[2]).toBe(0); // NaN in blank preserves img[2]
  });
});

// ---------------------------------------------------------------------------
// 6. prefillPrevStateKv
// ---------------------------------------------------------------------------

describe('prefillPrevStateKv', () => {
  it('no-ops cleanly when ids/tokens absent or <prev_state> missing from vocab', async () => {
    const ort = createMockOrt();
    const pastK = [new ort.Tensor('float32', new Float32Array(0), [1, 4, 0, 8])];
    const pastV = [new ort.Tensor('float32', new Float32Array(0), [1, 4, 0, 8])];
    const run = vi.fn();

    const r1 = await prefillKv({
      ort,
      decoderSession: { run },
      encOutputs: {},
      pastK,
      pastV,
      nLayers: 1,
      prevStateIds: [],
      tokenToId: { '<prev_state>': 1 },
      useMtp: true,
    });
    expect(r1.prefilledLen).toBe(0);
    expect(run).not.toHaveBeenCalled();

    const r2 = await prefillKv({
      ort,
      decoderSession: { run },
      encOutputs: {},
      pastK,
      pastV,
      nLayers: 1,
      prevStateIds: [1, 2],
      tokenToId: { 'clef-G-2': 2 },
      useMtp: true,
    });
    expect(r2.prefilledLen).toBe(0);
    expect(run).not.toHaveBeenCalled();
  });

  it('resolves prevStateTokens stripping <score_meta>, runs 1-shot MTP prefill, and disposes old tensors', async () => {
    const ort = createMockOrt();
    const oldK = [new ort.Tensor('float32', new Float32Array(0), [1, 4, 0, 8])];
    const oldV = [new ort.Tensor('float32', new Float32Array(0), [1, 4, 0, 8])];
    const crossK = new ort.Tensor('float32', new Float32Array(0), [1, 4, 2, 8]);
    const crossV = new ort.Tensor('float32', new Float32Array(0), [1, 4, 2, 8]);
    const createdOuts: MockTensor[] = [];

    const decoderSession = {
      run: vi.fn(async (feeds: Record<string, MockTensor>) => {
        const len = feeds.token_ids.dims[1];
        const logits = new ort.Tensor('float32', new Float32Array(0), [1, len, 10]);
        const mtp0 = new ort.Tensor('float32', new Float32Array(0), [1, len, 10]);
        const pk = new ort.Tensor('float32', new Float32Array(0), [1, 4, len, 8]);
        const pv = new ort.Tensor('float32', new Float32Array(0), [1, 4, len, 8]);
        createdOuts.push(logits, mtp0);
        return { logits, mtp_logits_0: mtp0, present_k_0: pk, present_v_0: pv };
      }),
    };

    const res = await prefillKv({
      ort,
      decoderSession,
      encOutputs: { cross_k_0: crossK, cross_v_0: crossV },
      pastK: oldK,
      pastV: oldV,
      nLayers: 1,
      prevStateIds: null,
      prevStateTokens: ['<prev_state>', '<score_meta>', 'Title', '</score_meta>', 'clef-G-2', 'UNKNOWN', '</prev_state>'],
      tokenToId: { '<prev_state>': 10, 'clef-G-2': 11, '</prev_state>': 12 },
      useMtp: true,
    });

    expect(res.prefilledLen).toBe(3);
    expect(decoderSession.run).toHaveBeenCalledTimes(1);
    expect(oldK[0].disposed).toBe(true);
    expect(oldV[0].disposed).toBe(true);
    expect(createdOuts.every((t) => t.disposed)).toBe(true);
    expect(res.pastK[0].dims[2]).toBe(3);
  });

  it('steps sequentially when useMtp=false and cleans up intermediate KV tensors on failure', async () => {
    const ort = createMockOrt();
    const oldK = [new ort.Tensor('float32', new Float32Array(0), [1, 4, 0, 8])];
    const oldV = [new ort.Tensor('float32', new Float32Array(0), [1, 4, 0, 8])];
    const crossK = new ort.Tensor('float32', new Float32Array(0), [1, 4, 2, 8]);
    const crossV = new ort.Tensor('float32', new Float32Array(0), [1, 4, 2, 8]);

    // Success path
    const okSession = {
      run: vi.fn(async (feeds: Record<string, MockTensor>) => {
        const pos = Number((feeds.step_pos.data as BigInt64Array)[0]);
        return {
          logits: new ort.Tensor('float32', new Float32Array(0), [1, 1, 10]),
          present_k_0: new ort.Tensor('float32', new Float32Array(0), [1, 4, pos + 1, 8]),
          present_v_0: new ort.Tensor('float32', new Float32Array(0), [1, 4, pos + 1, 8]),
        };
      }),
    };
    const okRes = await prefillKv({
      ort,
      decoderSession: okSession,
      encOutputs: { cross_k_0: crossK, cross_v_0: crossV },
      pastK: oldK,
      pastV: oldV,
      nLayers: 1,
      prevStateIds: [10, 11],
      tokenToId: { '<prev_state>': 10 },
      useMtp: false,
    });
    expect(okRes.prefilledLen).toBe(2);
    expect(okSession.run).toHaveBeenCalledTimes(2);
    expect(okRes.pastK[0].dims[2]).toBe(2);

    // Failure on step 2 disposes intermediate step-1 KV tensors
    const step1K = new ort.Tensor('float32', new Float32Array(0), [1, 4, 1, 8]);
    const step1V = new ort.Tensor('float32', new Float32Array(0), [1, 4, 1, 8]);
    const initK = [new ort.Tensor('float32', new Float32Array(0), [1, 4, 0, 8])];
    const initV = [new ort.Tensor('float32', new Float32Array(0), [1, 4, 0, 8])];
    let calls = 0;
    const failSession = {
      run: vi.fn(async () => {
        calls += 1;
        if (calls === 2) throw new Error('WASM OOM during prefill');
        return {
          logits: new ort.Tensor('float32', new Float32Array(0), [1, 1, 10]),
          present_k_0: step1K,
          present_v_0: step1V,
        };
      }),
    };
    await expect(
      prefillKv({
        ort,
        decoderSession: failSession,
        encOutputs: { cross_k_0: crossK, cross_v_0: crossV },
        pastK: initK,
        pastV: initV,
        nLayers: 1,
        prevStateIds: [10, 11],
        tokenToId: { '<prev_state>': 10 },
        useMtp: false,
      }),
    ).rejects.toThrow('WASM OOM during prefill');
    expect(step1K.disposed).toBe(true);
    expect(step1V.disposed).toBe(true);
    // initK/initV were already disposed after step 1 succeeded
    expect(initK[0].disposed).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// 7. compileBekernWithFallback
// ---------------------------------------------------------------------------

describe('compileBekernWithFallback', () => {
  it('succeeds directly with custom toMsczAndMusicXml or split toMscz/toMusicXml', () => {
    const res1 = compileWithFallback('clef-G-2 quarter C 4 bar', 'Direct', {
      toMsczAndMusicXml: (txt: string, title: string) => ({
        msczBytes: new Uint8Array([0x50, 0x4b, 0x03, 0x04]),
        musicXml: `<score-partwise>${title}:${txt}</score-partwise>`,
      }),
    });
    expect(res1.usedFallback).toBe(false);
    expect(res1.droppedMeasures).toBe(0);
    expect(res1.musicXml).toContain('Direct:clef-G-2 quarter C 4 bar');

    const res2 = compileWithFallback('clef-G-2 quarter C 4 bar', 'Split', {
      toMscz: () => new Uint8Array([1, 2, 3]),
      toMusicXml: (txt: string) => `<xml>${txt}</xml>`,
    });
    expect(res2.usedFallback).toBe(false);
    expect(res2.msczBytes).toEqual(new Uint8Array([1, 2, 3]));
    expect(res2.musicXml).toBe('<xml>clef-G-2 quarter C 4 bar</xml>');
  });

  it('recovers measure-by-measure preserving <schema:full>, <score_meta>, <page>, and compositional headers', () => {
    const warnings: string[] = [];
    const score =
      '<schema:full> <score_meta> Sonata </score_meta> ' +
      '<part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+0 time 5 / 4 <transpose> diat-0 chrom-0 trans-0 ' +
      'quarter C 4 bar BAD1 bar <page> ' +
      'clef-G-2 key+0 time-4-4 BAD2 bar <sys> ' +
      'clef-G-2 key+0 time-4-4 quarter D 4 bar';

    let calls = 0;
    const res = compileWithFallback(score, 'Fallback', {
      bekernFull: true,
      toMscz: (_txt: string) => {
        calls += 1;
        if (calls === 1) throw new Error('strict compile failed');
        return new Uint8Array([0x50, 0x4b]);
      },
      toMusicXml: (txt: string) => `<xml>${txt}</xml>`,
      validateSyntax: (probe: string) => {
        if (probe.includes('BAD2')) throw new Error('validator exception');
        return !probe.includes('BAD1');
      },
      onWarn: (m: string) => warnings.push(m),
    });

    expect(res.usedFallback).toBe(true);
    expect(res.droppedMeasures).toBe(2);
    expect(res.bekern).toContain('<schema:full> <score_meta> Sonata </score_meta>');
    expect(res.bekern).toContain('<page>');
    expect(res.bekern).not.toContain('BAD1');
    expect(res.bekern).not.toContain('BAD2');
    expect(warnings.length).toBe(2);
  });

  it('uses default toMscz probe when validateSyntax omitted and rethrows firstErr if nothing survives', () => {
    // Default validateSyntax using toMscz probe when custom split provided (valid bekern tokens so sanitizer keeps them)
    const res = compileWithFallback('clef-G-2 quarter C 4 bar quarter F 4 bar', 'Probe', {
      toMscz: (txt: string) => {
        if (txt.includes('quarter F 4')) throw new Error('bad measure');
        return new Uint8Array([0x50, 0x4b]);
      },
      toMusicXml: (txt: string) => `<xml>${txt}</xml>`,
    });
    expect(res.usedFallback).toBe(true);
    expect(res.droppedMeasures).toBe(1);
    expect(res.bekern).toBe('clef-G-2 quarter C 4 bar');

    // Empty bodyRecovered -> rethrows firstErr
    expect(() =>
      compileWithFallback('quarter F 4 bar', 'FailAll', {
        toMscz: () => {
          throw new Error('primary boom');
        },
        toMusicXml: () => '',
        validateSyntax: () => false,
      }),
    ).toThrow('primary boom');
  });
});

// ---------------------------------------------------------------------------
// 8. draftMtpTokens & verifyMtpBatch
// ---------------------------------------------------------------------------

describe('draftMtpTokens & verifyMtpBatch', () => {
  it('drafts FSA-valid tokens without mutating parent FSA and verifies all-match, partial, EOS, and maxRemaining', () => {
    const fsa = new BekernFsa(V1_V2_VOCAB);
    feedToks(fsa, V1_V2_VOCAB, ['clef-G-2', 'key+0', 'time-4-4', 'quarter']);
    const t2i = makeTokenMap(V1_V2_VOCAB);
    const eosId = t2i['<eos>'];
    const V = V1_V2_VOCAB.length;

    const drafts = draftMtpTokens(
      fsa,
      [
        makeLogits(V1_V2_VOCAB, { '4': 100, C: 5 }),
        makeLogits(V1_V2_VOCAB, { C: 100, '4': 5 }),
        makeLogits(V1_V2_VOCAB, { F: 100, quarter: 5 }),
      ],
      V,
    );
    expect(drafts.map((id) => V1_V2_VOCAB[id])).toEqual(['C', '4', 'quarter']);
    // Original FSA still expects step
    expect(pickTok(fsa, V1_V2_VOCAB, { '4': 100, G: 3 })).toBe('G');

    const concat = (...slices: Float32Array[]) => {
      const out = new Float32Array(slices.length * V);
      slices.forEach((s, idx) => out.set(s, idx * V));
      return out;
    };

    // 4/4 all matched + bonus token
    const fsaAll = fsa.clone();
    const resAll = verifyMtpBatch(
      fsaAll,
      concat(
        makeLogits(V1_V2_VOCAB, { C: 5 }),
        makeLogits(V1_V2_VOCAB, { '4': 5 }),
        makeLogits(V1_V2_VOCAB, { quarter: 5 }),
        makeLogits(V1_V2_VOCAB, { D: 5 }),
      ),
      V,
      drafts,
      eosId,
    );
    expect(resAll.allMatched).toBe(true);
    expect(resAll.hitEos).toBe(false);
    expect(resAll.acceptedCount).toBe(4);
    expect(resAll.acceptedIds.map((i) => V1_V2_VOCAB[i])).toEqual(['C', '4', 'quarter', 'D']);

    // Partial mismatch at j=1
    const fsaPart = fsa.clone();
    const resPart = verifyMtpBatch(
      fsaPart,
      concat(
        makeLogits(V1_V2_VOCAB, { C: 5 }),
        makeLogits(V1_V2_VOCAB, { '5': 5 }),
        makeLogits(V1_V2_VOCAB, { quarter: 5 }),
        makeLogits(V1_V2_VOCAB, { D: 5 }),
      ),
      V,
      drafts,
      eosId,
    );
    expect(resPart.allMatched).toBe(false);
    expect(resPart.acceptedIds.map((i) => V1_V2_VOCAB[i])).toEqual(['C', '5']);

    // Mid-batch EOS sets hitEos=true, allMatched=false
    const fsaEosMid = fsa.clone();
    const resEosMid = verifyMtpBatch(
      fsaEosMid,
      concat(
        makeLogits(V1_V2_VOCAB, { C: 5 }),
        makeLogits(V1_V2_VOCAB, { '4': 5 }),
        makeLogits(V1_V2_VOCAB, { '<eos>': 10 }),
        makeLogits(V1_V2_VOCAB, { D: 5 }),
      ),
      V,
      drafts,
      eosId,
    );
    expect(resEosMid.hitEos).toBe(true);
    expect(resEosMid.allMatched).toBe(false);
    expect(resEosMid.acceptedCount).toBe(3);

    // Final-position EOS (j === K - 1) keeps allMatched=true when FSA is in PITCH_TAIL
    const fsaEosEnd = fsa.clone();
    const tailDrafts = draftMtpTokens(
      fsaEosEnd,
      [
        makeLogits(V1_V2_VOCAB, { C: 5 }),
        makeLogits(V1_V2_VOCAB, { '4': 5 }),
        makeLogits(V1_V2_VOCAB, { stacc: 5 }),
      ],
      V,
    );
    const resEosEnd = verifyMtpBatch(
      fsaEosEnd,
      concat(
        makeLogits(V1_V2_VOCAB, { C: 5 }),
        makeLogits(V1_V2_VOCAB, { '4': 5 }),
        makeLogits(V1_V2_VOCAB, { stacc: 5 }),
        makeLogits(V1_V2_VOCAB, { '<eos>': 10 }),
      ),
      V,
      tailDrafts,
      eosId,
    );
    expect(resEosEnd.hitEos).toBe(true);
    expect(resEosEnd.allMatched).toBe(true);
    expect(resEosEnd.acceptedCount).toBe(4);

    // maxRemaining cap stops early
    const fsaCap = fsa.clone();
    const resCap = verifyMtpBatch(
      fsaCap,
      concat(
        makeLogits(V1_V2_VOCAB, { C: 5 }),
        makeLogits(V1_V2_VOCAB, { '4': 5 }),
        makeLogits(V1_V2_VOCAB, { quarter: 5 }),
        makeLogits(V1_V2_VOCAB, { D: 5 }),
      ),
      V,
      drafts,
      eosId,
      2,
    );
    expect(resCap.allMatched).toBe(false);
    expect(resCap.acceptedCount).toBe(2);
  });
});

// ---------------------------------------------------------------------------
// 9. resolveManifestTextDecoderFile & hydrateLayer3TextSpans
// ---------------------------------------------------------------------------

describe('resolveManifestTextDecoderFile & hydrateLayer3TextSpans', () => {
  it('resolves text decoder path according to manifest/target precedence', () => {
    expect(resolveTdFile(null)).toBeNull();
    expect(resolveTdFile({ text_decoder_file: '   ' })).toBeNull();
    expect(resolveTdFile({ text_decoder_file: 123 as unknown as string })).toBeNull();

    expect(
      resolveTdFile(
        { text_decoder_file: 'm_td.onnx', model: { text_decoder: 'model_td.onnx' } },
        { entry: { text_decoder_file: '  entry_td.onnx  ' } },
      ),
    ).toBe('entry_td.onnx');
    expect(
      resolveTdFile(
        { text_decoder_file: 'm_td.onnx' },
        { entry: { text_decoder: 'entry_alt.onnx' } },
      ),
    ).toBe('entry_alt.onnx');
    expect(resolveTdFile({ text_decoder: 'top_td.onnx' })).toBe('top_td.onnx');
    expect(resolveTdFile({ model: { text_decoder_file: 'mod_td.onnx' } })).toBe('mod_td.onnx');
    expect(resolveTdFile({ model: { text_decoder: 'mod_alt.onnx' } })).toBe('mod_alt.onnx');
  });

  it('no-ops cleanly when tokens empty, getter missing, no empty spans, or session null', async () => {
    const ort = createMockOrt();
    expect(await hydrateSpans({ tokens: [], ort, getTextDecoderSession: async () => ({}), encOutputs: {}, nLayers: 1, nKvHeads: 2, headDim: 4 })).toEqual({
      tokens: [],
      hydratedSpans: 0,
    });
    expect(
      await hydrateSpans({
        tokens: ['<dir>', 'f', '</text_span>'],
        entropies: [0.1, 0.2, 0.3],
        ort,
        getTextDecoderSession: async () => ({}),
        encOutputs: {},
        nLayers: 1,
        nKvHeads: 2,
        headDim: 4,
      }),
    ).toEqual({
      tokens: ['<dir>', 'f', '</text_span>'],
      hydratedSpans: 0,
      entropies: [0.1, 0.2, 0.3],
    });
    expect(
      await hydrateSpans({
        tokens: ['<dir>', '</text_span>'],
        ort,
        getTextDecoderSession: async () => null,
        encOutputs: {},
        nLayers: 1,
        nKvHeads: 2,
        headDim: 4,
      }),
    ).toEqual({ tokens: ['<dir>', '</text_span>'], hydratedSpans: 0 });
  });

  it('hydrates text spans with music KV prefill, trailing unclosed span, and Lyrics-Free Always-OCR invariant', async () => {
    const ort = createMockOrt();
    const makeTextSess = (bytesByCall: number[][]) => {
      let callIdx = -1;
      let stepIdx = 0;
      return {
        inputNames: ['text_tok_id', 'step_pos', 'past_k_0', 'past_v_0', 'cross_k_0', 'cross_v_0', 'mem_y_norm'],
        run: vi.fn(async (feeds: Record<string, MockTensor>) => {
          const tokId = Number((feeds.text_tok_id.data as BigInt64Array)[0]);
          if (tokId === 256) {
            callIdx += 1;
            stepIdx = 0;
          }
          const script = bytesByCall[callIdx] ?? [257];
          const b = stepIdx < script.length ? script[stepIdx++] : 257;
          const logits = new Float32Array(259).fill(-10);
          logits[b] = 10;
          return {
            text_logits: new ort.Tensor('float32', logits, [1, 1, 259]),
            next_text_emb: new ort.Tensor('float32', new Float32Array(4), [1, 4]),
            present_k_0: new ort.Tensor('float32', new Float32Array(0), [1, 2, 1, 4]),
            present_v_0: new ort.Tensor('float32', new Float32Array(0), [1, 2, 1, 4]),
          };
        }),
      };
    };

    const encOutputs = {
      cross_k_0: new ort.Tensor('float32', new Float32Array(0), [1, 2, 2, 4]),
      cross_v_0: new ort.Tensor('float32', new Float32Array(0), [1, 2, 2, 4]),
      mem_y_norm: new ort.Tensor('float32', new Float32Array(0), [1, 2, 8]),
    };

    const musicPrefillSess = {
      inputNames: ['token_ids', 'step_pos', 'past_k_0', 'past_v_0', 'cross_k_0', 'cross_v_0', 'mem_y_norm'],
      run: vi.fn(async (feeds: Record<string, MockTensor>) => {
        const len = feeds.token_ids.dims[1];
        return {
          logits: new ort.Tensor('float32', new Float32Array(0), [1, len, 10]),
          present_k_0: new ort.Tensor('float32', new Float32Array(0), [1, 2, len, 4]),
          present_v_0: new ort.Tensor('float32', new Float32Array(0), [1, 2, len, 4]),
        };
      }),
    };

    const enc = new TextEncoder();
    // Span 1 (<sys_lyr>): SysLyrStructuralFsm allows structural tokens "v=1 @0 lyr-beg"
    // Span 2 (<dir>, unclosed at EOF): emits "Allegro" -> inserts "Allegro" and closing "</text_span>"
    const textSess = makeTextSess([
      [...enc.encode('v=1 @0 lyr-beg'), 257],
      [...enc.encode('Allegro'), 257],
    ]);

    const res = await hydrateSpans({
      tokens: ['<sys_lyr>', '</text_span>', 'quarter', 'C', '4', '<dir>'],
      tokenIds: [10, 11, 12, 13, 14, 15],
      entropies: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
      bosId: 1,
      ort,
      decoderSession: musicPrefillSess,
      getTextDecoderSession: async () => textSess,
      encOutputs,
      nLayers: 1,
      nKvHeads: 2,
      headDim: 4,
    });

    expect(res.hydratedSpans).toBe(2);
    expect(res.tokens).toEqual([
      '<sys_lyr>', 'v=1', '@0', 'lyr-beg', '</text_span>',
      'quarter', 'C', '4',
      '<dir>', 'Allegro', '</text_span>',
    ]);
    expect(res.entropies).toEqual([0.1, 0, 0, 0, 0.2, 0.3, 0.4, 0.5, 0.6, 0, 0]);
    expect(musicPrefillSess.run).toHaveBeenCalledTimes(2);

    // Lyrics-Free <sys_lyr> when logits favor lyric words ('hello'): SysLyrStructuralFsm blocks them -> EOS only -> hydratedSpans=0
    const lyricOnlySess = makeTextSess([[257]]);
    const lyrOnlyRes = await hydrateSpans({
      tokens: ['<sys_lyr>', '</text_span>'],
      ort,
      getTextDecoderSession: async () => lyricOnlySess,
      encOutputs,
      nLayers: 1,
      nKvHeads: 2,
      headDim: 4,
    });
    expect(lyrOnlyRes.hydratedSpans).toBe(0);
    expect(lyrOnlyRes.tokens).toEqual(['<sys_lyr>', '</text_span>']);

    // Cancellation stops cleanly
    const cancelRes = await hydrateSpans({
      tokens: ['<dir>', '</text_span>'],
      ort,
      getTextDecoderSession: async () => textSess,
      encOutputs,
      nLayers: 1,
      nKvHeads: 2,
      headDim: 4,
      shouldCancel: () => true,
    });
    expect(cancelRes.hydratedSpans).toBe(0);
  });
});

// ---------------------------------------------------------------------------
// 10. detectWebNnNpu, buildOrtExecutionProvider, trimToCleanBoundary, formatOrtError
// ---------------------------------------------------------------------------

describe('detectWebNnNpu & buildOrtExecutionProvider', () => {
  it('detects NPU strictly via navigator.ml.createContext({ deviceType: "npu" })', async () => {
    expect(await detectWebNnNpu(null as unknown as Navigator)).toBe(false);
    expect(await detectWebNnNpu({} as Navigator)).toBe(false);
    expect(await detectWebNnNpu({ ml: { createContext: async () => null } } as unknown as Navigator)).toBe(false);
    expect(
      await detectWebNnNpu({
        ml: {
          createContext: async () => {
            throw new Error('no npu');
          },
        },
      } as unknown as Navigator),
    ).toBe(false);

    const destroy = vi.fn();
    const createContext = vi.fn(async () => ({ destroy }));
    expect(await detectWebNnNpu({ ml: { createContext } } as unknown as Navigator)).toBe(true);
    expect(createContext).toHaveBeenCalledWith({ deviceType: 'npu', powerPreference: 'default' });
    expect(destroy).toHaveBeenCalledTimes(1);

    // destroy throwing or missing still returns true
    expect(
      await detectWebNnNpu({
        ml: {
          createContext: async () => ({
            destroy: () => {
              throw new Error('destroy err');
            },
          }),
        },
      } as unknown as Navigator),
    ).toBe(true);
  });

  it('builds ORT execution provider options for webnn vs passthrough providers', () => {
    expect(buildOrtExecutionProvider('webnn')).toEqual({
      name: 'webnn',
      deviceType: 'npu',
      powerPreference: 'default',
    });
    expect(buildOrtExecutionProvider('webgpu')).toBe('webgpu');
    expect(buildOrtExecutionProvider('wasm')).toBe('wasm');
    const custom = { name: 'webgpu', deviceType: 'gpu' };
    expect(buildOrtExecutionProvider(custom)).toBe(custom);
  });
});

describe('trimToCleanBoundary & formatOrtError', () => {
  it('trims trailing incomplete tokens to last <sys> or closing barline (excluding bar-rest/bar-repeat-left)', () => {
    expect(trimToCleanBoundary([])).toEqual([]);
    expect(trimToCleanBoundary(['quarter', 'C', '4'])).toEqual(['quarter', 'C', '4']);
    expect(trimToCleanBoundary(['quarter', 'C', '4', '<sys>', 'quarter', 'D'])).toEqual(['quarter', 'C', '4']);
    expect(trimToCleanBoundary(['quarter', 'C', '4', 'bar-double', 'bar-rest', 'quarter'])).toEqual([
      'quarter',
      'C',
      '4',
      'bar-double',
    ]);
    expect(trimToCleanBoundary(['quarter', 'C', '4', 'bar-repeat-right', 'bar-repeat-left'])).toEqual([
      'quarter',
      'C',
      '4',
      'bar-repeat-right',
    ]);
    expect(trimToCleanBoundary(['quarter', 'C', '4', 'bar-light-heavy', 'rest'])).toEqual([
      'quarter',
      'C',
      '4',
      'bar-light-heavy',
    ]);
  });

  it('formats numeric pointers, Error instances, strings, WebGPU/OOM messages, and context metadata', () => {
    expect(
      formatOrtError(75852400, { stage: 'encoding', width: 912, height: 1280, step: -1, backend: 'wasm', numThreads: 8 }),
    ).toBe('WASM runtime exception (likely out-of-memory, ptr=75852400) [stage=encoding, image=912x1280, backend=wasm(8T)]');

    expect(
      formatOrtError(new Error('36622584'), { stage: 'decoding', width: 512, height: 512, nMem: 14729, step: 0 }),
    ).toBe('WASM runtime exception (likely out-of-memory, ptr=36622584) [stage=decoding, image=512x512, n_mem=14729, step=0]');

    expect(formatOrtError('WebGPU device lost: out of memory', { stage: 'decoding', backend: 'webgpu' })).toBe(
      'WebGPU device lost: out of memory [stage=decoding, backend=webgpu]',
    );

    expect(formatOrtError(null)).toBe('Unknown error');
    expect(formatOrtError(new Error(''))).toBe('Error');
  });
});

// ---------------------------------------------------------------------------
// 11. Isolated worker.js lenient compiler fallback + self.onmessage router
// ---------------------------------------------------------------------------

describe('worker.js lenient fallback & self.onmessage lifecycle', () => {
  const origSelf = (globalThis as Record<string, unknown>).self;
  const origFetch = globalThis.fetch;
  const origNavDesc = Object.getOwnPropertyDescriptor(globalThis, 'navigator');

  afterEach(() => {
    vi.doUnmock('../../wasm/mscz_wasm.js');
    vi.doUnmock('../../v2_runtime.js');
    vi.doUnmock('../../model_store.js');
    vi.doUnmock('../../two_gear.js');
    vi.doUnmock('../../bar_repair.js');
    vi.doUnmock('../../ocr_engine.js');
    vi.resetModules();
    if (origSelf === undefined) {
      delete (globalThis as Record<string, unknown>).self;
    } else {
      (globalThis as Record<string, unknown>).self = origSelf;
    }
    globalThis.fetch = origFetch;
    if (origNavDesc) {
      Object.defineProperty(globalThis, 'navigator', origNavDesc);
    }
  });

  it('compileBekernWithFallback exercises lenient recovery when default WASM strict fails', async () => {
    vi.resetModules();
    const lenientMock = vi.fn(() => ({
      msczBytes: new Uint8Array([0x50, 0x4b, 0x03, 0x04]),
      musicXml: '<score-partwise/>',
    }));
    vi.doMock('../../wasm/mscz_wasm.js', () => ({
      initMsczWasm: vi.fn(async () => {}),
      bekernToMscz: vi.fn(() => new Uint8Array()),
      bekernToMusicXml: vi.fn(() => ''),
      bekernToMsczAndMusicXml: vi.fn(() => {
        throw new Error('strict failed');
      }),
      bekernToMsczAndMusicXmlLenient: lenientMock,
      musicXmlToMscz: vi.fn(() => new Uint8Array([0x50, 0x4b])),
      validateBekernSyntax: vi.fn(() => true),
    }));

    const mod = await import('../../worker.js');
    const warns: string[] = [];
    const res = (mod.compileBekernWithFallback as (raw: string, title: string, opts?: Record<string, unknown>) => { usedLenient?: boolean; usedFallback: boolean })('clef-G-2 quarter C 4 bar', 'Lenient Test', {
      onWarn: (m: string) => warns.push(m),
    });
    expect(res.usedLenient).toBe(true);
    expect(res.usedFallback).toBe(false);
    expect(lenientMock).toHaveBeenCalledTimes(1);
    expect(warns[0]).toContain('--lenient mode');

    // When lenient also throws, falls through to measure-by-measure fallback
    lenientMock.mockImplementationOnce(() => {
      throw new Error('lenient also failed');
    });
    expect(() => mod.compileBekernWithFallback('clef-G-2 quarter C 4 bar', 'Lenient Fail')).toThrow('strict failed');
  });

  it('dispatches self.onmessage actions, error/unhandledrejection listeners, init, compile, recognize-page, and cancel', async () => {
    vi.resetModules();
    const posted: Array<{ msg: Record<string, unknown>; transfer?: unknown }> = [];
    const listeners: Record<string, (ev: unknown) => void> = {};
    const mockSelf: Record<string, unknown> = {
      location: { href: 'http://localhost:8080/' },
      postMessage: vi.fn((msg: Record<string, unknown>, transfer?: unknown) => {
        posted.push({ msg, transfer });
      }),
      addEventListener: vi.fn((type: string, fn: (ev: unknown) => void) => {
        listeners[type] = fn;
      }),
      __ORT_MODULE_URL__: 'nonexistent://ort.mjs',
    };
    (globalThis as Record<string, unknown>).self = mockSelf;

    const fetchMock = vi.fn(async (url: string) => {
      if (String(url).endsWith('/__log')) {
        return { ok: true, status: 200, async json() { return {}; } };
      }
      if (String(url).endsWith('/manifest.json')) {
        return {
          ok: true,
          status: 200,
          async json() {
            return {
              schema_version: 2,
              arch: 'uni_omr_v2',
              vocab_file: 'vocab.json',
              model: { n_dec_layers: 1, n_heads: 2, head_dim: 4, max_dim: 1280, max_tokens: 32 },
              targets: {
                cpu: {
                  encoder_file: 'enc.onnx',
                  decoder_file: 'dec.onnx',
                  quant_format: 'fp32',
                  precision: 'fp32',
                },
              },
            };
          },
        };
      }
      if (String(url).endsWith('/vocab.json')) {
        return {
          ok: true,
          status: 200,
          async json() {
            return { vocab: V1_V2_VOCAB, pad_id: 0, bos_id: 1, eos_id: 2, sys_id: 3 };
          },
        };
      }
      return { ok: false, status: 404 };
    });
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    vi.doMock('../../wasm/mscz_wasm.js', () => ({
      initMsczWasm: vi.fn(async () => {}),
      bekernToMscz: vi.fn(() => new Uint8Array([0x50, 0x4b])),
      bekernToMusicXml: vi.fn(() => '<score-partwise/>'),
      bekernToMsczAndMusicXml: vi.fn(() => ({
        msczBytes: new Uint8Array([0x50, 0x4b, 0x03, 0x04]),
        musicXml: '<score-partwise/>',
      })),
      bekernToMsczAndMusicXmlLenient: vi.fn(() => ({
        msczBytes: new Uint8Array([0x50, 0x4b]),
        musicXml: '<score-partwise/>',
      })),
      musicXmlToMscz: vi.fn(() => new Uint8Array([0x50, 0x4b, 0x03, 0x04])),
      validateBekernSyntax: vi.fn(() => true),
    }));

    vi.doMock('../../model_store.js', () => ({
      fetchModelArtifact: vi.fn(async () => ({ bytes: new Uint8Array([1, 2, 3]), source: 'opfs' })),
      deleteModelArtifact: vi.fn(async () => {}),
      fetchModelExternalDataHandle: vi.fn(async () => null),
    }));

    vi.doMock('../../v2_runtime.js', () => ({
      selectV2Target: vi.fn(() => ({
        target: 'cpu',
        executionProvider: 'wasm',
        encoderFile: 'enc.onnx',
        decoderFile: 'dec.onnx',
        quantFormat: 'fp32',
        precision: 'fp32',
        mtpK: 1,
        kvMode: 'dynamic_slice',
        entry: {},
      })),
      runV2DynamicDecodeLoop: vi.fn(async ({ onProgress }: { onProgress?: (info: Record<string, unknown>) => void }) => {
        if (onProgress) {
          onProgress({ tokens: 1, systems: 1, sysBoundaryCompleted: 0 });
          onProgress({ tokens: 5, systems: 1, hitEos: true });
        }
        return {
          cancelled: false,
          tokenIds: [1, 4, 9, 13, 50, 58, 68, 17, 2],
          tokenEntropies: [0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0],
          prose_boxes: [],
          stoppedByLoop: false,
          steps: 8,
          rawTokens: 9,
        };
      }),
      runV2NpuStaticDecodeLoop: vi.fn(),
      detectRepetitionLoop: vi.fn(() => ({ detected: false })),
      computeSafeWebGpuMaxDim: vi.fn(() => ({ maxDim: 1280, safeMaxNMem: 1024, exceedsHardwareLimit: false, shouldFallbackToWasm: false })),
      assertQuantSupported: vi.fn(),
      copyFp16RawBits: vi.fn((x: Uint16Array) => x),
      npuHostRouteAndPool: vi.fn(),
    }));

    await import('../../worker.js');
    const onmessage = mockSelf.onmessage as (ev: { data: unknown }) => void;
    expect(typeof onmessage).toBe('function');

    // Global error / unhandledrejection / console forwarding
    listeners.error?.({ message: 'boom', filename: 'w.js', lineno: 1 });
    listeners.unhandledrejection?.({ reason: new Error('rej') });

    const flush = async () => {
      for (let i = 0; i < 8; i++) await Promise.resolve();
      await new Promise((r) => setTimeout(r, 15));
    };

    // Ignore invalid messages & unknown type
    onmessage({ data: null });
    onmessage({ data: {} });
    onmessage({ data: { type: 'unknown-type', requestId: 'u1' } });

    // Pre-init compile / compile-musicxml / recognize-page return clear errors
    onmessage({ data: { type: 'compile', requestId: 'c0', bekern: 'clef-G-2 bar', title: 'T' } });
    onmessage({ data: { type: 'compile-musicxml', requestId: 'x0', musicXml: '<score-partwise/>', title: 'T' } });
    onmessage({ data: { type: 'recognize-page', requestId: 'r0', nchwBuffer: new ArrayBuffer(12), width: 1, height: 1 } });
    await flush();
    expect(posted.some((p) => p.msg.type === 'compile-error' && p.msg.requestId === 'c0')).toBe(true);
    expect(posted.some((p) => p.msg.type === 'compile-error' && p.msg.requestId === 'x0')).toBe(true);
    expect(posted.some((p) => p.msg.type === 'error' && p.msg.requestId === 'r0')).toBe(true);

    // Synchronous / delegation message routes
    onmessage({
      data: {
        type: 'emit-ocr-regions',
        requestId: 'eo1',
        bands: [],
        tokens: ['clef-G-2', 'quarter', 'C', '4', 'bar'],
        caXyStats: null,
        contentHwPx: [100, 100],
        opts: {},
      },
    });
    onmessage({
      data: {
        type: 'extract-clean-ocr-crop',
        requestId: 'ec1',
        image: { rgba: new Uint8ClampedArray(16), width: 2, height: 2 },
        region: { bbox_norm: [0, 0, 1, 1], kind: 'dir' },
        spPx: 10,
        opts: {},
      },
    });
    onmessage({
      data: {
        type: 'split-packet-pages',
        requestId: 'sp1',
        pages: [],
        encoderFn: async () => ({}),
        decoderFn: async () => ({}),
        opts: {},
      },
    });
    onmessage({
      data: {
        type: 'slice-prev-state-for-band',
        requestId: 's1',
        prevState: 'clef-G-2 key+0 time-4-4',
        staffStart: 0,
        staffEnd: 1,
        activeTime: 'time-4-4',
        activeKey: 'key+0',
      },
    });
    onmessage({
      data: {
        type: 'plan-two-mode-bands',
        requestId: 'p1',
        imageMeta: { width: 1000, height: 1400 },
        staffCenters: [200, 400],
        spPx: 12,
        opts: {},
      },
    });
    onmessage({
      data: {
        type: 'stitch-mode-a-bands',
        requestId: 'ma1',
        bands: [{ tokens: ['clef-G-2', 'quarter', 'C', '4', 'bar'] }],
        opts: {},
      },
    });
    onmessage({
      data: {
        type: 'stitch-mode-b-bands',
        requestId: 'mb1',
        bands: [{ tokens: ['clef-G-2', 'quarter', 'C', '4', 'bar'] }],
        opts: {},
      },
    });
    await flush();
    expect(posted.some((p) => p.msg.type === 'ocr-regions-done' && p.msg.requestId === 'eo1')).toBe(true);
    expect(posted.some((p) => p.msg.type === 'ocr-crop-done' && p.msg.requestId === 'ec1')).toBe(true);
    expect(posted.some((p) => p.msg.type === 'split-packet-done' && p.msg.requestId === 'sp1')).toBe(true);
    expect(posted.some((p) => p.msg.type === 'slice-prev-state-done' && p.msg.requestId === 's1')).toBe(true);
    expect(posted.some((p) => p.msg.type === 'plan-bands-done' && p.msg.requestId === 'p1')).toBe(true);
    expect(posted.some((p) => p.msg.type === 'stitch-mode-a-done' && p.msg.requestId === 'ma1')).toBe(true);
    expect(posted.some((p) => p.msg.type === 'stitch-mode-b-done' && p.msg.requestId === 'mb1')).toBe(true);

    // Bad ORT URL triggers ort-error cleanly
    onmessage({ data: { type: 'init', forceBackend: 'wasm' } });
    await flush();
    expect(posted.some((p) => p.msg.type === 'ort-error')).toBe(true);

    // Data-URI ORT module lets handleInit load full pipeline and run compile + recognize-page
    const ortDataUrl =
      'data:text/javascript,' +
      encodeURIComponent(`
        export default {
          env: { wasm: {} },
          Tensor: class {
            constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; }
            dispose() {}
            async getData() { return this.data; }
          },
          InferenceSession: {
            async create() {
              return {
                inputNames: ['image'],
                async run() {
                  return {
                    cross_k_0: { dims: [1, 2, 4, 4], dispose() {} },
                    cross_v_0: { dims: [1, 2, 4, 4], dispose() {} },
                  };
                },
                async release() {},
              };
            },
          },
        };
      `);
    mockSelf.__ORT_MODULE_URL__ = ortDataUrl;
    posted.length = 0;

    onmessage({ data: { type: 'init', forceBackend: 'wasm', modelDir: './models/test' } });
    await flush();
    expect(posted.some((p) => p.msg.type === 'wasm-ready')).toBe(true);
    expect(posted.some((p) => p.msg.type === 'ort-ready')).toBe(true);
    expect(posted.some((p) => p.msg.type === 'models-ready')).toBe(true);

    // Compile & compile-musicxml after init
    onmessage({ data: { type: 'compile', requestId: 'c1', bekern: 'clef-G-2 quarter C 4 bar', title: 'Song' } });
    onmessage({ data: { type: 'compile-musicxml', requestId: 'x1', musicXml: '<score-partwise/>', title: 'Song' } });
    await flush();
    const c1 = posted.find((p) => p.msg.type === 'compile-done' && p.msg.requestId === 'c1');
    const x1 = posted.find((p) => p.msg.type === 'compile-done' && p.msg.requestId === 'x1');
    expect(c1).toBeDefined();
    expect(x1).toBeDefined();

    // recognize-page end-to-end
    const buf = new Float32Array(3 * 4 * 4).fill(0.5).buffer;
    onmessage({
      data: {
        type: 'recognize-page',
        requestId: 'r1',
        nchwBuffer: buf,
        width: 4,
        height: 4,
        enableBrowserOcr: false,
        enableTwoGear: false,
        enableBarRepair: false,
      },
    });
    await flush();
    const r1 = posted.find((p) => p.msg.type === 'page-done' && p.msg.requestId === 'r1');
    expect(r1).toBeDefined();
    expect(r1?.msg.bekern).toBe('clef-G-2 key+0 time-4-4 quarter C 4 bar');

    // Queued recognize-page aborted by immediate cancel
    const buf2 = new Float32Array(3 * 4 * 4).fill(0.5).buffer;
    onmessage({
      data: {
        type: 'recognize-page',
        requestId: 'r2',
        nchwBuffer: buf2,
        width: 4,
        height: 4,
        enableBrowserOcr: false,
      },
    });
    onmessage({ data: { type: 'cancel' } });
    await flush();
    expect(posted.some((p) => p.msg.type === 'cancelled' && p.msg.requestId === 'r2')).toBe(true);
  });

  it('exercises WebGPU init/warmup, strict webgpu_fp16 error, models-missing, TwoGear/BarRepair/OCR, and error paths', async () => {
    vi.resetModules();
    const posted: Array<{ msg: Record<string, unknown> }> = [];
    const mockSelf: Record<string, unknown> = {
      location: { href: 'http://localhost:8080/' },
      postMessage: vi.fn((msg: Record<string, unknown>) => posted.push({ msg })),
      addEventListener: vi.fn(),
      __ORT_MODULE_URL__:
        'data:text/javascript,' +
        encodeURIComponent(`
          export default {
            env: { wasm: {} },
            Tensor: class {
              constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; }
              dispose() {}
              async getData() { return this.data; }
            },
            InferenceSession: {
              async create() {
                return {
                  inputNames: ['image', 'scale_id', 'mem_y_norm'],
                  async run() {
                    return {
                      logits: { dims: [1, 1, 93], dispose() {}, async getData() { return new Float32Array(93); } },
                      cross_k_0: { dims: [1, 2, 4, 4], data: new Uint16Array(32), dispose() {} },
                      cross_v_0: { dims: [1, 2, 4, 4], data: new Uint16Array(32), dispose() {} },
                      present_k_0: { dims: [1, 2, 1, 4], dispose() {} },
                      present_v_0: { dims: [1, 2, 1, 4], dispose() {} },
                      mem_y_norm: { dims: [1, 4, 8], dispose() {} },
                      sys_count_pred: { data: new Float32Array([1]), dispose() {} },
                    };
                  },
                  async release() {},
                };
              },
            },
          };
        `),
    };
    (globalThis as Record<string, unknown>).self = mockSelf;

    Object.defineProperty(globalThis, 'navigator', {
      configurable: true,
      value: {
        hardwareConcurrency: 4,
        deviceMemory: 4,
        gpu: {
          requestAdapter: vi.fn(async () => ({
            features: { has: (f: string) => f === 'shader-f16' },
            info: { vendor: 'mock', architecture: 'mock', device: 'mock', description: 'mock-gpu' },
            limits: { maxStorageBufferBindingSize: 256 * 1024 * 1024, maxBufferSize: 512 * 1024 * 1024 },
          })),
        },
        ml: {
          createContext: vi.fn(async () => null),
        },
      },
    });

    let manifestMode: 'ok' | 'missing' | 'bad_vocab' = 'ok';
    globalThis.fetch = vi.fn(async (url: string) => {
      const u = String(url);
      if (u.endsWith('/__log')) return { ok: true, status: 200, async json() { return {}; } };
      if (u.endsWith('/models/ocr/manifest.json')) {
        return { ok: true, status: 200, async json() { return { det: { file: 'det.onnx' }, rec: { file: 'rec.onnx' } }; } };
      }
      if (u.endsWith('/models/ocr/dict.txt')) {
        return { ok: true, status: 200, async text() { return 'a\nb\n'; } };
      }
      if (u.endsWith('/manifest.json')) {
        if (manifestMode === 'missing') return { ok: false, status: 404 };
        return {
          ok: true,
          status: 200,
          async json() {
            return {
              schema_version: 2,
              arch: 'uni_omr_v2',
              vocab_file: 'vocab.json',
              text_decoder_file: 'text_dec.onnx',
              model: { n_dec_layers: 1, n_heads: 2, head_dim: 4, max_dim: 1536, max_tokens: 32, has_text_mode_gate: true },
              targets: {
                webgpu: {
                  encoder_file: 'enc_wg.onnx',
                  decoder_file: 'dec_wg.onnx',
                  quant_format: 'fp16',
                  precision: 'fp16',
                  mtp_k: 4,
                  release_encoder_before_decode: true,
                },
                cpu: { encoder_file: 'enc_cpu.onnx', decoder_file: 'dec_cpu.onnx', quant_format: 'fp32', precision: 'fp32' },
              },
            };
          },
        };
      }
      if (u.endsWith('/vocab.json')) {
        if (manifestMode === 'bad_vocab') return { ok: true, status: 200, async json() { return { invalid: true }; } };
        return {
          ok: true,
          status: 200,
          async json() {
            return { id_to_token: Object.fromEntries(V1_V2_VOCAB.map((t, i) => [String(i), t])), pad_id: 0, bos_id: 1, eos_id: 2, sys_id: 3 };
          },
        };
      }
      if (u.endsWith('/models/ocr/manifest.json')) {
        return { ok: true, status: 200, async json() { return { det: { file: 'det.onnx' }, rec: { file: 'rec.onnx', dict_file: 'dict.txt' } }; } };
      }
      if (u.endsWith('/models/ocr/dict.txt')) {
        return { ok: true, status: 200, async text() { return 'a\nb\n'; } };
      }
      return { ok: false, status: 404 };
    }) as unknown as typeof fetch;

    vi.doMock('../../wasm/mscz_wasm.js', () => ({
      initMsczWasm: vi.fn(async () => {}),
      bekernToMscz: vi.fn(() => new Uint8Array([0x50, 0x4b])),
      bekernToMusicXml: vi.fn(() => '<score-partwise/>'),
      bekernToMsczAndMusicXml: vi.fn(() => { throw new Error('compile boom'); }),
      bekernToMsczAndMusicXmlLenient: vi.fn(() => { throw new Error('lenient boom'); }),
      musicXmlToMscz: vi.fn(() => { throw new Error('xml boom'); }),
      validateBekernSyntax: vi.fn(() => false),
    }));

    vi.doMock('../../model_store.js', () => ({
      fetchModelArtifact: vi.fn(async () => ({ bytes: new Uint8Array([1, 2, 3]), source: 'opfs' })),
      deleteModelArtifact: vi.fn(async () => {}),
      fetchModelExternalDataHandle: vi.fn(async () => null),
    }));

    vi.doMock('../../two_gear.js', () => ({
      estimateStaffSpacePx: vi.fn(() => ({ staffSpacePx: 4.5, confidence: 0.9, detectedStavesEst: 24 })),
      computeEffectiveSp: vi.fn(() => ({ effectiveSp: 4.5, needsGear2: true, reason: 'sp_below_10' })),
      runTwoGearDecode: vi.fn(async (_img: unknown, _opts: unknown, bandFn: (b: unknown, m: unknown) => Promise<{ tokens: string[] }>) => {
        const res = await bandFn({ rgba: new Uint8ClampedArray(16), width: 2, height: 2 }, { bandIdx: 0, scaleId: 1, yRangeNorm: [0, 0.5] });
        return {
          tokens: res.tokens,
          stats: { gear: 2, bandsRun: 1, systemsStitched: 1, overlapSysDeduped: 0, mode: 'mode_a', staffSpacePx: 4.5, confidence: 0.9, effectiveSp: 4.5, detectedStavesEst: 24 },
        };
      }),
    }));

    vi.doMock('../../bar_repair.js', () => ({
      repairBrokenBarsHighRes: vi.fn(async (tokens: string[]) => ({
        tokens,
        stats: { brokenFound: 0, barsRepaired: 0, decodeCalls: 0, systemsCropped: 0, barsRejected: 0 },
      })),
      sanitizeDecodedBekernTokens: vi.fn((tokens: string[]) => ({ tokens, stats: {} })),
    }));

    vi.doMock('../../ocr_engine.js', () => ({
      buildCtcDict: vi.fn(() => ['a', 'b']),
      runPageOcr: vi.fn(async () => ({ detections: [], detCount: 0, ocrMs: 1 })),
      refineBekernWithOcrJs: vi.fn((tokens: string[]) => ({ tokens, stats: { detCount: 0 } })),
    }));

    let failDecode = false;
    vi.doMock('../../v2_runtime.js', () => ({
      selectV2Target: vi.fn((_m: unknown, caps: Record<string, unknown>) => ({
        target: caps.webgpu ? 'webgpu' : 'cpu',
        executionProvider: caps.webgpu ? 'webgpu' : 'wasm',
        encoderFile: 'enc.onnx',
        decoderFile: 'dec.onnx',
        quantFormat: caps.webgpu ? 'fp16' : 'fp32',
        precision: caps.webgpu ? 'fp16' : 'fp32',
        useFp16: Boolean(caps.webgpu),
        kvDtype: caps.webgpu ? 'float16' : 'float32',
        mtpK: caps.webgpu ? 4 : 1,
        kvMode: 'dynamic_slice',
        entry: { release_encoder_before_decode: Boolean(caps.webgpu), has_text_mode_gate: true },
      })),
      runV2DynamicDecodeLoop: vi.fn(async () => {
        if (failDecode) throw new Error('WebGPU device lost');
        return {
          cancelled: false,
          tokenIds: [1, 4, 9, 13, 50, 58, 68, 17, 2],
          tokenEntropies: [0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0],
          prose_boxes: [{ bbox_norm: [0.1, 0.2, 0.5, 0.4], label: 'dir' }],
          stoppedByLoop: false,
          steps: 8,
          rawTokens: 9,
        };
      }),
      runV2NpuStaticDecodeLoop: vi.fn(),
      detectRepetitionLoop: vi.fn(() => ({ detected: true, period: 2, cutAt: 7 })),
      computeSafeWebGpuMaxDim: vi.fn(() => ({ maxDim: 1536, safeMaxNMem: 2048, exceedsHardwareLimit: false, shouldFallbackToWasm: false })),
      assertQuantSupported: vi.fn(),
      copyFp16RawBits: vi.fn((x: Uint16Array) => x),
      npuHostRouteAndPool: vi.fn(),
    }));

    await import('../../worker.js');
    const onmessage = mockSelf.onmessage as (ev: { data: unknown }) => void;
    const flush = async () => {
      for (let i = 0; i < 8; i++) await Promise.resolve();
      await new Promise((r) => setTimeout(r, 20));
    };

    // 1. WebGPU init + warmup (FP16 cross-KV + MTP-4 + id_to_token object vocab)
    onmessage({ data: { type: 'init', modelDir: './models/wg' } });
    await flush();
    expect(posted.some((p) => p.msg.type === 'models-ready' && p.msg.backend === 'webgpu')).toBe(true);

    // 2. recognize-page with TwoGear + BarRepair + BrowserOCR + loop detection + prevTailState
    const buf = new Float32Array(3 * 4 * 4).fill(0.5).buffer;
    onmessage({
      data: {
        type: 'recognize-page',
        requestId: 'rg2',
        nchwBuffer: buf,
        width: 4,
        height: 4,
        prevTailState: ['clef-G-2', 'key+0', 'time-4-4'],
        enableBrowserOcr: true,
        enableTwoGear: true,
        enableBarRepair: true,
      },
    });
    await flush();
    const rg2 = posted.find((p) => p.msg.type === 'page-done' && p.msg.requestId === 'rg2');
    expect(rg2).toBeDefined();
    expect((rg2?.msg.twoGearStats as Record<string, unknown>)?.gear).toBe(2);

    // 3. compile & compile-musicxml error branches
    onmessage({ data: { type: 'compile', requestId: 'ce1', bekern: 'clef-G-2 quarter C 4 bar', title: 'Bad' } });
    onmessage({ data: { type: 'compile-musicxml', requestId: 'xe1', musicXml: '<bad/>', title: 'Bad' } });
    await flush();
    expect(posted.some((p) => p.msg.type === 'compile-error' && p.msg.requestId === 'ce1')).toBe(true);
    expect(posted.some((p) => p.msg.type === 'compile-error' && p.msg.requestId === 'xe1')).toBe(true);

    // 4. recognize-page decode error catch -> posts formatted error
    failDecode = true;
    onmessage({
      data: {
        type: 'recognize-page',
        requestId: 're1',
        nchwBuffer: new Float32Array(3 * 4 * 4).buffer,
        width: 4,
        height: 4,
        enableBrowserOcr: false,
        enableTwoGear: false,
        enableBarRepair: false,
      },
    });
    await flush();
    expect(posted.some((p) => p.msg.type === 'error' && p.msg.requestId === 're1')).toBe(true);

    // 5. strict webgpu_fp16 without WebGPU -> models-error; missing manifest -> models-missing; bad vocab -> models-error
    let gpuEnabled = true;
    ((globalThis.navigator as unknown as { gpu: { requestAdapter: () => Promise<unknown> } }).gpu).requestAdapter = vi.fn(async () =>
      gpuEnabled
        ? {
            features: { has: (f: string) => f === 'shader-f16' },
            info: { vendor: 'mock', architecture: 'mock', device: 'mock', description: 'mock-gpu' },
            limits: { maxStorageBufferBindingSize: 256 * 1024 * 1024, maxBufferSize: 512 * 1024 * 1024 },
          }
        : null,
    );
    gpuEnabled = false;
    onmessage({ data: { type: 'init', forceBackend: 'webgpu_fp16' } });
    await flush();
    expect(posted.some((p) => p.msg.type === 'models-error')).toBe(true);

    manifestMode = 'bad_vocab';
    onmessage({ data: { type: 'init', forceBackend: 'wasm' } });
    await flush();
    expect(posted.filter((p) => p.msg.type === 'models-error').length).toBeGreaterThanOrEqual(2);

    manifestMode = 'missing';
    onmessage({ data: { type: 'init', forceBackend: 'wasm' } });
    await flush();
    expect(posted.some((p) => p.msg.type === 'models-missing')).toBe(true);
  });

  it('covers WebNN NPU init/fallback, externalData cache retry, ensureTextDecoderSession, static ring decode, bar_repair, and onmessage catch', async () => {
    vi.resetModules();
    const posted: Array<{ msg: Record<string, unknown> }> = [];
    const mockSelf: Record<string, unknown> = {
      location: { href: 'http://localhost:8080/' },
      postMessage: vi.fn((msg: Record<string, unknown>) => posted.push({ msg })),
      addEventListener: vi.fn(),
    };
    (globalThis as Record<string, unknown>).self = mockSelf;

    let failCreateOnCached = false;
    let failWebNnCreate = false;
    let failWebGpuCreate = false;
    let failWasmCreate = false;
    let failTextDecCreate = false;
    let failOcrDict = false;
    let tdByte = 257;

    mockSelf.__ORT_MODULE_URL__ =
      'data:text/javascript,' +
      encodeURIComponent(`
        export default {
          env: { wasm: {} },
          Tensor: class {
            constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; }
            dispose() {}
            async getData() { return this.data; }
          },
          InferenceSession: {
            async create(input, opts) {
              if (globalThis.__testHooks?.failTextDecCreate && typeof input === 'string' && input.includes('text_dec')) {
                throw new Error('text_dec load boom');
              }
              if (globalThis.__testHooks?.failWebNnCreate && opts?.executionProviders?.[0]?.name === 'webnn') {
                throw new Error('webnn session boom');
              }
              if (globalThis.__testHooks?.failWebGpuCreate && opts?.executionProviders?.[0] === 'webgpu') {
                throw new Error('webgpu session boom');
              }
              if (globalThis.__testHooks?.failWasmCreate && opts?.executionProviders?.[0] === 'wasm') {
                throw new Error('wasm session boom');
              }
              if (globalThis.__testHooks?.failCreateOnCached && input instanceof Uint8Array) {
                throw new Error('corrupt cached onnx');
              }
              let tdStep = 0;
              return {
                inputNames: ['image'],
                async run(feeds) {
                  if (feeds?.text_tok_id) {
                    const logits = new Float32Array(259).fill(-10);
                    const b = tdStep++ === 0 ? (globalThis.__testHooks?.tdByte ?? 257) : 257;
                    logits[b] = 10;
                    return {
                      text_logits: { dims: [1, 1, 259], dispose() {}, async getData() { return logits; } },
                      present_k_0: { dims: [1, 2, 1, 4], dispose() {} },
                      present_v_0: { dims: [1, 2, 1, 4], dispose() {} },
                    };
                  }
                  return {
                    cross_k_0: { dims: [1, 2, 4, 4], dispose() {} },
                    cross_v_0: { dims: [1, 2, 4, 4], dispose() {} },
                  };
                },
                async release() {},
              };
            },
          },
        };
      `);

    Object.defineProperty(globalThis, '__testHooks', {
      configurable: true,
      value: {
        get failCreateOnCached() { return failCreateOnCached; },
        get failWebNnCreate() { return failWebNnCreate; },
        get failWebGpuCreate() { return failWebGpuCreate; },
        get failWasmCreate() { return failWasmCreate; },
        get failTextDecCreate() { return failTextDecCreate; },
        get tdByte() { return tdByte; },
      },
    });

    Object.defineProperty(globalThis, 'navigator', {
      configurable: true,
      value: {
        hardwareConcurrency: 2,
        gpu: {
          requestAdapter: vi.fn(async () => ({
            features: { has: () => true },
            limits: { maxStorageBufferBindingSize: 64 * 1024 * 1024, maxBufferSize: 128 * 1024 * 1024 },
          })),
        },
        ml: {
          createContext: vi.fn(async () => ({ destroy: vi.fn() })),
        },
      },
    });

    const extVocab = [...V1_V2_VOCAB, '<dir>', '</text_span>'];
    let vocabFormat: 'id_to_token_arr' | 'tokens' = 'id_to_token_arr';
    globalThis.fetch = vi.fn(async (url: string) => {
      const u = String(url);
      if (u.endsWith('/__log')) return { ok: true, status: 200, async json() { return {}; } };
      if (u.endsWith('/models/ocr/manifest.json')) {
        return { ok: true, status: 200, async json() { return { det: { file: 'det.onnx' }, rec: { file: 'rec.onnx' } }; } };
      }
      if (u.endsWith('/models/ocr/dict.txt')) {
        return { ok: true, status: 200, async text() { return 'a\nb\n'; } };
      }
      if (u.endsWith('/manifest.json')) {
        return {
          ok: true,
          status: 200,
          async json() {
            return {
              schema_version: 2,
              arch: 'uni_omr_v2',
              vocab_file: 'vocab.json',
              text_decoder_file: 'text_dec.onnx',
              model: { n_dec_layers: 1, n_heads: 2, head_dim: 4, max_dim: 1536, max_tokens: 32 },
              targets: {
                npu: { encoder_file: 'enc_npu.onnx', decoder_file: 'dec_npu.onnx', quant_format: 'int8', kv_mode: 'static_ring_buffer' },
                webgpu: { encoder_file: 'enc_wg.onnx', decoder_file: 'dec_wg.onnx', quant_format: 'fp16' },
                cpu: { encoder_file: 'enc_cpu.onnx', decoder_file: 'dec_cpu.onnx', quant_format: 'fp32' },
              },
            };
          },
        };
      }
      if (u.endsWith('/vocab.json')) {
        return {
          ok: true,
          status: 200,
          async json() {
            return vocabFormat === 'id_to_token_arr' ? { id_to_token: extVocab } : { tokens: extVocab };
          },
        };
      }
      return { ok: false, status: 404 };
    }) as unknown as typeof fetch;

    const deleteArtifactMock = vi.fn(async () => {});
    vi.doMock('../../model_store.js', () => ({
      fetchModelArtifact: vi.fn(async () => ({ bytes: new Uint8Array([1, 2, 3]), source: 'opfs' })),
      deleteModelArtifact: deleteArtifactMock,
      fetchModelExternalDataHandle: vi.fn(async (url: string) =>
        url.includes('part1') ? { handle: { mockHandle: true } } : null,
      ),
    }));

    vi.doMock('../../wasm/mscz_wasm.js', () => ({
      initMsczWasm: vi.fn(async () => {}),
      bekernToMscz: vi.fn(() => new Uint8Array([0x50, 0x4b])),
      bekernToMusicXml: vi.fn(() => '<score-partwise/>'),
      bekernToMsczAndMusicXml: vi.fn(() => ({ msczBytes: new Uint8Array([0x50, 0x4b]), musicXml: '<score-partwise/>' })),
      bekernToMsczAndMusicXmlLenient: vi.fn(() => ({ msczBytes: new Uint8Array([0x50, 0x4b]), musicXml: '<score-partwise/>' })),
      musicXmlToMscz: vi.fn(() => new Uint8Array([0x50, 0x4b])),
      validateBekernSyntax: vi.fn(() => true),
    }));

    vi.doMock('../../bar_repair.js', () => ({
      repairBrokenBarsHighRes: vi.fn(async (tokens: string[], _img: unknown, _y: unknown, decodeBand: (b: unknown, m: unknown) => Promise<{ tokens: string[] }>) => {
        await decodeBand({ rgba: new Uint8ClampedArray(16), width: 2, height: 2 }, { scaleId: 1 });
        return {
          tokens,
          stats: { brokenFound: 1, barsRepaired: 1, decodeCalls: 1, systemsCropped: 1, barsRejected: 0 },
        };
      }),
      sanitizeDecodedBekernTokens: vi.fn((tokens: string[]) => ({ tokens, stats: {} })),
    }));

    let preShouldFallbackToWasm = false;
    vi.doMock('../../v2_runtime.js', () => ({
      selectV2Target: vi.fn((_m: unknown, caps: Record<string, unknown>, pref: string) => {
        if (pref === 'webnn' || (!pref && caps.webnn) || (pref === 'auto' && caps.webnn)) {
          return {
            target: 'npu',
            executionProvider: 'webnn',
            encoderFile: 'enc_npu.onnx',
            decoderFile: 'dec_npu.onnx',
            quantFormat: 'int8',
            precision: 'int8',
            kvMode: 'static_ring_buffer',
            kvMaxLen: 512,
            staticDecT: 1,
            mtpK: 1,
            externalData: ['part1.onnx.data', 'dir/part2.onnx.data'],
            entry: {},
          };
        }
        if (caps.webgpu && pref !== 'cpu') {
          return {
            target: 'webgpu',
            executionProvider: 'webgpu',
            encoderFile: 'enc_wg.onnx',
            decoderFile: 'dec_wg.onnx',
            quantFormat: 'fp16',
            precision: 'fp16',
            kvMode: 'dynamic_slice',
            mtpK: 1,
            externalData: ['part1.onnx.data'],
            entry: {},
          };
        }
        return {
          target: 'cpu',
          executionProvider: 'wasm',
          encoderFile: 'enc_cpu.onnx',
          decoderFile: 'dec_cpu.onnx',
          quantFormat: 'fp32',
          precision: 'fp32',
          kvMode: 'dynamic_slice',
          mtpK: 1,
          externalData: ['part1.onnx.data'],
          entry: {},
        };
      }),
      runV2DynamicDecodeLoop: vi.fn(async () => ({
        cancelled: false,
        tokenIds: [1, 4, 9, 13, 50, 58, 68, extVocab.length - 2, extVocab.length - 1, 17, 2],
        tokenEntropies: [],
        prose_boxes: [],
        stoppedByLoop: true,
        loopPeriod: 2,
        steps: 10,
        rawTokens: 11,
      })),
      runV2NpuStaticDecodeLoop: vi.fn(async () => ({
        cancelled: false,
        tokenIds: [1, 4, 9, 13, 50, 58, 68, 17, 2],
        tokenEntropies: [],
        prose_boxes: [],
        stoppedByLoop: false,
        steps: 8,
        rawTokens: 9,
      })),
      detectRepetitionLoop: vi.fn(() => ({ detected: false })),
      computeSafeWebGpuMaxDim: vi.fn(() => ({
        maxDim: 1024,
        safeMaxNMem: 512,
        stage1Limited: true,
        exceedsHardwareLimit: true,
        shouldFallbackToWasm: preShouldFallbackToWasm,
      })),
      assertQuantSupported: vi.fn(),
      copyFp16RawBits: vi.fn((x: Uint16Array) => x),
      npuHostRouteAndPool: vi.fn(),
    }));

    await import('../../worker.js');
    const onmessage = mockSelf.onmessage as (ev: { data: unknown }) => void;
    const flush = async () => {
      for (let i = 0; i < 8; i++) await Promise.resolve();
      await new Promise((r) => setTimeout(r, 20));
    };

    // Trigger console.warn forwarding
    console.warn('worker-test-warning');

    // 1. WebNN NPU init succeeds (static_ring_buffer) + array vocab
    onmessage({ data: { type: 'init', forceBackend: 'webnn', modelDir: './models/npu' } });
    await flush();
    expect(posted.some((p) => p.msg.type === 'models-ready' && p.msg.backend === 'webnn')).toBe(true);

    // recognize-page on static_ring_buffer (NPU) + Browser OCR load (hits 3844-3856)
    failOcrDict = false;
    onmessage({
      data: {
        type: 'recognize-page',
        requestId: 'npu1',
        nchwBuffer: new Float32Array(3 * 4 * 4).buffer,
        width: 4,
        height: 4,
        enableTwoGear: false,
        enableBarRepair: true,
        enableBrowserOcr: true,
      },
    });
    await flush();
    expect(posted.some((p) => p.msg.type === 'page-done' && p.msg.requestId === 'npu1')).toBe(true);

    // 2. WebNN fails -> WebGPU fails -> falls back to WASM + cached artifact corruption retry + { tokens } vocab
    vocabFormat = 'tokens';
    failWebNnCreate = true;
    failWebGpuCreate = true;
    failCreateOnCached = true;
    let createCount = 0;
    const origHooks = Object.getOwnPropertyDescriptor(globalThis, '__testHooks');
    expect(origHooks).toBeDefined();
    // Reset failCreateOnCached after first failure via deleteModelArtifact spy
    deleteArtifactMock.mockImplementationOnce(async () => {
      failCreateOnCached = false;
    });
    posted.length = 0;
    onmessage({ data: { type: 'init', forceBackend: 'auto', modelDir: './models/fb' } });
    await flush();
    expect(createCount).toBe(0);
    expect(deleteArtifactMock).toHaveBeenCalled();
    expect(posted.some((p) => p.msg.type === 'models-ready' && p.msg.backend === 'wasm')).toBe(true);

    // 3. WebGPU pre-safe-dim fallback directly to WASM
    failWebGpuCreate = false;
    preShouldFallbackToWasm = true;
    posted.length = 0;
    onmessage({ data: { type: 'init', forceBackend: 'auto', modelDir: './models/wg_fb' } });
    await flush();
    expect(posted.some((p) => p.msg.type === 'models-ready' && p.msg.backend === 'wasm')).toBe(true);

    // 4. recognize-page with nativeRgbaBuffer, WebGPU text_decoder hydration producing 'A', and cached textDecoderSession
    preShouldFallbackToWasm = false;
    failWebGpuCreate = false;
    failWebNnCreate = true;
    tdByte = 65;
    onmessage({ data: { type: 'init', forceBackend: 'auto', modelDir: './models/wg_td' } });
    await flush();

    // Recognize with nativeRgbaBuffer -> hydrates <dir> A </text_span> and caches textDecoderSession
    onmessage({
      data: {
        type: 'recognize-page',
        requestId: 'td_wg',
        nchwBuffer: new Float32Array(3 * 4 * 4).buffer,
        nativeRgbaBuffer: new Uint8Array(4 * 4 * 4).buffer,
        width: 4,
        height: 4,
        enableTwoGear: false,
        enableBarRepair: false,
        enableBrowserOcr: false,
      },
    });
    await flush();
    const tdWg = posted.find((p) => p.msg.type === 'page-done' && p.msg.requestId === 'td_wg');
    expect(tdWg).toBeDefined();
    expect(String(tdWg?.msg.bekern)).toContain('clef-G-2');

    // Second recognize hits cached state.textDecoderSession (line 3318) and cached OCR sessions (line 3824)
    onmessage({
      data: {
        type: 'recognize-page',
        requestId: 'td_wg2',
        nchwBuffer: new Float32Array(3 * 4 * 4).buffer,
        width: 4,
        height: 4,
        enableTwoGear: false,
        enableBarRepair: false,
        enableBrowserOcr: true,
      },
    });
    await flush();
    expect(posted.some((p) => p.msg.type === 'page-done' && p.msg.requestId === 'td_wg2')).toBe(true);

    // 5. self.onmessage async catch block (e.g. split-packet-pages throws)
    onmessage({
      data: {
        type: 'split-packet-pages',
        requestId: 'err1',
        pages: null,
      },
    });
    await flush();
    expect(posted.some((p) => p.msg.type === 'error' && p.msg.requestId === 'err1')).toBe(true);

    // 6. strict webgpu_fp16 + preShouldFallbackToWasm -> models-error (lines 4224-4228)
    preShouldFallbackToWasm = true;
    posted.length = 0;
    onmessage({ data: { type: 'init', forceBackend: 'webgpu_fp16', modelDir: './models/wg_small' } });
    await flush();
    expect(posted.some((p) => p.msg.type === 'models-error')).toBe(true);

    // 7. WASM session creation failure (lines 4321-4331) -> models-error
    failWasmCreate = true;
    posted.length = 0;
    onmessage({ data: { type: 'init', forceBackend: 'cpu', modelDir: './models/wasm_fail' } });
    await flush();
    expect(posted.some((p) => p.msg.type === 'models-error')).toBe(true);
    failWasmCreate = false;

    // 8. ensureTextDecoderSession catch when text_dec fails to load (lines 3348-3352)
    // Force cache miss for text_dec by making fetchModelArtifact return null bytes for text_dec
    failTextDecCreate = true;
    posted.length = 0;
    onmessage({ data: { type: 'init', forceBackend: 'cpu', modelDir: './models/td_fail' } });
    await flush();
    failCreateOnCached = true;
    deleteArtifactMock.mockImplementationOnce(async () => { failCreateOnCached = true; });
    onmessage({
      data: {
        type: 'recognize-page',
        requestId: 'td_fail1',
        nchwBuffer: new Float32Array(3 * 4 * 4).buffer,
        width: 4,
        height: 4,
        enableTwoGear: false,
        enableBarRepair: false,
        enableBrowserOcr: false,
      },
    });
    await flush();
    expect(posted.some((p) => p.msg.type === 'page-done' && p.msg.requestId === 'td_fail1')).toBe(true);

    delete (globalThis as Record<string, unknown>).__testHooks;
  });

  it('covers remaining BekernFsa/BekernFullSyntaxFsa/tail-state/sanitize edge branches', () => {
    // 1. BekernFsa: COMP_TIME_DEN with non-LUT fallback & getAllowedMask() for '3' and '6'
    const noDigit2Vocab = V1_V2_VOCAB.filter((t) => t !== '2' && t !== '4');
    const fsaNo2 = new BekernFsa(noDigit2Vocab);
    feedToks(fsaNo2, noDigit2Vocab, ['clef-G-2', 'time', '3', '/', '3']);
    expect(fsaNo2._getNarrowLut()?.length).toBe(0);
    expect(fsaNo2.getAllowedMask()).toBeGreaterThan(0);
    expect(pickTok(fsaNo2, noDigit2Vocab, { '6': 5 })).toBe('6');
    const fsa6 = new BekernFsa(V1_V2_VOCAB);
    feedToks(fsa6, V1_V2_VOCAB, ['clef-G-2', 'time', '5', '/', '6']);
    expect(fsa6.getAllowedMask()).toBeGreaterThan(0);

    // 2. BekernFullSyntaxFsa: BF_NEED_TUP_N_MORE selectNextToken with '1' and '2', plus empty lut fallback
    const bf = new BekernFullSyntaxFsa(FULL_VOCAB);
    feedToks(bf, FULL_VOCAB, ['tup-open', '1', '2', ':', '1']);
    expect(pickTok(bf, FULL_VOCAB, { '5': 10, quarter: 1 })).toBe('5');
    feedToks(bf, FULL_VOCAB, ['5']);
    expect(bf.mode).toBe(0);
    feedToks(bf, FULL_VOCAB, ['tup-open', '1', '2', ':', '2']);
    expect(pickTok(bf, FULL_VOCAB, { '4': 10, quarter: 1 })).toBe('4');
    feedToks(bf, FULL_VOCAB, ['4']);
    // Empty lut fallback in BF_NEED_DUR_OR_UNPITCHED when vocab has no durations or unpitched
    const minBfVocab = ['<pad>', '<bos>', '<eos>', 'chord', 'bar'];
    const bfMin = new BekernFullSyntaxFsa(minBfVocab);
    feedToks(bfMin, minBfVocab, ['chord']);
    expect(pickTok(bfMin, minBfVocab, { bar: 5 })).toBe('bar');

    // 3. extractPageTailState & applyCrossPageHeaderCarryover: <score_meta>, explicit key/dual-time in full-schema, empty body
    expect(extractPageTailState('clef-G-2 hairpin-dim-start slur-start quarter C 4')).toEqual([
      'clef-G-2',
      'slur-start',
      'hairpin-dim-start',
      '<partial_bar>',
    ]);
    expect(extractPageTailState('<schema:full> <sys>')).toEqual([]);
    expect(applyCrossPageHeaderCarryover('<schema:full> quarter C 4 bar', ['<score_meta>', 'M', '</score_meta>'])).toBe(
      '<schema:full> <score_meta> M </score_meta> quarter C 4 bar',
    );
    expect(
      applyCrossPageHeaderCarryover(
        '<schema:full> <score_meta> P2 </score_meta> <part> clef-G-2 key+2 time-3-4 time-2-4 quarter C 4 bar',
        'clef-G-2 key+0 time-4-4',
      ),
    ).toBe('<schema:full> <score_meta> P2 </score_meta> <part> clef-G-2 key+2 time-3-4 time-2-4 quarter C 4 bar');
    expect(applyCrossPageHeaderCarryover('clef-G-2', [])).toBe('clef-G-2');

    // 4. sanitizeBekernForMscz & compileBekernWithFallback: multi-rest, voice-3, bare alter/dot, <score_meta> inside system 2
    expect(sanitizeBekernForMscz('clef-G-2 voice-3 dot a1 multi-rest 1 bar multi-rest 9 9 9 9')).toBe(
      'clef-G-2 voice-3 multi-rest 1 bar multi-rest 9 9 9',
    );
    let attempts = 0;
    const fbSysMeta = compileWithFallback(
      '<schema:full> clef-G-2 quarter C 4 bar <sys> <score_meta> Sys2 </score_meta> <part_name> Flute </text_span> clef-G-2 quarter D 4 bar',
      'SysMeta',
      {
        bekernFull: true,
        toMsczAndMusicXml: (txt: string) => {
          attempts += 1;
          if (attempts === 1) throw new Error('force fallback');
          return { msczBytes: new Uint8Array([0x50, 0x4b]), musicXml: `<xml>${txt}</xml>` };
        },
        validateSyntax: () => true,
      },
    );
    expect(fbSysMeta.usedFallback).toBe(true);
    expect(fbSysMeta.bekern).toContain('<score_meta> Sys2 </score_meta>');

    // 5. BekernFsa.getAllowedMask() across narrow/compositional states
    const fsaMasks = new BekernFsa(V2_WITH_9_VOCAB);
    for (const stepSeq of [
      ['clef-G-2', 'grace'],
      ['clef-G-2', 'quarter'],
      ['clef-G-2', 'quarter', 'C'],
      ['clef-G-2', 'rest', 'quarter'],
      ['clef-G-2', 'time'],
      ['clef-G-2', 'time', '1'],
      ['clef-G-2', 'time', '1', '2'],
      ['clef-G-2', 'time', '1', '2', '/'],
      ['clef-G-2', 'time', '1', '2', '/', '1'],
      ['clef-G-2', 'tuplet-start', '3', '/'],
      ['clef-G-2', 'tuplet-start', '3', '/', '2'],
      ['clef-G-2', 'tup-open'],
      ['clef-G-2', 'tup-open', '3'],
      ['clef-G-2', 'multi-rest'],
      ['clef-G-2', 'multi-rest', '1'],
      ['clef-G-2', 'multi-rest', '1', '2', '3'],
    ]) {
      fsaMasks.reset();
      feedToks(fsaMasks, V2_WITH_9_VOCAB, stepSeq);
      expect(fsaMasks.getAllowedMask()).toBeGreaterThan(0);
    }

    // 6. splitSystemByMeasureLocalStaff with <part_name> after clef & <transpose> before body, plus <schema:full> <sys> carryover
    expect(
      extractPageTailState(
        '<schema:full> <part_name> Flute </text_span> clef-G-2 <part_name> Bass </text_span> clef-F-4 <transpose> diat-0 chrom-0 quarter C 4 <staff> quarter C 3 bar',
      ),
    ).toEqual(['clef-G-2', '<staff>', 'clef-F-4']);
    expect(applyCrossPageHeaderCarryover('<schema:full> <sys>', 'clef-G-2 key+0 time-4-4')).toBe(
      '<schema:full> <sys>',
    );
    expect(
      applyCrossPageHeaderCarryover(
        '<schema:full> <part> clef-G-2 <part_name> V1 </text_span> clef-F-4 quarter C 4 bar',
        'clef-G-2 key+0',
      ),
    ).toContain('clef-F-4 key+0');
  });
});
