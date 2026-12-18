import { describe, it, expect, vi } from 'vitest';
import {
  BAR_REWIND_DEFAULTS,
  DUR_BASE_BEATS,
  remainingBeatForbiddenIds,
  BarAnchorMonitor,
  runBarKvRewind,
} from '../../bar_kv_rewind.js';

const VOCAB = [
  '<pad>', '<bos>', '<eos>', '<sys>', '<schema:full>', '<part>', '<staff-def>', '<group>',
  '<part_name>', '</text_span>', '<transpose>', '<sys_lyr>', '<harm>', '<tempo>', '<dir>', '<reh>', '<fb>',
  '<pickup>', '<multirest>', 'multirest-4', '<staff>', 'chord', '<chord>', 'grace', 'grace-slash',
  'lines-5', 'brace', 'bracket', 'square', 'line', 'none',
  'clef-G-2', 'clef-F-4', 'key+0', 'time-4-4', 'time-3-4', 'time-2-4',
  'breve', 'whole', 'half', 'quarter', 'eighth', '16th', '32nd', '64th', '128th', 'dot',
  'rest', 'bar-rest', 'unpitched',
  'C', 'D', 'E', 'F', 'G', 'A', 'B',
  '#', '##', 'b', 'bb', 'n',
  '-1', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
  'a-2', 'a-1', 'a1', 'a2',
  'bar', '=', 'bar-double', 'bar-light-heavy', 'bar-heavy-light',
  'bar-repeat-right', 'bar-repeat-both', 'bar-dashed', 'bar-dotted', 'bar-none',
];
const T2I: Record<string, number> = Object.fromEntries(VOCAB.map((t, i) => [t, i]));

function feedSeq(
  mon: BarAnchorMonitor,
  toks: string[],
  startKv = 1,
  opts: { logprob?: number; margin?: number; secondId?: number } = {},
) {
  const events: string[] = [];
  for (let i = 0; i < toks.length; i++) {
    const t = toks[i];
    const id = T2I[t] ?? 9999;
    events.push(
      mon.update(id, t, startKv + i, {
        outLen: startKv + i,
        logprob: opts.logprob ?? -0.1,
        margin: opts.margin ?? 1.0,
        secondId: opts.secondId ?? T2I.rest,
      }),
    );
  }
  return events;
}

describe('exported constants', () => {
  it('exposes frozen BAR_REWIND_DEFAULTS and DUR_BASE_BEATS', () => {
    expect(Object.isFrozen(BAR_REWIND_DEFAULTS)).toBe(true);
    expect(BAR_REWIND_DEFAULTS).toEqual({
      enabled: false,
      maxRewindsPerPage: 3,
      maxBarToks: 64,
      maxLpDrop: 1.8,
      barRestToPitchedMaxLpDrop: 1.0,
      registerJumpSemitones: 24,
    });

    expect(Object.isFrozen(DUR_BASE_BEATS)).toBe(true);
    expect(DUR_BASE_BEATS).toEqual({
      breve: 8.0,
      whole: 4.0,
      half: 2.0,
      quarter: 1.0,
      eighth: 0.5,
      '16th': 0.25,
      '32nd': 0.125,
      '64th': 0.0625,
      '128th': 0.03125,
    });
  });
});

describe('remainingBeatForbiddenIds', () => {
  it('returns empty Set for default args, non-bound msMode, and null/non-finite rem', () => {
    expect(remainingBeatForbiddenIds().size).toBe(0);
    for (const msMode of ['chord', 'grace', 'rest', 'unpitched']) {
      expect(remainingBeatForbiddenIds({ msMode, rem: 0.0, tokenToId: T2I }).size).toBe(0);
    }
    expect(remainingBeatForbiddenIds({ msMode: 'bound', rem: null, tokenToId: T2I }).size).toBe(0);
    expect(remainingBeatForbiddenIds({ msMode: 'bound', rem: undefined, tokenToId: T2I }).size).toBe(0);
    expect(remainingBeatForbiddenIds({ msMode: 'bound', rem: Number.NaN, tokenToId: T2I }).size).toBe(0);
    expect(remainingBeatForbiddenIds({ msMode: 'bound', rem: Infinity, tokenToId: T2I }).size).toBe(0);
  });

  it('forbids all durations, rest, and unpitched when rem < 1/32 - 1e-4', () => {
    const forb = remainingBeatForbiddenIds({ msMode: 'bound', rem: 0.01, tokenToId: T2I });
    for (const d of Object.keys(DUR_BASE_BEATS)) {
      expect(forb.has(T2I[d])).toBe(true);
    }
    expect(forb.has(T2I.rest)).toBe(true);
    expect(forb.has(T2I.unpitched)).toBe(true);

    // Gracefully skips tokens absent from tokenToId
    const partial = remainingBeatForbiddenIds({
      msMode: 'bound',
      rem: 0,
      tokenToId: { quarter: 10 },
    });
    expect(Array.from(partial)).toEqual([10]);
  });

  it('forbids only durations exceeding remaining beats (+1e-4 tolerance)', () => {
    const forb1 = remainingBeatForbiddenIds({ msMode: 'bound', rem: 1.0, tokenToId: T2I });
    expect(forb1.has(T2I.breve)).toBe(true);
    expect(forb1.has(T2I.whole)).toBe(true);
    expect(forb1.has(T2I.half)).toBe(true);
    expect(forb1.has(T2I.quarter)).toBe(false);
    expect(forb1.has(T2I.eighth)).toBe(false);
    expect(forb1.has(T2I.rest)).toBe(false);

    const forbTight = remainingBeatForbiddenIds({ msMode: 'bound', rem: 0.999, tokenToId: T2I });
    expect(forbTight.has(T2I.quarter)).toBe(true);

    const custom = remainingBeatForbiddenIds({
      msMode: 'bound',
      rem: 0.5,
      baseBeats: { long: 2.0, short: 0.25 },
      tokenToId: { long: 1, short: 2 },
    });
    expect(Array.from(custom)).toEqual([1]);
  });
});

describe('BarAnchorMonitor', () => {
  it('constructs with empty/non-array idToToken and looks up token strings by id', () => {
    const emptyMon = new BarAnchorMonitor({ idToToken: null as unknown as string[] });
    expect(emptyMon.idToToken).toEqual([]);
    expect(emptyMon.update(0, null, null)).toBe('normal');

    const mon = new BarAnchorMonitor({ idToToken: VOCAB });
    expect(mon.update(T2I['<bos>'], null, null)).toBe('normal');
    expect(mon.anchor).toBeNull();
    expect(mon.update(99999, undefined, 1)).toBe('normal');
    expect(mon.inLeadingBarHeader).toBe(false);
  });

  it('tracks leading Layer-0 header tokens, <part_name>, <transpose>, <staff-def>, <group>, and <sys>', () => {
    const mon = new BarAnchorMonitor({ idToToken: VOCAB });
    const fsa = {
      tag: 'fsa-1',
      clone() {
        return { tag: 'fsa-1', clone: this.clone };
      },
    };

    expect(mon.update(T2I['<bos>'], '<bos>', 1, { fsa })).toBe('normal');
    expect(mon.anchor?.triggerId).toBe(T2I['<bos>']);
    expect(mon.anchor?.fsaClone?.tag).toBe('fsa-1');

    // <schema>, <group> + GROUP_SYMBOLS, <part>, <staff-def> + lines-5, <part_name>...</text_span>, <transpose> a b
    const hdr = [
      '<schema:full>',
      '<group>',
      'brace',
      '<part>',
      '<staff-def>',
      'lines-5',
      '<part_name>',
      'Violin',
      '</text_span>',
      '<transpose>',
      '0',
      '-2',
      'clef-G-2',
      'key+0',
      'time-4-4',
    ];
    for (let i = 0; i < hdr.length; i++) {
      mon.update(T2I[hdr[i]] ?? 900 + i, hdr[i], i + 2, { fsa });
    }
    expect(mon.inLeadingBarHeader).toBe(true);
    expect(mon.inTextSpan).toBe(false);
    expect(mon.activeTsig).toBe(4.0);
    expect(mon.anchor?.kvLen).toBe(hdr.length + 1);
    expect(mon.anchor?.triggerId).toBe(T2I['time-4-4']);

    // <sys> inside leading header resets sys state and snapshots anchor
    expect(mon.update(T2I['<sys>'], '<sys>', 20)).toBe('sys');
    expect(mon.sysIdx).toBe(1);
    expect(mon.barIdx).toBe(0);
    expect(mon.inLeadingBarHeader).toBe(true);
    expect(mon.anchor?.kvLen).toBe(20);

    // Musical token exits leading header
    expect(mon.update(T2I.quarter, 'quarter', 21)).toBe('normal');
    expect(mon.inLeadingBarHeader).toBe(false);
  });

  it('ignores tokens inside text spans and handles chord/grace/dot/pitch/alteration tokens', () => {
    const mon = new BarAnchorMonitor({ idToToken: VOCAB });
    feedSeq(mon, ['<bos>', '<schema:full>', 'clef-G-2', 'time-4-4']);

    // Text span <dir> ... </text_span> flushes pending event and does not count durations inside
    feedSeq(mon, [
      'quarter', 'C', '4',
      '<dir>', 'quarter', 'whole', '</text_span>',
      // Dotted quarter = 1.5; chord + eighth = 0.5; grace-slash + 16th = 0.25; eighth = 0.5; 16th = 0.25 -> total 4.0
      'quarter', 'dot', 'D', '#', '4', 'a1',
      'chord', 'eighth', 'F', 'bb', '4',
      'grace-slash', '16th', 'G', 'n', '-1',
      'eighth', 'E', '##', '5', 'a-2',
      '16th', 'A', 'b', '3', 'a2',
      'bar',
    ], 10);

    const { reason, errs } = mon.evaluateTriggerA('bar');
    expect(reason).toBeNull();
    expect(errs.meterErr).toBe(0);
    // Pitches recorded on staff 0: C4(60), D#4+a1(64), Fbb4(63), Gn-1(7), E##5+a-2(76), Ab3+a2(58)
    const pitches = mon.curBarPitchesByStaff.get(0)!;
    expect(pitches).toEqual([60, 64, 63, 7, 76, 58]);
  });

  it('handles dot/accidental/alteration no-ops when no pending note exists and all bar-close token variants', () => {
    const barCloseTokens = [
      'bar', '=', 'bar-double', 'bar-light-heavy', 'bar-heavy-light',
      'bar-repeat-right', 'bar-repeat-both', 'bar-dashed', 'bar-dotted', 'bar-none',
    ];
    for (const bt of barCloseTokens) {
      const mon = new BarAnchorMonitor({ idToToken: VOCAB });
      mon.update(0, 'dot', 1); // _pendingDur === 0 -> no-op
      mon.update(0, '#', 2); // _pendingStep === null -> no-op
      mon.update(0, 'a1', 3); // _lastPitchStaff === null -> no-op
      expect(mon.update(T2I[bt], bt, 4)).toBe('bar_close');
    }
  });

  it('tracks invalid time tokens, same-time repeats, and alternating dual-meter parity', () => {
    const mon = new BarAnchorMonitor({ idToToken: VOCAB });
    // Invalid time tokens must be ignored
    for (const bad of ['time-bad', 'time-4', 'time-0-4', 'time-4-0', 'time-4-NaN']) {
      mon.update(1, bad, 1);
    }
    expect(mon.activeTsig).toBeNull();

    // Consecutive identical time signatures do not create altTsigPair
    mon.update(T2I['time-4-4'], 'time-4-4', 2);
    mon.update(T2I['time-4-4'], 'time-4-4', 3);
    expect(mon.activeTsig).toBe(4.0);
    expect(mon.altTsigPair).toBeNull();

    // Non-time token clears _lastWasTime so next time signature sets activeTsig cleanly
    mon.update(T2I['clef-G-2'], 'clef-G-2', 4);

    // Dual-meter: 3/4 immediately followed by 2/4
    mon.update(T2I['time-3-4'], 'time-3-4', 5);
    mon.update(T2I['time-2-4'], 'time-2-4', 6);
    expect(mon.activeTsig).toBe(3.0);
    expect(mon.altTsigPair).toEqual([3.0, 2.0]);

    // Snapshot & restore while altTsigPair is set
    const altSnap = mon.snapshotAnchor({ kvLen: 6, triggerId: T2I['time-2-4'] });
    mon.restoreAnchor(altSnap);
    expect(mon.altTsigPair).toEqual([3.0, 2.0]);

    // Bar 0 in 3/4
    feedSeq(mon, ['half', 'dot', 'C', '4', 'bar'], 7);
    expect(mon.evaluateTriggerA('bar').reason).toBeNull();
    mon.commitBarClose('bar', { kvLen: 12, triggerId: T2I.bar });
    expect(mon.activeTsig).toBe(2.0);

    // Bar 1 in 2/4
    feedSeq(mon, ['half', 'C', '4', 'bar'], 13);
    expect(mon.evaluateTriggerA('bar').reason).toBeNull();
    mon.commitBarClose('bar');
    expect(mon.activeTsig).toBe(3.0);
  });

  it('detects meter overfill, non-exempt underfill, and exempt pickup/opening/final underfills', () => {
    const mon = new BarAnchorMonitor({ idToToken: VOCAB });
    feedSeq(mon, ['<bos>', 'time-4-4']);

    // Opening bar (totalBars === 0) underfill is exempt
    feedSeq(mon, ['quarter', 'C', '4', 'bar'], 3);
    expect(mon.evaluateTriggerA('bar').reason).toBeNull();
    mon.commitBarClose('bar', { kvLen: 7, triggerId: T2I.bar });

    // Explicit <pickup> on later bar is exempt
    feedSeq(mon, ['<pickup>', 'quarter', 'C', '4', 'bar'], 8);
    expect(mon.evaluateTriggerA('bar').reason).toBeNull();
    mon.commitBarClose('bar', { kvLen: 13, triggerId: T2I.bar });

    // Final bar-light-heavy underfill is exempt
    feedSeq(mon, ['half', 'C', '4', 'bar-light-heavy'], 14);
    expect(mon.evaluateTriggerA('bar-light-heavy').reason).toBeNull();
    mon.commitBarClose('bar-light-heavy', { kvLen: 18, triggerId: T2I['bar-light-heavy'] });

    // Normal bar underfill -> meter error
    feedSeq(mon, ['half', 'C', '4', 'bar'], 19);
    const under = mon.evaluateTriggerA('bar');
    expect(under.reason).toBe('meter');
    expect(under.errs.meterErr).toBeCloseTo(2.0, 4);
    expect(under.errs.conflictingStaves.has(0)).toBe(true);
    mon.resetBarBuffers();

    // Multi-staff overfill: staff 0 empty (null), staff 1 has 5 beats -> conflictingStaves={1}
    feedSeq(mon, ['<staff>', 'whole', 'C', '4', 'quarter', 'D', '4', 'bar'], 24);
    const over = mon.evaluateTriggerA('bar');
    expect(over.reason).toBe('meter');
    expect(over.errs.meterErr).toBeCloseTo(1.0, 4);
    expect(Array.from(over.errs.conflictingStaves)).toEqual([1]);
  });

  it('detects staff count errors (exempting multirest) and register jump errors (exempting clef changes and <2 pitches)', () => {
    const mon = new BarAnchorMonitor({ idToToken: VOCAB });
    feedSeq(mon, ['<bos>', 'time-4-4']);

    // Bar 0 establishes expectedSysStaves = 2 and staff 0 median MIDI = 60 (C4)
    feedSeq(mon, [
      'half', 'C', '4', 'half', 'C', '4',
      '<staff>',
      'whole', 'C', '3',
      'bar',
    ], 3);
    expect(mon.evaluateTriggerA('bar').reason).toBeNull();
    mon.commitBarClose('bar', { kvLen: 15, triggerId: T2I.bar });
    expect(mon.expectedSysStaves).toBe(2);
    expect(mon.prevBarMedianMidiByStaff.get(0)).toBe(60);
    // Staff 1 had only 1 pitch -> no prevBarMedianMidiByStaff entry
    expect(mon.prevBarMedianMidiByStaff.has(1)).toBe(false);

    // Bar 1 with only 1 staff -> staffErr = 1
    feedSeq(mon, ['whole', 'C', '4', 'bar'], 16);
    const staffTrig = mon.evaluateTriggerA('bar');
    expect(staffTrig.reason).toBe('staff');
    expect(staffTrig.errs.staffErr).toBe(1);
    mon.resetBarBuffers();

    // <multirest> bar with 1 staff -> exempt from staffErr
    feedSeq(mon, ['multirest-4', 'bar'], 20);
    expect(mon.evaluateTriggerA('bar').reason).toBeNull();
    mon.resetBarBuffers();

    // Bar 1 with 2 staves and >= 24 semitone jump on staff 0 (C4=60 -> C6=84) -> register error!
    feedSeq(mon, [
      'half', 'C', '6', 'half', 'C', '6',
      '<staff>',
      'half', 'C', '3', 'half', 'D', '3',
      'bar',
    ], 22);
    const regTrig = mon.evaluateTriggerA('bar');
    expect(regTrig.reason).toBe('register');
    expect(regTrig.errs.maxRegJump).toBe(24);
    mon.resetBarBuffers();

    // Same jump WITH clef change on staff 0 -> exempt!
    feedSeq(mon, [
      'clef-F-4', 'half', 'C', '6', 'half', 'D', '6',
      '<staff>',
      'half', 'C', '3', 'half', 'D', '3',
      'bar',
    ], 32);
    expect(mon.evaluateTriggerA('bar').reason).toBeNull();
  });

  it('snapshots and restores anchors safely (including null anchor and fsa without clone)', () => {
    const mon = new BarAnchorMonitor({ idToToken: VOCAB });
    expect(mon.restoreAnchor(null)).toBeNull();

    const snapNoFsa = mon.snapshotAnchor({ kvLen: 5, triggerId: 1, fsa: {} });
    expect(snapNoFsa.fsaClone).toBeNull();
    expect(mon.restoreAnchor(snapNoFsa)).toBeNull();

    const fakeFsa = {
      id: 42,
      clone() {
        return { id: 42, clone: this.clone };
      },
    };
    mon.barIdx = 3;
    mon.totalBars = 7;
    const snapWithFsa = mon.snapshotAnchor({ kvLen: 12, outLen: 10, triggerId: 2, fsa: fakeFsa });
    mon.barIdx = 99;
    mon.totalBars = 99;
    const restoredFsa = mon.restoreAnchor(snapWithFsa);
    expect(restoredFsa?.id).toBe(42);
    expect(mon.barIdx).toBe(3);
    expect(mon.totalBars).toBe(7);
  });
});

describe('runBarKvRewind', () => {
  it('handles missing rolloutFn, clears pendingDrafts, and flags printed_meter_mismatch only when meterErr > 1e-3', async () => {
    const mon = new BarAnchorMonitor({ idToToken: VOCAB });
    mon.sysIdx = 1;
    mon.barIdx = 2;
    mon.totalBars = 5;
    const drafts = [1, 2, 3];

    const resMeter = await runBarKvRewind({
      monitor: mon,
      anchor: { kvLen: 10 },
      failedBarIds: [T2I.half, T2I.bar],
      failedRawLp: -1.0,
      failedErrs: { meterErr: 2.0, staffErr: 0, maxRegJump: 0, conflictingStaves: new Set([0]) },
      rolloutFn: null,
      pendingDrafts: drafts,
    });
    expect(drafts).toEqual([]);
    expect(resMeter).toEqual({
      accepted: false,
      tokens: [T2I.half, T2I.bar],
      flaggedMeasures: [
        {
          system_index: 1,
          bar_in_system: 2,
          measure: 6,
          meter_err: 2,
          flags: ['printed_meter_mismatch'],
        },
      ],
    });

    const resStaffOnly = await runBarKvRewind({
      monitor: mon,
      anchor: { kvLen: 10 },
      failedBarIds: [99999, T2I.bar],
      failedRawLp: -1.0,
      failedErrs: null as unknown as undefined,
      rolloutFn: async () => ({
        ids: [99999, T2I.bar],
        rawLp: -5.0,
        errs: { meterErr: 1, staffErr: 0, maxRegJump: 0 },
      }),
      pendingDrafts: null,
    });
    expect(resStaffOnly.accepted).toBe(false);
    expect(resStaffOnly.flaggedMeasures).toEqual([]);
  });

  it('skips kvRestorePrefillFn when winning rollout is last in-place (Rollout #1 alone or Rollout #2)', async () => {
    const mon = new BarAnchorMonitor({ idToToken: VOCAB });
    // Populate curBarMargins with no valid margin (<0 secondId or Infinity) -> only Rollout #1 runs
    mon.curBarMargins = [Infinity, 0.2];
    mon.curBarSecondIds = [T2I.quarter, -1];

    const kvRestore = vi.fn();
    const r1Toks = [T2I.whole, T2I.C, T2I['4'], T2I.bar];
    const rolloutFn = vi.fn(async ({ mode }) => {
      expect(mode).toBe('ban_failed');
      return { ids: r1Toks, rawLp: -1.2, errs: { meterErr: 0, staffErr: 0, maxRegJump: 0 } };
    });

    const res = await runBarKvRewind({
      monitor: mon,
      anchor: { kvLen: 5 },
      failedBarIds: [T2I.half, T2I.bar],
      failedRawLp: -0.5,
      failedErrs: { meterErr: 2.0 },
      rolloutFn,
      kvRestorePrefillFn: kvRestore,
    });
    expect(res.accepted).toBe(true);
    expect(res.tokens).toEqual(r1Toks);
    expect(rolloutFn).toHaveBeenCalledTimes(1);
    expect(kvRestore).not.toHaveBeenCalled();

    // Now test Rollout #2 winning -> also last in-place -> kvRestore not called
    mon.curBarMargins = [0.5, 0.05];
    mon.curBarSecondIds = [T2I.half, T2I.whole];
    const r2Toks = [T2I.whole, T2I.D, T2I['4'], T2I.bar];
    const rolloutBoth = vi.fn(async ({ mode, forceIdx, forceTokenId }) => {
      if (mode === 'ban_failed') {
        return { ids: r1Toks, rawLp: -1.5, errs: { meterErr: 0, staffErr: 0, maxRegJump: 0 } };
      }
      expect(forceIdx).toBe(1);
      expect(forceTokenId).toBe(T2I.whole);
      return { ids: r2Toks, rawLp: -0.8, errs: { meterErr: 0, staffErr: 0, maxRegJump: 0 } };
    });

    const res2 = await runBarKvRewind({
      monitor: mon,
      anchor: { kvLen: 5 },
      failedBarIds: [T2I.half, T2I.bar],
      failedRawLp: -0.5,
      failedErrs: { meterErr: 2.0 },
      rolloutFn: rolloutBoth,
      kvRestorePrefillFn: kvRestore,
    });
    expect(res2.accepted).toBe(true);
    expect(res2.tokens).toEqual(r2Toks);
    expect(kvRestore).not.toHaveBeenCalled();
  });

  it('calls kvRestorePrefillFn when Rollout #1 beats Rollout #2 or when all rollouts are rejected', async () => {
    const mon = new BarAnchorMonitor({ idToToken: VOCAB });
    mon.curBarMargins = [0.1];
    mon.curBarSecondIds = [T2I.quarter];

    const kvRestore = vi.fn();
    const r1Toks = [T2I.whole, T2I.C, T2I['4'], T2I.bar];
    const r2Toks = [T2I.half, T2I.C, T2I['4'], T2I.bar];

    // Rollout #1 wins over failing Rollout #2 -> must restore KV for Rollout #1
    const res1 = await runBarKvRewind({
      monitor: mon,
      anchor: { kvLen: 8 },
      failedBarIds: [T2I.half, T2I.bar],
      failedRawLp: -0.5,
      failedErrs: { meterErr: 2.0 },
      rolloutFn: async ({ mode }) =>
        mode === 'ban_failed'
          ? { ids: r1Toks, rawLp: -0.9, errs: { meterErr: 0, staffErr: 0, maxRegJump: 0 } }
          : { ids: r2Toks, rawLp: -0.7, errs: { meterErr: 2.0, staffErr: 0, maxRegJump: 0 } },
      kvRestorePrefillFn: kvRestore,
    });
    expect(res1.accepted).toBe(true);
    expect(kvRestore).toHaveBeenCalledWith({ kvLen: 8 }, r1Toks);

    // All candidates rejected (missing errs / rawLp drop too big) -> must restore failedBarIds
    kvRestore.mockClear();
    const failedIds = [T2I.half, T2I.bar];
    const resFail = await runBarKvRewind({
      monitor: mon,
      anchor: { kvLen: 8 },
      failedBarIds: failedIds,
      failedRawLp: -0.5,
      failedErrs: { meterErr: 2.0 },
      rolloutFn: async ({ mode }) =>
        mode === 'ban_failed' ? {} : { ids: r2Toks, errs: { meterErr: 0, staffErr: 0, maxRegJump: 0 } },
      kvRestorePrefillFn: kvRestore,
    });
    expect(resFail.accepted).toBe(false);
    expect(kvRestore).toHaveBeenCalledWith({ kvLen: 8 }, failedIds);
  });

  it('enforces stricter barRestToPitchedMaxLpDrop when replacing bar-rest with pitched notes without conflictingStaves', async () => {
    const mon = new BarAnchorMonitor({ idToToken: VOCAB });
    const failedBarIds = [T2I['bar-rest'], T2I.bar];
    const pitchedCand = [T2I.whole, T2I.C, T2I['4'], T2I.bar];

    // lpDrop = 1.2 > barRestToPitchedMaxLpDrop (1.0) -> rejected when conflictingStaves is empty
    const rejected = await runBarKvRewind({
      monitor: mon,
      anchor: { kvLen: 4 },
      failedBarIds,
      failedRawLp: -1.0,
      failedErrs: { meterErr: 0, staffErr: 1, maxRegJump: 0, conflictingStaves: new Set() },
      rolloutFn: async () => ({
        ids: pitchedCand,
        rawLp: -2.2,
        errs: { meterErr: 0, staffErr: 0, maxRegJump: 0 },
      }),
    });
    expect(rejected.accepted).toBe(false);

    // lpDrop = 0.8 <= 1.0 -> accepted!
    const accepted = await runBarKvRewind({
      monitor: mon,
      anchor: { kvLen: 4 },
      failedBarIds,
      failedRawLp: -1.0,
      failedErrs: { meterErr: 0, staffErr: 1, maxRegJump: 0, conflictingStaves: new Set() },
      rolloutFn: async () => ({
        ids: pitchedCand,
        rawLp: -1.8,
        errs: { meterErr: 0, staffErr: 0, maxRegJump: 0 },
      }),
    });
    expect(accepted.accepted).toBe(true);
  });
});
