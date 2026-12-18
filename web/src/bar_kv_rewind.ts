/**
 * Zero-dependency JS parity port of `tmp-train/mvd/bar_kv_rewind.py`
 * (Layer-3 Intra-Batch MTP-4 Bar-Local Rewind + T=4-Safe KV-Restore Prefill).
 *
 * Pure ES module usable from both `web/worker.js` / `web/v2_runtime.js` and Node.js tests.
 */

export interface BarRewindConfig {
  enabled: boolean;
  maxRewindsPerPage: number;
  maxBarToks: number;
  maxLpDrop: number;
  barRestToPitchedMaxLpDrop: number;
  registerJumpSemitones: number;
}

export interface RemainingBeatForbiddenIdsOptions {
  msMode?: string;
  rem?: number | null;
  baseBeats?: Readonly<Record<string, number>>;
  tokenToId?: Readonly<Record<string, number>>;
}

export interface FsaLike {
  clone(): FsaLike;
}

export interface BarAnchor {
  kvLen: number;
  outLen: number;
  triggerId: number;
  fsaClone: FsaLike | null;
  barIdx: number;
  totalBars: number;
  sysIdx: number;
  expectedSysStaves: number | null;
  activeTsig: number | null;
  altTsigPair: [number, number] | null;
  altParity: number;
  prevBarMedianMidiByStaff: Map<number, number>;
}

export interface BarErrors {
  meterErr: number;
  staffErr: number;
  maxRegJump: number;
  nStaves: number;
  conflictingStaves: Set<number>;
}

export type BarUpdateKind = 'bar_close' | 'sys' | 'normal';

export interface BarTriggerEvaluation {
  reason: 'meter' | 'staff' | 'register' | null;
  errs: BarErrors;
}

export interface BarAnchorMonitorOptions {
  idToToken?: readonly string[];
  cfg?: Partial<BarRewindConfig>;
}

export interface BarMonitorSnapshotOptions {
  kvLen?: number;
  outLen?: number;
  triggerId?: number;
  fsa?: FsaLike | null;
}

export interface BarMonitorUpdateOptions {
  outLen?: number | null;
  fsa?: FsaLike | null;
  logprob?: number;
  margin?: number;
  secondId?: number;
}

export interface CommitBarCloseOptions {
  kvLen?: number | null;
  outLen?: number | null;
  triggerId?: number | null;
  fsa?: FsaLike | null;
}

export interface RolloutContext {
  mode: 'ban_failed' | 'force_top2_margin';
  anchor: BarAnchor;
  failedBarIds: number[];
  conflictingStaves?: Set<number>;
  forceIdx?: number;
  forceTokenId?: number;
}

export interface RolloutCandidate {
  ids: number[];
  rawLp: number;
  errs?: Partial<BarErrors>;
}

export interface FlaggedMeasure {
  system_index: number;
  bar_in_system: number;
  measure: number;
  meter_err: number;
  flags: string[];
}

export interface RunBarKvRewindOptions {
  monitor: BarAnchorMonitor;
  anchor: BarAnchor;
  failedBarIds: number[];
  failedRawLp: number;
  failedErrs?: Partial<BarErrors> | null;
  rolloutFn?: ((ctx: RolloutContext) => Promise<RolloutCandidate | null | undefined> | RolloutCandidate | null | undefined) | null;
  kvRestorePrefillFn?: ((anchor: BarAnchor, tokenIds: number[]) => Promise<void> | void) | null;
  pendingDrafts?: unknown[] | null;
  cfg?: Partial<BarRewindConfig>;
}

export interface RunBarKvRewindResult {
  accepted: boolean;
  tokens: number[];
  flaggedMeasures: FlaggedMeasure[];
}

export const BAR_REWIND_DEFAULTS: Readonly<BarRewindConfig> = Object.freeze({
  enabled: false,
  maxRewindsPerPage: 3,
  maxBarToks: 64,
  maxLpDrop: 1.8,
  barRestToPitchedMaxLpDrop: 1.0,
  registerJumpSemitones: 24,
});

export const DUR_BASE_BEATS: Readonly<Record<string, number>> = Object.freeze({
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

const STEP_TO_SEMITONE: Readonly<Record<string, number>> = Object.freeze({
  C: 0,
  D: 2,
  E: 4,
  F: 5,
  G: 7,
  A: 9,
  B: 11,
});

const ACC_TO_SEMITONE: Readonly<Record<string, number>> = Object.freeze({
  '#': 1,
  '##': 2,
  b: -1,
  bb: -2,
  n: 0,
});

const ALTER_TO_SEMITONE: Readonly<Record<string, number>> = Object.freeze({
  'a-2': -2,
  'a-1': -1,
  a1: 1,
  a2: 2,
});

const GROUP_SYMBOLS = new Set(['brace', 'bracket', 'square', 'line', 'none']);
const TEXT_SPAN_OPEN_SET = new Set([
  '<sys_lyr>', '<harm>', '<tempo>', '<dir>', '<reh>', '<fb>', '<part_name>',
]);
const BAR_CLOSE_TOKENS = new Set([
  'bar', '=', 'bar-double', 'bar-light-heavy', 'bar-heavy-light',
  'bar-repeat-right', 'bar-repeat-both', 'bar-dashed', 'bar-dotted', 'bar-none',
]);

function beatsOfTimeTok(tok: string): number | null {
  if (typeof tok !== 'string' || !tok.startsWith('time-')) return null;
  const parts = tok.split('-');
  if (parts.length !== 3) return null;
  const b = Number(parts[1]);
  const t = Number(parts[2]);
  if (!Number.isFinite(b) || !Number.isFinite(t) || b <= 0 || t <= 0) return null;
  return (b * 4.0) / t;
}

/**
 * Return the Set of forbidden token IDs given active `msMode` and remaining beats `rem`.
 *
 * Mirrors `_remaining_beat_forbidden_ids` in `bar_kv_rewind.py`:
 *  - When `msMode` is `'chord'`, `'grace'`, `'rest'`, or `'unpitched'`, returns an empty Set
 *    so `allowed \ forb` never deadlocks on the following duration token.
 *  - When `msMode` is not in those modes and `rem < 0.03125 - 1e-4`, forbids `'rest'` and
 *    `'unpitched'` alongside all base duration tokens.
 */
export function remainingBeatForbiddenIds({
  msMode = 'bound',
  rem = null,
  baseBeats = DUR_BASE_BEATS,
  tokenToId = {},
}: RemainingBeatForbiddenIdsOptions = {}): Set<number> {
  const forb = new Set<number>();
  if (msMode === 'chord' || msMode === 'grace' || msMode === 'rest' || msMode === 'unpitched') {
    return forb;
  }
  if (rem === null || rem === undefined || !Number.isFinite(rem)) {
    return forb;
  }
  if (rem < 0.03125 - 1e-4) {
    for (const dTok of Object.keys(baseBeats)) {
      if (tokenToId[dTok] !== undefined) forb.add(tokenToId[dTok]);
    }
    if (tokenToId.rest !== undefined) forb.add(tokenToId.rest);
    if (tokenToId.unpitched !== undefined) forb.add(tokenToId.unpitched);
    return forb;
  }
  for (const [dTok, beats] of Object.entries(baseBeats)) {
    if (beats > rem + 1e-4 && tokenToId[dTok] !== undefined) {
      forb.add(tokenToId[dTok]);
    }
  }
  return forb;
}

/**
 * Incremental O(1) BarAnchorMonitor with `inLeadingBarHeader` boundary tracking,
 * alternating dual-meter parity, conflicting-staff tracking, and `<multirest>` exemptions.
 */
export class BarAnchorMonitor {
  idToToken: readonly string[];
  tokenToId: Record<string, number>;
  cfg: BarRewindConfig;

  barIdx = 0;
  totalBars = 0;
  sysIdx = 0;
  expectedSysStaves: number | null = null;
  prevBarMedianMidiByStaff = new Map<number, number>();

  // Leading Layer-0 header tracking
  inLeadingBarHeader = true;
  anchor: BarAnchor | null = null;
  _pendingTransposeArgs = 0;
  _inPartNameSpan = false;
  _afterStaffDef = false;
  _afterGroup = false;
  inTextSpan = false;

  // Active time-sig + alternating dual-meter tracking
  activeTsig: number | null = null;
  altTsigPair: [number, number] | null = null;
  altParity = 0;
  _lastWasTime = false;

  curBarHasPickup = false;
  curBarIsMultirest = false;
  curBarStaves = 1;
  curBarIds: number[] = [];
  curBarToks: string[] = [];
  curBarLogprobs: number[] = [];
  curBarMargins: number[] = [];
  curBarSecondIds: number[] = [];
  curBarClefChanged = new Set<number>();
  curBarPitchesByStaff = new Map<number, number[]>();
  curBarCompletedStaffBeats: Array<number | null> = [];
  conflictingStaves = new Set<number>();

  _curStaffBeats = 0.0;
  _curStaffHasExplicitEvent = false;
  _pendingDur = 0.0;
  _pendingStep: string | null = null;
  _pendingAcc = 0;
  _lastPitchStaff: number | null = null;
  _inChord = false;
  _inGrace = false;

  constructor({ idToToken = [], cfg = {} }: BarAnchorMonitorOptions = {}) {
    this.idToToken = Array.isArray(idToToken) ? idToToken : [];
    this.tokenToId = Object.create(null) as Record<string, number>;
    for (let i = 0; i < this.idToToken.length; i++) {
      this.tokenToId[this.idToToken[i]] = i;
    }
    this.cfg = { ...BAR_REWIND_DEFAULTS, ...cfg };

    this.resetBarBuffers();
  }

  resetBarBuffers(): void {
    this.curBarHasPickup = false;
    this.curBarIsMultirest = false;
    this.curBarStaves = 1;
    this.curBarIds = [];
    this.curBarToks = [];
    this.curBarLogprobs = [];
    this.curBarMargins = [];
    this.curBarSecondIds = [];
    this.curBarClefChanged = new Set<number>();
    this.curBarPitchesByStaff = new Map<number, number[]>();
    this.curBarCompletedStaffBeats = [];
    this.conflictingStaves = new Set<number>();

    this._curStaffBeats = 0.0;
    this._curStaffHasExplicitEvent = false;
    this._pendingDur = 0.0;
    this._pendingStep = null;
    this._pendingAcc = 0;
    this._lastPitchStaff = null;
    this._inChord = false;
    this._inGrace = false;
  }

  snapshotAnchor({ kvLen, outLen = kvLen, triggerId, fsa = null }: BarMonitorSnapshotOptions = {}): BarAnchor {
    return {
      kvLen: Number(kvLen),
      outLen: Number(outLen),
      triggerId: Number(triggerId),
      fsaClone: fsa && typeof fsa.clone === 'function' ? fsa.clone() : null,
      barIdx: this.barIdx,
      totalBars: this.totalBars,
      sysIdx: this.sysIdx,
      expectedSysStaves: this.expectedSysStaves,
      activeTsig: this.activeTsig,
      altTsigPair: this.altTsigPair ? [...this.altTsigPair] : null,
      altParity: this.altParity,
      prevBarMedianMidiByStaff: new Map(this.prevBarMedianMidiByStaff),
    };
  }

  restoreAnchor(anchor: BarAnchor | null | undefined): FsaLike | null {
    if (!anchor) return null;
    this.barIdx = anchor.barIdx;
    this.totalBars = anchor.totalBars;
    this.sysIdx = anchor.sysIdx;
    this.expectedSysStaves = anchor.expectedSysStaves;
    this.activeTsig = anchor.activeTsig;
    this.altTsigPair = anchor.altTsigPair ? [...anchor.altTsigPair] : null;
    this.altParity = anchor.altParity;
    this.prevBarMedianMidiByStaff = new Map(anchor.prevBarMedianMidiByStaff);
    this.resetBarBuffers();
    return anchor.fsaClone && typeof anchor.fsaClone.clone === 'function'
      ? anchor.fsaClone.clone()
      : null;
  }

  _flushPendingEvent(): void {
    if (this._pendingDur > 0 && !this._inChord && !this._inGrace) {
      this._curStaffBeats += this._pendingDur;
      this._curStaffHasExplicitEvent = true;
    }
    this._pendingDur = 0.0;
    this._inChord = false;
    this._inGrace = false;
  }

  /**
   * Incremental token update (also used inside per-j MTP-4 verification loops).
   * Returns `'bar_close'`, `'sys'`, or `'normal'`.
   */
  update(
    tokId: number,
    tokStr: string | null = null,
    kvLen: number | null = null,
    { outLen = null, fsa = null, logprob = 0.0, margin = Infinity, secondId = -1 }: BarMonitorUpdateOptions = {},
  ): BarUpdateKind {
    const tok = tokStr !== null && tokStr !== undefined ? String(tokStr) : (this.idToToken[tokId] ?? '');
    const effKv = kvLen !== null && kvLen !== undefined ? Number(kvLen) : 0;
    const effOut = outLen !== null && outLen !== undefined ? Number(outLen) : effKv;

    if (tok === '<bos>') {
      this.inLeadingBarHeader = true;
      this._pendingTransposeArgs = 0;
      this._inPartNameSpan = false;
      this._afterStaffDef = false;
      this._afterGroup = false;
      if (kvLen !== null && kvLen !== undefined) {
        this.anchor = this.snapshotAnchor({ kvLen: effKv, outLen: effOut, triggerId: tokId, fsa });
      }
      return 'normal';
    }

    let shouldSnapshotHdr = false;
    if (this.inLeadingBarHeader) {
      if (this._inPartNameSpan) {
        if (tok === '</text_span>') {
          this._inPartNameSpan = false;
          shouldSnapshotHdr = true;
        }
      } else if (this._pendingTransposeArgs > 0) {
        this._pendingTransposeArgs -= 1;
        if (this._pendingTransposeArgs === 0) {
          shouldSnapshotHdr = true;
        }
      } else if (tok === '<part_name>') {
        this._inPartNameSpan = true;
        this._afterStaffDef = false;
        this._afterGroup = false;
      } else if (tok === '<transpose>') {
        this._pendingTransposeArgs = 2;
        this._afterStaffDef = false;
        this._afterGroup = false;
      } else if (
        tok.startsWith('<schema:') ||
        tok.startsWith('clef-') ||
        tok.startsWith('key') ||
        tok.startsWith('time-') ||
        tok === '<part>'
      ) {
        this._afterStaffDef = false;
        this._afterGroup = false;
        shouldSnapshotHdr = true;
      } else if (tok === '<staff-def>') {
        this._afterStaffDef = true;
        this._afterGroup = false;
        shouldSnapshotHdr = true;
      } else if (this._afterStaffDef && tok.startsWith('lines-')) {
        this._afterStaffDef = false;
        shouldSnapshotHdr = true;
      } else if (tok === '<group>') {
        this._afterGroup = true;
        this._afterStaffDef = false;
        shouldSnapshotHdr = true;
      } else if (this._afterGroup && GROUP_SYMBOLS.has(tok)) {
        this._afterGroup = false;
        shouldSnapshotHdr = true;
      } else if (tok === '<sys>') {
        shouldSnapshotHdr = true;
      } else {
        this.inLeadingBarHeader = false;
        this._afterStaffDef = false;
        this._afterGroup = false;
      }
    }

    if (this.inTextSpan) {
      if (tok === '</text_span>') {
        this.inTextSpan = false;
      }
      this.curBarIds.push(tokId);
      this.curBarToks.push(tok);
      this.curBarLogprobs.push(logprob);
      this.curBarMargins.push(margin);
      this.curBarSecondIds.push(secondId);
      if (shouldSnapshotHdr && kvLen !== null && kvLen !== undefined) {
        this.anchor = this.snapshotAnchor({ kvLen: effKv, outLen: effOut, triggerId: tokId, fsa });
      }
      return 'normal';
    }

    if (TEXT_SPAN_OPEN_SET.has(tok)) {
      this._flushPendingEvent();
      this.inTextSpan = true;
      this._lastWasTime = false;
      this.curBarIds.push(tokId);
      this.curBarToks.push(tok);
      this.curBarLogprobs.push(logprob);
      this.curBarMargins.push(margin);
      this.curBarSecondIds.push(secondId);
      return 'normal';
    }

    if (tok === '<sys>') {
      this._flushPendingEvent();
      this.sysIdx += 1;
      this.barIdx = 0;
      this.expectedSysStaves = null;
      this.inLeadingBarHeader = true;
      this._pendingTransposeArgs = 0;
      this._inPartNameSpan = false;
      this._afterStaffDef = false;
      this._afterGroup = false;
      this._lastWasTime = false;
      this.resetBarBuffers();
      if (kvLen !== null && kvLen !== undefined) {
        this.anchor = this.snapshotAnchor({ kvLen: effKv, outLen: effOut, triggerId: tokId, fsa });
      }
      return 'sys';
    }

    if (tok.startsWith('time-')) {
      const b = beatsOfTimeTok(tok);
      if (b !== null) {
        if (this._lastWasTime && this.activeTsig !== null && Math.abs(b - this.activeTsig) > 1e-6) {
          this.altTsigPair = [this.activeTsig, b];
          this.altParity = 0;
        } else {
          this.activeTsig = b;
          this.altTsigPair = null;
          this.altParity = 0;
        }
        this._lastWasTime = true;
      }
    } else {
      this._lastWasTime = false;
    }

    const stIdx = this.curBarStaves - 1;
    if (tok === '<pickup>') {
      this.curBarHasPickup = true;
    } else if (tok === '<multirest>' || tok.startsWith('multirest-')) {
      this.curBarIsMultirest = true;
    } else if (tok.startsWith('clef-')) {
      this.curBarClefChanged.add(stIdx);
    } else if (tok === '<staff>') {
      this._flushPendingEvent();
      this.curBarCompletedStaffBeats.push(this._curStaffHasExplicitEvent ? this._curStaffBeats : null);
      this._curStaffBeats = 0.0;
      this._curStaffHasExplicitEvent = false;
      this.curBarStaves += 1;
    } else if (tok === 'chord' || tok === '<chord>') {
      this._flushPendingEvent();
      this._inChord = true;
    } else if (tok === 'grace' || tok === 'grace-slash') {
      this._flushPendingEvent();
      this._inGrace = true;
    } else if (DUR_BASE_BEATS[tok] !== undefined) {
      this._flushPendingEvent();
      this._pendingDur = DUR_BASE_BEATS[tok];
    } else if (tok === 'dot' && this._pendingDur > 0) {
      this._pendingDur *= 1.5;
    } else if (STEP_TO_SEMITONE[tok] !== undefined) {
      this._pendingStep = tok;
      this._pendingAcc = 0;
      this._lastPitchStaff = null;
    } else if (ACC_TO_SEMITONE[tok] !== undefined && this._pendingStep !== null) {
      this._pendingAcc = ACC_TO_SEMITONE[tok];
    } else if ((/^[0-9]$/.test(tok) || tok === '-1') && this._pendingStep !== null) {
      const midi = 12 * (Number(tok) + 1) + STEP_TO_SEMITONE[this._pendingStep] + this._pendingAcc;
      let plist = this.curBarPitchesByStaff.get(stIdx);
      if (!plist) {
        plist = [];
        this.curBarPitchesByStaff.set(stIdx, plist);
      }
      plist.push(midi);
      this._pendingStep = null;
      this._pendingAcc = 0;
      this._lastPitchStaff = stIdx;
    } else if (ALTER_TO_SEMITONE[tok] !== undefined && this._lastPitchStaff !== null) {
      const arr = this.curBarPitchesByStaff.get(this._lastPitchStaff);
      if (arr && arr.length > 0) arr[arr.length - 1] += ALTER_TO_SEMITONE[tok];
      this._lastPitchStaff = null;
    }

    this.curBarIds.push(tokId);
    this.curBarToks.push(tok);
    this.curBarLogprobs.push(logprob);
    this.curBarMargins.push(margin);
    this.curBarSecondIds.push(secondId);

    if (shouldSnapshotHdr && kvLen !== null && kvLen !== undefined) {
      this.anchor = this.snapshotAnchor({ kvLen: effKv, outLen: effOut, triggerId: tokId, fsa });
    }

    if (BAR_CLOSE_TOKENS.has(tok)) {
      this._flushPendingEvent();
      return 'bar_close';
    }
    return 'normal';
  }

  computeBarErrors(barTok = 'bar'): BarErrors {
    const allStaffBeats: Array<number | null> = [
      ...this.curBarCompletedStaffBeats,
      this._curStaffHasExplicitEvent ? this._curStaffBeats : null,
    ];
    let meterErr = 0.0;
    const conflictingStaves = new Set<number>();
    const ts = this.activeTsig;
    if (ts !== null && ts > 0) {
      for (let s = 0; s < allStaffBeats.length; s++) {
        const b = allStaffBeats[s];
        if (b === null || b <= 1e-4) continue;
        const isExemptUnderfill =
          this.curBarHasPickup ||
          (this.totalBars === 0 && b < ts - 1e-3) ||
          (barTok === 'bar-light-heavy' && b < ts - 1e-3);
        const diff = b - ts;
        let stErr = 0.0;
        if (diff > 0.05) stErr += Math.abs(diff);
        else if (diff < -0.05 && !isExemptUnderfill) stErr += Math.abs(diff);
        if (stErr > 1e-3) {
          conflictingStaves.add(s);
          meterErr += stErr;
        }
      }
    }
    this.conflictingStaves = conflictingStaves;

    let staffErr = 0.0;
    if (
      !this.curBarIsMultirest &&
      this.expectedSysStaves !== null &&
      this.curBarStaves !== this.expectedSysStaves
    ) {
      staffErr = Math.abs(this.curBarStaves - this.expectedSysStaves);
    }

    let maxRegJump = 0.0;
    for (const [stIdx, plist] of this.curBarPitchesByStaff.entries()) {
      if (this.curBarClefChanged.has(stIdx) || plist.length < 2) continue;
      const prevMed = this.prevBarMedianMidiByStaff.get(stIdx);
      if (prevMed === undefined) continue;
      const sorted = [...plist].sort((a, b) => a - b);
      const curMed = sorted[sorted.length >> 1];
      const jump = Math.abs(curMed - prevMed);
      if (jump > maxRegJump) maxRegJump = jump;
    }

    return {
      meterErr,
      staffErr,
      maxRegJump,
      nStaves: this.curBarStaves,
      conflictingStaves,
    };
  }

  evaluateTriggerA(barTok = 'bar'): BarTriggerEvaluation {
    const errs = this.computeBarErrors(barTok);
    if (errs.meterErr > 1e-3) return { reason: 'meter', errs };
    if (errs.staffErr > 0) return { reason: 'staff', errs };
    if (errs.maxRegJump >= this.cfg.registerJumpSemitones) return { reason: 'register', errs };
    return { reason: null, errs };
  }

  commitBarClose(
    barTok = 'bar',
    { kvLen = null, outLen = null, triggerId = null, fsa = null }: CommitBarCloseOptions = {},
  ): void {
    void barTok;
    if (!this.curBarIsMultirest && this.expectedSysStaves === null && this.curBarIds.length > 1) {
      this.expectedSysStaves = this.curBarStaves;
    }
    for (const [stIdx, plist] of this.curBarPitchesByStaff.entries()) {
      if (plist.length >= 2) {
        const sorted = [...plist].sort((a, b) => a - b);
        this.prevBarMedianMidiByStaff.set(stIdx, sorted[sorted.length >> 1]);
      }
    }
    if (this.altTsigPair !== null) {
      this.altParity ^= 1;
      this.activeTsig = this.altTsigPair[this.altParity];
    }
    this.barIdx += 1;
    this.totalBars += 1;
    this.resetBarBuffers();
    if (kvLen !== null && kvLen !== undefined && triggerId !== null && triggerId !== undefined) {
      this.anchor = this.snapshotAnchor({
        kvLen,
        outLen: outLen ?? kvLen,
        triggerId,
        fsa,
      });
    }
  }
}

/**
 * Evaluate two candidate bar rollouts (Rollout #1: ban failed bar + conflicting-staff-only
 * `bar-rest`; Rollout #2: force top-2 at smallest top1-vs-top2 margin `t*`) against the
 * acceptance gate (`meterErr === 0 && staffErr === 0 && maxRegJump < 24 && lpDrop <= maxLpDrop`).
 *
 * Also clears `pendingDrafts` whenever a rewind / KV-restore prefill executes so MTP-4
 * never reuses stale draft tokens.
 */
export async function runBarKvRewind({
  monitor,
  anchor,
  failedBarIds,
  failedRawLp,
  failedErrs,
  rolloutFn,
  kvRestorePrefillFn = null,
  pendingDrafts = null,
  cfg = BAR_REWIND_DEFAULTS,
}: RunBarKvRewindOptions): Promise<RunBarKvRewindResult> {
  const effCfg: BarRewindConfig = { ...BAR_REWIND_DEFAULTS, ...cfg };
  const clearDrafts = (): void => {
    if (Array.isArray(pendingDrafts)) pendingDrafts.length = 0;
  };
  clearDrafts();

  const failedToks = failedBarIds.map((id) => monitor.idToToken[id] ?? '');
  const failedHasBarRest = failedToks.includes('bar-rest');
  const conflictingStaves = failedErrs?.conflictingStaves ?? monitor.conflictingStaves ?? new Set<number>();

  // Locate smallest top1-vs-top2 margin index t* for Rollout #2
  let minMarginIdx = -1;
  let minMarginVal = Infinity;
  for (let i = 0; i < monitor.curBarMargins.length; i++) {
    const m = monitor.curBarMargins[i];
    if (Number.isFinite(m) && m < minMarginVal && monitor.curBarSecondIds[i] >= 0) {
      minMarginVal = m;
      minMarginIdx = i;
    }
  }

  interface InternalCandidate extends RolloutCandidate {
    isLastInPlace: boolean;
  }

  const candidates: InternalCandidate[] = [];
  if (typeof rolloutFn === 'function') {
    const r1 = await rolloutFn({
      mode: 'ban_failed',
      anchor,
      failedBarIds,
      conflictingStaves,
    });
    if (r1) candidates.push({ ...r1, isLastInPlace: false });

    if (minMarginIdx >= 0) {
      const r2 = await rolloutFn({
        mode: 'force_top2_margin',
        anchor,
        failedBarIds,
        forceIdx: minMarginIdx,
        forceTokenId: monitor.curBarSecondIds[minMarginIdx],
      });
      if (r2) candidates.push({ ...r2, isLastInPlace: true });
    } else if (candidates.length > 0) {
      candidates[candidates.length - 1].isLastInPlace = true;
    }
  }

  let winner: InternalCandidate | null = null;
  for (const cand of candidates) {
    const cErrs = cand.errs || { meterErr: 1, staffErr: 1, maxRegJump: 99 };
    const winToks = (cand.ids || []).map((id) => monitor.idToToken[id] ?? '');
    const winHasPitched = winToks.some((t) => STEP_TO_SEMITONE[t] !== undefined);
    const maxDrop =
      failedHasBarRest && winHasPitched && conflictingStaves.size === 0
        ? effCfg.barRestToPitchedMaxLpDrop
        : effCfg.maxLpDrop;
    const lpDrop = failedRawLp - (cand.rawLp ?? -Infinity);
    if (
      (cErrs.meterErr ?? 1) <= 1e-3 &&
      (cErrs.staffErr ?? 1) <= 0 &&
      (cErrs.maxRegJump ?? 99) < effCfg.registerJumpSemitones &&
      lpDrop <= maxDrop
    ) {
      if (!winner || cand.rawLp > winner.rawLp) {
        winner = cand;
      }
    }
  }

  if (winner) {
    if (!winner.isLastInPlace && typeof kvRestorePrefillFn === 'function') {
      await kvRestorePrefillFn(anchor, winner.ids);
    }
    clearDrafts();
    return {
      accepted: true,
      tokens: winner.ids,
      flaggedMeasures: [],
    };
  }

  // Rejected: preserve literal failedBarIds; restore KV if rollouts mutated KV in-place
  if (candidates.length > 0 && typeof kvRestorePrefillFn === 'function') {
    await kvRestorePrefillFn(anchor, failedBarIds);
  }
  clearDrafts();
  const flaggedMeasures: FlaggedMeasure[] = [];
  const failedMeterErr = failedErrs?.meterErr ?? 0;
  if (failedMeterErr > 1e-3) {
    flaggedMeasures.push({
      system_index: monitor.sysIdx,
      bar_in_system: monitor.barIdx,
      measure: monitor.totalBars + 1,
      meter_err: Number(failedMeterErr.toFixed(4)),
      flags: ['printed_meter_mismatch'],
    });
  }
  return {
    accepted: false,
    tokens: failedBarIds,
    flaggedMeasures,
  };
}
