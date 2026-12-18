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
export declare const BAR_REWIND_DEFAULTS: Readonly<BarRewindConfig>;
export declare const DUR_BASE_BEATS: Readonly<Record<string, number>>;
/**
 * Return the Set of forbidden token IDs given active `msMode` and remaining beats `rem`.
 *
 * Mirrors `_remaining_beat_forbidden_ids` in `bar_kv_rewind.py`:
 *  - When `msMode` is `'chord'`, `'grace'`, `'rest'`, or `'unpitched'`, returns an empty Set
 *    so `allowed \ forb` never deadlocks on the following duration token.
 *  - When `msMode` is not in those modes and `rem < 0.03125 - 1e-4`, forbids `'rest'` and
 *    `'unpitched'` alongside all base duration tokens.
 */
export declare function remainingBeatForbiddenIds({ msMode, rem, baseBeats, tokenToId, }?: RemainingBeatForbiddenIdsOptions): Set<number>;
/**
 * Incremental O(1) BarAnchorMonitor with `inLeadingBarHeader` boundary tracking,
 * alternating dual-meter parity, conflicting-staff tracking, and `<multirest>` exemptions.
 */
export declare class BarAnchorMonitor {
    idToToken: readonly string[];
    tokenToId: Record<string, number>;
    cfg: BarRewindConfig;
    barIdx: number;
    totalBars: number;
    sysIdx: number;
    expectedSysStaves: number | null;
    prevBarMedianMidiByStaff: Map<number, number>;
    inLeadingBarHeader: boolean;
    anchor: BarAnchor | null;
    _pendingTransposeArgs: number;
    _inPartNameSpan: boolean;
    _afterStaffDef: boolean;
    _afterGroup: boolean;
    inTextSpan: boolean;
    activeTsig: number | null;
    altTsigPair: [number, number] | null;
    altParity: number;
    _lastWasTime: boolean;
    curBarHasPickup: boolean;
    curBarIsMultirest: boolean;
    curBarStaves: number;
    curBarIds: number[];
    curBarToks: string[];
    curBarLogprobs: number[];
    curBarMargins: number[];
    curBarSecondIds: number[];
    curBarClefChanged: Set<number>;
    curBarPitchesByStaff: Map<number, number[]>;
    curBarCompletedStaffBeats: Array<number | null>;
    conflictingStaves: Set<number>;
    _curStaffBeats: number;
    _curStaffHasExplicitEvent: boolean;
    _pendingDur: number;
    _pendingStep: string | null;
    _pendingAcc: number;
    _lastPitchStaff: number | null;
    _inChord: boolean;
    _inGrace: boolean;
    constructor({ idToToken, cfg }?: BarAnchorMonitorOptions);
    resetBarBuffers(): void;
    snapshotAnchor({ kvLen, outLen, triggerId, fsa }?: BarMonitorSnapshotOptions): BarAnchor;
    restoreAnchor(anchor: BarAnchor | null | undefined): FsaLike | null;
    _flushPendingEvent(): void;
    /**
     * Incremental token update (also used inside per-j MTP-4 verification loops).
     * Returns `'bar_close'`, `'sys'`, or `'normal'`.
     */
    update(tokId: number, tokStr?: string | null, kvLen?: number | null, { outLen, fsa, logprob, margin, secondId }?: BarMonitorUpdateOptions): BarUpdateKind;
    computeBarErrors(barTok?: string): BarErrors;
    evaluateTriggerA(barTok?: string): BarTriggerEvaluation;
    commitBarClose(barTok?: string, { kvLen, outLen, triggerId, fsa }?: CommitBarCloseOptions): void;
}
/**
 * Evaluate two candidate bar rollouts (Rollout #1: ban failed bar + conflicting-staff-only
 * `bar-rest`; Rollout #2: force top-2 at smallest top1-vs-top2 margin `t*`) against the
 * acceptance gate (`meterErr === 0 && staffErr === 0 && maxRegJump < 24 && lpDrop <= maxLpDrop`).
 *
 * Also clears `pendingDrafts` whenever a rewind / KV-restore prefill executes so MTP-4
 * never reuses stale draft tokens.
 */
export declare function runBarKvRewind({ monitor, anchor, failedBarIds, failedRawLp, failedErrs, rolloutFn, kvRestorePrefillFn, pendingDrafts, cfg, }: RunBarKvRewindOptions): Promise<RunBarKvRewindResult>;
