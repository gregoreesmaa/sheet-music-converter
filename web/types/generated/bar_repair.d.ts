/**
 * Standalone browser-native OMR inference repair & post-decode sanitizer
 * (`web/bar_repair.js`, pure ES module, zero external deps).
 *
 * Works identically in Browser Web Workers and Node.js (`node --test`).
 *
 * Mirrors:
 *  - `tmp-train/mvd/bar_zoom_repair.py`: exact rational broken-bar detection,
 *    high-res system-band crop, single-bar splice with strict meter & sibling
 *    preservation, and grouped per-system high-res re-decode orchestration.
 *  - `tmp-train/mvd/bar_kv_rewind.py` & `tmp-train/mvd/text_decode_guards.py`:
 *    post-`bar-light-heavy` hallucinated `loop_1bar` truncation and `<sys_lyr>`
 *    OOB `@nidx >= curSysNoteCount`, duplicate-verse `v=N`, and bare monotonic
 *    `@0 @1 @2 ...` counting-loop trimming.
 */
export interface Rational {
    num: number;
    den: number;
}
export type TokenStreamInput = readonly string[] | string;
export type PixelBuffer = Uint8Array | Uint8ClampedArray;
export type SysYNormInput = number | readonly number[] | Float32Array | Float64Array | Int32Array;
export interface BeatEval {
    hasCheckedVoice: boolean;
    allExact: boolean;
    anyFullOrOver: boolean;
    worstAbsDiff: number;
    worstActual: number | null;
    worstExpected: number | null;
    worstReason: 'underfill' | 'overfill' | null;
}
export interface BrokenMeterBar {
    sysIdx: number;
    barIdx: number;
    tokStart: number;
    tokEnd: number;
    actualBeats: number;
    expectedBeats: number;
    reason: 'underfill' | 'overfill';
}
export interface FindBrokenMeterBarsOptions {
    tol?: number;
}
export interface CropSystemBandHighResOptions {
    targetSpPx?: number;
    estSpPx?: number;
    maxBandW?: number;
    maxBandH?: number;
}
export interface HighResBandCrop {
    rgba: Uint8ClampedArray;
    width: number;
    height: number;
    yRangeNorm: [number, number];
}
export interface SpliceRepairedBarOptions {
    tol?: number;
}
export interface SpliceRepairedBarResult {
    tokens: string[];
    spliced: boolean;
}
export interface NativeRgbaImage {
    rgba: PixelBuffer;
    width: number;
    height: number;
}
export type RepairDecodeBandResult = string[] | string | {
    tokens: string[] | string;
};
export type RepairDecodeBandFn = (band: HighResBandCrop, meta: {
    yRangeNorm: [number, number];
    scaleId: number;
    sysIdx: number;
}) => RepairDecodeBandResult | Promise<RepairDecodeBandResult>;
export interface RepairBrokenBarsOptions {
    estSpPx?: number;
    targetSpPx?: number;
    maxBandW?: number;
    maxBandH?: number;
    maxRepairsPerPage?: number;
    tol?: number;
}
export interface RepairBrokenBarsStats {
    brokenFound: number;
    barsRepaired: number;
    decodeCalls: number;
    systemsCropped: number;
    barsRejected: number;
}
export interface RepairBrokenBarsResult {
    tokens: string[];
    stats: RepairBrokenBarsStats;
}
export interface SanitizeDecodedBekernOptions {
    maxBareMonotonicRun?: number;
}
export interface SanitizeDecodedBekernStats {
    postFinalTruncated: number;
    sysLyrSpansDropped: number;
    sysLyrSpansTrimmed: number;
    dupVersesDropped: number;
}
export interface SanitizeDecodedBekernResult {
    tokens: string[];
    stats: SanitizeDecodedBekernStats;
}
export declare const BEAT_EXACT_TOL = 0.0001;
export declare const DEFAULT_TARGET_SP_PX = 16;
export declare const DEFAULT_EST_SP_PX = 10;
export declare const DEFAULT_MAX_BAND_W = 2048;
export declare const DEFAULT_MAX_BAND_H = 1024;
export declare const DEFAULT_MAX_REPAIRS_PER_PAGE = 3;
/**
 * Compute non-negative integer GCD of `a` and `b`.
 */
export declare function gcd(a: number, b: number): number;
/**
 * Construct a reduced exact rational `{ num, den }` with `den > 0`.
 */
export declare function makeFrac(num: number, den?: number): Rational;
/**
 * Add two exact rationals `a + b`.
 */
export declare function addFrac(a: Rational, b: Rational): Rational;
/**
 * Subtract two exact rationals `a - b`.
 */
export declare function subFrac(a: Rational, b: Rational): Rational;
/**
 * Multiply two exact rationals `a * b`.
 */
export declare function mulFrac(a: Rational, b: Rational): Rational;
/**
 * Exact equality check for two rationals `a === b`.
 */
export declare function eqFrac(a: Rational | null | undefined, b: Rational | null | undefined): boolean;
/**
 * Compare two exact rationals (`< 0`, `0`, `> 0`).
 */
export declare function cmpFrac(a: Rational, b: Rational): number;
/**
 * Convert an exact rational to a floating-point number.
 */
export declare function fracToFloat(f: Rational): number;
/**
 * Parse a `beKern` time-signature token into exact quarter-beat measure duration.
 * Supports `time-B-T` (e.g. `time-4-4` -> `4/1`, `time-6-8` -> `3/1`, `time-5-8` -> `5/2`),
 * `time-B/T`, `time-C` / `time-common` (`4/1`), and `time-C-slash` / `time-cut` (`4/1`).
 * Returns `null` if invalid.
 */
export declare function parseTimeSig(tok: string | null | undefined): Rational | null;
/**
 * Scan decoded `beKern` tokens system-by-system and bar-by-bar for broken meter bars.
 * Exempts `<pickup>`, `<partial_bar>`, opening bar-0 anacrusis underfill,
 * `<multirest>`, and `bar-light-heavy` final bars.
 */
export declare function findBrokenMeterBars(tokens: TokenStreamInput, { tol }?: FindBrokenMeterBarsOptions): BrokenMeterBar[];
/**
 * Crop padded `[y0 - pad, y1 + pad]` system band from a native RGBA buffer and
 * scale toward `targetSpPx` in multiples of 16 within `[maxBandW, maxBandH]`.
 */
export declare function cropSystemBandHighRes(rgba: PixelBuffer, width: number, height: number, sysYNorm: SysYNormInput, { targetSpPx, estSpPx, maxBandW, maxBandH, }?: CropSystemBandHighResOptions): HighResBandCrop;
/**
 * Splice ONLY `(sysIdx, barIdx)` from `repairedSysTokens` into `origTokens`.
 *
 * Accepts iff:
 *  1. Matching `barIdx` exists in `repairedSysTokens` (system 0, inheriting active
 *     time-signature state entering `sysIdx`).
 *  2. Candidate bar is non-pickup, non-multirest, and every non-tab staff/voice
 *     sums to `expectedBeats` within `1e-4`.
 *  3. Staff count (`nStaves`) matches the original bar.
 *  4. Post-splice whole-page scan confirms `(sysIdx, barIdx)` is exact and zero
 *     previously valid sibling bars break.
 */
export declare function spliceRepairedBar(origTokens: TokenStreamInput, sysIdx: number, barIdx: number, repairedSysTokens: TokenStreamInput, { tol }?: SpliceRepairedBarOptions): SpliceRepairedBarResult;
/**
 * Repair broken-meter bars via targeted high-res single-system crops.
 * Fast no-op when `0` broken bars are found. Groups broken bars by `sysIdx`
 * so each affected system triggers at most 1 crop + 1 `decodeBandFn` call.
 */
export declare function repairBrokenBarsHighRes(origTokens: TokenStreamInput, nativeImg: NativeRgbaImage | null | undefined, sysYNorms: readonly SysYNormInput[] | null | undefined, decodeBandFn: RepairDecodeBandFn, { estSpPx, targetSpPx, maxBandW, maxBandH, maxRepairsPerPage, tol, }?: RepairBrokenBarsOptions): Promise<RepairBrokenBarsResult>;
/**
 * Fast deterministic post-decode repair for decoded `beKern` token streams:
 *  1. Post-`bar-light-heavy` hallucinated-loop truncation (trims trailing `loop_1bar`
 *     or rest-bar spam after final double-barline within each system).
 *  2. `<sys_lyr>` hard `@nidx < curSysNoteCount` OOB trim, same-system duplicate
 *     `v=N` verse dedup, and bare monotonic `@0 @1 @2 ...` counting-loop trim.
 */
export declare function sanitizeDecodedBekernTokens(tokens: TokenStreamInput, { maxBareMonotonicRun }?: SanitizeDecodedBekernOptions): SanitizeDecodedBekernResult;
