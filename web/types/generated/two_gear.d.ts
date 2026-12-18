/**
 * Browser-native Adaptive Two-Gear (`effective_sp >= 10.0 px`) high-resolution
 * band tiler & stitcher for UniOMR-v2 (pure ES module, zero external deps).
 *
 * Works identically in Web Workers and Node (`node --test`).
 * Mirrors `tmp-train/mvd/staff_space_norm.py` + `tmp-train/mvd/band_tiler.py`
 * and `docs/superpowers/specs/2026-12-18-20plus-staff-highres-architecture.md`:
 *   1. `estimateStaffSpacePx(rgba, width, height, opts)`
 *   2. `computeEffectiveSp(nativeH, gear1H, staffSpacePx, opts)`
 *   3. `planTwoGearBands(nativeW, nativeH, staffSpacePx, sysYNorms, opts)`
 *   4. `cropAndResizeBand(rgba, width, height, band)`
 *   5. `stitchTwoGearBandTokens(bandResults, opts)`
 *   6. `runTwoGearDecode(nativeImg, opts, encodeAndDecodeBandFn)`
 */
export type PixelBuffer = Uint8ClampedArray | Uint8Array;
export interface EstimateStaffSpaceOptions {
    fallbackStaffSpacePx?: number;
    minSp?: number;
    maxSp?: number;
    confThreshold?: number;
    numStrips?: number;
    stripW?: number;
}
export interface StaffSpaceEstimate {
    staffSpacePx: number;
    confidence: number;
    detectedStavesEst: number;
}
export interface ComputeEffectiveSpOptions {
    minEffectiveSp?: number;
    maxGear1Staves?: number;
    estStaves?: number;
    detectedStavesEst?: number;
    forceGear2?: boolean;
}
export interface EffectiveSpResult {
    effectiveSp: number;
    needsGear2: boolean;
    scale: number;
    minEffectiveSp: number;
    reason: string;
}
export type SysYSpanEntry = number | readonly [number, number] | readonly number[] | {
    y0?: number;
    y1?: number;
    y0Norm?: number;
    y1Norm?: number;
};
export interface PlanTwoGearBandsOptions {
    maxBandW?: number;
    maxBandH?: number;
    overlapFrac?: number;
    minEffectiveSp?: number;
    targetSp?: number;
}
export type TwoGearBandMode = 'single' | 'mode_a' | 'mode_b' | 'uniform';
export interface TwoGearBandSpec {
    bandIdx: number;
    y0Px: number;
    y1Px: number;
    yRangeNorm: [number, number];
    targetW: number;
    targetH: number;
    mode: TwoGearBandMode;
    effectiveSp: number;
    isLast: boolean;
    sysIndices?: number[];
}
export interface CropBandInput {
    y0Px: number;
    y1Px: number;
    targetW: number;
    targetH: number;
    yRangeNorm?: [number, number];
    bandIdx?: number;
    mode?: string;
}
export interface CroppedBandImage {
    rgba: Uint8ClampedArray;
    width: number;
    height: number;
    yRangeNorm: [number, number];
    bandIdx: number;
    mode: string;
}
export type BandResultInput = {
    tokens: string[] | string;
    mode?: string;
    bandIdx?: number;
} | string[] | string;
export interface StitchTwoGearOptions {
    minSimilarity?: number;
    maxOverlapSystems?: number;
}
export interface StitchTwoGearStats {
    bandsRun: number;
    systemsStitched: number;
    overlapSysDeduped: number;
    mode: string;
}
export interface StitchTwoGearResult {
    tokens: string[];
    stats: StitchTwoGearStats;
}
export interface NativeImageInput {
    rgba?: PixelBuffer;
    data?: PixelBuffer;
    width: number;
    height: number;
}
export interface TwoGearBandImagePayload {
    rgba: PixelBuffer | undefined;
    width: number;
    height: number;
    yRangeNorm: [number, number];
    bandIdx: number;
    mode: string;
}
export interface TwoGearDecodeMeta {
    yRangeNorm: [number, number];
    scaleId: number;
    bandIdx: number;
    mode: string;
}
export interface TwoGearBandDecodeOutput {
    tokens: string[] | string;
}
export type TwoGearDecodeBandFn = (bandImg: TwoGearBandImagePayload, meta: TwoGearDecodeMeta) => Promise<TwoGearBandDecodeOutput | null | undefined>;
export interface TwoGearDecodeOptions extends EstimateStaffSpaceOptions, ComputeEffectiveSpOptions, PlanTwoGearBandsOptions, StitchTwoGearOptions {
    gear1H?: number;
    staffSpacePx?: number;
    sysYNorms?: readonly SysYSpanEntry[] | null;
}
export interface TwoGearDecodeStats extends StitchTwoGearStats {
    gear: 1 | 2;
    needsGear2: boolean;
    staffSpacePx: number;
    confidence: number;
    effectiveSp: number;
    detectedStavesEst: number;
    bands?: TwoGearBandSpec[];
}
export interface TwoGearDecodeResult {
    tokens: string[];
    stats: TwoGearDecodeStats;
}
export declare const DEFAULT_MIN_EFFECTIVE_SP = 10;
export declare const DEFAULT_TARGET_SP = 14.5;
export declare const DEFAULT_CONF_THRESHOLD = 0.25;
export declare const DEFAULT_MAX_BAND_W = 2048;
export declare const DEFAULT_MAX_BAND_H = 1024;
export declare const DEFAULT_OVERLAP_FRAC = 0.12;
export declare const DEFAULT_MIN_STITCH_SIM = 0.7;
export declare const DEFAULT_GEAR1_H = 1408;
/**
 * Lightweight horizontal projection + vertical autocorrelation + 5-line comb
 * staff-space estimator on RGBA (or RGB/L) pixel buffers.
 */
export declare function estimateStaffSpacePx(rgba: PixelBuffer | null | undefined, width: number, height: number, opts?: EstimateStaffSpaceOptions): StaffSpaceEstimate;
/**
 * Computes effective staff-space in pixels after Gear-1 resize and determines
 * whether Gear-2 high-resolution band tiling is required.
 */
export declare function computeEffectiveSp(nativeH: number, gear1H: number, staffSpacePx: number, opts?: ComputeEffectiveSpOptions): EffectiveSpResult;
/**
 * Plans overlapping vertical bands guaranteeing `effective_sp >= 10.0 px`
 * with multiple-of-16 target dimensions within `(maxBandW, maxBandH)`.
 *
 * - Mode-B (`mode: 'mode_b'`): groups contiguous systems without splitting mid-system.
 * - Mode-A (`mode: 'mode_a'`): slices giant `20+`-staff systems vertically when a
 *   single system exceeds the maximum native band height.
 * - Uniform (`mode: 'uniform'`): uniform overlapping horizontal bands when `sysYNorms`
 *   is absent or empty.
 */
export declare function planTwoGearBands(nativeW: number, nativeH: number, staffSpacePx: number, sysYNorms?: readonly SysYSpanEntry[] | null, opts?: PlanTwoGearBandsOptions): TwoGearBandSpec[];
/**
 * Crops `[0, width) x [band.y0Px, band.y1Px)` from an RGBA buffer and resizes
 * to `(band.targetW, band.targetH)` using separable anti-aliased area averaging
 * (when downscaling) and bilinear interpolation (when upscaling).
 */
export declare function cropAndResizeBand(rgba: PixelBuffer | null | undefined, width: number, height: number, band: CropBandInput): CroppedBandImage;
/**
 * Stitches per-band `beKern` token arrays cleanly in top-to-bottom order.
 *
 * - Strips redundant `<bos>`, `<page>`, `<schema:*>`, `<score_meta>...</score_meta>`,
 *   and duplicate `<staff-def>` headers on bands `> 0`.
 * - Deduplicates overlapping boundary `<sys>` blocks between consecutive bands
 *   using combined token Jaccard/LCS similarity (`>= 0.70` by default).
 * - Re-wraps cleanly with `<bos> ... <eos>`.
 */
export declare function stitchTwoGearBandTokens(bandResults: readonly BandResultInput[], opts?: StitchTwoGearOptions): StitchTwoGearResult;
/**
 * Full Adaptive Two-Gear decode orchestrator.
 */
export declare function runTwoGearDecode(nativeImg: NativeImageInput, encodeAndDecodeBandFn: TwoGearDecodeBandFn): Promise<TwoGearDecodeResult>;
export declare function runTwoGearDecode(nativeImg: NativeImageInput, opts: TwoGearDecodeOptions, encodeAndDecodeBandFn: TwoGearDecodeBandFn): Promise<TwoGearDecodeResult>;
