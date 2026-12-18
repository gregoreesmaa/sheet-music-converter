/**
 * Pure zero-dependency PyTorch-parity OMR Decode Guards & Lightweight
 * Vertical Staff-Line Dewarp (`web/decode_guards.js`).
 *
 * Ports the active inference guards from `tmp-train/mvd/decode_flags.py` and
 * the curved staff-line vertical dewarper from `tmp-train/mvd/preprocess_dewarp.py`
 * into pure ESM that works identically in Browser Web Workers and Node.js:
 *
 *  1. `shouldSuppressEarlyEos(emittedSystems, expectedSysCount, opts)`
 *  2. `shouldEnterTextMode(textGateProb, thresh = 0.75)`
 *  3. `verticalStaffDewarpGrayscale(grayUint8, width, height, opts)`
 *  4. Helpers: `isBarlineToken`, `filterAllRestSystems`
 */
export interface TruncateDuplicateTrailingSystemsOptions {
    simThreshold?: number;
    prefixSimThreshold?: number;
    entropies?: readonly number[] | null;
    expectedSysCount?: number | null;
    sysYCentroids?: readonly number[] | null;
    minSysYGap?: number;
}
export interface SystemFilterResult {
    tokens: string[];
    droppedSystems: number;
    entropies?: number[];
}
export interface ShouldSuppressEarlyEosOptions {
    isNegativeControl?: boolean;
    eosMinSysGap?: number;
    nTokens?: number | null;
    safetyMaxTokens?: number | null;
}
export interface FilterAllRestSystemsOptions {
    minRestBars?: number;
    entropies?: readonly number[] | null;
    expectedSysCount?: number | null;
}
export type GrayPixelBuffer = Uint8Array | Uint8ClampedArray;
export interface VerticalStaffDewarpOptions {
    maxShiftFrac?: number;
    autoSkipPx?: number;
    proxyMaxDim?: number;
    maxDyGuardPx?: number | null;
    maxDyGuardFrac?: number;
    nStripes?: number;
}
export interface VerticalStaffDewarpResult {
    data: GrayPixelBuffer;
    width: number;
    height: number;
    skipped: boolean;
    peakToPeakPx: number;
    maxDyPx: number;
    guardTriggered: boolean;
    dewarpMs: number;
    colDy: Float32Array;
}
/**
 * Truncate verbatim/near-verbatim (`>= simThreshold`) OR prefix/containment
 * (`>= prefixSimThreshold`) trailing `<sys>` repetitions.
 *
 * Parity port of `truncate_duplicate_trailing_systems()` from `eval_uni_suite31.py` (`833cf55`):
 *  1. Near-exact trailing repeat -> drop trailing system.
 *  2. Truncated trailing repeat (`lastBody.length <= prevBody.length`) -> drop trailing system.
 *  3. Longer/more-complete trailing repeat (`lastBody.length > prevBody.length`) -> keep longer
 *     trailing system and drop shorter earlier copy (preserving leading `<schema:*>` and
 *     `<score_meta>...</score_meta>` if chunk 0 is dropped).
 */
export declare function truncateDuplicateTrailingSystems(tokens: readonly string[], { simThreshold, prefixSimThreshold, entropies, expectedSysCount, sysYCentroids, minSysYGap, }?: TruncateDuplicateTrailingSystemsOptions): SystemFilterResult;
/**
 * Return true if `tokStr` is a closing barline token (`bar`, `=`, or `bar-*`
 * excluding `bar-rest` and measure-opening `bar-repeat-left`).
 */
export declare function isBarlineToken(tokStr: string | null | undefined): boolean;
/**
 * Decide whether to suppress `<eos>` to prevent premature multi-system truncation.
 *
 * Mirrors `DecodeGuardState.should_suppress_eos()` in `decode_flags.py`:
 *  - Negative controls (`isNegativeControl` or `expectedSysCount < 0.5`) NEVER suppress `<eos>`.
 *  - Uses `targetSys = Math.round(expectedSysCount)` with `effMinGap = 1` whenever
 *    `targetSys >= 2` (so e.g. `scp = 4.94` -> 5 systems suppresses `<eos>` through 4 systems,
 *    and `scp = 1.89` -> 2 systems suppresses `<eos>` at 1 emitted system).
 *  - Optional `nTokens` / `safetyMaxTokens` prevents suppression past the token safety cap.
 */
export declare function shouldSuppressEarlyEos(emittedSystems: number, expectedSysCount: number | null | undefined, { isNegativeControl, eosMinSysGap, nTokens, safetyMaxTokens, }?: ShouldSuppressEarlyEosOptions): boolean;
/**
 * Decide whether the decoder should enter Layer-3 text mode based on the
 * model's `text_mode_gate` probability.
 */
export declare function shouldEnterTextMode(textGateProb: number | null | undefined, thresh?: number): boolean;
/**
 * Drop pure all-rest hallucinated systems while preserving all real music systems.
 * Preserves leading `<schema:*>` and `<score_meta>...</score_meta>` if system 0 is dropped.
 * Mirrors `filter_all_rest_systems()` in `decode_flags.py`.
 *
 * When `expectedSysCount` is provided (`> 0`), only drops all-rest systems when
 * the decoded system count exceeds `Math.round(expectedSysCount)`, stopping once
 * the remaining system count reaches `Math.round(expectedSysCount)` (scanning
 * from trailing systems backward so legitimate earlier rest systems like `[C]`
 * 8-bar multirests are preserved).
 */
export declare function filterAllRestSystems(tokens: readonly string[], optsOrExpected?: FilterAllRestSystemsOptions | number | null): SystemFilterResult;
/**
 * O(1)-per-pixel van Herk / Gil-Werman 1D sliding-window min or max along a row.
 */
export declare function morph1DHorizontal(src: Float32Array, srcOff: number, len: number, kLen: number, isMax: boolean, dst: Float32Array, dstOff: number, prefix: Float32Array, suffix: Float32Array): void;
/**
 * Lightweight striped horizontal-projection cross-correlation vertical staff-line dewarp.
 *
 * Mirrors `oemer_staffline_vertical_dewarp` in `tmp-train/mvd/preprocess_dewarp.py`:
 *  - Downsamples to a fast proxy (`<= proxyMaxDim`, default `384` px) so total runtime
 *    stays `< 15 ms` even on 1536×1536 pages in pure JS.
 *  - Masks exterior edge-connected dark desk/scanner borders before inverting.
 *  - Extracts horizontal staff-line ridges via O(1)/px van Herk 1D morphological opening.
 *  - Tracks sequential vertical shifts across `nStripes` (default 24) column bands outward
 *    from the page center via 1D cross-correlation with parabolic subpixel refinement.
 *  - Removes median offset, Gaussian-smooths (`sigma = 1.8`), clamps to `±maxShiftFrac * height`,
 *    and auto-skips flat pages (`peakToPeakPx < autoSkipPx`) or extreme curvature (`> maxDyGuardPx`)
 *    returning `grayUint8` untouched (bit-identical zero drift).
 */
export declare function verticalStaffDewarpGrayscale(grayUint8: GrayPixelBuffer, width: number, height: number, { maxShiftFrac, autoSkipPx, proxyMaxDim, maxDyGuardPx, maxDyGuardFrac, nStripes, }?: VerticalStaffDewarpOptions): VerticalStaffDewarpResult;
/**
 * Token-stream defense-in-depth for Lyrics-Free OMR (`Always-OCR`).
 * Strips any non-structural tokens inside `<sys_lyr> ... </text_span>` spans,
 * preserving only verse markers (`v=N`/`vN`), onset anchors (`@N`), and
 * syllable-boundary tokens (`lyr-beg`, `lyr-mid`, `lyr-end`, `lyr-ext`).
 * Non-`<sys_lyr>` spans (`<harm>`, `<tempo>`, `<dir>`, `<reh>`, `<part_name>`, `<fb>`)
 * and all music tokens are preserved untouched.
 */
export declare function stripSysLyrTextTokens(tokens: readonly string[]): string[];
