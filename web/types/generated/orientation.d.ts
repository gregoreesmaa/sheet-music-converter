/**
 * Pure zero-dependency Sheet Music Orientation Detector & Multi-Page `bekern-full`
 * Stitcher (`web/orientation.js`).
 *
 * Works identically in Browser and Node.js:
 *  1. `detectStaffOrientation(gray, width, height)`: detects 90°-rotated sideways
 *     scans (vertical staff lines, e.g. landscape big-band scores scanned as
 *     portrait PDFs with no `/Rotate` metadata like `Partituur.pdf`) via
 *     high-frequency horizontal vs vertical ink-projection energy.
 *  2. `detectCanvasSideways(canvas)`: fast (~3 ms) downsampled wrapper for
 *     HTMLCanvasElement / OffscreenCanvas.
 *  3. `stitchBekernFullPages(pageBekerns)`: mirrors Python
 *     `stitch_bekern_full_pages()` — strips duplicate `<schema:full>` headers on
 *     pages `2..N` and splices cleanly at `<sys>`, while preserving legacy
 *     `pages.join(' <sys> ')` for non-`bekern-full` streams.
 */
import { verticalStaffDewarpGrayscale } from './decode_guards.js';
export { verticalStaffDewarpGrayscale };
export type GrayscaleBuffer = Uint8Array | Uint8ClampedArray | Float32Array;
export type RgbaBuffer = Uint8ClampedArray | Uint8Array;
export interface StaffOrientationResult {
    isSideways: boolean;
    suggestedRotationCw: 0 | 90;
    ratio: number;
    horizEnergy: number;
    vertEnergy: number;
    inkFrac: number;
}
export interface VerticalDewarpOptions {
    maxShiftFrac?: number;
    autoSkipPx?: number;
    proxyMaxDim?: number;
    maxDyGuardPx?: number | null;
    maxDyGuardFrac?: number;
    nStripes?: number;
}
export interface ApplyVerticalDewarpResult {
    rgba: RgbaBuffer;
    data?: Uint8Array | Uint8ClampedArray;
    width: number;
    height: number;
    skipped: boolean;
    peakToPeakPx: number;
    maxDyPx: number;
    guardTriggered: boolean;
    dewarpMs: number;
    colDy: Float32Array;
}
export interface DewarpCanvasResult {
    skipped: boolean;
    peakToPeakPx: number;
    maxDyPx: number;
    guardTriggered: boolean;
    dewarpMs: number;
    rgba?: RgbaBuffer;
    data?: Uint8Array | Uint8ClampedArray;
    width?: number;
    height?: number;
    colDy?: Float32Array;
}
/**
 * Detect whether a grayscale sheet music page has vertical (sideways) staff lines.
 *
 * @param gray - Grayscale luminance `[0..255]`, length `width * height`.
 */
export declare function detectStaffOrientation(gray: GrayscaleBuffer | null | undefined, width: number, height: number): StaffOrientationResult;
/**
 * Fast (~3 ms) browser helper: downsamples a rendered canvas to <= 420 px max
 * side and runs `detectStaffOrientation`.
 */
export declare function detectCanvasSideways(canvas: HTMLCanvasElement | null | undefined): StaffOrientationResult;
/**
 * Pure RGBA wrapper around `verticalStaffDewarpGrayscale` (works identically in
 * Browser and Node.js). Auto-skips flat pages with zero pixel modification.
 *
 * @param rgba - Row-major RGBA pixels, length `width * height * 4`.
 */
export declare function applyVerticalDewarpToRgba(rgba: RgbaBuffer, width: number, height: number, opts?: VerticalDewarpOptions): ApplyVerticalDewarpResult;
/**
 * Opt-in browser canvas helper: runs `verticalStaffDewarpGrayscale` on the
 * canvas in-place when curvature is detected; leaves flat canvases untouched.
 */
export declare function dewarpCanvasVerticalStaff(canvas: HTMLCanvasElement | null | undefined, opts?: VerticalDewarpOptions): DewarpCanvasResult;
/**
 * Stitch multi-page `bekern+` / `bekern-full` token strings cleanly into one score.
 *
 * Mirrors `stitch_bekern_full_pages()` in PyTorch:
 * - For `<schema:full>` streams, page 1 is kept intact; pages `2..N` strip
 *   leading `<schema:full>` and any leading `<score_meta>...</score_meta>`
 *   header, emitting `<page>` between pages `2..N` (replacing any leading
 *   `<sys>`/`<page>`) so PDF/input page boundaries flow into `mscz-rs`, while
 *   preserving intra-page `<sys>` boundaries.
 * - For legacy v1/v2a streams, joins non-empty pages with `' <page> '`.
 */
export declare function stitchBekernFullPages(pageBekerns: readonly (string | null | undefined)[] | null | undefined): string;
