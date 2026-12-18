/**
 * Offline Browser-Native PP-OCR ONNX Engine & BeKern Span Injection.
 *
 * Pure ES module running 100% client-side on onnxruntime-web (`ort`) in
 * `web/worker.js` with zero external CDN or server dependencies.
 *
 * Product & Architecture Rules (AGENTS.md):
 * - One-Way OMR -> OCR Boundary: closed-set musical symbols (`dyn-*`,
 *   `hairpin-*`, `nav-*`) stay in OMR and are NEVER offloaded; OCR ONLY fills
 *   open-vocabulary text spans (`<part_name>`, `<dir>`, `<sys_lyr>`, `<title>`,
 *   `<composer>`, `<tempo>`, `<reh>`, `<harm>`, `<txt>`). Zero route-back
 *   wordlists.
 * - Lyrics-Free OMR (Always-OCR): if OCR finds no matching lyric text for a
 *   `<sys_lyr>` span, omit the lyric text cleanly (never invent words).
 */
import type { OrtInferenceSession, OrtNamespace } from './types/ort.js';
export interface OcrImageView {
    format?: 'rgba' | 'nchw';
    data: ArrayLike<number>;
    width: number;
    height: number;
}
export interface CtcGreedyDecodeOptions {
    blankIdx?: number;
    batchOffset?: number;
}
export interface CtcDecodeResult {
    text: string;
    conf: number;
}
export interface PreprocessDetOptions {
    maxSideLen?: number;
    mean?: readonly [number, number, number];
    std?: readonly [number, number, number];
    colorOrder?: string;
}
export interface PreprocessedDetImage {
    data: Float32Array<ArrayBuffer>;
    dims: [number, number, number, number];
    detW: number;
    detH: number;
}
export interface PreprocessRecOptions {
    imgHeight?: number;
    minWidth?: number;
    maxWidth?: number;
    mean?: readonly [number, number, number];
    std?: readonly [number, number, number];
    colorOrder?: string;
}
export interface PreprocessedRecCrop {
    data: Float32Array<ArrayBuffer>;
    dims: [number, number, number, number];
    resizedW: number;
    paddedW: number;
}
export interface ExtractDbNetBoxesOptions {
    thresh?: number;
    boxThresh?: number;
    unclipRatio?: number;
    minSize?: number;
    maxCandidates?: number;
    useDilation?: boolean;
}
export interface DbNetBox {
    bbox: [number, number, number, number];
    normBbox: [number, number, number, number];
    detScore: number;
}
export interface OcrDetConfig {
    input_name?: string;
    output_name?: string;
    max_side_len?: number;
    mean?: readonly [number, number, number];
    std?: readonly [number, number, number];
    color_order?: string;
    thresh?: number;
    box_thresh?: number;
    unclip_ratio?: number;
    min_size?: number;
}
export interface OcrRecConfig {
    input_name?: string;
    output_name?: string;
    conf_thresh?: number;
    blank_idx?: number;
    img_height?: number;
    max_width?: number;
    mean?: readonly [number, number, number];
    std?: readonly [number, number, number];
    color_order?: string;
}
export interface RunPageOcrOptions {
    det?: OcrDetConfig;
    rec?: OcrRecConfig;
    maxBoxes?: number;
    recConfThresh?: number;
    rec_conf_thresh?: number;
    det_max_side?: number;
    rec_height?: number;
}
export interface OcrDetection {
    bbox: [number, number, number, number];
    normBbox: [number, number, number, number];
    detScore: number;
    text: string;
    conf: number;
}
export interface RunPageOcrResult {
    detections: OcrDetection[];
    detCount: number;
    recCount: number;
    ocrMs: number;
}
export interface OcrDetectionInput {
    bbox?: readonly number[];
    normBbox?: readonly number[];
    text?: unknown;
    conf?: number;
}
export interface RefineBekernOptions {
    detCount?: number;
    ocrMs?: number;
    systemBands?: ReadonlyArray<readonly [number, number]>;
    confThresh?: number;
}
export interface RefineBekernStats {
    ocrDetBoxes: number;
    ocrRecBoxes: number;
    spansFilled: number;
    spansTotal: number;
    lyricSpansOmitted: number;
    ocrMs: number;
}
export interface RefineBekernResult {
    tokens: string[];
    stats: RefineBekernStats;
}
export declare const TEXT_SPAN_CLOSE_TOKEN = "</text_span>";
export declare function normalizeHarmChordCandidate(text: unknown): string;
export declare function isLyricOpenTag(tok: string): boolean;
export declare function isRefinableOpenTag(tok: string): boolean;
export declare function canonicalOpenTag(tok: string): string;
/**
 * Sanitize OCR text to clean single-space UTF-8 NFC without control chars or
 * raw bekern delimiters.
 */
export declare function sanitizeOcrText(text: unknown): string;
/**
 * Strict tag-specific precision validator for OCR text before injecting into a
 * bekern text span.
 */
export declare function validateOcrTextForTag(tag: string, text: unknown): boolean;
/**
 * Build RapidOCR-compatible CTC character table:
 * index 0 = 'blank', indices 1..N = dict lines, index N+1 = ' ' (space).
 */
export declare function buildCtcDict(dictText: string): string[];
/**
 * Greedy CTC decode over `[T, C]` probabilities (or softmax output).
 * Collapses consecutive identical indices and skips `blankIdx` (default 0).
 */
export declare function ctcGreedyDecode(probs: ArrayLike<number>, T: number, C: number, charList: readonly string[], { blankIdx, batchOffset }?: CtcGreedyDecodeOptions): CtcDecodeResult;
/**
 * Compute DBNet detection dimensions (multiples of 32, max side <= maxSideLen).
 */
export declare function computeDetDims(srcW: number, srcH: number, maxSideLen?: number): {
    detW: number;
    detH: number;
};
/**
 * Bilinear resize & normalize full page image into `[1, 3, detH, detW]` Float32Array
 * in BGR order matching RapidOCR / PaddleOCR DBNet.
 */
export declare function preprocessDetImage(imageView: OcrImageView, { maxSideLen, mean, std, colorOrder }?: PreprocessDetOptions): PreprocessedDetImage;
/**
 * Crop `[x0, y0, x1, y1]` from source image, resize height to `imgHeight` (48),
 * preserve aspect ratio, pad width to multiple of 8, normalize `(v - 0.5) / 0.5` in BGR.
 */
export declare function preprocessRecCrop(imageView: OcrImageView, bbox: readonly number[], { imgHeight, minWidth, maxWidth, mean, std, colorOrder, }?: PreprocessRecOptions): PreprocessedRecCrop;
/**
 * Extract axis-aligned text bounding boxes from a DBNet probability map
 * (`Float32Array` of length `detW * detH`) with standard DBNet unclip expansion
 * and box-score filtering.
 */
export declare function extractDbNetBoxes(probMap: ArrayLike<number>, detW: number, detH: number, srcW: number, srcH: number, { thresh, boxThresh, unclipRatio, minSize, maxCandidates, useDilation, }?: ExtractDbNetBoxesOptions): DbNetBox[];
/**
 * Run PP-OCR DBNet detection + CTC recognition on a full page image using
 * pre-initialized ORT sessions.
 */
export declare function runPageOcr(ort: OrtNamespace, detSession: OrtInferenceSession, recSession: OrtInferenceSession, charList: readonly string[], imageView: OcrImageView, opts?: RunPageOcrOptions): Promise<RunPageOcrResult>;
/**
 * Inject browser PP-OCR detections into decoded `beKern` tokens.
 *
 * - Fills `<title>`, `<composer>`, `<part_name>`, `<dir>`, `<tempo>`, `<reh>`,
 *   `<harm>`, `<txt>`, and `<sys_lyr>` / `<sys_lyr:*>` spans.
 * - Enforces One-Way OMR -> OCR Boundary (never touches closed-set `dyn-*`,
 *   `hairpin-*`, `nav-*`).
 * - Enforces Always-OCR for `<sys_lyr>`: if no valid OCR lyric boxes match,
 *   omits lyric text cleanly (never invents words).
 */
export declare function refineBekernWithOcrJs(tokens: readonly string[], ocrDetections: readonly OcrDetectionInput[], opts?: RefineBekernOptions): RefineBekernResult;
