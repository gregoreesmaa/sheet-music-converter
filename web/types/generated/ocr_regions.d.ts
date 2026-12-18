/**
 * 11-class `ocr_regions[]` emitter and staff-safe upright OCR crop helper (JS).
 * Exact parity with `tmp-train/mvd/ocr_regions.py` (Spec §5.3.1).
 */
export type BBox = [number, number, number, number];
export type ProseClassName = 'title' | 'subtitle' | 'composer' | 'lyricist_arranger' | 'part_label' | 'section_header' | 'tempo_prose' | 'verbal_directive_comment' | 'copyright_footer' | 'lyric_block' | 'page_number';
export interface ProseTensorLike {
    readonly data: ArrayLike<number | bigint | boolean | string>;
    readonly dims?: readonly number[];
    readonly shape?: readonly number[];
}
export interface DecodeProseLayoutOptions {
    scoreThresh?: number;
    topk?: number;
    batchIndex?: number;
    contentHwPx?: readonly [number, number] | null;
    stride?: number;
    sizeSpace?: 'grid' | 'px' | 'norm';
}
export interface DecodedProseDetection {
    cls: string;
    class_name: string;
    cls_idx: number;
    orientation_deg: number;
    bbox: BBox;
    conf: number;
    score: number;
    is_boilerplate: boolean;
}
export interface LyricSyllableAnchor {
    note_index: number;
    measure: number;
    beat_num: number;
    beat_den: number;
    x_norm: number;
    syllable_affix: string;
}
export interface LyricMusicalAnchor {
    system_index: number;
    staff_index: number;
    verse: number;
    syllables: LyricSyllableAnchor[];
}
export interface SpanMusicalAnchor {
    part_id: string;
    measure: number;
    beat_num: number;
    beat_den: number;
    tag: string;
}
export type MusicalAnchor = LyricMusicalAnchor | SpanMusicalAnchor | Record<string, unknown>;
export interface OcrRegion {
    cls: string;
    orientation_deg: number;
    bbox: BBox;
    conf: number;
    is_boilerplate: boolean;
    omr_draft?: string;
    musical_anchor?: MusicalAnchor;
}
export interface RawProseRegionInput {
    cls: string;
    orientation_deg?: number;
    bbox: readonly number[];
    conf?: number;
    _band_idx?: number | null;
    omr_draft?: string;
    musical_anchor?: MusicalAnchor;
}
export interface BandProseInput {
    boxes: readonly RawProseRegionInput[];
    y_range_norm: readonly [number, number];
}
export interface CaXyNoteStat {
    system_index?: number;
    staff_index?: number;
    measure?: number;
    beat_num?: number;
    beat_den?: number;
    E_x?: number;
    E_y?: number;
    part_id?: string;
}
export interface CaXySpanStat {
    norm_bbox?: readonly number[];
    conf?: number;
}
export interface CaXyStats {
    notes?: Record<string | number, CaXyNoteStat>;
    spans?: Record<string | number, CaXySpanStat>;
}
export interface EmitOcrRegionsOptions {
    seamXIou?: number;
    seamYGap?: number;
    nmsIou?: number;
    l3Iou?: number;
    l3Containment?: number;
}
export interface RgbaImageLike {
    data: Uint8Array | Uint8ClampedArray;
    width: number;
    height: number;
}
export interface ExtractCleanOcrCropOptions {
    orientationDeg?: number;
    inkThresh?: number;
    combConf?: number | null;
    expectedPreserveCoords?: ReadonlyArray<readonly [number, number]>;
}
export interface CleanOcrCropResult {
    data: Uint8ClampedArray;
    width: number;
    height: number;
    upright_deg: number;
    comb_conf: number;
    staff_lines_removed: boolean;
    crossbar_pixels_preserved: number;
    expected_crossbar_pixels: number;
}
export declare const PROSE_CLASSES: ProseClassName[];
export declare const ORIENTATION_CLASSES: number[];
/**
 * Decode ProseLayoutHead ONNX outputs via CenterNet 3x3 max-pool peak detection,
 * sigmoid scoring, top-k filtering, and box + orientation decoding.
 *
 * Exact JS parity with `tmp-train/mvd/prose_layout_head.py:decode_prose_boxes()`.
 * Supports both native `ProseLayoutHead` outputs (`prose_heatmap` + `prose_boxes_norm`
 * + `prose_orient`) and CenterNet `size`/`offset` outputs (`prose_heatmap` +
 * `prose_size` + `prose_offset` + `prose_orient`), in either NCHW or NHWC layout.
 */
export declare function decodeProseLayoutOutputs(outputs: Record<string, ProseTensorLike | null | undefined>, opts?: DecodeProseLayoutOptions): DecodedProseDetection[];
export declare function emitOcrRegions(bands: ReadonlyArray<BandProseInput | RawProseRegionInput>, tokens?: readonly string[], caXyStats?: CaXyStats | null, contentHwPx?: readonly [number, number] | null, opts?: EmitOcrRegionsOptions): OcrRegion[];
export declare function extractCleanOcrCrop(image: RgbaImageLike, region?: {
    bbox?: BBox | readonly number[] | null;
    orientation_deg?: number;
} | null, spPx?: number, opts?: ExtractCleanOcrCropOptions): CleanOcrCropResult;
