/**
 * Resilient OCR-free multi-part packet & anthology splitter (`splitAndStitchPacketPages`).
 * Exact parity with `tmp-train/mvd/packet_splitter.py` (Spec §5.3.2 & §5.3.3, Review Focus #2).
 */
export type NormBbox = readonly [number, number, number, number] | readonly number[];
export interface ProseBox {
    cls: string;
    bbox: NormBbox;
    conf?: number;
    orientation_deg?: number;
    text?: string;
    [key: string]: unknown;
}
export interface P3FeatureMap {
    data: ArrayLike<number>;
    channels: number;
    height: number;
    width: number;
}
export interface OcrRegionInput {
    page_index?: number;
    [key: string]: unknown;
}
export interface OcrRegionOutput extends OcrRegionInput {
    page_index: number;
}
export interface FlaggedMeasureInput {
    system_index?: number;
    part_id?: string;
    measure?: number;
    actual_beats?: number | null;
    expected_beats?: number | null;
    confidence?: number;
    flags?: readonly string[];
    norm_bbox?: NormBbox | null;
}
export interface FlaggedMeasure {
    page_index: number;
    system_index: number;
    part_id: string;
    measure: number;
    actual_beats: number | null;
    expected_beats: number | null;
    confidence: number;
    flags: string[];
    norm_bbox: NormBbox | null;
}
export interface PacketPageLike {
    staff_count?: number;
    sp_px?: number;
    page_height_px?: number;
    sys1_y0?: number | null;
    page_number_val?: number | null;
    prose_boxes?: readonly ProseBox[];
    pdf_text_lines?: readonly string[];
    p3?: P3FeatureMap | null;
    title_bbox?: NormBbox | null;
    title_feature?: ArrayLike<number> | null;
    part_label_text?: string | null;
    part_name?: string | null;
    part_label_feature?: ArrayLike<number> | null;
    has_opening_bar1_time?: boolean;
    tokens?: readonly string[];
    has_partial_bar?: boolean;
    last_bar?: string | null;
    has_open_tie?: boolean;
    has_trailing_dc_ds_nav?: boolean;
    outgoing_prev_state?: unknown;
    ocr_regions?: readonly OcrRegionInput[];
    flagged_measures?: readonly FlaggedMeasureInput[];
    mscz_warnings?: readonly FlaggedMeasureInput[];
    measure_count?: number;
    [key: string]: unknown;
}
export interface PacketDocument {
    document_index: number;
    work_group_id: number;
    split_reason: string;
    page_range: [number, number];
    cover_pages: number[];
    interior_prose_pages: number[];
    back_matter_pages: number[];
    is_music_score: boolean;
    part_label: string | null;
    mscz_bytes: Uint8Array | null;
    musicxml: string;
    metadata: Record<string, unknown>;
    ocr_regions: OcrRegionOutput[];
    flagged_measures: FlaggedMeasure[];
}
export interface SplitAndStitchResult {
    documents: PacketDocument[];
}
export type PacketEncoderFn<TPage = PacketPageLike> = (page: TPage, pageIndex: number) => Promise<PacketPageLike> | PacketPageLike;
export type PacketDecoderFn<TPage = PacketPageLike> = (page: TPage, pageIndex: number, encodedPage: PacketPageLike, prevState: unknown) => Promise<PacketPageLike> | PacketPageLike;
export declare function computeTitleRoiSimilarity(pageA: PacketPageLike | null | undefined, pageB: PacketPageLike | null | undefined): number | null;
export declare function arePartLabelsSame(pageA: PacketPageLike | null | undefined, pageB: PacketPageLike | null | undefined): boolean | null;
export declare function splitAndStitchPacketPages<TPage extends PacketPageLike = PacketPageLike>(pages: readonly TPage[], encoderFn?: PacketEncoderFn<TPage> | null, decoderFn?: PacketDecoderFn<TPage> | null): Promise<SplitAndStitchResult>;
export declare function computeSplitF1(predBoundaries: readonly (number | string)[], gtBoundaries: readonly (number | string)[]): number;
