/**
 * Gutter-Partitioned Two-Mode Band Planner, Page-2+ <prev_state> Slicer,
 * Mode-A Intra-System Vertical <staff> Zipper & Mode-B Temporal <sys> Stitcher.
 *
 * Exact ES-module browser/worker parity with `tmp-train/mvd/band_tiler.py` (Spec §5.1.3).
 */
export type BandTokenStream = string | readonly string[];
export type CaXyStatEntry = readonly number[];
export interface StitchBandBekernStreamsOptions {
    minSimilarity?: number;
    maxOverlapSystems?: number;
}
export interface PartitionSystemsOptions {
    maxBandH?: number;
    leftBarlineInk?: readonly (boolean | null)[] | null;
    left_barline_ink?: readonly (boolean | null)[] | null;
}
export interface SystemGutterRegion {
    sysIdx: number;
    staffStart: number;
    staffEnd: number;
    y0: number;
    y1: number;
    mode: "mode_a" | "mode_b";
}
export interface TwoModeImageMeta {
    height?: number;
    img_h?: number;
    width?: number;
    img_w?: number;
    leftBarlineInk?: readonly (boolean | null)[] | null;
    left_barline_ink?: readonly (boolean | null)[] | null;
}
export interface PlanTwoModeBandsOptions {
    maxBandH?: number;
    stavesPerBand?: number;
    overlapStaves?: number;
}
export interface TwoModeBand {
    bandIdx: number;
    y0: number;
    y1: number;
    mode: "single" | "mode_a" | "mode_b";
    sysIndices: number[];
    staffStart: number;
    staffEnd: number;
    isLast: boolean;
    y0Norm: number;
    y1Norm: number;
}
export interface TwoModeBandPlan {
    systems: SystemGutterRegion[];
    bands: TwoModeBand[];
    imgH: number;
    imgW: number;
    spPx: number;
}
export interface ModeABandInput {
    tokens?: BandTokenStream;
    bekern?: BandTokenStream;
    caXyStats?: readonly CaXyStatEntry[] | null;
    ca_xy_stats?: readonly CaXyStatEntry[] | null;
    staffStart?: number;
    staff_start?: number;
    staffEnd?: number;
    staff_end?: number;
    bisectedBrace?: boolean;
    bisected_brace?: boolean;
}
export interface StitchModeABandsOptions {
    sysStartMeasure?: number;
}
export interface ModeBBandInput {
    tokens?: BandTokenStream;
    bekern?: BandTokenStream;
    caXyStats?: readonly CaXyStatEntry[] | null;
    ca_xy_stats?: readonly CaXyStatEntry[] | null;
    sysYRanges?: readonly (readonly [number, number])[] | null;
    sys_y_ranges?: readonly (readonly [number, number])[] | null;
    pageH?: number;
    page_h?: number;
    y0?: number;
    y1?: number;
}
export interface StitchModeBBandsOptions {
    minSimilarity?: number;
}
export declare function stitchBandBekernStreams(bandStreams: readonly BandTokenStream[], opts?: StitchBandBekernStreamsOptions): string | string[];
export declare function partitionSystemsByGutter(imgH: number, staffCenters: readonly number[], spPx: number, opts?: PartitionSystemsOptions): SystemGutterRegion[];
export declare function planTwoModeBands(imageMeta: TwoModeImageMeta, staffCenters: readonly number[], spPx: number, opts?: PlanTwoModeBandsOptions): TwoModeBandPlan;
export declare function slicePrevStateForBand(prevState: BandTokenStream | null | undefined, staffStart: number, staffEnd: number, activeTime?: BandTokenStream | null): string;
export declare function stitchModeABands(bands: readonly ModeABandInput[], opts?: StitchModeABandsOptions): string;
export declare function stitchModeBBands(bands: readonly (ModeBBandInput | BandTokenStream)[], opts?: StitchModeBBandsOptions): string;
