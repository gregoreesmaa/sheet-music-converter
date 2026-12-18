/**
 * Sheet Music Converter — Main UI Thread Controller.
 *
 * Keeps the UI thread lightweight and 60fps smooth:
 *   - Image decoding / PDF page rendering via pdfjs-dist onto <canvas>
 *   - Zero-copy Float32Array transfer to web/worker.js (ORT + mscz-rs WASM)
 *   - Live progress streaming, multi-page PDF stitching, and .mscz / .musicxml downloads
 */
import type { PdfDocumentProxy } from './types/pdfjs.js';
import type { OcrRegion, ProseBox } from './v2_runtime.js';
export type PrecisionMode = 'auto' | 'webgpu_fp16' | 'webnn' | 'cpu_fp16' | 'cpu';
export type ConversionMode = 'single' | 'combine';
export type BadgeKind = 'muted' | 'ok' | 'warn' | 'err';
export type AlertKind = 'warn' | 'error' | 'ok';
export type ConfidenceLevel = 'clean' | 'amber' | 'red';
export interface OcrStats {
    ocrDetBoxes: number;
    ocrRecBoxes: number;
    spansFilled: number;
    spansTotal: number;
    lyricSpansOmitted: number;
    ocrMs: number;
}
export interface TwoGearStats {
    gear: number;
    bandsRun?: number;
    effectiveSp?: number;
    [key: string]: unknown;
}
export interface SanitizeStats {
    postFinalTruncated: number;
    sysLyrSpansDropped: number;
    sysLyrSpansTrimmed: number;
    dupVersesDropped: number;
}
export interface BarRepairStats {
    enabled: boolean;
    brokenFound: number;
    barsRepaired: number;
    decodeCalls: number;
    systemsCropped: number;
    barsRejected: number;
    repairMs: number;
    sanitize: SanitizeStats;
}
export interface ConfidenceMeasure {
    sys: number;
    bar: number;
    measure: number;
    tokenCount: number;
    meanEntropy: number;
    maxEntropy: number;
    level: ConfidenceLevel;
    guardTriggered: boolean;
    page?: number;
}
export interface ConfidenceSummary {
    totalMeasures: number;
    cleanCount: number;
    amberCount: number;
    redCount: number;
    meanEntropy: number;
}
export interface ConfidenceReport {
    measures: ConfidenceMeasure[];
    flagged: ConfidenceMeasure[];
    summary: ConfidenceSummary;
}
export interface PageProseBox extends ProseBox {
    page_index?: number;
}
export interface PacketDocument {
    ocr_regions?: OcrRegion[];
    [key: string]: unknown;
}
export interface PacketPageDescriptor {
    page_index: number;
    staff_count: number;
    tokens: string[];
    bekern: string;
    prose_boxes: ProseBox[];
    ocr_regions: OcrRegion[];
    page_height_px: number;
    measure_count: number;
    last_bar: string | null;
}
export interface CombinePartEntry {
    id: number;
    file: File;
    kind: 'pdf' | 'image';
    name: string;
    pdfDoc: PdfDocumentProxy | null;
    image: HTMLImageElement | null;
    pageCount: number;
    status: 'idle' | 'active' | 'done';
}
export interface WorkerProgressMessage {
    type: 'progress' | 'sys-progress';
    requestId: number;
    pct: number;
    tokens?: number;
    systems?: number;
    tokPerSec: number;
    completedSystem?: number;
    stage?: string;
    bandIdx?: number;
    bandsTotal?: number;
}
export interface WorkerPageDoneMessage {
    type: 'page-done';
    requestId: number;
    cancelled?: boolean;
    bekern?: string;
    prose_boxes?: ProseBox[];
    ocr_regions?: OcrRegion[];
    systems?: number;
    confidence?: ConfidenceReport | null;
    tailState?: unknown[];
    tokens?: number;
    decodeMs?: number;
    ocrStats?: Partial<OcrStats> | null;
    twoGearStats?: TwoGearStats | null;
    barRepairStats?: Partial<BarRepairStats> | null;
    stoppedByLoop?: boolean;
}
export interface WorkerCompileDoneMessage {
    type: 'compile-done';
    requestId: number;
    msczBuffer: ArrayBuffer;
    musicXml: string;
    droppedMeasures?: number;
}
export interface WorkerSplitPacketDoneMessage {
    type: 'split-packet-done';
    requestId: number;
    result?: {
        documents?: PacketDocument[];
    };
}
export interface WorkerGenericDoneMessage {
    type: 'ocr-regions-done' | 'ocr-crop-done';
    requestId: number;
    [key: string]: unknown;
}
export interface WorkerCancelledMessage {
    cancelled: true;
}
export type WorkerResponseMessage = WorkerPageDoneMessage | WorkerCompileDoneMessage | WorkerSplitPacketDoneMessage | WorkerGenericDoneMessage | WorkerCancelledMessage;
export interface SmcResultSnapshot {
    wasmReady: boolean;
    modelsReady: boolean;
    backend: string;
    numThreads: number;
    useMtp: boolean;
    inputKind: 'image' | 'pdf' | null;
    pdfPageCount: number;
    msczLength: number;
    msczMagic: number[];
    musicXmlLength: number;
    musicXmlHead: string;
    musicXml: string;
    bekern: string;
    autoRotate: boolean;
    browserOcrEnabled: boolean;
    twoGearEnabled: boolean;
    barRepairEnabled: boolean;
    ocrStats: OcrStats | null;
    twoGearStats: TwoGearStats | null;
    barRepairStats: BarRepairStats | null;
    ocrRegionsCount: number;
    ocrRegions: OcrRegion[];
    proseBoxesCount: number;
    packetDocumentsCount: number;
    packetDocuments: PacketDocument[] | null;
}
declare global {
    interface Window {
        __smcGetResult?: () => SmcResultSnapshot;
    }
}
