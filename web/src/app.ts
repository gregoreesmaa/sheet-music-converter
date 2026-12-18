/**
 * Sheet Music Converter — Main UI Thread Controller.
 *
 * Keeps the UI thread lightweight and 60fps smooth:
 *   - Image decoding / PDF page rendering via pdfjs-dist onto <canvas>
 *   - Zero-copy Float32Array transfer to web/worker.js (ORT + mscz-rs WASM)
 *   - Live progress streaming, multi-page PDF stitching, and .mscz / .musicxml downloads
 */

import type { PdfDocumentProxy, PdfJsModule, PdfPageProxy } from './types/pdfjs.js';
import { shouldForwardClientLog } from './log_filter.js';
import { computeAreaBudgetDims } from './v2_runtime.js';
import type { OcrRegion, ProseBox } from './v2_runtime.js';
import { combineMusicXmlParts, cleanPartNameFromFilename } from './score_combiner.js';
import { detectCanvasSideways, dewarpCanvasVerticalStaff, stitchBekernFullPages } from './orientation.js';
import { formatConfidenceSummary } from './confidence_overlay.js';

// ---------------------------------------------------------------------------
// Types & Global Declarations
// ---------------------------------------------------------------------------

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

export type WorkerResponseMessage =
  | WorkerPageDoneMessage
  | WorkerCompileDoneMessage
  | WorkerSplitPacketDoneMessage
  | WorkerGenericDoneMessage
  | WorkerCancelledMessage;

type WorkerIncomingMessage =
  | { type: 'wasm-ready' }
  | { type: 'wasm-error'; message: string }
  | { type: 'ort-ready'; backend: string; numThreads: number }
  | { type: 'ort-error'; message: string }
  | { type: 'models-missing' }
  | {
    type: 'models-ready';
    backend: string;
    precision?: string;
    target?: string;
    numThreads: number;
    useMtp?: boolean;
    mtpK?: number;
    maxDim?: number;
    staticHw?: readonly number[] | null;
    maxTokens?: number;
    modelRoot?: string;
  }
  | { type: 'models-error'; message: string }
  | WorkerProgressMessage
  | WorkerPageDoneMessage
  | WorkerCompileDoneMessage
  | WorkerGenericDoneMessage
  | WorkerSplitPacketDoneMessage
  | { type: 'cancelled'; requestId: number }
  | { type: 'error' | 'compile-error'; requestId?: number; message?: string };

interface PendingRequest {
  resolve: (msg: WorkerResponseMessage) => void;
  reject: (err: Error) => void;
  onProgress?: (msg: WorkerProgressMessage) => void;
}

interface ExtraRecognizeOptions {
  nativeRgba?: Uint8ClampedArray | null;
  nativeW?: number;
  nativeH?: number;
  enableTwoGear?: boolean;
  enableBarRepair?: boolean;
}

interface PreprocessedPage {
  nchw: Float32Array;
  origW?: number;
  origH?: number;
  targetW: number;
  targetH: number;
  nativeRgba: Uint8ClampedArray | null;
  nativeW: number;
  nativeH: number;
  rotationDeg: number;
  autoRotated: boolean;
  dewarped: boolean;
  previewDataUrl: string | null;
}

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

interface AppState {
  worker: Worker | null;
  nextRequestId: number;
  pendingRequests: Map<number, PendingRequest>;
  activeElapsedTimer: ReturnType<typeof setInterval> | null;
  wasmReady: boolean;
  modelsReady: boolean;
  backend: string;
  precision: string;
  target: string;
  precisionMode: PrecisionMode;
  numThreads: number;
  useMtp: boolean;
  maxDim: number;
  staticHw: [number, number] | null;
  maxTokens: number;
  conversionMode: ConversionMode;
  parts: CombinePartEntry[];
  loadingPartsCount: number;
  nextPartId: number;
  rotationDeg: number;
  previewBakedDeg: number;
  autoRotate: boolean;
  dewarpEnabled: boolean;
  browserOcrEnabled: boolean;
  twoGearEnabled: boolean;
  barRepairEnabled: boolean;
  lastOcrStats: OcrStats | null;
  lastTwoGearStats: TwoGearStats | null;
  lastBarRepairStats: BarRepairStats | null;
  inputKind: 'image' | 'pdf' | null;
  loadedImage: HTMLImageElement | null;
  previewObjectUrl: string | null;
  loadSeq: number;
  pdfDoc: PdfDocumentProxy | null;
  pdfPageCount: number;
  pdfThumbUrls: string[];
  loadedFileStem: string;
  running: boolean;
  cancelRequested: boolean;
  lastMsczBytes: Uint8Array | null;
  lastMusicXml: string | null;
  lastConfidence: ConfidenceReport | null;
  lastOcrRegions: OcrRegion[];
  lastProseBoxes: PageProseBox[];
  lastPacketDocuments: PacketDocument[] | null;
  pdfjsLib: PdfJsModule | null;
  pdfjsPromise: Promise<PdfJsModule> | null;
}

interface PdfPageWithRotate extends PdfPageProxy {
  readonly rotate?: number;
}

declare global {
  interface Window {
    __smcGetResult?: () => SmcResultSnapshot;
  }
}

const PDFJS_VENDOR_BASE = './vendor/pdfjs/';
const PDFJS_CMAP_URL = './vendor/pdfjs/cmaps/';
const PDFJS_STANDARD_FONT_DATA_URL = './vendor/pdfjs/standard_fonts/';
const SAMPLE_BEKERN =
  'clef-G-2 key+1 time-4-4 quarter G 4 quarter A 4 eighth B 4 eighth C 5 quarter D 5 bar ' +
  'half E 5 quarter D 5 quarter C 5 bar quarter B 4 quarter A 4 half G 4 bar-light-heavy';

// --- Crude Rollbar-like client error & console log forwarder (POST /__log) ---
const CLIENT_SESSION_ID = Math.random().toString(36).slice(2, 10);
function sendClientLog(level: string, msg: unknown, extra: unknown = null, src = 'ui'): void {
  try {
    const body = JSON.stringify({
      sid: CLIENT_SESSION_ID,
      level,
      src,
      msg: String(msg ?? '').slice(0, 4000),
      extra: extra
        ? JSON.parse(
          JSON.stringify(extra, (_, v: unknown) =>
            v instanceof Error ? { name: v.name, message: v.message, stack: v.stack } : v,
          ),
        )
        : undefined,
      href: location.href,
    });
    if (navigator.sendBeacon) {
      navigator.sendBeacon('/__log', new Blob([body], { type: 'application/json' }));
    } else {
      fetch('/__log', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body, keepalive: true }).catch(() => {});
    }
  } catch (_) {}
}
for (const lvl of ['error', 'warn'] as const) {
  const orig = console[lvl].bind(console);
  console[lvl] = (...args: unknown[]) => {
    orig(...args);
    const text = args
      .map((a) =>
        a instanceof Error
          ? `${a.name}: ${a.message}\n${a.stack || ''}`
          : typeof a === 'object'
            ? (() => {
              try {
                return JSON.stringify(a);
              } catch {
                return String(a);
              }
            })()
            : String(a),
      )
      .join(' ');
    if (shouldForwardClientLog(text)) sendClientLog(lvl, text);
  };
}
window.addEventListener('error', (ev: ErrorEvent) => {
  sendClientLog('error', ev.message || 'window.error', {
    filename: ev.filename,
    lineno: ev.lineno,
    colno: ev.colno,
    stack: ev.error instanceof Error ? ev.error.stack : undefined,
  });
});
window.addEventListener('unhandledrejection', (ev: PromiseRejectionEvent) => {
  const r: unknown = ev.reason;
  sendClientLog('error', r instanceof Error ? `${r.name}: ${r.message}` : String(r), {
    type: 'unhandledrejection',
    stack: r instanceof Error ? r.stack : undefined,
  });
});
sendClientLog('info', 'client_boot', {
  ua: navigator.userAgent,
  isSecureContext: window.isSecureContext,
  crossOriginIsolated: window.crossOriginIsolated,
  hasSAB: typeof SharedArrayBuffer !== 'undefined',
  hasWebGPU: typeof navigator.gpu !== 'undefined',
});

// DOM refs
const DEFAULT_MODEL_KEY = 'iter38_16k';
const MODEL_DIRS: Record<string, string> = {
  iter38_16k: './models/iter38_16k',
  iter27_s2_6k: './models/iter27_s2_6k',
  exp_l5c_400: './models/exp_l5c_400',
  exp_l5c_200: './models/exp_l5c_200',
  iter26b_s2_6k: './models/iter26b_s2_6k',
  exp_l3_400: './models/exp_l3_400',
  iter24_s2_6k: './models/iter24_s2_6k',
  exp_l3_200: './models/exp_l3_200',
  iter23_s2_2k: './models/iter23_s2_2k',
  exp_l1_400: './models/exp_l1_400',
  iter18_s2_4k: './models/iter18_s2_4k',
  iter17a_4k: './models/iter17a_4k',
  student: './models',
  iter14: './models/iter14',
  iter15: './models/iter15',
};
function modelLabelForDir(dir: string | undefined): string {
  for (const [key, path] of Object.entries(MODEL_DIRS)) {
    if (path === dir) return key;
  }
  return dir || DEFAULT_MODEL_KEY;
}

function getEl<T extends HTMLElement>(id: string): T | null {
  return document.getElementById(id) as T | null;
}

const els = {
  badgeBackend: getEl<HTMLElement>('badge-backend'),
  badgeWasm: getEl<HTMLElement>('badge-wasm'),
  badgeModels: getEl<HTMLElement>('badge-models'),
  modelPicker: getEl<HTMLSelectElement>('model-picker'),
  precisionPicker: getEl<HTMLSelectElement>('precision-picker'),
  alertBanner: getEl<HTMLElement>('alert-banner'),
  modeSingleBtn: getEl<HTMLButtonElement>('mode-single-btn'),
  modeCombineBtn: getEl<HTMLButtonElement>('mode-combine-btn'),
  singleModePanel: getEl<HTMLElement>('single-mode-panel'),
  combineModePanel: getEl<HTMLElement>('combine-mode-panel'),
  partsDropZone: getEl<HTMLElement>('parts-drop-zone'),
  partsList: getEl<HTMLElement>('parts-list'),
  singleFileLabel: getEl<HTMLElement>('single-file-label'),
  singleCameraLabel: getEl<HTMLElement>('single-camera-label'),
  partsAddLabel: getEl<HTMLElement>('parts-add-label'),
  partsFileInput: getEl<HTMLInputElement>('parts-file-input'),
  btnRotateCcw: getEl<HTMLButtonElement>('btn-rotate-ccw'),
  btnRotateCw: getEl<HTMLButtonElement>('btn-rotate-cw'),
  chkAutoRotate: getEl<HTMLInputElement>('chk-auto-rotate'),
  chkDewarp: getEl<HTMLInputElement>('chk-dewarp'),
  chkBrowserOcr: getEl<HTMLInputElement>('chk-browser-ocr'),
  chkTwoGear: getEl<HTMLInputElement>('chk-two-gear'),
  chkBarRepair: getEl<HTMLInputElement>('chk-bar-repair'),
  rotationPill: getEl<HTMLElement>('rotation-pill'),
  dropZone: getEl<HTMLElement>('drop-zone'),
  dropPlaceholder: getEl<HTMLElement>('drop-placeholder'),
  previewImg: getEl<HTMLImageElement>('preview-img'),
  pdfThumbs: getEl<HTMLElement>('pdf-thumbs'),
  imgMeta: getEl<HTMLElement>('img-meta'),
  fileInput: getEl<HTMLInputElement>('file-input'),
  cameraInput: getEl<HTMLInputElement>('camera-input'),
  scoreTitle: getEl<HTMLInputElement>('score-title'),
  btnConvert: getEl<HTMLButtonElement>('btn-convert'),
  btnCancel: getEl<HTMLButtonElement>('btn-cancel'),
  statusPill: getEl<HTMLElement>('status-pill'),
  statusText: getEl<HTMLElement>('status-text'),
  progressFill: getEl<HTMLElement>('progress-fill'),
  progressTrack: document.querySelector<HTMLElement>('.progress-track'),
  statTokens: getEl<HTMLElement>('stat-tokens'),
  statSystems: getEl<HTMLElement>('stat-systems'),
  statSpeed: getEl<HTMLElement>('stat-speed'),
  statElapsed: getEl<HTMLElement>('stat-elapsed'),
  statOcr: getEl<HTMLElement>('stat-ocr'),
  statTwoGear: getEl<HTMLElement>('stat-two-gear'),
  statBarRepair: getEl<HTMLElement>('stat-bar-repair'),
  btnDownloadMscz: getEl<HTMLButtonElement>('btn-download-mscz'),
  btnDownloadXml: getEl<HTMLButtonElement>('btn-download-xml'),
  btnDownloadOcrJson: getEl<HTMLButtonElement>('btn-download-ocr-json'),
  msczSize: getEl<HTMLElement>('mscz-size'),
  xmlSize: getEl<HTMLElement>('xml-size'),
  ocrJsonSize: getEl<HTMLElement>('ocr-json-size'),
  bekernDetails: getEl<HTMLDetailsElement>('bekern-details'),
  bekernSummaryMeta: getEl<HTMLElement>('bekern-summary-meta'),
  bekernText: getEl<HTMLTextAreaElement>('bekern-text'),
  confidenceDetails: getEl<HTMLElement>('confidence-details'),
  confidencePill: getEl<HTMLElement>('confidence-pill'),
  confidenceList: getEl<HTMLElement>('confidence-list'),
  btnRecompile: getEl<HTMLButtonElement>('btn-recompile'),
  btnCopyBekern: getEl<HTMLButtonElement>('btn-copy-bekern'),
  btnSampleBekern: getEl<HTMLButtonElement>('btn-sample-bekern'),
  workCanvas: getEl<HTMLCanvasElement>('work-canvas'),
};

const state: AppState = {
  worker: null,
  nextRequestId: 1,
  pendingRequests: new Map(),
  activeElapsedTimer: null,
  wasmReady: false,
  modelsReady: false,
  backend: 'wasm',
  precision: 'int8',
  target: 'cpu',
  precisionMode: 'auto',
  numThreads: 1,
  useMtp: false,
  maxDim: 1280,
  staticHw: null,
  maxTokens: 4096,
  conversionMode: 'single', // 'single' | 'combine'
  parts: [], // [{ id, file, kind, name, pdfDoc, image, pageCount, status }]
  loadingPartsCount: 0,
  nextPartId: 1,
  rotationDeg: 0, // Manual user rotation CW: 0 | 90 | 180 | 270
  previewBakedDeg: 0, // Rotation already baked into els.previewImg.src
  autoRotate: false, // Default OFF: only rotate sideways scans when explicitly enabled
  dewarpEnabled: false, // Opt-in lightweight vertical staff-line dewarp (WebUI-P2)
  browserOcrEnabled: true, // Offline client-side PP-OCR ONNX (default ON)
  twoGearEnabled: false, // Opt-in Two-Gear high-res band tiling (enable via UI or ?two_gear=1 once iter39 Gear-2 weights land)
  barRepairEnabled: true, // Targeted high-res broken-bar zoom repair (default ON)
  lastOcrStats: null,
  lastTwoGearStats: null,
  lastBarRepairStats: null,
  inputKind: null, // 'image' | 'pdf'
  loadedImage: null,
  previewObjectUrl: null,
  loadSeq: 0,
  pdfDoc: null,
  pdfPageCount: 0,
  pdfThumbUrls: [],
  loadedFileStem: 'sheet-music',
  running: false,
  cancelRequested: false,
  lastMsczBytes: null,
  lastMusicXml: null,
  lastConfidence: null,
  lastOcrRegions: [],
  lastProseBoxes: [],
  lastPacketDocuments: null,
  pdfjsLib: null,
  pdfjsPromise: null,
};

// Expose read-only result accessor for automated E2E verification
window.__smcGetResult = (): SmcResultSnapshot => ({
  wasmReady: state.wasmReady,
  modelsReady: state.modelsReady,
  backend: state.backend,
  numThreads: state.numThreads,
  useMtp: state.useMtp,
  inputKind: state.inputKind,
  pdfPageCount: state.pdfPageCount,
  msczLength: state.lastMsczBytes ? state.lastMsczBytes.length : 0,
  msczMagic: state.lastMsczBytes && state.lastMsczBytes.length >= 4
    ? Array.from(state.lastMsczBytes.slice(0, 4))
    : [],
  musicXmlLength: state.lastMusicXml ? state.lastMusicXml.length : 0,
  musicXmlHead: state.lastMusicXml ? state.lastMusicXml.slice(0, 120) : '',
  musicXml: state.lastMusicXml || '',
  bekern: els.bekernText?.value ?? '',
  autoRotate: state.autoRotate,
  browserOcrEnabled: state.browserOcrEnabled,
  twoGearEnabled: state.twoGearEnabled,
  barRepairEnabled: state.barRepairEnabled,
  ocrStats: state.lastOcrStats || null,
  twoGearStats: state.lastTwoGearStats || null,
  barRepairStats: state.lastBarRepairStats || null,
  ocrRegionsCount: Array.isArray(state.lastOcrRegions) ? state.lastOcrRegions.length : 0,
  ocrRegions: state.lastOcrRegions || [],
  proseBoxesCount: Array.isArray(state.lastProseBoxes) ? state.lastProseBoxes.length : 0,
  packetDocumentsCount: Array.isArray(state.lastPacketDocuments) ? state.lastPacketDocuments.length : 0,
  packetDocuments: state.lastPacketDocuments || null,
});

function setBadge(el: HTMLElement | null, text: string, kind: BadgeKind = 'muted'): void {
  if (!el) return;
  el.textContent = text;
  el.className = `badge badge-${kind}`;
}

function showAlert(msg: string, kind: AlertKind = 'warn'): void {
  if (!els.alertBanner) return;
  if (!msg) {
    els.alertBanner.classList.add('hidden');
    return;
  }
  els.alertBanner.textContent = msg;
  els.alertBanner.className = `alert-banner${kind === 'error' ? ' alert-error' : kind === 'ok' ? ' alert-ok' : ''}`;
}

function setProgress(pct: number, statusText?: string, pillText?: string): void {
  const clamped = Math.max(0, Math.min(100, pct));
  if (els.progressFill) els.progressFill.style.width = `${clamped.toFixed(1)}%`;
  if (els.progressTrack) els.progressTrack.setAttribute('aria-valuenow', String(Math.round(clamped)));
  if (statusText !== undefined && els.statusText) els.statusText.textContent = statusText;
  if (pillText !== undefined && els.statusPill) els.statusPill.textContent = pillText;
}

function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(2)} MB`;
}

function updateConvertButtonState(): void {
  if (!els.btnConvert) return;
  if (state.conversionMode === 'combine') {
    const n = state.parts.length;
    els.btnConvert.textContent =
      n > 0
        ? `Convert & Combine ${n} Part${n === 1 ? '' : 's'} (.mscz)`
        : 'Convert & Combine Parts (.mscz)';
    els.btnConvert.disabled = !(state.modelsReady && n >= 1 && !state.running && state.loadingPartsCount === 0);
    return;
  }
  els.btnConvert.textContent = 'Convert to MuseScore';
  const hasInput =
    (state.inputKind === 'image' && Boolean(state.loadedImage)) ||
    (state.inputKind === 'pdf' && Boolean(state.pdfDoc) && state.pdfPageCount > 0);
  els.btnConvert.disabled = !(state.modelsReady && hasInput && !state.running);
}

const PRECISION_STORAGE_KEY = 'omr_precision_mode';
const VALID_PRECISION_MODES = new Set<PrecisionMode>(['auto', 'webgpu_fp16', 'webnn', 'cpu_fp16', 'cpu']);

function normalizePrecisionMode(raw: string | null | undefined): PrecisionMode {
  const s = String(raw || '').trim().toLowerCase();
  if (s === 'wasm_fp16' || s === 'fp16_cpu' || s === 'cpu_fp16') return 'cpu_fp16';
  if (s === 'webgpu_fp16' || s === 'fp16_webgpu') return 'webgpu_fp16';
  if (s === 'webnn' || s === 'npu') return 'webnn';
  if (s === 'cpu' || s === 'wasm' || s === 'int8') return 'cpu';
  return VALID_PRECISION_MODES.has(s as PrecisionMode) ? (s as PrecisionMode) : 'auto';
}

function resolveInitialPrecisionMode(params: URLSearchParams): PrecisionMode {
  const fromUrl = params.get('precision') || params.get('backend');
  if (fromUrl) return normalizePrecisionMode(fromUrl);
  try {
    const saved = localStorage.getItem(PRECISION_STORAGE_KEY);
    if (saved) return normalizePrecisionMode(saved);
  } catch (_) {}
  return 'auto';
}

function formatBackendBadge(
  backend: string,
  precision: string,
  useMtp: boolean,
  mtpK: number | undefined,
  numThreads: number,
): string {
  const precTag = precision === 'fp16' ? 'FP16 Full' : precision === 'fp16_int4' ? 'W4A16' : precision === 'int8' ? 'INT8' : '';
  if (backend === 'webgpu') {
    const p = precision === 'fp16' ? ' FP16' : precision === 'fp16_int4' ? ' W4A16' : '';
    return useMtp ? `ORT: WebGPU${p} (MTP-${mtpK || 4})` : `ORT: WebGPU${p} (Worker)`;
  }
  if (backend === 'webnn') {
    return useMtp ? `ORT: WebNN NPU (MTP-${mtpK || 4})` : 'ORT: WebNN NPU (Static INT8)';
  }
  return `ORT: WASM${precTag ? ` ${precTag}` : ' SIMD'} (${numThreads}T)`;
}

let pickersBound = false;

// ---------------------------------------------------------------------------
// Web Worker lifecycle & messaging
// ---------------------------------------------------------------------------

function initWorker(): void {
  if (state.pendingRequests.size > 0) {
    const resetErr = new Error('Worker restarted');
    for (const [, req] of state.pendingRequests) {
      try {
        req.reject(resetErr);
      } catch (_) {}
    }
    state.pendingRequests.clear();
  }
  if (state.worker) {
    try {
      state.worker.terminate();
    } catch (_) {}
    state.worker = null;
  }
  state.modelsReady = false;
  state.wasmReady = false;
  updateConvertButtonState();
  setBadge(els.badgeBackend, 'ORT: Loading…', 'muted');
  setBadge(els.badgeModels, 'Models: Loading…', 'muted');

  const worker = new Worker('./worker.js', { type: 'module' });
  state.worker = worker;

  worker.onerror = (err: ErrorEvent) => {
    console.error('Worker error:', err);
    const errMsg = err.message || 'unexpected failure';
    const workerErr = new Error(`Worker error: ${errMsg}`);
    for (const [, req] of state.pendingRequests) {
      try {
        req.reject(workerErr);
      } catch (_) {}
    }
    state.pendingRequests.clear();
    if (state.activeElapsedTimer !== null) {
      clearInterval(state.activeElapsedTimer);
      state.activeElapsedTimer = null;
    }
    if (state.worker === worker) {
      try {
        worker.terminate();
      } catch (_) {}
      state.worker = null;
    }
    state.modelsReady = false;
    state.wasmReady = false;
    state.running = false;
    if (els.btnCancel) els.btnCancel.classList.add('hidden');
    updateConvertButtonState();
    showAlert(`Worker error: ${errMsg}`, 'error');
  };

  worker.onmessage = (event: MessageEvent<WorkerIncomingMessage>) => {
    const msg = event.data;
    if (!msg || typeof msg.type !== 'string') return;

    switch (msg.type) {
      case 'wasm-ready':
        state.wasmReady = true;
        setBadge(els.badgeWasm, 'mscz-rs WASM: Ready', 'ok');
        break;

      case 'wasm-error':
        setBadge(els.badgeWasm, 'mscz-rs WASM: Error', 'err');
        showAlert(`Failed to initialize mscz-rs WebAssembly: ${msg.message}`, 'error');
        break;

      case 'ort-ready':
        state.backend = msg.backend;
        state.numThreads = msg.numThreads;
        setBadge(
          els.badgeBackend,
          msg.backend === 'webgpu'
            ? 'ORT: WebGPU (Worker)'
            : `ORT: WASM SIMD (${msg.numThreads}T)`,
          'ok',
        );
        setBadge(els.badgeModels, 'Models: Loading…', 'muted');
        setProgress(0, 'Loading UniOMR encoder & decoder ONNX models in worker…', 'Loading');
        break;

      case 'ort-error':
        setBadge(els.badgeBackend, 'ORT: Unavailable', 'err');
        showAlert(`ONNX Runtime Web could not be loaded: ${msg.message}`, 'error');
        break;

      case 'models-missing':
        setBadge(els.badgeModels, 'Models: Missing', 'warn');
        showAlert(
          'ONNX models not found in web/models/ yet (missing vocab.json). Export UniOMR ONNX weights to web/models/ and refresh, or click "Load Sample (Test WASM)" below to verify .mscz generation.',
          'warn',
        );
        break;

      case 'models-ready':
        state.backend = msg.backend;
        state.precision = msg.precision || (msg.backend === 'webgpu' ? 'fp16' : 'int8');
        state.target = msg.target || msg.backend;
        state.numThreads = msg.numThreads;
        state.useMtp = Boolean(msg.useMtp);
        state.maxDim = msg.maxDim || 1280;
        state.staticHw = Array.isArray(msg.staticHw) && msg.staticHw.length === 2
          ? [Number(msg.staticHw[0]), Number(msg.staticHw[1])]
          : null;
        state.maxTokens = msg.maxTokens || 4096;
        state.modelsReady = true;
        setBadge(
          els.badgeBackend,
          formatBackendBadge(state.backend, state.precision, state.useMtp, msg.mtpK, state.numThreads),
          'ok',
        );
        setBadge(els.badgeModels, `Models: Ready (${modelLabelForDir(msg.modelRoot)})`, 'ok');
        setProgress(
          0,
          state.conversionMode === 'combine'
            ? 'Ready. Add 1 PDF or image per instrument part.'
            : 'Ready. Drop a sheet music image or PDF.',
          'Ready',
        );
        updateConvertButtonState();
        break;

      case 'models-error':
        setBadge(els.badgeModels, 'Models: Load Failed', 'err');
        showAlert(
          `Could not load UniOMR ONNX models from web/models/: ${msg.message}. You can still test .mscz compilation with "Load Sample (Test WASM)".`,
          'warn',
        );
        setProgress(0, 'Waiting for ONNX models in web/models/.', 'No Models');
        break;

      case 'progress':
      case 'sys-progress': {
        const req = state.pendingRequests.get(msg.requestId);
        if (req && typeof req.onProgress === 'function') {
          req.onProgress(msg);
        }
        break;
      }

      case 'page-done':
      case 'compile-done':
      case 'ocr-regions-done':
      case 'ocr-crop-done':
      case 'split-packet-done': {
        const req = state.pendingRequests.get(msg.requestId);
        if (req) {
          state.pendingRequests.delete(msg.requestId);
          req.resolve(msg);
        }
        break;
      }

      case 'cancelled': {
        const req = state.pendingRequests.get(msg.requestId);
        if (req) {
          state.pendingRequests.delete(msg.requestId);
          req.resolve({ cancelled: true });
        }
        break;
      }

      case 'error':
      case 'compile-error': {
        const req = msg.requestId !== undefined ? state.pendingRequests.get(msg.requestId) : undefined;
        if (req && msg.requestId !== undefined) {
          state.pendingRequests.delete(msg.requestId);
          req.reject(new Error(msg.message || 'Worker operation failed'));
        }
        break;
      }

      default:
        break;
    }
  };

  const params = new URLSearchParams(location.search);
  const modelKey = params.get('model') || DEFAULT_MODEL_KEY;
  const modelDir = MODEL_DIRS[modelKey] || MODEL_DIRS[DEFAULT_MODEL_KEY];

  if (!pickersBound) {
    state.precisionMode = resolveInitialPrecisionMode(params);
    const modelPicker = els.modelPicker;
    if (modelPicker) {
      modelPicker.value = MODEL_DIRS[modelKey] ? modelKey : DEFAULT_MODEL_KEY;
      modelPicker.addEventListener('change', () => {
        const nextParams = new URLSearchParams(location.search);
        nextParams.set('model', modelPicker.value);
        location.search = nextParams.toString();
      });
    }
    const precisionPicker = els.precisionPicker;
    if (precisionPicker) {
      precisionPicker.value = state.precisionMode;
      precisionPicker.addEventListener('change', () => {
        if (state.running) {
          precisionPicker.value = state.precisionMode;
          showAlert('Cancel or wait for the active conversion to finish before changing precision.', 'warn');
          return;
        }
        const nextMode = normalizePrecisionMode(precisionPicker.value);
        state.precisionMode = nextMode;
        try {
          localStorage.setItem(PRECISION_STORAGE_KEY, nextMode);
        } catch (_) {}
        const nextParams = new URLSearchParams(location.search);
        if (nextParams.has('backend') || nextParams.has('precision')) {
          nextParams.delete('backend');
          if (nextMode === 'auto') nextParams.delete('precision');
          else nextParams.set('precision', nextMode);
          const qs = nextParams.toString();
          history.replaceState(null, '', qs ? `${location.pathname}?${qs}` : location.pathname);
        }
        showAlert('');
        initWorker();
      });
    }
    pickersBound = true;
  }

  const rawBackendParam = params.get('backend');
  const forceBackend =
    state.precisionMode !== 'auto'
      ? state.precisionMode
      : (rawBackendParam && !VALID_PRECISION_MODES.has(rawBackendParam.toLowerCase() as PrecisionMode) ? rawBackendParam : undefined);
  worker.postMessage({ type: 'init', forceBackend, modelDir, modelKey });
}

function workerRecognizePage(
  nchwFloat32: Float32Array,
  width: number,
  height: number,
  pageIndex: number,
  pageCount: number,
  onProgress: ((msg: WorkerProgressMessage) => void) | undefined,
  prevTailState: unknown[] | null = null,
  enableBrowserOcr = state.browserOcrEnabled,
  extraOpts: ExtraRecognizeOptions = {},
): Promise<WorkerPageDoneMessage | WorkerCancelledMessage> {
  const requestId = state.nextRequestId++;
  const {
    nativeRgba = null,
    nativeW = width,
    nativeH = height,
    enableTwoGear = state.twoGearEnabled,
    enableBarRepair = state.barRepairEnabled,
  } = extraOpts || {};
  const transfer: Transferable[] = [nchwFloat32.buffer];
  let nativeRgbaBuffer: ArrayBufferLike | null = null;
  if (nativeRgba && nativeRgba.buffer) {
    nativeRgbaBuffer = nativeRgba.buffer;
    transfer.push(nativeRgbaBuffer);
  }
  return new Promise((resolve, reject) => {
    if (!state.worker) {
      reject(new Error('Worker not initialized'));
      return;
    }
    state.pendingRequests.set(requestId, {
      resolve: (msg) => resolve(msg as WorkerPageDoneMessage | WorkerCancelledMessage),
      reject,
      onProgress,
    });
    state.worker.postMessage(
      {
        type: 'recognize-page',
        requestId,
        nchwBuffer: nchwFloat32.buffer,
        width,
        height,
        nativeRgbaBuffer,
        nativeWidth: nativeW,
        nativeHeight: nativeH,
        pageIndex,
        pageCount,
        prevTailState,
        enableBrowserOcr: Boolean(enableBrowserOcr),
        enableTwoGear: Boolean(enableTwoGear),
        enableBarRepair: Boolean(enableBarRepair),
      },
      transfer,
    );
  });
}

function workerCompileBekern(bekern: string, title: string): Promise<WorkerCompileDoneMessage> {
  const requestId = state.nextRequestId++;
  return new Promise((resolve, reject) => {
    if (!state.worker) {
      reject(new Error('Worker not initialized'));
      return;
    }
    state.pendingRequests.set(requestId, {
      resolve: (msg) => resolve(msg as WorkerCompileDoneMessage),
      reject,
    });
    state.worker.postMessage({
      type: 'compile',
      requestId,
      bekern,
      title,
    });
  });
}

function workerCompileMusicXml(musicXml: string, title: string): Promise<WorkerCompileDoneMessage> {
  const requestId = state.nextRequestId++;
  return new Promise((resolve, reject) => {
    if (!state.worker) {
      reject(new Error('Worker not initialized'));
      return;
    }
    state.pendingRequests.set(requestId, {
      resolve: (msg) => resolve(msg as WorkerCompileDoneMessage),
      reject,
    });
    state.worker.postMessage({
      type: 'compile-musicxml',
      requestId,
      musicXml,
      title,
    });
  });
}

function workerSplitPacketPages(
  pages: PacketPageDescriptor[],
  opts: Record<string, unknown> = {},
): Promise<WorkerSplitPacketDoneMessage> {
  const requestId = state.nextRequestId++;
  return new Promise((resolve, reject) => {
    if (!state.worker) {
      reject(new Error('Worker not initialized'));
      return;
    }
    state.pendingRequests.set(requestId, {
      resolve: (msg) => resolve(msg as WorkerSplitPacketDoneMessage),
      reject,
    });
    state.worker.postMessage({
      type: 'split-packet-pages',
      requestId,
      pages,
      opts,
    });
  });
}

function buildPacketPageDescriptor(
  pageRes: WorkerPageDoneMessage,
  pageIdx: number,
  pageHeightPx: number,
): PacketPageDescriptor {
  const bekernStr = String(pageRes?.bekern || '').trim();
  const tokens = bekernStr ? bekernStr.split(/\s+/) : [];
  let measureCount = 0;
  let lastBar: string | null = null;
  for (const tok of tokens) {
    if (tok.startsWith('bar') && tok !== 'bar-rest') {
      measureCount += 1;
      lastBar = tok;
    }
  }
  const systems = Number(pageRes?.systems || 0);
  return {
    page_index: pageIdx - 1,
    staff_count: systems > 0 ? systems : (tokens.length > 0 ? 1 : 0),
    tokens,
    bekern: bekernStr,
    prose_boxes: Array.isArray(pageRes?.prose_boxes) ? pageRes.prose_boxes : [],
    ocr_regions: Array.isArray(pageRes?.ocr_regions) ? pageRes.ocr_regions : [],
    page_height_px: Number(pageHeightPx || 1000),
    measure_count: measureCount,
    last_bar: lastBar,
  };
}

function updateOcrRegionsUi(
  ocrRegions: OcrRegion[],
  proseBoxes: PageProseBox[] = [],
  packetDocuments: PacketDocument[] | null = null,
): void {
  state.lastOcrRegions = Array.isArray(ocrRegions) ? ocrRegions : [];
  state.lastProseBoxes = Array.isArray(proseBoxes) ? proseBoxes : [];
  state.lastPacketDocuments = Array.isArray(packetDocuments) ? packetDocuments : null;
  if (!els.btnDownloadOcrJson) return;

  const nRegions = state.lastOcrRegions.length;
  const nDocs = state.lastPacketDocuments ? state.lastPacketDocuments.length : 0;
  const shouldShow = nRegions > 0 || nDocs > 1;
  els.btnDownloadOcrJson.classList.toggle('hidden', !shouldShow);
  els.btnDownloadOcrJson.disabled = !shouldShow;
  if (shouldShow && els.ocrJsonSize) {
    const docTag = nDocs > 1 ? ` · ${nDocs} split documents` : '';
    const payload = state.lastPacketDocuments
      ? { ocr_regions: state.lastOcrRegions, documents: state.lastPacketDocuments }
      : { ocr_regions: state.lastOcrRegions };
    const bytes = new TextEncoder().encode(JSON.stringify(payload)).length;
    els.ocrJsonSize.textContent = `${nRegions} OCR region${nRegions === 1 ? '' : 's'}${docTag} · ${formatBytes(bytes)}`;
  }
}

// ---------------------------------------------------------------------------
// Canvas preprocessing (main thread, ~15 ms) -> NCHW Float32Array [0, 1]
// ---------------------------------------------------------------------------

function canvasToNchw(canvas: HTMLCanvasElement): { nchw: Float32Array; targetW: number; targetH: number } {
  const targetW = canvas.width;
  const targetH = canvas.height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('2D canvas context unavailable');
  const rgba = ctx.getImageData(0, 0, targetW, targetH).data;
  const hw = targetW * targetH;
  const nchw = new Float32Array(3 * hw);
  const inv255 = 1.0 / 255.0;

  for (let i = 0; i < hw; i++) {
    const p = i * 4;
    nchw[i] = rgba[p] * inv255;
    nchw[hw + i] = rgba[p + 1] * inv255;
    nchw[2 * hw + i] = rgba[p + 2] * inv255;
  }
  return { nchw, targetW, targetH };
}

function updateRotationUi(autoAppliedDeg: number | null = null): void {
  const deg = ((state.rotationDeg % 360) + 360) % 360;
  if (els.rotationPill) {
    els.rotationPill.textContent =
      autoAppliedDeg ? `${autoAppliedDeg}° CW (auto)` : `${deg}°`;
  }
  if (els.previewImg) {
    const relDeg = (((deg - (state.previewBakedDeg || 0)) % 360) + 360) % 360;
    els.previewImg.style.transform = relDeg ? `rotate(${relDeg}deg)` : '';
  }
}

function drawImageRotatedToCanvas(
  img: CanvasImageSource,
  canvas: HTMLCanvasElement,
  targetW: number,
  targetH: number,
  rotationDeg: number,
): void {
  const deg = ((rotationDeg % 360) + 360) % 360;
  canvas.width = targetW;
  canvas.height = targetH;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('2D canvas context unavailable');
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, targetW, targetH);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.save();
  if (deg === 90) {
    ctx.translate(targetW, 0);
    ctx.rotate(Math.PI / 2);
    ctx.drawImage(img, 0, 0, targetH, targetW);
  } else if (deg === 180) {
    ctx.translate(targetW, targetH);
    ctx.rotate(Math.PI);
    ctx.drawImage(img, 0, 0, targetW, targetH);
  } else if (deg === 270) {
    ctx.translate(0, targetH);
    ctx.rotate(-Math.PI / 2);
    ctx.drawImage(img, 0, 0, targetH, targetW);
  } else {
    ctx.drawImage(img, 0, 0, targetW, targetH);
  }
  ctx.restore();
}

function preprocessImageToNchw(
  img: HTMLImageElement,
  maxDim: number,
  { needPreview = true }: { needPreview?: boolean } = {},
): PreprocessedPage {
  const rawW = img.naturalWidth || img.width;
  const rawH = img.naturalHeight || img.height;
  const effMaxDim = Math.max(512, Number(maxDim) || 1072);
  let rotDeg = ((state.rotationDeg % 360) + 360) % 360;
  let autoRotated = false;

  const canvas = els.workCanvas;
  if (!canvas) throw new Error('Work canvas element missing');

  // Auto-detect sideways (vertical-staff) scans when user has not manually rotated
  if (state.autoRotate && rotDeg === 0) {
    const probeScale = Math.min(1.0, 420 / Math.max(rawW, rawH));
    drawImageRotatedToCanvas(
      img,
      canvas,
      Math.max(32, Math.round(rawW * probeScale)),
      Math.max(32, Math.round(rawH * probeScale)),
      0,
    );
    const orient = detectCanvasSideways(canvas);
    if (orient.isSideways) {
      rotDeg = orient.suggestedRotationCw;
      autoRotated = true;
      updateRotationUi(rotDeg);
      showAlert(
        `Auto-rotated sideways scan ${rotDeg}° CW for upright staves (ratio=${orient.ratio.toFixed(1)}×). Use Rotate buttons to override.`,
        'ok',
      );
    }
  }

  const swapped = rotDeg === 90 || rotDeg === 270;
  const origW = swapped ? rawH : rawW;
  const origH = swapped ? rawW : rawH;
  const useStaticHw = Array.isArray(state.staticHw) && state.staticHw[0] > 0 && state.staticHw[1] > 0;
  const { targetW, targetH } = useStaticHw && state.staticHw
    ? { targetW: state.staticHw[1], targetH: state.staticHw[0] }
    : computeAreaBudgetDims(origW, origH, {
      maxDim: effMaxDim,
      maxEdge: 2048,
      minLongEdge: Math.min(1280, effMaxDim),
      upscaleToBudget: false,
    });

  drawImageRotatedToCanvas(img, canvas, targetW, targetH, rotDeg);

  let dewarped = false;
  if (state.dewarpEnabled) {
    const dw = dewarpCanvasVerticalStaff(canvas);
    if (!dw.skipped) {
      dewarped = true;
      showAlert(
        `Applied vertical staff dewarp (Δy=${dw.peakToPeakPx.toFixed(1)} px in ${dw.dewarpMs.toFixed(1)} ms).`,
        'ok',
      );
    }
  }

  const previewDataUrl =
    needPreview && (autoRotated || dewarped || rotDeg !== 0)
      ? canvas.toDataURL('image/jpeg', 0.85)
      : null;
  const { nchw } = canvasToNchw(canvas);

  let nativeRgba: Uint8ClampedArray | null = null;
  let nativeW = targetW;
  let nativeH = targetH;
  if (state.twoGearEnabled || state.barRepairEnabled) {
    const maxNativeEdge = 3600;
    const natScale = Math.min(1.0, maxNativeEdge / Math.max(origW, origH, 1));
    const candW = Math.max(targetW, Math.round(origW * natScale));
    const candH = Math.max(targetH, Math.round(origH * natScale));
    if (!dewarped && (candW > targetW || candH > targetH)) {
      nativeW = candW;
      nativeH = candH;
      drawImageRotatedToCanvas(img, canvas, nativeW, nativeH, rotDeg);
    }
    const natCtx = canvas.getContext('2d', { willReadFrequently: true });
    if (!natCtx) throw new Error('2D canvas context unavailable');
    nativeRgba = new Uint8ClampedArray(natCtx.getImageData(0, 0, nativeW, nativeH).data);
  }

  canvas.width = 0;
  canvas.height = 0;
  return {
    nchw,
    origW,
    origH,
    targetW,
    targetH,
    nativeRgba,
    nativeW,
    nativeH,
    rotationDeg: rotDeg,
    autoRotated,
    dewarped,
    previewDataUrl,
  };
}

// ---------------------------------------------------------------------------
// Lazy client-side PDF loader (pdfjs-dist v4 ESM + same-origin Blob module worker)
// ---------------------------------------------------------------------------

async function loadPdfJs(): Promise<PdfJsModule> {
  if (state.pdfjsLib) return state.pdfjsLib;
  if (state.pdfjsPromise) return state.pdfjsPromise;

  state.pdfjsPromise = (async () => {
    const pdfjsLib = (await import(`${PDFJS_VENDOR_BASE}pdf.min.mjs`)) as PdfJsModule;
    pdfjsLib.GlobalWorkerOptions.workerSrc = new URL('./vendor/pdfjs/pdf.worker.min.mjs', import.meta.url).href;
    state.pdfjsLib = pdfjsLib;
    return pdfjsLib;
  })();

  try {
    return await state.pdfjsPromise;
  } catch (err) {
    state.pdfjsPromise = null;
    throw err;
  }
}

async function renderPdfPageToNchw(
  pdfDoc: PdfDocumentProxy,
  pageNumber: number,
  maxDim: number,
  { needPreview = true }: { needPreview?: boolean } = {},
): Promise<PreprocessedPage> {
  const page = (await pdfDoc.getPage(pageNumber)) as PdfPageWithRotate;
  try {
    const effMaxDim = Math.max(512, Number(maxDim) || 1072);
    const canvas = els.workCanvas;
    if (!canvas) throw new Error('Work canvas element missing');
    let rotDeg = ((state.rotationDeg % 360) + 360) % 360;
    let autoRotated = false;

    const renderAtRotation = async (
      extraRotDeg: number,
      maxDimOverride: number | null = null,
    ): Promise<{ targetW: number; targetH: number }> => {
      const totalRot = ((Number(page.rotate || 0) + extraRotDeg) % 360 + 360) % 360;
      const baseVp = page.getViewport({ scale: 1.0, rotation: totalRot });
      const dim = maxDimOverride || effMaxDim;
      const useStaticHw = !maxDimOverride && Array.isArray(state.staticHw) && state.staticHw[0] > 0 && state.staticHw[1] > 0;
      const { targetW, targetH } = useStaticHw && state.staticHw
        ? { targetW: state.staticHw[1], targetH: state.staticHw[0] }
        : computeAreaBudgetDims(baseVp.width, baseVp.height, {
          maxDim: dim,
          maxEdge: 2048,
          minLongEdge: Math.min(1280, dim),
          upscaleToBudget: true,
        });
      canvas.width = targetW;
      canvas.height = targetH;
      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      if (!ctx) throw new Error('2D canvas context unavailable');
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, targetW, targetH);
      const fitScale = Math.min(targetW / baseVp.width, targetH / baseVp.height);
      const vp = page.getViewport({ scale: fitScale, rotation: totalRot });
      const offsetX = Math.floor((targetW - vp.width) / 2);
      const offsetY = Math.floor((targetH - vp.height) / 2);
      ctx.save();
      ctx.translate(offsetX, offsetY);
      await page.render({ canvasContext: ctx, viewport: vp }).promise;
      ctx.restore();
      return { targetW, targetH };
    };

    // Fast orientation probe on sideways PDFs (e.g. landscape full scores scanned as portrait)
    if (state.autoRotate && rotDeg === 0) {
      await renderAtRotation(0, 420);
      const orient = detectCanvasSideways(canvas);
      if (orient.isSideways) {
        rotDeg = orient.suggestedRotationCw;
        autoRotated = true;
        updateRotationUi(rotDeg);
        showAlert(
          `Auto-rotated sideways PDF page ${pageNumber} by ${rotDeg}° CW for upright staves (ratio=${orient.ratio.toFixed(1)}×). Use Rotate buttons to override.`,
          'ok',
        );
      }
    }

    const { targetW, targetH } = await renderAtRotation(rotDeg);
    let dewarped = false;
    if (state.dewarpEnabled) {
      const dw = dewarpCanvasVerticalStaff(canvas);
      dewarped = !dw.skipped;
    }
    const previewDataUrl = needPreview ? canvas.toDataURL('image/jpeg', 0.82) : null;
    const { nchw } = canvasToNchw(canvas);
    let nativeRgba: Uint8ClampedArray | null = null;
    const nativeW = targetW;
    const nativeH = targetH;
    if (state.twoGearEnabled || state.barRepairEnabled) {
      const natCtx = canvas.getContext('2d', { willReadFrequently: true });
      if (!natCtx) throw new Error('2D canvas context unavailable');
      nativeRgba = new Uint8ClampedArray(natCtx.getImageData(0, 0, nativeW, nativeH).data);
    }
    canvas.width = 0;
    canvas.height = 0;
    return { nchw, targetW, targetH, nativeRgba, nativeW, nativeH, previewDataUrl, rotationDeg: rotDeg, autoRotated, dewarped };
  } finally {
    try {
      if (typeof page.cleanup === 'function') page.cleanup();
    } catch (_) {}
  }
}

const MAX_EAGER_PDF_THUMBS = 24;

async function renderPdfThumbnails(pdfDoc: PdfDocumentProxy, seq: number): Promise<void> {
  if (!els.pdfThumbs) return;
  els.pdfThumbs.innerHTML = '';
  state.pdfThumbUrls = [];
  const numPages = pdfDoc.numPages;
  const eagerCount = Math.min(numPages, MAX_EAGER_PDF_THUMBS);

  const thumbCanvas = document.createElement('canvas');
  const thumbCtx = thumbCanvas.getContext('2d');
  if (!thumbCtx) throw new Error('2D canvas context unavailable');

  try {
    for (let p = 1; p <= eagerCount; p++) {
      if (seq !== state.loadSeq) return;
      const page = await pdfDoc.getPage(p);
      let url = '';
      try {
        if (seq !== state.loadSeq) return;
        const baseVp = page.getViewport({ scale: 1.0 });
        const scale = Math.min(180 / Math.max(baseVp.width, 1), 240 / Math.max(baseVp.height, 1));
        const vp = page.getViewport({ scale });
        thumbCanvas.width = Math.max(1, Math.round(vp.width));
        thumbCanvas.height = Math.max(1, Math.round(vp.height));
        thumbCtx.fillStyle = '#ffffff';
        thumbCtx.fillRect(0, 0, thumbCanvas.width, thumbCanvas.height);
        await page.render({ canvasContext: thumbCtx, viewport: vp }).promise;
        if (seq !== state.loadSeq) return;
        url = thumbCanvas.toDataURL('image/jpeg', 0.8);
      } finally {
        try {
          if (typeof page.cleanup === 'function') page.cleanup();
        } catch (_) {}
      }

      if (seq !== state.loadSeq) return;
      state.pdfThumbUrls.push(url);

      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `pdf-thumb${p === 1 ? ' active' : ''}`;
      btn.dataset.page = String(p);
      btn.innerHTML = `<img src="${url}" alt="PDF page ${p}" /><span class="pdf-thumb-label">Page ${p}</span>`;
      btn.addEventListener('click', () => {
        setActivePdfThumb(p);
        if (els.previewImg) els.previewImg.src = url;
        updateRotationUi();
      });
      els.pdfThumbs.appendChild(btn);
    }

    if (seq !== state.loadSeq) return;
    if (numPages > eagerCount) {
      const note = document.createElement('span');
      note.className = 'meta-pill';
      note.textContent = `+${numPages - eagerCount} more page${numPages - eagerCount === 1 ? '' : 's'} (all ${numPages} will convert)`;
      els.pdfThumbs.appendChild(note);
    }

    els.pdfThumbs.classList.remove('hidden');
    if (state.pdfThumbUrls[0]) {
      if (els.previewImg) {
        els.previewImg.src = state.pdfThumbUrls[0];
        els.previewImg.classList.remove('hidden');
      }
      if (els.dropPlaceholder) els.dropPlaceholder.classList.add('hidden');
      updateRotationUi();
    }
  } finally {
    thumbCanvas.width = 0;
    thumbCanvas.height = 0;
  }
}

function setActivePdfThumb(pageNumber: number, markDoneUpTo = 0): void {
  if (!els.pdfThumbs) return;
  const buttons = els.pdfThumbs.querySelectorAll<HTMLButtonElement>('.pdf-thumb');
  for (const btn of buttons) {
    const p = Number(btn.dataset.page);
    btn.classList.toggle('active', p === pageNumber);
    if (markDoneUpTo > 0) {
      btn.classList.toggle('done', p <= markDoneUpTo);
    }
  }
}

// ---------------------------------------------------------------------------
// Compilation & Downloads (via worker)
// ---------------------------------------------------------------------------

function renderConfidenceOverlay(confidence: ConfidenceReport | null): void {
  state.lastConfidence = confidence || null;
  if (!els.confidenceDetails || !els.confidencePill || !els.confidenceList) return;
  if (!confidence || !confidence.summary || confidence.summary.totalMeasures === 0) {
    els.confidenceDetails.classList.add('hidden');
    els.confidenceList.innerHTML = '';
    return;
  }
  const fmt = formatConfidenceSummary(confidence.summary);
  els.confidencePill.textContent = fmt.text;
  els.confidencePill.className = `conf-pill conf-${fmt.level}`;
  els.confidenceList.innerHTML = '';
  const flagged = Array.isArray(confidence.flagged) ? confidence.flagged : [];
  if (flagged.length === 0) {
    const cleanMsg = document.createElement('span');
    cleanMsg.className = 'conf-bar-chip';
    cleanMsg.textContent = `All ${confidence.summary.totalMeasures} measure(s) have high confidence (mean H=${confidence.summary.meanEntropy.toFixed(2)}).`;
    els.confidenceList.appendChild(cleanMsg);
  } else {
    for (const m of flagged) {
      const chip = document.createElement('span');
      chip.className = `conf-bar-chip ${m.level}`;
      const pagePrefix = m.page && m.page > 1 ? `P${m.page} · ` : '';
      const guardTag = m.guardTriggered ? ' · guard' : '';
      chip.textContent = `${pagePrefix}Sys ${m.sys} · Bar ${m.bar} (H=${Number(m.meanEntropy).toFixed(2)}${guardTag})`;
      els.confidenceList.appendChild(chip);
    }
  }
  els.confidenceDetails.classList.remove('hidden');
}

async function compileAndEnableDownloads(bekernString: string): Promise<boolean | 'empty'> {
  if (!state.wasmReady) {
    showAlert('mscz-rs WASM is not ready yet.', 'error');
    return false;
  }
  const title = ((els.scoreTitle?.value) || state.loadedFileStem || 'Untitled Score').trim();
  const trimmed = String(bekernString || '').trim();
  const tokCount = trimmed ? trimmed.split(/\s+/).length : 0;
  if (els.bekernSummaryMeta) {
    els.bekernSummaryMeta.textContent = tokCount > 0 ? `${tokCount} tokens` : '0 tokens (no music detected)';
  }

  // Valid negative-control / non-music prediction (0 tokens): never trigger a red compile error.
  if (tokCount === 0) {
    state.lastMsczBytes = null;
    state.lastMusicXml = null;
    if (els.btnDownloadMscz) els.btnDownloadMscz.disabled = true;
    if (els.btnDownloadXml) els.btnDownloadXml.disabled = true;
    if (els.msczSize) els.msczSize.textContent = 'No musical notation detected';
    if (els.xmlSize) els.xmlSize.textContent = 'No musical notation detected';
    return 'empty';
  }

  try {
    const res = await workerCompileBekern(bekernString, title);
    const msczBytes = new Uint8Array(res.msczBuffer);
    const xmlStr = res.musicXml;

    state.lastMsczBytes = msczBytes;
    state.lastMusicXml = xmlStr;

    if (els.btnDownloadMscz) els.btnDownloadMscz.disabled = false;
    if (els.btnDownloadXml) els.btnDownloadXml.disabled = false;
    const dropped = Number(res.droppedMeasures || 0);
    const dropSuffix = dropped > 0 ? ` · ${dropped} malformed measure(s) dropped` : '';
    if (els.msczSize) {
      els.msczSize.textContent = `Native MuseScore 4 archive · ${formatBytes(msczBytes.length)}${dropSuffix}`;
    }
    if (els.xmlSize) {
      els.xmlSize.textContent = `MusicXML 3.1 partwise · ${formatBytes(new TextEncoder().encode(xmlStr).length)}${dropSuffix}`;
    }
    if (dropped > 0) {
      showAlert(
        `Compiled with measure-by-measure fallback: dropped ${dropped} malformed measure(s).`,
        'warn',
      );
    }
    return true;
  } catch (err) {
    console.error('mscz-rs WASM compile failed:', err);
    state.lastMsczBytes = null;
    state.lastMusicXml = null;
    if (els.btnDownloadMscz) els.btnDownloadMscz.disabled = true;
    if (els.btnDownloadXml) els.btnDownloadXml.disabled = true;
    const message = err instanceof Error ? err.message : String(err);
    showAlert(`mscz-rs compilation warning: ${message}`, 'error');
    return false;
  }
}

// ---------------------------------------------------------------------------
// Main conversion pipeline (Single Image OR Multi-Page PDF)
// ---------------------------------------------------------------------------

async function runConversion(): Promise<void> {
  if (!state.modelsReady || state.running) return;
  if (state.inputKind === 'image' && !state.loadedImage) return;
  if (state.inputKind === 'pdf' && !state.pdfDoc) return;

  state.running = true;
  state.cancelRequested = false;
  showAlert('');
  if (els.btnConvert) els.btnConvert.disabled = true;
  if (els.btnCancel) els.btnCancel.classList.remove('hidden');
  if (els.btnDownloadMscz) els.btnDownloadMscz.disabled = true;
  if (els.btnDownloadXml) els.btnDownloadXml.disabled = true;

  const t0 = performance.now();
  const maxDim = state.maxDim || 1280;
  const pageCount = state.inputKind === 'pdf' ? state.pdfPageCount : 1;

  // Smooth live elapsed clock on main thread while worker runs
  const elapsedTimer = setInterval(() => {
    const s = (performance.now() - t0) / 1000;
    if (els.statElapsed) els.statElapsed.textContent = `${s.toFixed(1)} s`;
  }, 100);
  state.activeElapsedTimer = elapsedTimer;

  try {
    const pageBekerns: string[] = [];
    const packetPages: PacketPageDescriptor[] = [];
    const allOcrRegions: OcrRegion[] = [];
    const allProseBoxes: PageProseBox[] = [];
    const allMeasures: ConfidenceMeasure[] = [];
    const allFlagged: ConfidenceMeasure[] = [];
    let prevTailState: unknown[] | null = null;
    let totalTokens = 0;
    let totalSystems = 0;
    let totalDecodeMs = 0;
    let anyLoopStopped = false;
    const aggOcrStats: OcrStats = { ocrDetBoxes: 0, ocrRecBoxes: 0, spansFilled: 0, spansTotal: 0, lyricSpansOmitted: 0, ocrMs: 0 };
    let hasOcrStats = false;
    state.lastOcrStats = null;
    let lastTwoGearStats: TwoGearStats | null = null;
    const aggBarRepairStats: BarRepairStats = {
      enabled: Boolean(state.barRepairEnabled),
      brokenFound: 0,
      barsRepaired: 0,
      decodeCalls: 0,
      systemsCropped: 0,
      barsRejected: 0,
      repairMs: 0,
      sanitize: { postFinalTruncated: 0, sysLyrSpansDropped: 0, sysLyrSpansTrimmed: 0, dupVersesDropped: 0 },
    };
    let hasBarRepairStats = false;
    state.lastTwoGearStats = null;
    state.lastBarRepairStats = null;
    if (els.statOcr) {
      els.statOcr.textContent = state.browserOcrEnabled ? '…' : 'Off';
    }
    if (els.statTwoGear) {
      els.statTwoGear.textContent = state.twoGearEnabled ? '…' : 'Off';
    }
    if (els.statBarRepair) {
      els.statBarRepair.textContent = state.barRepairEnabled ? '…' : 'Off';
    }
    renderConfidenceOverlay(null);
    updateOcrRegionsUi([], [], null);

    for (let pageIdx = 1; pageIdx <= pageCount; pageIdx++) {
      if (state.cancelRequested) break;

      const pagePrefix = pageCount > 1 ? `Page ${pageIdx}/${pageCount} — ` : '';
      const basePct = ((pageIdx - 1) / pageCount) * 92;
      const spanPct = 92 / pageCount;

      let nchw: Float32Array;
      let targetW: number;
      let targetH: number;
      let nativeRgba: Uint8ClampedArray | null = null;
      let nativeW = 0;
      let nativeH = 0;

      if (state.inputKind === 'pdf' && state.pdfDoc) {
        setActivePdfThumb(pageIdx, pageIdx - 1);
        setProgress(
          basePct + spanPct * 0.05,
          `${pagePrefix}Rendering PDF page (max_dim=${maxDim})…`,
          pageCount > 1 ? `Page ${pageIdx}/${pageCount}` : 'Rendering',
        );
        const rendered = await renderPdfPageToNchw(state.pdfDoc, pageIdx, maxDim, { needPreview: true });
        nchw = rendered.nchw;
        targetW = rendered.targetW;
        targetH = rendered.targetH;
        nativeRgba = rendered.nativeRgba || null;
        nativeW = rendered.nativeW || targetW;
        nativeH = rendered.nativeH || targetH;
        if (rendered.previewDataUrl && els.previewImg) {
          state.previewBakedDeg = rendered.rotationDeg || 0;
          els.previewImg.style.transform = '';
          els.previewImg.src = rendered.previewDataUrl;
        }
        if (els.imgMeta) {
          els.imgMeta.textContent = `PDF · Page ${pageIdx}/${pageCount} (${targetW}×${targetH})`;
          els.imgMeta.classList.remove('hidden');
        }
      } else if (state.loadedImage) {
        setProgress(6, `Resizing image (max_dim=${maxDim})…`, 'Preprocessing');
        const prep = preprocessImageToNchw(state.loadedImage, maxDim, { needPreview: true });
        nchw = prep.nchw;
        targetW = prep.targetW;
        targetH = prep.targetH;
        nativeRgba = prep.nativeRgba || null;
        nativeW = prep.nativeW || targetW;
        nativeH = prep.nativeH || targetH;
        if (prep.previewDataUrl && els.previewImg) {
          state.previewBakedDeg = prep.rotationDeg || 0;
          els.previewImg.style.transform = '';
          els.previewImg.src = prep.previewDataUrl;
        }
        if (els.imgMeta) {
          els.imgMeta.textContent = `${prep.origW}×${prep.origH} → ${targetW}×${targetH}`;
          els.imgMeta.classList.remove('hidden');
        }
      } else {
        break;
      }

      if (state.cancelRequested) break;

      const pageRes = await workerRecognizePage(
        nchw,
        targetW,
        targetH,
        pageIdx,
        pageCount,
        (prog) => {
          const overallPct = basePct + (prog.pct / 100) * spanPct;
          if (els.statTokens) els.statTokens.textContent = String(totalTokens + (prog.tokens || 0));
          if (els.statSystems) els.statSystems.textContent = String(totalSystems + (prog.systems || 0));
          if (prog.tokPerSec > 0 && els.statSpeed) {
            els.statSpeed.textContent = `${prog.tokPerSec.toFixed(1)} tok/s`;
          }
          if (prog.type === 'sys-progress') {
            if (els.statSystems) els.statSystems.textContent = String(totalSystems + (prog.systems || 0));
            setProgress(
              overallPct,
              `${pagePrefix}System 1..${prog.completedSystem} decoded (${prog.tokens} tokens)…`,
              pageCount > 1 ? `Page ${pageIdx}/${pageCount}` : `Sys ${prog.completedSystem} OK`,
            );
          } else if (prog.stage === 'encoding') {
            setProgress(
              overallPct,
              `${pagePrefix}Encoding (${state.backend.toUpperCase()} worker)…`,
              pageCount > 1 ? `Page ${pageIdx}/${pageCount}` : 'Encoding',
            );
          } else if (prog.stage === 'two_gear') {
            setProgress(
              overallPct,
              `${pagePrefix}Two-Gear high-res band ${(prog.bandIdx ?? 0) + 1}/${prog.bandsTotal ?? '?'}…`,
              pageCount > 1 ? `Page ${pageIdx}/${pageCount}` : 'Gear-2',
            );
          } else if (prog.stage === 'bar_repair') {
            setProgress(
              overallPct,
              `${pagePrefix}Repairing broken bars (high-res zoom)…`,
              pageCount > 1 ? `Page ${pageIdx}/${pageCount}` : 'Bar Repair',
            );
          } else if (prog.stage === 'ocr') {
            setProgress(
              overallPct,
              `${pagePrefix}Running Browser OCR (PP-OCR)…`,
              pageCount > 1 ? `Page ${pageIdx}/${pageCount}` : 'OCR',
            );
          } else {
            setProgress(
              overallPct,
              `${pagePrefix}Decoding system ${prog.systems} (${prog.tokens} tokens)…`,
              pageCount > 1 ? `Page ${pageIdx}/${pageCount}` : 'Decoding',
            );
          }
        },
        prevTailState,
        state.browserOcrEnabled,
        {
          nativeRgba,
          nativeW,
          nativeH,
          enableTwoGear: state.twoGearEnabled,
          enableBarRepair: state.barRepairEnabled,
        },
      );

      if ('cancelled' in pageRes && pageRes.cancelled) {
        setProgress(0, 'Cancelled by user.', 'Cancelled');
        return;
      }
      if (state.cancelRequested) {
        setProgress(0, 'Cancelled by user.', 'Cancelled');
        return;
      }
      const doneRes = pageRes as WorkerPageDoneMessage;

      if (doneRes.bekern && doneRes.bekern.trim()) {
        pageBekerns.push(doneRes.bekern.trim());
      }
      const pageProse = Array.isArray(doneRes.prose_boxes) ? doneRes.prose_boxes : [];
      const pageOcr = Array.isArray(doneRes.ocr_regions) ? doneRes.ocr_regions : [];
      for (const b of pageProse) allProseBoxes.push({ ...b, page_index: pageIdx - 1 });
      for (const r of pageOcr) allOcrRegions.push({ ...r, page_index: pageIdx - 1 } as OcrRegion);
      packetPages.push(buildPacketPageDescriptor(doneRes, pageIdx, targetH));
      if (doneRes.confidence && Array.isArray(doneRes.confidence.measures)) {
        for (const m of doneRes.confidence.measures) allMeasures.push(m);
        for (const f of doneRes.confidence.flagged || []) allFlagged.push(f);
      }
      if (Array.isArray(doneRes.tailState) && doneRes.tailState.length > 0) {
        prevTailState = doneRes.tailState;
      }
      totalTokens += doneRes.tokens || 0;
      totalSystems += doneRes.systems || 0;
      totalDecodeMs += doneRes.decodeMs || 0;
      if (doneRes.ocrStats) {
        hasOcrStats = true;
        aggOcrStats.ocrDetBoxes += Number(doneRes.ocrStats.ocrDetBoxes || 0);
        aggOcrStats.ocrRecBoxes += Number(doneRes.ocrStats.ocrRecBoxes || 0);
        aggOcrStats.spansFilled += Number(doneRes.ocrStats.spansFilled || 0);
        aggOcrStats.spansTotal += Number(doneRes.ocrStats.spansTotal || 0);
        aggOcrStats.lyricSpansOmitted += Number(doneRes.ocrStats.lyricSpansOmitted || 0);
        aggOcrStats.ocrMs += Number(doneRes.ocrStats.ocrMs || 0);
      }
      if (doneRes.twoGearStats) {
        lastTwoGearStats = doneRes.twoGearStats;
      }
      if (doneRes.barRepairStats) {
        hasBarRepairStats = true;
        aggBarRepairStats.brokenFound += Number(doneRes.barRepairStats.brokenFound || 0);
        aggBarRepairStats.barsRepaired += Number(doneRes.barRepairStats.barsRepaired || 0);
        aggBarRepairStats.decodeCalls += Number(doneRes.barRepairStats.decodeCalls || 0);
        aggBarRepairStats.systemsCropped += Number(doneRes.barRepairStats.systemsCropped || 0);
        aggBarRepairStats.barsRejected += Number(doneRes.barRepairStats.barsRejected || 0);
        aggBarRepairStats.repairMs += Number(doneRes.barRepairStats.repairMs || 0);
        if (doneRes.barRepairStats.sanitize) {
          aggBarRepairStats.sanitize.postFinalTruncated += Number(doneRes.barRepairStats.sanitize.postFinalTruncated || 0);
          aggBarRepairStats.sanitize.sysLyrSpansDropped += Number(doneRes.barRepairStats.sanitize.sysLyrSpansDropped || 0);
          aggBarRepairStats.sanitize.sysLyrSpansTrimmed += Number(doneRes.barRepairStats.sanitize.sysLyrSpansTrimmed || 0);
          aggBarRepairStats.sanitize.dupVersesDropped += Number(doneRes.barRepairStats.sanitize.dupVersesDropped || 0);
        }
      }
      if (doneRes.stoppedByLoop) anyLoopStopped = true;

      if (state.inputKind === 'pdf') {
        setActivePdfThumb(pageIdx, pageIdx);
      }
    }

    if (state.cancelRequested) {
      setProgress(0, 'Cancelled by user.', 'Cancelled');
      return;
    }

    // Multi-page PDF packet splitting (OCR-free boundary detection + ocr_regions aggregation)
    let packetDocuments: PacketDocument[] | null = null;
    let finalOcrRegions = allOcrRegions;
    if (pageCount > 1 && packetPages.length > 1) {
      try {
        const splitMsg = await workerSplitPacketPages(packetPages);
        const docs = splitMsg?.result?.documents;
        if (Array.isArray(docs) && docs.length > 0) {
          packetDocuments = docs;
          finalOcrRegions = docs.flatMap((d) => (Array.isArray(d.ocr_regions) ? d.ocr_regions : []));
        }
      } catch (splitErr) {
        const msg = splitErr instanceof Error ? splitErr.message : String(splitErr);
        console.warn('[packet-splitter] skipped:', msg);
      }
    }
    updateOcrRegionsUi(finalOcrRegions, allProseBoxes, packetDocuments);

    // Stitch multi-page bekern+ / bekern-full outputs cleanly (stripping duplicate
    // <schema:full> / <score_meta> headers on pages 2..N to match PyTorch parity).
    const fullBekern = stitchBekernFullPages(pageBekerns);
    if (els.bekernText) els.bekernText.value = fullBekern;
    if (els.statTokens) els.statTokens.textContent = String(totalTokens);
    if (els.statSystems) els.statSystems.textContent = String(totalSystems);
    const mergedClean = allMeasures.filter((m) => m.level === 'clean').length;
    const mergedAmber = allMeasures.filter((m) => m.level === 'amber').length;
    const mergedRed = allMeasures.filter((m) => m.level === 'red').length;
    const mergedMeanH = allMeasures.length > 0
      ? Number((allMeasures.reduce((a, m) => a + (Number(m.meanEntropy) || 0), 0) / allMeasures.length).toFixed(4))
      : 0;
    renderConfidenceOverlay({
      measures: allMeasures,
      flagged: allFlagged,
      summary: {
        totalMeasures: allMeasures.length,
        cleanCount: mergedClean,
        amberCount: mergedAmber,
        redCount: mergedRed,
        meanEntropy: mergedMeanH,
      },
    });

    setProgress(95, 'Compiling bekern+ to .mscz & .musicxml via mscz-rs WASM…', 'Compiling');
    const ok = await compileAndEnableDownloads(fullBekern);

    const totalS = (performance.now() - t0) / 1000;
    const decS = Math.max(0.001, totalDecodeMs / 1000);
    if (els.statElapsed) els.statElapsed.textContent = `${totalS.toFixed(1)} s`;
    if (els.statSpeed) els.statSpeed.textContent = `${(totalTokens / decS).toFixed(1)} tok/s`;
    state.lastOcrStats = hasOcrStats ? aggOcrStats : null;
    state.lastTwoGearStats = lastTwoGearStats;
    state.lastBarRepairStats = hasBarRepairStats ? aggBarRepairStats : null;
    if (els.statOcr) {
      if (!state.browserOcrEnabled) {
        els.statOcr.textContent = 'Off';
      } else if (hasOcrStats) {
        els.statOcr.textContent = `OCR: ${aggOcrStats.spansFilled} spans / ${aggOcrStats.ocrMs} ms`;
      } else {
        els.statOcr.textContent = '—';
      }
    }
    if (els.statTwoGear) {
      if (!state.twoGearEnabled) {
        els.statTwoGear.textContent = 'Off';
      } else if (lastTwoGearStats) {
        const effSp = lastTwoGearStats.effectiveSp;
        const spStr = typeof effSp === 'number' && Number.isFinite(effSp) ? `${effSp.toFixed(1)}px` : '?';
        els.statTwoGear.textContent = lastTwoGearStats.gear === 2
          ? `G2 (${lastTwoGearStats.bandsRun}b, sp=${spStr})`
          : `G1 (sp=${spStr})`;
      } else {
        els.statTwoGear.textContent = '—';
      }
    }
    if (els.statBarRepair) {
      if (!state.barRepairEnabled) {
        els.statBarRepair.textContent = 'Off';
      } else if (hasBarRepairStats) {
        els.statBarRepair.textContent = `${aggBarRepairStats.barsRepaired}/${aggBarRepairStats.brokenFound} fixed`;
      } else {
        els.statBarRepair.textContent = '—';
      }
    }

    const pageNote = pageCount > 1 ? ` across ${pageCount} PDF pages` : '';
    if (ok === 'empty') {
      showAlert('No musical notation detected on this page (0 tokens).', 'ok');
      setProgress(
        100,
        `Done in ${totalS.toFixed(1)} s${pageNote} — no musical notation detected (0 tokens).`,
        'No Music',
      );
    } else if (ok) {
      setProgress(
        100,
        anyLoopStopped
          ? `Done in ${totalS.toFixed(1)} s${pageNote} (trimmed tail repetition loop). Ready to download.`
          : `Done in ${totalS.toFixed(1)} s — ${totalTokens} tokens across ${totalSystems} system(s)${pageNote}.`,
        'Done',
      );
    } else {
      setProgress(100, 'Decoding finished, but mscz-rs reported a compile error (edit tokens below).', 'Warning');
    }
  } catch (err) {
    console.error('Inference failed:', err);
    const message = err instanceof Error ? err.message : String(err);
    showAlert(`Conversion failed: ${message}`, 'error');
    setProgress(0, 'Error during conversion.', 'Error');
  } finally {
    clearInterval(elapsedTimer);
    if (state.activeElapsedTimer === elapsedTimer) {
      state.activeElapsedTimer = null;
    }
    state.running = false;
    if (els.btnCancel) els.btnCancel.classList.add('hidden');
    updateConvertButtonState();
  }
}

// ---------------------------------------------------------------------------
// Combine Parts -> Full Score mode (Multi-PDF / Multi-Image -> 1 .mscz)
// ---------------------------------------------------------------------------

function setConversionMode(mode: ConversionMode): void {
  const next: ConversionMode = mode === 'combine' ? 'combine' : 'single';
  state.conversionMode = next;
  const isCombine = next === 'combine';

  if (els.modeSingleBtn) {
    els.modeSingleBtn.classList.toggle('active', !isCombine);
    els.modeSingleBtn.setAttribute('aria-selected', String(!isCombine));
  }
  if (els.modeCombineBtn) {
    els.modeCombineBtn.classList.toggle('active', isCombine);
    els.modeCombineBtn.setAttribute('aria-selected', String(isCombine));
  }
  if (els.singleModePanel) els.singleModePanel.classList.toggle('hidden', isCombine);
  if (els.combineModePanel) els.combineModePanel.classList.toggle('hidden', !isCombine);
  if (els.singleFileLabel) els.singleFileLabel.classList.toggle('hidden', isCombine);
  if (els.singleCameraLabel) els.singleCameraLabel.classList.toggle('hidden', isCombine);
  if (els.partsAddLabel) els.partsAddLabel.classList.toggle('hidden', !isCombine);

  if (isCombine) {
    renderPartsList();
    const totalPages = state.parts.reduce((acc, p) => acc + (p.pageCount || 1), 0);
    if (els.imgMeta) {
      if (state.parts.length > 0) {
        els.imgMeta.textContent = `${state.parts.length} part${state.parts.length === 1 ? '' : 's'} · ${totalPages} page${totalPages === 1 ? '' : 's'}`;
        els.imgMeta.classList.remove('hidden');
      } else {
        els.imgMeta.classList.add('hidden');
      }
    }
  } else if (!state.inputKind && els.imgMeta) {
    els.imgMeta.classList.add('hidden');
  }
  updateConvertButtonState();
}

function loadImageElementFromFile(file: File): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error(`Failed to read ${file.name}`));
    reader.onload = () => {
      if (typeof reader.result !== 'string') {
        reject(new Error(`Failed to read ${file.name} as data URL`));
        return;
      }
      const img = new Image();
      img.onerror = () => reject(new Error(`Failed to decode image ${file.name}`));
      img.onload = () => resolve(img);
      img.src = reader.result;
    };
    reader.readAsDataURL(file);
  });
}

async function addPartFiles(fileList: FileList | File[]): Promise<void> {
  if (state.running) return;
  if (!fileList || !fileList.length) return;
  showAlert('');
  state.loadingPartsCount += 1;
  updateConvertButtonState();
  let added = 0;

  try {
    for (const file of Array.from(fileList)) {
      const idx = state.parts.length;
      const defaultName = cleanPartNameFromFilename(file.name, idx);
      try {
        if (isPdfFile(file)) {
          setProgress(0, `Loading part PDF "${file.name}"…`, 'Loading PDF');
          const pdfjsLib = await loadPdfJs();
          const arrayBuffer = await file.arrayBuffer();
          const pdfDoc = await pdfjsLib.getDocument({
            data: new Uint8Array(arrayBuffer),
            cMapUrl: PDFJS_CMAP_URL,
            cMapPacked: true,
            standardFontDataUrl: PDFJS_STANDARD_FONT_DATA_URL,
          }).promise;
          state.parts.push({
            id: state.nextPartId++,
            file,
            kind: 'pdf',
            name: defaultName,
            pdfDoc,
            image: null,
            pageCount: pdfDoc.numPages,
            status: 'idle',
          });
          added++;
        } else if (isImageFile(file)) {
          const img = await loadImageElementFromFile(file);
          state.parts.push({
            id: state.nextPartId++,
            file,
            kind: 'image',
            name: defaultName,
            pdfDoc: null,
            image: img,
            pageCount: 1,
            status: 'idle',
          });
          added++;
        } else {
          showAlert(`Skipped "${file.name}" — only PDF or image files are supported.`, 'warn');
        }
      } catch (err) {
        console.error('Failed to load part file:', file.name, err);
        const message = err instanceof Error ? err.message : String(err);
        showAlert(`Could not load "${file.name}": ${message}`, 'error');
      }
    }

    if (added > 0) {
      if (els.scoreTitle && !els.scoreTitle.value.trim()) {
        els.scoreTitle.value = 'Combined Full Score';
      }
      state.loadedFileStem = ((els.scoreTitle?.value || '').trim() || 'combined-full-score')
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, '-')
        .replace(/^-+|-+$/g, '') || 'combined-full-score';
      renderPartsList();
      const totalPages = state.parts.reduce((acc, p) => acc + (p.pageCount || 1), 0);
      if (els.imgMeta) {
        els.imgMeta.textContent = `${state.parts.length} part${state.parts.length === 1 ? '' : 's'} · ${totalPages} page${totalPages === 1 ? '' : 's'}`;
        els.imgMeta.classList.remove('hidden');
      }
      if (state.modelsReady) {
        setProgress(
          0,
          `${state.parts.length} part(s) queued (${totalPages} page(s)). Click "Convert & Combine" to build one .mscz.`,
          'Ready',
        );
      }
    }
  } finally {
    state.loadingPartsCount = Math.max(0, state.loadingPartsCount - 1);
    updateConvertButtonState();
  }
}

function renderPartsList(): void {
  const partsList = els.partsList;
  if (!partsList) return;
  partsList.innerHTML = '';

  state.parts.forEach((part, idx) => {
    const row = document.createElement('div');
    row.className = `part-row${part.status === 'active' ? ' active' : part.status === 'done' ? ' done' : ''}`;

    const badge = document.createElement('span');
    badge.className = 'part-idx';
    badge.textContent = `P${idx + 1}`;

    const input = document.createElement('input');
    input.type = 'text';
    input.className = 'part-name-input';
    input.value = part.name;
    input.maxLength = 64;
    input.disabled = state.running;
    input.setAttribute('aria-label', `Part ${idx + 1} name`);
    input.addEventListener('input', () => {
      part.name = input.value;
    });

    const meta = document.createElement('span');
    meta.className = 'part-meta';
    meta.textContent = part.kind === 'pdf' ? `PDF · ${part.pageCount}p` : 'IMG · 1p';

    const actions = document.createElement('div');
    actions.className = 'part-actions';

    const btnUp = document.createElement('button');
    btnUp.type = 'button';
    btnUp.className = 'part-icon-btn';
    btnUp.title = 'Move part up';
    btnUp.textContent = '↑';
    btnUp.disabled = state.running || idx === 0;
    btnUp.addEventListener('click', () => {
      if (idx === 0 || state.running) return;
      [state.parts[idx - 1], state.parts[idx]] = [state.parts[idx], state.parts[idx - 1]];
      renderPartsList();
    });

    const btnDown = document.createElement('button');
    btnDown.type = 'button';
    btnDown.className = 'part-icon-btn';
    btnDown.title = 'Move part down';
    btnDown.textContent = '↓';
    btnDown.disabled = state.running || idx === state.parts.length - 1;
    btnDown.addEventListener('click', () => {
      if (idx >= state.parts.length - 1 || state.running) return;
      [state.parts[idx], state.parts[idx + 1]] = [state.parts[idx + 1], state.parts[idx]];
      renderPartsList();
    });

    const btnRemove = document.createElement('button');
    btnRemove.type = 'button';
    btnRemove.className = 'part-icon-btn remove';
    btnRemove.title = 'Remove part';
    btnRemove.textContent = '✕';
    btnRemove.disabled = state.running;
    btnRemove.addEventListener('click', () => {
      if (state.running) return;
      const [removed] = state.parts.splice(idx, 1);
      try {
        void removed?.pdfDoc?.destroy?.();
      } catch (_) {}
      renderPartsList();
      const totalPages = state.parts.reduce((acc, p) => acc + (p.pageCount || 1), 0);
      if (els.imgMeta) {
        if (state.parts.length > 0) {
          els.imgMeta.textContent = `${state.parts.length} part${state.parts.length === 1 ? '' : 's'} · ${totalPages} page${totalPages === 1 ? '' : 's'}`;
        } else {
          els.imgMeta.classList.add('hidden');
        }
      }
      updateConvertButtonState();
    });

    actions.appendChild(btnUp);
    actions.appendChild(btnDown);
    actions.appendChild(btnRemove);

    row.appendChild(badge);
    row.appendChild(input);
    row.appendChild(meta);
    row.appendChild(actions);
    partsList.appendChild(row);
  });
}

async function runCombinePartsConversion(): Promise<void> {
  if (!state.modelsReady || state.running || state.loadingPartsCount > 0 || state.parts.length === 0) return;

  state.running = true;
  state.cancelRequested = false;
  showAlert('');
  renderConfidenceOverlay(null);
  if (els.btnConvert) els.btnConvert.disabled = true;
  if (els.btnCancel) els.btnCancel.classList.remove('hidden');
  if (els.btnDownloadMscz) els.btnDownloadMscz.disabled = true;
  if (els.btnDownloadXml) els.btnDownloadXml.disabled = true;
  for (const p of state.parts) p.status = 'idle';
  renderPartsList();

  const t0 = performance.now();
  const maxDim = state.maxDim || 1280;
  const totalPagesAll = state.parts.reduce((acc, p) => acc + (p.pageCount || 1), 0);
  let completedPages = 0;

  const elapsedTimer = setInterval(() => {
    const s = (performance.now() - t0) / 1000;
    if (els.statElapsed) els.statElapsed.textContent = `${s.toFixed(1)} s`;
  }, 100);
  state.activeElapsedTimer = elapsedTimer;

  try {
    const compiledParts: Array<{ name: string; musicXml: string }> = [];
    const bekernSections: string[] = [];
    let totalTokens = 0;
    let totalSystems = 0;
    let totalDecodeMs = 0;
    let totalDroppedMeasures = 0;
    const aggOcrStats: OcrStats = { ocrDetBoxes: 0, ocrRecBoxes: 0, spansFilled: 0, spansTotal: 0, lyricSpansOmitted: 0, ocrMs: 0 };
    const hasOcrStats = false;
    const lastTwoGearStats: TwoGearStats | null = null;
    const aggBarRepairStats: BarRepairStats = {
      enabled: Boolean(state.barRepairEnabled),
      brokenFound: 0,
      barsRepaired: 0,
      decodeCalls: 0,
      systemsCropped: 0,
      barsRejected: 0,
      repairMs: 0,
      sanitize: { postFinalTruncated: 0, sysLyrSpansDropped: 0, sysLyrSpansTrimmed: 0, dupVersesDropped: 0 },
    };
    const hasBarRepairStats = false;

    for (let partIdx = 0; partIdx < state.parts.length; partIdx++) {
      if (state.cancelRequested) break;
      const part = state.parts[partIdx];
      const partName = (part.name || '').trim() || `Part ${partIdx + 1}`;
      part.status = 'active';
      renderPartsList();

      const pageBekerns: string[] = [];
      let prevTailState: unknown[] | null = null;

      for (let pageIdx = 1; pageIdx <= part.pageCount; pageIdx++) {
        if (state.cancelRequested) break;

        const basePct = (completedPages / Math.max(1, totalPagesAll)) * 90;
        const spanPct = 90 / Math.max(1, totalPagesAll);
        const prefix = `Part ${partIdx + 1}/${state.parts.length} (${partName}) · Page ${pageIdx}/${part.pageCount} — `;

        let nchw: Float32Array;
        let targetW: number;
        let targetH: number;
        let nativeRgba: Uint8ClampedArray | null = null;
        let nativeW = 0;
        let nativeH = 0;

        if (part.kind === 'pdf' && part.pdfDoc) {
          setProgress(
            basePct + spanPct * 0.05,
            `${prefix}Rendering PDF page (max_dim=${maxDim})…`,
            `Part ${partIdx + 1}/${state.parts.length}`,
          );
          const rendered = await renderPdfPageToNchw(part.pdfDoc, pageIdx, maxDim, { needPreview: false });
          nchw = rendered.nchw;
          targetW = rendered.targetW;
          targetH = rendered.targetH;
          nativeRgba = rendered.nativeRgba || null;
          nativeW = rendered.nativeW || targetW;
          nativeH = rendered.nativeH || targetH;
        } else if (part.image) {
          setProgress(
            basePct + spanPct * 0.05,
            `${prefix}Preprocessing image (max_dim=${maxDim})…`,
            `Part ${partIdx + 1}/${state.parts.length}`,
          );
          const prep = preprocessImageToNchw(part.image, maxDim, { needPreview: false });
          nchw = prep.nchw;
          targetW = prep.targetW;
          targetH = prep.targetH;
          nativeRgba = prep.nativeRgba || null;
          nativeW = prep.nativeW || targetW;
          nativeH = prep.nativeH || targetH;
        } else {
          break;
        }

        if (state.cancelRequested) break;

        const pageRes = await workerRecognizePage(
          nchw,
          targetW,
          targetH,
          pageIdx,
          part.pageCount,
          (prog) => {
            const overallPct = basePct + (prog.pct / 100) * spanPct;
            if (els.statTokens) els.statTokens.textContent = String(totalTokens + (prog.tokens || 0));
            if (els.statSystems) els.statSystems.textContent = String(totalSystems + (prog.systems || 0));
            if (prog.tokPerSec > 0 && els.statSpeed) {
              els.statSpeed.textContent = `${prog.tokPerSec.toFixed(1)} tok/s`;
            }
            setProgress(
              overallPct,
              prog.stage === 'encoding'
                ? `${prefix}Encoding (${state.backend.toUpperCase()})…`
                : `${prefix}Decoding system ${prog.systems} (${prog.tokens} tokens)…`,
              `Part ${partIdx + 1}/${state.parts.length}`,
            );
          },
          prevTailState,
          state.browserOcrEnabled,
          {
            nativeRgba,
            nativeW,
            nativeH,
            enableTwoGear: state.twoGearEnabled,
            enableBarRepair: state.barRepairEnabled,
          },
        );

        if ('cancelled' in pageRes && pageRes.cancelled) {
          setProgress(0, 'Cancelled by user.', 'Cancelled');
          return;
        }
        if (state.cancelRequested) {
          setProgress(0, 'Cancelled by user.', 'Cancelled');
          return;
        }
        const doneRes = pageRes as WorkerPageDoneMessage;

        if (doneRes.bekern && doneRes.bekern.trim()) {
          pageBekerns.push(doneRes.bekern.trim());
        }
        prevTailState = doneRes.tailState || prevTailState;
        totalTokens += doneRes.tokens || 0;
        totalSystems += doneRes.systems || 0;
        totalDecodeMs += doneRes.decodeMs || 0;
        completedPages++;
      }

      if (state.cancelRequested) break;

      const partBekern = stitchBekernFullPages(pageBekerns);
      bekernSections.push(`% === PART ${partIdx + 1}: ${partName} ===\n${partBekern}`);
      if (els.bekernText) els.bekernText.value = bekernSections.join('\n\n');

      if (!partBekern) {
        showAlert(`Skipped Part ${partIdx + 1} (${partName}): no musical notation detected.`, 'warn');
        part.status = 'done';
        renderPartsList();
        continue;
      }

      setProgress(
        90 + ((partIdx + 1) / state.parts.length) * 4,
        `Compiling Part ${partIdx + 1}/${state.parts.length} (${partName}) to MusicXML…`,
        'Compiling Parts',
      );
      const compiled = await workerCompileBekern(partBekern, partName);
      totalDroppedMeasures += Number(compiled.droppedMeasures || 0);
      compiledParts.push({
        name: partName,
        musicXml: compiled.musicXml,
      });

      part.status = 'done';
      renderPartsList();
    }

    if (state.cancelRequested) {
      setProgress(0, 'Cancelled by user.', 'Cancelled');
      return;
    }

    const title = ((els.scoreTitle?.value) || 'Combined Full Score').trim();
    state.loadedFileStem =
      title.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '') || 'combined-full-score';

    if (els.bekernText) els.bekernText.value = bekernSections.join('\n\n');
    if (els.bekernSummaryMeta) els.bekernSummaryMeta.textContent = `${totalTokens} tokens (${compiledParts.length} parts)`;
    if (els.statTokens) els.statTokens.textContent = String(totalTokens);
    if (els.statSystems) els.statSystems.textContent = String(totalSystems);

    if (compiledParts.length === 0) {
      state.lastMsczBytes = null;
      state.lastMusicXml = null;
      if (els.btnDownloadMscz) els.btnDownloadMscz.disabled = true;
      if (els.btnDownloadXml) els.btnDownloadXml.disabled = true;
      if (els.msczSize) els.msczSize.textContent = 'No musical notation detected';
      if (els.xmlSize) els.xmlSize.textContent = 'No musical notation detected';
      const totalS = (performance.now() - t0) / 1000;
      if (els.statElapsed) els.statElapsed.textContent = `${totalS.toFixed(1)} s`;
      showAlert('No musical notation detected in any part (0 tokens).', 'ok');
      setProgress(100, `Done in ${totalS.toFixed(1)} s — no musical notation detected (0 tokens).`, 'No Music');
      return;
    }

    setProgress(95, `Merging ${compiledParts.length} part(s) into a single full score…`, 'Combining');
    const combined = combineMusicXmlParts(compiledParts, { title });

    setProgress(97, 'Packing combined full score to .mscz via mscz-rs WASM…', 'Packing .mscz');
    const packed = await workerCompileMusicXml(combined.musicXml, title);
    const msczBytes = new Uint8Array(packed.msczBuffer);

    state.lastMsczBytes = msczBytes;
    state.lastMusicXml = combined.musicXml;

    if (els.btnDownloadMscz) els.btnDownloadMscz.disabled = false;
    if (els.btnDownloadXml) els.btnDownloadXml.disabled = false;
    const dropSuffix =
      totalDroppedMeasures > 0 ? ` · ${totalDroppedMeasures} malformed measure(s) dropped` : '';
    if (els.msczSize) {
      els.msczSize.textContent = `Full score (${combined.partCount} parts, ${combined.totalStaves} staves) · ${formatBytes(msczBytes.length)}${dropSuffix}`;
    }
    if (els.xmlSize) {
      els.xmlSize.textContent = `MusicXML 3.1 partwise · ${formatBytes(new TextEncoder().encode(combined.musicXml).length)}${dropSuffix}`;
    }

    const totalS = (performance.now() - t0) / 1000;
    const decS = Math.max(0.001, totalDecodeMs / 1000);
    if (els.statElapsed) els.statElapsed.textContent = `${totalS.toFixed(1)} s`;
    if (els.statSpeed) els.statSpeed.textContent = `${(totalTokens / decS).toFixed(1)} tok/s`;
    state.lastOcrStats = hasOcrStats ? aggOcrStats : null;
    state.lastTwoGearStats = lastTwoGearStats;
    state.lastBarRepairStats = hasBarRepairStats ? aggBarRepairStats : null;
    if (els.statOcr) {
      if (!state.browserOcrEnabled) {
        els.statOcr.textContent = 'Off';
      } else if (hasOcrStats) {
        els.statOcr.textContent = `OCR: ${aggOcrStats.spansFilled} spans / ${aggOcrStats.ocrMs} ms`;
      } else {
        els.statOcr.textContent = '—';
      }
    }
    if (els.statTwoGear) {
      if (!state.twoGearEnabled) {
        els.statTwoGear.textContent = 'Off';
      } else if (lastTwoGearStats) {
        const effSp = (lastTwoGearStats as TwoGearStats).effectiveSp;
        const spStr = typeof effSp === 'number' && Number.isFinite(effSp) ? `${effSp.toFixed(1)}px` : '?';
        els.statTwoGear.textContent = (lastTwoGearStats as TwoGearStats).gear === 2
          ? `G2 (${(lastTwoGearStats as TwoGearStats).bandsRun}b, sp=${spStr})`
          : `G1 (sp=${spStr})`;
      } else {
        els.statTwoGear.textContent = '—';
      }
    }
    if (els.statBarRepair) {
      if (!state.barRepairEnabled) {
        els.statBarRepair.textContent = 'Off';
      } else if (hasBarRepairStats) {
        els.statBarRepair.textContent = `${aggBarRepairStats.barsRepaired}/${aggBarRepairStats.brokenFound} fixed`;
      } else {
        els.statBarRepair.textContent = '—';
      }
    }

    setProgress(
      100,
      `Done in ${totalS.toFixed(1)} s — combined ${combined.partCount} part(s) (${combined.totalStaves} staves, ${combined.maxMeasures} measures) into one .mscz.`,
      'Done',
    );
  } catch (err) {
    console.error('Combine parts failed:', err);
    const message = err instanceof Error ? err.message : String(err);
    showAlert(`Combine parts failed: ${message}`, 'error');
    setProgress(0, 'Error while combining parts.', 'Error');
  } finally {
    clearInterval(elapsedTimer);
    if (state.activeElapsedTimer === elapsedTimer) {
      state.activeElapsedTimer = null;
    }
    state.running = false;
    if (els.btnCancel) els.btnCancel.classList.add('hidden');
    renderPartsList();
    updateConvertButtonState();
  }
}

// ---------------------------------------------------------------------------
// File input handling (Images + PDFs)
// ---------------------------------------------------------------------------

function isPdfFile(file: File): boolean {
  return (
    file.type === 'application/pdf' ||
    file.name.toLowerCase().endsWith('.pdf')
  );
}

function isImageFile(file: File | null | undefined): boolean {
  if (!file) return false;
  if (file.type && file.type.startsWith('image/')) return true;
  const name = String(file.name || '').toLowerCase();
  return (
    name.endsWith('.png') ||
    name.endsWith('.jpg') ||
    name.endsWith('.jpeg') ||
    name.endsWith('.webp')
  );
}

function revokePreviewObjectUrl(): void {
  if (state.previewObjectUrl) {
    try {
      URL.revokeObjectURL(state.previewObjectUrl);
    } catch (_) {}
    state.previewObjectUrl = null;
  }
}

async function handlePdfFile(file: File): Promise<void> {
  const seq = ++state.loadSeq;
  showAlert('');
  const stem = file.name.replace(/\.[^.]+$/, '') || 'sheet-music';
  state.loadedFileStem = stem;
  if (els.scoreTitle && !els.scoreTitle.value.trim()) {
    els.scoreTitle.value = stem.replace(/[_-]+/g, ' ');
  }

  const prevPdfDoc = state.pdfDoc;
  state.pdfDoc = null;
  try {
    void prevPdfDoc?.destroy?.();
  } catch (_) {}
  revokePreviewObjectUrl();
  state.rotationDeg = 0;
  state.previewBakedDeg = 0;
  updateRotationUi();

  state.inputKind = 'pdf';
  state.loadedImage = null;
  state.pdfPageCount = 0;
  updateConvertButtonState();

  try {
    setProgress(0, 'Loading PDF renderer (pdf.js)…', 'Loading PDF');
    const pdfjsLib = await loadPdfJs();
    if (seq !== state.loadSeq) return;
    const arrayBuffer = await file.arrayBuffer();
    if (seq !== state.loadSeq) return;
    const loadingTask = pdfjsLib.getDocument({
      data: new Uint8Array(arrayBuffer),
      cMapUrl: PDFJS_CMAP_URL,
      cMapPacked: true,
      standardFontDataUrl: PDFJS_STANDARD_FONT_DATA_URL,
    });
    const pdfDoc = await loadingTask.promise;
    if (seq !== state.loadSeq) {
      try {
        void pdfDoc?.destroy?.();
      } catch (_) {}
      return;
    }

    state.pdfDoc = pdfDoc;
    state.pdfPageCount = pdfDoc.numPages;

    if (els.imgMeta) {
      els.imgMeta.textContent = `PDF · ${pdfDoc.numPages} page${pdfDoc.numPages === 1 ? '' : 's'}`;
      els.imgMeta.classList.remove('hidden');
    }

    await renderPdfThumbnails(pdfDoc, seq);
    if (seq !== state.loadSeq) return;
    updateConvertButtonState();
    if (state.modelsReady) {
      setProgress(
        0,
        `PDF loaded (${pdfDoc.numPages} page${pdfDoc.numPages === 1 ? '' : 's'}). Click "Convert to MuseScore" to begin.`,
        'Ready',
      );
    }
  } catch (err) {
    if (seq !== state.loadSeq) return;
    console.error('PDF load failed:', err);
    state.inputKind = null;
    state.pdfDoc = null;
    state.pdfPageCount = 0;
    if (els.pdfThumbs) els.pdfThumbs.classList.add('hidden');
    const message = err instanceof Error ? err.message : String(err);
    showAlert(`Failed to read PDF: ${message}`, 'error');
    setProgress(0, 'Could not open PDF file.', 'Error');
    updateConvertButtonState();
  }
}

function handleImageFile(file: File): void {
  const seq = ++state.loadSeq;
  showAlert('');
  const stem = file.name.replace(/\.[^.]+$/, '') || 'sheet-music';
  state.loadedFileStem = stem;
  if (els.scoreTitle && !els.scoreTitle.value.trim()) {
    els.scoreTitle.value = stem.replace(/[_-]+/g, ' ');
  }

  const prevPdfDoc = state.pdfDoc;
  state.pdfDoc = null;
  try {
    void prevPdfDoc?.destroy?.();
  } catch (_) {}
  state.pdfPageCount = 0;
  if (els.pdfThumbs) {
    els.pdfThumbs.classList.add('hidden');
    els.pdfThumbs.innerHTML = '';
  }

  state.rotationDeg = 0;
  state.previewBakedDeg = 0;
  updateRotationUi();
  revokePreviewObjectUrl();

  const objectUrl = URL.createObjectURL(file);
  state.previewObjectUrl = objectUrl;
  const img = new Image();
  img.onload = () => {
    if (seq !== state.loadSeq) return;
    state.inputKind = 'image';
    state.loadedImage = img;
    if (els.previewImg) {
      els.previewImg.style.transform = '';
      els.previewImg.src = objectUrl;
      els.previewImg.classList.remove('hidden');
    }
    if (els.dropPlaceholder) els.dropPlaceholder.classList.add('hidden');
    if (els.imgMeta) {
      els.imgMeta.textContent = `${img.naturalWidth}×${img.naturalHeight}`;
      els.imgMeta.classList.remove('hidden');
    }
    updateConvertButtonState();
    if (state.modelsReady) {
      setProgress(0, 'Image loaded. Click "Convert to MuseScore" to begin.', 'Ready');
    }
  };
  img.onerror = () => {
    if (seq !== state.loadSeq) return;
    revokePreviewObjectUrl();
    state.loadedImage = null;
    state.inputKind = null;
    if (els.previewImg) els.previewImg.classList.add('hidden');
    if (els.dropPlaceholder) els.dropPlaceholder.classList.remove('hidden');
    if (els.imgMeta) els.imgMeta.classList.add('hidden');
    showAlert(`Failed to decode image "${file.name}". Please choose a valid PNG, JPEG, or WebP file.`, 'error');
    setProgress(0, 'Could not open image file.', 'Error');
    updateConvertButtonState();
  };
  img.src = objectUrl;
}

function handleSelectedFile(file: File | null | undefined): void {
  if (state.running) return;
  if (!file) return;
  if (isPdfFile(file)) {
    void handlePdfFile(file);
  } else if (isImageFile(file)) {
    handleImageFile(file);
  } else {
    showAlert('Please select a valid image (PNG, JPEG, WebP) or PDF file.', 'warn');
  }
}

function triggerDownload(data: BlobPart, filename: string, mimeType: string): void {
  const blob = new Blob([data], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}

// ---------------------------------------------------------------------------
// Event bindings
// ---------------------------------------------------------------------------

if (els.dropZone) {
  const dropZone = els.dropZone;
  dropZone.addEventListener('click', () => {
    if (!state.running) els.fileInput?.click();
  });
  dropZone.addEventListener('keydown', (e: KeyboardEvent) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      if (!state.running) els.fileInput?.click();
    }
  });
  dropZone.addEventListener('dragover', (e: DragEvent) => {
    e.preventDefault();
    if (!state.running) dropZone.classList.add('drag-over');
  });
  dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('drag-over');
  });
  dropZone.addEventListener('drop', (e: DragEvent) => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    if (state.running) return;
    if (e.dataTransfer?.files?.length) {
      handleSelectedFile(e.dataTransfer.files[0]);
    }
  });
}

if (els.fileInput) {
  els.fileInput.addEventListener('change', (e: Event) => {
    const target = e.target as HTMLInputElement | null;
    if (target?.files?.length) handleSelectedFile(target.files[0]);
    if (target) target.value = '';
  });
}
if (els.cameraInput) {
  els.cameraInput.addEventListener('change', (e: Event) => {
    const target = e.target as HTMLInputElement | null;
    if (target?.files?.length) handleSelectedFile(target.files[0]);
    if (target) target.value = '';
  });
}

if (els.modeSingleBtn) {
  els.modeSingleBtn.addEventListener('click', () => {
    if (!state.running) setConversionMode('single');
  });
}
if (els.modeCombineBtn) {
  els.modeCombineBtn.addEventListener('click', () => {
    if (!state.running) setConversionMode('combine');
  });
}
if (els.partsDropZone && els.partsFileInput) {
  const partsDropZone = els.partsDropZone;
  const partsFileInput = els.partsFileInput;
  partsDropZone.addEventListener('click', () => {
    if (!state.running) partsFileInput.click();
  });
  partsDropZone.addEventListener('keydown', (e: KeyboardEvent) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      if (!state.running) partsFileInput.click();
    }
  });
  partsDropZone.addEventListener('dragover', (e: DragEvent) => {
    e.preventDefault();
    if (!state.running) partsDropZone.classList.add('drag-over');
  });
  partsDropZone.addEventListener('dragleave', () => {
    partsDropZone.classList.remove('drag-over');
  });
  partsDropZone.addEventListener('drop', (e: DragEvent) => {
    e.preventDefault();
    partsDropZone.classList.remove('drag-over');
    if (state.running) return;
    if (e.dataTransfer?.files?.length) {
      void addPartFiles(e.dataTransfer.files);
    }
  });
  partsFileInput.addEventListener('change', (e: Event) => {
    const target = e.target as HTMLInputElement | null;
    if (target?.files?.length) {
      void addPartFiles(target.files);
      target.value = '';
    }
  });
}

if (els.btnRotateCcw) {
  els.btnRotateCcw.addEventListener('click', () => {
    if (state.running) return;
    state.rotationDeg = (state.rotationDeg + 270) % 360;
    updateRotationUi();
  });
}
if (els.btnRotateCw) {
  els.btnRotateCw.addEventListener('click', () => {
    if (state.running) return;
    state.rotationDeg = (state.rotationDeg + 90) % 360;
    updateRotationUi();
  });
}
// Auto-rotate sideways scans toggle (default OFF; ?auto_rotate=1 enables)
(() => {
  state.autoRotate = false;
  try {
    const params = new URLSearchParams(location.search);
    const urlRot = params.get('auto_rotate');
    if (urlRot !== null) {
      state.autoRotate = urlRot === '1' || urlRot.toLowerCase() === 'true';
    } else {
      const saved = localStorage.getItem('omr_auto_rotate');
      if (saved === '1') state.autoRotate = true;
    }
  } catch (_) {}

  const chk = els.chkAutoRotate;
  if (chk) {
    chk.checked = state.autoRotate;
    chk.addEventListener('change', () => {
      state.autoRotate = Boolean(chk.checked);
      try {
        localStorage.setItem('omr_auto_rotate', state.autoRotate ? '1' : '0');
      } catch (_) {}
    });
  }
})();

// Opt-in vertical staff-line dewarp toggle (WebUI-P2, default OFF)
(() => {
  try {
    const params = new URLSearchParams(location.search);
    const urlDewarp = params.get('dewarp');
    if (urlDewarp !== null) {
      state.dewarpEnabled = urlDewarp === '1' || urlDewarp.toLowerCase() === 'true';
    } else {
      const saved = localStorage.getItem('omr_dewarp');
      if (saved !== null) state.dewarpEnabled = saved === '1';
    }
  } catch (_) {}

  const chk = els.chkDewarp;
  if (chk) {
    chk.checked = state.dewarpEnabled;
    chk.addEventListener('change', () => {
      state.dewarpEnabled = Boolean(chk.checked);
      try {
        localStorage.setItem('omr_dewarp', state.dewarpEnabled ? '1' : '0');
      } catch (_) {}
    });
  }
})();

// Offline Browser OCR (PP-OCR ONNX) toggle (default ON; ?ocr=0 disables for A/B testing)
(() => {
  try {
    const params = new URLSearchParams(location.search);
    const urlOcr = params.get('ocr');
    if (urlOcr !== null) {
      state.browserOcrEnabled = !(urlOcr === '0' || urlOcr.toLowerCase() === 'false');
    } else {
      const saved = localStorage.getItem('omr_browser_ocr');
      if (saved !== null) state.browserOcrEnabled = saved !== '0';
    }
  } catch (_) {}

  const chk = els.chkBrowserOcr;
  if (chk) {
    chk.checked = state.browserOcrEnabled;
    chk.addEventListener('change', () => {
      state.browserOcrEnabled = Boolean(chk.checked);
      if (els.statOcr && !state.running) {
        els.statOcr.textContent = state.browserOcrEnabled ? '—' : 'Off';
      }
      try {
        localStorage.setItem('omr_browser_ocr', state.browserOcrEnabled ? '1' : '0');
      } catch (_) {}
    });
  }
})();

// Adaptive Two-Gear high-res band tiling toggle (default ON; ?two_gear=0 disables)
(() => {
  try {
    const params = new URLSearchParams(location.search);
    const urlVal = params.get('two_gear');
    if (urlVal !== null) {
      state.twoGearEnabled = !(urlVal === '0' || urlVal.toLowerCase() === 'false');
    } else {
      const saved = localStorage.getItem('omr_two_gear');
      if (saved !== null) state.twoGearEnabled = saved !== '0';
    }
  } catch (_) {}

  const chk = els.chkTwoGear;
  if (chk) {
    chk.checked = state.twoGearEnabled;
    chk.addEventListener('change', () => {
      state.twoGearEnabled = Boolean(chk.checked);
      if (els.statTwoGear && !state.running) {
        els.statTwoGear.textContent = state.twoGearEnabled ? '—' : 'Off';
      }
      try {
        localStorage.setItem('omr_two_gear', state.twoGearEnabled ? '1' : '0');
      } catch (_) {}
    });
  }
})();

// Targeted broken-bar high-res zoom repair toggle (default ON; ?bar_repair=0 disables)
(() => {
  try {
    const params = new URLSearchParams(location.search);
    const urlVal = params.get('bar_repair');
    if (urlVal !== null) {
      state.barRepairEnabled = !(urlVal === '0' || urlVal.toLowerCase() === 'false');
    } else {
      const saved = localStorage.getItem('omr_bar_repair');
      if (saved !== null) state.barRepairEnabled = saved !== '0';
    }
  } catch (_) {}

  const chk = els.chkBarRepair;
  if (chk) {
    chk.checked = state.barRepairEnabled;
    chk.addEventListener('change', () => {
      state.barRepairEnabled = Boolean(chk.checked);
      if (els.statBarRepair && !state.running) {
        els.statBarRepair.textContent = state.barRepairEnabled ? '—' : 'Off';
      }
      try {
        localStorage.setItem('omr_bar_repair', state.barRepairEnabled ? '1' : '0');
      } catch (_) {}
    });
  }
})();

if (els.btnConvert) {
  els.btnConvert.addEventListener('click', () => {
    if (state.conversionMode === 'combine') {
      void runCombinePartsConversion();
    } else {
      void runConversion();
    }
  });
}
if (els.btnCancel) {
  els.btnCancel.addEventListener('click', () => {
    state.cancelRequested = true;
    if (state.worker) {
      state.worker.postMessage({ type: 'cancel' });
    }
  });
}

if (els.btnDownloadMscz) {
  els.btnDownloadMscz.addEventListener('click', () => {
    if (!state.lastMsczBytes) return;
    const stem = (state.loadedFileStem || 'score').replace(/[^a-zA-Z0-9._-]+/g, '_');
    triggerDownload(state.lastMsczBytes as BlobPart, `${stem}.mscz`, 'application/octet-stream');
  });
}

if (els.btnDownloadXml) {
  els.btnDownloadXml.addEventListener('click', () => {
    if (!state.lastMusicXml) return;
    const stem = (state.loadedFileStem || 'score').replace(/[^a-zA-Z0-9._-]+/g, '_');
    triggerDownload(state.lastMusicXml, `${stem}.musicxml`, 'application/vnd.recordare.musicxml+xml');
  });
}

if (els.btnDownloadOcrJson) {
  els.btnDownloadOcrJson.addEventListener('click', () => {
    const hasRegions = Array.isArray(state.lastOcrRegions) && state.lastOcrRegions.length > 0;
    const hasDocs = Array.isArray(state.lastPacketDocuments) && state.lastPacketDocuments.length > 1;
    if (!hasRegions && !hasDocs) return;
    const stem = (state.loadedFileStem || 'score').replace(/[^a-zA-Z0-9._-]+/g, '_');
    const payload = {
      ocr_regions: state.lastOcrRegions || [],
      prose_boxes: state.lastProseBoxes || [],
      ...(state.lastPacketDocuments ? { documents: state.lastPacketDocuments } : {}),
    };
    triggerDownload(JSON.stringify(payload, null, 2), `${stem}_ocr_regions.json`, 'application/json');
  });
}

if (els.btnRecompile) {
  els.btnRecompile.addEventListener('click', async () => {
    if (state.running || !els.bekernText) return;
    showAlert('');
    const txt = els.bekernText.value.trim();
    if (!txt) {
      showAlert('Enter or generate bekern+ tokens first.', 'warn');
      return;
    }
    if (await compileAndEnableDownloads(txt)) {
      setProgress(100, 'Recompiled .mscz and .musicxml in worker via mscz-rs WASM.', 'Compiled');
    }
  });
}

if (els.btnCopyBekern) {
  els.btnCopyBekern.addEventListener('click', async () => {
    if (!els.bekernText?.value) return;
    try {
      await navigator.clipboard.writeText(els.bekernText.value);
      showAlert('Copied bekern+ tokens to clipboard.', 'ok');
      setTimeout(() => showAlert(''), 2000);
    } catch {
      els.bekernText.select();
      document.execCommand('copy');
    }
  });
}

if (els.btnSampleBekern) {
  els.btnSampleBekern.addEventListener('click', async () => {
    if (state.running) return;
    showAlert('');
    if (els.bekernDetails) els.bekernDetails.open = true;
    if (els.bekernText) els.bekernText.value = SAMPLE_BEKERN;
    if (els.scoreTitle && !els.scoreTitle.value.trim()) {
      els.scoreTitle.value = 'WASM Sample Melody';
    }
    const toks = SAMPLE_BEKERN.split(/\s+/);
    if (els.statTokens) els.statTokens.textContent = String(toks.length);
    if (els.statSystems) els.statSystems.textContent = '1';
    if (await compileAndEnableDownloads(SAMPLE_BEKERN)) {
      setProgress(100, 'Compiled sample score via mscz-rs WASM worker — ready to download .mscz / .musicxml.', 'WASM Ready');
    }
  });
}

// Register offline Service Worker (preserves COOP/COEP/CORP, excludes /models/)
if (typeof navigator !== 'undefined' && 'serviceWorker' in navigator && window.isSecureContext) {
  navigator.serviceWorker.register('./sw.js', { scope: './' }).catch((err: unknown) => {
    const msg = err instanceof Error ? err.message : String(err);
    console.warn('[sw] registration skipped:', msg);
  });
}

// Boot
initWorker();
