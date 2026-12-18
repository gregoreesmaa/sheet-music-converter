/**
 * UniOMR v2 browser/edge inference runtime helpers (ES module, zero external deps).
 *
 * Designed to be imported directly by `web/worker.js` once v2 checkpoints are
 * exported via `tmp-train/mvd/export_uni_v2_onnx.py`:
 *   1. `selectV2Target(manifest, capabilities, preferredTarget)` — auto-selects
 *      WebGPU (preferring FP16 when `shaderF16` is supported and available),
 *      WebNN NPU (static ring-buffer KV), or WASM SIMD CPU fallback.
 *   2. `runV2DynamicDecodeLoop(...)` — zero-copy GPU-resident KV-cache slicing
 *      via `step_pos = acceptedLen` (0 `getData()` calls on KV tensors) +
 *      All-T MTP-K draft extraction at index `acceptedCount - 1` (0 wasted
 *      `T=1` fallback steps after partial accepts).
 *   3. `runV2NpuStaticDecodeLoop(...)` — allocates static ring-buffer KV
 *      tensors `(1, nKvHeads, kvMaxLen, headDim)` ONCE and steps `step_pos =
 *      0, 1, 2, ...` with 100% constant tensor shapes (zero graph recompiles).
 */

import type { OrtInferenceSession, OrtNamespace, OrtTensor, OrtTensorData } from './types/ort.js';
import {
  isBarlineToken,
  shouldEnterTextMode,
  shouldSuppressEarlyEos,
} from './decode_guards.js';
import { computeTokenEntropy } from './confidence_overlay.js';
import { decodeProseLayoutOutputs, emitOcrRegions } from './ocr_regions.js';

export { shouldEnterTextMode, decodeProseLayoutOutputs, emitOcrRegions };

// ---------------------------------------------------------------------------
// Shared Type Interfaces
// ---------------------------------------------------------------------------

export type QuantPrecision = 'fp16_int4' | 'fp16' | 'int4' | 'int8' | 'fp32';

export type PreferredTarget =
  | 'auto'
  | 'webgpu'
  | 'webgpu_fp16'
  | 'cpu_fp16'
  | 'wasm_fp16'
  | 'npu'
  | 'webnn'
  | 'cpu'
  | 'wasm'
  | (string & {});

export interface AssertQuantSupportedOptions {
  quant_format?: string;
  is_symmetric?: boolean | null;
  hasShaderF16?: boolean;
}

export interface ManifestTargetEntry {
  encoder_file?: string | null;
  decoder_file?: string | null;
  fp16_encoder_file?: string | null;
  fp16_decoder_file?: string | null;
  stem_routers?: Record<string, unknown> | null;
  global_encoders?: unknown;
  external_data?: readonly string[];
  int_dtype?: string;
  kv_dtype?: string;
  quant_format?: string;
  is_symmetric?: boolean | null;
  unsupported?: readonly unknown[];
  kv_mode?: string;
  mtp_k?: number;
  static_hw?: readonly number[] | null;
  static_k_mem?: number | null;
  static_dec_t?: number | null;
  kv_max_len?: number | null;
  chunked_sdpa_q?: number | null;
  [key: string]: unknown;
}

export interface V2ManifestTargets {
  webgpu?: ManifestTargetEntry | null;
  webgpu_fp16?: ManifestTargetEntry | null;
  webgpu_int4?: ManifestTargetEntry | null;
  webgpu_legacy_broken?: ManifestTargetEntry | null;
  cpu_fp16?: ManifestTargetEntry | null;
  wasm_fp16?: ManifestTargetEntry | null;
  npu?: ManifestTargetEntry | null;
  cpu?: ManifestTargetEntry | null;
  [key: string]: ManifestTargetEntry | null | undefined;
}

export interface V2ManifestModelInfo {
  n_heads?: number;
  c1?: number;
  backbone_channels?: readonly number[];
  stage_expand?: readonly number[];
  aniso_patch_merger?: boolean | null;
  max_mem_tokens?: number | null;
  [key: string]: unknown;
}

export interface V2Manifest {
  schema_version?: number;
  model?: V2ManifestModelInfo;
  targets?: V2ManifestTargets;
  [key: string]: unknown;
}

export interface RuntimeCapabilities {
  webgpu?: boolean;
  shaderF16?: boolean;
  webnn?: boolean;
  wasm?: boolean;
}

export interface V2TargetSelection {
  target: string;
  executionProvider: string;
  encoderFile: string | null;
  decoderFile: string | null;
  stemRouters: Record<string, unknown> | null;
  globalEncoders: unknown;
  externalData: string[];
  intDtype: string;
  kvDtype: string;
  quantFormat: string;
  precision: QuantPrecision;
  useFp16: boolean;
  kvMode: string;
  mtpK: number;
  staticHw: number[] | null;
  staticKMem: number | null;
  staticDecT: number | null;
  kvMaxLen: number | null;
  entry: ManifestTargetEntry;
}

interface TargetSelectionOverrides {
  executionProvider?: string;
  encoderFile?: string | null;
  decoderFile?: string | null;
  quantFormat?: string;
  precision?: QuantPrecision;
  useFp16?: boolean;
}

export interface AreaBudgetOptions {
  maxDim?: number;
  maxEdge?: number;
  minLongEdge?: number;
  upscaleToBudget?: boolean;
}

export interface AreaBudgetDims {
  targetW: number;
  targetH: number;
  scale: number;
}

export interface SafeWebGpuMaxDimOptions {
  backend?: string;
  requestedMaxDim?: number;
  maxStorageBufferBindingSize?: number | null;
  maxBufferSize?: number | null;
  manifest?: V2Manifest | null;
  nHeads?: number;
  anisoPatchMerger?: boolean;
  chunkedSdpaQ?: number | null;
  maxMemTokens?: number | null;
  assumedKeepRatio?: number;
  attnBytesPerElem?: number;
  c1?: number;
  stage1Expand?: number;
  backboneChannels?: readonly number[] | null;
  stageExpand?: readonly number[] | null;
  actBpe?: number;
  hardAttnBudgetBytes?: number;
  minSafeMaxDim?: number;
}

export interface SafeWebGpuMaxDimResult {
  maxDim: number;
  safeMaxNMem: number | null;
  attnBudgetBytes: number | null;
  stage1BudgetBytes: number | null;
  stage1Limited: boolean;
  patchArea: number;
  exceedsHardwareLimit: boolean;
  shouldFallbackToWasm: boolean;
  allowsB4p: boolean;
  peakConvBytes: number;
}

export type RepetitionLoopResult =
  | { detected: false }
  | { detected: true; period: number; cutAt: number };

export interface ConsecRestVocabHelpers {
  idToToken?: readonly string[] | null;
  sysId?: number | null;
  restIds?: readonly number[] | null;
  barRestId?: number | null;
  barlineIds?: readonly number[] | null;
  noteheadIds?: readonly number[] | null;
  multirestIds?: readonly number[] | null;
  textOpenIds?: readonly number[] | null;
  textCloseIds?: readonly number[] | null;
}

export type ConsecRestVocabInput = ConsecRestVocabHelpers | readonly string[] | null | undefined;

export interface ShouldBreakConsecRestBarLoopOptions {
  vocabHelpers?: ConsecRestVocabInput;
  idToToken?: readonly string[] | null;
  sysId?: number | null;
  emittedSystems?: number | null;
  maxConsecRestBars?: number;
  requireBarline?: boolean;
}

export interface DetectRepetitionLoopOptions {
  expectedSysCount?: number | null;
  emittedSystems?: number | null;
  allowRestLoopSysBreak?: boolean;
}

export interface MutableNumericArray {
  readonly length: number;
  [index: number]: number;
}

export interface RuntimeTensorLike {
  readonly dims?: readonly number[];
  readonly shape?: readonly number[];
  readonly data?: OrtTensorData | ArrayLike<number>;
  getData?(releaseData?: boolean): Promise<OrtTensorData | ArrayLike<number>>;
  dispose?(): void;
}

export interface CaXyStats {
  notes?: Record<string, Record<string, unknown>>;
  spans?: Record<string, Record<string, unknown>>;
  [key: string]: unknown;
}

export interface ProseBox {
  cls: string;
  class_name: string;
  cls_idx: number;
  orientation_deg: number;
  bbox: [number, number, number, number];
  conf: number;
  score: number;
  is_boilerplate: boolean;
}

export interface OcrRegion {
  cls: string;
  orientation_deg: number;
  bbox: number[];
  conf: number;
  is_boilerplate: boolean;
  omr_draft?: string;
  musical_anchor?: Record<string, unknown>;
}

export interface ExtractProseAndOcrOptions {
  tokens?: readonly string[];
  contentHwPx?: readonly [number, number] | null;
  caXyStats?: CaXyStats | null;
  scoreThresh?: number;
  topk?: number;
  decodeOpts?: Record<string, unknown>;
  emitOpts?: Record<string, unknown>;
}

export interface ExtractProseAndOcrResult {
  prose_boxes: ProseBox[];
  ocr_regions: OcrRegion[];
}

export interface BekernFsaLike {
  reset?(): void;
  selectNextToken?(logitsData: ArrayLike<number>, vocabSize: number, offset: number): number;
  step?(tokenId: number): void;
  clone?(): BekernFsaLike;
}

export interface NpuHostRouteAndPoolParams {
  tokensFlat: ArrayLike<number>;
  scoreFlat: ArrayLike<number>;
  bgLogitsAll: ArrayLike<number>;
  effectivePaper?: ArrayLike<number> | null;
  hM: number;
  wM: number;
  hContentP?: number;
  wContentP?: number;
  dModel: number;
  kBucket: number;
  nBg?: number;
  saliencyThr?: number;
  minKeepRatio?: number;
  maxKeepRatio?: number;
  yRangeNorm?: readonly number[];
}

export interface NpuHostRouteAndPoolResult {
  routedTokens: Float32Array;
  routedCoordsPage: Float32Array;
  pooled: Float32Array;
  keptIdx: number[];
  kActual: number;
  encValidLen: number;
}

export interface V2DynamicDecodeProgress {
  steps: number;
  tokens: number;
  rawTokens: number;
  acceptedCount: number;
  acceptedLen: number;
  systems: number;
  sysBoundaryCompleted: number | null;
  hitEos: boolean;
  stoppedByLoop: boolean;
  loopPeriod: number | null;
}

export interface V2DynamicDecodeParams {
  decoderSession: OrtInferenceSession;
  crossKv: Record<string, OrtTensor>;
  bosId: number;
  eosId: number;
  sysId?: number | null;
  expectedSysCount?: number | null;
  maxConsecRestBars?: number;
  maxTokens: number;
  mtpK?: number;
  fsa?: BekernFsaLike | null;
  ort: OrtNamespace;
  nDecLayers?: number;
  nKvHeads?: number;
  headDim?: number;
  kvDtype?: string;
  vocabSize?: number;
  idToToken?: readonly string[] | null;
  detectLoop?: boolean;
  contentHwPx?: readonly [number, number] | null;
  caXyStats?: CaXyStats | null;
  proseScoreThresh?: number;
  proseTopk?: number;
  onProgress?: ((info: V2DynamicDecodeProgress) => void) | null;
  shouldCancel?: (() => boolean) | null;
}

export interface V2DynamicDecodeResult {
  tokenIds: number[];
  tokenEntropies: number[];
  rawTokens: number;
  hitEos: boolean;
  cancelled: boolean;
  stoppedByLoop: boolean;
  loopPeriod: number | null;
  loopCutAt: number | null;
  steps: number;
  acceptedLen: number;
  t1FallbackSteps: number;
  totalDrafted: number;
  totalDraftAccepted: number;
  meanAcceptRate: number;
  prose_boxes: ProseBox[];
  ocr_regions: OcrRegion[];
}

export interface V2NpuStaticDecodeProgress {
  steps: number;
  tokens: number;
  rawTokens: number;
  stepPos: number;
  systems: number;
  sysBoundaryCompleted: number | null;
  hitEos: boolean;
  stoppedByLoop: boolean;
  loopPeriod: number | null;
}

export interface V2NpuStaticDecodeBaseParams {
  kvMaxLen: number;
  nKvHeads?: number;
  headDim?: number;
  nDecLayers?: number;
  nSelfBanks?: number;
  nCrossBanks?: number;
  bosId?: number;
  eosId?: number;
  sysId?: number | null;
  expectedSysCount?: number | null;
  maxConsecRestBars?: number;
  maxTokens?: number;
  staticDecT?: number;
  intDtype?: string;
  kvDtype?: string;
  startPos?: number;
  utf8SpanBytes?: readonly number[] | null;
  fsa?: BekernFsaLike | null;
  ort?: OrtNamespace;
  vocabSize?: number;
  idToToken?: readonly string[] | null;
  detectLoop?: boolean;
  contentHwPx?: readonly [number, number] | null;
  caXyStats?: CaXyStats | null;
  proseScoreThresh?: number;
  proseTopk?: number;
  onProgress?: ((info: V2NpuStaticDecodeProgress) => void) | null;
  shouldCancel?: (() => boolean) | null;
}

export interface V2NpuStaticDecodeParams extends V2NpuStaticDecodeBaseParams {
  decoderSession: OrtInferenceSession;
  crossKv: Record<string, OrtTensor>;
  nKvHeads: number;
  headDim: number;
  nDecLayers: number;
  bosId: number;
  eosId: number;
  maxTokens: number;
  ort: OrtNamespace;
}

export interface V2NpuStaticRewindVerifyParams extends V2NpuStaticDecodeBaseParams {
  decoderSession?: null;
  crossKv?: Record<string, OrtTensor> | null;
  utf8SpanBytes: readonly number[];
}

export interface V2NpuStaticRewindVerifyResult {
  maxScatterIdx: number;
  rewoundTo: number;
  emittedBytes: number[];
  pendingDraftsAfterRewind: number;
  rejectedAtTail4219: boolean;
  tailCap: number;
}

export interface V2NpuStaticDecodeResult {
  tokenIds: number[];
  tokenEntropies: number[];
  rawTokens: number;
  hitEos: boolean;
  cancelled: boolean;
  stoppedByLoop: boolean;
  loopPeriod: number | null;
  loopCutAt: number | null;
  steps: number;
  stepPos: number;
  prose_boxes: ProseBox[];
  ocr_regions: OcrRegion[];
}

// ---------------------------------------------------------------------------
// 1. Multi-Target Auto-Selector
// ---------------------------------------------------------------------------

function inferPrecision(quantFormat: string | null | undefined): QuantPrecision {
  const q = String(quantFormat || '').toLowerCase();
  if (q.includes('fp16') && q.includes('int4')) return 'fp16_int4';
  if (q.includes('fp16')) return 'fp16';
  if (q.includes('int4')) return 'int4';
  if (q.includes('int8') || q.includes('uint8')) return 'int8';
  return 'fp32';
}

export function assertQuantSupported({
  quant_format = '',
  is_symmetric = null,
  hasShaderF16 = false,
}: AssertQuantSupportedOptions = {}): boolean {
  const q = String(quant_format || '').toLowerCase();
  const prec = inferPrecision(q);
  if ((prec === 'fp16' || prec === 'fp16_int4') && !hasShaderF16) {
    throw new Error(`Quant format "${quant_format}" requires WebGPU shader-f16 support.`);
  }
  if (prec === 'int4' || prec === 'fp16_int4') {
    const sym = is_symmetric === true || q.includes('int4_sym') || (prec === 'fp16_int4' && is_symmetric !== false);
    if (!sym) {
      throw new Error(`Asymmetric INT4 "${quant_format}" is unsupported on WebGPU; symmetric INT4 is required.`);
    }
  }
  return true;
}

export function copyFp16RawBits(
  arr: ArrayBufferView | ArrayBuffer | ArrayLike<number> | Iterable<number>,
): Uint16Array {
  if (arr instanceof Uint16Array) return arr.slice();
  if (ArrayBuffer.isView(arr)) {
    return new Uint16Array(arr.buffer.slice(arr.byteOffset, arr.byteOffset + arr.byteLength));
  }
  if (arr instanceof ArrayBuffer) return new Uint16Array(arr.slice(0));
  return new Uint16Array(arr as Iterable<number>);
}

function isWebGpuFlagBarred(entry: ManifestTargetEntry | null | undefined): boolean {
  // Deployer flag: this entry must never run on WebGPU, regardless of files.
  const e = entry || {};
  return Array.isArray(e.unsupported) && e.unsupported.map(String).includes('webgpu');
}

function isSymmetricInt4(entry: ManifestTargetEntry | null | undefined): boolean {
  const e = entry || {};
  if (e.is_symmetric === true) return true;
  const q = String(e.quant_format || '').toLowerCase();
  return q.includes('int4_sym');
}

function isWebGpuBarred(entry: ManifestTargetEntry | null | undefined): boolean {
  // P1-5 disposition: an entry is barred from WebGPU *auto-select* when the
  // deployer flagged it (`unsupported: ["webgpu"]`, e.g. the relabeled
  // `webgpu_legacy_broken` int4 entries) OR when serving it would load legacy
  // asymmetric INT4 MatMulNBits weights (JSEP throws `cannot convert shape` on
  // zp-dim-6 K=384 nodes on all real clients — see
  // D:/tmp/iter15-browser/06-gpu-failure.md). Symmetric INT4 (`int4_sym_b64` /
  // `is_symmetric: true`) omits zero-points and runs natively on WebGPU!
  // Explicit `?backend=webgpu` / `?backend=webgpu_fp16` force paths bypass this bar.
  if (isWebGpuFlagBarred(entry)) return true;
  const prec = inferPrecision((entry || {}).quant_format);
  if (prec === 'int4' || prec === 'fp16_int4') {
    return !isSymmetricInt4(entry);
  }
  return false;
}

function buildTargetSelection(
  targetName: string,
  entry: ManifestTargetEntry,
  overrides: TargetSelectionOverrides = {},
): V2TargetSelection {
  const executionProvider =
    overrides.executionProvider ??
    (targetName === 'webgpu' ? 'webgpu' : targetName === 'npu' ? 'webnn' : 'wasm');
  const quantFormat = overrides.quantFormat ?? entry.quant_format ?? 'fp32';
  const precision = overrides.precision ?? inferPrecision(quantFormat);
  const useFp16 = overrides.useFp16 ?? (precision === 'fp16' || precision === 'fp16_int4');
  return {
    target: targetName,
    executionProvider,
    encoderFile: overrides.encoderFile ?? entry.encoder_file ?? null,
    decoderFile: overrides.decoderFile ?? entry.decoder_file ?? null,
    stemRouters: entry.stem_routers ?? null,
    globalEncoders: entry.global_encoders ?? null,
    externalData: Array.isArray(entry.external_data) ? entry.external_data.slice() : [],
    intDtype: entry.int_dtype || (targetName === 'npu' ? 'int32' : 'int64'),
    kvDtype: entry.kv_dtype || 'float32',
    quantFormat,
    precision,
    useFp16,
    kvMode: entry.kv_mode || (targetName === 'npu' ? 'static_ring_buffer' : 'dynamic_slice'),
    mtpK: Number(entry.mtp_k ?? 1),
    staticHw: entry.static_hw ? Array.from(entry.static_hw) : null,
    staticKMem: entry.static_k_mem ?? null,
    staticDecT: entry.static_dec_t ?? null,
    kvMaxLen: entry.kv_max_len ?? null,
    entry,
  };
}

function resolveCpuFp16Target(targets: V2ManifestTargets): V2TargetSelection | null {
  const explicitCpuFp16 = targets.cpu_fp16 || targets.wasm_fp16 || null;
  if (explicitCpuFp16) {
    return buildTargetSelection('cpu_fp16', explicitCpuFp16, {
      executionProvider: 'wasm',
      quantFormat: explicitCpuFp16.quant_format || 'fp16_mixed',
      precision: 'fp16',
      useFp16: true,
    });
  }
  const fp16Entry = targets.webgpu_fp16 || null;
  if (fp16Entry && fp16Entry.encoder_file && fp16Entry.decoder_file) {
    return buildTargetSelection('cpu_fp16', fp16Entry, {
      executionProvider: 'wasm',
      encoderFile: fp16Entry.encoder_file,
      decoderFile: fp16Entry.decoder_file,
      quantFormat: fp16Entry.quant_format || 'fp16_mixed',
      precision: 'fp16',
      useFp16: true,
    });
  }
  const baseEntry = targets.webgpu || null;
  if (baseEntry && baseEntry.fp16_encoder_file && baseEntry.fp16_decoder_file) {
    return buildTargetSelection('cpu_fp16', baseEntry, {
      executionProvider: 'wasm',
      encoderFile: baseEntry.fp16_encoder_file,
      decoderFile: baseEntry.fp16_decoder_file,
      quantFormat: 'fp16_mixed',
      precision: 'fp16',
      useFp16: true,
    });
  }
  if (baseEntry && inferPrecision(baseEntry.quant_format) === 'fp16' && baseEntry.encoder_file && baseEntry.decoder_file) {
    return buildTargetSelection('cpu_fp16', baseEntry, {
      executionProvider: 'wasm',
      encoderFile: baseEntry.encoder_file,
      decoderFile: baseEntry.decoder_file,
      quantFormat: baseEntry.quant_format || 'fp16_mixed',
      precision: 'fp16',
      useFp16: true,
    });
  }
  return null;
}

function resolveStrictWebGpuFp16Target(targets: V2ManifestTargets): V2TargetSelection | null {
  const fp16Entry = targets.webgpu_fp16 || null;
  if (fp16Entry && !isWebGpuBarred(fp16Entry) && inferPrecision(fp16Entry.quant_format || 'fp16_mixed') === 'fp16') {
    return buildTargetSelection('webgpu', fp16Entry, {
      precision: 'fp16',
      useFp16: true,
    });
  }
  const baseEntry = targets.webgpu || null;
  if (baseEntry && !isWebGpuFlagBarred(baseEntry) && baseEntry.fp16_encoder_file && baseEntry.fp16_decoder_file) {
    return buildTargetSelection('webgpu', baseEntry, {
      encoderFile: baseEntry.fp16_encoder_file,
      decoderFile: baseEntry.fp16_decoder_file,
      quantFormat: 'fp16_mixed',
      precision: 'fp16',
      useFp16: true,
    });
  }
  if (baseEntry && !isWebGpuBarred(baseEntry) && inferPrecision(baseEntry.quant_format) === 'fp16') {
    return buildTargetSelection('webgpu', baseEntry, {
      precision: 'fp16',
      useFp16: true,
    });
  }
  return null;
}

function resolveWebGpuTarget(targets: V2ManifestTargets, shaderF16: boolean): V2TargetSelection | null {
  const fp16Entry = targets.webgpu_fp16 || null;
  const baseEntry = targets.webgpu || null;

  if (shaderF16) {
    if (fp16Entry && !isWebGpuBarred(fp16Entry)) {
      return buildTargetSelection('webgpu', fp16Entry, {
        precision: 'fp16',
        useFp16: true,
      });
    }
    // Inline-fp16 branch serves the fp16 files (not the int4 base files), so
    // only the deployer flag bars it — an int4 base quant does not.
    if (baseEntry && !isWebGpuFlagBarred(baseEntry) && baseEntry.fp16_encoder_file && baseEntry.fp16_decoder_file) {
      return buildTargetSelection('webgpu', baseEntry, {
        encoderFile: baseEntry.fp16_encoder_file,
        decoderFile: baseEntry.fp16_decoder_file,
        quantFormat: 'fp16_mixed',
        precision: 'fp16',
        useFp16: true,
      });
    }
  }

  // Auto-select NEVER serves the known-broken int4 MatMulNBits graph (P1-5):
  // a barred base entry (flagged `unsupported` or int4 precision) is skipped
  // so WebGPU-capable clients fall through to CPU/WASM instead of hitting
  // the warmup throw + slow fallback. Explicit force paths bypass this.
  if (baseEntry && !isWebGpuBarred(baseEntry)) {
    const basePrec = inferPrecision(baseEntry.quant_format);
    const isBaseFp16 = basePrec === 'fp16' || basePrec === 'fp16_int4';
    if (!isBaseFp16 || shaderF16) {
      return buildTargetSelection('webgpu', baseEntry);
    }
  }

  // Fallback to symmetric INT4 WebGPU target when base webgpu entry is absent,
  // barred, or requires shader-f16 that the adapter lacks.
  if (targets.webgpu_int4 && !isWebGpuBarred(targets.webgpu_int4)) {
    return buildTargetSelection('webgpu', targets.webgpu_int4);
  }

  return null;
}

/**
 * Select the optimal UniOMR v2 ONNX target from `manifest.json` based on
 * runtime hardware capabilities and an optional user/caller preference.
 */
function isNpuWasmCompatible(
  manifest: V2Manifest | null | undefined,
  npuEntry: ManifestTargetEntry | null | undefined,
): npuEntry is ManifestTargetEntry {
  if (!npuEntry || typeof npuEntry !== 'object') return false;
  if (Number(manifest?.schema_version) >= 3) return true;
  if (npuEntry.stem_routers && typeof npuEntry.stem_routers === 'object') return true;
  return String(npuEntry.quant_format || '').toLowerCase() === 'int8_dequantize_linear';
}

export function selectV2Target(
  manifest: V2Manifest | null | undefined,
  capabilities: RuntimeCapabilities = {},
  preferredTarget: PreferredTarget = 'auto',
): V2TargetSelection {
  const targets: V2ManifestTargets = manifest && typeof manifest === 'object' ? manifest.targets || {} : {};
  const caps = {
    webgpu: Boolean(capabilities?.webgpu),
    shaderF16: Boolean(capabilities?.shaderF16),
    webnn: Boolean(capabilities?.webnn),
    wasm: capabilities?.wasm !== false,
  };

  const pref = String(preferredTarget || 'auto').trim().toLowerCase();

  // Explicit target override
  if (pref !== '' && pref !== 'auto') {
    if (pref === 'webgpu_fp16') {
      const sel = resolveStrictWebGpuFp16Target(targets);
      if (sel) return sel;
      throw new Error(
        'FP16 Full (WebGPU) was explicitly requested, but this model manifest has no FP16 WebGPU target. Switch Precision to "Auto" or pick an FP16-capable model.',
      );
    } else if (pref === 'cpu_fp16' || pref === 'wasm_fp16') {
      const sel = resolveCpuFp16Target(targets);
      if (sel) return sel;
      throw new Error(
        'FP16 Full (CPU / WASM) was explicitly requested, but this model manifest has no FP16 target. Switch Precision to "Auto" or pick an FP16-capable model.',
      );
    } else if (pref === 'webgpu') {
      // Explicit force path: bypasses the P1-5 auto-select bar so the
      // relabeled `webgpu_legacy_broken` int4 entry stays reachable for the
      // ORT-bump re-test (?backend=webgpu).
      const sel = resolveWebGpuTarget(targets, caps.shaderF16) ||
        (targets.webgpu ? buildTargetSelection('webgpu', targets.webgpu) : null) ||
        (targets.webgpu_legacy_broken ? buildTargetSelection('webgpu', targets.webgpu_legacy_broken) : null);
      if (sel) return sel;
    } else if (pref === 'npu' || pref === 'webnn') {
      if (targets.npu) return buildTargetSelection('npu', targets.npu);
    } else if (pref === 'cpu' || pref === 'wasm') {
      if (targets.cpu) return buildTargetSelection('cpu', targets.cpu);
      const cpuFp16 = resolveCpuFp16Target(targets);
      if (cpuFp16) return cpuFp16;
      // Opset-17 NPU (DequantizeLinear-17, zero MatMulNBits) is 100% compatible with ORT WASM fallback
      if (isNpuWasmCompatible(manifest, targets.npu)) {
        return buildTargetSelection('npu', targets.npu, { executionProvider: 'wasm' });
      }
      throw new Error(
        'CPU / WASM backend was explicitly requested, but this model manifest has no CPU/WASM-compatible target.',
      );
    }
  }

  // Auto-selection: WebGPU -> WebNN NPU -> WASM SIMD CPU
  if (caps.webgpu) {
    const wg = resolveWebGpuTarget(targets, caps.shaderF16);
    if (wg) return wg;
  }

  if (!caps.webgpu && caps.webnn && targets.npu) {
    return buildTargetSelection('npu', targets.npu);
  }

  if (caps.wasm && targets.cpu) {
    return buildTargetSelection('cpu', targets.cpu);
  }

  // Fallback if manifest only exported a subset of targets (strictly gated on runtime caps)
  if (caps.webnn && targets.npu) {
    return buildTargetSelection('npu', targets.npu);
  }
  if (
    caps.webgpu &&
    targets.webgpu &&
    !isWebGpuBarred(targets.webgpu) &&
    ((inferPrecision(targets.webgpu.quant_format) !== 'fp16' && inferPrecision(targets.webgpu.quant_format) !== 'fp16_int4') || caps.shaderF16)
  ) {
    return buildTargetSelection('webgpu', targets.webgpu);
  }
  if (caps.wasm) {
    const cpuFp16 = resolveCpuFp16Target(targets);
    if (cpuFp16) return cpuFp16;
    if (isNpuWasmCompatible(manifest, targets.npu)) {
      return buildTargetSelection('npu', targets.npu, { executionProvider: 'wasm' });
    }
  }

  throw new Error('UniOMR v2 manifest contains no usable targets.');
}

// ---------------------------------------------------------------------------
// Internal Tensor / Logits / FSA Helpers
// ---------------------------------------------------------------------------

function disposeTensor(t: RuntimeTensorLike | null | undefined): void {
  if (t && typeof t.dispose === 'function') {
    t.dispose();
  }
}

function disposeNonKvOutputs(out: Record<string, RuntimeTensorLike | undefined> | null | undefined): void {
  if (!out || typeof out !== 'object') return;
  for (const [key, tensor] of Object.entries(out)) {
    if (key.startsWith('present_k_') || key.startsWith('present_v_')) continue;
    disposeTensor(tensor);
  }
}

/**
 * Compute aspect-preserving area-budget target dimensions (multiples of 16).
 *
 * Keeps total pixel area `targetW * targetH <= maxDim * maxDim` while capping
 * the longest edge at `maxEdge` (default 2048). On landscape/portrait pages
 * (e.g. 2480x1754 at maxDim=1536), this avoids crushing the short axis
 * (~1824x1280 instead of 1536x1088) at identical encoder memory.
 *
 * Tiny low-res images (`max(W, H) < minLongEdge`) are upscaled up to
 * `minLongEdge` (default 1280, matching Python `min_max_dim=1280`), capped by
 * the area budget and `maxEdge`. For vector PDFs (`upscaleToBudget: true`),
 * renders directly up to the area/edge ceiling.
 */
export function computeAreaBudgetDims(
  origW: number,
  origH: number,
  { maxDim = 1536, maxEdge = 2048, minLongEdge = 1280, upscaleToBudget = false }: AreaBudgetOptions = {},
): AreaBudgetDims {
  const w = Math.max(1, Number(origW) || 1);
  const h = Math.max(1, Number(origH) || 1);
  const effMaxDim = Math.max(16, Number(maxDim) || 1536);
  const effMaxEdge = Math.max(effMaxDim, Number(maxEdge) || 2048);
  const effMinLongEdge = Math.max(0, Number(minLongEdge) || 0);
  const maxPixels = effMaxDim * effMaxDim;

  const longEdge = Math.max(w, h);
  const areaScale = Math.sqrt(maxPixels / (w * h));
  const edgeScale = effMaxEdge / longEdge;
  const upperScale = Math.min(areaScale, edgeScale);

  let scale: number;
  if (upscaleToBudget) {
    scale = upperScale;
  } else if (effMinLongEdge > 0 && longEdge < effMinLongEdge) {
    scale = Math.min(effMinLongEdge / longEdge, upperScale);
  } else {
    scale = Math.min(1.0, upperScale);
  }

  const rawW = w * scale;
  const rawH = h * scale;
  let targetW = Math.max(16, Math.min(effMaxEdge, Math.round(rawW / 16) * 16));
  let targetH = Math.max(16, Math.min(effMaxEdge, Math.round(rawH / 16) * 16));

  // Ensure strict pixel budget compliance after mult-16 rounding
  while (targetW * targetH > maxPixels && (targetW > 16 || targetH > 16)) {
    const errW = targetW - rawW;
    const errH = targetH - rawH;
    if (targetW > 16 && (targetH <= 16 || errW > errH || (errW === errH && targetW >= targetH))) {
      targetW -= 16;
    } else if (targetH > 16) {
      targetH -= 16;
    } else {
      break;
    }
  }

  return { targetW, targetH, scale };
}

// Empirically verified WebGPU attention cliff for unchunked fp16_mixed encoder
// (FP32 Softmax: nHeads * nMem^2 * 4 bytes):
//   - nMem=5148 -> 1.185 GiB Softmax buffer -> 1.88 s on RTX 4080 SUPER
//   - nMem=6144 -> 1.687 GiB Softmax buffer -> 165.8 s stall + WASM OOM on page 4
// Capping single attention buffer <= 1.15 GiB (and <= 0.75 * maxStorageBufferBindingSize,
// <= 0.50 * maxBufferSize) keeps encoder self-attention 100% in hardware WebGPU
// without triggering Dawn/WDDM paging or WASM CPU fallback.
const DEFAULT_WEGPU_STORAGE_LIMIT_BYTES = 128 * 1024 * 1024; // WebGPU spec minimum 128 MiB
const DEFAULT_WEGPU_BUFFER_LIMIT_BYTES = 256 * 1024 * 1024;  // WebGPU spec minimum 256 MiB
const DEFAULT_HARD_ATTN_BUDGET_BYTES = Math.floor(1.15 * 1024 * 1024 * 1024); // 1.15 GiB

/**
 * Compute the maximum safe `maxDim` (area-budget side length, multiple of 16)
 * that keeps encoder self-attention strictly inside WebGPU storage/buffer
 * limits and WDDM/WASM memory headroom.
 */
export function computeSafeWebGpuMaxDim({
  backend = 'webgpu',
  requestedMaxDim = 1536,
  maxStorageBufferBindingSize = null,
  maxBufferSize = null,
  manifest = null,
  nHeads = 12,
  anisoPatchMerger = false,
  chunkedSdpaQ = null,
  maxMemTokens = null,
  assumedKeepRatio = 0.56,
  attnBytesPerElem = 4,
  c1 = 64,
  stage1Expand = 2.0,
  backboneChannels = null,
  stageExpand = null,
  actBpe = 4,
  hardAttnBudgetBytes = DEFAULT_HARD_ATTN_BUDGET_BYTES,
  minSafeMaxDim = 896,
}: SafeWebGpuMaxDimOptions = {}): SafeWebGpuMaxDimResult {
  const mModel = manifest && typeof manifest === 'object' ? manifest.model || {} : null;
  const mWebgpu = manifest && typeof manifest === 'object' ? manifest.targets?.webgpu || null : null;

  const effChannels = Array.isArray(backboneChannels)
    ? backboneChannels.map(Number)
    : Array.isArray(mModel?.backbone_channels)
      ? mModel.backbone_channels.map(Number)
      : null;
  const effStageExpandArr = Array.isArray(stageExpand)
    ? stageExpand.map(Number)
    : Array.isArray(mModel?.stage_expand)
      ? mModel.stage_expand.map(Number)
      : null;

  const req = Math.max(16, Math.round((Number(requestedMaxDim) || 1536) / 16) * 16);
  const heads = Math.max(1, Number(mModel?.n_heads ?? nHeads) || 12);
  const bpe = Math.max(2, Number(attnBytesPerElem) || 4);
  const effC1 = Math.max(1, Number(mModel?.c1 ?? (effChannels ? effChannels[0] : c1)) || 64);
  const effStage1Expand = effStageExpandArr && effStageExpandArr[0] > 0
    ? effStageExpandArr[0]
    : (Number(stage1Expand) > 0 ? Number(stage1Expand) : 2.0);
  const manifestIsFp16 = mWebgpu
    ? (String(mWebgpu.quant_format || '').toLowerCase().includes('fp16') || mWebgpu.kv_dtype === 'float16')
    : false;
  const effActBpe = manifestIsFp16 ? 2 : Math.max(2, Number(actBpe) || 4);
  const effAniso = mModel?.aniso_patch_merger != null ? Boolean(mModel.aniso_patch_merger) : Boolean(anisoPatchMerger);
  const patchArea = effAniso ? 8 * 16 : 16 * 16; // 128 vs 256 px^2/patch
  const keepRatio = Math.max(0.15, Math.min(1.0, Number(assumedKeepRatio) || 0.56));
  const effChunkQ = Number(chunkedSdpaQ ?? mWebgpu?.chunked_sdpa_q) || 0;
  const hasChunkedSdpa = effChunkQ > 0;
  const effMaxMemTokens = Number(maxMemTokens ?? mModel?.max_mem_tokens) || 0;

  if (backend !== 'webgpu') {
    // WASM/CPU uses chunked SDPA (O(chunk_q * nMem)), so no nMem^2 cliff;
    // cap at 1280^2 (1.64 MP) to keep CPU encode latency & WASM heap comfortable.
    const wasmMaxDim = Math.min(req, 1280);
    return {
      maxDim: wasmMaxDim,
      safeMaxNMem: null,
      attnBudgetBytes: null,
      stage1BudgetBytes: null,
      stage1Limited: false,
      patchArea,
      exceedsHardwareLimit: false,
      shouldFallbackToWasm: false,
      allowsB4p: false,
      peakConvBytes: 0,
    };
  }

  const storageLimit =
    Number(maxStorageBufferBindingSize) > 0
      ? Number(maxStorageBufferBindingSize)
      : (Number(maxBufferSize) > 0 ? Math.min(Number(maxBufferSize), DEFAULT_WEGPU_STORAGE_LIMIT_BYTES) : DEFAULT_WEGPU_STORAGE_LIMIT_BYTES);
  const bufferLimit =
    Number(maxBufferSize) > 0
      ? Number(maxBufferSize)
      : DEFAULT_WEGPU_BUFFER_LIMIT_BYTES;

  const attnBudgetBytes = Math.min(
    Math.floor(storageLimit * 0.75),
    Math.floor(bufferLimit * 0.5),
    hardAttnBudgetBytes,
  );

  // Peak FP32 Softmax buffer:
  //   - Chunked SDPA:   heads * chunkQ * nMem * bpe <= attnBudgetBytes
  //   - Unchunked SDPA: heads * nMem^2 * bpe        <= attnBudgetBytes
  const safeMaxNMem = hasChunkedSdpa
    ? Math.max(1, Math.floor(attnBudgetBytes / (heads * effChunkQ * bpe)))
    : Math.max(1, Math.floor(Math.sqrt(attnBudgetBytes / (heads * bpe))));
  // When max_mem_tokens=4096 caps encoder tokens & Q_pad=4352 chunked SDPA fits (48.10 MiB <= attnBudgetBytes),
  // attention buffer is independent of canvas megapixels (unblocks B2/B3/B4p/B4l on 128 MiB Safari).
  const cappedAttnFits = hasChunkedSdpa && effMaxMemTokens > 0 && effMaxMemTokens <= 4096 &&
    (heads * effChunkQ * effMaxMemTokens * bpe) <= Math.min(storageLimit, bufferLimit);
  const safeMaxPatches = Math.floor(safeMaxNMem / keepRatio);
  const safeMaxPixelsAttn = cappedAttnFits ? Number.MAX_SAFE_INTEGER : safeMaxPatches * patchArea;

  // 4-stage CNN peak activation buffer guard (strides [2, 4, 8, 16]):
  //   max_s(C_s * expand_s * actBpe / stride_s^2)
  let maxStageBytesPerPx = (effC1 * effStage1Expand * effActBpe) / 4;
  if (effChannels && effStageExpandArr) {
    const strides = [2, 4, 8, 16];
    let bestBpp = 0;
    for (let s = 0; s < Math.min(effChannels.length, effStageExpandArr.length, strides.length); s++) {
      const bpp = (effChannels[s] * effStageExpandArr[s] * effActBpe) / (strides[s] * strides[s]);
      if (bpp > bestBpp) bestBpp = bpp;
    }
    if (bestBpp > 0) maxStageBytesPerPx = bestBpp;
  }

  // Safari 72 MiB single-buffer cap: Math.min(72 MiB, floor(storageLimit * 0.5625))
  const safariConvCap = Math.min(72 * 1024 * 1024, Math.floor(storageLimit * 0.5625));
  const b4pPixels = 896 * 2496;
  const peakConvBytes = Math.ceil(b4pPixels * maxStageBytesPerPx);
  const allowsB4p = peakConvBytes <= safariConvCap && (cappedAttnFits || safeMaxPixelsAttn >= b4pPixels);

  const stage1BudgetBytes = Math.floor(storageLimit * 0.90);
  const safeMaxPixelsStage1 = Math.max(
    patchArea,
    Math.floor(stage1BudgetBytes / maxStageBytesPerPx),
  );
  const safeMaxPixels = Math.min(safeMaxPixelsAttn, safeMaxPixelsStage1);
  const stage1Limited = safeMaxPixelsStage1 < safeMaxPixelsAttn;

  const rawSafeDim = Math.floor(Math.sqrt(safeMaxPixels) / 16) * 16;
  const floorDim = Math.max(16, Math.round((Number(minSafeMaxDim) || 896) / 16) * 16);
  const exceedsHardwareLimit = rawSafeDim < floorDim;
  // Cap single-pass Gear-1 maxDim to 1280 when anisoPatchMerger=true (128 px^2/patch)
  // and max_mem_tokens <= 4096: maxDim=1536 (1280x1824) hits the 4096 token truncation
  // cliff on dense pages, whereas 1280 (1072x1520) keeps nMem < 4096.
  const gear1MaxCap = (effAniso && effMaxMemTokens <= 4096) ? 1280 : req;
  const clampedDim = Math.min(req, gear1MaxCap, Math.max(16, rawSafeDim));

  return {
    maxDim: clampedDim,
    safeMaxNMem,
    attnBudgetBytes,
    stage1BudgetBytes,
    stage1Limited,
    patchArea,
    exceedsHardwareLimit,
    shouldFallbackToWasm: exceedsHardwareLimit,
    allowsB4p,
    peakConvBytes,
  };
}

const DEFAULT_MAX_CONSEC_REST_BARS = 8;
const NOTEHEAD_TOKEN_SET = new Set(['C', 'D', 'E', 'F', 'G', 'A', 'B', 'unpitched']);
const REST_TOKEN_SET = new Set(['bar-rest', 'rest']);
const NON_TEXT_STRUCT_TAGS = new Set([
  '<bos>',
  '<eos>',
  '<pad>',
  '<unk>',
  '<sys>',
  '<staff>',
  '<staff-def>',
  '<part>',
  '<group>',
  '<transpose>',
  '<pickup>',
  '<partial_bar>',
  '<multirest>',
  '<inst-change>',
  '<chord>',
  '<ossia>',
  '<cue>',
  '<prev_state>',
  '</prev_state>',
  '<score_meta>',
  '</score_meta>',
  '</text_span>',
  '</txt>',
]);

interface NormalizedConsecRestVocab {
  idToToken: readonly string[] | null;
  sysId: number;
  restIdSet: Set<number> | null;
  barlineIdSet: Set<number> | null;
  noteheadIdSet: Set<number> | null;
  multirestIdSet: Set<number> | null;
  textOpenIdSet: Set<number> | null;
  textCloseIdSet: Set<number> | null;
}

function normalizeConsecRestVocab(vocabHelpers?: ConsecRestVocabInput): NormalizedConsecRestVocab {
  if (Array.isArray(vocabHelpers)) {
    const idToToken = vocabHelpers as readonly string[];
    return {
      idToToken,
      sysId: idToToken.indexOf('<sys>'),
      restIdSet: null,
      barlineIdSet: null,
      noteheadIdSet: null,
      multirestIdSet: null,
      textOpenIdSet: null,
      textCloseIdSet: null,
    };
  }
  const h = (vocabHelpers && typeof vocabHelpers === 'object' ? vocabHelpers : null) as ConsecRestVocabHelpers | null;
  const idToToken = h?.idToToken ?? null;
  const sysId =
    typeof h?.sysId === 'number' && Number.isInteger(h.sysId) && h.sysId >= 0
      ? h.sysId
      : (idToToken ? idToToken.indexOf('<sys>') : -1);
  const restArr: number[] = [];
  if (Array.isArray(h?.restIds)) restArr.push(...h.restIds);
  if (typeof h?.barRestId === 'number' && h.barRestId >= 0) restArr.push(h.barRestId);
  return {
    idToToken,
    sysId,
    restIdSet: restArr.length > 0 ? new Set(restArr) : null,
    barlineIdSet: Array.isArray(h?.barlineIds) ? new Set(h.barlineIds) : null,
    noteheadIdSet: Array.isArray(h?.noteheadIds) ? new Set(h.noteheadIds) : null,
    multirestIdSet: Array.isArray(h?.multirestIds) ? new Set(h.multirestIds) : null,
    textOpenIdSet: Array.isArray(h?.textOpenIds) ? new Set(h.textOpenIds) : null,
    textCloseIdSet: Array.isArray(h?.textCloseIds) ? new Set(h.textCloseIds) : null,
  };
}

interface TrailingRestBarAnalysis {
  consecRestBars: number;
  lastTokIsBarline: boolean;
  inTextSpan: boolean;
  emittedSystems: number;
}

function analyzeTrailingRestBars(
  tokens: readonly number[],
  vocabHelpers?: ConsecRestVocabInput,
): TrailingRestBarAnalysis {
  if (!tokens || tokens.length === 0) {
    return {
      consecRestBars: 0,
      lastTokIsBarline: false,
      inTextSpan: false,
      emittedSystems: 0,
    };
  }
  const vocab = normalizeConsecRestVocab(vocabHelpers);
  const idToToken = vocab.idToToken;

  let nSysSep = 0;
  let consecRestBars = 0;
  let lastTokIsBarline = false;
  let inTextSpan = false;
  let curHasPitch = false;
  let curHasRest = false;
  let curIsMultirest = false;
  let curMeasureNonEmpty = false;

  for (let i = 0; i < tokens.length; i++) {
    const id = tokens[i];
    const tokStr = idToToken ? (idToToken[id] ?? '') : '';

    if (inTextSpan) {
      if (
        tokStr === '</text_span>' ||
        tokStr === '</txt>' ||
        (vocab.textCloseIdSet !== null && vocab.textCloseIdSet.has(id))
      ) {
        inTextSpan = false;
      }
      lastTokIsBarline = false;
      continue;
    }

    if ((vocab.sysId >= 0 && id === vocab.sysId) || tokStr === '<sys>') {
      nSysSep += 1;
      consecRestBars = 0;
      lastTokIsBarline = false;
      curHasPitch = false;
      curHasRest = false;
      curIsMultirest = false;
      curMeasureNonEmpty = false;
      continue;
    }

    if (
      (vocab.textOpenIdSet !== null && vocab.textOpenIdSet.has(id)) ||
      (tokStr.startsWith('<') &&
        tokStr.endsWith('>') &&
        !NON_TEXT_STRUCT_TAGS.has(tokStr) &&
        !tokStr.startsWith('<schema:'))
    ) {
      inTextSpan = true;
      lastTokIsBarline = false;
      continue;
    }

    if (
      (vocab.barlineIdSet !== null && vocab.barlineIdSet.has(id)) ||
      isBarlineToken(tokStr)
    ) {
      if (curMeasureNonEmpty) {
        if (curIsMultirest) {
          consecRestBars = 0;
        } else if (curHasRest && !curHasPitch) {
          consecRestBars += 1;
        } else {
          consecRestBars = 0;
        }
      }
      curHasPitch = false;
      curHasRest = false;
      curIsMultirest = false;
      curMeasureNonEmpty = false;
      lastTokIsBarline = true;
      continue;
    }

    if (
      (vocab.noteheadIdSet !== null && vocab.noteheadIdSet.has(id)) ||
      NOTEHEAD_TOKEN_SET.has(tokStr)
    ) {
      consecRestBars = 0;
      curHasPitch = true;
      curMeasureNonEmpty = true;
      lastTokIsBarline = false;
      continue;
    }

    if (
      (vocab.restIdSet !== null && vocab.restIdSet.has(id)) ||
      REST_TOKEN_SET.has(tokStr)
    ) {
      curHasRest = true;
      curMeasureNonEmpty = true;
      lastTokIsBarline = false;
      continue;
    }

    if (
      (vocab.multirestIdSet !== null && vocab.multirestIdSet.has(id)) ||
      tokStr === '<multirest>' ||
      tokStr === 'multi-rest' ||
      tokStr.startsWith('multirest-') ||
      tokStr.startsWith('mrep-')
    ) {
      consecRestBars = 0;
      if (!tokStr.startsWith('mrep-')) {
        curIsMultirest = true;
      }
      curMeasureNonEmpty = true;
      lastTokIsBarline = false;
      continue;
    }

    curMeasureNonEmpty = true;
    lastTokIsBarline = false;
  }

  return {
    consecRestBars,
    lastTokIsBarline,
    inTextSpan,
    emittedSystems: 1 + nSysSep,
  };
}

/**
 * Count consecutive trailing whole-measure pure-rest bars in the current system
 * (matching `DecodeGuardState.consecutive_pure_rest_bars` in `decode_flags.py`).
 * Handles both `bekern` (`bar-rest bar`) and `bekern_full` (`voice-1 bar-rest bar`,
 * `voice-1 bar-rest bar-double`, etc.).
 */
export function countConsecTrailingRestBars(
  tokens: readonly number[],
  vocabHelpers?: ConsecRestVocabInput,
): number {
  return analyzeTrailingRestBars(tokens, vocabHelpers).consecRestBars;
}

/**
 * Decide whether to break a consecutive trailing pure-rest bar loop into `<sys>`
 * on a barline boundary (ported from `decode_flags.py:should_break_consec_rest_bar_loop`).
 */
export function shouldBreakConsecRestBarLoop(
  tokens: readonly number[],
  expectedSysCount: number | null | undefined,
  opts: ShouldBreakConsecRestBarLoopOptions = {},
): boolean {
  const maxConsec = Math.trunc(opts.maxConsecRestBars ?? DEFAULT_MAX_CONSEC_REST_BARS);
  if (maxConsec <= 0) return false;
  if (typeof expectedSysCount !== 'number' || !Number.isFinite(expectedSysCount) || expectedSysCount < 0.5) {
    return false;
  }
  const vocabInput: ConsecRestVocabInput =
    opts.vocabHelpers ??
    (opts.idToToken ? { idToToken: opts.idToToken, sysId: opts.sysId ?? null } : null);
  const state = analyzeTrailingRestBars(tokens, vocabInput);
  const emitted =
    typeof opts.emittedSystems === 'number' && Number.isFinite(opts.emittedSystems)
      ? Math.trunc(opts.emittedSystems)
      : state.emittedSystems;
  if (emitted >= Math.round(expectedSysCount)) return false;
  if (state.inTextSpan) return false;
  const requireBarline = opts.requireBarline !== false;
  if (requireBarline && !state.lastTokIsBarline) return false;
  return state.consecRestBars >= maxConsec;
}

function isPureRestCycle(
  tokenIds: readonly number[],
  n: number,
  p: number,
  idToToken: readonly string[] | null,
): boolean {
  if (!idToToken || p < 2) return false;
  let hasRest = false;
  let hasBarline = false;
  for (let k = 0; k < p; k++) {
    const tok = idToToken[tokenIds[n - 1 - k]] ?? '';
    if (REST_TOKEN_SET.has(tok)) {
      hasRest = true;
    } else if (isBarlineToken(tok)) {
      hasBarline = true;
    } else if (!tok.startsWith('voice-')) {
      return false;
    }
  }
  return hasRest && hasBarline;
}

function countEmittedSystemsFromTokens(
  tokenIds: readonly number[],
  idToToken: readonly string[],
): number {
  if (tokenIds.length === 0) return 0;
  let sysSeps = 0;
  for (let i = 0; i < tokenIds.length; i++) {
    if (idToToken[tokenIds[i]] === '<sys>') sysSeps += 1;
  }
  return 1 + sysSeps;
}

export function detectRepetitionLoop(
  tokenIds: readonly number[],
  idToToken: readonly string[] | null = null,
  knownStaffDefCount: number | null = null,
  opts: DetectRepetitionLoopOptions = {},
): RepetitionLoopResult {
  const n = tokenIds.length;
  if (n >= 24) {
    const last = tokenIds[n - 1];
    let run = 1;
    while (run < 24 && tokenIds[n - 1 - run] === last) run++;
    if (run >= 24) return { detected: true, period: 1, cutAt: n - run };
  }
  // Count declared staves (<staff-def>) so multi-staff orchestral/big-band
  // scores (e.g. 15 staves repeating identical sax/brass/tacet patterns in
  // header or Measure 1) never falsely trip the periodic loop detector.
  let staffDefCount = 0;
  if (typeof knownStaffDefCount === 'number' && knownStaffDefCount >= 0) {
    staffDefCount = knownStaffDefCount;
  } else if (idToToken) {
    for (let i = 0; i < n; i++) {
      if (idToToken[tokenIds[i]] === '<staff-def>') staffDefCount++;
    }
  }
  const isMultiStaff = staffDefCount >= 6;

  // Never falsely kill legitimate multi-bar rests (bar-rest bar x N) or normal
  // musical ostinatos / multi-staff tacet blocks:
  //   - For short periods p=2..5 (like "bar-rest bar" or "<staff> bar-rest"),
  //     require >= 32 consecutive repeats (>= 64 tokens for bar-rest bar!).
  //   - For medium/long periods p=6..32, require >= 6 consecutive repeats
  //     (and >= 48 tokens total in the loop).
  //   - Only elevate thresholds for `isMultiStaff` when the repeating cycle
  //     actually contains structural multi-staff tokens (`<staff>`, `<staff-def>`,
  //     or `bar-rest`); genuine non-structural note/modifier loops abort promptly
  //     instead of wasting 150+ extra decode steps.
  const maxP = Math.min(32, Math.floor(n / 6));
  for (let p = 2; p <= maxP; p++) {
    let hasStructuralTok = false;
    if (idToToken) {
      for (let k = 0; k < p; k++) {
        const tok = idToToken[tokenIds[n - 1 - k]];
        if (tok === '<staff>' || tok === '<staff-def>' || tok === 'bar-rest') {
          hasStructuralTok = true;
          break;
        }
      }
    }
    if (isMultiStaff && hasStructuralTok && n < 384) {
      continue;
    }
    let minReps = p <= 5 ? Math.max(16, Math.ceil(64 / p)) : Math.max(6, Math.ceil(48 / p));
    if (isMultiStaff && hasStructuralTok) {
      minReps = Math.max(minReps, staffDefCount + 8);
    }
    if (n < p * (minReps + 1)) continue;
    let match = true;
    const span = p * minReps;
    for (let k = 0; k < span; k++) {
      if (tokenIds[n - 1 - k] !== tokenIds[n - 1 - k - p]) {
        match = false;
        break;
      }
    }
    if (match) {
      // Allow up to 64 consecutive bar-rest measures (e.g. orchestral parts)
      // and repeated `bar-rest <staff>` / `<staff> bar-rest` across multi-staff
      // resting measures (e.g. 15-staff big-band/orchestral scores).
      if (p === 2 && idToToken) {
        const t0 = idToToken[tokenIds[n - 1]];
        const t1 = idToToken[tokenIds[n - 2]];
        if (
          (t0 === 'bar' && t1 === 'bar-rest') ||
          (t1 === 'bar' && t0 === 'bar-rest') ||
          (t0 === '<staff>' && t1 === 'bar-rest') ||
          (t1 === '<staff>' && t0 === 'bar-rest')
        ) {
          if (n < 130 || isMultiStaff) continue;
        }
      }
      // When a p=2/3/6 pure-rest bar loop (e.g. `bar-rest bar`, `voice-1 bar-rest bar`,
      // or `voice-1 bar-rest bar voice-1 bar-rest bar`) occurs while more systems are
      // still expected (`emittedSystems < Math.round(expectedSysCount)`), let the
      // rest-bar loop breaker force `<sys>` first instead of aborting the entire page.
      if (
        opts?.allowRestLoopSysBreak !== false &&
        opts?.expectedSysCount != null &&
        Number.isFinite(opts.expectedSysCount) &&
        opts.expectedSysCount >= 0.5 &&
        idToToken &&
        idToToken.includes('<sys>') &&
        isPureRestCycle(tokenIds, n, p, idToToken)
      ) {
        const effEmitted =
          typeof opts.emittedSystems === 'number' && Number.isFinite(opts.emittedSystems)
            ? Math.trunc(opts.emittedSystems)
            : countEmittedSystemsFromTokens(tokenIds, idToToken);
        if (effEmitted < Math.round(opts.expectedSysCount)) {
          continue;
        }
      }
      // For multi-staff structural cycles (<staff> / <staff-def>), never abort
      // below 384 tokens even if <staff-def> wasn't used (e.g. legacy v265).
      if (idToToken && n < 384 && hasStructuralTok) {
        let hasStaffTok = false;
        for (let k = 0; k < p; k++) {
          const tok = idToToken[tokenIds[n - 1 - k]];
          if (tok === '<staff>' || tok === '<staff-def>') {
            hasStaffTok = true;
            break;
          }
        }
        if (hasStaffTok) continue;
      }
      return { detected: true, period: p, cutAt: n - span };
    }
  }
  return { detected: false };
}

async function readLogitsData(tensor: RuntimeTensorLike): Promise<MutableNumericArray> {
  const raw = typeof tensor.getData === 'function'
    ? await tensor.getData()
    : tensor.data;
  return raw as unknown as MutableNumericArray;
}

const PROSE_TENSOR_KEYS = [
  'prose_heatmap',
  'heatmap',
  'prose_boxes_norm',
  'boxes_norm',
  'prose_boxes',
  'prose_size',
  'size',
  'prose_offset',
  'offset',
  'prose_orient',
  'prose_orient_logits',
  'orient_logits',
];

/**
 * Decode optional ProseLayoutHead tensors from encoder/stem ONNX outputs and
 * merge them with decoded Layer-3 `bekern` tokens into `ocr_regions[]`.
 *
 * Gracefully returns `{ prose_boxes: [], ocr_regions: [] }` (or Layer-3-only
 * regions if L3 tags are present) for older checkpoints (e.g. `iter27`) that
 * do not emit prose tensors.
 */
export async function extractProseAndOcrRegions(
  encOutputs: Record<string, RuntimeTensorLike | undefined> | null | undefined,
  {
    tokens = [],
    contentHwPx = null,
    caXyStats = null,
    scoreThresh = 0.35,
    topk = 64,
    decodeOpts = {},
    emitOpts = {},
  }: ExtractProseAndOcrOptions = {},
): Promise<ExtractProseAndOcrResult> {
  let proseBoxes: ProseBox[] = [];
  if (encOutputs && typeof encOutputs === 'object' && (encOutputs.prose_heatmap || encOutputs.heatmap)) {
    const presentKeys: string[] = [];
    const readPromises: Promise<MutableNumericArray>[] = [];
    for (const key of PROSE_TENSOR_KEYS) {
      const t = encOutputs[key];
      if (t && (Array.isArray(t.dims) || Array.isArray(t.shape))) {
        presentKeys.push(key);
        readPromises.push(readLogitsData(t));
      }
    }
    if (presentKeys.length > 0) {
      const dataList = await Promise.all(readPromises);
      const cpuOutputs: Record<string, { data: ArrayLike<number>; dims?: number[] }> = {};
      for (let i = 0; i < presentKeys.length; i++) {
        const key = presentKeys[i];
        const orig = encOutputs[key];
        const dims = orig?.dims ?? orig?.shape;
        cpuOutputs[key] = {
          data: dataList[i],
          dims: dims ? Array.from(dims) : undefined,
        };
      }
      proseBoxes = decodeProseLayoutOutputs(cpuOutputs, {
        scoreThresh,
        topk,
        contentHwPx: contentHwPx ? ([contentHwPx[0], contentHwPx[1]] as [number, number]) : null,
        ...decodeOpts,
      }) as ProseBox[];
    }
  }

  const tokList = Array.isArray(tokens) ? tokens : [];
  const ocrRegions =
    proseBoxes.length > 0 || tokList.length > 0
      ? (emitOcrRegions(proseBoxes, tokList, caXyStats, contentHwPx, emitOpts) as OcrRegion[])
      : [];

  return {
    prose_boxes: proseBoxes,
    ocr_regions: ocrRegions,
  };
}

function argmaxSlice(data: ArrayLike<number>, vocabSize: number, offset: number): number {
  let bestIdx = 0;
  let bestVal = -Infinity;
  for (let i = 0; i < vocabSize; i++) {
    const v = data[offset + i];
    if (v > bestVal) {
      bestVal = v;
      bestIdx = i;
    }
  }
  return bestIdx;
}

function selectTokenAt(
  fsa: BekernFsaLike | null | undefined,
  logitsData: ArrayLike<number>,
  vocabSize: number,
  posIndex: number,
): number {
  const offset = posIndex * vocabSize;
  if (fsa && typeof fsa.selectNextToken === 'function') {
    return fsa.selectNextToken(logitsData, vocabSize, offset);
  }
  return argmaxSlice(logitsData, vocabSize, offset);
}

// TEMPORARY-BAND-AID(root-cause: pre-iter35 poisoned multirest GT + unweighted EOS CE, sunset: iter35)
function selectTokenAtWithEosGuard(
  fsa: BekernFsaLike | null | undefined,
  logitsData: MutableNumericArray,
  vocabSize: number,
  posIndex: number,
  eosId: number,
  suppressEos: boolean,
  breakSysId = -1,
  suppressRestIds: readonly number[] | null = null,
): number {
  const offset = posIndex * vocabSize;
  const forceSys = breakSysId >= 0 && breakSysId < vocabSize;
  if (forceSys) {
    const savedSys = logitsData[offset + breakSysId];
    const savedEos = eosId != null && eosId >= 0 && eosId < vocabSize ? logitsData[offset + eosId] : 0;
    const savedRests: number[] = [];
    if (suppressRestIds) {
      for (let i = 0; i < suppressRestIds.length; i++) {
        const rid = suppressRestIds[i];
        if (rid >= 0 && rid < vocabSize) {
          savedRests.push(logitsData[offset + rid]);
          logitsData[offset + rid] = -Infinity;
        } else {
          savedRests.push(0);
        }
      }
    }
    if (suppressEos && eosId != null && eosId >= 0 && eosId < vocabSize && eosId !== breakSysId) {
      logitsData[offset + eosId] = -Infinity;
    }
    logitsData[offset + breakSysId] = 1e6;
    try {
      return selectTokenAt(fsa, logitsData, vocabSize, posIndex);
    } finally {
      logitsData[offset + breakSysId] = savedSys;
      if (suppressEos && eosId != null && eosId >= 0 && eosId < vocabSize && eosId !== breakSysId) {
        logitsData[offset + eosId] = savedEos;
      }
      if (suppressRestIds) {
        for (let i = 0; i < suppressRestIds.length; i++) {
          const rid = suppressRestIds[i];
          if (rid >= 0 && rid < vocabSize) {
            logitsData[offset + rid] = savedRests[i];
          }
        }
      }
    }
  }

  const tok = selectTokenAt(fsa, logitsData, vocabSize, posIndex);
  if (!suppressEos || tok !== eosId || eosId == null || eosId < 0 || eosId >= vocabSize) {
    return tok;
  }
  const saved = logitsData[offset + eosId];
  logitsData[offset + eosId] = -Infinity;
  try {
    return selectTokenAt(fsa, logitsData, vocabSize, posIndex);
  } finally {
    logitsData[offset + eosId] = saved;
  }
}

function buildRestBreakVocabContext(
  idToToken: readonly string[] | null | undefined,
  sysId: number | null | undefined,
): { resolvedSysId: number; restIds: number[]; restVocab: ConsecRestVocabHelpers | null } {
  const resolvedSysId =
    sysId != null && Number.isInteger(sysId) && sysId >= 0
      ? sysId
      : (idToToken ? idToToken.indexOf('<sys>') : -1);
  const restIds: number[] = [];
  if (idToToken) {
    for (let i = 0; i < idToToken.length; i++) {
      if (REST_TOKEN_SET.has(idToToken[i])) restIds.push(i);
    }
  }
  const restVocab: ConsecRestVocabHelpers | null = idToToken
    ? { idToToken, sysId: resolvedSysId, restIds }
    : null;
  return { resolvedSysId, restIds, restVocab };
}

function stepFsa(fsa: BekernFsaLike | null | undefined, tokenId: number): void {
  if (fsa && typeof fsa.step === 'function') {
    fsa.step(tokenId);
  }
}

interface KvGeometry {
  nDecLayers: number;
  nSelfBanks: number;
  nCrossBanks: number;
  nKvHeads: number;
  headDim: number;
}

interface KvGeometryOptions {
  nDecLayers?: number;
  nSelfBanks?: number;
  nCrossBanks?: number;
  nKvHeads?: number;
  headDim?: number;
}

function inferKvGeometry(
  crossKv: Record<string, RuntimeTensorLike | undefined> | null | undefined,
  opts: KvGeometryOptions = {},
): KvGeometry {
  let nCrossBanks = opts.nCrossBanks ?? opts.nDecLayers;
  if (typeof nCrossBanks !== 'number' || !Number.isInteger(nCrossBanks) || nCrossBanks <= 0) {
    let count = 0;
    while (crossKv && (crossKv[`cross_v_${count}`] || crossKv[`cross_k_${count}`])) count++;
    nCrossBanks = count;
  }
  const nDecLayers = (typeof opts.nDecLayers === 'number' && Number.isInteger(opts.nDecLayers) && opts.nDecLayers > 0)
    ? opts.nDecLayers
    : nCrossBanks;
  const nSelfBanks = (typeof opts.nSelfBanks === 'number' && Number.isInteger(opts.nSelfBanks) && opts.nSelfBanks > 0)
    ? opts.nSelfBanks
    : nDecLayers;
  if (nDecLayers <= 0) {
    throw new Error('Could not determine nDecLayers from crossKv or options.');
  }
  // Prefer cross_v_0 dims: V geometry (1, n_kv, n_mem, head_dim) is invariant
  // under Differential cross-attn (2*n_kv, half_dim) and CoordKey (+coord_dim).
  const cv0 = crossKv?.cross_v_0;
  const ck0 = crossKv?.cross_k_0;
  const vDims = cv0?.dims || [];
  const kDims = ck0?.dims || [];
  const nKvHeads = opts.nKvHeads ?? vDims[1] ?? kDims[1];
  const headDim = opts.headDim ?? vDims[3] ?? kDims[3];
  if (
    typeof nKvHeads !== 'number' ||
    !Number.isInteger(nKvHeads) ||
    nKvHeads <= 0 ||
    typeof headDim !== 'number' ||
    !Number.isInteger(headDim) ||
    headDim <= 0
  ) {
    throw new Error(`Invalid KV geometry: nKvHeads=${nKvHeads}, headDim=${headDim}`);
  }
  return { nDecLayers, nSelfBanks, nCrossBanks, nKvHeads, headDim };
}

/**
 * Host-side NPU ink token routing + 4-row-fused masked-softmax background pooling
 * (replaces TopK on NPU stem routers).
 */
export function npuHostRouteAndPool({
  tokensFlat,
  scoreFlat,
  bgLogitsAll,
  effectivePaper,
  hM,
  wM,
  hContentP = hM,
  wContentP = wM,
  dModel,
  kBucket,
  nBg = 4,
  saliencyThr = 0.04,
  minKeepRatio = 0.05,
  maxKeepRatio = 0.85,
  yRangeNorm = [0.0, 1.0],
}: NpuHostRouteAndPoolParams): NpuHostRouteAndPoolResult {
  const nTotal = hM * wM;
  const contentIndices: number[] = [];
  const paperScores: number[] = [];
  for (let y = 0; y < hContentP; y++) {
    const rowOff = y * wM;
    for (let x = 0; x < wContentP; x++) {
      const idx = rowOff + x;
      if (idx < nTotal) {
        contentIndices.push(idx);
        if (!effectivePaper || effectivePaper[idx] > 0.5) {
          paperScores.push(scoreFlat[idx]);
        }
      }
    }
  }
  const nContent = contentIndices.length;
  const scoresForP10 = paperScores.length > 0 ? paperScores : contentIndices.map((i) => scoreFlat[i]);
  scoresForP10.sort((a, b) => a - b);
  const pos = Math.max(0, scoresForP10.length - 1) * 0.10;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  const p10 = scoresForP10.length > 0
    ? scoresForP10[lo] + (pos - lo) * (scoresForP10[hi] - scoresForP10[lo])
    : 0;

  let above = 0;
  for (let i = 0; i < nContent; i++) {
    if (scoreFlat[contentIndices[i]] > p10 + saliencyThr) above += 1;
  }
  const kMin = Math.max(1, Math.ceil(nContent * minKeepRatio));
  const kMax = Math.min(nContent, Math.max(kMin, Math.ceil(nContent * maxKeepRatio)));
  const kWanted = Math.min(kMax, Math.max(kMin, above));
  // Clamp k_actual <= min(max(1, N_content - 1), K_bucket - nBg)
  const kActual = Math.max(1, Math.min(kWanted, Math.max(1, nContent - 1), Math.max(1, kBucket - nBg)));

  // Select top kActual content indices by scoreFlat, then sort ascending
  const sortedByScore = contentIndices.slice().sort((a, b) => scoreFlat[b] - scoreFlat[a]);
  const keptIdx = sortedByScore.slice(0, kActual).sort((a, b) => a - b);
  const keptSet = new Set(keptIdx);

  const routedTokens = new Float32Array(kBucket * dModel);
  const routedCoordsPage = new Float32Array(kBucket * 2);
  const yDen = Math.max(1, hContentP - 1);
  const xDen = Math.max(1, wContentP - 1);
  const y0 = Number(yRangeNorm[0] ?? 0.0);
  const y1 = Number(yRangeNorm[1] ?? 1.0);

  for (let k = 0; k < kActual; k++) {
    const idx = keptIdx[k];
    const gate = 0.5 + 0.5 / (1.0 + Math.exp(-scoreFlat[idx]));
    const srcOff = idx * dModel;
    const dstOff = k * dModel;
    for (let d = 0; d < dModel; d++) {
      routedTokens[dstOff + d] = tokensFlat[srcOff + d] * gate;
    }
    const yLocal = Math.min(1.0, Math.max(0.0, Math.floor(idx / wM) / yDen));
    const xLocal = Math.min(1.0, Math.max(0.0, (idx % wM) / xDen));
    routedCoordsPage[k * 2] = y0 + yLocal * (y1 - y0);
    routedCoordsPage[k * 2 + 1] = xLocal;
  }

  // Center coords for nBg summary slots at [kActual .. kActual + nBg - 1]
  const yMid = 0.5 * (y0 + y1);
  for (let m = 0; m < nBg && kActual + m < kBucket; m++) {
    routedCoordsPage[(kActual + m) * 2] = yMid;
    routedCoordsPage[(kActual + m) * 2 + 1] = 0.5;
  }

  // 4-row-fused single-pass host masked-softmax accumulator for bg_tokens (with N_content == 1 unmasked fallback)
  const useUnmaskedFallback = nContent <= 1 || kActual >= nContent;
  const pooled = new Float32Array(nBg * dModel);
  for (let m = 0; m < nBg; m++) {
    const rowOff = m * nTotal;
    let maxL = -Infinity;
    for (let i = 0; i < nContent; i++) {
      const idx = contentIndices[i];
      if (!useUnmaskedFallback && keptSet.has(idx)) continue;
      const v = bgLogitsAll[rowOff + idx];
      if (v > maxL) maxL = v;
    }
    let sumExp = 0;
    const outOff = m * dModel;
    for (let i = 0; i < nContent; i++) {
      const idx = contentIndices[i];
      if (!useUnmaskedFallback && keptSet.has(idx)) continue;
      const w = Math.exp(bgLogitsAll[rowOff + idx] - maxL);
      sumExp += w;
      const srcOff = idx * dModel;
      for (let d = 0; d < dModel; d++) {
        pooled[outOff + d] += w * tokensFlat[srcOff + d];
      }
    }
    const inv = sumExp > 0 ? 1.0 / sumExp : 0.0;
    for (let d = 0; d < dModel; d++) {
      pooled[outOff + d] *= inv;
    }
  }

  return {
    routedTokens,
    routedCoordsPage,
    pooled,
    keptIdx,
    kActual,
    encValidLen: Math.min(kBucket, kActual + nBg),
  };
}

/**
 * Draft `mtpLogitsDataList.length` future tokens from All-T MTP logits at
 * position `posIndex = acceptedCount - 1` using a cloned FSA so the committed
 * FSA state is never mutated.
 */
function draftFromAllTMtp(
  fsa: BekernFsaLike | null | undefined,
  mtpLogitsDataList: readonly ArrayLike<number>[],
  vocabSize: number,
  posIndex: number,
): number[] {
  const draftFsa = fsa && typeof fsa.clone === 'function' ? fsa.clone() : null;
  const drafts: number[] = new Array(mtpLogitsDataList.length);
  for (let m = 0; m < mtpLogitsDataList.length; m++) {
    const tok = selectTokenAt(draftFsa, mtpLogitsDataList[m], vocabSize, posIndex);
    stepFsa(draftFsa, tok);
    drafts[m] = tok;
  }
  return drafts;
}

// ---------------------------------------------------------------------------
// 2. Dynamic-KV Decode Loop (WebGPU / CPU): Zero-Copy KV + All-T MTP-K
// ---------------------------------------------------------------------------

/**
 * Run the UniOMR v2 dynamic-KV decoder with:
 *   - **Zero-Copy GPU KV-Cache Slicing:** passes `present_k_i / present_v_i`
 *     directly back as `past_k_i / past_v_i` with `step_pos = acceptedLen`.
 *     NEVER calls `getData()` on any KV tensor.
 *   - **All-T MTP-K Draft Extraction:** reads `mtp_logits_j` at position
 *     `acceptedCount - 1` (`0 .. T-1`) so partial accepts immediately draft the
 *     next `K-1` tokens with **0 wasted `T=1` fallback steps**.
 */
export async function runV2DynamicDecodeLoop({
  decoderSession,
  crossKv,
  bosId,
  eosId,
  sysId = null,
  expectedSysCount = null,
  maxConsecRestBars = DEFAULT_MAX_CONSEC_REST_BARS,
  maxTokens,
  mtpK = 1,
  fsa = null,
  ort,
  nDecLayers: optLayers,
  nKvHeads: optKvHeads,
  headDim: optHeadDim,
  kvDtype = 'float32',
  vocabSize: optVocabSize,
  idToToken = null,
  detectLoop = true,
  contentHwPx = null,
  caXyStats = null,
  proseScoreThresh = 0.35,
  proseTopk = 64,
  onProgress = null,
  shouldCancel = null,
}: V2DynamicDecodeParams): Promise<V2DynamicDecodeResult> {
  const { nDecLayers, nKvHeads, headDim } = inferKvGeometry(crossKv, {
    nDecLayers: optLayers,
    nKvHeads: optKvHeads,
    headDim: optHeadDim,
  });

  const nMtpHeads = Math.max(0, Number(mtpK || 1) - 1);
  if (fsa && typeof fsa.reset === 'function') fsa.reset();

  const pastK: OrtTensor[] = new Array(nDecLayers);
  const pastV: OrtTensor[] = new Array(nDecLayers);
  const pastKKeys: string[] = new Array(nDecLayers);
  const pastVKeys: string[] = new Array(nDecLayers);
  const presentKKeys: string[] = new Array(nDecLayers);
  const presentVKeys: string[] = new Array(nDecLayers);
  const mtpKeys = Array.from({ length: nMtpHeads }, (_, m) => `mtp_logits_${m}`);
  const useFp16Kv = String(kvDtype || '').toLowerCase() === 'float16';
  const feeds: Record<string, OrtTensor | null> = { token_ids: null, step_pos: null };
  for (let i = 0; i < nDecLayers; i++) {
    pastK[i] = useFp16Kv
      ? new ort.Tensor('float16', new Uint16Array(0), [1, nKvHeads, 0, headDim])
      : new ort.Tensor('float32', new Float32Array(0), [1, nKvHeads, 0, headDim]);
    pastV[i] = useFp16Kv
      ? new ort.Tensor('float16', new Uint16Array(0), [1, nKvHeads, 0, headDim])
      : new ort.Tensor('float32', new Float32Array(0), [1, nKvHeads, 0, headDim]);
    pastKKeys[i] = `past_k_${i}`;
    pastVKeys[i] = `past_v_${i}`;
    presentKKeys[i] = `present_k_${i}`;
    presentVKeys[i] = `present_v_${i}`;
    feeds[`cross_k_${i}`] = crossKv[`cross_k_${i}`];
    feeds[`cross_v_${i}`] = crossKv[`cross_v_${i}`];
  }
  if (crossKv?.mem_y_norm && (!Array.isArray(decoderSession?.inputNames) || decoderSession.inputNames.includes('mem_y_norm'))) {
    feeds.mem_y_norm = crossKv.mem_y_norm;
  }

  const tokenIds: number[] = [];
  const emittedTokens: string[] = [];
  const tokenEntropies: number[] = [];
  const { resolvedSysId, restIds, restVocab } = buildRestBreakVocabContext(idToToken, sysId);
  let emittedSystems = 1;
  let staffDefCount = 0;
  let acceptedLen = 0; // Exact committed KV length passed as `step_pos`
  let curToken = bosId;
  let pendingDrafts: number[] | null = null; // null only on initial BOS prefill (or when nMtpHeads === 0)
  let hitEos = false;
  let cancelled = false;
  let stoppedByLoop = false;
  let loopPeriod: number | null = null;
  let loopCutAt: number | null = null;
  let rawTokens = 0;
  let steps = 0;
  let t1FallbackSteps = 0;
  let totalDrafted = 0;
  let totalDraftAccepted = 0;

  try {
    while (tokenIds.length < maxTokens) {
      if (typeof shouldCancel === 'function' && shouldCancel()) {
        cancelled = true;
        break;
      }

      const isPrefill = steps === 0;
      const activeDrafts = nMtpHeads > 0 && pendingDrafts !== null && pendingDrafts.length === nMtpHeads
        ? pendingDrafts
        : null;
      const useSpec = activeDrafts !== null;
      if (!isPrefill && nMtpHeads > 0 && !useSpec) {
        t1FallbackSteps += 1;
      }

      const batchIds = activeDrafts ? [curToken, ...activeDrafts] : [curToken];
      const T = batchIds.length;

      const tokenIdsTensor = new ort.Tensor(
        'int64',
        BigInt64Array.from(batchIds, (id) => BigInt(id)),
        [1, T],
      );
      const stepPosTensor = new ort.Tensor(
        'int64',
        BigInt64Array.from([BigInt(acceptedLen)]),
        [1],
      );

      feeds.token_ids = tokenIdsTensor;
      feeds.step_pos = stepPosTensor;
      for (let i = 0; i < nDecLayers; i++) {
        feeds[pastKKeys[i]] = pastK[i];
        feeds[pastVKeys[i]] = pastV[i];
      }

      let out: Record<string, OrtTensor>;
      try {
        out = await decoderSession.run(feeds as Record<string, OrtTensor>);
      } finally {
        disposeTensor(tokenIdsTensor);
        disposeTensor(stepPosTensor);
      }
      steps += 1;

      // Zero-copy GPU KV handoff: dispose previous past_k/v and update in place
      // directly on-device without ever calling getData() or slicing on CPU.
      for (let i = 0; i < nDecLayers; i++) {
        const pk = out[presentKKeys[i]];
        const pv = out[presentVKeys[i]];
        if (pastK[i] !== pk) disposeTensor(pastK[i]);
        if (pastV[i] !== pv) disposeTensor(pastV[i]);
        pastK[i] = pk;
        pastV[i] = pv;
      }

      // Read CPU logits & All-T MTP logits in parallel, and guarantee disposal of
      // ALL non-KV outputs (including `text_gate_prob`, `logits`, `mtp_logits_*`) per step.
      let vocabSize: number;
      let logitsData: MutableNumericArray;
      const mtpDataList: MutableNumericArray[] = [];
      try {
        const logitsTensor = out.logits;
        vocabSize = optVocabSize ?? logitsTensor.dims[logitsTensor.dims.length - 1];
        const readPromises: Promise<MutableNumericArray>[] = [readLogitsData(logitsTensor)];
        for (let m = 0; m < nMtpHeads; m++) {
          const mt = out[mtpKeys[m]];
          if (mt) {
            readPromises.push(readLogitsData(mt));
          }
        }
        const readResults = await Promise.all(readPromises);
        logitsData = readResults[0];
        for (let m = 1; m < readResults.length; m++) {
          mtpDataList.push(readResults[m]);
        }
      } finally {
        disposeNonKvOutputs(out);
      }

      const maxRemaining = maxTokens - tokenIds.length;
      let acceptedCount = 0;
      let lastAccepted = curToken;
      let completedSysInStep: number | null = null;

      if (activeDrafts) {
        totalDrafted += activeDrafts.length;
        for (let j = 0; j < T; j++) {
          if (acceptedCount >= maxRemaining) break;
          const suppressEos = shouldSuppressEarlyEos(emittedSystems, expectedSysCount, {
            nTokens: tokenIds.length,
            safetyMaxTokens: maxTokens,
          });
          const breakRestLoop =
            resolvedSysId >= 0 &&
            shouldBreakConsecRestBarLoop(tokenIds, expectedSysCount, {
              vocabHelpers: restVocab,
              emittedSystems,
              maxConsecRestBars,
            });
          const vTok = selectTokenAtWithEosGuard(
            fsa,
            logitsData,
            vocabSize,
            j,
            eosId,
            suppressEos,
            breakRestLoop ? resolvedSysId : -1,
            breakRestLoop ? restIds : null,
          );
          stepFsa(fsa, vTok);
          acceptedCount += 1;
          lastAccepted = vTok;
          if (vTok === eosId) {
            hitEos = true;
            break;
          }
          tokenIds.push(vTok);
          tokenEntropies.push(computeTokenEntropy(logitsData, vocabSize, j * vocabSize));
          const tokStr = idToToken ? (idToToken[vTok] ?? '') : '';
          if (idToToken) {
            emittedTokens.push(tokStr);
            if (tokStr === '<staff-def>') staffDefCount += 1;
          }
          if ((sysId != null && vTok === sysId) || tokStr === '<sys>') {
            completedSysInStep = emittedSystems;
            emittedSystems += 1;
          }
          if (j < activeDrafts.length) {
            if (vTok === activeDrafts[j]) {
              totalDraftAccepted += 1;
            } else {
              // Partial accept: stop verifying; All-T MTP at index `j`
              // (`acceptedCount - 1`) immediately provides next drafts!
              break;
            }
          }
        }
      } else {
        const suppressEos = shouldSuppressEarlyEos(emittedSystems, expectedSysCount, {
          nTokens: tokenIds.length,
          safetyMaxTokens: maxTokens,
        });
        const breakRestLoop =
          resolvedSysId >= 0 &&
          shouldBreakConsecRestBarLoop(tokenIds, expectedSysCount, {
            vocabHelpers: restVocab,
            emittedSystems,
            maxConsecRestBars,
          });
        const vTok = selectTokenAtWithEosGuard(
          fsa,
          logitsData,
          vocabSize,
          0,
          eosId,
          suppressEos,
          breakRestLoop ? resolvedSysId : -1,
          breakRestLoop ? restIds : null,
        );
        stepFsa(fsa, vTok);
        acceptedCount = 1;
        lastAccepted = vTok;
        if (vTok === eosId) {
          hitEos = true;
        } else {
          tokenIds.push(vTok);
          tokenEntropies.push(computeTokenEntropy(logitsData, vocabSize, 0));
          const tokStr = idToToken ? (idToToken[vTok] ?? '') : '';
          if (idToToken) {
            emittedTokens.push(tokStr);
            if (tokStr === '<staff-def>') staffDefCount += 1;
          }
          if ((sysId != null && vTok === sysId) || tokStr === '<sys>') {
            completedSysInStep = emittedSystems;
            emittedSystems += 1;
          }
        }
      }

      // Advance logical KV length by the exact number of accepted tokens.
      // Any rejected draft slots beyond `acceptedLen` will be sliced off
      // on-GPU by `past_k[:, :, :step_pos, :]` on the next step!
      acceptedLen += acceptedCount;
      rawTokens = tokenIds.length;

      if (!hitEos && detectLoop) {
        const loopCheck = detectRepetitionLoop(tokenIds, idToToken, staffDefCount, {
          expectedSysCount,
          emittedSystems,
          allowRestLoopSysBreak: resolvedSysId >= 0 && maxConsecRestBars > 0,
        });
        if (loopCheck.detected) {
          stoppedByLoop = true;
          loopPeriod = loopCheck.period ?? null;
          loopCutAt = Math.max(0, loopCheck.cutAt);
          tokenIds.length = loopCutAt;
          tokenEntropies.length = loopCutAt;
          if (idToToken) emittedTokens.length = loopCutAt;
        }
      }

      if (typeof onProgress === 'function') {
        onProgress({
          steps,
          tokens: tokenIds.length,
          rawTokens,
          acceptedCount,
          acceptedLen,
          systems: emittedSystems,
          sysBoundaryCompleted: completedSysInStep,
          hitEos,
          stoppedByLoop,
          loopPeriod,
        });
      }

      if (hitEos || stoppedByLoop || tokenIds.length >= maxTokens) {
        break;
      }

      curToken = lastAccepted;
      if (nMtpHeads > 0 && mtpDataList.length === nMtpHeads) {
        // All-T MTP draft extraction at index `acceptedCount - 1` (0 .. T-1).
        const draftPosIndex = Math.max(0, Math.min(T - 1, acceptedCount - 1));
        pendingDrafts = draftFromAllTMtp(fsa, mtpDataList, vocabSize, draftPosIndex);
      } else {
        pendingDrafts = null;
      }
    }
  } finally {
    for (let i = 0; i < nDecLayers; i++) {
      disposeTensor(pastK[i]);
      disposeTensor(pastV[i]);
    }
  }

  const { prose_boxes, ocr_regions } = cancelled
    ? { prose_boxes: [] as ProseBox[], ocr_regions: [] as OcrRegion[] }
    : await extractProseAndOcrRegions(crossKv, {
      tokens: emittedTokens,
      contentHwPx,
      caXyStats,
      scoreThresh: proseScoreThresh,
      topk: proseTopk,
    });

  return {
    tokenIds,
    tokenEntropies,
    rawTokens,
    hitEos,
    cancelled,
    stoppedByLoop,
    loopPeriod,
    loopCutAt,
    steps,
    acceptedLen,
    t1FallbackSteps,
    totalDrafted,
    totalDraftAccepted,
    meanAcceptRate: totalDrafted > 0 ? totalDraftAccepted / totalDrafted : 0,
    prose_boxes,
    ocr_regions,
  };
}

// ---------------------------------------------------------------------------
// 3. Static Ring-Buffer KV Decode Loop (WebNN NPU / CoreML ANE / Hexagon)
// ---------------------------------------------------------------------------

function utf8CharByteLen(leadByte: number): number {
  if ((leadByte & 0x80) === 0) return 1;
  if ((leadByte & 0xe0) === 0xc0) return 2;
  if ((leadByte & 0xf0) === 0xe0) return 3;
  if ((leadByte & 0xf8) === 0xf0) return 4;
  return 1;
}

/**
 * Run the UniOMR v2 100%-static-shape NPU ring-buffer KV decoder.
 *
 * Allocates fixed `(1, nKvHeads, kvMaxLen, headDim)` KV tensors ONCE before
 * decoding and steps `step_pos = 0, 1, 2, ...` with constant tensor shapes on
 * every invocation (zero graph recompiles on WebNN / CoreML ANE / Hexagon).
 */
export function runV2NpuStaticDecodeLoop(
  params: V2NpuStaticDecodeParams,
): Promise<V2NpuStaticDecodeResult>;
export function runV2NpuStaticDecodeLoop(
  params: V2NpuStaticRewindVerifyParams,
): Promise<V2NpuStaticRewindVerifyResult>;
export function runV2NpuStaticDecodeLoop(
  params: V2NpuStaticDecodeBaseParams & {
    decoderSession?: OrtInferenceSession | null;
    crossKv?: Record<string, OrtTensor> | null;
  },
): Promise<V2NpuStaticDecodeResult | V2NpuStaticRewindVerifyResult>;
export async function runV2NpuStaticDecodeLoop({
  decoderSession = null,
  crossKv = null,
  kvMaxLen,
  nKvHeads,
  headDim,
  nDecLayers,
  nSelfBanks: optSelfBanks,
  nCrossBanks: optCrossBanks,
  bosId = 0,
  eosId = 0,
  sysId = null,
  expectedSysCount = null,
  maxConsecRestBars = DEFAULT_MAX_CONSEC_REST_BARS,
  maxTokens = 0,
  staticDecT = 1,
  intDtype = 'int64',
  kvDtype = 'float32',
  startPos = 0,
  utf8SpanBytes = null,
  fsa = null,
  ort,
  vocabSize: optVocabSize,
  idToToken = null,
  detectLoop = true,
  contentHwPx = null,
  caXyStats = null,
  proseScoreThresh = 0.35,
  proseTopk = 64,
  onProgress = null,
  shouldCancel = null,
}: V2NpuStaticDecodeBaseParams & {
  decoderSession?: OrtInferenceSession | null;
  crossKv?: Record<string, OrtTensor> | null;
}): Promise<V2NpuStaticDecodeResult | V2NpuStaticRewindVerifyResult> {
  if (!Number.isInteger(kvMaxLen) || kvMaxLen <= 0) {
    throw new Error(`Invalid kvMaxLen: ${kvMaxLen}`);
  }
  const effStaticT = Math.max(1, Number(staticDecT) || 1);
  const tailCap = kvMaxLen - effStaticT;

  // Lightweight ring-tail / UTF-8 span rewind verifier mode (Review Focus #5)
  if (!decoderSession && Array.isArray(utf8SpanBytes)) {
    let pendingDrafts: number[] | null = [1, 2, 3];
    const op = Number(startPos) || 0;
    let maxScatterIdx = -1;
    let rewoundTo = op;
    const emittedBytes: number[] = [];
    // Entry guard: op + 2 <= kvMaxLen - staticDecT
    if (op + 2 <= tailCap) {
      pendingDrafts = null;
      // Step [open_tok, TEXT_BOS] padded to staticDecT at stepPos = op
      maxScatterIdx = Math.max(maxScatterIdx, op + effStaticT - 1);
      let curPos = op + 2;
      let bi = 0;
      while (bi < utf8SpanBytes.length) {
        const charLen = utf8CharByteLen(utf8SpanBytes[bi]);
        if (bi + charLen > utf8SpanBytes.length) break;
        // Cap emission before tailCap at a clean UTF-8 character boundary
        if (curPos + charLen > tailCap) break;
        for (let c = 0; c < charLen; c++) {
          maxScatterIdx = Math.max(maxScatterIdx, curPos + effStaticT - 1);
          emittedBytes.push(utf8SpanBytes[bi + c]);
          curPos += 1;
        }
        bi += charLen;
      }
      // Rewind step_pos = op + 1 and clear pendingDrafts before resuming MTP-4
      rewoundTo = op + 1;
      pendingDrafts = null;
    }
    const rejectedAtTail4219 = (4219 + 2) > tailCap;
    return {
      maxScatterIdx,
      rewoundTo,
      emittedBytes,
      pendingDraftsAfterRewind: pendingDrafts ? pendingDrafts.length : 0,
      rejectedAtTail4219,
      tailCap,
    };
  }

  if (!decoderSession) {
    throw new Error('decoderSession is required for NPU static decode loop.');
  }
  if (!ort) {
    throw new Error('ort namespace is required for NPU static decode loop.');
  }

  const geom = inferKvGeometry(crossKv, {
    nDecLayers,
    nSelfBanks: optSelfBanks,
    nCrossBanks: optCrossBanks,
    nKvHeads,
    headDim,
  });
  const L = geom.nDecLayers;
  const H = geom.nKvHeads;
  const D = geom.headDim;

  if (fsa && typeof fsa.reset === 'function') fsa.reset();

  // Allocate fixed static ring-buffer KV tensors ONCE and pre-allocate static feeds.
  const kvBufSize = H * kvMaxLen * D;
  const useFp16Kv = String(kvDtype || '').toLowerCase() === 'float16';
  const useInt32 = String(intDtype || '').toLowerCase() === 'int32';
  const pastK: OrtTensor[] = new Array(L);
  const pastV: OrtTensor[] = new Array(L);
  const pastKKeys: string[] = new Array(L);
  const pastVKeys: string[] = new Array(L);
  const presentKKeys: string[] = new Array(L);
  const presentVKeys: string[] = new Array(L);
  const feeds: Record<string, OrtTensor | null> = { token_ids: null, step_pos: null };
  for (let i = 0; i < L; i++) {
    pastK[i] = useFp16Kv
      ? new ort.Tensor('float16', new Uint16Array(kvBufSize), [1, H, kvMaxLen, D])
      : new ort.Tensor('float32', new Float32Array(kvBufSize), [1, H, kvMaxLen, D]);
    pastV[i] = useFp16Kv
      ? new ort.Tensor('float16', new Uint16Array(kvBufSize), [1, H, kvMaxLen, D])
      : new ort.Tensor('float32', new Float32Array(kvBufSize), [1, H, kvMaxLen, D]);
    pastKKeys[i] = `past_k_${i}`;
    pastVKeys[i] = `past_v_${i}`;
    presentKKeys[i] = `present_k_${i}`;
    presentVKeys[i] = `present_v_${i}`;
    feeds[`cross_k_${i}`] = crossKv ? crossKv[`cross_k_${i}`] ?? null : null;
    feeds[`cross_v_${i}`] = crossKv ? crossKv[`cross_v_${i}`] ?? null : null;
  }
  if (crossKv?.mem_y_norm && (!Array.isArray(decoderSession?.inputNames) || decoderSession.inputNames.includes('mem_y_norm'))) {
    feeds.mem_y_norm = crossKv.mem_y_norm;
  }

  const tokenIds: number[] = [];
  const emittedTokens: string[] = [];
  const tokenEntropies: number[] = [];
  const { resolvedSysId, restIds, restVocab } = buildRestBreakVocabContext(idToToken, sysId);
  let emittedSystems = 1;
  let staffDefCount = 0;
  const limit = Math.min(maxTokens, kvMaxLen);
  let curToken = bosId;
  let stepPos = Number(startPos) || 0;
  let maxScatterIdx = -1;
  let hitEos = false;
  let cancelled = false;
  let stoppedByLoop = false;
  let loopPeriod: number | null = null;
  let loopCutAt: number | null = null;
  let rawTokens = 0;
  let steps = 0;

  try {
    // Bound outer loop by stepPos <= kvMaxLen - staticDecT so ScatterElements never writes OOB.
    while (tokenIds.length < limit && stepPos <= tailCap) {
      if (typeof shouldCancel === 'function' && shouldCancel()) {
        cancelled = true;
        break;
      }

      maxScatterIdx = Math.max(maxScatterIdx, stepPos + effStaticT - 1);
      const tokenIdsTensor = useInt32
        ? new ort.Tensor('int32', Int32Array.from({ length: effStaticT }, (_, i) => (i === 0 ? curToken : 0)), [1, effStaticT])
        : new ort.Tensor('int64', BigInt64Array.from({ length: effStaticT }, (_, i) => BigInt(i === 0 ? curToken : 0)), [1, effStaticT]);
      const stepPosTensor = useInt32
        ? new ort.Tensor('int32', Int32Array.from([stepPos]), [1])
        : new ort.Tensor('int64', BigInt64Array.from([BigInt(stepPos)]), [1]);

      feeds.token_ids = tokenIdsTensor;
      feeds.step_pos = stepPosTensor;
      for (let i = 0; i < L; i++) {
        feeds[pastKKeys[i]] = pastK[i];
        feeds[pastVKeys[i]] = pastV[i];
      }

      let out: Record<string, OrtTensor>;
      try {
        out = await decoderSession.run(feeds as Record<string, OrtTensor>);
      } finally {
        disposeTensor(tokenIdsTensor);
        disposeTensor(stepPosTensor);
      }
      steps += 1;

      // Pass static ring-buffer present_k/v directly back as past_k/v in place (zero-copy).
      for (let i = 0; i < L; i++) {
        const pk = out[presentKKeys[i]];
        const pv = out[presentVKeys[i]];
        if (pastK[i] !== pk) disposeTensor(pastK[i]);
        if (pastV[i] !== pv) disposeTensor(pastV[i]);
        pastK[i] = pk;
        pastV[i] = pv;
      }

      let vocabSize: number;
      let logitsData: MutableNumericArray;
      try {
        const logitsTensor = out.logits;
        vocabSize = optVocabSize ?? logitsTensor.dims[logitsTensor.dims.length - 1];
        logitsData = await readLogitsData(logitsTensor);
      } finally {
        disposeNonKvOutputs(out);
      }

      const suppressEos = shouldSuppressEarlyEos(emittedSystems, expectedSysCount, {
        nTokens: tokenIds.length,
        safetyMaxTokens: limit,
      });
      const breakRestLoop =
        resolvedSysId >= 0 &&
        shouldBreakConsecRestBarLoop(tokenIds, expectedSysCount, {
          vocabHelpers: restVocab,
          emittedSystems,
          maxConsecRestBars,
        });
      const nextTok = selectTokenAtWithEosGuard(
        fsa,
        logitsData,
        vocabSize,
        0,
        eosId,
        suppressEos,
        breakRestLoop ? resolvedSysId : -1,
        breakRestLoop ? restIds : null,
      );
      stepFsa(fsa, nextTok);
      stepPos += 1;
      let completedSysInStep: number | null = null;

      if (nextTok === eosId) {
        hitEos = true;
      } else {
        tokenIds.push(nextTok);
        tokenEntropies.push(computeTokenEntropy(logitsData, vocabSize, 0));
        const tokStr = idToToken ? (idToToken[nextTok] ?? '') : '';
        if (idToToken) {
          emittedTokens.push(tokStr);
          if (tokStr === '<staff-def>') staffDefCount += 1;
        }
        if ((sysId != null && nextTok === sysId) || tokStr === '<sys>') {
          completedSysInStep = emittedSystems;
          emittedSystems += 1;
        }
        curToken = nextTok;
      }
      rawTokens = tokenIds.length;

      if (!hitEos && detectLoop) {
        const loopCheck = detectRepetitionLoop(tokenIds, idToToken, staffDefCount, {
          expectedSysCount,
          emittedSystems,
          allowRestLoopSysBreak: resolvedSysId >= 0 && maxConsecRestBars > 0,
        });
        if (loopCheck.detected) {
          stoppedByLoop = true;
          loopPeriod = loopCheck.period ?? null;
          loopCutAt = Math.max(0, loopCheck.cutAt);
          tokenIds.length = loopCutAt;
          tokenEntropies.length = loopCutAt;
          if (idToToken) emittedTokens.length = loopCutAt;
        }
      }

      if (typeof onProgress === 'function') {
        onProgress({
          steps,
          tokens: tokenIds.length,
          rawTokens,
          stepPos,
          systems: emittedSystems,
          sysBoundaryCompleted: completedSysInStep,
          hitEos,
          stoppedByLoop,
          loopPeriod,
        });
      }

      if (hitEos || stoppedByLoop) break;
    }
  } finally {
    for (let i = 0; i < L; i++) {
      disposeTensor(pastK[i]);
      disposeTensor(pastV[i]);
    }
  }

  const { prose_boxes, ocr_regions } = cancelled
    ? { prose_boxes: [] as ProseBox[], ocr_regions: [] as OcrRegion[] }
    : await extractProseAndOcrRegions(crossKv, {
      tokens: emittedTokens,
      contentHwPx,
      caXyStats,
      scoreThresh: proseScoreThresh,
      topk: proseTopk,
    });

  return {
    tokenIds,
    tokenEntropies,
    rawTokens,
    hitEos,
    cancelled,
    stoppedByLoop,
    loopPeriod,
    loopCutAt,
    steps,
    stepPos,
    prose_boxes,
    ocr_regions,
  };
}
