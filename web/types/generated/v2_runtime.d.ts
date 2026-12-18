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
import { shouldEnterTextMode } from './decode_guards.js';
import { decodeProseLayoutOutputs, emitOcrRegions } from './ocr_regions.js';
export { shouldEnterTextMode, decodeProseLayoutOutputs, emitOcrRegions };
export type QuantPrecision = 'fp16_int4' | 'fp16' | 'int4' | 'int8' | 'fp32';
export type PreferredTarget = 'auto' | 'webgpu' | 'webgpu_fp16' | 'cpu_fp16' | 'wasm_fp16' | 'npu' | 'webnn' | 'cpu' | 'wasm' | (string & {});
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
export type RepetitionLoopResult = {
    detected: false;
} | {
    detected: true;
    period: number;
    cutAt: number;
};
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
export declare function assertQuantSupported({ quant_format, is_symmetric, hasShaderF16, }?: AssertQuantSupportedOptions): boolean;
export declare function copyFp16RawBits(arr: ArrayBufferView | ArrayBuffer | ArrayLike<number> | Iterable<number>): Uint16Array;
export declare function selectV2Target(manifest: V2Manifest | null | undefined, capabilities?: RuntimeCapabilities, preferredTarget?: PreferredTarget): V2TargetSelection;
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
export declare function computeAreaBudgetDims(origW: number, origH: number, { maxDim, maxEdge, minLongEdge, upscaleToBudget }?: AreaBudgetOptions): AreaBudgetDims;
/**
 * Compute the maximum safe `maxDim` (area-budget side length, multiple of 16)
 * that keeps encoder self-attention strictly inside WebGPU storage/buffer
 * limits and WDDM/WASM memory headroom.
 */
export declare function computeSafeWebGpuMaxDim({ backend, requestedMaxDim, maxStorageBufferBindingSize, maxBufferSize, manifest, nHeads, anisoPatchMerger, chunkedSdpaQ, maxMemTokens, assumedKeepRatio, attnBytesPerElem, c1, stage1Expand, backboneChannels, stageExpand, actBpe, hardAttnBudgetBytes, minSafeMaxDim, }?: SafeWebGpuMaxDimOptions): SafeWebGpuMaxDimResult;
/**
 * Count consecutive trailing whole-measure pure-rest bars in the current system
 * (matching `DecodeGuardState.consecutive_pure_rest_bars` in `decode_flags.py`).
 * Handles both `bekern` (`bar-rest bar`) and `bekern_full` (`voice-1 bar-rest bar`,
 * `voice-1 bar-rest bar-double`, etc.).
 */
export declare function countConsecTrailingRestBars(tokens: readonly number[], vocabHelpers?: ConsecRestVocabInput): number;
/**
 * Decide whether to break a consecutive trailing pure-rest bar loop into `<sys>`
 * on a barline boundary (ported from `decode_flags.py:should_break_consec_rest_bar_loop`).
 */
export declare function shouldBreakConsecRestBarLoop(tokens: readonly number[], expectedSysCount: number | null | undefined, opts?: ShouldBreakConsecRestBarLoopOptions): boolean;
export declare function detectRepetitionLoop(tokenIds: readonly number[], idToToken?: readonly string[] | null, knownStaffDefCount?: number | null, opts?: DetectRepetitionLoopOptions): RepetitionLoopResult;
/**
 * Decode optional ProseLayoutHead tensors from encoder/stem ONNX outputs and
 * merge them with decoded Layer-3 `bekern` tokens into `ocr_regions[]`.
 *
 * Gracefully returns `{ prose_boxes: [], ocr_regions: [] }` (or Layer-3-only
 * regions if L3 tags are present) for older checkpoints (e.g. `iter27`) that
 * do not emit prose tensors.
 */
export declare function extractProseAndOcrRegions(encOutputs: Record<string, RuntimeTensorLike | undefined> | null | undefined, { tokens, contentHwPx, caXyStats, scoreThresh, topk, decodeOpts, emitOpts, }?: ExtractProseAndOcrOptions): Promise<ExtractProseAndOcrResult>;
/**
 * Host-side NPU ink token routing + 4-row-fused masked-softmax background pooling
 * (replaces TopK on NPU stem routers).
 */
export declare function npuHostRouteAndPool({ tokensFlat, scoreFlat, bgLogitsAll, effectivePaper, hM, wM, hContentP, wContentP, dModel, kBucket, nBg, saliencyThr, minKeepRatio, maxKeepRatio, yRangeNorm, }: NpuHostRouteAndPoolParams): NpuHostRouteAndPoolResult;
/**
 * Run the UniOMR v2 dynamic-KV decoder with:
 *   - **Zero-Copy GPU KV-Cache Slicing:** passes `present_k_i / present_v_i`
 *     directly back as `past_k_i / past_v_i` with `step_pos = acceptedLen`.
 *     NEVER calls `getData()` on any KV tensor.
 *   - **All-T MTP-K Draft Extraction:** reads `mtp_logits_j` at position
 *     `acceptedCount - 1` (`0 .. T-1`) so partial accepts immediately draft the
 *     next `K-1` tokens with **0 wasted `T=1` fallback steps**.
 */
export declare function runV2DynamicDecodeLoop({ decoderSession, crossKv, bosId, eosId, sysId, expectedSysCount, maxConsecRestBars, maxTokens, mtpK, fsa, ort, nDecLayers: optLayers, nKvHeads: optKvHeads, headDim: optHeadDim, kvDtype, vocabSize: optVocabSize, idToToken, detectLoop, contentHwPx, caXyStats, proseScoreThresh, proseTopk, onProgress, shouldCancel, }: V2DynamicDecodeParams): Promise<V2DynamicDecodeResult>;
/**
 * Run the UniOMR v2 100%-static-shape NPU ring-buffer KV decoder.
 *
 * Allocates fixed `(1, nKvHeads, kvMaxLen, headDim)` KV tensors ONCE before
 * decoding and steps `step_pos = 0, 1, 2, ...` with constant tensor shapes on
 * every invocation (zero graph recompiles on WebNN / CoreML ANE / Hexagon).
 */
export declare function runV2NpuStaticDecodeLoop(params: V2NpuStaticDecodeParams): Promise<V2NpuStaticDecodeResult>;
export declare function runV2NpuStaticDecodeLoop(params: V2NpuStaticRewindVerifyParams): Promise<V2NpuStaticRewindVerifyResult>;
export declare function runV2NpuStaticDecodeLoop(params: V2NpuStaticDecodeBaseParams & {
    decoderSession?: OrtInferenceSession | null;
    crossKv?: Record<string, OrtTensor> | null;
}): Promise<V2NpuStaticDecodeResult | V2NpuStaticRewindVerifyResult>;
