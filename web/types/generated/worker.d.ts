/**
 * Dedicated ES module Web Worker for Sheet Music Converter.
 *
 * Offloads ALL heavy compute off the UI thread so animations, progress bars,
 * and Cancel remain 60fps responsive:
 *   - onnxruntime-web (WebGPU / multi-threaded WASM)
 *   - UniOMR encoder + KV-cached autoregressive decoder
 *   - mscz-rs WebAssembly compiler (bekern+ -> .mscz + .musicxml)
 */
import type { OrtExecutionProviderOption, OrtInferenceSession, OrtNamespace, OrtTensor } from './types/ort.js';
import type { GpuAdapterInfoLike, MlNavigatorLike } from './types/webgpu.js';
import type { ManifestTargetEntry, ProseBox, V2Manifest, V2ManifestModelInfo } from './v2_runtime.js';
import type { OcrDetConfig, OcrRecConfig, RunPageOcrOptions } from './ocr_engine.js';
import { npuHostRouteAndPool } from './v2_runtime.js';
import { BarAnchorMonitor, runBarKvRewind, remainingBeatForbiddenIds } from './bar_kv_rewind.js';
import { decodeProseLayoutOutputs, emitOcrRegions, extractCleanOcrCrop } from './ocr_regions.js';
import { splitAndStitchPacketPages } from './packet_splitter.js';
import { planTwoModeBands, slicePrevStateForBand, stitchModeABands, stitchModeBBands } from './band_tiler.js';
export { decodeProseLayoutOutputs, emitOcrRegions, extractCleanOcrCrop, splitAndStitchPacketPages, planTwoModeBands, slicePrevStateForBand, stitchModeABands, stitchModeBBands, npuHostRouteAndPool, };
export type WorkerOrtSession = Pick<OrtInferenceSession, 'run' | 'release'> & {
    readonly inputNames?: readonly string[];
    readonly outputNames?: readonly string[];
};
export interface WorkerGpuLimits {
    maxStorageBufferBindingSize: number;
    maxBufferSize: number;
}
export interface WorkerCapabilities {
    webgpu: boolean;
    shaderF16: boolean;
    adapter?: GpuAdapterInfoLike | null;
    limits?: WorkerGpuLimits | null;
    webnn: boolean;
    wasm: boolean;
}
export type V2ManifestTargetEntry = ManifestTargetEntry;
export interface V2ManifestModelConfig extends V2ManifestModelInfo {
    max_dim?: number;
    max_tokens?: number;
    n_dec_layers?: number;
    n_kv_heads?: number;
    self_kv_heads?: number;
    head_dim?: number;
    n_self_banks?: number;
    n_cross_banks?: number;
    has_text_mode_gate?: boolean;
    text_decoder_file?: string;
    text_decoder?: string;
    bekern_full?: boolean;
}
export interface WorkerV2Manifest extends V2Manifest {
    arch?: string;
    version?: string;
    checkpoint_sha?: string;
    vocab_file?: string;
    text_decoder_file?: string;
    text_decoder?: string;
    model?: V2ManifestModelConfig;
}
export type DecodedProseBox = ProseBox & {
    bbox_norm?: number[];
};
export interface OcrManifestConfig extends RunPageOcrOptions {
    det?: OcrDetConfig & {
        file?: string;
    };
    rec?: OcrRecConfig & {
        file?: string;
        dict_file?: string;
    };
    [key: string]: unknown;
}
export interface RawVocabJson {
    vocab?: string[];
    id_to_token?: string[] | Record<string, string>;
    tokens?: string[];
    pad_id?: number;
    bos_id?: number;
    eos_id?: number;
    sys_id?: number;
    n_heads?: number;
    n_kv_heads?: number;
    self_kv_heads?: number;
    vocab_size?: number;
    bekern_full?: boolean;
    max_dim?: number;
    max_tokens?: number;
    n_dec_layers?: number;
    head_dim?: number;
    [key: string]: unknown;
}
export interface NormalizedVocab {
    idToToken: string[];
    tokenToId: Record<string, number>;
    vocabSize: number;
    bekernFull: boolean;
    padId: number;
    bosId: number;
    eosId: number;
    sysId: number;
    maxDim: number;
    nDecLayers: number;
    nHeads: number;
    nKvHeads: number;
    selfKvHeads: number;
    headDim: number;
}
export type WorkerProseBox = DecodedProseBox;
export interface InitWorkerMessage {
    type?: 'init';
    modelDir?: string;
    modelKey?: string;
    forceBackend?: string;
}
export interface RecognizePageMessage {
    type: 'recognize-page';
    requestId: string | number;
    nchwBuffer: ArrayBufferLike | null;
    width: number;
    height: number;
    nativeRgbaBuffer?: ArrayBufferLike | null;
    nativeWidth?: number;
    nativeHeight?: number;
    pageIndex?: number;
    pageCount?: number;
    prevTailState?: string[] | string | null;
    scaleId?: number;
    enableBrowserOcr?: boolean;
    enableTwoGear?: boolean;
    enableBarRepair?: boolean;
}
export interface CompileMessage {
    type: 'compile';
    requestId: string | number;
    bekern: string;
    title?: string;
    bekernFull?: boolean;
}
export interface CompileMusicXmlMessage {
    type: 'compile-musicxml';
    requestId: string | number;
    musicXml: string;
    title?: string;
}
export interface BekernFsaOptions {
    maxTupletDepth?: number;
}
export declare class BekernFsa {
    vocabSize: number;
    maxTupletDepth: number;
    tokenClass: Uint32Array;
    voiceNum: Uint16Array;
    digitVal: Int8Array;
    digitId: Int32Array;
    banTupIdentity: boolean;
    tupMax: number;
    lutTupDigit: Uint16Array;
    lutTupNormal: Uint16Array[];
    lutStep: Uint16Array;
    lutOct: Uint16Array;
    lutDur: Uint16Array;
    lutDigit: Uint16Array;
    lutNonZeroDigit: Uint16Array;
    lutTimeDenDigit: Uint16Array;
    lutSlash: Uint16Array;
    lutDigitSlash: Uint16Array;
    lutDigitBar: Uint16Array;
    lutBarClose: Uint16Array;
    lutDigit2: Uint16Array;
    lutDigit4: Uint16Array;
    mode: number;
    seg: number;
    segLast: boolean[];
    tupletDepth: number[];
    pendingTuplets: number;
    chordCount: number;
    graceCount: number;
    alterSeen: boolean;
    dotCount: number;
    modOrTieSeen: boolean;
    lastTokenId: number;
    compState: number;
    compDigits: number;
    compVal: number;
    compReturnMode: number;
    dirRun: number;
    lastDirId: number;
    staffCount: number;
    constructor(idToToken: readonly string[], opts?: BekernFsaOptions);
    reset(): void;
    _resetEventGuards(): void;
    clone(): BekernFsa;
    _growSeg(n: number): void;
    _drainTuplets(): void;
    _boundaryMask(placedOverride: boolean | null): number;
    _getNarrowLut(): Uint16Array | null;
    getAllowedMask(): number;
    selectNextToken(logitsData: ArrayLike<number>, vocabSize: number, offset?: number | null): number;
    _stepBoundary(id: number, c: number): void;
    _stepComp(id: number, c: number): void;
    step(id: number): void;
}
export declare class BekernFullSyntaxFsa {
    idToToken: readonly string[];
    vocabSize: number;
    flags: Uint16Array;
    lutDur: Uint16Array;
    lutDurOrUnpitched: Uint16Array;
    lutStep: Uint16Array;
    lutOct: Uint16Array;
    lutTupDigit: Uint16Array;
    lutTupSepOrLegacyN: Uint16Array;
    lutTupSepOrDigitOrLegacyN: Uint16Array;
    lutTupDigit0to4: Uint16Array;
    lutTupDigit0to9: Uint16Array;
    lutTextSpan: Uint16Array;
    lutTextClose: Uint16Array;
    boundaryAllowed: Uint8Array;
    mode: number;
    inTextSpan: boolean;
    activeTextTag: string | null;
    textSpanTokens: number;
    sysNoteCount: number;
    sysLyrToks: string[];
    sysLyrOnsetCount: number;
    sysLyrMaxOnset: number;
    tupFirstTok: string | null;
    tupATok: string | null;
    constructor(idToToken: readonly string[]);
    reset(): void;
    clone(): BekernFullSyntaxFsa;
    /**
     * Parity with `BekernFullGrammarState._sys_lyr_should_force_close()` (`833cf55`):
     * force `</text_span>` inside `<sys_lyr>` if a 2-4 token syllable n-gram repeats >= 3x
     * consecutively (ignoring incrementing `@idx` markers) OR if `@idx` / onset count
     * exceeds `max(40, 2 * sysNoteCount)`.
     */
    _sysLyrShouldForceClose(): boolean;
    _selectFromLut(lut: Uint16Array, logitsData: ArrayLike<number>, n: number, base: number): number;
    selectNextToken(logitsData: ArrayLike<number>, vocabSize: number, offset?: number | null): number;
    step(id: number): void;
}
export declare function sanitizeBekernForMscz(rawText: string | null | undefined, { bekernFull }?: {
    bekernFull?: boolean;
}): string;
export declare function extractPageTailState(bekernStr: string | null | undefined): string[];
/**
 * Carry over omitted Page 2+ headers (time-*, missing key* / clef-*, and
 * Page-1 `<score_meta>...</score_meta>` on `<schema:full>` multi-page uploads)
 * from the previous page's extracted tail state into each system/staff chunk.
 */
export declare function applyCrossPageHeaderCarryover(pageBekern: string | null | undefined, prevTailState: readonly string[] | string | null | undefined): string;
/**
 * Layer-4 `system_strip_fallback` & 1-retry `gated_no_dewarp` trigger decision helper,
 * plus `applyBlankIlmsPenalty` (`Blank-ILMS` logit adjustment on high-confidence tokens).
 */
export declare function shouldTriggerPageRescue({ emittedSystems, expectedSysCount, usedDewarp, }?: {
    emittedSystems?: number;
    expectedSysCount?: number | null;
    usedDewarp?: boolean;
}): {
    retryNoDewarp: boolean;
    escalateStripFallback: boolean;
};
export declare function applyBlankIlmsPenalty<T extends ArrayLike<number> | null | undefined>(imgLogits: T, blankLogits: ArrayLike<number> | null | undefined, { alpha, confThr }?: {
    alpha?: number;
    confThr?: number;
}): T | Float32Array;
export { BarAnchorMonitor, runBarKvRewind, remainingBeatForbiddenIds };
/**
 * Optional 1-shot KV-cache prefix prefill for `<prev_state> ... </prev_state>`.
 * Completely no-op when `prevStateIds` is omitted/empty or `<prev_state>` is
 * not present in `tokenToId` (existing checkpoints work identically).
 */
export declare function prefillPrevStateKv({ ort, decoderSession, encOutputs, pastK, pastV, nLayers, prevStateIds, prevStateTokens, tokenToId, useMtp, }: {
    ort: OrtNamespace;
    decoderSession: WorkerOrtSession;
    encOutputs: Record<string, OrtTensor>;
    pastK: OrtTensor[];
    pastV: OrtTensor[];
    nLayers: number;
    prevStateIds?: readonly number[] | null;
    prevStateTokens?: readonly string[] | null;
    tokenToId: Record<string, number> | null | undefined;
    useMtp?: boolean;
}): Promise<{
    pastK: OrtTensor[];
    pastV: OrtTensor[];
    prefilledLen: number;
}>;
export interface CompileBekernFallbackOptions {
    toMsczAndMusicXml?: ((bekernText: string, title?: string) => {
        msczBytes: Uint8Array;
        musicXml: string;
    }) | null;
    toMscz?: ((bekernText: string, title?: string) => Uint8Array) | null;
    toMusicXml?: ((bekernText: string, title?: string) => string) | null;
    validateSyntax?: ((bekernText: string) => boolean) | null;
    onWarn?: ((msg: string) => void) | null;
    bekernFull?: boolean;
}
export interface CompileBekernFallbackResult {
    msczBytes: Uint8Array;
    musicXml: string;
    bekern: string;
    usedFallback: boolean;
    droppedMeasures: number;
    usedLenient?: boolean;
}
export declare function compileBekernWithFallback(rawBekern: string, title?: string, { toMsczAndMusicXml, toMscz, toMusicXml, validateSyntax, onWarn, bekernFull, }?: CompileBekernFallbackOptions): CompileBekernFallbackResult;
/**
 * Draft K-1 (typically 3) future tokens from MTP head logits using a cloned
 * BekernFsa so the committed FSA state is never mutated.
 */
export declare function draftMtpTokens(fsa: BekernFsa | BekernFullSyntaxFsa, mtpLogitsList: readonly ArrayLike<number>[], vocabSize: number): number[];
/**
 * Verify a speculative MTP-K batch [curTok, d1, ..., d_{K-1}] against the true
 * decoder logits [1, K, vocabSize], advancing `fsa` for every accepted token.
 *
 * Returns:
 *   - acceptedIds: 1..K verified token IDs (including the correction/bonus token)
 *   - acceptedCount: acceptedIds.length (KV cache should be sliced to pastLen + acceptedCount)
 *   - allMatched: true iff all K-1 drafts matched (all K KV entries valid; can reuse mtp_logits)
 *   - hitEos: true iff eosId was produced
 */
export declare function verifyMtpBatch(fsa: BekernFsa | BekernFullSyntaxFsa, batchLogitsData: ArrayLike<number>, vocabSize: number, draftedTokens: readonly number[], eosId: number, maxRemaining?: number): {
    acceptedIds: number[];
    acceptedCount: number;
    allMatched: boolean;
    hitEos: boolean;
};
/**
 * Resolve an optional Layer-3 `text_decoder` ONNX file path from a v2 `manifest.json`
 * (target-level or top-level). Returns `null` when absent (100% zero-overhead no-op).
 */
export declare function resolveManifestTextDecoderFile(v2Manifest: WorkerV2Manifest | V2Manifest | null | undefined, v2Target?: {
    entry?: V2ManifestTargetEntry | null;
} | null): string | null;
export interface HydrateLayer3TextSpansOptions {
    tokens: string[];
    tokenIds?: readonly number[];
    entropies?: number[] | null;
    bosId?: number;
    ort?: OrtNamespace | null;
    decoderSession?: WorkerOrtSession | null;
    getTextDecoderSession?: (() => Promise<WorkerOrtSession | null>) | null;
    encOutputs?: Record<string, OrtTensor>;
    nLayers?: number;
    nKvHeads?: number;
    headDim?: number;
    kvMode?: string;
    staticDecT?: number | null;
    shouldCancel?: (() => boolean) | null;
}
export interface HydrateLayer3TextSpansResult {
    tokens: string[];
    hydratedSpans: number;
    entropies?: number[];
}
/**
 * Lazily hydrate empty Layer-3 text spans (`<part_name>`, `<harm>`, `<dir>`,
 * `<tempo>`, `<reh>`, `<fb>`, `<sys_lyr>`) using `runTextSpanDecodeLoop` when
 * a model's `manifest.json` provides a `text_decoder` ONNX file.
 *
 * 100% zero-overhead no-op when `getTextDecoderSession` is absent or no empty
 * Layer-3 open spans exist in `tokens`.
 */
export declare function hydrateLayer3TextSpans({ tokens, tokenIds, entropies, bosId, ort, decoderSession, getTextDecoderSession, encOutputs, nLayers, nKvHeads, headDim, kvMode, staticDecT, shouldCancel, }: HydrateLayer3TextSpansOptions): Promise<HydrateLayer3TextSpansResult>;
export declare function detectWebNnNpu(nav?: {
    ml?: MlNavigatorLike;
} | null): Promise<boolean>;
export declare function buildOrtExecutionProvider(provider: string | OrtExecutionProviderOption): string | OrtExecutionProviderOption;
export declare function trimToCleanBoundary(tokens: readonly string[]): string[];
export interface FormatOrtErrorContext {
    stage?: string;
    width?: number;
    height?: number;
    nMem?: number;
    step?: number;
    backend?: string;
    numThreads?: number;
    [key: string]: unknown;
}
export declare function formatOrtError(err: unknown, ctx?: FormatOrtErrorContext): string;
