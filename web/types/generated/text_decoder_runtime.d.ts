import type { OrtInferenceSession, OrtNamespace, OrtTensor } from './types/ort.js';
export declare const TEXT_BOS_ID = 256;
export declare const TEXT_EOS_ID = 257;
export declare const TEXT_PAD_ID = 258;
export declare const TEXT_VOCAB_SIZE = 259;
export declare const TEXT_SPAN_OPEN_TOKENS: readonly string[];
export declare const TEXT_SPAN_OPEN_SET: Set<string>;
export declare const TEXT_SPAN_CLOSE_TOKEN = "</text_span>";
export declare const DEFAULT_TEXT_SPAN_MAX_LEN = 512;
export declare const SYS_LYR_MAX_LEN = 640;
export interface ResolveTextSpanMaxLenOptions {
    defaultMaxLen?: number;
    sysLyrMaxLen?: number;
}
export interface DetectTextSpanLoopOptions {
    maxOnsetRepeats?: number;
    minNgramWords?: number;
    maxNgramWords?: number;
}
export type TextSpanLoopCheckResult = {
    looped: false;
} | {
    looped: true;
    reason: string;
    trimmedBytes: number[];
};
export interface RunTextSpanDecodeLoopParams {
    ort: OrtNamespace;
    textDecoderSession: OrtInferenceSession;
    openToken?: string;
    pastK: readonly OrtTensor[];
    pastV: readonly OrtTensor[];
    crossK: readonly OrtTensor[];
    crossV: readonly OrtTensor[];
    memYNorm?: OrtTensor | null;
    stepPos: number;
    maxLen?: number | null;
    enableUtf8Mask?: boolean;
    enableLoopGuard?: boolean;
    maxOnsetRepeats?: number;
    dedupOnsetsOnFinalize?: boolean;
    shouldCancel?: (() => boolean) | null;
}
export interface TextSpanDecodeResult {
    openToken: string;
    byteIds: number[];
    rawText: string;
    text: string;
    formatted: string;
    steps: number;
    hitEos: boolean;
    cancelled: boolean;
    stoppedByLoopGuard: boolean;
    loopReason: string | null;
}
export declare function isTextSpanOpenToken(tok: string): boolean;
export declare function resolveTextSpanMaxLen(openToken: string, { defaultMaxLen, sysLyrMaxLen }?: ResolveTextSpanMaxLenOptions): number;
/**
 * Stateful byte-level UTF-8 finite-state machine over token IDs `0..258`.
 *
 * Enforces:
 *   - `TEXT_BOS_ID` (256) and `TEXT_PAD_ID` (258) are NEVER allowed.
 *   - `TEXT_EOS_ID` (257) is allowed ONLY at a complete character boundary
 *     (`remaining === 0`), preventing mid-codepoint truncation.
 *   - At `remaining === 0`, only valid RFC 3629 lead bytes (`0x00..0x7F`,
 *     `0xC2..0xF4`) and `TEXT_EOS_ID` are allowed (rejects `0x80..0xBF`,
 *     overlong `0xC0..0xC1`, and `0xF5..0xFF`).
 *   - Inside a multi-byte sequence (`remaining > 0`), only the exact valid
 *     continuation byte range (`[minNext, maxNext]`) is allowed:
 *       - After `0xE0`: `0xA0..0xBF` (blocks overlong 3-byte)
 *       - After `0xED`: `0x80..0x9F` (blocks UTF-16 surrogates U+D800..U+DFFF)
 *       - After `0xF0`: `0x90..0xBF` (blocks overlong 4-byte)
 *       - After `0xF4`: `0x80..0x8F` (blocks > U+10FFFF)
 *       - Otherwise: `0x80..0xBF`
 */
export declare class Utf8ByteFsm {
    remaining: number;
    minNext: number;
    maxNext: number;
    constructor();
    reset(): void;
    isAtCharBoundary(): boolean;
    isAllowed(tokId: number): boolean;
    /**
     * Return a boolean mask of length `vocabSize` (259) where `mask[i] === 1`
     * iff token `i` is valid at the current UTF-8 byte state.
     */
    allowedMask(vocabSize?: number): Uint8Array;
    /**
     * Greedy argmax over `logits` (Float32Array / ArrayLike) starting at `offset`,
     * restricted strictly to valid UTF-8 continuations / boundaries.
     */
    selectNextToken(logits: ArrayLike<number>, offset?: number, vocabSize?: number): number;
    /** Advance the UTF-8 FSM by one emitted byte/token ID. */
    step(tokId: number): void;
}
/**
 * Strip any non-structural tokens from a `<sys_lyr>` text span, keeping only
 * verse markers (`v=N` / `vN`), onset anchors (`@N`), and syllable-boundary
 * structural tokens (`lyr-beg`, `lyr-mid`, `lyr-end`, `lyr-ext`).
 */
export declare function stripSysLyrText(text: unknown): string;
/**
 * Exact JS mirror of `text_decode_guards.sys_lyr_structural_next_byte_mask`.
 * Constrains `<sys_lyr>` byte-level decoding strictly to `v=N` / `vN`, `@N`,
 * and `lyr-{beg,mid,end,ext}` structural markers — zero lyric text characters
 * can ever be emitted.
 */
export declare class SysLyrStructuralFsm {
    emittedBytes: number[];
    constructor();
    reset(): void;
    isAtCharBoundary(): boolean;
    allowedMask(vocabSize?: number, eosId?: number): Uint8Array;
    isAllowed(tokId: number, vocabSize?: number, eosId?: number): boolean;
    selectNextToken(logits: ArrayLike<number>, offset?: number, vocabSize?: number, eosId?: number): number;
    step(tokId: number): void;
}
/**
 * Decode Layer-3 byte IDs (`0..255`, stopping at `TEXT_EOS_ID`, skipping
 * `TEXT_BOS_ID`/`TEXT_PAD_ID`) into an NFC-normalized UTF-8 string.
 */
export declare function decodeTextSpanBytes(byteIds: ArrayLike<number>): string;
/**
 * Strip hallucinated structural control tokens & blocked characters, collapse
 * whitespace, and enforce NFC (exact mirror of `bekern_full.sanitize_decoded_text_span`).
 */
export declare function sanitizeDecodedTextSpan(text: unknown): string;
/**
 * Deduplicate repeated `(verse, @onset)` anchored entries in a decoded text span.
 *
 * Example:
 *   `"@0 C @4 G @10 Bb @10 Bb @10 Bb"` -> `"@0 C @4 G @10 Bb"`
 *   `"v=1 @0 La @4 Mi v=2 @0 Do @4 Re"` -> unchanged (different verses!)
 *   `"v=1 @0 La @4 Mi @4 Mi"` -> `"v=1 @0 La @4 Mi"`
 */
export declare function dedupOnsetSpanText(text: unknown): string;
/**
 * Check whether the current Layer-3 byte buffer (`outBytes`, starting with
 * `TEXT_BOS_ID`) has entered a degenerate loop:
 *   1. Byte-level cycle: period `p` in `1..8`, `6` reps for `p <= 2`, `4` reps for `p >= 3`.
 *   2. Word-level n-gram repetition:
 *      - `n` in `1..2`: 3 consecutive identical n-grams
 *      - `n` in `3..8`: 2 consecutive identical n-grams
 *   3. `@onset` repetition: same `(verse, @onset)` anchor repeated `>= maxOnsetRepeats`
 *      times (default `2`), trimming the duplicate trailing `@onset` entry.
 *
 * Returns `{ looped: false }` or `{ looped: true, reason, trimmedBytes }`.
 */
export declare function detectTextSpanLoop(outBytes: readonly number[], { maxOnsetRepeats, minNgramWords, maxNgramWords }?: DetectTextSpanLoopOptions): TextSpanLoopCheckResult;
/**
 * Format a decoded Layer-3 text span for splicing into a `bekern-full` stream.
 */
export declare function formatTextSpanForBekern(openToken: string, text: unknown): string;
/**
 * Run the browser-side Layer-3 UTF-8 byte decoder loop using `text_decoder_step.onnx`.
 *
 * Ownership contract:
 *   - Caller's `pastK`, `pastV`, `crossK`, `crossV` are NEVER mutated or disposed.
 *   - All intermediate text-only KV tensors, logits, embeddings, and input tensors
 *     are deterministically disposed before returning (zero WebGPU/WASM leaks).
 */
export declare function runTextSpanDecodeLoop({ ort, textDecoderSession, openToken, pastK, pastV, crossK, crossV, memYNorm, stepPos, maxLen, enableUtf8Mask, enableLoopGuard, maxOnsetRepeats, dedupOnsetsOnFinalize, shouldCancel, }: RunTextSpanDecodeLoopParams): Promise<TextSpanDecodeResult>;
