// Browser-side Layer-3 UTF-8 Byte Text Decoder Runtime for UniOMR v2 (WebUI-P1).
//
// Invokes `text_decoder_step.onnx` inside `<part_name>`, `<harm>`, `<dir>`,
// `<tempo>`, `<reh>`, `<fb>`, and `<sys_lyr>` spans with:
//   1. Exact RFC 3629 UTF-8 continuation-byte masking (`Utf8ByteFsm`) so
//      multi-byte Unicode lyrics/text never emit malformed/truncated UTF-8.
//   2. Anti-loop guards:
//      - Byte-level cyclic pattern breaker (period 1..8, matching PyTorch)
//      - Word-level n-gram repetition breaker (1..2-word x3, 3..8-word x2)
//      - `@onset` dedup loop guard (verse-aware `(verse, @onset)` dedup so
//        multi-verse `<sys_lyr>` preserves `v=1 @0` vs `v=2 @0` while killing
//        repeated `@10 Bb @10 Bb` spam).
//   3. Zero-leak WebGPU/WASM KV-cache ownership (never mutates or disposes the
//      caller's live music-stream `pastK`/`pastV` or encoder `crossK`/`crossV`).
export const TEXT_BOS_ID = 256;
export const TEXT_EOS_ID = 257;
export const TEXT_PAD_ID = 258;
export const TEXT_VOCAB_SIZE = 259;
export const TEXT_SPAN_OPEN_TOKENS = Object.freeze([
    '<sys_lyr>',
    '<harm>',
    '<tempo>',
    '<dir>',
    '<reh>',
    '<fb>',
    '<part_name>',
]);
export const TEXT_SPAN_OPEN_SET = new Set(TEXT_SPAN_OPEN_TOKENS);
export const TEXT_SPAN_CLOSE_TOKEN = '</text_span>';
export const DEFAULT_TEXT_SPAN_MAX_LEN = 512;
export const SYS_LYR_MAX_LEN = 640;
export function isTextSpanOpenToken(tok) {
    return TEXT_SPAN_OPEN_SET.has(tok);
}
export function resolveTextSpanMaxLen(openToken, { defaultMaxLen = DEFAULT_TEXT_SPAN_MAX_LEN, sysLyrMaxLen = SYS_LYR_MAX_LEN } = {}) {
    return openToken === '<sys_lyr>' ? sysLyrMaxLen : defaultMaxLen;
}
// ---------------------------------------------------------------------------
// 1. RFC 3629 Valid-UTF-8 Byte-Level FSM (Continuation Masking)
// ---------------------------------------------------------------------------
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
export class Utf8ByteFsm {
    remaining = 0;
    minNext = 0x00;
    maxNext = 0xff;
    constructor() {
        this.reset();
    }
    reset() {
        this.remaining = 0;
        this.minNext = 0x00;
        this.maxNext = 0xff;
    }
    isAtCharBoundary() {
        return this.remaining === 0;
    }
    isAllowed(tokId) {
        if (tokId === TEXT_BOS_ID || tokId === TEXT_PAD_ID)
            return false;
        if (this.remaining > 0) {
            return tokId >= this.minNext && tokId <= this.maxNext;
        }
        if (tokId === TEXT_EOS_ID)
            return true;
        if ((tokId >= 0x20 && tokId <= 0x7e) || tokId === 0x09 || tokId === 0x0a)
            return true;
        if (tokId >= 0xc2 && tokId <= 0xf4)
            return true;
        return false;
    }
    /**
     * Return a boolean mask of length `vocabSize` (259) where `mask[i] === 1`
     * iff token `i` is valid at the current UTF-8 byte state.
     */
    allowedMask(vocabSize = TEXT_VOCAB_SIZE) {
        const mask = new Uint8Array(vocabSize);
        if (this.remaining > 0) {
            const hi = Math.min(this.maxNext, vocabSize - 1);
            for (let b = this.minNext; b <= hi; b++)
                mask[b] = 1;
            return mask;
        }
        if (0x09 < vocabSize)
            mask[0x09] = 1;
        if (0x0a < vocabSize)
            mask[0x0a] = 1;
        const asciiHi = Math.min(0x7e, vocabSize - 1);
        for (let b = 0x20; b <= asciiHi; b++)
            mask[b] = 1;
        const leadHi = Math.min(0xf4, vocabSize - 1);
        for (let b = 0xc2; b <= leadHi; b++)
            mask[b] = 1;
        if (TEXT_EOS_ID < vocabSize)
            mask[TEXT_EOS_ID] = 1;
        return mask;
    }
    /**
     * Greedy argmax over `logits` (Float32Array / ArrayLike) starting at `offset`,
     * restricted strictly to valid UTF-8 continuations / boundaries.
     */
    selectNextToken(logits, offset = 0, vocabSize = TEXT_VOCAB_SIZE) {
        let bestId = -1;
        let bestScore = -Infinity;
        if (this.remaining > 0) {
            const hi = Math.min(this.maxNext, vocabSize - 1);
            for (let b = this.minNext; b <= hi; b++) {
                const v = logits[offset + b];
                if (v > bestScore) {
                    bestScore = v;
                    bestId = b;
                }
            }
            return bestId >= 0 ? bestId : this.minNext;
        }
        for (const b of [0x09, 0x0a]) {
            if (b < vocabSize) {
                const v = logits[offset + b];
                if (v > bestScore) {
                    bestScore = v;
                    bestId = b;
                }
            }
        }
        const asciiHi = Math.min(0x7e, vocabSize - 1);
        for (let b = 0x20; b <= asciiHi; b++) {
            const v = logits[offset + b];
            if (v > bestScore) {
                bestScore = v;
                bestId = b;
            }
        }
        const leadHi = Math.min(0xf4, vocabSize - 1);
        for (let b = 0xc2; b <= leadHi; b++) {
            const v = logits[offset + b];
            if (v > bestScore) {
                bestScore = v;
                bestId = b;
            }
        }
        if (TEXT_EOS_ID < vocabSize) {
            const v = logits[offset + TEXT_EOS_ID];
            if (v > bestScore) {
                bestScore = v;
                bestId = TEXT_EOS_ID;
            }
        }
        return bestId >= 0 ? bestId : TEXT_EOS_ID;
    }
    /** Advance the UTF-8 FSM by one emitted byte/token ID. */
    step(tokId) {
        if (tokId === TEXT_EOS_ID || tokId === TEXT_BOS_ID || tokId === TEXT_PAD_ID) {
            this.reset();
            return;
        }
        if (this.remaining > 0) {
            this.remaining -= 1;
            this.minNext = 0x80;
            this.maxNext = 0xbf;
            return;
        }
        if (tokId <= 0x7f) {
            this.remaining = 0;
        }
        else if (tokId >= 0xc2 && tokId <= 0xdf) {
            this.remaining = 1;
            this.minNext = 0x80;
            this.maxNext = 0xbf;
        }
        else if (tokId === 0xe0) {
            this.remaining = 2;
            this.minNext = 0xa0;
            this.maxNext = 0xbf;
        }
        else if (tokId === 0xed) {
            this.remaining = 2;
            this.minNext = 0x80;
            this.maxNext = 0x9f;
        }
        else if ((tokId >= 0xe1 && tokId <= 0xec) || (tokId >= 0xee && tokId <= 0xef)) {
            this.remaining = 2;
            this.minNext = 0x80;
            this.maxNext = 0xbf;
        }
        else if (tokId === 0xf0) {
            this.remaining = 3;
            this.minNext = 0x90;
            this.maxNext = 0xbf;
        }
        else if (tokId >= 0xf1 && tokId <= 0xf3) {
            this.remaining = 3;
            this.minNext = 0x80;
            this.maxNext = 0xbf;
        }
        else if (tokId === 0xf4) {
            this.remaining = 3;
            this.minNext = 0x80;
            this.maxNext = 0x8f;
        }
        else {
            // Unmasked fallback: keep state clean.
            this.reset();
        }
    }
}
// ---------------------------------------------------------------------------
// 1b. Lyrics-Free `<sys_lyr>` Structural Byte-Level FSM (exact mirror of
//     `text_decode_guards.sys_lyr_structural_next_byte_mask`)
// ---------------------------------------------------------------------------
const _SYS_LYR_LITERALS_BYTES = [
    [0x6c, 0x79, 0x72, 0x2d, 0x62, 0x65, 0x67], // lyr-beg
    [0x6c, 0x79, 0x72, 0x2d, 0x6d, 0x69, 0x64], // lyr-mid
    [0x6c, 0x79, 0x72, 0x2d, 0x65, 0x6e, 0x64], // lyr-end
    [0x6c, 0x79, 0x72, 0x2d, 0x65, 0x78, 0x74], // lyr-ext
];
const _SYS_LYR_STRUCT_VERSE_RE = /^v=?\d+$/;
const _SYS_LYR_STRUCT_ONSET_RE = /^@\d+$/;
const _SYS_LYR_STRUCT_LITERALS = new Set(['lyr-beg', 'lyr-mid', 'lyr-end', 'lyr-ext']);
function _isAsciiDigit(b) {
    return b >= 0x30 && b <= 0x39;
}
function _sysLyrBytesHasOnsetAnchor(body) {
    let tokStart = 0;
    const n = body.length;
    for (let idx = 0; idx <= n; idx++) {
        if (idx === n || body[idx] === 0x20) {
            const tokLen = idx - tokStart;
            if (tokLen >= 2 && body[tokStart] === 0x40) {
                let allDigits = true;
                for (let j = tokStart + 1; j < idx; j++) {
                    if (!_isAsciiDigit(body[j])) {
                        allDigits = false;
                        break;
                    }
                }
                if (allDigits)
                    return true;
            }
            tokStart = idx + 1;
        }
    }
    return false;
}
/**
 * Strip any non-structural tokens from a `<sys_lyr>` text span, keeping only
 * verse markers (`v=N` / `vN`), onset anchors (`@N`), and syllable-boundary
 * structural tokens (`lyr-beg`, `lyr-mid`, `lyr-end`, `lyr-ext`).
 */
export function stripSysLyrText(text) {
    const words = String(text ?? '').trim().split(/\s+/).filter(Boolean);
    const kept = [];
    for (let i = 0; i < words.length; i++) {
        const w = words[i];
        if (_SYS_LYR_STRUCT_LITERALS.has(w) ||
            _SYS_LYR_STRUCT_VERSE_RE.test(w) ||
            _SYS_LYR_STRUCT_ONSET_RE.test(w)) {
            kept.push(w);
        }
    }
    return kept.join(' ');
}
/**
 * Exact JS mirror of `text_decode_guards.sys_lyr_structural_next_byte_mask`.
 * Constrains `<sys_lyr>` byte-level decoding strictly to `v=N` / `vN`, `@N`,
 * and `lyr-{beg,mid,end,ext}` structural markers — zero lyric text characters
 * can ever be emitted.
 */
export class SysLyrStructuralFsm {
    emittedBytes = [];
    constructor() {
        this.reset();
    }
    reset() {
        this.emittedBytes = [];
    }
    isAtCharBoundary() {
        return true;
    }
    allowedMask(vocabSize = TEXT_VOCAB_SIZE, eosId = TEXT_EOS_ID) {
        const v = Math.max(0, vocabSize | 0);
        const mask = new Uint8Array(v);
        const eos = eosId | 0;
        const allow = (b) => {
            if (b >= 0 && b < v)
                mask[b] = 1;
        };
        const allowDigits = () => {
            const hi = Math.min(0x3a, v);
            for (let d = 0x30; d < hi; d++)
                mask[d] = 1;
        };
        const body = this.emittedBytes;
        let lastSp = -1;
        for (let i = body.length - 1; i >= 0; i--) {
            if (body[i] === 0x20) {
                lastSp = i;
                break;
            }
        }
        const curTok = body.slice(lastSp + 1);
        const tokLen = curTok.length;
        // 1. Token start (empty or right after ' ').
        if (tokLen === 0) {
            allow(0x76); // 'v'
            allow(0x40); // '@'
            if (_sysLyrBytesHasOnsetAnchor(body)) {
                allow(0x6c); // 'l'
            }
            if (body.length === 0 || body[body.length - 1] !== 0x20) {
                allow(eos);
            }
            return mask;
        }
        // 2. Verse marker: 'v', 'v=', 'v<digits>', 'v=<digits>'.
        if (tokLen === 1 && curTok[0] === 0x76) {
            allow(0x3d); // '='
            allowDigits();
            return mask;
        }
        if (tokLen === 2 && curTok[0] === 0x76 && curTok[1] === 0x3d) {
            allowDigits();
            return mask;
        }
        if (curTok[0] === 0x76) {
            const digitStart = tokLen >= 2 && curTok[1] === 0x3d ? 2 : 1;
            if (tokLen > digitStart) {
                let allDigits = true;
                for (let i = digitStart; i < tokLen; i++) {
                    if (!_isAsciiDigit(curTok[i])) {
                        allDigits = false;
                        break;
                    }
                }
                if (allDigits) {
                    allowDigits();
                    allow(0x20); // ' '
                    allow(eos);
                    return mask;
                }
            }
        }
        // 3. Onset anchor: '@', '@<digits>'.
        if (tokLen === 1 && curTok[0] === 0x40) {
            allowDigits();
            return mask;
        }
        if (curTok[0] === 0x40 && tokLen >= 2) {
            let allDigits = true;
            for (let i = 1; i < tokLen; i++) {
                if (!_isAsciiDigit(curTok[i])) {
                    allDigits = false;
                    break;
                }
            }
            if (allDigits) {
                allowDigits();
                allow(0x20); // ' '
                allow(eos);
                return mask;
            }
        }
        // 4. Syllable-boundary literals: lyr-beg, lyr-mid, lyr-end, lyr-ext.
        for (let li = 0; li < _SYS_LYR_LITERALS_BYTES.length; li++) {
            const lit = _SYS_LYR_LITERALS_BYTES[li];
            if (lit.length === tokLen) {
                let eq = true;
                for (let i = 0; i < tokLen; i++) {
                    if (lit[i] !== curTok[i]) {
                        eq = false;
                        break;
                    }
                }
                if (eq) {
                    allow(0x20); // ' '
                    allow(eos);
                    return mask;
                }
            }
        }
        let matchedPrefix = false;
        for (let li = 0; li < _SYS_LYR_LITERALS_BYTES.length; li++) {
            const lit = _SYS_LYR_LITERALS_BYTES[li];
            if (lit.length > tokLen) {
                let pref = true;
                for (let i = 0; i < tokLen; i++) {
                    if (lit[i] !== curTok[i]) {
                        pref = false;
                        break;
                    }
                }
                if (pref) {
                    allow(lit[tokLen]);
                    matchedPrefix = true;
                }
            }
        }
        if (matchedPrefix) {
            return mask;
        }
        // Defensive fallback for corrupted unmasked history: only allow EOS.
        allow(eos);
        return mask;
    }
    isAllowed(tokId, vocabSize = TEXT_VOCAB_SIZE, eosId = TEXT_EOS_ID) {
        if (tokId < 0 || tokId >= vocabSize)
            return false;
        return this.allowedMask(vocabSize, eosId)[tokId] === 1;
    }
    selectNextToken(logits, offset = 0, vocabSize = TEXT_VOCAB_SIZE, eosId = TEXT_EOS_ID) {
        const mask = this.allowedMask(vocabSize, eosId);
        let bestId = -1;
        let bestScore = -Infinity;
        for (let b = 0; b < vocabSize; b++) {
            if (mask[b] === 1) {
                const v = logits[offset + b];
                if (v > bestScore) {
                    bestScore = v;
                    bestId = b;
                }
            }
        }
        return bestId >= 0 ? bestId : eosId;
    }
    step(tokId) {
        if (tokId === TEXT_EOS_ID || tokId === TEXT_BOS_ID || tokId === TEXT_PAD_ID) {
            this.reset();
            return;
        }
        if (tokId >= 0 && tokId < 256) {
            this.emittedBytes.push(tokId | 0);
        }
    }
}
// ---------------------------------------------------------------------------
// 2. UTF-8 Decoding & Control-Token Sanitization (mirrors bekern_full.py)
// ---------------------------------------------------------------------------
const _utf8Decoder = new TextDecoder('utf-8', { fatal: false });
const _utf8Encoder = new TextEncoder();
const _CONTROL_TOKENS_RE = new RegExp('<sys_lyr\\s+v=\\d+>|' +
    [
        '</text_span>',
        '<sys>',
        '<bos>',
        '<eos>',
        '<pad>',
        '<schema:v1>',
        '<schema:v2a>',
        '<schema:full>',
        ...TEXT_SPAN_OPEN_TOKENS,
    ]
        .map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
        .join('|'), 'g');
const _BLOCKED_CHARS_RE = /[\u26a0\ufffd]/g;
const _XML_CTRL_CHARS_RE = /[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/g;
/**
 * Decode Layer-3 byte IDs (`0..255`, stopping at `TEXT_EOS_ID`, skipping
 * `TEXT_BOS_ID`/`TEXT_PAD_ID`) into an NFC-normalized UTF-8 string.
 */
export function decodeTextSpanBytes(byteIds) {
    const bytes = [];
    for (let i = 0; i < byteIds.length; i++) {
        const id = byteIds[i];
        if (id === TEXT_EOS_ID)
            break;
        if (id === TEXT_BOS_ID || id === TEXT_PAD_ID)
            continue;
        if (id >= 0 && id <= 255)
            bytes.push(id);
    }
    const raw = _utf8Decoder.decode(Uint8Array.from(bytes));
    return raw.normalize('NFC').replace(_BLOCKED_CHARS_RE, '');
}
/**
 * Strip hallucinated structural control tokens & blocked characters, collapse
 * whitespace, and enforce NFC (exact mirror of `bekern_full.sanitize_decoded_text_span`).
 */
export function sanitizeDecodedTextSpan(text) {
    const cleaned = String(text ?? '')
        .replace(_CONTROL_TOKENS_RE, ' ')
        .replace(_XML_CTRL_CHARS_RE, '')
        .replace(_BLOCKED_CHARS_RE, '');
    return cleaned.trim().replace(/\s+/g, ' ').normalize('NFC');
}
// ---------------------------------------------------------------------------
// 3. Anti-Loop Guards: Byte Cycle + 1..8-Word N-Gram + Verse-Aware @onset Dedup
// ---------------------------------------------------------------------------
const _ONSET_TOKEN_RE = /^@\d+$/;
const _VERSE_TOKEN_RE = /^v=\d+$/;
function _arraysEqualSlice(arr, startA, startB, len) {
    for (let i = 0; i < len; i++) {
        if (arr[startA + i] !== arr[startB + i])
            return false;
    }
    return true;
}
/**
 * Deduplicate repeated `(verse, @onset)` anchored entries in a decoded text span.
 *
 * Example:
 *   `"@0 C @4 G @10 Bb @10 Bb @10 Bb"` -> `"@0 C @4 G @10 Bb"`
 *   `"v=1 @0 La @4 Mi v=2 @0 Do @4 Re"` -> unchanged (different verses!)
 *   `"v=1 @0 La @4 Mi @4 Mi"` -> `"v=1 @0 La @4 Mi"`
 */
export function dedupOnsetSpanText(text) {
    const words = String(text ?? '').trim().split(/\s+/).filter(Boolean);
    if (words.length === 0)
        return '';
    // Split into segments whenever a `v=N` or `@<digits>` token begins a new entry.
    let hasOnset = false;
    for (let i = 0; i < words.length; i++) {
        if (_ONSET_TOKEN_RE.test(words[i])) {
            hasOnset = true;
            break;
        }
    }
    if (!hasOnset)
        return words.join(' ');
    const outWords = [];
    let curVerse = '';
    let pendingVerse = null;
    const seenKeys = new Set();
    let i = 0;
    // Preserve any leading tokens before the first `@onset` or `v=N`.
    while (i < words.length && !_ONSET_TOKEN_RE.test(words[i])) {
        if (_VERSE_TOKEN_RE.test(words[i])) {
            curVerse = words[i];
            pendingVerse = words[i];
        }
        else {
            if (pendingVerse !== null) {
                outWords.push(pendingVerse);
                pendingVerse = null;
            }
            outWords.push(words[i]);
        }
        i++;
    }
    while (i < words.length) {
        if (_VERSE_TOKEN_RE.test(words[i])) {
            curVerse = words[i];
            pendingVerse = words[i];
            i++;
            continue;
        }
        if (_ONSET_TOKEN_RE.test(words[i])) {
            const onsetTok = words[i];
            const seg = [onsetTok];
            i++;
            while (i < words.length && !_ONSET_TOKEN_RE.test(words[i]) && !_VERSE_TOKEN_RE.test(words[i])) {
                seg.push(words[i]);
                i++;
            }
            const key = `${curVerse}|${onsetTok}`;
            if (!seenKeys.has(key)) {
                seenKeys.add(key);
                if (pendingVerse !== null) {
                    outWords.push(pendingVerse);
                    pendingVerse = null;
                }
                for (let k = 0; k < seg.length; k++)
                    outWords.push(seg[k]);
            }
        }
        else {
            if (pendingVerse !== null) {
                outWords.push(pendingVerse);
                pendingVerse = null;
            }
            outWords.push(words[i]);
            i++;
        }
    }
    return outWords.join(' ');
}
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
export function detectTextSpanLoop(outBytes, { maxOnsetRepeats = 2, minNgramWords = 3, maxNgramWords = 8 } = {}) {
    const bodyLen = outBytes.length - 1; // exclude leading TEXT_BOS_ID
    if (bodyLen < 4)
        return { looped: false };
    // 1. Byte-level cyclic repetition guard (exact mirror of uni_omr_v2.py:5404-5422)
    if (bodyLen >= 6) {
        let loopP = 0;
        for (let p = 1; p <= 8; p++) {
            const reps = p <= 2 ? 6 : 4;
            if (p * reps <= bodyLen) {
                let allMatch = true;
                const patStart = outBytes.length - p;
                for (let r = 1; r < reps; r++) {
                    const cmpStart = outBytes.length - (r + 1) * p;
                    if (!_arraysEqualSlice(outBytes, cmpStart, patStart, p)) {
                        allMatch = false;
                        break;
                    }
                }
                if (allMatch) {
                    loopP = p;
                    break;
                }
            }
        }
        if (loopP > 0) {
            const trimmed = outBytes.slice();
            while (trimmed.length - 1 >= 2 * loopP &&
                _arraysEqualSlice(trimmed, trimmed.length - loopP, trimmed.length - 2 * loopP, loopP)) {
                trimmed.length -= loopP;
            }
            return { looped: true, reason: `byte_cycle_p${loopP}`, trimmedBytes: trimmed };
        }
    }
    // Gate word n-gram and @onset dedup checks on a completed word boundary
    // (ASCII whitespace or EOS) so partial tokens like '@1' -> '@10' or
    // 'la la la' -> 'la la land' never trigger false mid-token aborts, and
    // avoid O(L^2) UTF-8 decode on every non-whitespace byte.
    const lastByte = outBytes[outBytes.length - 1];
    const atWordBoundary = lastByte === 0x20 ||
        lastByte === 0x09 ||
        lastByte === 0x0a ||
        lastByte === 0x0d ||
        lastByte === TEXT_EOS_ID;
    if (!atWordBoundary) {
        return { looped: false };
    }
    // Decode body string once at word boundary for word n-gram and @onset checks.
    const bodyStr = decodeTextSpanBytes(outBytes);
    const words = bodyStr.trim().split(/\s+/).filter(Boolean);
    // 2a. 1-word x 3 and 2-word x 3 repetition breaker (mirrors uni_omr_v2.py:5429-5435)
    if (words.length >= 3 && words[words.length - 1] === words[words.length - 2] && words[words.length - 2] === words[words.length - 3]) {
        const trimmedWords = words.slice(0, words.length - 2);
        const trimmedBytes = [TEXT_BOS_ID, ..._utf8Encoder.encode(trimmedWords.join(' '))];
        return { looped: true, reason: 'word_ngram_1x3', trimmedBytes };
    }
    if (words.length >= 6 &&
        _arraysEqualSlice(words, words.length - 2, words.length - 4, 2) &&
        _arraysEqualSlice(words, words.length - 4, words.length - 6, 2)) {
        const trimmedWords = words.slice(0, words.length - 4);
        const trimmedBytes = [TEXT_BOS_ID, ..._utf8Encoder.encode(trimmedWords.join(' '))];
        return { looped: true, reason: 'word_ngram_2x3', trimmedBytes };
    }
    // 2b. 3..8-word n-gram x 2 repetition breaker
    const loN = Math.max(3, minNgramWords);
    const hiN = Math.min(maxNgramWords, Math.floor(words.length / 2));
    for (let n = loN; n <= hiN; n++) {
        if (_arraysEqualSlice(words, words.length - n, words.length - 2 * n, n)) {
            const trimmedWords = words.slice(0, words.length - n);
            const trimmedBytes = [TEXT_BOS_ID, ..._utf8Encoder.encode(trimmedWords.join(' '))];
            return { looped: true, reason: `word_ngram_${n}x2`, trimmedBytes };
        }
    }
    // 3. Verse-aware `@onset` dedup loop guard
    if (maxOnsetRepeats >= 2 && words.length >= 2) {
        let curVerse = '';
        const counts = new Map();
        let dupIdx = -1;
        for (let i = 0; i < words.length; i++) {
            const w = words[i];
            if (_VERSE_TOKEN_RE.test(w)) {
                curVerse = w;
                continue;
            }
            if (_ONSET_TOKEN_RE.test(w)) {
                const key = `${curVerse}|${w}`;
                const nextCnt = (counts.get(key) || 0) + 1;
                counts.set(key, nextCnt);
                if (nextCnt >= maxOnsetRepeats) {
                    dupIdx = i;
                    break;
                }
            }
        }
        if (dupIdx >= 0) {
            const trimmedWords = words.slice(0, dupIdx);
            const trimmedBytes = [TEXT_BOS_ID, ..._utf8Encoder.encode(trimmedWords.join(' '))];
            return { looped: true, reason: `onset_dedup_${words[dupIdx]}`, trimmedBytes };
        }
    }
    return { looped: false };
}
// ---------------------------------------------------------------------------
// 4. Browser-Side Layer-3 Autoregressive Text Span Decoder Loop
// ---------------------------------------------------------------------------
function _disposeTensorSafe(t) {
    if (t && typeof t.dispose === 'function') {
        try {
            t.dispose();
        }
        catch {
            // Ignore already-disposed tensors.
        }
    }
}
function _toNumericLogits(data) {
    if (ArrayBuffer.isView(data)) {
        if (data instanceof BigInt64Array || data instanceof BigUint64Array) {
            return Float32Array.from(data, (v) => Number(v));
        }
        return data;
    }
    return data.map((v) => Number(v));
}
/**
 * Format a decoded Layer-3 text span for splicing into a `bekern-full` stream.
 */
export function formatTextSpanForBekern(openToken, text) {
    let clean = sanitizeDecodedTextSpan(text);
    if (openToken === '<sys_lyr>') {
        clean = stripSysLyrText(clean);
    }
    return clean.length > 0 ? `${openToken} ${clean} ${TEXT_SPAN_CLOSE_TOKEN}` : `${openToken} ${TEXT_SPAN_CLOSE_TOKEN}`;
}
/**
 * Run the browser-side Layer-3 UTF-8 byte decoder loop using `text_decoder_step.onnx`.
 *
 * Ownership contract:
 *   - Caller's `pastK`, `pastV`, `crossK`, `crossV` are NEVER mutated or disposed.
 *   - All intermediate text-only KV tensors, logits, embeddings, and input tensors
 *     are deterministically disposed before returning (zero WebGPU/WASM leaks).
 */
export async function runTextSpanDecodeLoop({ ort, textDecoderSession, openToken = '<dir>', pastK, pastV, crossK, crossV, memYNorm = null, stepPos, maxLen = null, enableUtf8Mask = true, enableLoopGuard = true, maxOnsetRepeats = 2, dedupOnsetsOnFinalize = true, shouldCancel = null, }) {
    const nLayers = pastK.length;
    const effMaxLen = Math.max(1, maxLen != null ? Number(maxLen) : resolveTextSpanMaxLen(openToken));
    const isSysLyr = openToken === '<sys_lyr>';
    const fsm = isSysLyr ? new SysLyrStructuralFsm() : new Utf8ByteFsm();
    let outBytes = [TEXT_BOS_ID];
    let curTok = TEXT_BOS_ID;
    let curPos = Number(stepPos);
    // Track text-only intermediate KV tensors separately from caller's live music KV!
    let curK = pastK;
    let curV = pastV;
    let ownsKv = false;
    let hitEos = false;
    let cancelled = false;
    let stoppedByLoopGuard = false;
    let loopReason = null;
    let steps = 0;
    try {
        for (let step = 0; step < effMaxLen; step++) {
            if (typeof shouldCancel === 'function' && shouldCancel()) {
                cancelled = true;
                break;
            }
            const tokTensor = new ort.Tensor('int64', BigInt64Array.from([BigInt(curTok)]), [1, 1]);
            const posTensor = new ort.Tensor('int64', BigInt64Array.from([BigInt(curPos)]), [1]);
            const feeds = {
                text_tok_id: tokTensor,
                step_pos: posTensor,
            };
            for (let i = 0; i < nLayers; i++) {
                feeds[`past_k_${i}`] = curK[i];
                feeds[`past_v_${i}`] = curV[i];
                feeds[`cross_k_${i}`] = crossK[i];
                feeds[`cross_v_${i}`] = crossV[i];
            }
            if (memYNorm && (!Array.isArray(textDecoderSession?.inputNames) || textDecoderSession.inputNames.includes('mem_y_norm'))) {
                feeds.mem_y_norm = memYNorm;
            }
            let out = null;
            try {
                out = await textDecoderSession.run(feeds);
            }
            finally {
                _disposeTensorSafe(tokTensor);
                _disposeTensorSafe(posTensor);
            }
            let logitsData;
            let vocabSize;
            let kvSwapped = false;
            try {
                const logitsTensor = out.text_logits;
                const rawLogits = typeof logitsTensor.getData === 'function'
                    ? await logitsTensor.getData()
                    : logitsTensor.data;
                logitsData = _toNumericLogits(rawLogits);
                vocabSize = logitsTensor.dims && logitsTensor.dims.length > 0
                    ? logitsTensor.dims[logitsTensor.dims.length - 1]
                    : TEXT_VOCAB_SIZE;
                const nextK = new Array(nLayers);
                const nextV = new Array(nLayers);
                for (let i = 0; i < nLayers; i++) {
                    nextK[i] = out[`present_k_${i}`];
                    nextV[i] = out[`present_v_${i}`];
                }
                if (ownsKv) {
                    for (let i = 0; i < nLayers; i++) {
                        _disposeTensorSafe(curK[i]);
                        _disposeTensorSafe(curV[i]);
                    }
                }
                curK = nextK;
                curV = nextV;
                ownsKv = true;
                kvSwapped = true;
            }
            finally {
                for (const [k, v] of Object.entries(out || {})) {
                    if (k.startsWith('present_k_') || k.startsWith('present_v_')) {
                        if (!kvSwapped)
                            _disposeTensorSafe(v);
                    }
                    else {
                        _disposeTensorSafe(v);
                    }
                }
            }
            let nxt;
            if (isSysLyr || enableUtf8Mask) {
                nxt = fsm.selectNextToken(logitsData, 0, vocabSize);
            }
            else {
                let bestId = TEXT_EOS_ID;
                let bestVal = -Infinity;
                for (let b = 0; b < vocabSize; b++) {
                    if (b === TEXT_BOS_ID || b === TEXT_PAD_ID)
                        continue;
                    const v = logitsData[b];
                    if (v > bestVal) {
                        bestVal = v;
                        bestId = b;
                    }
                }
                nxt = bestId;
            }
            steps += 1;
            outBytes.push(nxt);
            if (nxt === TEXT_EOS_ID) {
                hitEos = true;
                break;
            }
            if (isSysLyr || enableUtf8Mask) {
                fsm.step(nxt);
            }
            if (enableLoopGuard && fsm.isAtCharBoundary()) {
                const check = detectTextSpanLoop(outBytes, { maxOnsetRepeats });
                if (check.looped) {
                    outBytes = check.trimmedBytes;
                    stoppedByLoopGuard = true;
                    loopReason = check.reason;
                    break;
                }
            }
            curTok = nxt;
            curPos += 1;
        }
    }
    finally {
        if (ownsKv) {
            for (let i = 0; i < nLayers; i++) {
                _disposeTensorSafe(curK[i]);
                _disposeTensorSafe(curV[i]);
            }
        }
    }
    if (outBytes[outBytes.length - 1] !== TEXT_EOS_ID) {
        outBytes.push(TEXT_EOS_ID);
    }
    if (enableLoopGuard && !stoppedByLoopGuard && !cancelled) {
        const finalCheck = detectTextSpanLoop(outBytes, { maxOnsetRepeats });
        if (finalCheck.looped) {
            outBytes = finalCheck.trimmedBytes;
            if (outBytes[outBytes.length - 1] !== TEXT_EOS_ID) {
                outBytes.push(TEXT_EOS_ID);
            }
            stoppedByLoopGuard = true;
            loopReason = finalCheck.reason;
        }
    }
    const rawText = decodeTextSpanBytes(outBytes);
    let cleanText = sanitizeDecodedTextSpan(rawText);
    if (dedupOnsetsOnFinalize) {
        cleanText = dedupOnsetSpanText(cleanText);
    }
    if (isSysLyr) {
        cleanText = stripSysLyrText(cleanText);
    }
    return {
        openToken,
        byteIds: outBytes,
        rawText,
        text: cleanText,
        formatted: formatTextSpanForBekern(openToken, cleanText),
        steps,
        hitEos,
        cancelled,
        stoppedByLoopGuard,
        loopReason,
    };
}
