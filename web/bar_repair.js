/**
 * Standalone browser-native OMR inference repair & post-decode sanitizer
 * (`web/bar_repair.js`, pure ES module, zero external deps).
 *
 * Works identically in Browser Web Workers and Node.js (`node --test`).
 *
 * Mirrors:
 *  - `tmp-train/mvd/bar_zoom_repair.py`: exact rational broken-bar detection,
 *    high-res system-band crop, single-bar splice with strict meter & sibling
 *    preservation, and grouped per-system high-res re-decode orchestration.
 *  - `tmp-train/mvd/bar_kv_rewind.py` & `tmp-train/mvd/text_decode_guards.py`:
 *    post-`bar-light-heavy` hallucinated `loop_1bar` truncation and `<sys_lyr>`
 *    OOB `@nidx >= curSysNoteCount`, duplicate-verse `v=N`, and bare monotonic
 *    `@0 @1 @2 ...` counting-loop trimming.
 */
export const BEAT_EXACT_TOL = 1e-4;
export const DEFAULT_TARGET_SP_PX = 16.0;
export const DEFAULT_EST_SP_PX = 10.0;
export const DEFAULT_MAX_BAND_W = 2048;
export const DEFAULT_MAX_BAND_H = 1024;
export const DEFAULT_MAX_REPAIRS_PER_PAGE = 3;
// ---------------------------------------------------------------------------
// 1. Exact Rational Fraction Arithmetic & Time-Signature Parsing
// ---------------------------------------------------------------------------
/**
 * Compute non-negative integer GCD of `a` and `b`.
 */
export function gcd(a, b) {
    let x = Math.abs(Math.trunc(a));
    let y = Math.abs(Math.trunc(b));
    while (y !== 0) {
        const t = x % y;
        x = y;
        y = t;
    }
    return x;
}
/**
 * Construct a reduced exact rational `{ num, den }` with `den > 0`.
 */
export function makeFrac(num, den = 1) {
    let n = Math.trunc(num);
    let d = Math.trunc(den);
    if (d === 0)
        throw new RangeError('Rational denominator cannot be 0');
    if (n === 0)
        return { num: 0, den: 1 };
    if (d < 0) {
        n = -n;
        d = -d;
    }
    const g = gcd(n, d);
    return { num: n / g, den: d / g };
}
/**
 * Add two exact rationals `a + b`.
 */
export function addFrac(a, b) {
    return makeFrac(a.num * b.den + b.num * a.den, a.den * b.den);
}
/**
 * Subtract two exact rationals `a - b`.
 */
export function subFrac(a, b) {
    return makeFrac(a.num * b.den - b.num * a.den, a.den * b.den);
}
/**
 * Multiply two exact rationals `a * b`.
 */
export function mulFrac(a, b) {
    return makeFrac(a.num * b.num, a.den * b.den);
}
/**
 * Exact equality check for two rationals `a === b`.
 */
export function eqFrac(a, b) {
    if (!a || !b)
        return false;
    return a.num * b.den === b.num * a.den;
}
/**
 * Compare two exact rationals (`< 0`, `0`, `> 0`).
 */
export function cmpFrac(a, b) {
    return a.num * b.den - b.num * a.den;
}
/**
 * Convert an exact rational to a floating-point number.
 */
export function fracToFloat(f) {
    return f.num / f.den;
}
/**
 * Exact rational multiplier for `dots` augmentation dots: `(2^(d+1) - 1) / 2^d`.
 */
function dotMultFrac(dots) {
    const d = Math.max(0, Math.min(8, Math.trunc(dots)));
    return { num: (1 << (d + 1)) - 1, den: 1 << d };
}
/**
 * Parse a `beKern` time-signature token into exact quarter-beat measure duration.
 * Supports `time-B-T` (e.g. `time-4-4` -> `4/1`, `time-6-8` -> `3/1`, `time-5-8` -> `5/2`),
 * `time-B/T`, `time-C` / `time-common` (`4/1`), and `time-C-slash` / `time-cut` (`4/1`).
 * Returns `null` if invalid.
 */
export function parseTimeSig(tok) {
    if (!tok || typeof tok !== 'string')
        return null;
    if (tok === 'time-C' || tok === 'time-common' || tok === 'time-C-slash' || tok === 'time-cut') {
        return makeFrac(4, 1);
    }
    const m = /^time-(\d+)[-/](\d+)$/.exec(tok);
    if (!m)
        return null;
    const beats = Number.parseInt(m[1], 10);
    const beatType = Number.parseInt(m[2], 10);
    if (!Number.isFinite(beats) || !Number.isFinite(beatType) || beats <= 0 || beatType <= 0) {
        return null;
    }
    return makeFrac(beats * 4, beatType);
}
// ---------------------------------------------------------------------------
// 2. Token Classification & Exact Rational Bar Scanner
// ---------------------------------------------------------------------------
const ZERO_FRAC = Object.freeze({ num: 0, den: 1 });
const NAMED_DUR_FRAC = Object.freeze({
    breve: Object.freeze({ num: 8, den: 1 }),
    whole: Object.freeze({ num: 4, den: 1 }),
    half: Object.freeze({ num: 2, den: 1 }),
    quarter: Object.freeze({ num: 1, den: 1 }),
    eighth: Object.freeze({ num: 1, den: 2 }),
    '16th': Object.freeze({ num: 1, den: 4 }),
    '32nd': Object.freeze({ num: 1, den: 8 }),
    '64th': Object.freeze({ num: 1, den: 16 }),
    '128th': Object.freeze({ num: 1, den: 32 }),
});
const NUMERIC_DUR_FRAC = Object.freeze({
    '1': Object.freeze({ num: 4, den: 1 }),
    '2': Object.freeze({ num: 2, den: 1 }),
    '4': Object.freeze({ num: 1, den: 1 }),
    '8': Object.freeze({ num: 1, den: 2 }),
    '16': Object.freeze({ num: 1, den: 4 }),
    '32': Object.freeze({ num: 1, den: 8 }),
    '64': Object.freeze({ num: 1, den: 16 }),
    '128': Object.freeze({ num: 1, den: 32 }),
});
const SHORTHAND_REST_FRAC = Object.freeze({
    r1: Object.freeze({ num: 4, den: 1 }),
    r2: Object.freeze({ num: 2, den: 1 }),
    r4: Object.freeze({ num: 1, den: 1 }),
    r8: Object.freeze({ num: 1, den: 2 }),
    r16: Object.freeze({ num: 1, den: 4 }),
    r32: Object.freeze({ num: 1, den: 8 }),
    r64: Object.freeze({ num: 1, den: 16 }),
    r128: Object.freeze({ num: 1, den: 32 }),
    'breve-rest': Object.freeze({ num: 8, den: 1 }),
    'whole-rest': Object.freeze({ num: 4, den: 1 }),
    'half-rest': Object.freeze({ num: 2, den: 1 }),
    'quarter-rest': Object.freeze({ num: 1, den: 1 }),
    'eighth-rest': Object.freeze({ num: 1, den: 2 }),
    '16th-rest': Object.freeze({ num: 1, den: 4 }),
    '32nd-rest': Object.freeze({ num: 1, den: 8 }),
    '64th-rest': Object.freeze({ num: 1, den: 16 }),
    '128th-rest': Object.freeze({ num: 1, den: 32 }),
});
const PITCH_STEPS = new Set(['A', 'B', 'C', 'D', 'E', 'F', 'G']);
const OCTAVE_TOKS = new Set(['-1', '0', '1', '2', '3', '4', '5', '6', '7', '8']);
const BAR_CLOSE_TOKENS = new Set(['bar', 'bar-light-heavy', 'bar-repeat-right', 'bar-double', '=']);
const IGNORED_WRAPPER_TOKENS = new Set(['<bos>', '<eos>', '<pad>']);
const TEXT_SPAN_OPEN_TOKENS = new Set([
    '<sys_lyr>', '<harm>', '<tempo>', '<dir>', '<reh>', '<fb>', '<part_name>',
]);
const TEXT_SPAN_CLOSE_TOKEN = '</text_span>';
const GROUP_SYMBOLS = new Set(['brace', 'bracket', 'barline', 'square', 'line', 'none']);
const FULL_BAR_REST_TOKENS = new Set(['bar-rest', '<brest>', 'mrep-1', 'mrep-2', 'mrep-4']);
const TAB_CLEF_SET = new Set([
    'clef-TAB-4', 'clef-TAB-5', 'clef-TAB-6',
    'clef-T-2', 'clef-T-4', 'clef-T-5', 'clef-T-6',
]);
const TUP_COMPACT_RE = /^(?:tuplet-start|tup-open|tup)-(\d+)-(\d+)$/;
const VOICE_RE = /^voice-(\d+)$/;
const SYS_LYR_ONSET_RE = /^@(\d+)$/;
const SYS_LYR_VERSE_RE = /^v=?(\d+)$/;
function coerceTokens(tokens) {
    if (!tokens)
        return [];
    if (typeof tokens === 'string') {
        const trimmed = tokens.trim();
        return trimmed ? trimmed.split(/\s+/) : [];
    }
    const out = new Array(tokens.length);
    for (let i = 0; i < tokens.length; i++) {
        out[i] = String(tokens[i]);
    }
    return out;
}
function isTabClefToken(tok) {
    return TAB_CLEF_SET.has(tok) || tok.startsWith('clef-TAB') || tok.startsWith('clef-T-');
}
function isSysLyrOpenTag(tok) {
    if (!tok || typeof tok !== 'string')
        return false;
    return tok === '<sys_lyr>' || (tok.startsWith('<sys_lyr:') && tok.endsWith('>'));
}
function isTextSpanOpenToken(tok) {
    return TEXT_SPAN_OPEN_TOKENS.has(tok) || isSysLyrOpenTag(tok);
}
function isHeaderOnlyToken(tok) {
    return (tok.startsWith('<schema:') ||
        tok === '<part>' ||
        tok === '<staff-def>' ||
        tok === '<group>' ||
        tok === '<transpose>' ||
        tok === '<part_name>' ||
        tok === '<staff-hidden>' ||
        tok.startsWith('clef-') ||
        tok.startsWith('key') ||
        tok.startsWith('time-') ||
        tok === 'time' ||
        tok.startsWith('lines-') ||
        tok === 'tuning-guitar-std' ||
        tok === 'tuning-lute-ren');
}
function evaluateBarStaves(allStaves, tabStaves, tol = BEAT_EXACT_TOL) {
    let worstAbsDiff = 0.0;
    let worstActual = null;
    let worstExpected = null;
    let worstReason = null;
    let hasCheckedVoice = false;
    let allExact = true;
    let anyFullOrOver = false;
    for (let stIdx = 0; stIdx < allStaves.length; stIdx++) {
        if (tabStaves.has(stIdx))
            continue;
        const { activeVcurs, tsig } = allStaves[stIdx];
        if (!activeVcurs || activeVcurs.length === 0 || !tsig || fracToFloat(tsig) <= 0.0) {
            allExact = false;
            continue;
        }
        const ts = fracToFloat(tsig);
        hasCheckedVoice = true;
        for (let i = 0; i < activeVcurs.length; i++) {
            const vcFrac = activeVcurs[i];
            const vcF = fracToFloat(vcFrac);
            const diff = vcF - ts;
            if (vcF >= ts - tol) {
                anyFullOrOver = true;
            }
            if (!eqFrac(vcFrac, tsig) && Math.abs(diff) > tol) {
                allExact = false;
                const absDiff = Math.abs(diff);
                if (absDiff > worstAbsDiff) {
                    worstAbsDiff = absDiff;
                    worstActual = vcF;
                    worstExpected = ts;
                    worstReason = diff < 0.0 ? 'underfill' : 'overfill';
                }
            }
        }
    }
    return {
        hasCheckedVoice,
        allExact: Boolean(hasCheckedVoice && allExact),
        anyFullOrOver,
        worstAbsDiff,
        worstActual,
        worstExpected,
        worstReason,
    };
}
/**
 * Single-pass exact-rational bar scanner mirroring `bar_zoom_repair._scan_bars`.
 */
function scanBars(tokens, { initialTsigState = null, tol = BEAT_EXACT_TOL } = {}) {
    const tokList = coerceTokens(tokens);
    if (tokList.length === 0)
        return { bars: [], sysEntryTsigStates: new Map() };
    // Global / per-staff time-signature state (exact rationals)
    let tsigRat = initialTsigState?.tsigRat ?? null;
    let pendingTsigRat = null;
    const tsigRatByStaff = new Map(initialTsigState?.tsigRatByStaff ?? []);
    const pendingTsigRatByStaff = new Map();
    const tabStaves = new Set(initialTsigState?.tabStaves ?? []);
    let sysIdx = 0;
    let barIdx = 0;
    let totalBars = 0;
    let expectedSysStaves = null;
    let inLeadingHeader = true;
    let headerStaffDefs = 0;
    let headerClefs = 0;
    let headerTimes = 0;
    let curSysHasFinalBar = false;
    let pendingTransposeArgs = 0;
    let inPartNameSpan = false;
    let afterStaffDef = false;
    let afterGroup = false;
    let inTextSpan = false;
    let inScoreMeta = false;
    // Multi-token compositional parameter parser state
    let compMode = null;
    let compA = 0;
    let compN = 0;
    // Per-bar / per-staff / per-voice exact rational tracking
    let stavesInBar = 0;
    let curBarCompletedStaves = [];
    let curBarHasPickup = false;
    let curBarIsMultirest = false;
    // Current staff voice cursors & tuplet stacks
    let seg = 0;
    let vcurs = [ZERO_FRAC];
    let opened = new Set();
    let vscales = [[]]; // per-voice stack of { num, den } tuplet multipliers
    let pendTupScales = []; // scales queued by tup-open/tuplet-start before first event
    // Current pending event (committed on next event start, voice switch, <staff>, bar, or tuplet-stop)
    let evBase = null;
    let evDots = 0;
    let evChord = false;
    let evGrace = false;
    let expectOctave = false;
    function activeTsigForStaff(staffIndex) {
        return tsigRatByStaff.get(staffIndex) ?? tsigRat;
    }
    function currentOpenScale() {
        let sc = { num: 1, den: 1 };
        const stack = vscales[seg] || [];
        for (let i = 0; i < stack.length; i++) {
            sc = mulFrac(sc, stack[i]);
        }
        return sc;
    }
    function ensureVoice(vIdx) {
        while (vcurs.length <= vIdx) {
            vcurs.push(ZERO_FRAC);
            vscales.push([]);
        }
    }
    function drainPendingTuplets() {
        if (pendTupScales.length === 0)
            return;
        ensureVoice(seg);
        for (let i = 0; i < pendTupScales.length; i++) {
            vscales[seg].push(pendTupScales[i]);
        }
        pendTupScales = [];
    }
    function commitPendingEvent() {
        if (evBase !== null) {
            ensureVoice(seg);
            if (!evChord && !evGrace) {
                const val = mulFrac(mulFrac(evBase, dotMultFrac(evDots)), currentOpenScale());
                vcurs[seg] = addFrac(vcurs[seg], val);
                opened.add(seg);
            }
            else if (evChord) {
                opened.add(seg);
            }
        }
        evBase = null;
        evDots = 0;
        evChord = false;
        evGrace = false;
        expectOctave = false;
    }
    function extractCurrentStaffState() {
        commitPendingEvent();
        const tsig = activeTsigForStaff(stavesInBar);
        const effOpened = new Set(opened);
        if (vcurs.length > 0 && vcurs[0].num > 0) {
            effOpened.add(0);
        }
        const indices = Array.from(effOpened).sort((a, b) => a - b);
        const activeVcurs = [];
        for (let i = 0; i < indices.length; i++) {
            const idxV = indices[i];
            if (idxV >= 0 && idxV < vcurs.length && vcurs[idxV].num > 0) {
                activeVcurs.push(vcurs[idxV]);
            }
        }
        return { activeVcurs, tsig };
    }
    function resetStaffCursors() {
        seg = 0;
        vcurs = [ZERO_FRAC];
        opened = new Set();
        vscales = [[]];
        pendTupScales = [];
        evBase = null;
        evDots = 0;
        evChord = false;
        evGrace = false;
        expectOctave = false;
    }
    function resetBarState() {
        stavesInBar = 0;
        curBarCompletedStaves = [];
        curBarHasPickup = false;
        curBarIsMultirest = false;
        resetStaffCursors();
        // Apply any courtesy/pending time-sig changes at the new measure
        if (pendingTsigRatByStaff.size > 0) {
            for (const [sIdx, rat] of pendingTsigRatByStaff.entries()) {
                tsigRatByStaff.set(sIdx, rat);
            }
            pendingTsigRatByStaff.clear();
        }
        if (pendingTsigRat !== null) {
            tsigRat = pendingTsigRat;
            pendingTsigRat = null;
        }
    }
    function applyTsig(rat) {
        if (!rat)
            return;
        const staffIdx = inLeadingHeader ? Math.max(0, headerTimes - 1) : stavesInBar;
        const anyUsed = vcurs.some((v) => v.num > 0) || (evBase !== null && !evChord && !evGrace);
        if (!anyUsed) {
            tsigRat = rat;
            tsigRatByStaff.set(staffIdx, rat);
            pendingTsigRat = null;
            pendingTsigRatByStaff.delete(staffIdx);
        }
        else {
            pendingTsigRat = rat;
            pendingTsigRatByStaff.set(staffIdx, rat);
        }
    }
    function snapshotTsigState() {
        return {
            tsigRat,
            tsigRatByStaff: new Map(tsigRatByStaff),
            tabStaves: new Set(tabStaves),
        };
    }
    function closeLeadingHeader() {
        if (!inLeadingHeader)
            return;
        inLeadingHeader = false;
        inPartNameSpan = false;
        pendingTransposeArgs = 0;
        afterStaffDef = false;
        afterGroup = false;
        const nHdr = Math.max(headerStaffDefs, headerClefs);
        if (nHdr >= 2 && expectedSysStaves === null) {
            expectedSysStaves = nHdr;
        }
    }
    const bars = [];
    const sysEntryTsigStates = new Map();
    sysEntryTsigStates.set(0, snapshotTsigState());
    // Skip leading wrapper tokens before System 0
    let idx = 0;
    const n = tokList.length;
    while (idx < n) {
        const t = tokList[idx];
        if (t === '<bos>' || t === '<pad>') {
            idx++;
        }
        else if (t === '<prev_state>') {
            const end = tokList.indexOf('</prev_state>', idx + 1);
            idx = end >= 0 ? end + 1 : n;
        }
        else if (t === '<score_meta>') {
            const end = tokList.indexOf('</score_meta>', idx + 1);
            idx = end >= 0 ? end + 1 : n;
        }
        else {
            break;
        }
    }
    let curBarStart = null;
    let curBarHasPartial = false;
    while (idx < n) {
        const tok = tokList[idx];
        if (tok === '<eos>')
            break;
        if (!tok || IGNORED_WRAPPER_TOKENS.has(tok)) {
            idx++;
            continue;
        }
        if (inScoreMeta) {
            if (tok === '</score_meta>')
                inScoreMeta = false;
            idx++;
            continue;
        }
        if (tok === '<score_meta>') {
            inScoreMeta = true;
            idx++;
            continue;
        }
        // System boundary
        if (!inTextSpan && tok === '<sys>') {
            commitPendingEvent();
            sysIdx += 1;
            barIdx = 0;
            expectedSysStaves = null;
            inLeadingHeader = true;
            headerStaffDefs = 0;
            headerClefs = 0;
            headerTimes = 0;
            curSysHasFinalBar = false;
            pendingTransposeArgs = 0;
            inPartNameSpan = false;
            afterStaffDef = false;
            afterGroup = false;
            compMode = null;
            resetBarState();
            curBarStart = null;
            curBarHasPartial = false;
            sysEntryTsigStates.set(sysIdx, snapshotTsigState());
            idx++;
            continue;
        }
        // Text spans pause rhythmic tracking
        if (inTextSpan) {
            if (tok === TEXT_SPAN_CLOSE_TOKEN) {
                inTextSpan = false;
                if (inPartNameSpan)
                    inPartNameSpan = false;
            }
            idx++;
            continue;
        }
        // Ignore barlines emitted while still inside leading system header
        if (BAR_CLOSE_TOKENS.has(tok) && inLeadingHeader) {
            idx++;
            continue;
        }
        // Leading header state transitions
        const wasInHeader = inLeadingHeader;
        if (inLeadingHeader) {
            if (pendingTransposeArgs > 0) {
                pendingTransposeArgs -= 1;
            }
            else if (afterStaffDef && (tok.startsWith('lines-') || tok === 'tuning-guitar-std' || tok === 'tuning-lute-ren')) {
                afterStaffDef = false;
            }
            else if (afterGroup && GROUP_SYMBOLS.has(tok)) {
                afterGroup = false;
            }
            else if (compMode === 'time-num' || compMode === 'time-den') {
                // handled below
            }
            else if (isHeaderOnlyToken(tok)) {
                afterStaffDef = tok === '<staff-def>';
                afterGroup = tok === '<group>';
                if (tok === '<staff-def>')
                    headerStaffDefs += 1;
                else if (tok.startsWith('clef-'))
                    headerClefs += 1;
                else if (tok.startsWith('time-') || tok === 'time')
                    headerTimes += 1;
                else if (tok === '<transpose>')
                    pendingTransposeArgs = 2;
                else if (tok === '<part_name>') {
                    inPartNameSpan = true;
                    inTextSpan = true;
                }
            }
            else {
                closeLeadingHeader();
            }
        }
        if (wasInHeader && !inLeadingHeader && curBarStart === null) {
            curBarStart = idx;
        }
        else if (!inLeadingHeader && curBarStart === null) {
            curBarStart = idx;
        }
        // Handle <partial_bar> delimiter
        if (tok === '<partial_bar>') {
            curBarHasPartial = true;
            curBarHasPickup = true;
            if (curBarStart !== null) {
                bars.push({
                    sysIdx,
                    barIdx,
                    tokStart: curBarStart,
                    tokEnd: idx + 1,
                    barTok: tok,
                    nStaves: 1,
                    expectedSysStaves,
                    hasPickup: true,
                    isMultirest: curBarIsMultirest,
                    isFinal: false,
                    isFirstPageBar: totalBars === 0,
                    beatEval: {
                        hasCheckedVoice: false,
                        allExact: false,
                        anyFullOrOver: false,
                        worstAbsDiff: 0.0,
                        worstActual: null,
                        worstExpected: null,
                        worstReason: null,
                    },
                });
            }
            barIdx += 1;
            totalBars += 1;
            resetBarState();
            curBarStart = idx + 1;
            curBarHasPartial = false;
            idx++;
            continue;
        }
        // Text span open
        if (isTextSpanOpenToken(tok)) {
            inTextSpan = true;
            idx++;
            continue;
        }
        // Compositional multi-token parameter parsing (`tup-open A : N`, `time B / T`, `<multirest> N`)
        if (compMode !== null) {
            if (compMode === 'tup-a') {
                if (tok === ':') {
                    compMode = 'tup-n';
                    compN = 0;
                    idx++;
                    continue;
                }
                if (/^\d+$/.test(tok)) {
                    compA = compA === 0 ? Number.parseInt(tok, 10) : compA * 10 + Number.parseInt(tok, 10);
                    idx++;
                    continue;
                }
                compMode = null;
            }
            else if (compMode === 'tup-n') {
                if (/^\d+$/.test(tok)) {
                    compN = Number.parseInt(tok, 10);
                    if (compA > 0 && compN > 0) {
                        pendTupScales.push(makeFrac(compN, compA));
                    }
                    compMode = null;
                    idx++;
                    continue;
                }
                compMode = null;
                // Fall through to process current `tok` as the first token after the tuplet ratio
            }
            else if (compMode === 'time-num') {
                if (tok === '/') {
                    compMode = 'time-den';
                    compN = 0;
                    idx++;
                    continue;
                }
                if (/^\d+$/.test(tok)) {
                    compA = compA === 0 ? Number.parseInt(tok, 10) : compA * 10 + Number.parseInt(tok, 10);
                    idx++;
                    continue;
                }
                compMode = null;
            }
            else if (compMode === 'time-den') {
                if (/^\d+$/.test(tok)) {
                    compN = Number.parseInt(tok, 10);
                    if (compA > 0 && compN > 0) {
                        applyTsig(makeFrac(compA * 4, compN));
                    }
                    compMode = null;
                    idx++;
                    continue;
                }
                compMode = null;
                // Fall through to process current `tok`
            }
            else if (compMode === 'multirest') {
                if (/^\d+$/.test(tok)) {
                    compMode = null;
                    idx++;
                    continue;
                }
                compMode = null;
                // Fall through
            }
        }
        // Handle bar close
        if (BAR_CLOSE_TOKENS.has(tok)) {
            const nStaves = stavesInBar + 1;
            const allStaves = [...curBarCompletedStaves, extractCurrentStaffState()];
            const beatEval = evaluateBarStaves(allStaves, tabStaves, tol);
            const isFinal = tok === 'bar-light-heavy' || curSysHasFinalBar;
            const barStartEff = curBarStart !== null ? curBarStart : idx;
            bars.push({
                sysIdx,
                barIdx,
                tokStart: barStartEff,
                tokEnd: idx + 1,
                barTok: tok,
                nStaves,
                expectedSysStaves,
                hasPickup: Boolean(curBarHasPickup || curBarHasPartial),
                isMultirest: curBarIsMultirest,
                isFinal,
                isFirstPageBar: totalBars === 0,
                beatEval,
            });
            if (tok === 'bar-light-heavy') {
                curSysHasFinalBar = true;
            }
            if (!curBarIsMultirest && expectedSysStaves === null && nStaves >= 1) {
                expectedSysStaves = nStaves;
            }
            barIdx += 1;
            totalBars += 1;
            resetBarState();
            curBarStart = idx + 1;
            curBarHasPartial = false;
            idx++;
            continue;
        }
        // Handle staff separator
        if (tok === '<staff>') {
            curBarCompletedStaves.push(extractCurrentStaffState());
            stavesInBar += 1;
            resetStaffCursors();
            idx++;
            continue;
        }
        // Handle metadata & header tokens inside/before bars
        if (tok === '<pickup>') {
            curBarHasPickup = true;
            idx++;
            continue;
        }
        if (tok === '<multirest>') {
            curBarIsMultirest = true;
            compMode = 'multirest';
            idx++;
            continue;
        }
        if (tok.startsWith('multirest-')) {
            curBarIsMultirest = true;
            idx++;
            continue;
        }
        if (tok.startsWith('clef-')) {
            const stIdx = inLeadingHeader ? Math.max(0, headerClefs - 1) : stavesInBar;
            if (isTabClefToken(tok))
                tabStaves.add(stIdx);
            else
                tabStaves.delete(stIdx);
            idx++;
            continue;
        }
        if (tok === 'time') {
            compMode = 'time-num';
            compA = 0;
            compN = 0;
            idx++;
            continue;
        }
        if (tok.startsWith('time-')) {
            const rat = parseTimeSig(tok);
            if (rat)
                applyTsig(rat);
            idx++;
            continue;
        }
        // Handle voice switches
        const mVoice = VOICE_RE.exec(tok);
        if (mVoice) {
            commitPendingEvent();
            const vNum = Number.parseInt(mVoice[1], 10);
            seg = Math.max(0, vNum - 1);
            ensureVoice(seg);
            idx++;
            continue;
        }
        // Handle tuplet open/close
        if (tok === 'tup-open') {
            commitPendingEvent();
            compMode = 'tup-a';
            compA = 0;
            compN = 0;
            idx++;
            continue;
        }
        const mTup = TUP_COMPACT_RE.exec(tok);
        if (mTup) {
            commitPendingEvent();
            const a = Number.parseInt(mTup[1], 10);
            const b = Number.parseInt(mTup[2], 10);
            if (a > 0 && b > 0) {
                pendTupScales.push(makeFrac(b, a));
            }
            idx++;
            continue;
        }
        if (tok === 'tuplet-stop' || tok === 'tup-close' || tok === 'tup-end') {
            commitPendingEvent();
            ensureVoice(seg);
            if (vscales[seg].length > 0) {
                vscales[seg].pop();
            }
            else if (pendTupScales.length > 0) {
                pendTupScales.pop();
            }
            idx++;
            continue;
        }
        // Handle chord & grace modifiers
        if (tok === 'chord' || tok === '<chord>') {
            commitPendingEvent();
            evChord = true;
            idx++;
            continue;
        }
        if (tok === 'grace' || tok === 'grace-slash') {
            commitPendingEvent();
            evGrace = true;
            idx++;
            continue;
        }
        // Handle full-bar rests / measure repeats
        if (FULL_BAR_REST_TOKENS.has(tok)) {
            commitPendingEvent();
            ensureVoice(seg);
            const tsig = activeTsigForStaff(stavesInBar);
            if (tsig) {
                vcurs[seg] = tsig;
                opened.add(seg);
            }
            idx++;
            continue;
        }
        // Handle shorthand rest tokens (`r4`, `quarter-rest`, etc.)
        if (Object.prototype.hasOwnProperty.call(SHORTHAND_REST_FRAC, tok)) {
            commitPendingEvent();
            drainPendingTuplets();
            evBase = SHORTHAND_REST_FRAC[tok];
            evDots = 0;
            expectOctave = false;
            idx++;
            continue;
        }
        // Handle named durations (`quarter`, `half`, `eighth`, ...)
        if (Object.prototype.hasOwnProperty.call(NAMED_DUR_FRAC, tok)) {
            const keepChord = evChord && evBase === null;
            const keepGrace = evGrace && evBase === null;
            commitPendingEvent();
            drainPendingTuplets();
            evBase = NAMED_DUR_FRAC[tok];
            evDots = 0;
            evChord = keepChord;
            evGrace = keepGrace;
            expectOctave = false;
            idx++;
            continue;
        }
        // Handle pitch step (sets `expectOctave` so immediately following digit is octave, not duration)
        if (PITCH_STEPS.has(tok)) {
            expectOctave = true;
            idx++;
            continue;
        }
        // Handle octave digit after pitch step
        if (expectOctave && OCTAVE_TOKS.has(tok)) {
            expectOctave = false;
            idx++;
            continue;
        }
        // Handle compact numeric durations (`1`, `2`, `4`, `8`, `16`, `32`, `64`, `128`)
        if (!expectOctave && Object.prototype.hasOwnProperty.call(NUMERIC_DUR_FRAC, tok)) {
            const keepChord = evChord && evBase === null;
            const keepGrace = evGrace && evBase === null;
            commitPendingEvent();
            drainPendingTuplets();
            evBase = NUMERIC_DUR_FRAC[tok];
            evDots = 0;
            evChord = keepChord;
            evGrace = keepGrace;
            idx++;
            continue;
        }
        // Handle dots (`dot`, `dot2`, `dot3`)
        if (tok === 'dot') {
            evDots += 1;
            idx++;
            continue;
        }
        if (tok === 'dot2') {
            evDots += 2;
            idx++;
            continue;
        }
        if (tok === 'dot3') {
            evDots += 3;
            idx++;
            continue;
        }
        // Handle `rest` / `<rest>` (attaches to preceding duration, or stays no-op if already set)
        if (tok === 'rest' || tok === '<rest>') {
            expectOctave = false;
            idx++;
            continue;
        }
        // Any other token (articulations, accidentals, ties, slurs, dynamics, etc.)
        idx++;
    }
    return { bars, sysEntryTsigStates };
}
function isBarGenuinelyBroken(bar) {
    if (bar.hasPickup || bar.isMultirest || bar.isFinal)
        return false;
    const be = bar.beatEval;
    if (!be.hasCheckedVoice || be.worstReason === null)
        return false;
    // Exempt legitimate opening anacrusis underfill on bar 0 of the piece
    if (bar.isFirstPageBar && be.worstReason === 'underfill' && !be.anyFullOrOver) {
        return false;
    }
    return true;
}
/**
 * Scan decoded `beKern` tokens system-by-system and bar-by-bar for broken meter bars.
 * Exempts `<pickup>`, `<partial_bar>`, opening bar-0 anacrusis underfill,
 * `<multirest>`, and `bar-light-heavy` final bars.
 */
export function findBrokenMeterBars(tokens, { tol = BEAT_EXACT_TOL } = {}) {
    const { bars } = scanBars(tokens, { tol });
    const broken = [];
    for (let i = 0; i < bars.length; i++) {
        const bar = bars[i];
        if (!isBarGenuinelyBroken(bar))
            continue;
        const be = bar.beatEval;
        if (be.worstReason === null || be.worstActual === null || be.worstExpected === null)
            continue;
        broken.push({
            sysIdx: bar.sysIdx,
            barIdx: bar.barIdx,
            tokStart: bar.tokStart,
            tokEnd: bar.tokEnd,
            actualBeats: be.worstActual,
            expectedBeats: be.worstExpected,
            reason: be.worstReason,
        });
    }
    return broken;
}
// ---------------------------------------------------------------------------
// 3. High-Resolution System-Band Crop (Pure RGBA, Mult-16, Budget-Bounded)
// ---------------------------------------------------------------------------
function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
}
function roundMult16(val, minVal, maxVal) {
    const r = Math.round(val / 16) * 16;
    return clamp(r, minVal, maxVal);
}
function coerceSysYBounds(sysYNorm, imgH, estSpPx) {
    if (Array.isArray(sysYNorm) || ArrayBuffer.isView(sysYNorm)) {
        const arr = sysYNorm;
        if (arr.length >= 2) {
            const y0 = clamp(Number(arr[0]), 0.0, 1.0);
            const y1 = clamp(Number(arr[1]), Math.min(1.0, y0 + 1e-4), 1.0);
            return [y0, y1];
        }
        if (arr.length === 1) {
            const yc = clamp(Number(arr[0]), 0.0, 1.0);
            const halfH = clamp((4.0 * estSpPx) / Math.max(1, imgH), 0.06, 0.25);
            return [Math.max(0.0, yc - halfH), Math.min(1.0, yc + halfH)];
        }
        return [0.0, 1.0];
    }
    const yc = clamp(Number(sysYNorm), 0.0, 1.0);
    const halfH = clamp((4.0 * estSpPx) / Math.max(1, imgH), 0.06, 0.25);
    return [Math.max(0.0, yc - halfH), Math.min(1.0, yc + halfH)];
}
function sysYNormsToBoundsList(sysYNorms, imgH, estSpPx) {
    if (!sysYNorms || sysYNorms.length === 0)
        return [];
    const first = sysYNorms[0];
    if ((Array.isArray(first) || ArrayBuffer.isView(first)) && first.length >= 2) {
        return Array.from(sysYNorms, (item) => coerceSysYBounds(item, imgH, estSpPx));
    }
    const centers = Array.from(sysYNorms, (v) => clamp(Number(v), 0.0, 1.0));
    const n = centers.length;
    const bounds = [];
    for (let k = 0; k < n; k++) {
        const yc = centers[k];
        if (n === 1) {
            bounds.push(coerceSysYBounds(yc, imgH, estSpPx));
            continue;
        }
        const prevGap = k > 0 ? yc - centers[k - 1] : centers[1] - yc;
        const nextGap = k + 1 < n ? centers[k + 1] - yc : yc - centers[k - 1];
        const halfTop = Math.max(0.03, 0.45 * prevGap);
        const halfBot = Math.max(0.03, 0.45 * nextGap);
        const y0 = Math.max(0.0, yc - halfTop);
        const y1 = Math.min(1.0, Math.max(y0 + 1e-4, yc + halfBot));
        bounds.push([y0, y1]);
    }
    return bounds;
}
function computeHighResBandDims(cropW, cropH, { targetSpPx, estSpPx, maxBandW, maxBandH }) {
    const w = Math.max(1, Math.trunc(cropW));
    const h = Math.max(1, Math.trunc(cropH));
    const effMaxW = Math.max(16, Math.floor(maxBandW / 16) * 16);
    const effMaxH = Math.max(16, Math.floor(maxBandH / 16) * 16);
    const areaBudget = Math.max(256, effMaxW * effMaxH);
    const effSp = Number.isFinite(estSpPx) && estSpPx > 0 ? estSpPx : DEFAULT_EST_SP_PX;
    const effTargetSp = Math.max(4.0, Number.isFinite(targetSpPx) ? targetSpPx : DEFAULT_TARGET_SP_PX);
    const sSp = effTargetSp / Math.max(effSp, 1e-3);
    const sW = effMaxW / w;
    const sH = effMaxH / h;
    const sArea = Math.sqrt(areaBudget / (w * h));
    const scale = Math.min(sSp, sW, sH, sArea);
    const rawW = w * scale;
    const rawH = h * scale;
    let targetW = roundMult16(rawW, 16, effMaxW);
    let targetH = roundMult16(rawH, 16, effMaxH);
    while (targetW * targetH > areaBudget && (targetW > 16 || targetH > 16)) {
        const errW = targetW - rawW;
        const errH = targetH - rawH;
        if (targetW > 16 && (targetH <= 16 || errW > errH || (errW === errH && targetW >= targetH))) {
            targetW -= 16;
        }
        else if (targetH > 16) {
            targetH -= 16;
        }
        else {
            break;
        }
    }
    return [targetW, targetH];
}
function resizeRgbaBilinear(src, srcW, srcH, srcY0, cropH, dstW, dstH) {
    void srcH;
    const out = new Uint8ClampedArray(dstW * dstH * 4);
    if (srcW === dstW && cropH === dstH) {
        const byteStart = srcY0 * srcW * 4;
        const byteLen = cropH * srcW * 4;
        out.set(src.subarray(byteStart, byteStart + byteLen));
        return out;
    }
    const scaleX = srcW / dstW;
    const scaleY = cropH / dstH;
    const maxX = srcW - 1;
    const maxY = cropH - 1;
    for (let dy = 0; dy < dstH; dy++) {
        const sy = (dy + 0.5) * scaleY - 0.5;
        const y0 = clamp(Math.floor(sy), 0, maxY);
        const y1 = Math.min(y0 + 1, maxY);
        const wy1 = sy - y0;
        const wy0 = 1.0 - wy1;
        const row0 = (srcY0 + y0) * srcW * 4;
        const row1 = (srcY0 + y1) * srcW * 4;
        const dstRow = dy * dstW * 4;
        for (let dx = 0; dx < dstW; dx++) {
            const sx = (dx + 0.5) * scaleX - 0.5;
            const x0 = clamp(Math.floor(sx), 0, maxX);
            const x1 = Math.min(x0 + 1, maxX);
            const wx1 = sx - x0;
            const wx0 = 1.0 - wx1;
            const w00 = wy0 * wx0;
            const w01 = wy0 * wx1;
            const w10 = wy1 * wx0;
            const w11 = wy1 * wx1;
            const p00 = row0 + x0 * 4;
            const p01 = row0 + x1 * 4;
            const p10 = row1 + x0 * 4;
            const p11 = row1 + x1 * 4;
            const dIdx = dstRow + dx * 4;
            out[dIdx] = Math.round(src[p00] * w00 + src[p01] * w01 + src[p10] * w10 + src[p11] * w11);
            out[dIdx + 1] = Math.round(src[p00 + 1] * w00 + src[p01 + 1] * w01 + src[p10 + 1] * w10 + src[p11 + 1] * w11);
            out[dIdx + 2] = Math.round(src[p00 + 2] * w00 + src[p01 + 2] * w01 + src[p10 + 2] * w10 + src[p11 + 2] * w11);
            out[dIdx + 3] = Math.round(src[p00 + 3] * w00 + src[p01 + 3] * w01 + src[p10 + 3] * w10 + src[p11 + 3] * w11);
        }
    }
    return out;
}
/**
 * Crop padded `[y0 - pad, y1 + pad]` system band from a native RGBA buffer and
 * scale toward `targetSpPx` in multiples of 16 within `[maxBandW, maxBandH]`.
 */
export function cropSystemBandHighRes(rgba, width, height, sysYNorm, { targetSpPx = DEFAULT_TARGET_SP_PX, estSpPx = DEFAULT_EST_SP_PX, maxBandW = DEFAULT_MAX_BAND_W, maxBandH = DEFAULT_MAX_BAND_H, } = {}) {
    const wNat = Math.trunc(width);
    const hNat = Math.trunc(height);
    if (!rgba || wNat <= 0 || hNat <= 0 || rgba.length < wNat * hNat * 4) {
        throw new RangeError(`Invalid native RGBA buffer (${wNat}x${hNat}, len=${rgba ? rgba.length : 0})`);
    }
    const effSp = Number.isFinite(estSpPx) && estSpPx > 0 ? estSpPx : DEFAULT_EST_SP_PX;
    const [y0Raw, y1Raw] = coerceSysYBounds(sysYNorm, hNat, effSp);
    const bandPxH = Math.max(1, Math.round((y1Raw - y0Raw) * hNat));
    const padPx = Math.max(Math.round(2.5 * effSp), Math.round(0.10 * bandPxH), 8);
    const py0 = clamp(Math.floor(y0Raw * hNat) - padPx, 0, hNat - 1);
    const py1 = clamp(Math.ceil(y1Raw * hNat) + padPx, py0 + 1, hNat);
    const yRangeNorm = [py0 / hNat, py1 / hNat];
    const cropH = py1 - py0;
    const cropW = wNat;
    const [targetW, targetH] = computeHighResBandDims(cropW, cropH, {
        targetSpPx,
        estSpPx: effSp,
        maxBandW,
        maxBandH,
    });
    const outRgba = resizeRgbaBilinear(rgba, wNat, hNat, py0, cropH, targetW, targetH);
    return {
        rgba: outRgba,
        width: targetW,
        height: targetH,
        yRangeNorm,
    };
}
// ---------------------------------------------------------------------------
// 4. Single-Bar Safe Splice & Grouped High-Res Repair Orchestrator
// ---------------------------------------------------------------------------
/**
 * Splice ONLY `(sysIdx, barIdx)` from `repairedSysTokens` into `origTokens`.
 *
 * Accepts iff:
 *  1. Matching `barIdx` exists in `repairedSysTokens` (system 0, inheriting active
 *     time-signature state entering `sysIdx`).
 *  2. Candidate bar is non-pickup, non-multirest, and every non-tab staff/voice
 *     sums to `expectedBeats` within `1e-4`.
 *  3. Staff count (`nStaves`) matches the original bar.
 *  4. Post-splice whole-page scan confirms `(sysIdx, barIdx)` is exact and zero
 *     previously valid sibling bars break.
 */
export function spliceRepairedBar(origTokens, sysIdx, barIdx, repairedSysTokens, { tol = BEAT_EXACT_TOL } = {}) {
    const origList = coerceTokens(origTokens);
    let repList = coerceTokens(repairedSysTokens);
    if (origList.length === 0 || repList.length === 0) {
        return { tokens: origList, spliced: false };
    }
    let stripLead = 0;
    while (stripLead < repList.length && repList[stripLead] === '<sys>') {
        stripLead++;
    }
    if (stripLead > 0)
        repList = repList.slice(stripLead);
    if (repList.length === 0) {
        return { tokens: origList, spliced: false };
    }
    const sIdx = Math.trunc(sysIdx);
    const bIdx = Math.trunc(barIdx);
    const { bars: origBars, sysEntryTsigStates } = scanBars(origList, { tol });
    const origTarget = origBars.find((b) => b.sysIdx === sIdx && b.barIdx === bIdx);
    if (!origTarget) {
        return { tokens: origList, spliced: false };
    }
    const sysTsigState = sysEntryTsigStates.get(sIdx) ?? null;
    const { bars: repBars } = scanBars(repList, { initialTsigState: sysTsigState, tol });
    const repTarget = repBars.find((b) => b.sysIdx === 0 && b.barIdx === bIdx);
    if (!repTarget) {
        return { tokens: origList, spliced: false };
    }
    if (repTarget.hasPickup || repTarget.isMultirest) {
        return { tokens: origList, spliced: false };
    }
    if (!repTarget.beatEval.allExact) {
        return { tokens: origList, spliced: false };
    }
    const expectedStaves = origTarget.nStaves;
    if (repTarget.nStaves !== expectedStaves) {
        return { tokens: origList, spliced: false };
    }
    if (origTarget.expectedSysStaves !== null &&
        origTarget.expectedSysStaves === expectedStaves &&
        repTarget.nStaves !== origTarget.expectedSysStaves) {
        return { tokens: origList, spliced: false };
    }
    const repBarToks = repList.slice(repTarget.tokStart, repTarget.tokEnd);
    if (repBarToks.length === 0) {
        return { tokens: origList, spliced: false };
    }
    const candidate = [
        ...origList.slice(0, origTarget.tokStart),
        ...repBarToks,
        ...origList.slice(origTarget.tokEnd),
    ];
    // Whole-page post-splice safety gate
    const { bars: candBars } = scanBars(candidate, { tol });
    const candTarget = candBars.find((b) => b.sysIdx === sIdx && b.barIdx === bIdx);
    if (!candTarget || !candTarget.beatEval.allExact || candTarget.nStaves !== expectedStaves) {
        return { tokens: origList, spliced: false };
    }
    const candValidKeys = new Set();
    for (let i = 0; i < candBars.length; i++) {
        const b = candBars[i];
        if (b.beatEval.allExact) {
            candValidKeys.add(`${b.sysIdx}:${b.barIdx}`);
        }
    }
    for (let i = 0; i < origBars.length; i++) {
        const b = origBars[i];
        if (b.beatEval.allExact && !(b.sysIdx === sIdx && b.barIdx === bIdx)) {
            if (!candValidKeys.has(`${b.sysIdx}:${b.barIdx}`)) {
                return { tokens: origList, spliced: false };
            }
        }
    }
    return { tokens: candidate, spliced: true };
}
function coerceDecodedBandTokens(rawRes) {
    if (!rawRes)
        return [];
    if (typeof rawRes === 'object' && !Array.isArray(rawRes) && 'tokens' in rawRes) {
        return coerceTokens(rawRes.tokens);
    }
    return coerceTokens(rawRes);
}
/**
 * Repair broken-meter bars via targeted high-res single-system crops.
 * Fast no-op when `0` broken bars are found. Groups broken bars by `sysIdx`
 * so each affected system triggers at most 1 crop + 1 `decodeBandFn` call.
 */
export async function repairBrokenBarsHighRes(origTokens, nativeImg, sysYNorms, decodeBandFn, { estSpPx = DEFAULT_EST_SP_PX, targetSpPx = DEFAULT_TARGET_SP_PX, maxBandW = DEFAULT_MAX_BAND_W, maxBandH = DEFAULT_MAX_BAND_H, maxRepairsPerPage = DEFAULT_MAX_REPAIRS_PER_PAGE, tol = BEAT_EXACT_TOL, } = {}) {
    let curTokens = coerceTokens(origTokens);
    const brokenBars = findBrokenMeterBars(curTokens, { tol });
    const stats = {
        brokenFound: brokenBars.length,
        barsRepaired: 0,
        decodeCalls: 0,
        systemsCropped: 0,
        barsRejected: 0,
    };
    const cap = Math.max(0, Math.trunc(maxRepairsPerPage));
    if (brokenBars.length === 0 ||
        cap <= 0 ||
        !nativeImg ||
        !nativeImg.rgba ||
        !sysYNorms ||
        sysYNorms.length === 0 ||
        typeof decodeBandFn !== 'function') {
        return { tokens: curTokens, stats };
    }
    const boundsList = sysYNormsToBoundsList(sysYNorms, nativeImg.height, estSpPx);
    const eligible = brokenBars.filter((b) => b.sysIdx >= 0 && b.sysIdx < boundsList.length);
    const targetBars = eligible.slice(0, cap);
    if (targetBars.length === 0) {
        return { tokens: curTokens, stats };
    }
    // Group by sysIdx preserving first-seen order (1 crop + 1 decode per system)
    const barsBySys = new Map();
    for (let i = 0; i < targetBars.length; i++) {
        const b = targetBars[i];
        let list = barsBySys.get(b.sysIdx);
        if (!list) {
            list = [];
            barsBySys.set(b.sysIdx, list);
        }
        list.push(b);
    }
    for (const [sIdx, sysBars] of barsBySys.entries()) {
        const band = cropSystemBandHighRes(nativeImg.rgba, nativeImg.width, nativeImg.height, boundsList[sIdx], { targetSpPx, estSpPx, maxBandW, maxBandH });
        stats.systemsCropped += 1;
        const rawOut = await decodeBandFn(band, {
            yRangeNorm: band.yRangeNorm,
            scaleId: 1,
            sysIdx: sIdx,
        });
        stats.decodeCalls += 1;
        const repairedSysTokens = coerceDecodedBandTokens(rawOut);
        for (let i = 0; i < sysBars.length; i++) {
            const b = sysBars[i];
            const { tokens: nextTokens, spliced } = spliceRepairedBar(curTokens, sIdx, b.barIdx, repairedSysTokens, { tol });
            if (spliced) {
                curTokens = nextTokens;
                stats.barsRepaired += 1;
            }
            else {
                stats.barsRejected += 1;
            }
        }
    }
    return { tokens: curTokens, stats };
}
// ---------------------------------------------------------------------------
// 5. Post-Decode Sanitizer (`bar-light-heavy` loop truncation + `<sys_lyr>` guards)
// ---------------------------------------------------------------------------
const NORM_BAR_STRIP_EXACT = new Set([
    '<part>', '<staff-def>', '<group>', '<staff-hidden>',
    'tuning-guitar-std', 'tuning-lute-ren',
    'brace', 'bracket', 'barline', 'square', 'line', 'none',
]);
function hasNoteContent(toks) {
    for (let i = 0; i < toks.length; i++) {
        const t = toks[i];
        if (PITCH_STEPS.has(t) || t === 'unpitched' || t.startsWith('nh-'))
            return true;
    }
    return false;
}
function normalizeBarRhythmToks(toks) {
    const out = [];
    let skipN = 0;
    let afterStaffDef = false;
    let inTxt = false;
    for (let i = 0; i < toks.length; i++) {
        const tok = toks[i];
        if (inTxt) {
            if (tok === TEXT_SPAN_CLOSE_TOKEN)
                inTxt = false;
            continue;
        }
        if (isTextSpanOpenToken(tok)) {
            inTxt = true;
            afterStaffDef = false;
            continue;
        }
        if (skipN > 0) {
            skipN--;
            continue;
        }
        if (tok === '<transpose>') {
            skipN = 2;
            afterStaffDef = false;
            continue;
        }
        if (tok === '<staff-def>') {
            afterStaffDef = true;
            continue;
        }
        if (afterStaffDef && (tok.startsWith('lines-') || tok === 'tuning-guitar-std' || tok === 'tuning-lute-ren')) {
            afterStaffDef = false;
            continue;
        }
        afterStaffDef = false;
        if (NORM_BAR_STRIP_EXACT.has(tok) ||
            tok.startsWith('<schema:') ||
            tok.startsWith('clef-') ||
            tok.startsWith('key') ||
            tok.startsWith('time-') ||
            tok.startsWith('lines-')) {
            continue;
        }
        if (BAR_CLOSE_TOKENS.has(tok))
            out.push('bar');
        else
            out.push(tok);
    }
    return out.join(' ');
}
function parseSysLyrTagVerse(openTok) {
    if (!openTok || !openTok.startsWith('<sys_lyr:') || !openTok.endsWith('>'))
        return null;
    let inner = openTok.slice('<sys_lyr:'.length, -1).trim();
    if (inner.startsWith('v='))
        inner = inner.slice(2);
    else if (inner.startsWith('v'))
        inner = inner.slice(1);
    if (/^\d+$/.test(inner)) {
        const v = Number.parseInt(inner, 10);
        return v >= 1 ? v : null;
    }
    return null;
}
function extractSysLyrVerse(openTok, words) {
    const tagV = parseSysLyrTagVerse(openTok);
    if (tagV !== null)
        return tagV;
    for (let i = 0; i < words.length; i++) {
        const w = words[i];
        const mv = SYS_LYR_VERSE_RE.exec(w);
        if (mv)
            return Number.parseInt(mv[1], 10);
        if (w.startsWith('@'))
            break;
    }
    return null;
}
function bareMonotonicOnsetRunStart(words, minRun = 8) {
    const req = Math.max(3, Math.trunc(minRun));
    let runStart = null;
    let prevVal = null;
    let runLen = 0;
    for (let i = 0; i < words.length; i++) {
        const tok = words[i];
        if (SYS_LYR_VERSE_RE.test(tok)) {
            runStart = null;
            prevVal = null;
            runLen = 0;
            continue;
        }
        const m = SYS_LYR_ONSET_RE.exec(tok);
        if (m) {
            const val = Number.parseInt(m[1], 10);
            if (prevVal !== null && val === prevVal + 1) {
                runLen += 1;
            }
            else {
                runStart = i;
                runLen = 1;
            }
            prevVal = val;
            if (runLen >= req && runStart !== null) {
                return runStart;
            }
        }
        else {
            runStart = null;
            prevVal = null;
            runLen = 0;
        }
    }
    return null;
}
function trimSysLyrWords(words, { maxNoteCount = null, maxBareMonotonicRun = 8 } = {}) {
    const nLim = maxNoteCount !== null && maxNoteCount > 0 ? Math.trunc(maxNoteCount) : null;
    const hadAnchors = words.some((w) => SYS_LYR_ONSET_RE.test(w));
    let kept = [];
    let trimmed = false;
    for (let i = 0; i < words.length; i++) {
        const w = words[i];
        const m = SYS_LYR_ONSET_RE.exec(w);
        if (m) {
            const nVal = Number.parseInt(m[1], 10);
            if (nLim !== null && nVal >= nLim) {
                trimmed = true;
                break;
            }
        }
        kept.push(w);
    }
    if (maxBareMonotonicRun > 0) {
        const runStart = bareMonotonicOnsetRunStart(kept, maxBareMonotonicRun);
        if (runStart !== null) {
            kept = kept.slice(0, runStart);
            trimmed = true;
        }
    }
    const hasKeptAnchors = kept.some((w) => SYS_LYR_ONSET_RE.test(w));
    const strippedAllAnchors = Boolean(hadAnchors && !hasKeptAnchors);
    return { kept, trimmed, strippedAllAnchors };
}
/**
 * Truncate hallucinated post-`bar-light-heavy` trailing bars (2+ identical or rest bars,
 * or 1-bar repeat spam) within a single system's token slice.
 */
function sanitizeSystemPostFinalLoop(sysToks) {
    let finalBarIdx = -1;
    let inTxt = false;
    for (let i = 0; i < sysToks.length; i++) {
        const t = sysToks[i];
        if (inTxt) {
            if (t === TEXT_SPAN_CLOSE_TOKEN)
                inTxt = false;
            continue;
        }
        if (isTextSpanOpenToken(t)) {
            inTxt = true;
            continue;
        }
        if (t === 'bar-light-heavy') {
            finalBarIdx = i;
            break;
        }
    }
    if (finalBarIdx < 0 || finalBarIdx === sysToks.length - 1) {
        return { tokens: sysToks, truncated: false };
    }
    // Collect bars after `bar-light-heavy` (skipping Layer-3 text spans that legitimately follow)
    const postBars = [];
    let curBar = [];
    let firstPostMusicIdx = -1;
    inTxt = false;
    for (let i = finalBarIdx + 1; i < sysToks.length; i++) {
        const t = sysToks[i];
        if (inTxt) {
            if (t === TEXT_SPAN_CLOSE_TOKEN)
                inTxt = false;
            continue;
        }
        if (isTextSpanOpenToken(t)) {
            inTxt = true;
            continue;
        }
        if (firstPostMusicIdx < 0)
            firstPostMusicIdx = i;
        curBar.push(t);
        if (BAR_CLOSE_TOKENS.has(t)) {
            postBars.push(curBar);
            curBar = [];
        }
    }
    if (postBars.length < 2) {
        return { tokens: sysToks, truncated: false };
    }
    // Check post_final_bar_loop: >=2 rest-only bars OR any duplicate normalized bar among postBars
    let restBars = 0;
    const seenNorm = new Set();
    let isLoop = false;
    for (let i = 0; i < postBars.length; i++) {
        const b = postBars[i];
        if (!hasNoteContent(b)) {
            restBars += 1;
            if (restBars >= 2) {
                isLoop = true;
                break;
            }
        }
        const norm = normalizeBarRhythmToks(b);
        if (norm.length > 0 && seenNorm.has(norm)) {
            isLoop = true;
            break;
        }
        if (norm.length > 0)
            seenNorm.add(norm);
    }
    if (!isLoop) {
        return { tokens: sysToks, truncated: false };
    }
    const cutIdx = firstPostMusicIdx > finalBarIdx ? firstPostMusicIdx : finalBarIdx + 1;
    return { tokens: sysToks.slice(0, cutIdx), truncated: true };
}
/**
 * Sanitize `<sys_lyr>` spans within a single system:
 *  - hard `@nidx < curSysNoteCount` OOB trim
 *  - same-system duplicate `v=N` verse dedup
 *  - bare monotonic `@0 @1 @2 ...` counting-loop trim
 */
function sanitizeSystemLyrics(sysToks, { maxBareMonotonicRun = 8 } = {}) {
    // First pass: count noteheads in this system (outside text spans)
    let curSysNoteCount = 0;
    let inTxt = false;
    for (let i = 0; i < sysToks.length; i++) {
        const t = sysToks[i];
        if (inTxt) {
            if (t === TEXT_SPAN_CLOSE_TOKEN)
                inTxt = false;
            continue;
        }
        if (isTextSpanOpenToken(t)) {
            inTxt = true;
            continue;
        }
        if (PITCH_STEPS.has(t) || t === 'unpitched') {
            curSysNoteCount += 1;
        }
    }
    const out = [];
    const versesSeen = new Set();
    const payloadsSeen = new Set();
    let spansDropped = 0;
    let spansTrimmed = 0;
    let dupVersesDropped = 0;
    let i = 0;
    const n = sysToks.length;
    while (i < n) {
        const tok = sysToks[i];
        if (!isSysLyrOpenTag(tok)) {
            out.push(tok);
            i++;
            continue;
        }
        // Locate matching `</text_span>`
        let end = i + 1;
        while (end < n && sysToks[end] !== TEXT_SPAN_CLOSE_TOKEN) {
            end++;
        }
        const hasClose = end < n && sysToks[end] === TEXT_SPAN_CLOSE_TOKEN;
        const rawPayload = sysToks.slice(i + 1, end);
        // Support both token-per-word and single combined whitespace-joined string payload
        const words = [];
        for (let k = 0; k < rawPayload.length; k++) {
            const piece = rawPayload[k].trim();
            if (!piece)
                continue;
            const parts = piece.split(/\s+/);
            for (let p = 0; p < parts.length; p++) {
                if (parts[p])
                    words.push(parts[p]);
            }
        }
        const verse = extractSysLyrVerse(tok, words);
        if (verse !== null && versesSeen.has(verse)) {
            spansDropped += 1;
            dupVersesDropped += 1;
            i = hasClose ? end + 1 : end;
            continue;
        }
        const { kept, trimmed, strippedAllAnchors } = trimSysLyrWords(words, {
            maxNoteCount: curSysNoteCount > 0 ? curSysNoteCount : null,
            maxBareMonotonicRun,
        });
        if (strippedAllAnchors || kept.length === 0) {
            spansDropped += 1;
            i = hasClose ? end + 1 : end;
            continue;
        }
        const normPayload = kept.join(' ');
        const hasAnchor = kept.some((w) => SYS_LYR_ONSET_RE.test(w));
        if (hasAnchor && payloadsSeen.has(normPayload)) {
            spansDropped += 1;
            i = hasClose ? end + 1 : end;
            continue;
        }
        if (verse !== null)
            versesSeen.add(verse);
        payloadsSeen.add(normPayload);
        if (trimmed)
            spansTrimmed += 1;
        out.push(tok);
        for (let k = 0; k < kept.length; k++) {
            out.push(kept[k]);
        }
        if (hasClose)
            out.push(TEXT_SPAN_CLOSE_TOKEN);
        i = hasClose ? end + 1 : end;
    }
    return {
        tokens: out,
        spansDropped,
        spansTrimmed,
        dupVersesDropped,
    };
}
/**
 * Fast deterministic post-decode repair for decoded `beKern` token streams:
 *  1. Post-`bar-light-heavy` hallucinated-loop truncation (trims trailing `loop_1bar`
 *     or rest-bar spam after final double-barline within each system).
 *  2. `<sys_lyr>` hard `@nidx < curSysNoteCount` OOB trim, same-system duplicate
 *     `v=N` verse dedup, and bare monotonic `@0 @1 @2 ...` counting-loop trim.
 */
export function sanitizeDecodedBekernTokens(tokens, { maxBareMonotonicRun = 8 } = {}) {
    const tokList = coerceTokens(tokens);
    const stats = {
        postFinalTruncated: 0,
        sysLyrSpansDropped: 0,
        sysLyrSpansTrimmed: 0,
        dupVersesDropped: 0,
    };
    if (tokList.length === 0) {
        return { tokens: [], stats };
    }
    // Split by `<sys>` (ignoring `<sys>` inside text spans, though `<sys>` is never valid there)
    const systems = [];
    let cur = [];
    for (let i = 0; i < tokList.length; i++) {
        const t = tokList[i];
        if (t === '<sys>') {
            systems.push(cur);
            cur = [];
        }
        else {
            cur.push(t);
        }
    }
    systems.push(cur);
    const out = [];
    for (let s = 0; s < systems.length; s++) {
        if (s > 0)
            out.push('<sys>');
        const { tokens: afterFinal, truncated } = sanitizeSystemPostFinalLoop(systems[s]);
        if (truncated)
            stats.postFinalTruncated += 1;
        const lyrRes = sanitizeSystemLyrics(afterFinal, { maxBareMonotonicRun });
        stats.sysLyrSpansDropped += lyrRes.spansDropped;
        stats.sysLyrSpansTrimmed += lyrRes.spansTrimmed;
        stats.dupVersesDropped += lyrRes.dupVersesDropped;
        for (let k = 0; k < lyrRes.tokens.length; k++) {
            out.push(lyrRes.tokens[k]);
        }
    }
    return { tokens: out, stats };
}
