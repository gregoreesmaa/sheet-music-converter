/**
 * Dedicated ES module Web Worker for Sheet Music Converter.
 *
 * Offloads ALL heavy compute off the UI thread so animations, progress bars,
 * and Cancel remain 60fps responsive:
 *   - onnxruntime-web (WebGPU / multi-threaded WASM)
 *   - UniOMR encoder + KV-cached autoregressive decoder
 *   - mscz-rs WebAssembly compiler (bekern+ -> .mscz + .musicxml)
 */
import { initMsczWasm, bekernToMscz, bekernToMusicXml, bekernToMsczAndMusicXml, bekernToMsczAndMusicXmlLenient, musicXmlToMscz, validateBekernSyntax, } from './wasm/mscz_wasm.js';
import { selectV2Target, runV2DynamicDecodeLoop, runV2NpuStaticDecodeLoop, detectRepetitionLoop, computeSafeWebGpuMaxDim, assertQuantSupported, copyFp16RawBits, npuHostRouteAndPool, } from './v2_runtime.js';
import { filterAllRestSystems, isBarlineToken, stripSysLyrTextTokens, truncateDuplicateTrailingSystems, } from './decode_guards.js';
import { runTextSpanDecodeLoop, isTextSpanOpenToken as isTextOpenToken, TEXT_SPAN_CLOSE_TOKEN, } from './text_decoder_runtime.js';
import { shouldForwardClientLog } from './log_filter.js';
import { buildStagePayload } from './stage_log.js';
import { fetchModelArtifact, deleteModelArtifact, fetchModelExternalDataHandle, } from './model_store.js';
import { aggregateMeasureConfidence } from './confidence_overlay.js';
import { BarAnchorMonitor, runBarKvRewind, remainingBeatForbiddenIds } from './bar_kv_rewind.js';
import { decodeProseLayoutOutputs, emitOcrRegions, extractCleanOcrCrop } from './ocr_regions.js';
import { buildCtcDict, runPageOcr, refineBekernWithOcrJs } from './ocr_engine.js';
import { splitAndStitchPacketPages } from './packet_splitter.js';
import { planTwoModeBands, slicePrevStateForBand, stitchModeABands, stitchModeBBands, } from './band_tiler.js';
import { estimateStaffSpacePx, computeEffectiveSp, runTwoGearDecode, } from './two_gear.js';
import { repairBrokenBarsHighRes, sanitizeDecodedBekernTokens, } from './bar_repair.js';
export { decodeProseLayoutOutputs, emitOcrRegions, extractCleanOcrCrop, splitAndStitchPacketPages, planTwoModeBands, slicePrevStateForBand, stitchModeABands, stitchModeBBands, npuHostRouteAndPool, };
function getWorkerSelf() {
    return typeof self !== 'undefined'
        ? self
        : undefined;
}
const ORT_LOCAL_BASE = './vendor/ort/';
// Override hook: set `self.__ORT_MODULE_URL__` before worker init to load an alternate ORT build.
function resolveOrtModuleUrl() {
    const workerSelf = getWorkerSelf();
    if (workerSelf && workerSelf.__ORT_MODULE_URL__) {
        return String(workerSelf.__ORT_MODULE_URL__);
    }
    return `${ORT_LOCAL_BASE}ort.webgpu.min.mjs`;
}
// --- Crude Rollbar-like worker error & console forwarder (POST /__log) ---
function sendWorkerLog(level, msg, extra = null) {
    try {
        if (typeof fetch !== 'function' || typeof self === 'undefined')
            return;
        const body = JSON.stringify({ level, src: 'worker', msg: String(msg ?? '').slice(0, 4000), extra: extra || undefined });
        fetch('/__log', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body }).catch(() => { });
    }
    catch (_) { }
}
// POST a structured init/decode stage line to /__log (direct sendWorkerLog call,
// so the log_filter.js benign-warning rules do not apply — stage lines always forward).
function sendStageLog(stage, extra = null) {
    try {
        const p = buildStagePayload(stage, extra || {});
        sendWorkerLog(p.level, p.msg, p.extra);
    }
    catch (_) { }
}
{
    const workerSelf = getWorkerSelf();
    if (workerSelf && typeof workerSelf.addEventListener === 'function') {
        for (const lvl of ['error', 'warn']) {
            const orig = console[lvl].bind(console);
            console[lvl] = (...args) => {
                orig(...args);
                const text = args.map((a) => (a instanceof Error ? `${a.name}: ${a.message}\n${a.stack || ''}` : String(a))).join(' ');
                if (shouldForwardClientLog(text))
                    sendWorkerLog(lvl, text);
            };
        }
        workerSelf.addEventListener('error', (ev) => {
            const errObj = ev.error;
            sendWorkerLog('error', ev.message || 'worker.error', { filename: ev.filename, lineno: ev.lineno, stack: errObj?.stack });
        });
        workerSelf.addEventListener('unhandledrejection', (ev) => {
            const r = ev.reason;
            const stack = r instanceof Error
                ? r.stack
                : (r && typeof r === 'object' && 'stack' in r ? r.stack : undefined);
            sendWorkerLog('error', r instanceof Error ? `${r.name}: ${r.message}` : String(r), { type: 'unhandledrejection', stack });
        });
    }
}
const DEFAULT_MAX_TOKENS = 4096;
// ---------------------------------------------------------------------------
// Bekern+ FSA grammar mask (mirrors tmp-train/mvd/grammar.py & mscz-rs)
// ---------------------------------------------------------------------------
const CLS_SPECIAL = 1 << 0;
const CLS_EOS = 1 << 1;
const CLS_SYS = 1 << 2;
const CLS_HEADER = 1 << 3;
const CLS_BAR_CLOSE = 1 << 4;
const CLS_BAR_LEFT = 1 << 5;
const CLS_VOICE = 1 << 6;
const CLS_TUPLET_START = 1 << 7;
const CLS_TUPLET_STOP = 1 << 8;
const CLS_DYN_HAIR = 1 << 9;
const CLS_GRACE = 1 << 10;
const CLS_CHORD = 1 << 11;
const CLS_DUR = 1 << 12;
const CLS_REST = 1 << 13;
const CLS_BAR_REST = 1 << 14;
const CLS_STEP = 1 << 15;
const CLS_OCT = 1 << 16;
const CLS_ALTER = 1 << 17;
const CLS_DOT = 1 << 18;
const CLS_MOD = 1 << 19;
const CLS_TIE = 1 << 20;
// bekern v2 compositional grammar classes (bits 21..25, staying within 0..30)
const CLS_TIME_KW = 1 << 21; // 'time'
const CLS_TUPLET_KW = 1 << 22; // 'tuplet-start'
const CLS_TUP_OPEN = 1 << 26; // 'tup-open' (bekern+ bracket form)
const CLS_TUP_CLOSE = 1 << 27; // 'tup-close'
const CLS_STAFF = 1 << 28; // '<staff>' separator
const CLS_SLASH = 1 << 23; // '/'
const CLS_DIGIT = 1 << 24; // '0'..'9'
const CLS_MULTIREST = 1 << 25; // 'multi-rest'
const FSA_HEADER = 0;
const FSA_BODY = 1;
const FSA_NEED_DUR_NOTE = 2; // after chord or grace
const FSA_NEED_DUR_REST = 3; // after rest
const FSA_NEED_STEP = 4; // after pitched duration
const FSA_NEED_OCT = 5; // after pitch step A..G
const FSA_PITCH_TAIL = 6; // after octave
const FSA_REST_TAIL = 7; // after rest + duration
const FSA_COMP = 8; // v2 compositional sub-state (dispatched via compState)
const COMP_NONE = 0;
const COMP_TIME_NUM = 1; // after 'time', reading numerator digits -> '/'
const COMP_TIME_DEN = 2; // after 'time <N> /', reading denominator digits
const COMP_TUPLET_A = 3; // after 'tuplet-start', reading actual digits -> '/'
const COMP_TUPLET_N = 4; // after 'tuplet-start <A> /', reading normal digits
const COMP_MULTIREST = 5; // after 'multi-rest', reading bar-count digits -> bar
const COMP_TUPOPEN_A = 6; // after 'tup-open', reading actual digits -> '/'
const COMP_TUPOPEN_N = 7; // after 'tup-open <A> /', reading normal digits
const MAX_CHORDS_PER_ONSET = 8;
const MAX_CONSECUTIVE_GRACE = 8;
const MAX_DOTS_PER_EVENT = 3;
// Mirrors of grammar.py anti-loop caps (PrefixState parity).
const MAX_CONSEC_DIR_TOKENS = 3;
const MAX_STAVES_PER_BAR = 24;
const DEFAULT_MAX_TUPLET_DEPTH = 1;
const DUR_SET = new Set(['breve', 'whole', 'half', 'quarter', 'eighth', '16th', '32nd', '64th', '128th']);
const STEP_SET = new Set(['A', 'B', 'C', 'D', 'E', 'F', 'G']);
const OCT_SET = new Set(['-1', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9']);
const DIGIT_SET = new Set(['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']);
const TIME_DEN_DIGIT_SET = new Set(['1', '2', '3', '4', '6', '8']);
const ALTER_SET = new Set(['a-2', 'a-1', 'a1', 'a2']);
const MOD_SET = new Set(['slur-start', 'slur-stop', 'stacc', 'accent', 'tenuto', 'fermata', 'art-arpeggiate', 'art-trill', 'art-tremolo', 'art-mordent', 'art-turn', 'art-staccatissimo', 'art-up-bow', 'art-down-bow', 'art-soft-accent', 'cue', 'xstaff-up', 'xstaff-down']);
const TIE_SET = new Set(['tie-start', 'tie-stop']);
const BAR_CLOSE_SET = new Set(['bar', 'bar-light-heavy', 'bar-repeat-right', 'bar-double']);
const DYN_SET = new Set(['dyn-pp', 'dyn-p', 'dyn-mp', 'dyn-mf', 'dyn-f', 'dyn-ff', 'dyn-ppp', 'dyn-fff', 'dyn-fp', 'dyn-sf', 'dyn-sfz', 'dyn-sfp', 'dyn-fz', 'dyn-rfz', 'dyn-sffz']);
const HAIRPIN_SET = new Set(['hairpin-cresc-start', 'hairpin-dim-start', 'hairpin-stop']);
// bekern+ span directions (mirror of Python DIR_TOKENS minus BAR_LEFT, which
// keeps its own CLS_BAR_LEFT): ottava spans + volta brackets.
const OTTAVA_SET = new Set(['ottava-8va', 'ottava-8vb', 'ottava-stop']);
const VOLTA_SET = new Set(['volta-1', 'volta-2']);
function isValidClef(t) {
    if (!t.startsWith('clef-'))
        return false;
    const parts = t.slice(5).split('-');
    if (parts.length < 2 || parts.length > 3)
        return false;
    if (!parts[0] || parts[0].length !== 1)
        return false;
    if (!/^\d+$/.test(parts[1]))
        return false;
    if (parts.length === 3 && parts[2] !== '8vb' && parts[2] !== '8va')
        return false;
    return true;
}
function isValidKey(t) {
    return /^key[+-]?\d+$/.test(t);
}
function isValidTime(t) {
    const m = /^time-(\d+)-(\d+)$/.exec(t);
    return Boolean(m && Number(m[1]) > 0 && Number(m[2]) > 0);
}
function parseVoiceNum(t) {
    if (!t.startsWith('voice-'))
        return 0;
    const n = Number(t.slice(6));
    return Number.isInteger(n) && n >= 1 ? n : 0;
}
function isValidTupletStart(t) {
    const m = /^tuplet-start-(\d+)-(\d+)$/.exec(t);
    return Boolean(m && Number(m[1]) > 0 && Number(m[2]) > 0);
}
function classifyBekernToken(tok) {
    if (tok === '<pad>' || tok === '<bos>')
        return CLS_SPECIAL;
    if (tok === '<eos>')
        return CLS_EOS;
    if (tok === '<sys>')
        return CLS_SYS;
    if (isValidClef(tok) || isValidKey(tok) || isValidTime(tok))
        return CLS_HEADER;
    if (tok === 'time')
        return CLS_TIME_KW;
    if (BAR_CLOSE_SET.has(tok))
        return CLS_BAR_CLOSE;
    if (tok === 'bar-repeat-left')
        return CLS_BAR_LEFT;
    if (parseVoiceNum(tok) > 0)
        return CLS_VOICE;
    if (isValidTupletStart(tok))
        return CLS_TUPLET_START;
    if (tok === 'tuplet-start')
        return CLS_TUPLET_KW;
    if (tok === 'tuplet-stop')
        return CLS_TUPLET_STOP;
    if (tok === 'tup-open')
        return CLS_TUP_OPEN;
    if (tok === 'tup-close')
        return CLS_TUP_CLOSE;
    if (tok === '<staff>')
        return CLS_STAFF;
    if (OTTAVA_SET.has(tok) || VOLTA_SET.has(tok))
        return CLS_DYN_HAIR;
    if (tok === '/')
        return CLS_SLASH;
    if (tok === 'multi-rest')
        return CLS_MULTIREST;
    if (DYN_SET.has(tok) || HAIRPIN_SET.has(tok))
        return CLS_DYN_HAIR;
    if (tok === 'grace')
        return CLS_GRACE;
    if (tok === 'chord')
        return CLS_CHORD;
    if (DUR_SET.has(tok))
        return CLS_DUR;
    if (tok === 'rest')
        return CLS_REST;
    if (tok === 'bar-rest')
        return CLS_BAR_REST;
    if (STEP_SET.has(tok))
        return CLS_STEP;
    if (OCT_SET.has(tok))
        return DIGIT_SET.has(tok) ? (CLS_OCT | CLS_DIGIT) : CLS_OCT;
    if (ALTER_SET.has(tok))
        return CLS_ALTER;
    if (tok === 'dot')
        return CLS_DOT;
    if (MOD_SET.has(tok))
        return CLS_MOD;
    if (TIE_SET.has(tok))
        return CLS_TIE;
    return 0;
}
export class BekernFsa {
    vocabSize;
    maxTupletDepth;
    tokenClass;
    voiceNum;
    digitVal;
    digitId;
    banTupIdentity;
    tupMax;
    lutTupDigit;
    lutTupNormal;
    lutStep;
    lutOct;
    lutDur;
    lutDigit;
    lutNonZeroDigit;
    lutTimeDenDigit;
    lutSlash;
    lutDigitSlash;
    lutDigitBar;
    lutBarClose;
    lutDigit2;
    lutDigit4;
    mode = FSA_HEADER;
    seg = 0;
    segLast = [false];
    tupletDepth = [0];
    pendingTuplets = 0;
    chordCount = 0;
    graceCount = 0;
    alterSeen = false;
    dotCount = 0;
    modOrTieSeen = false;
    lastTokenId = -1;
    compState = COMP_NONE;
    compDigits = 0;
    compVal = 0;
    compReturnMode = FSA_BODY;
    dirRun = 0;
    lastDirId = -1;
    staffCount = 0;
    constructor(idToToken, opts = {}) {
        this.vocabSize = idToToken.length;
        this.maxTupletDepth = Math.max(1, Number(opts.maxTupletDepth ?? DEFAULT_MAX_TUPLET_DEPTH) | 0);
        this.tokenClass = new Uint32Array(this.vocabSize);
        this.voiceNum = new Uint16Array(this.vocabSize);
        this.digitVal = new Int8Array(this.vocabSize).fill(-1);
        this.digitId = new Int32Array(10).fill(-1);
        const stepIds = [];
        const octIds = [];
        const durIds = [];
        const digitIds = [];
        const nonZeroDigitIds = [];
        const timeDenDigitIds = [];
        const slashIds = [];
        const digitSlashIds = [];
        const digitBarIds = [];
        const barCloseIds = [];
        for (let i = 0; i < this.vocabSize; i++) {
            const tok = idToToken[i] ?? '';
            const c = classifyBekernToken(tok);
            this.tokenClass[i] = c;
            if ((c & CLS_VOICE) !== 0) {
                this.voiceNum[i] = parseVoiceNum(tok);
            }
            if ((c & CLS_STEP) !== 0)
                stepIds.push(i);
            if ((c & CLS_OCT) !== 0)
                octIds.push(i);
            if ((c & CLS_DUR) !== 0)
                durIds.push(i);
            if ((c & CLS_DIGIT) !== 0) {
                const d = tok.charCodeAt(0) - 48;
                this.digitVal[i] = d;
                if (d >= 0 && d <= 9)
                    this.digitId[d] = i;
                digitIds.push(i);
                digitSlashIds.push(i);
                digitBarIds.push(i);
                if (d > 0)
                    nonZeroDigitIds.push(i);
                if (TIME_DEN_DIGIT_SET.has(tok))
                    timeDenDigitIds.push(i);
            }
            if ((c & CLS_SLASH) !== 0) {
                slashIds.push(i);
                digitSlashIds.push(i);
            }
            if ((c & CLS_BAR_CLOSE) !== 0) {
                barCloseIds.push(i);
                digitBarIds.push(i);
            }
        }
        // Compact Uint16Array allowed-index LUTs for narrow states (shared by ref across clone())
        this.lutStep = Uint16Array.from(stepIds);
        this.lutOct = Uint16Array.from(octIds);
        this.lutDur = Uint16Array.from(durIds);
        this.lutDigit = Uint16Array.from(digitIds);
        this.lutNonZeroDigit = Uint16Array.from(nonZeroDigitIds);
        this.lutTimeDenDigit = Uint16Array.from(timeDenDigitIds);
        this.lutSlash = Uint16Array.from(slashIds);
        this.lutDigitSlash = Uint16Array.from(digitSlashIds);
        this.lutDigitBar = Uint16Array.from(digitBarIds);
        this.lutBarClose = Uint16Array.from(barCloseIds);
        this.lutDigit2 = this.digitId[2] >= 0 ? Uint16Array.of(this.digitId[2]) : new Uint16Array(0);
        this.lutDigit4 = this.digitId[4] >= 0 ? Uint16Array.of(this.digitId[4]) : new Uint16Array(0);
        // tup-open digits (grammar.py): 1..8, plus 9 only when the vocab carries '9'.
        // Identity (A == N) is banned only when max depth > 1 or '9' is in vocab.
        const tupMax = this.digitId[9] >= 0 ? 9 : 8;
        this.banTupIdentity = this.maxTupletDepth > 1 || this.digitId[9] >= 0;
        this.tupMax = tupMax;
        const tupIds = [];
        for (let d = 1; d <= tupMax; d++)
            if (this.digitId[d] >= 0)
                tupIds.push(this.digitId[d]);
        this.lutTupDigit = Uint16Array.from(tupIds);
        this.lutTupNormal = [];
        for (let a = 0; a <= 9; a++) {
            const ids = [];
            for (let d = 1; d <= tupMax; d++) {
                if (this.digitId[d] >= 0 && !(this.banTupIdentity && d === a))
                    ids.push(this.digitId[d]);
            }
            this.lutTupNormal.push(Uint16Array.from(ids));
        }
        this.reset();
    }
    reset() {
        this.mode = FSA_HEADER;
        this.seg = 0;
        this.segLast = [false];
        this.tupletDepth = [0];
        this.pendingTuplets = 0;
        this.chordCount = 0;
        this.graceCount = 0;
        this.alterSeen = false;
        this.dotCount = 0;
        this.modOrTieSeen = false;
        this.lastTokenId = -1;
        // Flat scalar ints for bekern v2 compositional sub-states (zero-alloc clone)
        this.compState = COMP_NONE;
        this.compDigits = 0;
        this.compVal = 0;
        this.compReturnMode = FSA_BODY;
        this.dirRun = 0;
        this.lastDirId = -1;
        this.staffCount = 0;
    }
    _resetEventGuards() {
        this.dirRun = 0;
        this.lastDirId = -1;
    }
    clone() {
        const copy = Object.create(BekernFsa.prototype);
        copy.vocabSize = this.vocabSize;
        copy.tokenClass = this.tokenClass;
        copy.voiceNum = this.voiceNum;
        copy.digitVal = this.digitVal;
        copy.digitId = this.digitId;
        copy.maxTupletDepth = this.maxTupletDepth;
        copy.banTupIdentity = this.banTupIdentity;
        copy.tupMax = this.tupMax;
        copy.lutTupDigit = this.lutTupDigit;
        copy.lutTupNormal = this.lutTupNormal;
        copy.lutStep = this.lutStep;
        copy.lutOct = this.lutOct;
        copy.lutDur = this.lutDur;
        copy.lutDigit = this.lutDigit;
        copy.lutNonZeroDigit = this.lutNonZeroDigit;
        copy.lutTimeDenDigit = this.lutTimeDenDigit;
        copy.lutSlash = this.lutSlash;
        copy.lutDigitSlash = this.lutDigitSlash;
        copy.lutDigitBar = this.lutDigitBar;
        copy.lutBarClose = this.lutBarClose;
        copy.lutDigit2 = this.lutDigit2;
        copy.lutDigit4 = this.lutDigit4;
        copy.mode = this.mode;
        copy.seg = this.seg;
        copy.segLast = this.segLast.slice();
        copy.tupletDepth = this.tupletDepth.slice();
        copy.pendingTuplets = this.pendingTuplets;
        copy.chordCount = this.chordCount;
        copy.graceCount = this.graceCount;
        copy.alterSeen = this.alterSeen;
        copy.dotCount = this.dotCount;
        copy.modOrTieSeen = this.modOrTieSeen;
        copy.lastTokenId = this.lastTokenId;
        copy.compState = this.compState;
        copy.compDigits = this.compDigits;
        copy.compVal = this.compVal;
        copy.compReturnMode = this.compReturnMode;
        copy.dirRun = this.dirRun;
        copy.lastDirId = this.lastDirId;
        copy.staffCount = this.staffCount;
        return copy;
    }
    _growSeg(n) {
        while (this.segLast.length < n) {
            this.segLast.push(false);
            this.tupletDepth.push(0);
        }
    }
    _drainTuplets() {
        if (this.pendingTuplets > 0) {
            this.tupletDepth[this.seg] += this.pendingTuplets;
            this.pendingTuplets = 0;
        }
    }
    _boundaryMask(placedOverride) {
        let mask = CLS_HEADER |
            CLS_TIME_KW |
            CLS_BAR_CLOSE |
            CLS_VOICE |
            CLS_DUR |
            CLS_REST |
            CLS_BAR_REST |
            CLS_MULTIREST |
            CLS_EOS |
            CLS_SYS;
        // Tuplet openers: blocked once depth + pending reaches the cap (grammar.py).
        if (this.tupletDepth[this.seg] + this.pendingTuplets < this.maxTupletDepth) {
            mask |= CLS_TUPLET_START | CLS_TUPLET_KW | CLS_TUP_OPEN;
        }
        // Direction/span tokens: at most MAX_CONSEC_DIR_TOKENS in a row (and never
        // the identical one twice: enforced per-id in selectNextToken).
        if (this.dirRun < MAX_CONSEC_DIR_TOKENS) {
            mask |= CLS_DYN_HAIR | CLS_BAR_LEFT;
        }
        const placed = placedOverride !== null ? placedOverride : this.segLast[this.seg];
        if (placed && this.chordCount < MAX_CHORDS_PER_ONSET) {
            mask |= CLS_CHORD;
        }
        if (this.graceCount < MAX_CONSECUTIVE_GRACE) {
            mask |= CLS_GRACE;
        }
        if (this.tupletDepth[this.seg] > 0) {
            mask |= CLS_TUPLET_STOP;
            mask |= CLS_TUP_CLOSE;
        }
        if (this.pendingTuplets === 0 &&
            this.staffCount < MAX_STAVES_PER_BAR &&
            this.tupletDepth.every((d) => d === 0)) {
            mask |= CLS_STAFF;
        }
        return mask;
    }
    _getNarrowLut() {
        switch (this.mode) {
            case FSA_NEED_DUR_NOTE:
            case FSA_NEED_DUR_REST:
                return this.lutDur;
            case FSA_NEED_STEP:
                return this.lutStep;
            case FSA_NEED_OCT:
                return this.lutOct;
            case FSA_COMP:
                switch (this.compState) {
                    case COMP_TIME_NUM:
                    case COMP_TUPLET_A:
                        if (this.compDigits === 0)
                            return this.lutNonZeroDigit;
                        if (this.compDigits === 1)
                            return this.lutDigitSlash;
                        return this.lutSlash;
                    case COMP_TUPOPEN_A:
                        return this.lutTupDigit; // 1..8 (+9 if in vocab)
                    case COMP_TIME_DEN:
                        if (this.compDigits === 0)
                            return this.lutTimeDenDigit;
                        if (this.compVal === 3)
                            return this.lutDigit2;
                        if (this.compVal === 6)
                            return this.lutDigit4;
                        return null; // compVal === 1: allows '6' or any boundary token
                    case COMP_TUPLET_N:
                        if (this.compDigits === 0)
                            return this.lutNonZeroDigit;
                        return null; // compDigits === 1: allows 2nd digit or any boundary token
                    case COMP_TUPOPEN_N:
                        // compVal holds the actual count A; N != A when identity is banned.
                        return this.lutTupNormal[this.compVal] || this.lutTupDigit;
                    case COMP_MULTIREST:
                        if (this.compDigits === 0)
                            return this.lutNonZeroDigit;
                        if (this.compDigits < 3)
                            return this.lutDigitBar;
                        return this.lutBarClose;
                    default:
                        return null;
                }
            default:
                return null;
        }
    }
    getAllowedMask() {
        switch (this.mode) {
            case FSA_HEADER:
            case FSA_BODY:
                return this._boundaryMask(null);
            case FSA_NEED_DUR_NOTE:
            case FSA_NEED_DUR_REST:
                return CLS_DUR;
            case FSA_NEED_STEP:
                return CLS_STEP;
            case FSA_NEED_OCT:
                return CLS_OCT;
            case FSA_PITCH_TAIL: {
                let mask = this._boundaryMask(true) | CLS_MOD | CLS_TIE;
                if (!this.alterSeen && this.dotCount === 0 && !this.modOrTieSeen) {
                    mask |= CLS_ALTER;
                }
                if (!this.modOrTieSeen && this.dotCount < MAX_DOTS_PER_EVENT) {
                    mask |= CLS_DOT;
                }
                return mask;
            }
            case FSA_REST_TAIL: {
                let mask = this._boundaryMask(false) | CLS_MOD;
                if (!this.modOrTieSeen && this.dotCount < MAX_DOTS_PER_EVENT) {
                    mask |= CLS_DOT;
                }
                return mask;
            }
            case FSA_COMP:
                switch (this.compState) {
                    case COMP_TIME_NUM:
                    case COMP_TUPLET_A:
                        if (this.compDigits === 0)
                            return CLS_DIGIT;
                        if (this.compDigits === 1)
                            return CLS_DIGIT | CLS_SLASH;
                        return CLS_SLASH;
                    case COMP_TUPOPEN_A:
                    case COMP_TUPOPEN_N:
                        // No-slash vocab form: exactly one actual digit then one normal digit.
                        return CLS_DIGIT;
                    case COMP_TIME_DEN:
                        if (this.compDigits === 0 || this.compVal === 3 || this.compVal === 6) {
                            return CLS_DIGIT;
                        }
                        return this._boundaryMask(null) | CLS_DIGIT;
                    case COMP_TUPLET_N:
                        if (this.compDigits === 0)
                            return CLS_DIGIT;
                        return this._boundaryMask(null) | CLS_DIGIT;
                    case COMP_MULTIREST:
                        if (this.compDigits === 0)
                            return CLS_DIGIT;
                        if (this.compDigits < 3)
                            return CLS_DIGIT | CLS_BAR_CLOSE;
                        return CLS_BAR_CLOSE;
                    default:
                        return this._boundaryMask(null);
                }
            default:
                return this._boundaryMask(null);
        }
    }
    selectNextToken(logitsData, vocabSize, offset = null) {
        const n = Math.min(vocabSize, this.vocabSize);
        const base = offset !== null ? offset : Math.max(0, logitsData.length - vocabSize);
        // Fast path: compact Uint16Array LUT scan for narrow sub-states
        const lut = this._getNarrowLut();
        if (lut !== null) {
            let bestIdx = -1;
            let bestVal = -Infinity;
            for (let k = 0, len = lut.length; k < len; k++) {
                const i = lut[k];
                if (i >= n)
                    break;
                const v = logitsData[base + i];
                if (v > bestVal) {
                    bestVal = v;
                    bestIdx = i;
                }
            }
            if (bestIdx >= 0)
                return bestIdx;
        }
        const allowMask = this.getAllowedMask();
        const forbidVoiceId = this.lastTokenId >= 0 && (this.tokenClass[this.lastTokenId] & CLS_VOICE) !== 0
            ? this.lastTokenId
            : -1;
        // In COMP_TIME_DEN with compVal===1, only digit '6' (for 16) is allowed among digits
        const restrictTimeDen1 = this.mode === FSA_COMP && this.compState === COMP_TIME_DEN && this.compVal === 1;
        const digit6Id = this.digitId[6];
        const cls = this.tokenClass;
        // tup-open digit states: restrict the digit class to the exact legal set
        // (the narrow LUT normally handles this; this keeps the fallback path exact).
        const tupLut = this.mode === FSA_COMP && this.compState === COMP_TUPOPEN_A
            ? this.lutTupDigit
            : this.mode === FSA_COMP && this.compState === COMP_TUPOPEN_N
                ? this.lutTupNormal[this.compVal] || this.lutTupDigit
                : null;
        const forbidDirId = this.lastDirId;
        let bestIdx = -1;
        let bestVal = -Infinity;
        for (let i = 0; i < n; i++) {
            const ci = cls[i];
            if ((ci & allowMask) === 0 || i === forbidVoiceId)
                continue;
            if (i === forbidDirId)
                continue; // identical consecutive direction token
            if (tupLut !== null && tupLut.indexOf(i) < 0)
                continue;
            if (restrictTimeDen1 && (ci & CLS_DIGIT) !== 0 && i !== digit6Id)
                continue;
            const v = logitsData[base + i];
            if (v > bestVal) {
                bestVal = v;
                bestIdx = i;
            }
        }
        if (bestIdx >= 0)
            return bestIdx;
        // Fallback (should never trigger unless logits are all NaN/-Inf)
        let fbIdx = 0;
        let fbVal = -Infinity;
        for (let i = 0; i < vocabSize; i++) {
            const v = logitsData[base + i];
            if (v > fbVal) {
                fbVal = v;
                fbIdx = i;
            }
        }
        return fbIdx;
    }
    _stepBoundary(id, c) {
        if ((c & CLS_SYS) !== 0) {
            this.reset();
            return;
        }
        if ((c & CLS_EOS) !== 0) {
            return;
        }
        if ((c & CLS_HEADER) !== 0) {
            // Remain in HEADER if still in HEADER, otherwise stay in BODY
            this.mode = this.mode === FSA_HEADER ? FSA_HEADER : FSA_BODY;
            return;
        }
        if ((c & CLS_TIME_KW) !== 0) {
            this.compReturnMode = this.mode === FSA_HEADER ? FSA_HEADER : FSA_BODY;
            this.compState = COMP_TIME_NUM;
            this.compDigits = 0;
            this.compVal = 0;
            this.mode = FSA_COMP;
            return;
        }
        if ((c & CLS_BAR_CLOSE) !== 0) {
            this._resetEventGuards();
            this.staffCount = 0;
            this.seg = 0;
            this.segLast = [false];
            this.tupletDepth = [0];
            this.pendingTuplets = 0;
            this.chordCount = 0;
            this.graceCount = 0;
            this.mode = FSA_BODY;
            return;
        }
        if ((c & CLS_VOICE) !== 0) {
            const vn = this.voiceNum[id] || 1;
            this._growSeg(vn);
            this.seg = vn - 1;
            this.chordCount = 0;
            this.graceCount = 0;
            this.mode = FSA_BODY;
            return;
        }
        if ((c & CLS_TUPLET_START) !== 0) {
            this.pendingTuplets += 1;
            this.mode = FSA_BODY;
            return;
        }
        if ((c & CLS_TUPLET_KW) !== 0) {
            this.compReturnMode = FSA_BODY;
            this.compState = COMP_TUPLET_A;
            this.compDigits = 0;
            this.compVal = 0;
            this.mode = FSA_COMP;
            return;
        }
        if ((c & CLS_TUPLET_STOP) !== 0) {
            if (this.tupletDepth[this.seg] > 0)
                this.tupletDepth[this.seg] -= 1;
            this.mode = FSA_BODY;
            return;
        }
        if ((c & CLS_TUP_OPEN) !== 0) {
            this.compReturnMode = FSA_BODY;
            this.compState = COMP_TUPOPEN_A;
            this.compDigits = 0;
            this.compVal = 0;
            this.mode = FSA_COMP;
            return;
        }
        if ((c & CLS_TUP_CLOSE) !== 0) {
            if (this.tupletDepth[this.seg] > 0)
                this.tupletDepth[this.seg] -= 1;
            this.mode = FSA_BODY;
            return;
        }
        if ((c & CLS_STAFF) !== 0) {
            this._resetEventGuards();
            this.staffCount += 1;
            this.mode = FSA_BODY;
            return;
        }
        if ((c & (CLS_DYN_HAIR | CLS_BAR_LEFT)) !== 0) {
            this.dirRun += 1;
            this.lastDirId = id;
            this.mode = FSA_BODY;
            return;
        }
        if ((c & CLS_GRACE) !== 0) {
            this._resetEventGuards();
            this.graceCount += 1;
            this.chordCount = 0;
            this.mode = FSA_NEED_DUR_NOTE;
            return;
        }
        if ((c & CLS_CHORD) !== 0) {
            this._resetEventGuards();
            this.chordCount += 1;
            this.mode = FSA_NEED_DUR_NOTE;
            return;
        }
        if ((c & CLS_DUR) !== 0) {
            this._resetEventGuards();
            this._drainTuplets();
            this.chordCount = 0;
            this.graceCount = 0;
            this.alterSeen = false;
            this.dotCount = 0;
            this.modOrTieSeen = false;
            this.mode = FSA_NEED_STEP;
            return;
        }
        if ((c & CLS_REST) !== 0) {
            this._resetEventGuards();
            this._drainTuplets();
            this.chordCount = 0;
            this.graceCount = 0;
            this.dotCount = 0;
            this.modOrTieSeen = false;
            this.mode = FSA_NEED_DUR_REST;
            return;
        }
        if ((c & CLS_BAR_REST) !== 0) {
            this._resetEventGuards();
            this._drainTuplets();
            this.segLast[this.seg] = false;
            this.chordCount = 0;
            this.graceCount = 0;
            this.mode = FSA_BODY;
            return;
        }
        if ((c & CLS_MULTIREST) !== 0) {
            this._resetEventGuards();
            this._drainTuplets();
            this.segLast[this.seg] = false;
            this.chordCount = 0;
            this.graceCount = 0;
            this.compReturnMode = FSA_BODY;
            this.compState = COMP_MULTIREST;
            this.compDigits = 0;
            this.compVal = 0;
            this.mode = FSA_COMP;
        }
    }
    _stepComp(id, c) {
        switch (this.compState) {
            case COMP_TIME_NUM:
                if ((c & CLS_DIGIT) !== 0) {
                    this.compVal = this.compVal * 10 + this.digitVal[id];
                    this.compDigits += 1;
                }
                else if ((c & CLS_SLASH) !== 0) {
                    this.compState = COMP_TIME_DEN;
                    this.compDigits = 0;
                    this.compVal = 0;
                }
                break;
            case COMP_TIME_DEN:
                if ((c & CLS_DIGIT) !== 0) {
                    const d = this.digitVal[id];
                    this.compVal = this.compVal * 10 + d;
                    this.compDigits += 1;
                    // 1-digit power-of-2 (2, 4, 8) or any 2-digit denominator (16, 32, 64) finishes immediately
                    if (this.compDigits >= 2 || this.compVal === 2 || this.compVal === 4 || this.compVal === 8) {
                        this.mode = this.compReturnMode;
                        this.compState = COMP_NONE;
                        this.compDigits = 0;
                        this.compVal = 0;
                    }
                }
                else {
                    // Finished 1-digit denominator '1' -> dispatch boundary token
                    this.mode = this.compReturnMode;
                    this.compState = COMP_NONE;
                    this.compDigits = 0;
                    this.compVal = 0;
                    this._stepBoundary(id, c);
                }
                break;
            case COMP_TUPLET_A:
                if ((c & CLS_DIGIT) !== 0) {
                    this.compVal = this.compVal * 10 + this.digitVal[id];
                    this.compDigits += 1;
                }
                else if ((c & CLS_SLASH) !== 0) {
                    this.compState = COMP_TUPLET_N;
                    this.compDigits = 0;
                    this.compVal = 0;
                }
                break;
            case COMP_TUPOPEN_A:
                // No-slash vocab form (mirrors Python tup-open-a without SLASH in
                // vocab_map): exactly one actual digit 1..8, then the normal count.
                if ((c & CLS_DIGIT) !== 0) {
                    this.compState = COMP_TUPOPEN_N;
                    this.compDigits = 0;
                    this.compVal = this.digitVal[id]; // keep A for the identity check
                }
                break;
            case COMP_TUPOPEN_N:
                // Exactly one normal digit 1..8 commits the bracket (pending -> depth
                // at the next note onset); unlike tuplet-start there is no dispatch.
                if ((c & CLS_DIGIT) !== 0) {
                    this.pendingTuplets += 1;
                    this.mode = FSA_BODY;
                    this.compState = COMP_NONE;
                    this.compDigits = 0;
                    this.compVal = 0;
                }
                break;
            case COMP_TUPLET_N:
                if ((c & CLS_DIGIT) !== 0) {
                    this.compVal = this.compVal * 10 + this.digitVal[id];
                    this.compDigits += 1;
                    if (this.compDigits >= 2) {
                        this.pendingTuplets += 1;
                        this.mode = FSA_BODY;
                        this.compState = COMP_NONE;
                        this.compDigits = 0;
                        this.compVal = 0;
                    }
                }
                else {
                    // 1-digit normal count finished -> commit tuplet and dispatch boundary token
                    this.pendingTuplets += 1;
                    this.mode = FSA_BODY;
                    this.compState = COMP_NONE;
                    this.compDigits = 0;
                    this.compVal = 0;
                    this._stepBoundary(id, c);
                }
                break;
            case COMP_MULTIREST:
                if ((c & CLS_DIGIT) !== 0) {
                    this.compVal = this.compVal * 10 + this.digitVal[id];
                    this.compDigits += 1;
                }
                else if ((c & CLS_BAR_CLOSE) !== 0) {
                    this.compState = COMP_NONE;
                    this.compDigits = 0;
                    this.compVal = 0;
                    this.mode = FSA_BODY;
                    this._stepBoundary(id, c);
                }
                break;
            default:
                this.compState = COMP_NONE;
                this.compDigits = 0;
                this.compVal = 0;
                this.mode = FSA_BODY;
                this._stepBoundary(id, c);
                break;
        }
    }
    step(id) {
        if (id < 0 || id >= this.vocabSize)
            return;
        const c = this.tokenClass[id];
        if ((c & CLS_SPECIAL) !== 0)
            return;
        if ((c & CLS_SYS) !== 0) {
            this.reset();
            return;
        }
        switch (this.mode) {
            case FSA_HEADER:
            case FSA_BODY:
                this._stepBoundary(id, c);
                break;
            case FSA_NEED_DUR_NOTE:
                if ((c & CLS_DUR) !== 0) {
                    this._drainTuplets();
                    this.alterSeen = false;
                    this.dotCount = 0;
                    this.modOrTieSeen = false;
                    this.mode = FSA_NEED_STEP;
                }
                break;
            case FSA_NEED_DUR_REST:
                if ((c & CLS_DUR) !== 0) {
                    this.dotCount = 0;
                    this.modOrTieSeen = false;
                    this.mode = FSA_REST_TAIL;
                }
                break;
            case FSA_NEED_STEP:
                if ((c & CLS_STEP) !== 0) {
                    this.mode = FSA_NEED_OCT;
                }
                break;
            case FSA_NEED_OCT:
                if ((c & CLS_OCT) !== 0) {
                    this.segLast[this.seg] = true;
                    this.mode = FSA_PITCH_TAIL;
                }
                break;
            case FSA_PITCH_TAIL:
                if ((c & CLS_ALTER) !== 0) {
                    this.alterSeen = true;
                }
                else if ((c & CLS_DOT) !== 0) {
                    this.dotCount += 1;
                }
                else if ((c & (CLS_MOD | CLS_TIE)) !== 0) {
                    this.modOrTieSeen = true;
                }
                else {
                    this.segLast[this.seg] = true;
                    this.mode = FSA_BODY;
                    this._stepBoundary(id, c);
                }
                break;
            case FSA_REST_TAIL:
                if ((c & CLS_DOT) !== 0) {
                    this.dotCount += 1;
                }
                else if ((c & CLS_MOD) !== 0) {
                    this.modOrTieSeen = true;
                }
                else {
                    this.segLast[this.seg] = false;
                    this.mode = FSA_BODY;
                    this._stepBoundary(id, c);
                }
                break;
            case FSA_COMP:
                this._stepComp(id, c);
                break;
            default:
                break;
        }
        this.lastTokenId = id;
    }
}
// ---------------------------------------------------------------------------
// BekernFullSyntaxFsa — Pure syntactic guard for bekern-full (746/747-vocab)
// ---------------------------------------------------------------------------
// ZERO anti-loop heuristics: ONLY enforces valid syntax so tokens 265..746 are
// never masked out while preventing malformed measures (unbalanced text spans,
// dangling partial note/rest/chord/grace/unpitched tails, bare pitch steps, or
// <pad>/<bos> emission).
const BF_BOUNDARY = 0;
const BF_NEED_DUR_OR_UNPITCHED = 1; // after chord, <chord>, grace, grace-slash
const BF_NEED_DUR_NOTE = 2; // after unpitched
const BF_NEED_DUR_REST = 3; // after rest
const BF_NEED_STEP = 4; // after pitched duration
const BF_NEED_OCT = 5; // after pitch step A..G
const BF_NEED_TUP_A = 6; // after tup-open: actual count '1'..'24' (no leading '0')
const BF_NEED_TUP_A_MORE_OR_SEP = 7; // after '1' or '2': digit (0..9 or 0..4), ':', or legacy N
const BF_NEED_TUP_SEP_OR_N = 8; // after atomic '3'..'24' or 2-digit A: ':' or legacy N ('1'..'24', N != A)
const BF_NEED_TUP_N = 9; // after tup-open A ':': normal count '1'..'24' (no leading '0')
const BF_NEED_TUP_N_MORE = 10; // after N leading '1' or '2': optional 2nd digit (0..9 / 0..4) or boundary
const UINT_POS_SET = new Set(Array.from({ length: 24 }, (_, i) => String(i + 1)));
const BF_TUP_ATOMIC_MULTI_SET = new Set(Array.from({ length: 15 }, (_, i) => String(i + 10))); // '10'..'24'
const BF_TEXT_OPEN_SET = new Set([
    '<sys_lyr>', '<harm>', '<tempo>', '<dir>', '<reh>', '<fb>', '<part_name>',
]);
const BF_TEXT_CLOSE = '</text_span>';
const BF_MAX_LAYER3_SPAN_TOKENS = 128;
const BF_LYR_MARKER_SET = new Set(['lyr-beg', 'lyr-mid', 'lyr-end', 'lyr-ext', 'lyr-single']);
const BF_LYR_ONSET_MARKER_SET = new Set(['lyr-beg', 'lyr-mid', 'lyr-end', 'lyr-single']);
const BF_NOTE_PREFIX_SET = new Set(['chord', '<chord>', 'grace', 'grace-slash']);
const BF_FLAG_SPECIAL = 1 << 0; // <pad>, <bos>
const BF_FLAG_SYS = 1 << 1; // <sys>
const BF_FLAG_TEXT_OPEN = 1 << 2; // <sys_lyr>, <harm>, ...
const BF_FLAG_TEXT_CLOSE = 1 << 3; // </text_span>
const BF_FLAG_TEXT_BODY = 1 << 4; // lyr-*, @0..@255, v=1..8
const BF_FLAG_NOTE_PREFIX = 1 << 5; // chord, <chord>, grace, grace-slash
const BF_FLAG_UNPITCHED = 1 << 6; // unpitched
const BF_FLAG_REST = 1 << 7; // rest
const BF_FLAG_DUR = 1 << 8; // whole..128th, breve
const BF_FLAG_STEP = 1 << 9; // A..G
const BF_FLAG_OCT = 1 << 10; // -1..9
const BF_FLAG_TUP_OPEN = 1 << 11; // tup-open
const BF_FLAG_TUP_DIGIT = 1 << 12; // '1'..'9' for tup-open A / N
const BF_FLAG_TUP_COLON = 1 << 13; // ':' separator in bekern-full tup-open A : N
const BF_FLAG_DIGIT = 1 << 14; // '0'..'9'
function isBekernFullTextBodyToken(tok) {
    if (BF_LYR_MARKER_SET.has(tok))
        return true;
    if (/^@\d+$/.test(tok))
        return true;
    if (/^v=[1-8]$/.test(tok))
        return true;
    return false;
}
export class BekernFullSyntaxFsa {
    idToToken;
    vocabSize;
    flags;
    lutDur;
    lutDurOrUnpitched;
    lutStep;
    lutOct;
    lutTupDigit;
    lutTupSepOrLegacyN;
    lutTupSepOrDigitOrLegacyN;
    lutTupDigit0to4;
    lutTupDigit0to9;
    lutTextSpan;
    lutTextClose;
    boundaryAllowed;
    mode = BF_BOUNDARY;
    inTextSpan = false;
    activeTextTag = null;
    textSpanTokens = 0;
    sysNoteCount = 0;
    sysLyrToks = [];
    sysLyrOnsetCount = 0;
    sysLyrMaxOnset = -1;
    tupFirstTok = null;
    tupATok = null;
    constructor(idToToken) {
        this.idToToken = idToToken;
        this.vocabSize = idToToken.length;
        this.flags = new Uint16Array(this.vocabSize);
        const durIds = [];
        const durOrUnpitchedIds = [];
        const stepIds = [];
        const octIds = [];
        const tupDigitIds = [];
        const tupSepOrLegacyNIds = [];
        const tupSepOrDigitOrLegacyNIds = [];
        const tupDigit0to4Ids = [];
        const tupDigit0to9Ids = [];
        const textSpanIds = [];
        const textCloseIds = [];
        const boundaryAllowed = new Uint8Array(this.vocabSize);
        for (let i = 0; i < this.vocabSize; i++) {
            const tok = idToToken[i] ?? '';
            let f = 0;
            if (tok === '<pad>' || tok === '<bos>' || tok === '<prev_state>' || tok === '</prev_state>') {
                f |= BF_FLAG_SPECIAL;
            }
            if (tok === '<sys>')
                f |= BF_FLAG_SYS;
            if (BF_TEXT_OPEN_SET.has(tok))
                f |= BF_FLAG_TEXT_OPEN;
            if (tok === BF_TEXT_CLOSE)
                f |= BF_FLAG_TEXT_CLOSE;
            if (isBekernFullTextBodyToken(tok))
                f |= BF_FLAG_TEXT_BODY;
            if (BF_NOTE_PREFIX_SET.has(tok))
                f |= BF_FLAG_NOTE_PREFIX;
            if (tok === 'unpitched')
                f |= BF_FLAG_UNPITCHED;
            if (tok === 'rest')
                f |= BF_FLAG_REST;
            if (DUR_SET.has(tok))
                f |= BF_FLAG_DUR;
            if (STEP_SET.has(tok))
                f |= BF_FLAG_STEP;
            if (OCT_SET.has(tok))
                f |= BF_FLAG_OCT;
            if (tok === 'tup-open')
                f |= BF_FLAG_TUP_OPEN;
            if (UINT_POS_SET.has(tok))
                f |= BF_FLAG_TUP_DIGIT;
            if (tok === ':')
                f |= BF_FLAG_TUP_COLON;
            if (/^[0-9]$/.test(tok))
                f |= BF_FLAG_DIGIT;
            this.flags[i] = f;
            if ((f & BF_FLAG_DUR) !== 0) {
                durIds.push(i);
                durOrUnpitchedIds.push(i);
            }
            else if ((f & BF_FLAG_UNPITCHED) !== 0) {
                durOrUnpitchedIds.push(i);
            }
            if ((f & BF_FLAG_STEP) !== 0)
                stepIds.push(i);
            if ((f & BF_FLAG_OCT) !== 0)
                octIds.push(i);
            if ((f & BF_FLAG_TUP_DIGIT) !== 0)
                tupDigitIds.push(i);
            if ((f & (BF_FLAG_TUP_COLON | BF_FLAG_TUP_DIGIT)) !== 0)
                tupSepOrLegacyNIds.push(i);
            if ((f & (BF_FLAG_TUP_COLON | BF_FLAG_DIGIT | BF_FLAG_TUP_DIGIT)) !== 0)
                tupSepOrDigitOrLegacyNIds.push(i);
            if (/^[0-4]$/.test(tok))
                tupDigit0to4Ids.push(i);
            if (/^[0-9]$/.test(tok))
                tupDigit0to9Ids.push(i);
            if ((f & (BF_FLAG_TEXT_BODY | BF_FLAG_TEXT_CLOSE)) !== 0)
                textSpanIds.push(i);
            if ((f & BF_FLAG_TEXT_CLOSE) !== 0)
                textCloseIds.push(i);
            // Boundary allows every bekern-full token (Layers 0-3) EXCEPT <pad>/<bos>/<prev_state>/</prev_state>,
            // orphan </text_span>, out-of-span Layer-3 body tokens, and bare pitch steps A..G.
            const forbiddenAtBoundary = BF_FLAG_SPECIAL | BF_FLAG_TEXT_CLOSE | BF_FLAG_TEXT_BODY | BF_FLAG_STEP;
            boundaryAllowed[i] = (f & forbiddenAtBoundary) === 0 ? 1 : 0;
        }
        this.lutDur = Uint16Array.from(durIds);
        this.lutDurOrUnpitched = Uint16Array.from(durOrUnpitchedIds);
        this.lutStep = Uint16Array.from(stepIds);
        this.lutOct = Uint16Array.from(octIds);
        this.lutTupDigit = Uint16Array.from(tupDigitIds);
        this.lutTupSepOrLegacyN = Uint16Array.from(tupSepOrLegacyNIds);
        this.lutTupSepOrDigitOrLegacyN = Uint16Array.from(tupSepOrDigitOrLegacyNIds);
        this.lutTupDigit0to4 = Uint16Array.from(tupDigit0to4Ids);
        this.lutTupDigit0to9 = Uint16Array.from(tupDigit0to9Ids);
        this.lutTextSpan = Uint16Array.from(textSpanIds);
        this.lutTextClose = Uint16Array.from(textCloseIds);
        this.boundaryAllowed = boundaryAllowed;
        this.reset();
    }
    reset() {
        this.mode = BF_BOUNDARY;
        this.inTextSpan = false;
        this.activeTextTag = null;
        this.textSpanTokens = 0;
        this.sysNoteCount = 0;
        this.sysLyrToks = [];
        this.sysLyrOnsetCount = 0;
        this.sysLyrMaxOnset = -1;
        this.tupFirstTok = null;
        this.tupATok = null;
    }
    clone() {
        const copy = Object.create(BekernFullSyntaxFsa.prototype);
        copy.idToToken = this.idToToken;
        copy.vocabSize = this.vocabSize;
        copy.flags = this.flags;
        copy.lutDur = this.lutDur;
        copy.lutDurOrUnpitched = this.lutDurOrUnpitched;
        copy.lutStep = this.lutStep;
        copy.lutOct = this.lutOct;
        copy.lutTupDigit = this.lutTupDigit;
        copy.lutTupSepOrLegacyN = this.lutTupSepOrLegacyN;
        copy.lutTupSepOrDigitOrLegacyN = this.lutTupSepOrDigitOrLegacyN;
        copy.lutTupDigit0to4 = this.lutTupDigit0to4;
        copy.lutTupDigit0to9 = this.lutTupDigit0to9;
        copy.lutTextSpan = this.lutTextSpan;
        copy.lutTextClose = this.lutTextClose;
        copy.boundaryAllowed = this.boundaryAllowed;
        copy.mode = this.mode;
        copy.inTextSpan = this.inTextSpan;
        copy.activeTextTag = this.activeTextTag;
        copy.textSpanTokens = this.textSpanTokens;
        copy.sysNoteCount = this.sysNoteCount;
        copy.sysLyrToks = this.sysLyrToks.slice();
        copy.sysLyrOnsetCount = this.sysLyrOnsetCount;
        copy.sysLyrMaxOnset = this.sysLyrMaxOnset;
        copy.tupFirstTok = this.tupFirstTok;
        copy.tupATok = this.tupATok;
        return copy;
    }
    /**
     * Parity with `BekernFullGrammarState._sys_lyr_should_force_close()` (`833cf55`):
     * force `</text_span>` inside `<sys_lyr>` if a 2-4 token syllable n-gram repeats >= 3x
     * consecutively (ignoring incrementing `@idx` markers) OR if `@idx` / onset count
     * exceeds `max(40, 2 * sysNoteCount)`.
     */
    _sysLyrShouldForceClose() {
        if (this.activeTextTag !== '<sys_lyr>')
            return false;
        const onsetCap = Math.max(40, 2 * this.sysNoteCount);
        if (this.sysLyrMaxOnset >= onsetCap || this.sysLyrOnsetCount >= onsetCap) {
            return true;
        }
        const nonIdx = [];
        for (let i = 0; i < this.sysLyrToks.length; i++) {
            const t = this.sysLyrToks[i];
            if (!t.startsWith('@'))
                nonIdx.push(t);
        }
        const m = nonIdx.length;
        for (const n of [2, 3, 4]) {
            if (m >= 3 * n) {
                let rep = true;
                for (let k = 0; k < n; k++) {
                    const v = nonIdx[m - n + k];
                    if (nonIdx[m - 2 * n + k] !== v || nonIdx[m - 3 * n + k] !== v) {
                        rep = false;
                        break;
                    }
                }
                if (rep)
                    return true;
            }
        }
        return false;
    }
    _selectFromLut(lut, logitsData, n, base) {
        let bestIdx = -1;
        let bestVal = -Infinity;
        for (let k = 0, len = lut.length; k < len; k++) {
            const i = lut[k];
            if (i >= n)
                break;
            const v = logitsData[base + i];
            if (v > bestVal) {
                bestVal = v;
                bestIdx = i;
            }
        }
        return bestIdx;
    }
    selectNextToken(logitsData, vocabSize, offset = null) {
        const n = Math.min(vocabSize, this.vocabSize);
        const base = offset !== null ? offset : Math.max(0, logitsData.length - vocabSize);
        let lut = null;
        if (this.inTextSpan) {
            if ((this.textSpanTokens >= BF_MAX_LAYER3_SPAN_TOKENS || this._sysLyrShouldForceClose()) &&
                this.lutTextClose.length > 0) {
                lut = this.lutTextClose;
            }
            else {
                lut = this.lutTextSpan;
            }
        }
        else if (this.mode === BF_NEED_DUR_OR_UNPITCHED) {
            lut = this.lutDurOrUnpitched;
        }
        else if (this.mode === BF_NEED_DUR_NOTE || this.mode === BF_NEED_DUR_REST) {
            lut = this.lutDur;
        }
        else if (this.mode === BF_NEED_STEP) {
            lut = this.lutStep;
        }
        else if (this.mode === BF_NEED_OCT) {
            lut = this.lutOct;
        }
        else if (this.mode === BF_NEED_TUP_A || this.mode === BF_NEED_TUP_N) {
            lut = this.lutTupDigit;
        }
        else if (this.mode === BF_NEED_TUP_A_MORE_OR_SEP) {
            lut = this.lutTupSepOrDigitOrLegacyN;
        }
        else if (this.mode === BF_NEED_TUP_SEP_OR_N) {
            lut = this.lutTupSepOrLegacyN;
        }
        else if (this.mode === BF_NEED_TUP_N_MORE) {
            // Optional 2nd digit ('0'..'9' if first='1', '0'..'4' if first='2') OR boundary
            const digitLut = this.tupFirstTok === '2' ? this.lutTupDigit0to4 : this.lutTupDigit0to9;
            let bestIdx = -1;
            let bestVal = -Infinity;
            const allowed = this.boundaryAllowed;
            for (let i = 0; i < n; i++) {
                if (allowed[i] === 0)
                    continue;
                const v = logitsData[base + i];
                if (v > bestVal) {
                    bestVal = v;
                    bestIdx = i;
                }
            }
            for (let k = 0; k < digitLut.length; k++) {
                const i = digitLut[k];
                if (i >= n)
                    break;
                const v = logitsData[base + i];
                if (v > bestVal) {
                    bestVal = v;
                    bestIdx = i;
                }
            }
            if (bestIdx >= 0)
                return bestIdx;
        }
        if (lut !== null && lut.length > 0) {
            const idx = this._selectFromLut(lut, logitsData, n, base);
            if (idx >= 0)
                return idx;
        }
        const allowed = this.boundaryAllowed;
        let bestIdx = -1;
        let bestVal = -Infinity;
        for (let i = 0; i < n; i++) {
            if (allowed[i] === 0)
                continue;
            const v = logitsData[base + i];
            if (v > bestVal) {
                bestVal = v;
                bestIdx = i;
            }
        }
        if (bestIdx >= 0)
            return bestIdx;
        let fbIdx = 0;
        let fbVal = -Infinity;
        for (let i = 0; i < vocabSize; i++) {
            const v = logitsData[base + i];
            if (v > fbVal) {
                fbVal = v;
                fbIdx = i;
            }
        }
        return fbIdx;
    }
    step(id) {
        if (id < 0 || id >= this.vocabSize)
            return;
        const f = this.flags[id];
        if ((f & BF_FLAG_SPECIAL) !== 0)
            return;
        if (this.inTextSpan) {
            if ((f & BF_FLAG_TEXT_CLOSE) !== 0) {
                this.inTextSpan = false;
                this.activeTextTag = null;
                this.textSpanTokens = 0;
                this.sysLyrToks = [];
                this.sysLyrOnsetCount = 0;
                this.sysLyrMaxOnset = -1;
                this.mode = BF_BOUNDARY;
            }
            else {
                this.textSpanTokens += 1;
                if (this.activeTextTag === '<sys_lyr>') {
                    const tok = this.idToToken[id] ?? '';
                    if (tok) {
                        this.sysLyrToks.push(tok);
                        if (tok.startsWith('@')) {
                            this.sysLyrOnsetCount += 1;
                            const num = Number(tok.slice(1));
                            if (Number.isInteger(num) && num > this.sysLyrMaxOnset) {
                                this.sysLyrMaxOnset = num;
                            }
                        }
                        else if (BF_LYR_ONSET_MARKER_SET.has(tok)) {
                            this.sysLyrOnsetCount += 1;
                        }
                    }
                }
            }
            return;
        }
        if ((f & BF_FLAG_SYS) !== 0) {
            this.reset();
            return;
        }
        if ((f & BF_FLAG_STEP) !== 0) {
            this.sysNoteCount += 1;
        }
        switch (this.mode) {
            case BF_BOUNDARY:
                if ((f & BF_FLAG_TEXT_OPEN) !== 0) {
                    this.inTextSpan = true;
                    this.activeTextTag = this.idToToken[id] ?? null;
                    this.textSpanTokens = 0;
                    this.sysLyrToks = [];
                    this.sysLyrOnsetCount = 0;
                    this.sysLyrMaxOnset = -1;
                }
                else if ((f & BF_FLAG_NOTE_PREFIX) !== 0) {
                    this.mode = BF_NEED_DUR_OR_UNPITCHED;
                }
                else if ((f & BF_FLAG_UNPITCHED) !== 0) {
                    this.mode = BF_NEED_DUR_NOTE;
                }
                else if ((f & BF_FLAG_REST) !== 0) {
                    this.mode = BF_NEED_DUR_REST;
                }
                else if ((f & BF_FLAG_DUR) !== 0) {
                    this.mode = BF_NEED_STEP;
                }
                else if ((f & BF_FLAG_TUP_OPEN) !== 0) {
                    this.mode = BF_NEED_TUP_A;
                }
                break;
            case BF_NEED_DUR_OR_UNPITCHED:
                if ((f & BF_FLAG_UNPITCHED) !== 0) {
                    this.mode = BF_NEED_DUR_NOTE;
                }
                else if ((f & BF_FLAG_DUR) !== 0) {
                    this.mode = BF_NEED_STEP;
                }
                else {
                    this.mode = BF_BOUNDARY;
                }
                break;
            case BF_NEED_DUR_NOTE:
                this.mode = (f & BF_FLAG_DUR) !== 0 ? BF_NEED_STEP : BF_BOUNDARY;
                break;
            case BF_NEED_DUR_REST:
                this.mode = BF_BOUNDARY;
                break;
            case BF_NEED_STEP:
                this.mode = (f & BF_FLAG_STEP) !== 0 ? BF_NEED_OCT : BF_BOUNDARY;
                break;
            case BF_NEED_OCT:
                this.mode = BF_BOUNDARY;
                break;
            case BF_NEED_TUP_A: {
                const tok = this.idToToken[id] ?? '';
                if ((f & BF_FLAG_TUP_DIGIT) !== 0) {
                    this.tupATok = tok;
                    if (tok === '1' || tok === '2') {
                        this.tupFirstTok = tok;
                        this.mode = BF_NEED_TUP_A_MORE_OR_SEP;
                    }
                    else {
                        // Atomic '3'..'24' cannot chain another digit -> only ':' or legacy space-separated N
                        this.tupFirstTok = null;
                        this.mode = BF_NEED_TUP_SEP_OR_N;
                    }
                }
                else {
                    this.mode = BF_BOUNDARY;
                }
                break;
            }
            case BF_NEED_TUP_A_MORE_OR_SEP: {
                const tok = this.idToToken[id] ?? '';
                if ((f & BF_FLAG_TUP_COLON) !== 0) {
                    this.tupFirstTok = null;
                    this.mode = BF_NEED_TUP_N;
                }
                else if ((this.tupFirstTok === '1' && /^[0-9]$/.test(tok)) ||
                    (this.tupFirstTok === '2' && /^[0-4]$/.test(tok))) {
                    // Completed 2-digit A (10..24) or legacy N; accept ':' or boundary next
                    this.tupFirstTok = null;
                    this.mode = BF_NEED_TUP_SEP_OR_N;
                }
                else if ((f & BF_FLAG_TUP_DIGIT) !== 0) {
                    // Legacy space-separated N ('1'..'24')
                    this.tupFirstTok = null;
                    this.mode = BF_BOUNDARY;
                }
                else {
                    this.tupFirstTok = null;
                    this.mode = BF_BOUNDARY;
                }
                break;
            }
            case BF_NEED_TUP_SEP_OR_N: {
                const tok = this.idToToken[id] ?? '';
                if ((f & BF_FLAG_TUP_COLON) !== 0) {
                    this.mode = BF_NEED_TUP_N;
                }
                else if ((f & BF_FLAG_TUP_DIGIT) !== 0 && tok !== this.tupATok) {
                    // can_legacy_n: space-separated `tup-open A N` (N in '1'..'24', N != A)
                    if (tok === '1' || tok === '2') {
                        this.tupFirstTok = tok;
                        this.mode = BF_NEED_TUP_N_MORE;
                    }
                    else {
                        this.tupFirstTok = null;
                        this.mode = BF_BOUNDARY;
                    }
                }
                else {
                    this.mode = BF_BOUNDARY;
                }
                break;
            }
            case BF_NEED_TUP_N: {
                const tok = this.idToToken[id] ?? '';
                if ((f & BF_FLAG_TUP_DIGIT) !== 0 && (tok === '1' || tok === '2')) {
                    this.tupFirstTok = tok;
                    this.mode = BF_NEED_TUP_N_MORE;
                }
                else {
                    this.tupFirstTok = null;
                    this.mode = BF_BOUNDARY;
                }
                break;
            }
            case BF_NEED_TUP_N_MORE: {
                this.tupFirstTok = null;
                if ((f & BF_FLAG_DIGIT) !== 0) {
                    this.mode = BF_BOUNDARY;
                }
                else {
                    // Token was actually a boundary token: re-dispatch at BF_BOUNDARY
                    this.mode = BF_BOUNDARY;
                    this.step(id);
                }
                break;
            }
            default:
                this.mode = BF_BOUNDARY;
                break;
        }
    }
}
// ---------------------------------------------------------------------------
// Defense-in-depth sanitizer + measure-by-measure fallback for mscz-rs WASM
// ---------------------------------------------------------------------------
function sanitizeSingleSystem(tokens) {
    const out = [];
    let seg = 0;
    let segLast = [false];
    let tupletDepth = [0];
    let pendingTuplets = 0;
    let lastVoiceTok = null;
    const growSeg = (n) => {
        while (segLast.length < n) {
            segLast.push(false);
            tupletDepth.push(0);
        }
    };
    const drainTuplets = () => {
        if (pendingTuplets > 0) {
            tupletDepth[seg] += pendingTuplets;
            pendingTuplets = 0;
        }
    };
    let i = 0;
    const n = tokens.length;
    while (i < n) {
        const t = tokens[i];
        const cls = classifyBekernToken(t);
        if (cls === 0 || (cls & (CLS_SPECIAL | CLS_EOS | CLS_SYS)) !== 0) {
            i += 1;
            continue;
        }
        if ((cls & CLS_HEADER) !== 0) {
            out.push(t);
            lastVoiceTok = null;
            i += 1;
            continue;
        }
        // Compositional v2 time signature: 'time' <num_digits> '/' <den_digits>
        if ((cls & CLS_TIME_KW) !== 0) {
            let j = i + 1;
            const numToks = [];
            while (j < n && DIGIT_SET.has(tokens[j]) && numToks.length < 2) {
                numToks.push(tokens[j]);
                j += 1;
            }
            if (numToks.length > 0 && j < n && tokens[j] === '/') {
                j += 1;
                const denToks = [];
                while (j < n && DIGIT_SET.has(tokens[j]) && denToks.length < 2) {
                    denToks.push(tokens[j]);
                    j += 1;
                }
                if (denToks.length > 0) {
                    out.push(t, ...numToks, '/', ...denToks);
                    lastVoiceTok = null;
                    i = j;
                    continue;
                }
            }
            i += 1;
            continue;
        }
        if ((cls & CLS_BAR_CLOSE) !== 0) {
            out.push(t);
            seg = 0;
            segLast = [false];
            tupletDepth = [0];
            pendingTuplets = 0;
            lastVoiceTok = null;
            i += 1;
            continue;
        }
        if ((cls & (CLS_BAR_LEFT | CLS_DYN_HAIR)) !== 0) {
            out.push(t);
            lastVoiceTok = null;
            i += 1;
            // Tail modifiers may follow a direction token (e.g. 'dyn-f stacc'):
            // keep them attached instead of dropping them as stray.
            while (i < n && (MOD_SET.has(tokens[i]) || TIE_SET.has(tokens[i]))) {
                out.push(tokens[i]);
                i += 1;
            }
            continue;
        }
        if ((cls & CLS_VOICE) !== 0) {
            if (t !== lastVoiceTok) {
                const vn = parseVoiceNum(t);
                growSeg(vn);
                seg = vn - 1;
                out.push(t);
                lastVoiceTok = t;
            }
            i += 1;
            continue;
        }
        if ((cls & CLS_TUPLET_START) !== 0) {
            pendingTuplets += 1;
            out.push(t);
            lastVoiceTok = null;
            i += 1;
            continue;
        }
        // Compositional v2 tuplet opener: 'tuplet-start' <actual_digits> '/' <normal_digits>
        if ((cls & CLS_TUPLET_KW) !== 0) {
            let j = i + 1;
            const aToks = [];
            while (j < n && DIGIT_SET.has(tokens[j]) && aToks.length < 2) {
                aToks.push(tokens[j]);
                j += 1;
            }
            if (aToks.length > 0 && j < n && tokens[j] === '/') {
                j += 1;
                const nToks = [];
                while (j < n && DIGIT_SET.has(tokens[j]) && nToks.length < 2) {
                    nToks.push(tokens[j]);
                    j += 1;
                }
                if (nToks.length > 0) {
                    pendingTuplets += 1;
                    out.push(t, ...aToks, '/', ...nToks);
                    lastVoiceTok = null;
                    i = j;
                    continue;
                }
            }
            i += 1;
            continue;
        }
        if ((cls & CLS_TUPLET_STOP) !== 0) {
            if (tupletDepth[seg] > 0) {
                tupletDepth[seg] -= 1;
                out.push(t);
                lastVoiceTok = null;
            }
            i += 1;
            continue;
        }
        // bekern+ bracket tuplet: 'tup-open' <A> [/ <N>] — consume the inline
        // digits so they survive stitching (mirrors the FSA COMP_TUPOPEN states).
        if ((cls & CLS_TUP_OPEN) !== 0) {
            pendingTuplets += 1;
            out.push(t);
            lastVoiceTok = null;
            i += 1;
            let nd = 0;
            while (i < n && /^\d$/.test(tokens[i]) && nd < 2) {
                out.push(tokens[i]);
                i += 1;
                nd += 1;
            }
            if (i < n && tokens[i] === '/') {
                out.push(tokens[i]);
                i += 1;
                nd = 0;
                while (i < n && /^\d$/.test(tokens[i]) && nd < 2) {
                    out.push(tokens[i]);
                    i += 1;
                    nd += 1;
                }
            }
            continue;
        }
        if ((cls & CLS_TUP_CLOSE) !== 0) {
            if (tupletDepth[seg] > 0) {
                tupletDepth[seg] -= 1;
                out.push(t);
                lastVoiceTok = null;
            }
            i += 1;
            continue;
        }
        // Staff separator: structural boundary only (mirrors Python STAFF_SEP —
        // no bar/voice reset, forbidden inside open tuplets so drop it there).
        if ((cls & CLS_STAFF) !== 0) {
            if (pendingTuplets === 0 && tupletDepth.every((d) => d === 0)) {
                out.push(t);
                lastVoiceTok = null;
            }
            i += 1;
            continue;
        }
        if ((cls & CLS_BAR_REST) !== 0) {
            drainTuplets();
            segLast[seg] = false;
            out.push(t);
            lastVoiceTok = null;
            i += 1;
            continue;
        }
        // Compositional v2 multi-bar rest: 'multi-rest' <count_digits>
        if ((cls & CLS_MULTIREST) !== 0) {
            let j = i + 1;
            const cntToks = [];
            while (j < n && DIGIT_SET.has(tokens[j]) && cntToks.length < 3) {
                cntToks.push(tokens[j]);
                j += 1;
            }
            if (cntToks.length > 0) {
                drainTuplets();
                segLast[seg] = false;
                out.push(t, ...cntToks);
                lastVoiceTok = null;
                i = j;
                continue;
            }
            i += 1;
            continue;
        }
        // Rest event: rest DUR [dot*] [mod*]
        if ((cls & CLS_REST) !== 0) {
            if (i + 1 < n && DUR_SET.has(tokens[i + 1])) {
                drainTuplets();
                segLast[seg] = false;
                out.push(t, tokens[i + 1]);
                i += 2;
                while (i < n && tokens[i] === 'dot') {
                    out.push(tokens[i]);
                    i += 1;
                }
                while (i < n && MOD_SET.has(tokens[i])) {
                    out.push(tokens[i]);
                    i += 1;
                }
                lastVoiceTok = null;
            }
            else {
                // Incomplete/dangling rest at tail or malformed token after rest
                i += 1;
            }
            continue;
        }
        // Pitched note event: [grace] [chord] DUR STEP OCT [alter] [dot*] [mod|tie]*
        if ((cls & (CLS_GRACE | CLS_CHORD | CLS_DUR)) !== 0) {
            let j = i;
            let hasGrace = false;
            let hasChord = false;
            if (tokens[j] === 'grace') {
                hasGrace = true;
                j += 1;
            }
            else if (tokens[j] === 'chord') {
                hasChord = true;
                j += 1;
            }
            if (j + 2 < n && DUR_SET.has(tokens[j]) && STEP_SET.has(tokens[j + 1]) && OCT_SET.has(tokens[j + 2])) {
                drainTuplets();
                if (hasGrace)
                    out.push('grace');
                if (hasChord && segLast[seg])
                    out.push('chord');
                out.push(tokens[j], tokens[j + 1], tokens[j + 2]);
                j += 3;
                if (j < n && ALTER_SET.has(tokens[j])) {
                    out.push(tokens[j]);
                    j += 1;
                }
                while (j < n && tokens[j] === 'dot') {
                    out.push(tokens[j]);
                    j += 1;
                }
                while (j < n && (MOD_SET.has(tokens[j]) || TIE_SET.has(tokens[j]))) {
                    out.push(tokens[j]);
                    j += 1;
                }
                segLast[seg] = true;
                lastVoiceTok = null;
                i = j;
            }
            else {
                // Incomplete/truncated note (e.g. "quarter F", dangling "chord", dangling "grace")
                // Advance past the invalid prefix token(s) so any later valid tokens can recover.
                if (j < n && DUR_SET.has(tokens[j])) {
                    i = j + 1;
                    if (i < n && STEP_SET.has(tokens[i]))
                        i += 1;
                }
                else {
                    i += 1;
                }
            }
            continue;
        }
        // Stray bare step ("F"), bare octave ("4"), orphan alter/dot/mod/tie -> drop cleanly
        i += 1;
    }
    return out;
}
const BF_DANGLING_PREFIX_SET = new Set([
    'chord', '<chord>', 'grace', 'grace-slash', 'unpitched', 'rest', 'tup-open',
]);
const BF_BOUNDARY_STOP_SET = new Set([
    '<staff>', '<sys>', '<page>', '<partial_bar>', 'bar', 'bar-light-heavy', 'bar-repeat-right', 'bar-double',
]);
const BF_FULL_HEADER_SET = new Set([
    '<schema:full>', '<schema:v1>', '<schema:v2a>',
    '<score_meta>', '<group>', '<part>', '<staff-def>', '<transpose>',
]);
function isValidTupRatioInt(tok) {
    if (typeof tok !== 'string' || !/^[1-9]\d*$/.test(tok))
        return false;
    const v = Number(tok);
    return Number.isInteger(v) && v >= 1 && v <= 128;
}
function sanitizeBekernFullTokens(raw) {
    const rawToks = Array.isArray(raw) ? raw.map((t) => String(t ?? '').trim()) : String(raw ?? '').split(/\s+/);
    const toks = [];
    let inPrevState = false;
    for (const t of rawToks) {
        if (!t || t === '<bos>' || t === '<pad>' || t === '<eos>')
            continue;
        if (t === '<prev_state>') {
            inPrevState = true;
            continue;
        }
        if (t === '</prev_state>') {
            inPrevState = false;
            continue;
        }
        if (inPrevState)
            continue;
        toks.push(t);
    }
    const out = [];
    let openTuplets = 0;
    let inOpenSpan = false;
    const n = toks.length;
    for (let i = 0; i < n; i++) {
        const t = toks[i];
        // Auto-close any open Layer-3 text span before <sys> / <page> (mirrors bekern_full.py:959-961)
        if ((t === '<sys>' || t === '<page>') && inOpenSpan) {
            out.push(BF_TEXT_CLOSE);
            inOpenSpan = false;
        }
        if (BF_TEXT_OPEN_SET.has(t)) {
            if (inOpenSpan) {
                out.push(BF_TEXT_CLOSE);
            }
            out.push(t);
            inOpenSpan = true;
            continue;
        }
        if (t === BF_TEXT_CLOSE) {
            if (inOpenSpan) {
                out.push(t);
                inOpenSpan = false;
            }
            continue;
        }
        if (inOpenSpan) {
            out.push(t);
            continue;
        }
        if (BF_BOUNDARY_STOP_SET.has(t)) {
            // Strip dangling note/rest prefixes right before <staff>/<sys>/<partial_bar>/bar* so
            // mscz-rs never hits `unexpected token "<staff>" in measure 0`.
            while (out.length > 0 && BF_DANGLING_PREFIX_SET.has(out[out.length - 1])) {
                out.pop();
            }
            if (t !== '<staff>') {
                openTuplets = 0;
            }
            out.push(t);
            continue;
        }
        // Recompose `tup-open <a> : <n>` -> `tup-open-{a}:{n}` (mirrors bekern_full.py:962-977)
        // and also handle `tup-open A / N` or `tup-open A N`; strip malformed `tup-open` (incl. leading "0").
        // Break immediately after consuming an atomic multi-char "10".."24" token so adjacent pitch octaves
        // never concatenate into "124".
        if (t === 'tup-open') {
            let j = i + 1;
            const aParts = [];
            while (j < n && (DIGIT_SET.has(toks[j]) || BF_TUP_ATOMIC_MULTI_SET.has(toks[j])) && aParts.length < 3) {
                const curTok = toks[j];
                if (aParts.length === 0 && curTok === '0') {
                    break; // reject leading "0"
                }
                aParts.push(curTok);
                j += 1;
                if (BF_TUP_ATOMIC_MULTI_SET.has(curTok)) {
                    break; // atomic multi-char "10".."24": stop immediately
                }
            }
            if (aParts.length > 0 && j < n && (toks[j] === ':' || toks[j] === '/')) {
                let k = j + 1;
                const nParts = [];
                while (k < n && (DIGIT_SET.has(toks[k]) || BF_TUP_ATOMIC_MULTI_SET.has(toks[k])) && nParts.length < 3) {
                    const curTok = toks[k];
                    if (nParts.length === 0 && curTok === '0') {
                        break; // reject leading "0"
                    }
                    nParts.push(curTok);
                    k += 1;
                    if (BF_TUP_ATOMIC_MULTI_SET.has(curTok)) {
                        break; // atomic multi-char "10".."24": stop immediately
                    }
                }
                const aStr = aParts.join('');
                const nStr = nParts.join('');
                if (isValidTupRatioInt(aStr) && isValidTupRatioInt(nStr)) {
                    out.push(`tup-open-${aStr}:${nStr}`);
                    openTuplets += 1;
                    i = k - 1;
                    continue;
                }
                // Malformed colon/slash tuplet: strip opener + stray partial args
                i = k - 1;
                continue;
            }
            // Space-separated `tup-open A N` (two valid positive ints 1..128)
            const a = toks[i + 1];
            const b = toks[i + 2];
            if (isValidTupRatioInt(a) && isValidTupRatioInt(b)) {
                out.push('tup-open', a, b);
                openTuplets += 1;
                i += 2;
                continue;
            }
            // Malformed / truncated `tup-open` (e.g. `tup-open quarter C 4` or `tup-open 3 bar` or `tup-open 0`):
            // drop `tup-open` and any lone stray digit arg so mscz-rs WASM never fails.
            if (a !== undefined && /^\d+$/.test(a)) {
                i += 1;
            }
            continue;
        }
        // Recompose `<multirest> <digits...>` -> `<multirest> multirest-{n}` (mirrors bekern_full.py:978-990)
        if (t === '<multirest>') {
            let j = i + 1;
            const dParts = [];
            while (j < n && (DIGIT_SET.has(toks[j]) || BF_TUP_ATOMIC_MULTI_SET.has(toks[j])) && dParts.length < 4) {
                const curTok = toks[j];
                dParts.push(curTok);
                j += 1;
                if (BF_TUP_ATOMIC_MULTI_SET.has(curTok))
                    break;
            }
            out.push('<multirest>');
            if (dParts.length > 0) {
                out.push(`multirest-${dParts.join('')}`);
                i = j - 1;
            }
            continue;
        }
        if (t.startsWith('tup-open-') || t.startsWith('tuplet-start')) {
            openTuplets += 1;
            out.push(t);
            continue;
        }
        if (t === 'tup-close' || t === 'tuplet-stop') {
            if (openTuplets > 0) {
                openTuplets -= 1;
                out.push(t);
            }
            continue;
        }
        out.push(t);
    }
    if (inOpenSpan) {
        out.push(BF_TEXT_CLOSE);
    }
    while (out.length > 0 && BF_DANGLING_PREFIX_SET.has(out[out.length - 1])) {
        out.pop();
    }
    return stripSysLyrTextTokens(out).join(' ');
}
export function sanitizeBekernForMscz(rawText, { bekernFull = false } = {}) {
    const raw = String(rawText ?? '').trim();
    if (!raw)
        return '';
    if (bekernFull) {
        // Preserve all bekern-full tokens (265..746) while dropping special tokens
        // and dangling note/rest prefixes before <staff>/<sys>/bar* boundaries.
        return sanitizeBekernFullTokens(raw);
    }
    const allTokens = raw.split(/\s+/);
    const systems = [];
    let cur = [];
    let nextSep = null;
    for (const tok of allTokens) {
        if (tok === '<sys>' || tok === '<page>') {
            if (cur.length > 0) {
                const clean = sanitizeSingleSystem(cur);
                if (clean.length > 0) {
                    systems.push({ sep: systems.length === 0 ? null : nextSep, text: clean.join(' ') });
                    nextSep = tok;
                }
                else if (nextSep !== '<page>') {
                    nextSep = tok;
                }
                cur = [];
            }
            else if (systems.length > 0 && nextSep !== '<page>') {
                nextSep = tok;
            }
        }
        else {
            cur.push(tok);
        }
    }
    if (cur.length > 0) {
        const clean = sanitizeSingleSystem(cur);
        if (clean.length > 0) {
            systems.push({ sep: systems.length === 0 ? null : nextSep, text: clean.join(' ') });
        }
    }
    let res = '';
    for (let i = 0; i < systems.length; i++) {
        if (i > 0)
            res += ` ${systems[i].sep || '<sys>'} `;
        res += systems[i].text;
    }
    return res;
}
// ---------------------------------------------------------------------------
// Multi-Page Streaming Symbolic State Prefix & Cross-Page Header Carryover
// (JS twin of tmp-train/mvd/data.py extract_page_tail_state)
// ---------------------------------------------------------------------------
const TAIL_SPECIALS = new Set([
    '<pad>',
    '<bos>',
    '<eos>',
    '<prev_state>',
    '</prev_state>',
    '<partial_bar>',
]);
function inferStaffCount(chunks) {
    const m = chunks.length;
    if (m <= 1)
        return m;
    const firstClefs = chunks.map((ch) => ch.find((t) => isValidClef(t)) ?? null);
    const hasTime = chunks.map((ch) => ch.some((t) => isValidTime(t)));
    const distinctClefs = new Set(firstClefs.filter((c) => c !== null));
    if (distinctClefs.size <= 1)
        return 1;
    for (let p = 2; p <= m; p++) {
        if (m % p !== 0)
            continue;
        let ok = true;
        for (let i = 0; i < m; i++) {
            const ci = firstClefs[i];
            const cp = firstClefs[i % p];
            if (ci !== null && cp !== null && ci !== cp) {
                ok = false;
                break;
            }
        }
        if (ok)
            return p;
    }
    let leadTime = 0;
    for (const ht of hasTime) {
        if (ht)
            leadTime += 1;
        else
            break;
    }
    if (leadTime >= 2 && m % leadTime === 0)
        return leadTime;
    return m;
}
function extractSingleStaffTail(chunks) {
    let activeClef = null;
    let activeKey = null;
    let activeTime = [];
    let lastWasTime = false;
    let measuresSinceTime = 0;
    const openTies = [];
    let slurDepth = 0;
    let openHairpin = null;
    let openRepeat = false;
    let hasBarContent = false;
    let inTextSpan = false;
    let lastStep = null;
    let lastPitch = null;
    for (const ch of chunks) {
        lastWasTime = false;
        for (const tok of ch) {
            if (inTextSpan) {
                if (tok === BF_TEXT_CLOSE)
                    inTextSpan = false;
                continue;
            }
            if (BF_TEXT_OPEN_SET.has(tok)) {
                inTextSpan = true;
                lastWasTime = false;
                continue;
            }
            if (tok === BF_TEXT_CLOSE || TAIL_SPECIALS.has(tok) || tok.startsWith('<schema:')) {
                lastWasTime = false;
                continue;
            }
            if (isValidClef(tok)) {
                activeClef = tok;
                lastStep = null;
                lastWasTime = false;
                continue;
            }
            if (isValidKey(tok)) {
                activeKey = tok;
                lastStep = null;
                lastWasTime = false;
                continue;
            }
            if (isValidTime(tok)) {
                if (lastWasTime && activeTime.length === 1 && activeTime[0] !== tok) {
                    activeTime.push(tok);
                }
                else {
                    activeTime = [tok];
                    measuresSinceTime = 0;
                }
                lastWasTime = true;
                lastStep = null;
                continue;
            }
            lastWasTime = false;
            if (BAR_CLOSE_SET.has(tok)) {
                hasBarContent = false;
                measuresSinceTime += 1;
                if (tok === 'bar-repeat-right')
                    openRepeat = false;
                lastStep = null;
                continue;
            }
            hasBarContent = true;
            if (tok === 'bar-repeat-left') {
                openRepeat = true;
                lastStep = null;
                continue;
            }
            if (tok === 'hairpin-cresc-start') {
                openHairpin = 'hairpin-cresc-start';
                lastStep = null;
                continue;
            }
            if (tok === 'hairpin-dim-start') {
                openHairpin = 'hairpin-dim-start';
                lastStep = null;
                continue;
            }
            if (tok === 'hairpin-stop') {
                openHairpin = null;
                lastStep = null;
                continue;
            }
            if (tok === 'slur-start') {
                slurDepth += 1;
                continue;
            }
            if (tok === 'slur-stop') {
                if (slurDepth > 0)
                    slurDepth -= 1;
                continue;
            }
            if (STEP_SET.has(tok)) {
                lastStep = tok;
                continue;
            }
            if (OCT_SET.has(tok) && lastStep !== null) {
                lastPitch = `${lastStep} ${tok}`;
                lastStep = null;
                continue;
            }
            if (tok === 'tie-start') {
                if (lastPitch !== null && !openTies.includes(lastPitch)) {
                    openTies.push(lastPitch);
                }
                continue;
            }
            if (tok === 'tie-stop') {
                if (lastPitch !== null) {
                    const idx = openTies.indexOf(lastPitch);
                    if (idx >= 0)
                        openTies.splice(idx, 1);
                }
                continue;
            }
            if (!ALTER_SET.has(tok) && tok !== 'dot') {
                lastStep = null;
            }
        }
    }
    const out = [];
    if (activeClef !== null)
        out.push(activeClef);
    if (activeKey !== null)
        out.push(activeKey);
    if (activeTime.length === 2 && (measuresSinceTime % 2) === 1) {
        out.push(activeTime[1], activeTime[0]);
    }
    else if (activeTime.length > 0) {
        out.push(...activeTime);
    }
    for (const pitchKey of openTies) {
        const [step, oct] = pitchKey.split(' ');
        out.push('tie-start', step, oct);
    }
    if (slurDepth > 0)
        out.push('slur-start');
    if (openHairpin !== null)
        out.push(openHairpin);
    if (openRepeat)
        out.push('bar-repeat-left');
    if (hasBarContent)
        out.push('<partial_bar>');
    return out;
}
const FULL_SCHEMA_STRUCTURAL_STARTS = new Set([
    '<group>',
    '<part>',
    '<staff-def>',
    '<staff>',
    '<score_meta>',
]);
function extractLeadingScoreMetaBlock(rawTokens) {
    if (!Array.isArray(rawTokens) || rawTokens.length === 0)
        return [];
    let start = 0;
    if (rawTokens[start] === '<schema:full>')
        start += 1;
    if (rawTokens[start] !== '<score_meta>')
        return [];
    const end = rawTokens.indexOf('</score_meta>', start + 1);
    if (end < 0)
        return [];
    return rawTokens.slice(start, end + 1);
}
function splitSystemByMeasureLocalStaff(sysToks) {
    const HEADER_STRUCT = new Set(['<group>', '<part>', '<staff-def>', '<transpose>']);
    const GROUP_SYMS = new Set(['brace', 'bracket', 'square', 'line', 'none']);
    const headerBlocks = [];
    let curHdr = [];
    let idx = 0;
    const n = sysToks.length;
    let inSpan = false;
    while (idx < n) {
        const t = sysToks[idx];
        if (inSpan) {
            curHdr.push(t);
            if (t === BF_TEXT_CLOSE)
                inSpan = false;
            idx += 1;
            continue;
        }
        if (t === '<part_name>') {
            if (curHdr.length > 0 && curHdr.some((x) => isValidClef(x))) {
                headerBlocks.push(curHdr);
                curHdr = [];
            }
            curHdr.push(t);
            inSpan = true;
            idx += 1;
            continue;
        }
        if (HEADER_STRUCT.has(t) || t.startsWith('lines-') || GROUP_SYMS.has(t)) {
            if ((t === '<staff-def>' || t === '<part>') && curHdr.length > 0 && curHdr.some((x) => isValidClef(x))) {
                headerBlocks.push(curHdr);
                curHdr = [];
            }
            curHdr.push(t);
            idx += 1;
            continue;
        }
        if (isValidClef(t)) {
            if (curHdr.length > 0 && curHdr.some((x) => isValidClef(x))) {
                headerBlocks.push(curHdr);
                curHdr = [];
            }
            curHdr.push(t);
            idx += 1;
            continue;
        }
        if (isValidKey(t) || isValidTime(t)) {
            curHdr.push(t);
            idx += 1;
            continue;
        }
        if (curHdr.length > 0 &&
            (curHdr[curHdr.length - 1] === '<transpose>' ||
                (curHdr.length >= 2 && curHdr[curHdr.length - 2] === '<transpose>'))) {
            curHdr.push(t);
            idx += 1;
            continue;
        }
        break;
    }
    if (curHdr.length > 0)
        headerBlocks.push(curHdr);
    const body = sysToks.slice(idx);
    const measures = [];
    let curStaves = [[]];
    inSpan = false;
    for (const t of body) {
        if (inSpan) {
            if (t === BF_TEXT_CLOSE)
                inSpan = false;
            continue;
        }
        if (BF_TEXT_OPEN_SET.has(t)) {
            inSpan = true;
            continue;
        }
        if (t === BF_TEXT_CLOSE)
            continue;
        if (t === '<staff>') {
            curStaves.push([]);
        }
        else if (BAR_CLOSE_SET.has(t)) {
            measures.push({ staves: curStaves, closeBar: t });
            curStaves = [[]];
        }
        else {
            curStaves[curStaves.length - 1].push(t);
        }
    }
    if (curStaves.some((s) => s.length > 0)) {
        measures.push({ staves: curStaves, closeBar: null });
    }
    let nStaves = Math.max(headerBlocks.length, 1);
    for (const m of measures) {
        if (m.staves.length > nStaves)
            nStaves = m.staves.length;
    }
    const perStaff = Array.from({ length: nStaves }, () => []);
    for (let s = 0; s < headerBlocks.length; s++) {
        perStaff[s].push(...headerBlocks[s]);
    }
    for (const m of measures) {
        for (let s = 0; s < nStaves; s++) {
            if (s < m.staves.length)
                perStaff[s].push(...m.staves[s]);
            if (m.closeBar !== null)
                perStaff[s].push(m.closeBar);
        }
    }
    return perStaff;
}
export function extractPageTailState(bekernStr) {
    const raw = String(bekernStr ?? '').trim();
    if (!raw)
        return [];
    const rawTokens = raw.split(/\s+/);
    const leadingScoreMeta = extractLeadingScoreMetaBlock(rawTokens);
    const tokens = [];
    let inPrevState = false;
    let inScoreMeta = false;
    for (const tok of rawTokens) {
        if (tok === '<prev_state>') {
            inPrevState = true;
            continue;
        }
        if (tok === '</prev_state>') {
            inPrevState = false;
            continue;
        }
        if (tok === '<score_meta>') {
            inScoreMeta = true;
            continue;
        }
        if (tok === '</score_meta>') {
            inScoreMeta = false;
            continue;
        }
        if (inPrevState || inScoreMeta || tok === '<schema:full>' || TAIL_SPECIALS.has(tok))
            continue;
        tokens.push(tok);
    }
    if (tokens.length === 0)
        return leadingScoreMeta;
    const chunks = [];
    let cur = [];
    for (const tok of tokens) {
        if (tok === '<sys>') {
            if (cur.length > 0) {
                chunks.push(cur);
                cur = [];
            }
        }
        else {
            cur.push(tok);
        }
    }
    if (cur.length > 0)
        chunks.push(cur);
    if (chunks.length === 0)
        return leadingScoreMeta;
    const usesMeasureLocalStaff = chunks.some((ch) => ch.includes('<staff>'));
    let staffChunks;
    if (usesMeasureLocalStaff) {
        const perSys = chunks.map((ch) => splitSystemByMeasureLocalStaff(ch));
        const nStaves = Math.max(1, ...perSys.map((p) => p.length));
        staffChunks = Array.from({ length: nStaves }, () => []);
        for (const sList of perSys) {
            for (let s = 0; s < sList.length; s++) {
                if (sList[s].length > 0)
                    staffChunks[s].push(sList[s]);
            }
        }
    }
    else {
        const nStaves = inferStaffCount(chunks);
        staffChunks = Array.from({ length: nStaves }, () => []);
        for (let i = 0; i < chunks.length; i++) {
            staffChunks[i % nStaves].push(chunks[i]);
        }
    }
    const result = leadingScoreMeta.length > 0 ? [...leadingScoreMeta] : [];
    let hasStaffTail = false;
    for (const sChunks of staffChunks) {
        const sTail = extractSingleStaffTail(sChunks);
        if (sTail.length === 0)
            continue;
        if (hasStaffTail)
            result.push('<staff>');
        result.push(...sTail);
        hasStaffTail = true;
    }
    return result;
}
function parseTailStateHeaders(prevTailState) {
    const toks = Array.isArray(prevTailState)
        ? prevTailState.map((t) => String(t ?? '').trim()).filter(Boolean)
        : String(prevTailState ?? '').trim().split(/\s+/).filter(Boolean);
    if (toks.length === 0)
        return [];
    const staves = [];
    let cur = { clef: null, key: null, times: [] };
    let inScoreMeta = false;
    let lastWasTime = false;
    const flush = () => {
        if (cur.clef || cur.key || cur.times.length > 0) {
            staves.push(cur);
        }
        cur = { clef: null, key: null, times: [] };
        lastWasTime = false;
    };
    for (const t of toks) {
        if (t === '<score_meta>') {
            inScoreMeta = true;
            continue;
        }
        if (t === '</score_meta>') {
            inScoreMeta = false;
            continue;
        }
        if (inScoreMeta)
            continue;
        if (t === '<staff>' || t === '<sys>') {
            flush();
        }
        else if (isValidClef(t)) {
            cur.clef = t;
            lastWasTime = false;
        }
        else if (isValidKey(t)) {
            cur.key = t;
            lastWasTime = false;
        }
        else if (isValidTime(t)) {
            if (lastWasTime && cur.times.length === 1 && cur.times[0] !== t) {
                cur.times.push(t);
            }
            else {
                cur.times = [t];
            }
            lastWasTime = true;
        }
        else {
            lastWasTime = false;
        }
    }
    flush();
    return staves;
}
/**
 * Carry over omitted Page 2+ headers (time-*, missing key* / clef-*, and
 * Page-1 `<score_meta>...</score_meta>` on `<schema:full>` multi-page uploads)
 * from the previous page's extracted tail state into each system/staff chunk.
 */
export function applyCrossPageHeaderCarryover(pageBekern, prevTailState) {
    const raw = String(pageBekern ?? '').trim();
    if (!raw)
        return '';
    const prevToks = Array.isArray(prevTailState)
        ? prevTailState.map((t) => String(t ?? '').trim()).filter(Boolean)
        : String(prevTailState ?? '').trim().split(/\s+/).filter(Boolean);
    const prevScoreMeta = extractLeadingScoreMetaBlock(prevToks);
    const prevStaves = parseTailStateHeaders(prevToks);
    if (prevStaves.length === 0 && prevScoreMeta.length === 0)
        return raw;
    const rawTokens = raw.split(/\s+/).filter(Boolean);
    const isFullSchema = rawTokens[0] === '<schema:full>';
    const prefixToks = [];
    let bodyTokens = rawTokens;
    let hadLeadingSys = false;
    if (isFullSchema) {
        let idx = 1;
        prefixToks.push('<schema:full>');
        if (rawTokens[idx] === '<score_meta>') {
            const endMeta = rawTokens.indexOf('</score_meta>', idx + 1);
            if (endMeta >= 0) {
                prefixToks.push(...rawTokens.slice(idx, endMeta + 1));
                idx = endMeta + 1;
            }
        }
        else if (prevScoreMeta.length > 0) {
            prefixToks.push(...prevScoreMeta);
        }
        if (rawTokens[idx] === '<sys>') {
            hadLeadingSys = true;
            idx += 1;
        }
        bodyTokens = rawTokens.slice(idx);
    }
    if (prevStaves.length === 0 || bodyTokens.length === 0) {
        if (!isFullSchema)
            return raw;
        const out = [...prefixToks];
        if (hadLeadingSys)
            out.push('<sys>');
        if (bodyTokens.length > 0)
            out.push(...bodyTokens);
        return out.join(' ');
    }
    const runningStaves = prevStaves.map((s) => ({
        clef: s.clef,
        key: s.key,
        times: Array.isArray(s.times) ? [...s.times] : (s.time ? [s.time] : []),
        altParity: 0,
    }));
    const rawSystems = bodyTokens.join(' ').split(/\s*<sys>\s*/).filter(Boolean);
    if (rawSystems.length === 0) {
        if (!isFullSchema)
            return raw;
        return hadLeadingSys ? `${prefixToks.join(' ')} <sys>` : prefixToks.join(' ');
    }
    const outSystems = [];
    for (let idx = 0; idx < rawSystems.length; idx++) {
        const toks = rawSystems[idx].split(/\s+/).filter(Boolean);
        if (toks.length === 0)
            continue;
        let finalToks;
        if (isFullSchema && FULL_SCHEMA_STRUCTURAL_STARTS.has(toks[0])) {
            // Partition opening multi-staff header into per-staff blocks 0..K-1 indexed by runningStaves[staffIdx]
            const HEADER_STRUCT = new Set(['<group>', '<part>', '<staff-def>', '<transpose>']);
            const GROUP_SYMS = new Set(['brace', 'bracket', 'square', 'line', 'none']);
            const hdrOut = [];
            let pos = 0;
            let staffIdx = 0;
            let blockLead = [];
            let blockClef = null;
            let blockKey = null;
            let blockTimes = [];
            let lastWasTime = false;
            let inSpan = false;
            const flushStaffHeader = () => {
                if (blockLead.length === 0 && !blockClef && !blockKey && blockTimes.length === 0)
                    return;
                const st = runningStaves[Math.min(staffIdx, runningStaves.length - 1)];
                const effClef = blockClef || st.clef;
                const effKey = blockKey || st.key;
                let effTimes = blockTimes.length > 0 ? blockTimes : st.times;
                if (blockTimes.length === 0 && effTimes.length === 2 && st.altParity === 1) {
                    effTimes = [effTimes[1], effTimes[0]];
                }
                hdrOut.push(...blockLead);
                if (effClef)
                    hdrOut.push(effClef);
                if (effKey)
                    hdrOut.push(effKey);
                if (effTimes.length > 0)
                    hdrOut.push(...effTimes);
                if (effClef)
                    st.clef = effClef;
                if (effKey)
                    st.key = effKey;
                if (blockTimes.length > 0) {
                    st.times = [...blockTimes];
                    st.altParity = 0;
                }
                staffIdx += 1;
                blockLead = [];
                blockClef = null;
                blockKey = null;
                blockTimes = [];
                lastWasTime = false;
            };
            while (pos < toks.length) {
                const t = toks[pos];
                if (inSpan) {
                    blockLead.push(t);
                    if (t === BF_TEXT_CLOSE)
                        inSpan = false;
                    pos += 1;
                    continue;
                }
                if (t === '<part_name>') {
                    if (blockClef || blockKey || blockTimes.length > 0)
                        flushStaffHeader();
                    blockLead.push(t);
                    inSpan = true;
                    pos += 1;
                    continue;
                }
                if (HEADER_STRUCT.has(t) || t.startsWith('lines-') || GROUP_SYMS.has(t)) {
                    if ((t === '<staff-def>' || t === '<part>') && (blockClef || blockKey || blockTimes.length > 0)) {
                        flushStaffHeader();
                    }
                    blockLead.push(t);
                    pos += 1;
                    continue;
                }
                if (isValidClef(t)) {
                    if (blockClef)
                        flushStaffHeader();
                    blockClef = t;
                    lastWasTime = false;
                    pos += 1;
                    continue;
                }
                if (isValidKey(t)) {
                    blockKey = t;
                    lastWasTime = false;
                    pos += 1;
                    continue;
                }
                if (isValidTime(t)) {
                    if (lastWasTime && blockTimes.length === 1 && blockTimes[0] !== t) {
                        blockTimes.push(t);
                    }
                    else {
                        blockTimes = [t];
                    }
                    lastWasTime = true;
                    pos += 1;
                    continue;
                }
                break;
            }
            flushStaffHeader();
            finalToks = [...hdrOut, ...toks.slice(pos)];
            // Update altParity across completed bars in this system
            let barCount = 0;
            for (const t of toks.slice(pos)) {
                if (BAR_CLOSE_SET.has(t))
                    barCount += 1;
            }
            if (barCount % 2 === 1) {
                for (const st of runningStaves) {
                    if (st.times.length === 2)
                        st.altParity ^= 1;
                }
            }
        }
        else {
            const staff = runningStaves[idx % runningStaves.length];
            let headerEnd = 0;
            let leadClef = null;
            let leadKey = null;
            let leadTimes = [];
            let lastWasTime = false;
            while (headerEnd < toks.length) {
                const t = toks[headerEnd];
                if (isValidClef(t)) {
                    leadClef = t;
                    lastWasTime = false;
                    headerEnd += 1;
                }
                else if (isValidKey(t)) {
                    leadKey = t;
                    lastWasTime = false;
                    headerEnd += 1;
                }
                else if (isValidTime(t)) {
                    if (lastWasTime && leadTimes.length === 1 && leadTimes[0] !== t) {
                        leadTimes.push(t);
                    }
                    else {
                        leadTimes = [t];
                    }
                    lastWasTime = true;
                    headerEnd += 1;
                }
                else {
                    break;
                }
            }
            if (leadClef && leadKey && leadTimes.length > 0) {
                finalToks = toks;
            }
            else {
                const mergedHeader = [];
                const effClef = leadClef || staff.clef;
                const effKey = leadKey || staff.key;
                let effTimes = leadTimes.length > 0 ? leadTimes : staff.times;
                if (leadTimes.length === 0 && effTimes.length === 2 && staff.altParity === 1) {
                    effTimes = [effTimes[1], effTimes[0]];
                }
                if (effClef)
                    mergedHeader.push(effClef);
                if (effKey)
                    mergedHeader.push(effKey);
                if (effTimes.length > 0)
                    mergedHeader.push(...effTimes);
                finalToks = [...mergedHeader, ...toks.slice(headerEnd)];
            }
            // Update running staff state across the chunk so mid-page changes & altParity propagate.
            let runLastWasTime = false;
            for (const t of finalToks) {
                if (isValidClef(t)) {
                    staff.clef = t;
                    runLastWasTime = false;
                }
                else if (isValidKey(t)) {
                    staff.key = t;
                    runLastWasTime = false;
                }
                else if (isValidTime(t)) {
                    if (runLastWasTime && staff.times.length === 1 && staff.times[0] !== t) {
                        staff.times.push(t);
                    }
                    else {
                        staff.times = [t];
                        staff.altParity = 0;
                    }
                    runLastWasTime = true;
                }
                else {
                    runLastWasTime = false;
                    if (BAR_CLOSE_SET.has(t) && staff.times.length === 2) {
                        staff.altParity ^= 1;
                    }
                }
            }
        }
        outSystems.push(finalToks.join(' '));
    }
    const carriedBody = outSystems.join(' <sys> ');
    if (!isFullSchema)
        return carriedBody;
    const head = prefixToks.join(' ');
    return hadLeadingSys ? `${head} <sys> ${carriedBody}` : `${head} ${carriedBody}`;
}
/**
 * Layer-4 `system_strip_fallback` & 1-retry `gated_no_dewarp` trigger decision helper,
 * plus `applyBlankIlmsPenalty` (`Blank-ILMS` logit adjustment on high-confidence tokens).
 */
export function shouldTriggerPageRescue({ emittedSystems = 0, expectedSysCount = null, usedDewarp = false, } = {}) {
    const pred = typeof expectedSysCount === 'number' && Number.isFinite(expectedSysCount)
        ? expectedSysCount
        : null;
    const underEmitted = pred !== null && pred >= 1.5 && emittedSystems < Math.round(pred);
    return {
        retryNoDewarp: Boolean(usedDewarp && underEmitted),
        escalateStripFallback: Boolean(underEmitted),
    };
}
export function applyBlankIlmsPenalty(imgLogits, blankLogits, { alpha = 0.0, confThr = 0.85 } = {}) {
    if (!imgLogits || !blankLogits || alpha <= 0)
        return imgLogits;
    const n = Math.min(imgLogits.length, blankLogits.length);
    let maxV = -Infinity;
    for (let i = 0; i < n; i++) {
        if (Number.isFinite(imgLogits[i]) && imgLogits[i] > maxV)
            maxV = imgLogits[i];
    }
    if (!Number.isFinite(maxV))
        return imgLogits;
    let sumExp = 0;
    for (let i = 0; i < n; i++) {
        if (Number.isFinite(imgLogits[i]) && imgLogits[i] - maxV > -40) {
            sumExp += Math.exp(imgLogits[i] - maxV);
        }
    }
    const topProb = sumExp > 0 ? 1.0 / sumExp : 0.0;
    if (topProb < confThr)
        return imgLogits;
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
        const v = imgLogits[i];
        const b = blankLogits[i];
        out[i] = Number.isFinite(v) && Number.isFinite(b) ? v - alpha * b : v;
    }
    return out;
}
export { BarAnchorMonitor, runBarKvRewind, remainingBeatForbiddenIds };
/**
 * Optional 1-shot KV-cache prefix prefill for `<prev_state> ... </prev_state>`.
 * Completely no-op when `prevStateIds` is omitted/empty or `<prev_state>` is
 * not present in `tokenToId` (existing checkpoints work identically).
 */
export async function prefillPrevStateKv({ ort, decoderSession, encOutputs, pastK, pastV, nLayers, prevStateIds, prevStateTokens = null, tokenToId, useMtp, }) {
    // Strip non-vocab leadingScoreMeta (`<score_meta>...</score_meta>`) before neural tokenToId lookup
    let resolvedIds = prevStateIds;
    if ((!Array.isArray(resolvedIds) || resolvedIds.length === 0) && Array.isArray(prevStateTokens) && tokenToId) {
        const cleanIds = [];
        let inScoreMeta = false;
        for (const tok of prevStateTokens) {
            if (tok === '<score_meta>') {
                inScoreMeta = true;
                continue;
            }
            if (tok === '</score_meta>') {
                inScoreMeta = false;
                continue;
            }
            if (inScoreMeta)
                continue;
            const tid = tokenToId[tok];
            if (tid !== undefined)
                cleanIds.push(tid);
        }
        resolvedIds = cleanIds;
    }
    if (!Array.isArray(resolvedIds) ||
        resolvedIds.length === 0 ||
        !tokenToId ||
        tokenToId['<prev_state>'] === undefined) {
        return { pastK, pastV, prefilledLen: 0 };
    }
    const L = resolvedIds.length;
    if (useMtp) {
        // WebGPU MTP-4 decoder accepts dynamic [1, L] token_ids -> 1-shot prefill!
        const tokenIdsTensor = new ort.Tensor('int64', BigInt64Array.from(resolvedIds.map((id) => BigInt(id))), [1, L]);
        const stepPosTensor = new ort.Tensor('int64', BigInt64Array.from([0n]), [1]);
        const feeds = {
            token_ids: tokenIdsTensor,
            step_pos: stepPosTensor,
        };
        for (let i = 0; i < nLayers; i++) {
            feeds[`past_k_${i}`] = pastK[i];
            feeds[`past_v_${i}`] = pastV[i];
            feeds[`cross_k_${i}`] = encOutputs[`cross_k_${i}`];
            feeds[`cross_v_${i}`] = encOutputs[`cross_v_${i}`];
        }
        let out;
        try {
            out = await decoderSession.run(feeds);
        }
        finally {
            disposeTensorSafeWorker(tokenIdsTensor);
            disposeTensorSafeWorker(stepPosTensor);
        }
        const nextPastK = [];
        const nextPastV = [];
        for (let i = 0; i < nLayers; i++) {
            nextPastK.push(out[`present_k_${i}`]);
            nextPastV.push(out[`present_v_${i}`]);
        }
        for (const t of pastK)
            disposeTensorSafeWorker(t);
        for (const t of pastV)
            disposeTensorSafeWorker(t);
        disposeTensorSafeWorker(out.logits);
        for (const k of ['mtp_logits_0', 'mtp_logits_1', 'mtp_logits_2']) {
            disposeTensorSafeWorker(out[k]);
        }
        return { pastK: nextPastK, pastV: nextPastV, prefilledLen: L };
    }
    // Standard single-step WASM decoder fallback: step through prefix tokens
    let curPastK = pastK;
    let curPastV = pastV;
    try {
        for (let p = 0; p < L; p++) {
            const tokenIdTensor = new ort.Tensor('int64', BigInt64Array.from([BigInt(resolvedIds[p])]), [1, 1]);
            const stepPosTensor = new ort.Tensor('int64', BigInt64Array.from([BigInt(p)]), [1]);
            const feeds = {
                token_id: tokenIdTensor,
                step_pos: stepPosTensor,
            };
            for (let i = 0; i < nLayers; i++) {
                feeds[`past_k_${i}`] = curPastK[i];
                feeds[`past_v_${i}`] = curPastV[i];
                feeds[`cross_k_${i}`] = encOutputs[`cross_k_${i}`];
                feeds[`cross_v_${i}`] = encOutputs[`cross_v_${i}`];
            }
            let out;
            try {
                out = await decoderSession.run(feeds);
            }
            finally {
                disposeTensorSafeWorker(tokenIdTensor);
                disposeTensorSafeWorker(stepPosTensor);
            }
            const nextPastK = [];
            const nextPastV = [];
            for (let i = 0; i < nLayers; i++) {
                nextPastK.push(out[`present_k_${i}`]);
                nextPastV.push(out[`present_v_${i}`]);
            }
            for (const t of curPastK)
                disposeTensorSafeWorker(t);
            for (const t of curPastV)
                disposeTensorSafeWorker(t);
            disposeTensorSafeWorker(out.logits);
            curPastK = nextPastK;
            curPastV = nextPastV;
        }
        return { pastK: curPastK, pastV: curPastV, prefilledLen: L };
    }
    catch (err) {
        if (curPastK !== pastK) {
            for (const t of curPastK)
                disposeTensorSafeWorker(t);
        }
        if (curPastV !== pastV) {
            for (const t of curPastV)
                disposeTensorSafeWorker(t);
        }
        throw err;
    }
}
function splitSystemIntoHeaderAndMeasures(sysText, { bekernFull = false } = {}) {
    const toks = sysText.split(/\s+/).filter(Boolean);
    const header = [];
    let i = 0;
    while (i < toks.length) {
        const tok = toks[i];
        const cls = classifyBekernToken(tok);
        if ((cls & CLS_HEADER) !== 0) {
            header.push(tok);
            i += 1;
        }
        else if (bekernFull && tok === '<score_meta>') {
            // Preserve full <score_meta> ... </score_meta> header block for measure probes.
            header.push(tok);
            i += 1;
            while (i < toks.length) {
                header.push(toks[i]);
                const done = toks[i] === '</score_meta>';
                i += 1;
                if (done)
                    break;
            }
        }
        else if (bekernFull && tok === '<part_name>') {
            // Preserve full <part_name> ... </text_span> header block for measure probes.
            header.push(tok);
            i += 1;
            while (i < toks.length) {
                header.push(toks[i]);
                const done = toks[i] === '</text_span>';
                i += 1;
                if (done)
                    break;
            }
        }
        else if (bekernFull &&
            (BF_FULL_HEADER_SET.has(tok) ||
                tok.startsWith('trans-') ||
                tok.startsWith('diat-') ||
                tok.startsWith('chrom-'))) {
            header.push(tok);
            i += 1;
        }
        else if ((cls & CLS_TIME_KW) !== 0) {
            // Compositional time signature in header: time <num> / <den>
            let j = i + 1;
            const numToks = [];
            while (j < toks.length && DIGIT_SET.has(toks[j]) && numToks.length < 2) {
                numToks.push(toks[j]);
                j += 1;
            }
            if (numToks.length > 0 && j < toks.length && toks[j] === '/') {
                j += 1;
                const denToks = [];
                while (j < toks.length && DIGIT_SET.has(toks[j]) && denToks.length < 2) {
                    denToks.push(toks[j]);
                    j += 1;
                }
                if (denToks.length > 0) {
                    header.push(tok, ...numToks, '/', ...denToks);
                    i = j;
                    continue;
                }
            }
            break;
        }
        else {
            break;
        }
    }
    const measures = [];
    let cur = [];
    for (; i < toks.length; i++) {
        const t = toks[i];
        cur.push(t);
        if (BAR_CLOSE_SET.has(t)) {
            measures.push(cur);
            cur = [];
        }
    }
    if (cur.length > 0)
        measures.push(cur);
    return { header, measures };
}
export function compileBekernWithFallback(rawBekern, title, { toMsczAndMusicXml = null, toMscz = null, toMusicXml = null, validateSyntax = null, onWarn = null, bekernFull = false, } = {}) {
    const hasCustomSplit = typeof toMscz === 'function' || typeof toMusicXml === 'function';
    const effToMscz = toMscz ?? bekernToMscz;
    const effToMusicXml = toMusicXml ?? bekernToMusicXml;
    const compileBoth = typeof toMsczAndMusicXml === 'function'
        ? toMsczAndMusicXml
        : hasCustomSplit
            ? (txt, t) => ({
                msczBytes: effToMscz(txt, t),
                musicXml: effToMusicXml(txt, t),
            })
            : bekernToMsczAndMusicXml;
    const probeValid = typeof validateSyntax === 'function'
        ? validateSyntax
        : hasCustomSplit
            ? (probe) => {
                try {
                    effToMscz(probe, title);
                    return true;
                }
                catch {
                    return false;
                }
            }
            : validateBekernSyntax;
    const sanitized = sanitizeBekernForMscz(rawBekern, { bekernFull });
    try {
        const { msczBytes, musicXml } = compileBoth(sanitized, title);
        return { msczBytes, musicXml, bekern: sanitized, usedFallback: false, droppedMeasures: 0 };
    }
    catch (firstErr) {
        // Parity with `assembly-serialize bekern2musicxml --lenient`: before dropping
        // entire measures, try Rust WASM's lenient token recovery (skips stray
        // accidentals/modifiers while preserving every measure & note).
        if (!hasCustomSplit && typeof toMsczAndMusicXml !== 'function') {
            try {
                const { msczBytes, musicXml } = bekernToMsczAndMusicXmlLenient(sanitized, title);
                if (typeof onWarn === 'function') {
                    onWarn(`mscz-rs strict compile failed (${firstErr instanceof Error ? firstErr.message : String(firstErr)}); recovered cleanly with --lenient mode`);
                }
                return { msczBytes, musicXml, bekern: sanitized, usedFallback: false, droppedMeasures: 0, usedLenient: true };
            }
            catch (_) {
                // Fall through to measure-by-measure recovery below.
            }
        }
        if (typeof onWarn === 'function') {
            onWarn(`mscz-rs compile failed after sanitize (${firstErr instanceof Error ? firstErr.message : String(firstErr)}); retrying with measure-by-measure fallback`);
        }
        const effBekernFull = Boolean(bekernFull || sanitized.trimStart().startsWith('<schema:full>'));
        let scorePrefix = '';
        let bodyToSplit = sanitized;
        if (effBekernFull) {
            const toks = sanitized.split(/\s+/).filter(Boolean);
            let pIdx = 0;
            if (pIdx < toks.length && toks[pIdx].startsWith('<schema:')) {
                pIdx += 1;
            }
            if (pIdx < toks.length && toks[pIdx] === '<score_meta>') {
                const endMeta = toks.indexOf('</score_meta>', pIdx + 1);
                if (endMeta >= 0) {
                    pIdx = endMeta + 1;
                }
            }
            if (pIdx > 0) {
                scorePrefix = toks.slice(0, pIdx).join(' ');
                bodyToSplit = toks.slice(pIdx).join(' ');
            }
        }
        const splitPieces = bodyToSplit.split(/\s*(<sys>|<page>)\s*/);
        const rawSystemEntries = [];
        let pendingSep = null;
        for (const piece of splitPieces) {
            const trimmed = piece.trim();
            if (!trimmed)
                continue;
            if (trimmed === '<sys>' || trimmed === '<page>') {
                if (rawSystemEntries.length > 0 && pendingSep !== '<page>') {
                    pendingSep = trimmed;
                }
            }
            else {
                rawSystemEntries.push({ sep: rawSystemEntries.length === 0 ? null : (pendingSep || '<sys>'), text: trimmed });
                pendingSep = null;
            }
        }
        const keptSystems = [];
        let droppedMeasures = 0;
        let carrySep = null;
        for (const { sep, text: sysText } of rawSystemEntries) {
            const { header, measures } = splitSystemIntoHeaderAndMeasures(sysText, { bekernFull: effBekernFull });
            const keptMeasures = [];
            for (const mToks of measures) {
                const probeBody = [...header, ...mToks].join(' ');
                const probe = effBekernFull && !probeBody.startsWith('<schema:full>')
                    ? `<schema:full> ${probeBody}`
                    : probeBody;
                let ok = false;
                try {
                    ok = Boolean(probeValid(probe));
                }
                catch {
                    ok = false;
                }
                if (ok) {
                    keptMeasures.push(mToks.join(' '));
                }
                else {
                    droppedMeasures += 1;
                }
            }
            const effSep = carrySep === '<page>' ? '<page>' : (sep || carrySep || '<sys>');
            if (keptMeasures.length > 0) {
                keptSystems.push({ sep: effSep, text: [...header, ...keptMeasures].join(' ').trim() });
                carrySep = null;
            }
            else if (header.length > 0) {
                keptSystems.push({ sep: effSep, text: header.join(' ') });
                carrySep = null;
            }
            else if (keptSystems.length > 0 && sep === '<page>') {
                carrySep = '<page>';
            }
        }
        let bodyRecovered = '';
        for (let i = 0; i < keptSystems.length; i++) {
            if (i > 0)
                bodyRecovered += ` ${keptSystems[i].sep} `;
            bodyRecovered += keptSystems[i].text;
        }
        if (!bodyRecovered)
            throw firstErr;
        const recovered = scorePrefix ? `${scorePrefix} ${bodyRecovered}` : bodyRecovered;
        const { msczBytes, musicXml } = compileBoth(recovered, title);
        if (typeof onWarn === 'function') {
            onWarn(`mscz-rs measure-by-measure fallback succeeded (dropped ${droppedMeasures} malformed measure(s))`);
        }
        return { msczBytes, musicXml, bekern: recovered, usedFallback: true, droppedMeasures };
    }
}
// ---------------------------------------------------------------------------
// MTP-4 FSA-Verified Speculative Decoding Helpers
// ---------------------------------------------------------------------------
/**
 * Draft K-1 (typically 3) future tokens from MTP head logits using a cloned
 * BekernFsa so the committed FSA state is never mutated.
 */
export function draftMtpTokens(fsa, mtpLogitsList, vocabSize) {
    const draftFsa = fsa.clone();
    const drafts = new Array(mtpLogitsList.length);
    for (let i = 0; i < mtpLogitsList.length; i++) {
        const tok = draftFsa.selectNextToken(mtpLogitsList[i], vocabSize, 0);
        draftFsa.step(tok);
        drafts[i] = tok;
    }
    return drafts;
}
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
export function verifyMtpBatch(fsa, batchLogitsData, vocabSize, draftedTokens, eosId, maxRemaining = Infinity) {
    const K = draftedTokens.length + 1;
    const acceptedIds = [];
    let allMatched = true;
    let hitEos = false;
    for (let j = 0; j < K; j++) {
        if (acceptedIds.length >= maxRemaining) {
            allMatched = false;
            break;
        }
        const vTok = fsa.selectNextToken(batchLogitsData, vocabSize, j * vocabSize);
        fsa.step(vTok);
        acceptedIds.push(vTok);
        if (vTok === eosId) {
            hitEos = true;
            allMatched = j === K - 1;
            break;
        }
        if (j < draftedTokens.length && vTok !== draftedTokens[j]) {
            allMatched = false;
            break;
        }
    }
    return {
        acceptedIds,
        acceptedCount: acceptedIds.length,
        allMatched,
        hitEos,
    };
}
async function sliceKvTensor(ort, tensor, nHeads, keepLen, headDim) {
    const totalLen = tensor.dims[2];
    if (keepLen === totalLen)
        return tensor;
    const src = (typeof tensor.getData === 'function' ? await tensor.getData() : tensor.data);
    const dst = new Float32Array(nHeads * keepLen * headDim);
    const copyPerHead = keepLen * headDim;
    const strideSrc = totalLen * headDim;
    for (let h = 0; h < nHeads; h++) {
        const srcOff = h * strideSrc;
        dst.set(src.subarray(srcOff, srcOff + copyPerHead), h * copyPerHead);
    }
    if (typeof tensor.dispose === 'function')
        tensor.dispose();
    return new ort.Tensor('float32', dst, [1, nHeads, keepLen, headDim]);
}
const state = {
    initEpoch: 0,
    ort: null,
    wasmReady: false,
    modelsReady: false,
    isV2: false,
    v2Manifest: null,
    v2Target: null,
    backend: 'wasm',
    capabilities: { webgpu: false, shaderF16: false, webnn: false, wasm: true },
    firstEncodeLogged: false,
    firstDecodeLogged: false,
    numThreads: 1,
    useMtp: false,
    mtpK: 1,
    vocab: null,
    fsa: null,
    modelIo: null,
    modelRoot: '',
    modelKey: '',
    encoderSession: null,
    decoderSession: null,
    npuActiveEncoderKey: null,
    npuActiveEncoderSession: null,
    textDecoderSession: null,
    textDecoderFile: null,
    textDecoderPromise: null,
    ocrDetSession: null,
    ocrRecSession: null,
    ocrCharList: null,
    ocrManifest: null,
    ocrLoadPromise: null,
    ocrUnavailable: false,
    cancelRequested: false,
    cancelEpoch: 0,
};
/**
 * Resolve an optional Layer-3 `text_decoder` ONNX file path from a v2 `manifest.json`
 * (target-level or top-level). Returns `null` when absent (100% zero-overhead no-op).
 */
export function resolveManifestTextDecoderFile(v2Manifest, v2Target = null) {
    const entry = v2Target?.entry || null;
    const candidate = entry?.text_decoder_file ||
        entry?.text_decoder ||
        v2Manifest?.text_decoder_file ||
        v2Manifest?.text_decoder ||
        v2Manifest?.model?.text_decoder_file ||
        v2Manifest?.model?.text_decoder ||
        null;
    if (typeof candidate !== 'string')
        return null;
    const trimmed = candidate.trim();
    return trimmed.length > 0 ? trimmed : null;
}
async function ensureTextDecoderSession() {
    if (!state.textDecoderFile || !state.ort)
        return null;
    if (state.textDecoderSession)
        return state.textDecoderSession;
    if (state.textDecoderPromise)
        return state.textDecoderPromise;
    const url = `${state.modelRoot}/${state.textDecoderFile}`;
    const provider = state.backend === 'webgpu' ? 'webgpu' : 'wasm';
    const extraOpts = {};
    if (provider === 'webgpu') {
        const nLayers = state.vocab?.nDecLayers || 12;
        const outLoc = { text_logits: 'cpu' };
        for (let i = 0; i < nLayers; i++) {
            outLoc[`present_k_${i}`] = 'gpu-buffer';
            outLoc[`present_v_${i}`] = 'gpu-buffer';
        }
        extraOpts.preferredOutputLocation = outLoc;
    }
    const epoch = state.initEpoch;
    state.textDecoderPromise = createOrtSessionTimed(state.ort, url, provider, extraOpts, 'text_decoder')
        .then(async (sess) => {
        if (state.initEpoch !== epoch) {
            try {
                if (sess?.release)
                    await sess.release();
            }
            catch (_) { }
            return null;
        }
        state.textDecoderSession = sess;
        return sess;
    })
        .catch((err) => {
        sendWorkerLog('warn', `text_decoder lazy load failed (${url}): ${err instanceof Error ? err.message : String(err)}`);
        if (state.initEpoch === epoch) {
            state.textDecoderPromise = null;
        }
        return null;
    });
    return state.textDecoderPromise;
}
function disposeTensorSafeWorker(t) {
    if (t && typeof t.dispose === 'function') {
        try {
            t.dispose();
        }
        catch (_) { }
    }
}
/**
 * Lazily hydrate empty Layer-3 text spans (`<part_name>`, `<harm>`, `<dir>`,
 * `<tempo>`, `<reh>`, `<fb>`, `<sys_lyr>`) using `runTextSpanDecodeLoop` when
 * a model's `manifest.json` provides a `text_decoder` ONNX file.
 *
 * 100% zero-overhead no-op when `getTextDecoderSession` is absent or no empty
 * Layer-3 open spans exist in `tokens`.
 */
export async function hydrateLayer3TextSpans({ tokens, tokenIds = [], entropies = null, bosId = 1, ort = null, decoderSession = null, getTextDecoderSession, encOutputs = {}, nLayers = 0, nKvHeads = 0, headDim = 0, kvMode = 'dynamic_slice', staticDecT = null, shouldCancel = null, }) {
    const trackEnts = Array.isArray(entropies);
    if (!Array.isArray(tokens) || tokens.length === 0 || typeof getTextDecoderSession !== 'function') {
        return trackEnts ? { tokens, hydratedSpans: 0, entropies: entropies ?? undefined } : { tokens, hydratedSpans: 0 };
    }
    // Locate empty Layer-3 open spans (`<open_tok> </text_span>` or trailing `<open_tok>`).
    const openIndices = [];
    for (let i = 0; i < tokens.length; i++) {
        if (!isTextOpenToken(tokens[i]))
            continue;
        const nextTok = tokens[i + 1];
        if (nextTok === undefined || nextTok === TEXT_SPAN_CLOSE_TOKEN) {
            openIndices.push(i);
        }
    }
    if (openIndices.length === 0) {
        return trackEnts ? { tokens, hydratedSpans: 0, entropies: entropies ?? undefined } : { tokens, hydratedSpans: 0 };
    }
    const textDecoderSession = await getTextDecoderSession();
    if (!textDecoderSession || !ort) {
        return trackEnts ? { tokens, hydratedSpans: 0, entropies: entropies ?? undefined } : { tokens, hydratedSpans: 0 };
    }
    const crossK = new Array(nLayers);
    const crossV = new Array(nLayers);
    for (let i = 0; i < nLayers; i++) {
        crossK[i] = encOutputs[`cross_k_${i}`];
        crossV[i] = encOutputs[`cross_v_${i}`];
    }
    let prefillK = new Array(nLayers);
    let prefillV = new Array(nLayers);
    for (let i = 0; i < nLayers; i++) {
        prefillK[i] = new ort.Tensor('float32', new Float32Array(0), [1, nKvHeads, 0, headDim]);
        prefillV[i] = new ort.Tensor('float32', new Float32Array(0), [1, nKvHeads, 0, headDim]);
    }
    const canPrefillMusicKv = Boolean(decoderSession) &&
        kvMode !== 'static_ring_buffer' &&
        !staticDecT &&
        Array.isArray(tokenIds) &&
        tokenIds.length >= tokens.length;
    const fullPrefixIds = canPrefillMusicKv ? [bosId, ...tokenIds] : null;
    let prefixCursor = 0;
    let prefillPos = 0;
    const decodedByIdx = new Map();
    try {
        for (const openIdx of openIndices) {
            if (typeof shouldCancel === 'function' && shouldCancel())
                break;
            if (fullPrefixIds && decoderSession) {
                const targetLen = openIdx + 2; // bosId + tokens[0..openIdx]
                if (targetLen > prefixCursor) {
                    const chunk = fullPrefixIds.slice(prefixCursor, targetLen);
                    const tokTensor = new ort.Tensor('int64', BigInt64Array.from(chunk, (id) => BigInt(id)), [1, chunk.length]);
                    const posTensor = new ort.Tensor('int64', BigInt64Array.from([BigInt(prefillPos)]), [1]);
                    const feeds = { token_ids: tokTensor, step_pos: posTensor };
                    for (let i = 0; i < nLayers; i++) {
                        feeds[`past_k_${i}`] = prefillK[i];
                        feeds[`past_v_${i}`] = prefillV[i];
                        feeds[`cross_k_${i}`] = crossK[i];
                        feeds[`cross_v_${i}`] = crossV[i];
                    }
                    if (encOutputs?.mem_y_norm && (!Array.isArray(decoderSession?.inputNames) || decoderSession.inputNames.includes('mem_y_norm'))) {
                        feeds.mem_y_norm = encOutputs.mem_y_norm;
                    }
                    try {
                        const out = await decoderSession.run(feeds);
                        const nextK = new Array(nLayers);
                        const nextV = new Array(nLayers);
                        for (let i = 0; i < nLayers; i++) {
                            const pk = out[`present_k_${i}`];
                            const pv = out[`present_v_${i}`];
                            if (prefillK[i] !== pk)
                                disposeTensorSafeWorker(prefillK[i]);
                            if (prefillV[i] !== pv)
                                disposeTensorSafeWorker(prefillV[i]);
                            nextK[i] = pk;
                            nextV[i] = pv;
                        }
                        for (const [k, v] of Object.entries(out)) {
                            if (!k.startsWith('present_k_') && !k.startsWith('present_v_')) {
                                disposeTensorSafeWorker(v);
                            }
                        }
                        prefillK = nextK;
                        prefillV = nextV;
                        prefillPos += chunk.length;
                        prefixCursor = targetLen;
                    }
                    finally {
                        disposeTensorSafeWorker(tokTensor);
                        disposeTensorSafeWorker(posTensor);
                    }
                }
            }
            const spanRes = await runTextSpanDecodeLoop({
                ort,
                textDecoderSession: textDecoderSession,
                openToken: tokens[openIdx],
                pastK: prefillK,
                pastV: prefillV,
                crossK,
                crossV,
                memYNorm: encOutputs?.mem_y_norm ?? null,
                stepPos: prefillPos,
                shouldCancel,
            });
            if (spanRes?.cancelled)
                break;
            if (spanRes && spanRes.text) {
                decodedByIdx.set(openIdx, spanRes.text);
            }
        }
    }
    finally {
        for (let i = 0; i < nLayers; i++) {
            disposeTensorSafeWorker(prefillK[i]);
            disposeTensorSafeWorker(prefillV[i]);
        }
    }
    if (decodedByIdx.size === 0) {
        return trackEnts ? { tokens, hydratedSpans: 0, entropies: entropies ?? undefined } : { tokens, hydratedSpans: 0 };
    }
    const outTokens = [];
    const outEntropies = trackEnts ? [] : null;
    for (let i = 0; i < tokens.length; i++) {
        outTokens.push(tokens[i]);
        if (outEntropies && entropies)
            outEntropies.push(i < entropies.length ? entropies[i] : 0);
        const decodedText = decodedByIdx.get(i);
        if (decodedText !== undefined) {
            const payload = decodedText.split(/\s+/).filter(Boolean);
            for (const w of payload) {
                outTokens.push(w);
                if (outEntropies)
                    outEntropies.push(0);
            }
            if (tokens[i + 1] !== TEXT_SPAN_CLOSE_TOKEN) {
                outTokens.push(TEXT_SPAN_CLOSE_TOKEN);
                if (outEntropies)
                    outEntropies.push(0);
            }
        }
    }
    return trackEnts && outEntropies
        ? { tokens: outTokens, hydratedSpans: decodedByIdx.size, entropies: outEntropies }
        : { tokens: outTokens, hydratedSpans: decodedByIdx.size };
}
function normalizeVocab(raw) {
    let idToToken = [];
    if (Array.isArray(raw)) {
        idToToken = raw.slice();
    }
    else if (Array.isArray(raw.vocab)) {
        idToToken = raw.vocab.slice();
    }
    else if (Array.isArray(raw.id_to_token)) {
        idToToken = raw.id_to_token.slice();
    }
    else if (raw.id_to_token && typeof raw.id_to_token === 'object') {
        const entries = Object.entries(raw.id_to_token).map(([k, v]) => [Number(k), v]);
        const maxId = entries.reduce((m, [k]) => Math.max(m, k), -1);
        idToToken = new Array(maxId + 1).fill('<pad>');
        for (const [k, v] of entries)
            idToToken[k] = v;
    }
    else if (Array.isArray(raw.tokens)) {
        idToToken = raw.tokens.slice();
    }
    else {
        throw new Error('Unrecognized vocab.json format');
    }
    const rawObj = Array.isArray(raw) ? {} : raw;
    const tokenToId = {};
    for (let i = 0; i < idToToken.length; i++) {
        tokenToId[idToToken[i]] = i;
    }
    const padId = rawObj.pad_id ?? tokenToId['<pad>'] ?? 233;
    const bosId = rawObj.bos_id ?? tokenToId['<bos>'] ?? 234;
    const eosId = rawObj.eos_id ?? tokenToId['<eos>'] ?? 235;
    const sysId = rawObj.sys_id ?? tokenToId['<sys>'] ?? 236;
    const nHeads = rawObj.n_heads ?? 6;
    const selfKvHeads = rawObj.self_kv_heads ?? rawObj.n_kv_heads ?? nHeads;
    const vocabSize = rawObj.vocab_size ?? idToToken.length;
    return {
        idToToken,
        tokenToId,
        vocabSize,
        bekernFull: Boolean(rawObj.bekern_full) || vocabSize >= 746,
        padId,
        bosId,
        eosId,
        sysId,
        maxDim: rawObj.max_dim ?? 1280,
        nDecLayers: rawObj.n_dec_layers ?? 6,
        nHeads,
        nKvHeads: selfKvHeads,
        selfKvHeads,
        headDim: rawObj.head_dim ?? 64,
    };
}
async function fetchJsonOptional(url) {
    try {
        const resp = await fetch(url, { cache: 'no-cache' });
        if (!resp.ok)
            return null;
        return (await resp.json());
    }
    catch {
        return null;
    }
}
// Single-requestAdapter probe: returns both WebGPU presence and the
// `shader-f16` feature flag that gates the fp16 target in selectV2Target.
// One `requestAdapter()` call only — never re-probed per stage.
async function detectWebGpu() {
    if (typeof navigator === 'undefined' || !('gpu' in navigator) || !navigator.gpu) {
        return { hasWebGpu: false, shaderF16: false, adapter: null, limits: null };
    }
    try {
        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter)
            return { hasWebGpu: false, shaderF16: false, adapter: null, limits: null };
        let shaderF16 = false;
        try {
            shaderF16 = Boolean(adapter.features?.has('shader-f16'));
        }
        catch {
            shaderF16 = false;
        }
        let adapterInfo = null;
        try {
            const info = adapter.info || (typeof adapter.requestAdapterInfo === 'function' ? await adapter.requestAdapterInfo() : null);
            if (info) {
                adapterInfo = {
                    vendor: info.vendor || '',
                    architecture: info.architecture || '',
                    device: info.device || '',
                    description: info.description || '',
                };
            }
        }
        catch {
            adapterInfo = null;
        }
        let limits = null;
        try {
            const lim = adapter.limits;
            if (lim) {
                limits = {
                    maxStorageBufferBindingSize: Number(lim.maxStorageBufferBindingSize) || 0,
                    maxBufferSize: Number(lim.maxBufferSize) || 0,
                };
            }
        }
        catch {
            limits = null;
        }
        return { hasWebGpu: true, shaderF16, adapter: adapterInfo, limits };
    }
    catch {
        return { hasWebGpu: false, shaderF16: false, adapter: null, limits: null };
    }
}
export async function detectWebNnNpu(nav = typeof navigator !== 'undefined' ? navigator : null) {
    try {
        if (!nav || !nav.ml || typeof nav.ml.createContext !== 'function') {
            return false;
        }
        const ctx = await nav.ml.createContext({
            deviceType: 'npu',
            powerPreference: 'default',
        });
        if (!ctx)
            return false;
        try {
            if (typeof ctx.destroy === 'function')
                ctx.destroy();
        }
        catch (_) { }
        return true;
    }
    catch {
        // Strictly require real NPU hardware; never silently fall back to WebNN CPU.
        return false;
    }
}
export function buildOrtExecutionProvider(provider) {
    if (provider === 'webnn') {
        return {
            name: 'webnn',
            deviceType: 'npu',
            powerPreference: 'default',
        };
    }
    return provider;
}
function resolveModelStoreMeta(providerLabel, selectedTarget = null) {
    const modelKey = String(state.modelRoot || 'models').replace(/^\.\//, '');
    const m = state.v2Manifest;
    const mappedProvider = providerLabel === 'wasm' ? 'cpu' : providerLabel === 'webnn' ? 'npu' : providerLabel;
    const active = selectedTarget || state.v2Target || null;
    const activeTargetKey = active?.target || mappedProvider || 'default';
    const activeEntry = active?.entry ||
        m?.targets?.[activeTargetKey] ||
        m?.targets?.[mappedProvider] ||
        m?.targets?.webgpu ||
        m?.targets?.cpu ||
        null;
    const quantTag = active?.quantFormat || activeEntry?.quant_format || '';
    const baseVer = String(m?.version ||
        m?.checkpoint_sha ||
        activeEntry?.total_bytes ||
        m?.schema_version ||
        'v1');
    const versionTag = [baseVer, activeTargetKey, quantTag].filter(Boolean).join('_');
    return { modelKey, versionTag };
}
async function ensureNpuBucketSession(bucketType, bucketKey) {
    const target = state.v2Target;
    if (!state.ort || !target)
        return null;
    const map = (bucketType === 'stem_router' ? target.stemRouters : target.globalEncoders);
    const relFile = map && typeof map === 'object' && typeof map[bucketKey] === 'string'
        ? map[bucketKey]
        : null;
    if (!relFile) {
        throw new Error(`Missing NPU ${bucketType} bucket "${bucketKey}" in manifest.`);
    }
    const cacheKey = `${bucketType}:${bucketKey}`;
    if (state.npuActiveEncoderKey === cacheKey && state.npuActiveEncoderSession) {
        return state.npuActiveEncoderSession;
    }
    // Strict 1-active-encoder LRU cap: release the previously active bucket session first.
    if (state.npuActiveEncoderSession) {
        try {
            if (typeof state.npuActiveEncoderSession.release === 'function') {
                await state.npuActiveEncoderSession.release();
            }
        }
        catch (_) { }
        state.npuActiveEncoderSession = null;
        state.npuActiveEncoderKey = null;
    }
    const provider = state.backend === 'webnn' ? 'webnn' : 'wasm';
    const sess = await createOrtSessionTimed(state.ort, `${state.modelRoot}/${relFile}`, provider, { _targetMeta: target }, `${bucketType}:${bucketKey}`);
    state.npuActiveEncoderKey = cacheKey;
    state.npuActiveEncoderSession = sess;
    return sess;
}
async function createOrtSession(ort, url, provider, extraOpts = {}) {
    const { _targetMeta = null, ...ortExtraOpts } = extraOpts || {};
    const sessionOpts = {
        executionProviders: [buildOrtExecutionProvider(provider)],
        graphOptimizationLevel: 'all',
        logSeverityLevel: 3,
        ...ortExtraOpts,
    };
    let modelInput = url;
    let cacheSource = 'direct';
    let cacheMeta = null;
    const extFiles = Array.isArray(_targetMeta?.externalData) ? _targetMeta.externalData.filter(Boolean) : [];
    const baseDir = typeof url === 'string' ? url.replace(/[^/]+$/, '') : '';
    const resolveExtUrl = (ext) => (String(ext).includes('/') ? String(ext) : `${baseDir}${ext}`);
    if (typeof url === 'string' && typeof fetch === 'function') {
        try {
            const providerLabel = typeof provider === 'string' ? provider : (provider?.name || 'unknown');
            cacheMeta = resolveModelStoreMeta(providerLabel, _targetMeta);
            const art = await fetchModelArtifact(url, cacheMeta);
            if (art?.bytes && art.bytes.byteLength > 0) {
                modelInput = art.bytes;
                cacheSource = art.source;
            }
        }
        catch (_) {
            // Fall back cleanly to URL-based session creation if fetchModelArtifact fails.
            modelInput = url;
            cacheSource = 'direct';
        }
        if (extFiles.length > 0 && !sessionOpts.externalData) {
            const resolvedExt = [];
            for (const ext of extFiles) {
                const binName = String(ext).split('/').pop() ?? String(ext);
                const extUrl = resolveExtUrl(ext);
                try {
                    const extRes = await fetchModelExternalDataHandle(extUrl, cacheMeta || {});
                    if (extRes?.handle) {
                        // ort.d.ts externalData[].data omits File/Blob; ORT Web accepts File handles at runtime.
                        resolvedExt.push({ path: binName, data: extRes.handle });
                        continue;
                    }
                }
                catch (_) { }
                resolvedExt.push({ path: binName, data: extUrl });
            }
            if (resolvedExt.length > 0) {
                sessionOpts.externalData = resolvedExt;
            }
        }
    }
    try {
        const session = await ort.InferenceSession.create(modelInput, sessionOpts);
        return { session, cacheSource };
    }
    catch (err) {
        if (cacheMeta && cacheSource !== 'direct' && cacheSource !== 'network') {
            try {
                await deleteModelArtifact(url, { ...cacheMeta, pairedExternalData: extFiles });
            }
            catch (_) { }
            const retryOpts = { ...sessionOpts };
            if (extFiles.length > 0) {
                retryOpts.externalData = extFiles.map((ext) => ({
                    path: String(ext).split('/').pop() ?? String(ext),
                    data: resolveExtUrl(ext),
                }));
            }
            const session = await ort.InferenceSession.create(url, retryOpts);
            return { session, cacheSource: 'direct' };
        }
        throw err;
    }
}
// Timed wrapper: POSTs `stage=session-create ok=<bool> tag=<encoder|decoder>
// provider=<ep> ms=<n>` per session (P0-2), then returns / rethrows.
async function createOrtSessionTimed(ort, url, provider, extraOpts = {}, tag = 'session') {
    const providerLabel = typeof provider === 'string' ? provider : (provider?.name || 'unknown');
    const t0 = performance.now();
    try {
        const { session, cacheSource } = await createOrtSession(ort, url, provider, extraOpts);
        sendStageLog('session-create', {
            ok: true,
            tag,
            provider: providerLabel,
            cacheSource,
            ms: Math.round(performance.now() - t0),
        });
        return session;
    }
    catch (err) {
        const formatted = formatOrtError(err, { stage: 'session-create', backend: providerLabel });
        sendStageLog('session-create', {
            ok: false,
            tag,
            provider: providerLabel,
            ms: Math.round(performance.now() - t0),
            error: formatted,
            rawError: err instanceof Error ? err.message : String(err),
        });
        throw err;
    }
}
async function ensureBrowserOcrLoaded(ort) {
    if (state.ocrDetSession && state.ocrRecSession && state.ocrCharList) {
        return true;
    }
    if (state.ocrUnavailable || !ort)
        return false;
    if (state.ocrLoadPromise)
        return state.ocrLoadPromise;
    state.ocrLoadPromise = (async () => {
        try {
            const ocrBase = './models/ocr';
            const manifest = await fetchJsonOptional(`${ocrBase}/manifest.json`);
            if (!manifest || !manifest.det?.file || !manifest.rec?.file) {
                state.ocrUnavailable = true;
                return false;
            }
            const dictUrl = `${ocrBase}/${manifest.rec.dict_file || 'dict.txt'}`;
            const dictRes = await fetch(dictUrl);
            if (!dictRes.ok) {
                state.ocrUnavailable = true;
                return false;
            }
            const dictText = await dictRes.text();
            const charList = buildCtcDict(dictText);
            const detUrl = `${ocrBase}/${manifest.det.file}`;
            const recUrl = `${ocrBase}/${manifest.rec.file}`;
            const [detSess, recSess] = await Promise.all([
                createOrtSessionTimed(ort, detUrl, 'wasm', {}, 'ocr-det'),
                createOrtSessionTimed(ort, recUrl, 'wasm', {}, 'ocr-rec'),
            ]);
            state.ocrManifest = manifest;
            state.ocrCharList = charList;
            state.ocrDetSession = detSess;
            state.ocrRecSession = recSess;
            return true;
        }
        catch (err) {
            state.ocrUnavailable = true;
            sendWorkerLog('warn', `Browser OCR (PP-OCR) unavailable, falling back to OMR-only: ${err instanceof Error ? err.message : String(err)}`);
            return false;
        }
        finally {
            state.ocrLoadPromise = null;
        }
    })();
    return state.ocrLoadPromise;
}
function postTargetSelection(selected, caps) {
    const maxStorageBufferBindingSize = caps?.limits?.maxStorageBufferBindingSize || 0;
    const maxBufferSize = caps?.limits?.maxBufferSize || 0;
    if (!selected) {
        sendStageLog('selectV2Target', {
            ok: false,
            modelDir: state.modelRoot,
            modelKey: state.modelKey,
            shaderF16: Boolean(caps && caps.shaderF16),
            maxStorageBufferBindingSize,
        });
        return;
    }
    sendStageLog('selectV2Target', {
        modelDir: state.modelRoot,
        modelKey: state.modelKey,
        target: selected.target,
        quantFormat: selected.quantFormat,
        precision: selected.precision,
        encoderFile: selected.encoderFile,
        shaderF16: Boolean(caps && caps.shaderF16),
        maxStorageBufferBindingSize,
        maxBufferSize,
        caps: { ...(caps || {}) },
    });
}
async function warmupWebGpuSessions(ort, encSession, decSession, vocab, target = null) {
    const nLayers = vocab.nDecLayers || 6;
    const nSelfBanks = Number(target?.entry?.n_self_banks ?? state.v2Manifest?.model?.n_self_banks ?? nLayers);
    const nCrossBanks = Number(target?.entry?.n_cross_banks ?? state.v2Manifest?.model?.n_cross_banks ?? nLayers);
    const nKvHeads = vocab.nKvHeads ?? vocab.nHeads ?? 6;
    const headDim = vocab.headDim || 64;
    const bosId = vocab.bosId;
    const kvDtype = target?.kvDtype === 'float16' ? 'float16' : 'float32';
    const imgH = Array.isArray(target?.staticHw) && target.staticHw.length === 2 ? Number(target.staticHw[0]) : 64;
    const imgW = Array.isArray(target?.staticHw) && target.staticHw.length === 2 ? Number(target.staticHw[1]) : 64;
    const mtpK = Number(target?.mtpK ?? 1);
    const staticDecT = target?.staticDecT ?? null;
    const shouldWarmMtp4 = mtpK >= 2 && staticDecT !== 1;
    const isLowRamMobile = Boolean(target?.entry?.release_encoder_before_decode ||
        (typeof navigator !== 'undefined' && Number(navigator.deviceMemory || 8) <= 4));
    let imgT = null;
    let scaleIdT = null;
    let encOut = null;
    let stagedCrossKv = null;
    let tokT1 = null;
    let posT1 = null;
    let tokT4 = null;
    let posT4 = null;
    let decOut1 = null;
    let decOut4 = null;
    const emptyK = [];
    const emptyV = [];
    try {
        // 1. Minimal encoder run (respect staticHw when present, else 64x64)
        imgT = new ort.Tensor('float32', new Float32Array(1 * 3 * imgH * imgW), [1, 3, imgH, imgW]);
        const encFeeds = { image: imgT };
        if ((encSession.inputNames || []).includes('scale_id')) {
            scaleIdT = new ort.Tensor('int64', BigInt64Array.from([0n]), [1]);
            encFeeds.scale_id = scaleIdT;
        }
        encOut = await encSession.run(encFeeds);
        if (scaleIdT) {
            disposeTensorSafeWorker(scaleIdT);
            scaleIdT = null;
        }
        // On low-RAM mobile with FP16 cross-KV, snapshot raw FP16 bits via copyFp16RawBits
        // before optionally releasing encoderSession prior to decoder warmup.
        let activeCrossKv = encOut;
        if (isLowRamMobile && kvDtype === 'float16') {
            stagedCrossKv = {};
            for (let i = 0; i < nCrossBanks; i++) {
                for (const prefix of ['cross_k_', 'cross_v_']) {
                    const key = `${prefix}${i}`;
                    const t = encOut[key];
                    if (!t)
                        continue;
                    const raw = typeof t.getData === 'function' ? await t.getData() : t.data;
                    stagedCrossKv[key] = new ort.Tensor('float16', copyFp16RawBits(raw), t.dims);
                }
            }
            for (const t of Object.values(encOut))
                disposeTensorSafeWorker(t);
            encOut = null;
            activeCrossKv = stagedCrossKv;
        }
        // 2. Minimal T=1 decoder run
        for (let i = 0; i < nSelfBanks; i++) {
            if (kvDtype === 'float16') {
                emptyK.push(new ort.Tensor('float16', new Uint16Array(0), [1, nKvHeads, 0, headDim]));
                emptyV.push(new ort.Tensor('float16', new Uint16Array(0), [1, nKvHeads, 0, headDim]));
            }
            else {
                emptyK.push(new ort.Tensor('float32', new Float32Array(0), [1, nKvHeads, 0, headDim]));
                emptyV.push(new ort.Tensor('float32', new Float32Array(0), [1, nKvHeads, 0, headDim]));
            }
        }
        tokT1 = new ort.Tensor('int64', BigInt64Array.from([BigInt(bosId)]), [1, 1]);
        posT1 = new ort.Tensor('int64', BigInt64Array.from([0n]), [1]);
        const feed1 = { token_ids: tokT1, step_pos: posT1 };
        for (let i = 0; i < nSelfBanks; i++) {
            feed1[`past_k_${i}`] = emptyK[i];
            feed1[`past_v_${i}`] = emptyV[i];
        }
        for (let i = 0; i < nCrossBanks; i++) {
            feed1[`cross_k_${i}`] = activeCrossKv[`cross_k_${i}`];
            feed1[`cross_v_${i}`] = activeCrossKv[`cross_v_${i}`];
        }
        if (encOut?.mem_y_norm && (!Array.isArray(decSession?.inputNames) || decSession.inputNames.includes('mem_y_norm'))) {
            feed1.mem_y_norm = encOut.mem_y_norm;
        }
        decOut1 = await decSession.run(feed1);
        // 3. Minimal T=4 MTP-4 decoder run (only when mtpK >= 2 and staticDecT !== 1)
        if (shouldWarmMtp4) {
            const warmT = Math.max(2, mtpK);
            const warmIds = new BigInt64Array(warmT);
            warmIds.fill(BigInt(bosId));
            tokT4 = new ort.Tensor('int64', warmIds, [1, warmT]);
            posT4 = new ort.Tensor('int64', BigInt64Array.from([1n]), [1]);
            const feed4 = { token_ids: tokT4, step_pos: posT4 };
            for (let i = 0; i < nSelfBanks; i++) {
                feed4[`past_k_${i}`] = decOut1[`present_k_${i}`];
                feed4[`past_v_${i}`] = decOut1[`present_v_${i}`];
            }
            for (let i = 0; i < nCrossBanks; i++) {
                feed4[`cross_k_${i}`] = activeCrossKv[`cross_k_${i}`];
                feed4[`cross_v_${i}`] = activeCrossKv[`cross_v_${i}`];
            }
            if (encOut?.mem_y_norm && (!Array.isArray(decSession?.inputNames) || decSession.inputNames.includes('mem_y_norm'))) {
                feed4.mem_y_norm = encOut.mem_y_norm;
            }
            decOut4 = await decSession.run(feed4);
        }
    }
    finally {
        const toDispose = new Set();
        for (const t of [imgT, scaleIdT, tokT1, posT1, tokT4, posT4, ...emptyK, ...emptyV]) {
            if (t)
                toDispose.add(t);
        }
        for (const bag of [encOut, stagedCrossKv, decOut1, decOut4]) {
            if (bag) {
                for (const t of Object.values(bag)) {
                    if (t)
                        toDispose.add(t);
                }
            }
        }
        for (const t of toDispose)
            disposeTensorSafeWorker(t);
    }
}
export function trimToCleanBoundary(tokens) {
    for (let i = tokens.length - 1; i >= 0; i--) {
        const t = tokens[i];
        if (t === '<sys>') {
            return tokens.slice(0, i);
        }
        if (isBarlineToken(t)) {
            return tokens.slice(0, i + 1);
        }
    }
    return tokens.slice();
}
async function handleInit(msg = {}) {
    const workerSelf = getWorkerSelf();
    // Release any prior ORT sessions on re-init / model switch so old 390 MB
    // weights + GPU buffers are never leaked across session reloads.
    state.initEpoch += 1;
    try {
        if (state.encoderSession?.release)
            await state.encoderSession.release();
    }
    catch (_) { }
    try {
        if (state.decoderSession?.release)
            await state.decoderSession.release();
    }
    catch (_) { }
    try {
        if (state.npuActiveEncoderSession?.release)
            await state.npuActiveEncoderSession.release();
    }
    catch (_) { }
    try {
        if (state.textDecoderSession?.release)
            await state.textDecoderSession.release();
    }
    catch (_) { }
    state.encoderSession = null;
    state.decoderSession = null;
    state.npuActiveEncoderKey = null;
    state.npuActiveEncoderSession = null;
    state.textDecoderSession = null;
    state.textDecoderFile = null;
    state.textDecoderPromise = null;
    state.isV2 = false;
    state.v2Manifest = null;
    state.v2Target = null;
    state.modelsReady = false;
    // Model root is selectable per init (default preserves the shipped student):
    // e.g. { modelDir: './models/iter14' } loads iter14's manifest + vocab + ONNX.
    state.modelRoot = String(msg?.modelDir || './models').replace(/\/+$/, '');
    state.modelKey = String(msg?.modelKey || state.modelRoot.split('/').filter(Boolean).pop() || 'models');
    // 1. Initialize mscz-rs WASM
    try {
        await initMsczWasm();
        state.wasmReady = true;
        workerSelf?.postMessage({ type: 'wasm-ready' });
    }
    catch (err) {
        workerSelf?.postMessage({ type: 'wasm-error', message: err instanceof Error ? err.message : String(err) });
    }
    // 2. Load onnxruntime-web ESM inside worker
    let ort;
    state.firstEncodeLogged = false;
    state.firstDecodeLogged = false;
    const tOrt0 = performance.now();
    try {
        const mod = (await import(resolveOrtModuleUrl()));
        sendStageLog('ort-import', { ok: true, ms: Math.round(performance.now() - tOrt0) });
        ort = mod.default || mod;
        state.ort = ort;
        ort.env.logLevel = 'error';
        ort.env.wasm.wasmPaths = (workerSelf && workerSelf.location?.href)
            ? new URL(ORT_LOCAL_BASE, workerSelf.location.href).href
            : ORT_LOCAL_BASE;
        ort.env.wasm.simd = true;
        const hw = typeof navigator !== 'undefined' && navigator.hardwareConcurrency
            ? navigator.hardwareConcurrency
            : 4;
        const canThread = typeof SharedArrayBuffer !== 'undefined' &&
            (typeof crossOriginIsolated === 'undefined' || crossOriginIsolated);
        const threads = canThread ? Math.min(8, hw) : 1;
        ort.env.wasm.numThreads = threads;
        state.numThreads = threads;
        const forceBackendNorm = String(msg?.forceBackend || '').trim().toLowerCase();
        const skipGpuNpuProbe = ['wasm', 'cpu', 'cpu_fp16', 'wasm_fp16'].includes(forceBackendNorm);
        const gpu = skipGpuNpuProbe
            ? { hasWebGpu: false, shaderF16: false, adapter: null, limits: null }
            : await detectWebGpu();
        const hasWebNn = skipGpuNpuProbe ? false : await detectWebNnNpu();
        state.capabilities = {
            webgpu: gpu.hasWebGpu,
            shaderF16: gpu.shaderF16,
            adapter: gpu.adapter || null,
            limits: gpu.limits || null,
            webnn: hasWebNn,
            wasm: true,
        };
        state.backend = gpu.hasWebGpu ? 'webgpu' : 'wasm';
        workerSelf?.postMessage({
            type: 'ort-ready',
            backend: state.backend,
            capabilities: state.capabilities,
            numThreads: state.numThreads,
        });
    }
    catch (err) {
        if (!state.ort) {
            sendStageLog('ort-import', { ok: false, ms: Math.round(performance.now() - tOrt0), error: err instanceof Error ? err.message : String(err) });
        }
        sendWorkerLog('error', `ort-error: ${err instanceof Error ? err.message : String(err)}`, { stage: 'ort-import' });
        workerSelf?.postMessage({ type: 'ort-error', message: err instanceof Error ? err.message : String(err) });
        return;
    }
    // 3. Load UniOMR v2 (manifest.json) if present, else legacy v1 vocab.json
    try {
        const v2Manifest = await fetchJsonOptional(`${state.modelRoot}/manifest.json`);
        const isV2 = Boolean(v2Manifest && Number(v2Manifest.schema_version) >= 2 && v2Manifest.arch === 'uni_omr_v2');
        if (isV2 && v2Manifest) {
            const vocabFile = v2Manifest.vocab_file || 'vocab.json';
            const vocabRaw = await fetchJsonOptional(`${state.modelRoot}/${vocabFile}`);
            if (!vocabRaw) {
                workerSelf?.postMessage({ type: 'models-missing' });
                return;
            }
            state.isV2 = true;
            state.v2Manifest = v2Manifest;
            state.vocab = normalizeVocab({ ...(v2Manifest.model || {}), ...vocabRaw });
            // Use pure-syntactic BekernFullSyntaxFsa when bekern_full === true so tokens 265..746
            // are never masked out while still enforcing balanced text spans & complete note syntax.
            state.fsa = state.vocab.bekernFull
                ? new BekernFullSyntaxFsa(state.vocab.idToToken)
                : new BekernFsa(state.vocab.idToToken);
            state.modelIo = { ...(v2Manifest.model || {}), ...vocabRaw };
            const preferred = msg?.forceBackend || 'auto';
            const strictWebGpuFp16 = String(preferred).trim().toLowerCase() === 'webgpu_fp16';
            if (strictWebGpuFp16 && !state.capabilities.webgpu) {
                workerSelf?.postMessage({
                    type: 'models-error',
                    message: 'FP16 Full (WebGPU) was selected, but WebGPU is unavailable in this browser. Switch Precision to "FP16 Full (CPU / WASM)" or "Auto".',
                });
                return;
            }
            let selected = selectV2Target(v2Manifest, state.capabilities, preferred);
            postTargetSelection(selected, state.capabilities);
            let loaded = false;
            // WebNN NPU init with strict NPU deviceType & automatic fallback to WebGPU -> WASM
            if (selected && selected.executionProvider === 'webnn') {
                let npuEnc = null;
                let npuDec = null;
                const hasBucketedNpuEncoders = Boolean(selected.stemRouters || selected.globalEncoders);
                try {
                    if (!hasBucketedNpuEncoders && selected.encoderFile) {
                        npuEnc = await createOrtSessionTimed(ort, `${state.modelRoot}/${selected.encoderFile}`, 'webnn', { _targetMeta: selected }, 'encoder');
                    }
                    // Init decoderSession eagerly; stem_router/global_encoder buckets load lazily under a 1-active-encoder LRU cap.
                    npuDec = await createOrtSessionTimed(ort, `${state.modelRoot}/${selected.decoderFile}`, 'webnn', { _targetMeta: selected }, 'decoder');
                    state.encoderSession = npuEnc;
                    state.decoderSession = npuDec;
                    state.v2Target = selected;
                    state.backend = 'webnn';
                    state.mtpK = Number(selected.mtpK || 1);
                    state.useMtp = state.mtpK >= 2 && (selected.kvMode !== 'static_ring_buffer' || selected.staticDecT === 4);
                    loaded = true;
                }
                catch (npuErr) {
                    console.warn('UniOMR WebNN NPU session failed, falling back to WebGPU -> WASM:', npuErr);
                    sendWorkerLog('warn', `WebNN NPU init failed (${npuErr instanceof Error ? npuErr.message : String(npuErr)}); falling back to WebGPU -> WASM.`);
                    try {
                        if (npuEnc?.release)
                            await npuEnc.release();
                    }
                    catch (_) { }
                    try {
                        if (npuDec?.release)
                            await npuDec.release();
                    }
                    catch (_) { }
                    selected = selectV2Target(v2Manifest, { ...state.capabilities, webnn: false }, 'auto');
                    postTargetSelection(selected, state.capabilities);
                }
            }
            const modelC1 = Number(v2Manifest.model?.c1) > 0 ? Number(v2Manifest.model?.c1) : 64;
            const modelStage1Expand = Array.isArray(v2Manifest.model?.stage_expand) && Number(v2Manifest.model.stage_expand[0]) > 0
                ? Number(v2Manifest.model.stage_expand[0])
                : (Number(v2Manifest.schema_version) >= 3 ? 1.0 : 2.0);
            if (!loaded && selected && selected.target === 'webgpu') {
                const preRequestedMaxDim = Math.max(Number(state.vocab.maxDim || state.modelIo.max_dim || 1536), 1536);
                const preSafeDim = computeSafeWebGpuMaxDim({
                    backend: 'webgpu',
                    requestedMaxDim: preRequestedMaxDim,
                    maxStorageBufferBindingSize: state.capabilities.limits?.maxStorageBufferBindingSize ?? null,
                    maxBufferSize: state.capabilities.limits?.maxBufferSize ?? null,
                    manifest: v2Manifest,
                    nHeads: state.vocab.nHeads || state.modelIo.n_heads || 12,
                    anisoPatchMerger: Boolean(v2Manifest.model?.aniso_patch_merger),
                    chunkedSdpaQ: selected.entry?.chunked_sdpa_q ?? null,
                    c1: modelC1,
                    stage1Expand: modelStage1Expand,
                    actBpe: selected.useFp16 ? 2 : 4,
                });
                if (preSafeDim.shouldFallbackToWasm) {
                    if (strictWebGpuFp16) {
                        workerSelf?.postMessage({
                            type: 'models-error',
                            message: `FP16 Full (WebGPU) requires more GPU buffer headroom than this adapter provides (maxStorageBufferBindingSize=${state.capabilities.limits?.maxStorageBufferBindingSize || 0}, rawSafeDim=${preSafeDim.maxDim}). Switch Precision to "FP16 Full (CPU / WASM)" or "Auto".`,
                        });
                        return;
                    }
                    sendWorkerLog('warn', `WebGPU maxStorageBufferBindingSize=${state.capabilities.limits?.maxStorageBufferBindingSize || 0} too small (rawSafeDim=${preSafeDim.maxDim}, safeMaxNMem=${preSafeDim.safeMaxNMem}, stage1Limited=${preSafeDim.stage1Limited}); falling back to WASM SIMD.`);
                    selected = selectV2Target(v2Manifest, { ...state.capabilities, webgpu: false, webnn: false }, 'cpu');
                    postTargetSelection(selected, state.capabilities);
                }
            }
            if (!loaded && selected && selected.target === 'webgpu') {
                let wgEnc = null;
                let wgDec = null;
                try {
                    assertQuantSupported({
                        quant_format: selected.quantFormat,
                        is_symmetric: selected.entry?.is_symmetric,
                        hasShaderF16: state.capabilities.shaderF16,
                    });
                    const nLayers = state.vocab.nDecLayers || 8;
                    const nSelfBanks = Number(v2Manifest.model?.n_self_banks ?? nLayers);
                    const nMtpHeads = Math.max(0, Number(selected.mtpK || 1) - 1);
                    const hasTextModeGate = Boolean(selected.entry?.has_text_mode_gate ?? v2Manifest.model?.has_text_mode_gate);
                    const decOutLoc = { logits: 'cpu', ca_xy_stats: 'cpu' };
                    if (hasTextModeGate) {
                        // Keep unused text_gate_prob on GPU so ORT never forces a per-step
                        // GPU->CPU readback; disposeNonKvOutputs() releases the buffer each step.
                        decOutLoc.text_gate_prob = 'gpu-buffer';
                    }
                    for (let m = 0; m < nMtpHeads; m++) {
                        decOutLoc[`mtp_logits_${m}`] = 'cpu';
                    }
                    for (let i = 0; i < nSelfBanks; i++) {
                        decOutLoc[`present_k_${i}`] = 'gpu-buffer';
                        decOutLoc[`present_v_${i}`] = 'gpu-buffer';
                    }
                    wgEnc = await createOrtSessionTimed(ort, `${state.modelRoot}/${selected.encoderFile}`, 'webgpu', {
                        preferredOutputLocation: 'gpu-buffer',
                        _targetMeta: selected,
                    }, 'encoder');
                    wgDec = await createOrtSessionTimed(ort, `${state.modelRoot}/${selected.decoderFile}`, 'webgpu', {
                        preferredOutputLocation: decOutLoc,
                        _targetMeta: selected,
                    }, 'decoder');
                    const tWu0 = performance.now();
                    try {
                        await warmupWebGpuSessions(ort, wgEnc, wgDec, state.vocab, selected);
                        sendStageLog('warmup', { ok: true, provider: 'webgpu', ms: Math.round(performance.now() - tWu0) });
                    }
                    catch (wuErr) {
                        sendStageLog('warmup', { ok: false, provider: 'webgpu', ms: Math.round(performance.now() - tWu0), error: wuErr instanceof Error ? wuErr.message : String(wuErr) });
                        throw wuErr;
                    }
                    state.encoderSession = wgEnc;
                    state.decoderSession = wgDec;
                    state.v2Target = selected;
                    state.backend = 'webgpu';
                    state.mtpK = Number(selected.mtpK || 1);
                    state.useMtp = state.mtpK >= 2;
                    loaded = true;
                }
                catch (wgErr) {
                    console.warn('UniOMR v2 WebGPU session/warmup failed, falling back to WASM SIMD:', wgErr);
                    try {
                        if (wgEnc?.release)
                            await wgEnc.release();
                    }
                    catch (_) { }
                    try {
                        if (wgDec?.release)
                            await wgDec.release();
                    }
                    catch (_) { }
                    if (strictWebGpuFp16) {
                        workerSelf?.postMessage({
                            type: 'models-error',
                            message: `FP16 Full (WebGPU) failed to initialize (${wgErr instanceof Error ? wgErr.message : String(wgErr)}). Switch Precision to "FP16 Full (CPU / WASM)" or "Auto".`,
                        });
                        return;
                    }
                    selected = selectV2Target(v2Manifest, { ...state.capabilities, webgpu: false, webnn: false }, 'cpu');
                    postTargetSelection(selected, state.capabilities);
                }
            }
            if (!loaded) {
                const provider = selected.executionProvider || 'wasm';
                const hasBucketedNpuEncoders = Boolean(selected.stemRouters || selected.globalEncoders);
                let encSess = null;
                let decSess = null;
                try {
                    if (!hasBucketedNpuEncoders && selected.encoderFile) {
                        encSess = await createOrtSessionTimed(ort, `${state.modelRoot}/${selected.encoderFile}`, provider, { _targetMeta: selected }, 'encoder');
                    }
                    decSess = await createOrtSessionTimed(ort, `${state.modelRoot}/${selected.decoderFile}`, provider, { _targetMeta: selected }, 'decoder');
                }
                catch (loadErr) {
                    try {
                        if (encSess?.release)
                            await encSess.release();
                    }
                    catch (_) { }
                    try {
                        if (decSess?.release)
                            await decSess.release();
                    }
                    catch (_) { }
                    throw loadErr;
                }
                state.encoderSession = encSess;
                state.decoderSession = decSess;
                state.v2Target = selected;
                state.backend = provider;
                state.mtpK = Number(selected.mtpK || 1);
                state.useMtp = state.mtpK >= 2 && (selected.kvMode !== 'static_ring_buffer' || selected.staticDecT === 4);
            }
            state.textDecoderFile = resolveManifestTextDecoderFile(v2Manifest, state.v2Target);
            state.modelsReady = true;
            const requestedMaxDim = Math.max(Number(state.vocab.maxDim || state.modelIo.max_dim || 1536), 1536);
            const safeDimInfo = computeSafeWebGpuMaxDim({
                backend: state.backend,
                requestedMaxDim,
                maxStorageBufferBindingSize: state.capabilities.limits?.maxStorageBufferBindingSize ?? null,
                maxBufferSize: state.capabilities.limits?.maxBufferSize ?? null,
                manifest: v2Manifest,
                nHeads: state.vocab.nHeads || state.modelIo.n_heads || 12,
                anisoPatchMerger: Boolean(v2Manifest.model?.aniso_patch_merger),
                chunkedSdpaQ: state.v2Target?.entry?.chunked_sdpa_q ?? null,
                c1: modelC1,
                stage1Expand: modelStage1Expand,
                actBpe: state.v2Target?.useFp16 ? 2 : 4,
            });
            if (safeDimInfo.exceedsHardwareLimit) {
                sendWorkerLog('warn', `WebGPU maxStorageBufferBindingSize=${state.capabilities.limits?.maxStorageBufferBindingSize || 0} is below optimal attention buffer size; clamping maxDim=${safeDimInfo.maxDim} (safeMaxNMem=${safeDimInfo.safeMaxNMem})`);
            }
            workerSelf?.postMessage({
                type: 'models-ready',
                arch: 'uni_omr_v2',
                modelRoot: state.modelRoot,
                backend: state.backend,
                target: state.v2Target?.target || state.backend,
                precision: state.v2Target?.precision || 'fp32',
                quantFormat: state.v2Target?.quantFormat || '',
                capabilities: state.capabilities,
                numThreads: state.numThreads,
                useMtp: state.useMtp,
                mtpK: state.mtpK,
                maxDim: safeDimInfo.maxDim,
                safeMaxNMem: safeDimInfo.safeMaxNMem,
                staticHw: Array.isArray(state.v2Target?.staticHw) && state.v2Target.staticHw.length === 2
                    ? state.v2Target.staticHw
                    : null,
                maxTokens: state.modelIo.max_tokens || DEFAULT_MAX_TOKENS,
            });
            return;
        }
        // Legacy v1 layout retired; require a valid UniOMR v2+ manifest.json.
        workerSelf?.postMessage({ type: 'models-missing' });
    }
    catch (err) {
        sendWorkerLog('error', `models-error: ${err instanceof Error ? err.message : String(err)}`, { stage: 'models' });
        workerSelf?.postMessage({ type: 'models-error', message: err instanceof Error ? err.message : String(err) });
    }
}
export function formatOrtError(err, ctx = {}) {
    const raw = err instanceof Error ? (err.message || String(err)) : String(err ?? 'Unknown error');
    const isNumericPtr = typeof err === 'number' || /^\s*\d+\s*$/.test(raw);
    const parts = [];
    if (ctx.stage)
        parts.push(`stage=${ctx.stage}`);
    if (ctx.width && ctx.height)
        parts.push(`image=${ctx.width}x${ctx.height}`);
    if (typeof ctx.nMem === 'number' && ctx.nMem > 0)
        parts.push(`n_mem=${ctx.nMem}`);
    if (typeof ctx.step === 'number' && ctx.step >= 0)
        parts.push(`step=${ctx.step}`);
    if (ctx.backend)
        parts.push(`backend=${ctx.backend}${ctx.numThreads ? `(${ctx.numThreads}T)` : ''}`);
    const meta = parts.length > 0 ? ` [${parts.join(', ')}]` : '';
    if (isNumericPtr) {
        return `WASM runtime exception (likely out-of-memory, ptr=${raw.trim()})${meta}`;
    }
    return `${raw}${meta}`;
}
function rgbaToNchwFloat32(rgba, width, height) {
    const hw = width * height;
    const nchw = new Float32Array(3 * hw);
    const inv255 = 1.0 / 255.0;
    for (let i = 0; i < hw; i++) {
        const p = i * 4;
        nchw[i] = rgba[p] * inv255;
        nchw[hw + i] = rgba[p + 1] * inv255;
        nchw[2 * hw + i] = rgba[p + 2] * inv255;
    }
    return nchw;
}
function nchwFloat32ToRgba(nchw, width, height) {
    const hw = width * height;
    const rgba = new Uint8ClampedArray(hw * 4);
    for (let i = 0; i < hw; i++) {
        const p = i * 4;
        rgba[p] = Math.round(Math.max(0, Math.min(1, nchw[i])) * 255);
        rgba[p + 1] = Math.round(Math.max(0, Math.min(1, nchw[hw + i])) * 255);
        rgba[p + 2] = Math.round(Math.max(0, Math.min(1, nchw[2 * hw + i])) * 255);
        rgba[p + 3] = 255;
    }
    return rgba;
}
/**
 * Reusable V2 ONNX encoder + autoregressive decoder helper for a single image
 * or high-res band (`bandRgba` or precomputed `opts.nchwFloat32`).
 * Automatically feeds `scale_id` (if present in encoder inputs) and `mem_y_norm`
 * (via `encOutputs`), and disposes all ORT tensors in `finally`.
 */
async function encodeAndDecodeCanvasBand(bandRgba, bandW, bandH, opts = {}) {
    const ort = state.ort;
    const vocab = state.vocab;
    const modelIo = state.modelIo || {};
    const encSession = state.encoderSession;
    const decSession = state.decoderSession;
    const { nchwFloat32 = null, scaleId = 0, maxTokens = modelIo.max_tokens || DEFAULT_MAX_TOKENS, isCancelled = () => false, onProgress = null, logFirstStage = false, } = opts;
    const nLayers = vocab.nDecLayers || modelIo.n_dec_layers || 6;
    const nHeads = vocab.nHeads || modelIo.n_heads || 6;
    const nKvHeads = vocab.nKvHeads ?? modelIo.n_kv_heads ?? nHeads;
    const headDim = vocab.headDim || modelIo.head_dim || 64;
    const { bosId, eosId, sysId, padId, idToToken, vocabSize } = vocab;
    const isBekernFull = Boolean(vocab.bekernFull);
    const fsa = state.fsa || (isBekernFull ? new BekernFullSyntaxFsa(idToToken) : new BekernFsa(idToToken));
    if (fsa)
        fsa.reset();
    let imgTensor = null;
    let scaleIdTensor = null;
    let encOutputs = null;
    let nMem = 0;
    try {
        const bandNchw = nchwFloat32 || rgbaToNchwFloat32(bandRgba, bandW, bandH);
        imgTensor = new ort.Tensor('float32', bandNchw, [1, 3, bandH, bandW]);
        const tEnc0 = performance.now();
        const encFeeds = { image: imgTensor };
        if ((encSession.inputNames || []).includes('scale_id')) {
            scaleIdTensor = new ort.Tensor('int64', BigInt64Array.from([BigInt(scaleId || 0)]), [1]);
            encFeeds.scale_id = scaleIdTensor;
        }
        encOutputs = await encSession.run(encFeeds);
        const encodeMs = performance.now() - tEnc0;
        disposeTensorSafeWorker(imgTensor);
        imgTensor = null;
        if (scaleIdTensor) {
            disposeTensorSafeWorker(scaleIdTensor);
            scaleIdTensor = null;
        }
        const ck0 = encOutputs.cross_k_0;
        if (ck0 && Array.isArray(ck0.dims) && ck0.dims.length >= 3) {
            nMem = ck0.dims[2];
        }
        if (logFirstStage && !state.firstEncodeLogged) {
            state.firstEncodeLogged = true;
            sendStageLog('first-encode', {
                ok: true,
                provider: state.backend,
                ms: Math.round(encodeMs),
                image: `${bandW}x${bandH}`,
                nMem,
                maxStorageBufferBindingSize: state.capabilities.limits?.maxStorageBufferBindingSize || 0,
            });
        }
        if (isCancelled()) {
            return { cancelled: true, tokens: [], ids: [], entropies: [], prose_boxes: [], encodeMs, decodeMs: 0, steps: 0, rawTokens: 0, nMem };
        }
        let expectedSysCount = null;
        if (encOutputs && encOutputs.sys_count_pred) {
            try {
                const scpData = typeof encOutputs.sys_count_pred.getData === 'function'
                    ? await encOutputs.sys_count_pred.getData()
                    : encOutputs.sys_count_pred.data;
                if (scpData && scpData.length > 0 && Number.isFinite(Number(scpData[0]))) {
                    expectedSysCount = Number(scpData[0]);
                }
            }
            catch {
                expectedSysCount = null;
            }
        }
        const decodeStart = performance.now();
        const nSelfBanks = Number(state.v2Manifest?.model?.n_self_banks ?? nLayers);
        const nCrossBanks = Number(state.v2Manifest?.model?.n_cross_banks ?? nLayers);
        const v2Res = state.v2Target?.kvMode === 'static_ring_buffer'
            ? await runV2NpuStaticDecodeLoop({
                decoderSession: decSession,
                crossKv: encOutputs,
                kvMaxLen: state.v2Target.kvMaxLen || 2048,
                nKvHeads,
                headDim,
                nDecLayers: nLayers,
                nSelfBanks,
                nCrossBanks,
                bosId,
                eosId,
                sysId,
                expectedSysCount,
                maxTokens,
                staticDecT: state.v2Target.staticDecT || 1,
                intDtype: state.v2Target.intDtype || 'int64',
                kvDtype: state.v2Target.kvDtype || 'float32',
                fsa,
                ort,
                vocabSize,
                idToToken,
                contentHwPx: [bandH, bandW],
                onProgress,
                shouldCancel: isCancelled,
            })
            : await runV2DynamicDecodeLoop({
                decoderSession: decSession,
                crossKv: encOutputs,
                bosId,
                eosId,
                sysId,
                expectedSysCount,
                maxTokens,
                mtpK: state.mtpK,
                fsa,
                ort,
                nDecLayers: nLayers,
                nKvHeads,
                headDim,
                vocabSize,
                idToToken,
                contentHwPx: [bandH, bandW],
                onProgress,
                shouldCancel: isCancelled,
            });
        const decodeMs = performance.now() - decodeStart;
        if (v2Res.cancelled) {
            return { cancelled: true, tokens: [], ids: [], entropies: [], prose_boxes: [], encodeMs, decodeMs, steps: 0, rawTokens: 0, nMem };
        }
        const generatedIds = [];
        const generatedTokens = [];
        const generatedEntropies = [];
        const v2Entropies = Array.isArray(v2Res.tokenEntropies) ? v2Res.tokenEntropies : [];
        for (let idx = 0; idx < v2Res.tokenIds.length; idx++) {
            const tokId = v2Res.tokenIds[idx];
            if (tokId !== padId && tokId !== bosId && tokId !== eosId) {
                const tok = idToToken[tokId] ?? '';
                if (!tok)
                    continue;
                generatedIds.push(tokId);
                generatedTokens.push(tok);
                generatedEntropies.push(idx < v2Entropies.length ? v2Entropies[idx] : 0);
            }
        }
        let stoppedByLoop = false;
        let loopPeriod = null;
        if (v2Res.stoppedByLoop) {
            stoppedByLoop = true;
            loopPeriod = v2Res.loopPeriod ?? null;
        }
        else {
            const loopCheck = detectRepetitionLoop(generatedIds, idToToken);
            if (loopCheck.detected) {
                stoppedByLoop = true;
                loopPeriod = loopCheck.period ?? null;
                generatedTokens.length = Math.max(0, loopCheck.cutAt);
                generatedIds.length = Math.min(generatedIds.length, generatedTokens.length);
                generatedEntropies.length = Math.min(generatedEntropies.length, generatedTokens.length);
            }
        }
        let finalTokens = stoppedByLoop ? trimToCleanBoundary(generatedTokens) : generatedTokens;
        const finalIds = generatedIds.slice(0, finalTokens.length);
        let finalEntropies = generatedEntropies.slice(0, finalTokens.length);
        if (state.textDecoderFile && finalTokens.length > 0 && !isCancelled()) {
            const hydRes = await hydrateLayer3TextSpans({
                tokens: finalTokens,
                tokenIds: finalIds,
                entropies: finalEntropies,
                bosId,
                ort,
                decoderSession: state.decoderSession,
                getTextDecoderSession: ensureTextDecoderSession,
                encOutputs,
                nLayers,
                nKvHeads,
                headDim,
                kvMode: state.v2Target?.kvMode || 'dynamic_slice',
                staticDecT: state.v2Target?.staticDecT || null,
                shouldCancel: isCancelled,
            });
            if (hydRes && Array.isArray(hydRes.tokens) && hydRes.hydratedSpans > 0) {
                finalTokens = hydRes.tokens;
                if (Array.isArray(hydRes.entropies)) {
                    finalEntropies = hydRes.entropies;
                }
            }
        }
        return {
            cancelled: false,
            tokens: finalTokens,
            ids: finalIds,
            entropies: finalEntropies,
            prose_boxes: Array.isArray(v2Res.prose_boxes) ? v2Res.prose_boxes : [],
            stoppedByLoop,
            loopPeriod,
            expectedSysCount,
            encodeMs,
            decodeMs,
            steps: Number(v2Res.steps || 0),
            rawTokens: Number(v2Res.rawTokens || v2Res.tokenIds.length || 0),
            nMem,
        };
    }
    finally {
        disposeTensorSafeWorker(imgTensor);
        imgTensor = null;
        disposeTensorSafeWorker(scaleIdTensor);
        scaleIdTensor = null;
        if (encOutputs) {
            for (const t of Object.values(encOutputs)) {
                disposeTensorSafeWorker(t);
            }
            encOutputs = null;
        }
    }
}
async function handleRecognizePage(msg, queuedCancelEpoch = state.cancelEpoch) {
    const workerSelf = getWorkerSelf();
    const { requestId, nchwBuffer, width, height, nativeRgbaBuffer = null, nativeWidth = width, nativeHeight = height, pageIndex = 1, pageCount = 1, prevTailState = null, scaleId = 0, enableBrowserOcr = true, enableTwoGear = true, enableBarRepair = true, } = msg;
    if (!state.modelsReady || !state.ort || !state.vocab) {
        workerSelf?.postMessage({ type: 'error', requestId, message: 'UniOMR models are not loaded yet.' });
        return;
    }
    if (state.cancelEpoch !== queuedCancelEpoch) {
        workerSelf?.postMessage({ type: 'cancelled', requestId });
        return;
    }
    state.cancelRequested = false;
    const isCancelled = () => state.cancelRequested || state.cancelEpoch !== queuedCancelEpoch;
    const ort = state.ort;
    const maxTokens = state.modelIo?.max_tokens || DEFAULT_MAX_TOKENS;
    const isBekernFull = Boolean(state.vocab.bekernFull);
    const t0 = performance.now();
    let pageNchw = null;
    let nativeRgba = null;
    let stage = 'encoding';
    let currentStep = -1;
    let nMem = 0;
    try {
        const maxStorageBufferBindingSize = state.capabilities.limits?.maxStorageBufferBindingSize || 0;
        pageNchw = new Float32Array(nchwBuffer);
        msg.nchwBuffer = null;
        const natW = Math.max(1, Math.floor(Number(nativeWidth) || width));
        const natH = Math.max(1, Math.floor(Number(nativeHeight) || height));
        if (nativeRgbaBuffer) {
            nativeRgba = new Uint8ClampedArray(nativeRgbaBuffer);
            msg.nativeRgbaBuffer = null;
        }
        else if (enableTwoGear || enableBarRepair) {
            nativeRgba = nchwFloat32ToRgba(pageNchw, width, height);
        }
        const nativeImg = nativeRgba ? { rgba: nativeRgba, width: nativeRgbaBuffer ? natW : width, height: nativeRgbaBuffer ? natH : height } : null;
        workerSelf?.postMessage({
            type: 'progress',
            requestId,
            stage: 'encoding',
            tokens: 0,
            systems: 0,
            tokPerSec: 0,
            elapsedMs: performance.now() - t0,
            pct: 15,
            pageIndex,
            pageCount,
        });
        const decodeStart = performance.now();
        let totalEncodeMs = 0;
        let totalDecodeMs = 0;
        let decodeSteps = 0;
        let rawDecodeTokens = 0;
        let stoppedByLoop = false;
        let loopPeriod = null;
        let expectedSysCount = null;
        let decodedProseBoxes = [];
        let rawFinalTokens = [];
        let rawFinalEntropies = [];
        let lastProgressAt = 0;
        const postDecodeProgress = (stepCount, liveTokens = null, liveSystems = null) => {
            const now = performance.now();
            const decS = Math.max(0.001, (now - decodeStart) / 1000);
            const tokPerSec = Math.max(1, stepCount) / decS;
            const pct = 22 + Math.min(68, (stepCount / Math.min(maxTokens, 1024)) * 68);
            workerSelf?.postMessage({
                type: 'progress',
                requestId,
                stage: 'decoding',
                tokens: liveTokens != null ? liveTokens : stepCount,
                systems: liveSystems != null ? liveSystems : 1,
                tokPerSec,
                elapsedMs: now - t0,
                pct,
                pageIndex,
                pageCount,
            });
        };
        const v2Progress = (info) => {
            currentStep = info.tokens;
            if (info.sysBoundaryCompleted != null) {
                workerSelf?.postMessage({
                    type: 'sys-progress',
                    requestId,
                    completedSystem: info.sysBoundaryCompleted,
                    systems: info.systems || (info.sysBoundaryCompleted + 1),
                    tokens: info.tokens,
                    elapsedMs: performance.now() - t0,
                    pageIndex,
                    pageCount,
                });
            }
            if (info.tokens - lastProgressAt >= 4 || info.hitEos || info.sysBoundaryCompleted != null) {
                lastProgressAt = info.tokens;
                postDecodeProgress(info.tokens, info.tokens, info.systems ?? 1);
            }
        };
        // ---------------------------------------------------------------------
        // Step 1: Adaptive Two-Gear check (zero overhead on normal Gear-1 pages)
        // ---------------------------------------------------------------------
        let twoGearStats = {
            enabled: Boolean(enableTwoGear),
            gear: 1,
            needsGear2: false,
            bandsRun: 1,
            systemsStitched: 0,
            overlapSysDeduped: 0,
            mode: 'single',
            staffSpacePx: null,
            confidence: 0,
            effectiveSp: null,
            detectedStavesEst: 0,
            reason: enableTwoGear ? 'gear1_ok' : 'disabled',
        };
        const canUseDynamicBands = !(Array.isArray(state.v2Target?.staticHw) && state.v2Target.staticHw.length === 2);
        let runGear2 = false;
        let spEst = null;
        let effSp = null;
        if (enableTwoGear && canUseDynamicBands && nativeImg && nativeImg.rgba) {
            const spRes = estimateStaffSpacePx(nativeImg.rgba, nativeImg.width, nativeImg.height);
            const effRes = computeEffectiveSp(nativeImg.height, height, spRes.staffSpacePx, {
                estStaves: spRes.detectedStavesEst,
            });
            spEst = spRes;
            effSp = effRes;
            twoGearStats.staffSpacePx = Number(spRes.staffSpacePx.toFixed(2));
            twoGearStats.confidence = Number(spRes.confidence.toFixed(3));
            twoGearStats.effectiveSp = Number(effRes.effectiveSp.toFixed(2));
            twoGearStats.detectedStavesEst = spRes.detectedStavesEst;
            // Only trigger Gear-2 when staves were actually detected (confidence >= 0.25)
            // so non-music negative-control photos stay on fast Gear-1!
            if (spRes.confidence >= 0.25 && effRes.needsGear2) {
                runGear2 = true;
                twoGearStats.needsGear2 = true;
                twoGearStats.reason = effRes.reason;
            }
            else {
                twoGearStats.reason = spRes.confidence < 0.25 ? 'low_conf_gear1' : effRes.reason;
            }
        }
        if (runGear2 && nativeImg && spEst && effSp) {
            stage = 'two_gear';
            const tgRes = await runTwoGearDecode(nativeImg, {
                gear1H: height,
                staffSpacePx: spEst.staffSpacePx,
                estStaves: spEst.detectedStavesEst,
                forceGear2: true,
            }, async (bandImg, meta) => {
                if (isCancelled())
                    return { tokens: [] };
                workerSelf?.postMessage({
                    type: 'progress',
                    requestId,
                    stage: 'two_gear',
                    bandIdx: meta.bandIdx,
                    bandsTotal: null,
                    tokens: rawDecodeTokens,
                    systems: 0,
                    tokPerSec: 0,
                    elapsedMs: performance.now() - t0,
                    pct: Math.min(82, 22 + meta.bandIdx * 18),
                    pageIndex,
                    pageCount,
                });
                const bandRes = await encodeAndDecodeCanvasBand(bandImg.rgba ?? null, bandImg.width, bandImg.height, {
                    scaleId: meta.scaleId ?? 1,
                    maxTokens,
                    isCancelled,
                    logFirstStage: meta.bandIdx === 0,
                });
                if (bandRes.cancelled)
                    return { tokens: [] };
                totalEncodeMs += bandRes.encodeMs;
                totalDecodeMs += bandRes.decodeMs;
                decodeSteps += bandRes.steps;
                rawDecodeTokens += bandRes.rawTokens;
                if (bandRes.nMem > nMem)
                    nMem = bandRes.nMem;
                if (bandRes.stoppedByLoop) {
                    stoppedByLoop = true;
                    loopPeriod = bandRes.loopPeriod ?? loopPeriod;
                }
                if (Array.isArray(bandRes.prose_boxes) && bandRes.prose_boxes.length > 0) {
                    const [y0n, y1n] = meta.yRangeNorm || [0, 1];
                    const spanY = Math.max(1e-4, y1n - y0n);
                    for (const pb of bandRes.prose_boxes) {
                        if (pb && Array.isArray(pb.bbox_norm) && pb.bbox_norm.length === 4) {
                            decodedProseBoxes.push({
                                ...pb,
                                bbox_norm: [
                                    pb.bbox_norm[0],
                                    y0n + pb.bbox_norm[1] * spanY,
                                    pb.bbox_norm[2],
                                    y0n + pb.bbox_norm[3] * spanY,
                                ],
                            });
                        }
                        else {
                            decodedProseBoxes.push(pb);
                        }
                    }
                }
                return { tokens: bandRes.tokens };
            });
            if (isCancelled()) {
                workerSelf?.postMessage({ type: 'cancelled', requestId });
                return;
            }
            rawFinalTokens = (tgRes.tokens || []).filter((t) => t !== '<bos>' && t !== '<eos>' && t !== '<pad>');
            rawFinalEntropies = [];
            twoGearStats = {
                enabled: true,
                gear: tgRes.stats.gear ?? 2,
                needsGear2: true,
                bandsRun: tgRes.stats.bandsRun ?? 0,
                systemsStitched: tgRes.stats.systemsStitched ?? 0,
                overlapSysDeduped: tgRes.stats.overlapSysDeduped ?? 0,
                mode: tgRes.stats.mode ?? 'uniform',
                staffSpacePx: Number((tgRes.stats.staffSpacePx ?? spEst.staffSpacePx).toFixed(2)),
                confidence: Number((tgRes.stats.confidence ?? spEst.confidence).toFixed(3)),
                effectiveSp: Number((tgRes.stats.effectiveSp ?? effSp.effectiveSp).toFixed(2)),
                detectedStavesEst: tgRes.stats.detectedStavesEst ?? spEst.detectedStavesEst,
                reason: effSp.reason,
            };
        }
        else {
            stage = 'decoding';
            const gear1Res = await encodeAndDecodeCanvasBand(null, width, height, {
                nchwFloat32: pageNchw,
                scaleId,
                maxTokens,
                isCancelled,
                onProgress: v2Progress,
                logFirstStage: true,
            });
            if (gear1Res.cancelled || isCancelled()) {
                workerSelf?.postMessage({ type: 'cancelled', requestId });
                return;
            }
            totalEncodeMs = gear1Res.encodeMs;
            totalDecodeMs = gear1Res.decodeMs;
            decodeSteps = gear1Res.steps;
            rawDecodeTokens = gear1Res.rawTokens;
            nMem = gear1Res.nMem;
            stoppedByLoop = Boolean(gear1Res.stoppedByLoop);
            loopPeriod = gear1Res.loopPeriod ?? null;
            expectedSysCount = gear1Res.expectedSysCount ?? null;
            decodedProseBoxes = gear1Res.prose_boxes;
            rawFinalTokens = gear1Res.tokens;
            rawFinalEntropies = gear1Res.entropies;
        }
        // ---------------------------------------------------------------------
        // Step 2: Decode guards + Post-decode sanitizer (always on)
        // ---------------------------------------------------------------------
        const dedupRes = truncateDuplicateTrailingSystems(rawFinalTokens, {
            entropies: rawFinalEntropies,
            expectedSysCount: typeof expectedSysCount === 'number' ? expectedSysCount : null,
        });
        const restFilterRes = filterAllRestSystems(dedupRes.tokens, {
            entropies: dedupRes.entropies,
            expectedSysCount: typeof expectedSysCount === 'number' ? expectedSysCount : null,
        });
        const rawGuardedTokens = restFilterRes.tokens;
        const alignedEntropies = Array.isArray(restFilterRes.entropies) ? restFilterRes.entropies : [];
        const confidence = alignedEntropies.length === rawGuardedTokens.length && alignedEntropies.length > 0
            ? aggregateMeasureConfidence(rawGuardedTokens, alignedEntropies, { pageIndex })
            : null;
        const strippedLyrTokens = stripSysLyrTextTokens(rawGuardedTokens);
        const sanitizedStep = sanitizeDecodedBekernTokens(strippedLyrTokens);
        let postRepairTokens = sanitizedStep.tokens;
        // ---------------------------------------------------------------------
        // Step 3: Targeted broken-bar high-res zoom repair (0-cost no-op if 0 broken)
        // ---------------------------------------------------------------------
        const barRepairStats = {
            enabled: Boolean(enableBarRepair),
            brokenFound: 0,
            barsRepaired: 0,
            decodeCalls: 0,
            systemsCropped: 0,
            barsRejected: 0,
            repairMs: 0,
            sanitize: sanitizedStep.stats,
        };
        if (enableBarRepair && canUseDynamicBands && postRepairTokens.length > 0 && nativeImg && nativeImg.rgba && !isCancelled()) {
            const tRep0 = performance.now();
            let numSys = 1;
            for (let i = 0; i < postRepairTokens.length; i++) {
                if (postRepairTokens[i] === '<sys>')
                    numSys += 1;
            }
            const sysYNorms = Array.from({ length: numSys }, (_, idx) => (idx + 0.5) / numSys);
            const repRes = await repairBrokenBarsHighRes(postRepairTokens, nativeImg, sysYNorms, async (band, meta) => {
                if (isCancelled())
                    return { tokens: [] };
                stage = 'bar_repair';
                workerSelf?.postMessage({
                    type: 'progress',
                    requestId,
                    stage: 'bar_repair',
                    tokens: postRepairTokens.length,
                    systems: numSys,
                    tokPerSec: 0,
                    elapsedMs: performance.now() - t0,
                    pct: 90,
                    pageIndex,
                    pageCount,
                });
                const bRes = await encodeAndDecodeCanvasBand(band.rgba, band.width, band.height, {
                    scaleId: meta.scaleId ?? 1,
                    maxTokens: Math.min(maxTokens, 1536),
                    isCancelled,
                });
                totalEncodeMs += bRes.encodeMs;
                totalDecodeMs += bRes.decodeMs;
                decodeSteps += bRes.steps;
                rawDecodeTokens += bRes.rawTokens;
                return { tokens: bRes.tokens };
            }, {
                estSpPx: twoGearStats.staffSpacePx || 10.0,
            });
            barRepairStats.brokenFound = repRes.stats.brokenFound;
            barRepairStats.barsRepaired = repRes.stats.barsRepaired;
            barRepairStats.decodeCalls = repRes.stats.decodeCalls;
            barRepairStats.systemsCropped = repRes.stats.systemsCropped;
            barRepairStats.barsRejected = repRes.stats.barsRejected;
            barRepairStats.repairMs = Math.round(performance.now() - tRep0);
            if (repRes.stats.barsRepaired > 0) {
                const postSan = sanitizeDecodedBekernTokens(repRes.tokens);
                postRepairTokens = postSan.tokens;
            }
        }
        // ---------------------------------------------------------------------
        // Step 4: Browser PP-OCR pass (lyrics, part names, titles, directions)
        // ---------------------------------------------------------------------
        let postOcrTokens = postRepairTokens;
        let ocrStats = null;
        if (enableBrowserOcr && postRepairTokens.length > 0 && pageNchw && !isCancelled()) {
            stage = 'ocr';
            workerSelf?.postMessage({
                type: 'progress',
                requestId,
                stage: 'ocr',
                tokens: postRepairTokens.length,
                systems: 1 + postRepairTokens.filter((t) => t === '<sys>').length,
                tokPerSec: 0,
                elapsedMs: performance.now() - t0,
                pct: 93,
                pageIndex,
                pageCount,
            });
            try {
                const ocrReady = await ensureBrowserOcrLoaded(ort);
                if (ocrReady && !isCancelled()) {
                    const ocrRes = await runPageOcr(ort, state.ocrDetSession, state.ocrRecSession, state.ocrCharList, { format: 'nchw', data: pageNchw, width, height }, state.ocrManifest || {});
                    const refined = refineBekernWithOcrJs(postRepairTokens, ocrRes.detections, {
                        detCount: ocrRes.detCount,
                        ocrMs: ocrRes.ocrMs,
                    });
                    postOcrTokens = refined.tokens;
                    ocrStats = refined.stats;
                }
            }
            catch (ocrErr) {
                sendWorkerLog('warn', `Browser OCR pass failed, continuing with OMR-only tokens: ${ocrErr instanceof Error ? ocrErr.message : String(ocrErr)}`);
            }
        }
        const sanitizedRaw = sanitizeBekernForMscz(postOcrTokens.join(' '), { bekernFull: isBekernFull });
        const sanitizedBekern = prevTailState
            ? applyCrossPageHeaderCarryover(sanitizedRaw, prevTailState)
            : sanitizedRaw;
        const tailState = extractPageTailState(sanitizedBekern);
        const finalTokenCount = sanitizedBekern ? sanitizedBekern.split(/\s+/).length : 0;
        const finalSystemCount = finalTokenCount > 0 ? sanitizedBekern.split('<sys>').length : 0;
        const ocrRegions = decodedProseBoxes.length > 0 || postRepairTokens.length > 0
            ? emitOcrRegions(decodedProseBoxes, postRepairTokens, null, [height, width])
            : [];
        const effectiveGenTokens = Math.max(rawDecodeTokens, finalTokenCount);
        const encodeMs = totalEncodeMs;
        const decodeMs = Math.max(1, totalDecodeMs);
        const tokPerSec = effectiveGenTokens / Math.max(0.001, decodeMs / 1000);
        // Log first-decode AFTER decoding finishes with real token count & throughput.
        if (!state.firstDecodeLogged) {
            state.firstDecodeLogged = true;
            const firstDecPayload = {
                ok: true,
                provider: state.backend,
                ms: Math.round(decodeMs),
                encodeMs: Math.round(encodeMs),
                image: `${width}x${height}`,
                tokens: finalTokenCount,
                rawTokens: effectiveGenTokens,
                steps: decodeSteps || currentStep + 1,
                tokPerSec: Number(tokPerSec.toFixed(1)),
                stoppedByLoop,
                nMem,
                maxStorageBufferBindingSize,
                gear: twoGearStats.gear,
                barsRepaired: barRepairStats.barsRepaired,
            };
            if (loopPeriod !== null)
                firstDecPayload.loopPeriod = loopPeriod;
            sendStageLog('first-decode', firstDecPayload);
        }
        workerSelf?.postMessage({
            type: 'page-done',
            requestId,
            bekern: sanitizedBekern,
            tailState,
            tokens: finalTokenCount,
            systems: finalSystemCount,
            confidence,
            prose_boxes: decodedProseBoxes,
            ocr_regions: ocrRegions,
            ocrStats,
            twoGearStats,
            barRepairStats,
            stoppedByLoop,
            tokPerSec,
            encodeMs,
            decodeMs,
            pageIndex,
            pageCount,
        });
    }
    catch (err) {
        const errCtx = {
            stage,
            width,
            height,
            step: currentStep,
            nMem,
            pageIndex,
            pageCount,
            backend: state.backend,
            numThreads: state.numThreads,
            elapsedMs: Math.round(performance.now() - t0),
        };
        const formatted = formatOrtError(err, errCtx);
        sendWorkerLog('error', `recognize-page failed: ${formatted}`, {
            ...errCtx,
            rawError: err instanceof Error ? { name: err.name, message: err.message, stack: err.stack } : String(err),
        });
        workerSelf?.postMessage({
            type: 'error',
            requestId,
            message: formatted,
        });
    }
    finally {
        pageNchw = null;
        nativeRgba = null;
    }
}
function handleCompile(msg) {
    const workerSelf = getWorkerSelf();
    const { requestId, bekern, title } = msg;
    if (!state.wasmReady) {
        workerSelf?.postMessage({
            type: 'compile-error',
            requestId,
            message: 'mscz-rs WASM is not ready yet.',
        });
        return;
    }
    try {
        const { msczBytes, musicXml, usedFallback, droppedMeasures } = compileBekernWithFallback(bekern, title, {
            onWarn: (warnMsg) => sendWorkerLog('warn', warnMsg),
            bekernFull: Boolean(msg.bekernFull ??
                (state.vocab?.bekernFull || String(bekern || '').trimStart().startsWith('<schema:full>'))),
        });
        // Transfer the underlying ArrayBuffer zero-copy to the main thread
        const msczBuffer = msczBytes.buffer.slice(msczBytes.byteOffset, msczBytes.byteOffset + msczBytes.byteLength);
        workerSelf?.postMessage({
            type: 'compile-done',
            requestId,
            msczBuffer,
            musicXml,
            usedFallback: Boolean(usedFallback),
            droppedMeasures: Number(droppedMeasures || 0),
        }, [msczBuffer]);
    }
    catch (err) {
        workerSelf?.postMessage({
            type: 'compile-error',
            requestId,
            message: err instanceof Error ? err.message : String(err),
        });
    }
}
function handleCompileMusicXml(msg) {
    const workerSelf = getWorkerSelf();
    const { requestId, musicXml, title } = msg;
    if (!state.wasmReady) {
        workerSelf?.postMessage({
            type: 'compile-error',
            requestId,
            message: 'mscz-rs WASM is not ready yet.',
        });
        return;
    }
    try {
        const msczBytes = musicXmlToMscz(musicXml, title || '');
        const msczBuffer = msczBytes.buffer.slice(msczBytes.byteOffset, msczBytes.byteOffset + msczBytes.byteLength);
        workerSelf?.postMessage({
            type: 'compile-done',
            requestId,
            msczBuffer,
            musicXml,
            usedFallback: false,
            droppedMeasures: 0,
        }, [msczBuffer]);
    }
    catch (err) {
        workerSelf?.postMessage({
            type: 'compile-error',
            requestId,
            message: err instanceof Error ? err.message : String(err),
        });
    }
}
{
    const workerSelf = getWorkerSelf();
    if (workerSelf) {
        // Serialize async worker messages via a promise chain so concurrent
        // session.run() / release() calls can never race; keep 'cancel' immediate.
        let messageChain = Promise.resolve();
        workerSelf.onmessage = (event) => {
            const msg = event.data;
            if (!msg || typeof msg.type !== 'string')
                return;
            if (msg.type === 'cancel') {
                state.cancelEpoch += 1;
                state.cancelRequested = true;
                return;
            }
            const queuedCancelEpoch = state.cancelEpoch;
            messageChain = messageChain
                .then(async () => {
                switch (msg.type) {
                    case 'init':
                        await handleInit(msg);
                        break;
                    case 'recognize-page':
                        await handleRecognizePage(msg, queuedCancelEpoch);
                        break;
                    case 'compile':
                        handleCompile(msg);
                        break;
                    case 'compile-musicxml':
                        handleCompileMusicXml(msg);
                        break;
                    case 'emit-ocr-regions': {
                        const fn = emitOcrRegions;
                        const regions = fn(msg.bands, msg.tokens, msg.caXyStats, msg.contentHwPx, msg.opts);
                        workerSelf.postMessage({ type: 'ocr-regions-done', requestId: msg.requestId, regions });
                        break;
                    }
                    case 'extract-clean-ocr-crop': {
                        const fn = extractCleanOcrCrop;
                        const crop = fn(msg.image, msg.region, msg.spPx, msg.opts);
                        workerSelf.postMessage({ type: 'ocr-crop-done', requestId: msg.requestId, crop });
                        break;
                    }
                    case 'split-packet-pages': {
                        const fn = splitAndStitchPacketPages;
                        const result = await fn(msg.pages, msg.encoderFn, msg.decoderFn, msg.opts);
                        workerSelf.postMessage({ type: 'split-packet-done', requestId: msg.requestId, result });
                        break;
                    }
                    case 'plan-two-mode-bands': {
                        const fn = planTwoModeBands;
                        const plan = fn(msg.imageMeta, msg.staffCenters, msg.spPx, msg.opts);
                        workerSelf.postMessage({ type: 'plan-bands-done', requestId: msg.requestId, plan });
                        break;
                    }
                    case 'slice-prev-state-for-band': {
                        const fn = slicePrevStateForBand;
                        const sliced = fn(msg.prevState, msg.staffStart, msg.staffEnd, msg.activeTime, msg.activeKey);
                        workerSelf.postMessage({ type: 'slice-prev-state-done', requestId: msg.requestId, sliced });
                        break;
                    }
                    case 'stitch-mode-a-bands': {
                        const fn = stitchModeABands;
                        const stitched = fn(msg.bands, msg.opts);
                        workerSelf.postMessage({ type: 'stitch-mode-a-done', requestId: msg.requestId, stitched });
                        break;
                    }
                    case 'stitch-mode-b-bands': {
                        const fn = stitchModeBBands;
                        const stitched = fn(msg.bands, msg.opts);
                        workerSelf.postMessage({ type: 'stitch-mode-b-done', requestId: msg.requestId, stitched });
                        break;
                    }
                    default:
                        break;
                }
            })
                .catch((err) => {
                console.error('Worker message handler error:', err);
                sendWorkerLog('error', err instanceof Error ? err.message : String(err), { msgType: msg.type, stack: err instanceof Error ? err.stack : undefined });
                if (msg.requestId !== undefined) {
                    workerSelf.postMessage({
                        type: 'error',
                        requestId: msg.requestId,
                        message: err instanceof Error ? err.message : String(err),
                    });
                }
            });
        };
    }
}
