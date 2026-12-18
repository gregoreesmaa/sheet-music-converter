/**
 * Gutter-Partitioned Two-Mode Band Planner, Page-2+ <prev_state> Slicer,
 * Mode-A Intra-System Vertical <staff> Zipper & Mode-B Temporal <sys> Stitcher.
 *
 * Exact ES-module browser/worker parity with `tmp-train/mvd/band_tiler.py` (Spec §5.1.3).
 */
const SPECIAL_DROP_TOKENS = new Set(["<pad>", "<bos>", "<eos>"]);
const SYS_TOKEN = "<sys>";
const SCHEMA_PREFIX = "<schema:";
const SCORE_META_OPEN = "<score_meta>";
const SCORE_META_CLOSE = "</score_meta>";
const DUR_BEATS = {
    breve: 8.0,
    whole: 4.0,
    half: 2.0,
    quarter: 1.0,
    eighth: 0.5,
    "16th": 0.25,
    "32nd": 0.125,
    "64th": 0.0625,
    "128th": 0.03125,
};
const BEATS_TO_DUR = Object.entries(DUR_BEATS)
    .map(([k, v]) => [v, k])
    .sort((a, b) => b[0] - a[0]);
const STEPS = new Set(["C", "D", "E", "F", "G", "A", "B"]);
const CLOSING_BARLINES = new Set(["bar", "bar-double", "bar-light-heavy", "bar-repeat-right"]);
const L3_SPAN_OPENS = new Set(["<sys_lyr>", "<harm>", "<tempo>", "<dir>", "<reh>", "<fb>"]);
const TEXT_SPAN_CLOSE = "</text_span>";
const GROUP_ARGS = new Set(["brace", "bracket", "barline"]);
const TAIL_EXACT = new Set([
    "dot",
    "a-2", "a-1", "a0", "a1", "a2",
    "q#", "qb", "3q#", "3qb", "acc-caut", "acc-paren",
    "slur-start", "slur-stop",
    "slur-1-open", "slur-1-close", "slur-2-open", "slur-2-close",
    "slur-3-open", "slur-3-close", "slur-4-open", "slur-4-close",
    "stacc", "accent", "tenuto", "fermata",
    "marcato", "mordent-up", "mordent-lo", "turn", "turn-inv",
    "tremolo-1", "tremolo-2", "tremolo-3", "tremolo-2n",
    "arp-up", "arp-down", "arp-non",
    "trill-line-open", "trill-line-close", "gliss-open", "gliss-close",
    "breath", "caesura", "harmonics", "cue",
    "tie-start", "tie-stop",
    "stem-up", "stem-down",
    "beam-start", "beam-cont", "beam-end", "beam-hook-l", "beam-hook-r",
    "nh-x", "nh-diamond", "nh-slash", "nh-triangle", "nh-circle-x", "nh-square",
    "str", "fret", "bend", "hopo",
]);
function isSchemaToken(tok) {
    return tok.startsWith(SCHEMA_PREFIX) && tok.endsWith(">");
}
function isBarlineToken(tok) {
    return tok === "bar" || tok.startsWith("bar-") || tok.startsWith("=");
}
function isOctTok(tok) {
    if (!tok)
        return false;
    return /^-?\d+$/.test(tok);
}
function isSignedIntTok(tok) {
    if (!tok)
        return false;
    return /^[+-]?\d+$/.test(tok);
}
function isNoteTailTok(tok) {
    return (TAIL_EXACT.has(tok) ||
        tok.startsWith("art-") ||
        tok.startsWith("xstaff-") ||
        tok.startsWith("fing-") ||
        tok.startsWith("str-") ||
        tok.startsWith("fret-"));
}
function parseTimeBeats(tok) {
    if (!tok.startsWith("time-"))
        return null;
    const body = tok.slice(5);
    if (body === "C" || body === "C-cut" || body === "cut")
        return 4.0;
    const parts = body.replace("/", "-").split("-");
    if (parts.length === 2 && /^\d+$/.test(parts[0]) && /^\d+$/.test(parts[1])) {
        const num = Number(parts[0]);
        const den = Number(parts[1]);
        if (num > 0 && den > 0)
            return num * (4.0 / den);
    }
    return null;
}
function median(arr) {
    if (!arr.length)
        return 0;
    const s = [...arr].sort((a, b) => a - b);
    const mid = Math.floor(s.length / 2);
    return s.length % 2 === 1 ? s[mid] : 0.5 * (s[mid - 1] + s[mid]);
}
function percentile(arr, p) {
    if (!arr.length)
        return 0;
    const s = [...arr].sort((a, b) => a - b);
    if (s.length === 1)
        return s[0];
    const rank = (p / 100) * (s.length - 1);
    const lo = Math.floor(rank);
    const hi = Math.min(s.length - 1, lo + 1);
    const frac = rank - lo;
    return s[lo] * (1 - frac) + s[hi] * frac;
}
function cleanBandTokens(raw) {
    const toksIn = typeof raw === "string"
        ? raw.trim().split(/\s+/).filter(Boolean)
        : Array.from(raw || [], (t) => String(t));
    const out = [];
    for (const tok of toksIn) {
        if (tok === "<eos>")
            break;
        if (!tok || SPECIAL_DROP_TOKENS.has(tok))
            continue;
        out.push(tok);
    }
    return out;
}
function extractHeaderAndSystems(toks) {
    let idx = 0;
    const n = toks.length;
    const header = [];
    if (idx < n && isSchemaToken(toks[idx])) {
        header.push(toks[idx]);
        idx += 1;
    }
    if (idx < n && toks[idx] === SCORE_META_OPEN) {
        const endMeta = toks.indexOf(SCORE_META_CLOSE, idx + 1);
        if (endMeta >= 0) {
            header.push(...toks.slice(idx, endMeta + 1));
            idx = endMeta + 1;
        }
        else {
            const firstSys = toks.indexOf(SYS_TOKEN, idx + 1);
            if (firstSys >= 0) {
                header.push(...toks.slice(idx, firstSys));
                idx = firstSys;
            }
            else {
                header.push(...toks.slice(idx));
                idx = n;
            }
        }
    }
    const systems = [];
    let cur = [];
    for (let i = idx; i < n; i++) {
        const tok = toks[i];
        if (tok === SYS_TOKEN) {
            if (cur.length) {
                systems.push(cur);
                cur = [];
            }
            continue;
        }
        if (isSchemaToken(tok))
            continue;
        if (tok === SCORE_META_OPEN) {
            const endMeta = toks.indexOf(SCORE_META_CLOSE, i + 1);
            if (endMeta >= 0) {
                i = endMeta;
            }
            continue;
        }
        cur.push(tok);
    }
    if (cur.length)
        systems.push(cur);
    return { header, systems };
}
function approxMultisetOverlap(a, b) {
    const counts = new Map();
    for (const tok of a)
        counts.set(tok, (counts.get(tok) || 0) + 1);
    let matched = 0;
    for (const tok of b) {
        const c = counts.get(tok) || 0;
        if (c > 0) {
            matched += 1;
            counts.set(tok, c - 1);
        }
    }
    return matched;
}
function lcsLength(a, b) {
    if (!a.length || !b.length)
        return 0;
    if (a.length < b.length)
        [a, b] = [b, a];
    if (a.length * b.length > 250000)
        return approxMultisetOverlap(a, b);
    let prev = new Int32Array(b.length + 1);
    let curr = new Int32Array(b.length + 1);
    for (let i = 0; i < a.length; i++) {
        const x = a[i];
        curr[0] = 0;
        for (let j = 1; j <= b.length; j++) {
            if (x === b[j - 1]) {
                curr[j] = prev[j - 1] + 1;
            }
            else {
                const left = curr[j - 1];
                const up = prev[j];
                curr[j] = left >= up ? left : up;
            }
        }
        [prev, curr] = [curr, prev];
    }
    return prev[b.length];
}
function tokenLcsSimilarity(a, b) {
    if (!a.length && !b.length)
        return 1.0;
    if (!a.length || !b.length)
        return 0.0;
    return (2.0 * lcsLength(a, b)) / (a.length + b.length);
}
function splitMeasuresLoose(sysToks) {
    const measures = [];
    let cur = [];
    for (const tok of sysToks) {
        if (isBarlineToken(tok)) {
            if (cur.length) {
                measures.push(cur);
                cur = [];
            }
        }
        else {
            cur.push(tok);
        }
    }
    if (cur.length)
        measures.push(cur);
    return measures;
}
function measureLcsSimilarity(sysA, sysB) {
    const ma = splitMeasuresLoose(sysA);
    const mb = splitMeasuresLoose(sysB);
    if (!ma.length || !mb.length)
        return tokenLcsSimilarity(sysA, sysB);
    const na = ma.length;
    const nb = mb.length;
    const dp = Array.from({ length: na + 1 }, () => new Float64Array(nb + 1));
    for (let i = 1; i <= na; i++) {
        for (let j = 1; j <= nb; j++) {
            const pairSim = tokenLcsSimilarity(ma[i - 1], mb[j - 1]);
            let best = dp[i - 1][j - 1] + pairSim;
            if (dp[i - 1][j] > best)
                best = dp[i - 1][j];
            if (dp[i][j - 1] > best)
                best = dp[i][j - 1];
            dp[i][j] = best;
        }
    }
    return (2.0 * dp[na][nb]) / (na + nb);
}
function systemSimilarity(sysA, sysB) {
    const tokSim = tokenLcsSimilarity(sysA, sysB);
    const measSim = measureLcsSimilarity(sysA, sysB);
    return Math.max(tokSim, 0.5 * (tokSim + measSim));
}
function partialSubsequenceMatch(shortSys, longSys) {
    if (!shortSys.length || !longSys.length)
        return 0.0;
    if (shortSys.length > longSys.length)
        [shortSys, longSys] = [longSys, shortSys];
    if (shortSys.length < 4)
        return 0.0;
    return lcsLength(shortSys, longSys) / shortSys.length;
}
function findSystemOverlap(accumSystems, nextSystems, minSimilarity, maxOverlapSystems) {
    const maxK = Math.min(maxOverlapSystems, accumSystems.length, nextSystems.length);
    let bestK = 0;
    let bestScore = -1.0;
    for (let k = maxK; k >= 1; k--) {
        const sims = [];
        for (let j = 0; j < k; j++) {
            const sa = accumSystems[accumSystems.length - k + j];
            const sb = nextSystems[j];
            let sim = systemSimilarity(sa, sb);
            if (sim < minSimilarity && k === 1) {
                const contain = partialSubsequenceMatch(sa, sb);
                if (contain >= Math.max(0.85, minSimilarity))
                    sim = contain;
            }
            sims.push(sim);
        }
        const meanSim = sims.reduce((acc, v) => acc + v, 0) / k;
        const minPair = Math.min(...sims);
        if (meanSim >= minSimilarity && minPair >= minSimilarity * 0.75) {
            if (k > bestK || (k === bestK && meanSim > bestScore)) {
                bestK = k;
                bestScore = meanSim;
                break;
            }
        }
    }
    return bestK;
}
export function stitchBandBekernStreams(bandStreams, opts = {}) {
    const minSimilarity = opts.minSimilarity ?? 0.65;
    const maxOverlapSystems = opts.maxOverlapSystems ?? 4;
    if (!bandStreams || !bandStreams.length)
        return [];
    const returnAsStr = bandStreams.every((b) => typeof b === "string");
    let preservedHeader = [];
    const accumSystems = [];
    let sawFirst = false;
    for (const rawBand of bandStreams) {
        const cleaned = cleanBandTokens(rawBand);
        if (!cleaned.length)
            continue;
        const { header, systems } = extractHeaderAndSystems(cleaned);
        if (!sawFirst) {
            preservedHeader = header;
            sawFirst = true;
        }
        if (!systems.length)
            continue;
        if (!accumSystems.length) {
            accumSystems.push(...systems);
            continue;
        }
        const k = findSystemOverlap(accumSystems, systems, minSimilarity, maxOverlapSystems);
        if (k <= 0) {
            accumSystems.push(...systems);
        }
        else if (k === 1) {
            if (systems[0].length > accumSystems[accumSystems.length - 1].length) {
                accumSystems[accumSystems.length - 1] = systems[0];
            }
            accumSystems.push(...systems.slice(1));
        }
        else {
            const keepFromPrev = Math.floor(k / 2);
            const dropFromPrev = k - keepFromPrev;
            if (dropFromPrev > 0)
                accumSystems.splice(accumSystems.length - dropFromPrev, dropFromPrev);
            accumSystems.push(...systems.slice(keepFromPrev));
        }
    }
    if (!preservedHeader.length && !accumSystems.length)
        return returnAsStr ? "" : [];
    const out = [...preservedHeader];
    for (let i = 0; i < accumSystems.length; i++) {
        if (i > 0)
            out.push(SYS_TOKEN);
        out.push(...accumSystems[i]);
    }
    return returnAsStr ? out.join(" ") : out;
}
// ---------------------------------------------------------------------------
// Pre-Band Gutter Partitioning & Two-Mode Band Planner
// ---------------------------------------------------------------------------
export function partitionSystemsByGutter(imgH, staffCenters, spPx, opts = {}) {
    const h = Math.floor(imgH);
    const sp = Math.max(1.0, Number(spPx) || 1.0);
    const maxBandH = Math.max(1, Math.floor(opts.maxBandH ?? 1280));
    const leftBarlineInk = opts.leftBarlineInk ?? opts.left_barline_ink ?? null;
    const centers = Array.from(staffCenters || [], Number)
        .filter((y) => y >= 0 && y < h)
        .sort((a, b) => a - b);
    const n = centers.length;
    if (n === 0 || h <= 0)
        return [];
    const pitches = [];
    for (let i = 0; i < n - 1; i++)
        pitches.push(centers[i + 1] - centers[i]);
    let medianIntraPitch = Math.max(10.0 * sp, 40.0);
    if (pitches.length) {
        const spSorted = [...pitches].sort((a, b) => a - b);
        const half = Math.max(1, Math.floor((spSorted.length + 1) / 2));
        medianIntraPitch = median(spSorted.slice(0, half));
    }
    const splitAfter = [];
    for (let i = 0; i < n - 1; i++) {
        const pitch = pitches[i];
        const wsGap = pitch - 4.0 * sp;
        const ink = leftBarlineInk && i < leftBarlineInk.length ? leftBarlineInk[i] : null;
        if (ink === false && wsGap > 2.5 * sp) {
            splitAfter.push(i);
        }
        else if (ink === true) {
            continue;
        }
        else if (pitch > 1.65 * medianIntraPitch && wsGap > 2.5 * sp) {
            splitAfter.push(i);
        }
    }
    const intervals = [];
    let curStart = 0;
    for (const idx of splitAfter) {
        intervals.push([curStart, idx + 1]);
        curStart = idx + 1;
    }
    intervals.push([curStart, n]);
    const defaultPad = Math.max(Math.round(5.0 * sp), Math.round(0.5 * medianIntraPitch));
    const regions = [];
    const nSys = intervals.length;
    for (let r = 0; r < nSys; r++) {
        const [sa, sb] = intervals[r];
        let y0;
        if (r === 0) {
            y0 = centers[sa] <= 2.5 * defaultPad ? 0 : Math.max(0, Math.floor(centers[sa] - defaultPad));
        }
        else {
            const prevBot = centers[intervals[r - 1][1] - 1];
            y0 = Math.max(0, Math.round(0.5 * (prevBot + centers[sa])));
        }
        let y1;
        if (r === nSys - 1) {
            y1 = (h - centers[sb - 1]) <= 2.5 * defaultPad ? h : Math.min(h, Math.ceil(centers[sb - 1] + defaultPad));
        }
        else {
            const nextTop = centers[intervals[r + 1][0]];
            y1 = Math.min(h, Math.round(0.5 * (centers[sb - 1] + nextTop)));
        }
        y0 = Math.max(0, Math.min(y0, Math.floor(centers[sa] - 2.0 * sp)));
        y1 = Math.min(h, Math.max(y1, Math.ceil(centers[sb - 1] + 2.0 * sp)));
        if (y1 <= y0)
            y1 = Math.min(h, Math.max(y0 + 1, Math.ceil(centers[sb - 1] + defaultPad)));
        const mode = (y1 - y0) > maxBandH ? "mode_a" : "mode_b";
        regions.push({ sysIdx: r, staffStart: sa, staffEnd: sb, y0, y1, mode });
    }
    return regions;
}
export function planTwoModeBands(imageMeta, staffCenters, spPx, opts = {}) {
    const imgH = Math.floor(imageMeta.height ?? imageMeta.img_h ?? 0);
    const imgW = Math.floor(imageMeta.width ?? imageMeta.img_w ?? 0);
    const leftBarlineInk = imageMeta.leftBarlineInk ?? imageMeta.left_barline_ink ?? null;
    const maxBandH = Math.max(1, Math.floor(opts.maxBandH ?? 1280));
    const stavesPerBand = Math.max(2, Math.floor(opts.stavesPerBand ?? 8));
    const overlapStaves = Math.max(1, Math.floor(opts.overlapStaves ?? 1));
    const sp = Math.max(1.0, Number(spPx) || 1.0);
    const centers = Array.from(staffCenters || [], Number)
        .filter((y) => y >= 0 && y < imgH)
        .sort((a, b) => a - b);
    if (imgH <= 0)
        return { systems: [], bands: [], imgH, imgW, spPx: sp };
    const systems = partitionSystemsByGutter(imgH, centers, sp, { leftBarlineInk, maxBandH });
    if (imgH <= maxBandH || !systems.length) {
        const sysIndices = systems.map((s) => s.sysIdx);
        const staffStart = systems.length ? systems[0].staffStart : 0;
        const staffEnd = systems.length ? systems[systems.length - 1].staffEnd : 0;
        return {
            systems,
            bands: [
                {
                    bandIdx: 0,
                    y0: 0,
                    y1: imgH,
                    mode: "single",
                    sysIndices,
                    staffStart,
                    staffEnd,
                    isLast: true,
                    y0Norm: 0.0,
                    y1Norm: 1.0,
                },
            ],
            imgH,
            imgW,
            spPx: sp,
        };
    }
    const rawBands = [];
    const padPx = Math.max(Math.round(4.5 * sp), 24);
    let idx = 0;
    while (idx < systems.length) {
        const s = systems[idx];
        if (s.mode === "mode_a") {
            let stA = s.staffStart;
            while (stA < s.staffEnd) {
                const y0 = stA === s.staffStart ? s.y0 : Math.max(s.y0, Math.floor(centers[stA] - padPx));
                const maxEndIdx = Math.min(s.staffEnd - 1, stA + stavesPerBand - 1);
                let endIdx = stA;
                for (let cand = stA; cand <= maxEndIdx; cand++) {
                    const candY1 = cand === s.staffEnd - 1 ? s.y1 : Math.min(s.y1, Math.ceil(centers[cand] + padPx));
                    if (candY1 - y0 <= maxBandH) {
                        endIdx = cand;
                    }
                    else {
                        break;
                    }
                }
                let y1 = endIdx === s.staffEnd - 1 ? s.y1 : Math.min(s.y1, Math.ceil(centers[endIdx] + padPx));
                if (y1 - y0 > maxBandH)
                    y1 = Math.min(s.y1, y0 + maxBandH);
                rawBands.push([y0, y1, "mode_a", [s.sysIdx], stA, endIdx + 1]);
                if (endIdx >= s.staffEnd - 1)
                    break;
                const effOv = Math.min(overlapStaves, Math.max(1, endIdx - stA));
                stA = Math.max(stA + 1, endIdx - effOv + 1);
            }
            idx += 1;
        }
        else {
            let runEnd = idx;
            while (runEnd < systems.length && systems[runEnd].mode === "mode_b")
                runEnd += 1;
            const run = systems.slice(idx, runEnd);
            let rPos = 0;
            while (rPos < run.length) {
                const y0 = run[rPos].y0;
                let endR = rPos;
                for (let cand = rPos; cand < run.length; cand++) {
                    if (run[cand].y1 - y0 <= maxBandH)
                        endR = cand;
                    else
                        break;
                }
                const y1 = run[endR].y1;
                const sysIds = run.slice(rPos, endR + 1).map((x) => x.sysIdx);
                rawBands.push([y0, y1, "mode_b", sysIds, run[rPos].staffStart, run[endR].staffEnd]);
                if (endR >= run.length - 1)
                    break;
                rPos = endR > rPos ? Math.max(rPos + 1, endR) : endR + 1;
            }
            idx = runEnd;
        }
    }
    const nB = rawBands.length;
    const bands = rawBands.map(([y0, y1, mode, sysIndices, staffStart, staffEnd], bI) => ({
        bandIdx: bI,
        y0,
        y1,
        mode,
        sysIndices,
        staffStart,
        staffEnd,
        isLast: bI === nB - 1,
        y0Norm: y0 / imgH,
        y1Norm: y1 / imgH,
    }));
    return { systems, bands, imgH, imgW, spPx: sp };
}
export function slicePrevStateForBand(prevState, staffStart, staffEnd, activeTime = null) {
    let toks = typeof prevState === "string"
        ? prevState.trim().split(/\s+/).filter(Boolean)
        : Array.from(prevState || [], String);
    if (!toks.length)
        return "";
    if (toks[0] === "<prev_state>")
        toks = toks.slice(1);
    if (toks.length && toks[toks.length - 1] === "</prev_state>")
        toks = toks.slice(0, -1);
    const staves = [];
    let cur = [];
    for (const t of toks) {
        if (t === "<staff>") {
            staves.push(cur);
            cur = [];
        }
        else {
            cur.push(t);
        }
    }
    staves.push(cur);
    let timeToks = [];
    if (activeTime != null) {
        const arr = typeof activeTime === "string" ? activeTime.split(/\s+/) : Array.from(activeTime, String);
        timeToks = arr.filter((t) => t.startsWith("time-"));
    }
    if (!timeToks.length) {
        for (const st of staves) {
            const found = st.filter((t) => t.startsWith("time-"));
            if (found.length) {
                timeToks = found.length >= 2 && found[1] !== found[0] ? found.slice(0, 2) : found.slice(0, 1);
                break;
            }
        }
    }
    const sa = Math.max(0, Math.min(staves.length, Math.floor(staffStart)));
    const sb = Math.max(sa, Math.min(staves.length, Math.floor(staffEnd)));
    let sliced = staves.slice(sa, sb).map((s) => [...s]);
    if (!sliced.length && staves.length)
        sliced = [[...staves[staves.length - 1]]];
    if (sliced.length && timeToks.length && !sliced[0].some((t) => t.startsWith("time-"))) {
        sliced[0].push(...timeToks);
    }
    const out = ["<prev_state>"];
    for (let i = 0; i < sliced.length; i++) {
        if (i > 0)
            out.push("<staff>");
        out.push(...sliced[i]);
    }
    out.push("</prev_state>");
    return out.join(" ");
}
// ---------------------------------------------------------------------------
// Mode-A Intra-System Vertical <staff> Zipper
// ---------------------------------------------------------------------------
function splitStreamWrappers(toks) {
    let i = 0;
    const n = toks.length;
    const hdr = [];
    while (i < n) {
        const t = toks[i];
        if (isSchemaToken(t)) {
            hdr.push(t);
            i += 1;
        }
        else if (t === SCORE_META_OPEN) {
            const endM = toks.indexOf(SCORE_META_CLOSE, i + 1);
            if (endM >= 0) {
                hdr.push(...toks.slice(i, endM + 1));
                i = endM + 1;
            }
            else {
                hdr.push(...toks.slice(i));
                i = n;
            }
        }
        else {
            break;
        }
    }
    return { wrappers: hdr, body: toks.slice(i) };
}
function splitSystemHeaderAndBody(sysToks) {
    const music = [];
    const l3Spans = [];
    let i = 0;
    const n = sysToks.length;
    while (i < n) {
        const t = sysToks[i];
        if (L3_SPAN_OPENS.has(t)) {
            const sp = [t];
            i += 1;
            while (i < n) {
                sp.push(sysToks[i]);
                if (sysToks[i] === TEXT_SPAN_CLOSE) {
                    i += 1;
                    break;
                }
                i += 1;
            }
            l3Spans.push(sp);
        }
        else {
            music.push(t);
            i += 1;
        }
    }
    const mN = music.length;
    let j = 0;
    const blocks = [];
    let cur = [];
    let curHasCore = false;
    const flushCur = () => {
        if (cur.length) {
            blocks.push(cur);
            cur = [];
            curHasCore = false;
        }
    };
    while (j < mN) {
        const t = music[j];
        if (t === "<group>") {
            if (curHasCore)
                flushCur();
            cur.push(t);
            j += 1;
            if (j < mN && GROUP_ARGS.has(music[j])) {
                cur.push(music[j]);
                j += 1;
            }
            continue;
        }
        if (t === "<part>") {
            if (curHasCore)
                flushCur();
            cur.push(t);
            j += 1;
            continue;
        }
        if (t === "<part_name>") {
            if (curHasCore)
                flushCur();
            cur.push(t);
            j += 1;
            while (j < mN) {
                cur.push(music[j]);
                if (music[j] === TEXT_SPAN_CLOSE) {
                    j += 1;
                    break;
                }
                j += 1;
            }
            continue;
        }
        if (t === "<staff-def>") {
            if (curHasCore)
                flushCur();
            cur.push(t);
            j += 1;
            if (j < mN && music[j].startsWith("lines-")) {
                cur.push(music[j]);
                j += 1;
            }
            continue;
        }
        if (t.startsWith("clef-")) {
            if (curHasCore && cur.some((x) => x.startsWith("clef-")))
                flushCur();
            cur.push(t);
            curHasCore = true;
            j += 1;
            continue;
        }
        if (t.startsWith("key") || t.startsWith("time-")) {
            cur.push(t);
            curHasCore = true;
            j += 1;
            continue;
        }
        if (t === "<transpose>" && j + 2 < mN && isSignedIntTok(music[j + 1]) && isSignedIntTok(music[j + 2])) {
            cur.push(music[j], music[j + 1], music[j + 2]);
            curHasCore = true;
            j += 3;
            continue;
        }
        break;
    }
    if (cur.length)
        blocks.push(cur);
    return { hdrBlocks: blocks, musicBody: music.slice(j), l3Spans };
}
function splitBodyIntoMeasures(body) {
    const measures = [];
    let curM = [];
    const pushM = (toks, barline) => {
        const staves = [];
        let sc = [];
        for (const x of toks) {
            if (x === "<staff>") {
                staves.push(sc);
                sc = [];
            }
            else {
                sc.push(x);
            }
        }
        staves.push(sc);
        measures.push({ staves, barline });
    };
    for (const t of body) {
        if (CLOSING_BARLINES.has(t)) {
            pushM(curM, t);
            curM = [];
        }
        else {
            curM.push(t);
        }
    }
    if (curM.length)
        pushM(curM, null);
    return measures;
}
function scanNoteheadsInStaff(segToks, barlen = 4.0) {
    const notes = [];
    const n = segToks.length;
    let i = 0;
    let cursor = 0.0;
    let lastOnset = 0.0;
    let curVoice = 1;
    const voiceCursors = new Map([[1, 0.0]]);
    while (i < n) {
        const tok = segToks[i];
        if (tok.startsWith("voice-") && /^\d+$/.test(tok.slice(6))) {
            curVoice = Number(tok.slice(6));
            cursor = voiceCursors.get(curVoice) ?? 0.0;
            i += 1;
            continue;
        }
        if (tok === "<transpose>" && i + 2 < n) {
            i += 3;
            continue;
        }
        if (tok === "<multirest>" && i + 1 < n) {
            i += 2;
            continue;
        }
        if (tok === "bar-rest") {
            cursor = barlen;
            voiceCursors.set(curVoice, cursor);
            i += 1;
            continue;
        }
        if (tok === "rest" && i + 1 < n && segToks[i + 1] in DUR_BEATS) {
            const base = DUR_BEATS[segToks[i + 1]];
            i += 2;
            let dots = 0;
            while (i < n && isNoteTailTok(segToks[i])) {
                if (segToks[i] === "dot")
                    dots += 1;
                i += 1;
            }
            cursor += base * (2.0 - Math.pow(0.5, dots));
            voiceCursors.set(curVoice, cursor);
            continue;
        }
        const startPos = i;
        let j = i;
        let isGrace = false;
        let isChord = false;
        if (j < n && (segToks[j] === "grace" || segToks[j] === "grace-slash")) {
            isGrace = true;
            j += 1;
        }
        if (j < n && (segToks[j] === "chord" || segToks[j] === "<chord>")) {
            isChord = true;
            j += 1;
        }
        if (j < n && segToks[j] === "unpitched")
            j += 1;
        if (j + 2 < n && segToks[j] in DUR_BEATS && STEPS.has(segToks[j + 1]) && isOctTok(segToks[j + 2])) {
            const durTok = segToks[j];
            const base = DUR_BEATS[durTok];
            const step = segToks[j + 1];
            const oct = segToks[j + 2];
            j += 3;
            let dots = 0;
            const tail = [];
            while (j < n && isNoteTailTok(segToks[j])) {
                if (segToks[j] === "dot")
                    dots += 1;
                tail.push(segToks[j]);
                j += 1;
            }
            const dur = isGrace ? 0.0 : base * (2.0 - Math.pow(0.5, dots));
            const onset = isChord ? lastOnset : cursor;
            notes.push({
                startTok: startPos,
                endTok: j,
                onset,
                dur,
                durTok,
                step,
                oct,
                tail,
                isGrace,
                isChord,
                voice: curVoice,
            });
            if (!isChord && !isGrace) {
                lastOnset = onset;
                cursor += dur;
                voiceCursors.set(curVoice, cursor);
            }
            i = j;
            continue;
        }
        i += 1;
    }
    return notes;
}
function beatsToDurationTokens(beats) {
    if (beats <= 0)
        return ["16th", []];
    let bestErr = 1e9;
    let bestPair = ["quarter", []];
    for (const [val, name] of BEATS_TO_DUR) {
        for (const dots of [0, 1]) {
            const dVal = val * (dots === 1 ? 1.5 : 1.0);
            const err = Math.abs(dVal - beats);
            if (err < bestErr - 1e-6) {
                bestErr = err;
                bestPair = [name, dots === 1 ? ["dot"] : []];
            }
        }
    }
    return bestPair;
}
function splitStaffMeasureAtBeat(segToks, splitBeat) {
    const notes = scanNoteheadsInStaff(segToks, splitBeat * 2.0);
    if (!notes.length)
        return { leftToks: [...segToks], rightToks: ["bar-rest"], emittedMap: [] };
    const leftToks = [];
    const rightToks = [];
    const emittedMap = [];
    const noteByStart = new Map(notes.map((nd, idx) => [nd.startTok, [idx, nd]]));
    let i = 0;
    let cursor = 0.0;
    const n = segToks.length;
    while (i < n) {
        const entry = noteByStart.get(i);
        if (entry !== undefined) {
            const [origIdx, nd] = entry;
            const endBeat = nd.onset + nd.dur;
            const rawToks = segToks.slice(nd.startTok, nd.endTok);
            if (endBeat <= splitBeat + 1e-6) {
                leftToks.push(...rawToks);
                emittedMap.push([0, origIdx]);
            }
            else if (nd.onset >= splitBeat - 1e-6) {
                rightToks.push(...rawToks);
                emittedMap.push([1, origIdx]);
            }
            else {
                const [ldTok, lDots] = beatsToDurationTokens(splitBeat - nd.onset);
                const [rdTok, rDots] = beatsToDurationTokens(endBeat - splitBeat);
                const prefix = [];
                if (nd.isGrace)
                    prefix.push("grace");
                if (nd.isChord)
                    prefix.push("<chord>");
                if (rawToks.slice(0, 3).includes("unpitched"))
                    prefix.push("unpitched");
                const baseTail = nd.tail.filter((t) => t !== "dot" && t !== "tie-start" && t !== "tie-stop");
                leftToks.push(...prefix, ldTok, nd.step, nd.oct, ...lDots, ...baseTail, "tie-start");
                rightToks.push(...prefix, rdTok, nd.step, nd.oct, ...rDots, ...baseTail, "tie-stop");
                emittedMap.push([0, origIdx]);
                emittedMap.push([1, -1]);
            }
            cursor = Math.max(cursor, endBeat);
            i = nd.endTok;
            continue;
        }
        const tok = segToks[i];
        if (tok === "rest" && i + 1 < n && segToks[i + 1] in DUR_BEATS) {
            const base = DUR_BEATS[segToks[i + 1]];
            let j = i + 2;
            let dots = 0;
            while (j < n && isNoteTailTok(segToks[j])) {
                if (segToks[j] === "dot")
                    dots += 1;
                j += 1;
            }
            const dur = base * (2.0 - Math.pow(0.5, dots));
            if (cursor + dur <= splitBeat + 1e-6) {
                leftToks.push(...segToks.slice(i, j));
            }
            else if (cursor >= splitBeat - 1e-6) {
                rightToks.push(...segToks.slice(i, j));
            }
            else {
                const [ldTok, lDots] = beatsToDurationTokens(splitBeat - cursor);
                const [rdTok, rDots] = beatsToDurationTokens(cursor + dur - splitBeat);
                leftToks.push("rest", ldTok, ...lDots);
                rightToks.push("rest", rdTok, ...rDots);
            }
            cursor += dur;
            i = j;
            continue;
        }
        if (cursor < splitBeat - 1e-6)
            leftToks.push(tok);
        else
            rightToks.push(tok);
        i += 1;
    }
    return {
        leftToks: leftToks.length ? leftToks : ["bar-rest"],
        rightToks: rightToks.length ? rightToks : ["bar-rest"],
        emittedMap,
    };
}
function alignMeasuresMonotonicDp(refMeasures, candMeasures) {
    const m = refMeasures.length;
    const n = candMeasures.length;
    if (m === 0 && n === 0)
        return [];
    if (m === n)
        return Array.from({ length: m }, (_, i) => [[i], [i]]);
    if (m === 0)
        return Array.from({ length: n }, (_, j) => [[], [j]]);
    if (n === 0)
        return Array.from({ length: m }, (_, i) => [[i], []]);
    const pairScore = (rIdxs, cIdxs) => {
        const rToks = rIdxs.flatMap((ri) => refMeasures[ri][0]);
        const cToks = cIdxs.flatMap((ci) => candMeasures[ci][0]);
        const sim = tokenLcsSimilarity(rToks, cToks);
        const rx = refMeasures[rIdxs[rIdxs.length - 1]][1];
        const cx = candMeasures[cIdxs[cIdxs.length - 1]][1];
        let xBonus = 0.0;
        if (rx != null && cx != null)
            xBonus = 0.25 * Math.max(0.0, 1.0 - Math.abs(rx - cx) * 4.0);
        return sim + xBonus;
    };
    const negInf = -1e9;
    const dp = Array.from({ length: m + 1 }, () => new Float64Array(n + 1).fill(negInf));
    const back = Array.from({ length: m + 1 }, () => Array(n + 1).fill(null));
    dp[0][0] = 0.0;
    for (let i = 0; i <= m; i++) {
        for (let j = 0; j <= n; j++) {
            if (dp[i][j] <= negInf / 2)
                continue;
            if (i + 1 <= m && j + 1 <= n) {
                const sc = dp[i][j] + pairScore([i], [j]);
                if (sc > dp[i + 1][j + 1]) {
                    dp[i + 1][j + 1] = sc;
                    back[i + 1][j + 1] = [i, j];
                }
            }
            if (i + 2 <= m && j + 1 <= n) {
                const sc = dp[i][j] + 1.15 * pairScore([i, i + 1], [j]);
                if (sc > dp[i + 2][j + 1]) {
                    dp[i + 2][j + 1] = sc;
                    back[i + 2][j + 1] = [i, j];
                }
            }
            if (i + 1 <= m && j + 2 <= n) {
                const sc = dp[i][j] + 1.15 * pairScore([i], [j, j + 1]);
                if (sc > dp[i + 1][j + 2]) {
                    dp[i + 1][j + 2] = sc;
                    back[i + 1][j + 2] = [i, j];
                }
            }
            if (i + 1 <= m) {
                const sc = dp[i][j] - 0.5;
                if (sc > dp[i + 1][j]) {
                    dp[i + 1][j] = sc;
                    back[i + 1][j] = [i, j];
                }
            }
            if (j + 1 <= n) {
                const sc = dp[i][j] - 0.5;
                if (sc > dp[i][j + 1]) {
                    dp[i][j + 1] = sc;
                    back[i][j + 1] = [i, j];
                }
            }
        }
    }
    const align = [];
    let ci = m;
    let cj = n;
    while (ci > 0 || cj > 0) {
        const prev = back[ci][cj];
        if (!prev)
            break;
        const [pi, pj] = prev;
        const rRange = [];
        for (let k = pi; k < ci; k++)
            rRange.push(k);
        const cRange = [];
        for (let k = pj; k < cj; k++)
            cRange.push(k);
        align.push([rRange, cRange]);
        ci = pi;
        cj = pj;
    }
    align.reverse();
    return align;
}
function parseL3SpanItems(span, spanTokStart, caXy) {
    if (!span.length)
        return [];
    const tag = span[0];
    const inner = span[span.length - 1] === TEXT_SPAN_CLOSE ? span.slice(1, -1) : span.slice(1);
    const items = [];
    if (tag === "<sys_lyr>") {
        let verse = "v=1";
        let idx = 0;
        if (idx < inner.length && inner[idx].startsWith("v=") && /^\d+$/.test(inner[idx].slice(2))) {
            verse = inner[idx];
            idx += 1;
        }
        let words = [];
        while (idx < inner.length) {
            const t = inner[idx];
            if (t.length >= 2 && t[0] === "@" && /^\d+$/.test(t.slice(1))) {
                const tokPos = spanTokStart + 1 + idx;
                const ex = caXy && tokPos < caXy.length ? Number(caXy[tokPos][0]) : null;
                items.push({ tag, verse, words: [...words], anchor: Number(t.slice(1)), eX: ex });
                words = [];
            }
            else {
                words.push(t);
            }
            idx += 1;
        }
        return items;
    }
    let curAnchor = null;
    let curWords = [];
    let curEx = null;
    for (let idx = 0; idx < inner.length; idx++) {
        const t = inner[idx];
        const tokPos = spanTokStart + 1 + idx;
        const ex = caXy && tokPos < caXy.length ? Number(caXy[tokPos][0]) : null;
        if (t.length >= 2 && t[0] === "@" && /^\d+$/.test(t.slice(1))) {
            const aVal = Number(t.slice(1));
            if (curWords.length) {
                items.push({ tag, verse: null, words: [...curWords], anchor: aVal, eX: curEx ?? ex });
                curWords = [];
                curAnchor = null;
                curEx = null;
            }
            else {
                curAnchor = aVal;
                if (curEx == null)
                    curEx = ex;
            }
        }
        else {
            curWords.push(t);
            if (curEx == null)
                curEx = ex;
        }
    }
    if (curWords.length) {
        items.push({ tag, verse: null, words: [...curWords], anchor: curAnchor, eX: curEx });
    }
    return items;
}
export function stitchModeABands(bands, opts = {}) {
    const sysStartMeasure = opts.sysStartMeasure ?? 0;
    if (!bands || !bands.length)
        return "";
    const parsed = bands.map((b, bIdx) => {
        const raw = b.tokens ?? b.bekern ?? [];
        const toks = cleanBandTokens(raw);
        const caXy = b.caXyStats ?? b.ca_xy_stats ?? null;
        const { wrappers, body } = splitStreamWrappers(toks);
        const { hdrBlocks, musicBody, l3Spans } = splitSystemHeaderAndBody(body);
        const measures = splitBodyIntoMeasures(musicBody);
        let barlen = 4.0;
        for (const blk of hdrBlocks) {
            for (const t of blk) {
                const bl = parseTimeBeats(t);
                if (bl != null) {
                    barlen = bl;
                    break;
                }
            }
        }
        const bodyOffset = wrappers.length + hdrBlocks.reduce((acc, blk) => acc + blk.length, 0);
        const barEx = [];
        const noteheads = [];
        let tokCursor = bodyOffset;
        let firstM1Beat0Ex = null;
        for (let mIdx = 0; mIdx < measures.length; mIdx++) {
            const { staves, barline } = measures[mIdx];
            for (let stI = 0; stI < staves.length; stI++) {
                if (stI > 0)
                    tokCursor += 1;
                const seg = staves[stI];
                const segNotes = scanNoteheadsInStaff(seg, barlen);
                for (const nd of segNotes) {
                    const nTokPos = tokCursor + nd.startTok;
                    const nEx = caXy && nTokPos < caXy.length ? Number(caXy[nTokPos][0]) : null;
                    if (mIdx === 0 && Math.abs(nd.onset) < 1e-6 && nEx != null) {
                        if (firstM1Beat0Ex == null || nEx < firstM1Beat0Ex)
                            firstM1Beat0Ex = nEx;
                    }
                    noteheads.push({
                        localIdx: noteheads.length,
                        measureIdx: mIdx,
                        bandStaffIdx: stI,
                        onset: nd.onset,
                        dur: nd.dur,
                        eX: nEx,
                    });
                }
                tokCursor += seg.length;
            }
            if (barline != null) {
                barEx.push(caXy && tokCursor < caXy.length ? Number(caXy[tokCursor][0]) : null);
                tokCursor += 1;
            }
            else {
                barEx.push(null);
            }
        }
        const l3Items = [];
        let l3Cursor = tokCursor;
        for (const sp of l3Spans) {
            l3Items.push(...parseL3SpanItems(sp, l3Cursor, caXy));
            l3Cursor += sp.length;
        }
        const staffStart = Number(b.staffStart ?? b.staff_start ?? 0);
        const staffEnd = Number(b.staffEnd ?? b.staff_end ?? staffStart + hdrBlocks.length);
        return {
            bandIdx: bIdx,
            wrappers,
            hdrBlocks,
            measures,
            barEx,
            barlen,
            noteheads,
            firstM1Beat0Ex,
            l3Items,
            staffStart,
            staffEnd,
            bisectedBrace: Boolean(b.bisectedBrace ?? b.bisected_brace ?? false),
        };
    });
    const nBands = parsed.length;
    const keepLo = Array(nBands).fill(0);
    const keepHi = parsed.map((p) => p.hdrBlocks.length);
    const overlapPairs = [];
    for (let bIdx = 1; bIdx < nBands; bIdx++) {
        const prev = parsed[bIdx - 1];
        const curr = parsed[bIdx];
        const ov = Math.min(Math.max(0, prev.staffEnd - curr.staffStart), prev.hdrBlocks.length, curr.hdrBlocks.length);
        if (ov > 0) {
            const keepUpper = Math.floor((ov + 1) / 2);
            const discardUpper = ov - keepUpper;
            keepHi[bIdx - 1] = Math.min(keepHi[bIdx - 1], prev.hdrBlocks.length - discardUpper);
            keepLo[bIdx] = Math.max(keepLo[bIdx], keepUpper);
            overlapPairs.push([prev.hdrBlocks.length - ov, 0]);
        }
        else {
            overlapPairs.push([-1, -1]);
        }
    }
    // Prune Layer-3 spans owned by discarded overlap staves BEFORE @i_global dedup
    for (let bIdx = 0; bIdx < nBands; bIdx++) {
        const p = parsed[bIdx];
        p.l3Items = p.l3Items.filter((item) => {
            if (item.tag === "<tempo>" || item.tag === "<reh>")
                return true;
            if (item.anchor != null && item.anchor >= 0 && item.anchor < p.noteheads.length) {
                const ownerSt = p.noteheads[item.anchor].bandStaffIdx;
                if (ownerSt < keepLo[bIdx] || ownerSt >= keepHi[bIdx])
                    return false;
            }
            return true;
        });
    }
    // Stitch headers & re-merge bisected braced <staff-def> under one <part>
    const stitchedHeaders = [];
    for (let bIdx = 0; bIdx < nBands; bIdx++) {
        const p = parsed[bIdx];
        for (let sLoc = keepLo[bIdx]; sLoc < keepHi[bIdx]; sLoc++) {
            const blk = [...p.hdrBlocks[sLoc]];
            if (bIdx > 0 && sLoc === keepLo[bIdx] && stitchedHeaders.length) {
                const prevBlk = stitchedHeaders[stitchedHeaders.length - 1];
                const prevHasBrace = prevBlk.includes("<group>") && prevBlk.includes("brace");
                if ((p.bisectedBrace || prevHasBrace) && blk.includes("<part>") && blk.includes("<staff-def>") && !blk.includes("<group>")) {
                    const pIdx = blk.indexOf("<part>");
                    const sdIdx = blk.indexOf("<staff-def>");
                    if (pIdx < sdIdx)
                        blk.splice(pIdx, 1);
                }
            }
            stitchedHeaders.push(blk);
        }
    }
    const mCons = parsed[0].measures.length;
    const consBarlines = parsed[0].measures.map((m) => m.barline);
    const consBarlen = parsed[0].barlen;
    const bandAligned = [];
    const bandMToCons = [];
    // Band 0
    const b0NhMap = new Map();
    for (const nh of parsed[0].noteheads) {
        const k = `${nh.measureIdx}:${nh.bandStaffIdx}`;
        let list = b0NhMap.get(k);
        if (!list) {
            list = [];
            b0NhMap.set(k, list);
        }
        list.push(nh.localIdx);
    }
    const b0Meas = [];
    const b0MMap = new Map();
    for (let mC = 0; mC < mCons; mC++) {
        b0MMap.set(mC, mC);
        const stMap = new Map();
        const staves = parsed[0].measures[mC].staves;
        for (let sLoc = keepLo[0]; sLoc < keepHi[0]; sLoc++) {
            const seg = sLoc < staves.length ? [...staves[sLoc]] : ["bar-rest"];
            stMap.set(sLoc, [seg, [...(b0NhMap.get(`${mC}:${sLoc}`) || [])]]);
        }
        b0Meas.push(stMap);
    }
    bandAligned.push(b0Meas);
    bandMToCons.push(b0MMap);
    for (let bIdx = 1; bIdx < nBands; bIdx++) {
        const prev = parsed[bIdx - 1];
        const curr = parsed[bIdx];
        const [ovPrevSt, ovCurrSt] = overlapPairs[bIdx - 1];
        const refDesc = [];
        for (let mC = 0; mC < mCons; mC++) {
            if (ovPrevSt >= 0 && mC < prev.measures.length) {
                const stToks = ovPrevSt < prev.measures[mC].staves.length ? prev.measures[mC].staves[ovPrevSt] : [];
                refDesc.push([stToks, prev.barEx[mC]]);
            }
            else {
                refDesc.push([[], null]);
            }
        }
        const candDesc = [];
        for (let mB = 0; mB < curr.measures.length; mB++) {
            if (ovCurrSt >= 0) {
                const stToks = ovCurrSt < curr.measures[mB].staves.length ? curr.measures[mB].staves[ovCurrSt] : [];
                candDesc.push([stToks, curr.barEx[mB]]);
            }
            else {
                candDesc.push([[], null]);
            }
        }
        const dpAlign = alignMeasuresMonotonicDp(refDesc, candDesc);
        const currNhMap = new Map();
        for (const nh of curr.noteheads) {
            const k = `${nh.measureIdx}:${nh.bandStaffIdx}`;
            let list = currNhMap.get(k);
            if (!list) {
                list = [];
                currNhMap.set(k, list);
            }
            list.push(nh.localIdx);
        }
        const bMeas = Array.from({ length: mCons }, () => new Map());
        const bMMap = new Map();
        for (const [rIdxs, cIdxs] of dpAlign) {
            if (rIdxs.length === 1 && cIdxs.length === 1) {
                const [mc] = rIdxs;
                const [mb] = cIdxs;
                bMMap.set(mb, mc);
                const staves = curr.measures[mb].staves;
                for (let sLoc = keepLo[bIdx]; sLoc < keepHi[bIdx]; sLoc++) {
                    const seg = sLoc < staves.length ? [...staves[sLoc]] : ["bar-rest"];
                    bMeas[mc].set(sLoc, [seg, [...(currNhMap.get(`${mb}:${sLoc}`) || [])]]);
                }
            }
            else if (rIdxs.length === 2 && cIdxs.length === 1) {
                const [mc0, mc1] = rIdxs;
                const [mb] = cIdxs;
                bMMap.set(mb, mc0);
                const staves = curr.measures[mb].staves;
                for (let sLoc = keepLo[bIdx]; sLoc < keepHi[bIdx]; sLoc++) {
                    const seg = sLoc < staves.length ? [...staves[sLoc]] : ["bar-rest"];
                    const origIdxs = currNhMap.get(`${mb}:${sLoc}`) || [];
                    const { leftToks, rightToks, emittedMap } = splitStaffMeasureAtBeat(seg, consBarlen);
                    const leftOrig = emittedMap
                        .filter(([side]) => side === 0)
                        .map(([, oid]) => (oid >= 0 && oid < origIdxs.length ? origIdxs[oid] : -1));
                    const rightOrig = emittedMap
                        .filter(([side]) => side === 1)
                        .map(([, oid]) => (oid >= 0 && oid < origIdxs.length ? origIdxs[oid] : -1));
                    bMeas[mc0].set(sLoc, [leftToks, leftOrig]);
                    bMeas[mc1].set(sLoc, [rightToks, rightOrig]);
                }
            }
            else if (rIdxs.length === 1 && cIdxs.length >= 2) {
                const [mc] = rIdxs;
                for (const mb of cIdxs)
                    bMMap.set(mb, mc);
                for (let sLoc = keepLo[bIdx]; sLoc < keepHi[bIdx]; sLoc++) {
                    const mergedToks = [];
                    const mergedOrig = [];
                    for (const mb of cIdxs) {
                        const staves = curr.measures[mb].staves;
                        if (sLoc < staves.length)
                            mergedToks.push(...staves[sLoc]);
                        mergedOrig.push(...(currNhMap.get(`${mb}:${sLoc}`) || []));
                    }
                    bMeas[mc].set(sLoc, [mergedToks.length ? mergedToks : ["bar-rest"], mergedOrig]);
                }
            }
            else if (rIdxs.length >= 1 && cIdxs.length === 0) {
                for (const mc of rIdxs) {
                    for (let sLoc = keepLo[bIdx]; sLoc < keepHi[bIdx]; sLoc++) {
                        bMeas[mc].set(sLoc, [["bar-rest"], []]);
                    }
                }
            }
        }
        bandAligned.push(bMeas);
        bandMToCons.push(bMMap);
    }
    // Zip measures & build global @i map
    const zippedBody = [];
    const bandToGlobalNidx = new Map();
    let globalNidx = 0;
    for (let mC = 0; mC < mCons; mC++) {
        let firstSt = true;
        for (let bIdx = 0; bIdx < nBands; bIdx++) {
            for (let sLoc = keepLo[bIdx]; sLoc < keepHi[bIdx]; sLoc++) {
                if (!firstSt)
                    zippedBody.push("<staff>");
                firstSt = false;
                const [segToks, origIdxs] = bandAligned[bIdx][mC].get(sLoc) ?? [["bar-rest"], []];
                zippedBody.push(...segToks);
                for (const oid of origIdxs) {
                    if (oid >= 0)
                        bandToGlobalNidx.set(`${bIdx}:${oid}`, globalNidx);
                    globalNidx += 1;
                }
            }
        }
        const barline = consBarlines[mC];
        if (barline != null)
            zippedBody.push(barline);
    }
    // Deduplicate Layer-3 marks
    const seenTempoReh = new Set();
    const tempoRehSpans = [];
    const seenLyr = new Set();
    const lyrByVerse = new Map();
    const seenOther = new Set();
    const otherSpans = [];
    for (let bIdx = 0; bIdx < nBands; bIdx++) {
        const p = parsed[bIdx];
        const firstM1Ex = p.firstM1Beat0Ex;
        for (const item of p.l3Items) {
            const { tag, words, anchor } = item;
            const normText = words.join(" ").trim();
            if (tag === "<tempo>" || tag === "<reh>") {
                let isBeat0 = false;
                let resM = sysStartMeasure;
                let resBeat = 0.0;
                if (anchor == null) {
                    isBeat0 = true;
                }
                else if (anchor >= 0 && anchor < p.noteheads.length) {
                    const nh = p.noteheads[anchor];
                    const mappedM = bandMToCons[bIdx].get(nh.measureIdx) ?? nh.measureIdx;
                    resM = sysStartMeasure + mappedM;
                    resBeat = nh.onset;
                    if (item.eX != null && firstM1Ex != null) {
                        if (item.eX <= firstM1Ex + 0.03 && nh.measureIdx === 0 && resBeat <= 1e-6) {
                            isBeat0 = true;
                        }
                    }
                    else if (resM === sysStartMeasure && Math.abs(resBeat) < 1e-6) {
                        isBeat0 = true;
                    }
                }
                const dKey = `${tag}|${normText}|${resM}|${Math.round(resBeat * 16.0)}`;
                if (seenTempoReh.has(dKey))
                    continue;
                seenTempoReh.add(dKey);
                if (isBeat0) {
                    tempoRehSpans.push([tag, ...words, TEXT_SPAN_CLOSE]);
                }
                else {
                    const gAnc = anchor != null ? bandToGlobalNidx.get(`${bIdx}:${anchor}`) : undefined;
                    if (gAnc != null)
                        tempoRehSpans.push([tag, ...words, `@${gAnc}`, TEXT_SPAN_CLOSE]);
                    else
                        tempoRehSpans.push([tag, ...words, TEXT_SPAN_CLOSE]);
                }
            }
            else if (tag === "<sys_lyr>") {
                if (anchor == null)
                    continue;
                const gAnc = bandToGlobalNidx.get(`${bIdx}:${anchor}`);
                if (gAnc == null)
                    continue;
                const verse = item.verse || "v=1";
                const lKey = `${verse}|${gAnc}`;
                if (seenLyr.has(lKey))
                    continue;
                seenLyr.add(lKey);
                let vList = lyrByVerse.get(verse);
                if (!vList) {
                    vList = [];
                    lyrByVerse.set(verse, vList);
                }
                vList.push([gAnc, words]);
            }
            else {
                const gAnc = anchor != null ? bandToGlobalNidx.get(`${bIdx}:${anchor}`) : undefined;
                const oKey = `${tag}|${normText}|${gAnc ?? "none"}`;
                if (seenOther.has(oKey))
                    continue;
                seenOther.add(oKey);
                if (gAnc != null)
                    otherSpans.push([tag, ...words, `@${gAnc}`, TEXT_SPAN_CLOSE]);
                else
                    otherSpans.push([tag, ...words, TEXT_SPAN_CLOSE]);
            }
        }
    }
    const outTokens = [...parsed[0].wrappers];
    for (const blk of stitchedHeaders)
        outTokens.push(...blk);
    outTokens.push(...zippedBody);
    for (const sp of tempoRehSpans)
        outTokens.push(...sp);
    const sortedVerses = [...lyrByVerse.keys()].sort((a, b) => Number(a.slice(2)) - Number(b.slice(2)));
    for (const verse of sortedVerses) {
        const entries = (lyrByVerse.get(verse) ?? []).sort((a, b) => a[0] - b[0]);
        outTokens.push("<sys_lyr>", verse);
        for (const [gAnc, words] of entries)
            outTokens.push(...words, `@${gAnc}`);
        outTokens.push(TEXT_SPAN_CLOSE);
    }
    for (const sp of otherSpans)
        outTokens.push(...sp);
    return outTokens.join(" ");
}
// ---------------------------------------------------------------------------
// Mode-B Inter-System Temporal <sys> Stitcher (ca_xy_stats-bounded)
// ---------------------------------------------------------------------------
function computeBandSysYRanges(band, cleanedToks, systems) {
    const explicit = band.sysYRanges ?? band.sys_y_ranges;
    if (explicit && explicit.length === systems.length) {
        return explicit.map((r) => [Number(r[0]), Number(r[1])]);
    }
    const caXy = band.caXyStats ?? band.ca_xy_stats;
    if (!caXy || !systems.length)
        return Array(systems.length).fill(null);
    const pageH = Number(band.pageH ?? band.page_h ?? 0);
    const y1B = Number(band.y1 ?? 0);
    const scaleY = pageH > 0 ? pageH : y1B > 1 ? y1B : 1.0;
    let idx = 0;
    const n = cleanedToks.length;
    if (idx < n && isSchemaToken(cleanedToks[idx]))
        idx += 1;
    if (idx < n && cleanedToks[idx] === SCORE_META_OPEN) {
        const endM = cleanedToks.indexOf(SCORE_META_CLOSE, idx + 1);
        idx = endM >= 0 ? endM + 1 : n;
    }
    const ranges = [];
    let curYs = [];
    for (let pos = idx; pos < n; pos++) {
        if (cleanedToks[pos] === SYS_TOKEN) {
            if (curYs.length) {
                ranges.push([percentile(curYs, 10), percentile(curYs, 90)]);
                curYs = [];
            }
            continue;
        }
        if (pos < caXy.length) {
            let yVal = Number(caXy[pos][1]);
            if (yVal >= 0 && yVal <= 1 && scaleY > 1)
                yVal *= scaleY;
            curYs.push(yVal);
        }
    }
    if (curYs.length)
        ranges.push([percentile(curYs, 10), percentile(curYs, 90)]);
    while (ranges.length < systems.length)
        ranges.push(null);
    return ranges.slice(0, systems.length);
}
function yIntervalOverlaps(a, b, tol = 0.0) {
    if (!a)
        return true;
    return a[1] + tol >= b[0] && b[1] + tol >= a[0];
}
function isBandTokenStreamList(bands) {
    const first = bands[0];
    return typeof first !== "object" || first === null || Array.isArray(first);
}
function isModeBBandObject(b) {
    return typeof b === "object" && b !== null && !Array.isArray(b);
}
export function stitchModeBBands(bands, opts = {}) {
    const minSimilarity = opts.minSimilarity ?? 0.65;
    if (!bands || !bands.length)
        return "";
    if (isBandTokenStreamList(bands)) {
        const res = stitchBandBekernStreams(bands, { minSimilarity });
        return typeof res === "string" ? res : res.join(" ");
    }
    let preservedHeader = [];
    const accumSystems = [];
    const accumYRanges = [];
    let prevBandY1 = null;
    let sawFirst = false;
    for (const b of bands) {
        if (!isModeBBandObject(b))
            continue;
        const cleaned = cleanBandTokens(b.tokens ?? b.bekern ?? []);
        if (!cleaned.length)
            continue;
        const { header, systems } = extractHeaderAndSystems(cleaned);
        if (!sawFirst) {
            preservedHeader = header;
            sawFirst = true;
        }
        if (!systems.length)
            continue;
        const sysYs = computeBandSysYRanges(b, cleaned, systems);
        const currY0 = Number(b.y0 ?? 0);
        const currY1 = Number(b.y1 ?? 0);
        if (!accumSystems.length) {
            accumSystems.push(...systems);
            accumYRanges.push(...sysYs);
            prevBandY1 = currY1;
            continue;
        }
        let k = 0;
        const hasGeom = prevBandY1 != null && currY1 > currY0;
        if (hasGeom && prevBandY1 !== null) {
            const ovWin = [currY0, prevBandY1];
            const hasYStats = accumYRanges.some((yr) => yr != null) && sysYs.some((yr) => yr != null);
            if (hasYStats) {
                const nPrevInOv = accumYRanges.filter((yr) => yr != null && yIntervalOverlaps(yr, ovWin)).length;
                const nCurrInOv = sysYs.filter((yr) => yr != null && yIntervalOverlaps(yr, ovWin)).length;
                const kGeom = Math.min(nPrevInOv, nCurrInOv);
                if (kGeom === 0) {
                    k = 0;
                }
                else {
                    const kLo = Math.max(0, kGeom - 1);
                    const kHi = Math.min(kGeom + 1, accumSystems.length, systems.length);
                    for (let candK = kHi; candK >= Math.max(1, kLo); candK--) {
                        let ok = true;
                        const sims = [];
                        for (let j = 0; j < candK; j++) {
                            const ya = accumYRanges[accumYRanges.length - candK + j];
                            const yb = sysYs[j];
                            if (ya && yb && !yIntervalOverlaps(ya, yb, Math.max(20.0, 0.1 * (ovWin[1] - ovWin[0])))) {
                                ok = false;
                                break;
                            }
                            sims.push(systemSimilarity(accumSystems[accumSystems.length - candK + j], systems[j]));
                        }
                        const meanSim = sims.length ? sims.reduce((a, v) => a + v, 0) / sims.length : 0;
                        if (ok && sims.length && meanSim >= minSimilarity && Math.min(...sims) >= minSimilarity * 0.75) {
                            k = candK;
                            break;
                        }
                    }
                }
            }
            else {
                k = findSystemOverlap(accumSystems, systems, minSimilarity, 4);
            }
        }
        else {
            k = findSystemOverlap(accumSystems, systems, minSimilarity, 4);
        }
        if (k <= 0) {
            accumSystems.push(...systems);
            accumYRanges.push(...sysYs);
        }
        else if (k === 1) {
            if (systems[0].length > accumSystems[accumSystems.length - 1].length) {
                accumSystems[accumSystems.length - 1] = systems[0];
                accumYRanges[accumYRanges.length - 1] = sysYs[0];
            }
            accumSystems.push(...systems.slice(1));
            accumYRanges.push(...sysYs.slice(1));
        }
        else {
            const keepFromPrev = Math.floor(k / 2);
            const dropFromPrev = k - keepFromPrev;
            if (dropFromPrev > 0) {
                accumSystems.splice(accumSystems.length - dropFromPrev, dropFromPrev);
                accumYRanges.splice(accumYRanges.length - dropFromPrev, dropFromPrev);
            }
            accumSystems.push(...systems.slice(keepFromPrev));
            accumYRanges.push(...sysYs.slice(keepFromPrev));
        }
        prevBandY1 = currY1;
    }
    if (!preservedHeader.length && !accumSystems.length)
        return "";
    const out = [...preservedHeader];
    for (let i = 0; i < accumSystems.length; i++) {
        if (i > 0)
            out.push(SYS_TOKEN);
        out.push(...accumSystems[i]);
    }
    return out.join(" ");
}
