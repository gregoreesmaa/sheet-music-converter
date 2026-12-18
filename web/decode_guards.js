/**
 * Pure zero-dependency PyTorch-parity OMR Decode Guards & Lightweight
 * Vertical Staff-Line Dewarp (`web/decode_guards.js`).
 *
 * Ports the active inference guards from `tmp-train/mvd/decode_flags.py` and
 * the curved staff-line vertical dewarper from `tmp-train/mvd/preprocess_dewarp.py`
 * into pure ESM that works identically in Browser Web Workers and Node.js:
 *
 *  1. `shouldSuppressEarlyEos(emittedSystems, expectedSysCount, opts)`
 *  2. `shouldEnterTextMode(textGateProb, thresh = 0.75)`
 *  3. `verticalStaffDewarpGrayscale(grayUint8, width, height, opts)`
 *  4. Helpers: `isBarlineToken`, `filterAllRestSystems`
 */
const REST_BAR = 'bar-rest';
const NON_CLOSING_BAR_TOKENS = new Set(['bar-rest', 'bar-repeat-left']);
const REST_TOKENS = new Set([REST_BAR, 'rest']);
const PITCH_STEPS = new Set(['C', 'D', 'E', 'F', 'G', 'A', 'B']);
const TEXT_SPAN_OPEN_SET = new Set([
    '<sys_lyr>', '<harm>', '<tempo>', '<dir>', '<reh>', '<fb>', '<part_name>',
]);
const TEXT_SPAN_CLOSE = '</text_span>';
const COSMETIC_SYS_EXACT = new Set([
    'accent', 'staccato', 'tenuto', 'fermata', 'trill', 'mordent', 'turn',
    'arpeggio', 'breath', 'caesura', 'marcato', 'staccatissimo',
    'slur-start', 'slur-end', 'tie-start', 'tie-end',
]);
function isCosmeticSysToken(tok) {
    if (!tok)
        return false;
    if (COSMETIC_SYS_EXACT.has(tok))
        return true;
    return (tok.startsWith('dyn-') ||
        tok.startsWith('slur-') ||
        tok.startsWith('hairpin-') ||
        tok.startsWith('ped-') ||
        tok.startsWith('oct-') ||
        tok.startsWith('orn-'));
}
function isHeaderPrefixToken(tok) {
    return (tok === '<schema:full>' ||
        tok.startsWith('<schema:') ||
        tok === '<part>' ||
        tok === '<staff-def>' ||
        tok.startsWith('clef-') ||
        tok.startsWith('key') ||
        tok.startsWith('time-'));
}
function systemCanonicalBody(sysToks) {
    const n = sysToks.length;
    let start = 0;
    let foundVoice = false;
    for (let i = 0; i < n; i++) {
        if (sysToks[i].startsWith('voice-')) {
            start = i;
            foundVoice = true;
            break;
        }
    }
    if (!foundVoice) {
        while (start < n && isHeaderPrefixToken(sysToks[start])) {
            start++;
        }
    }
    const body = [];
    let inSpan = false;
    for (let i = start; i < n; i++) {
        const t = sysToks[i];
        if (TEXT_SPAN_OPEN_SET.has(t)) {
            inSpan = true;
            continue;
        }
        if (inSpan) {
            if (t === TEXT_SPAN_CLOSE)
                inSpan = false;
            continue;
        }
        if (!isCosmeticSysToken(t)) {
            body.push(t);
        }
    }
    return body;
}
/**
 * Sequence similarity ratio `2 * LCS(a, b) / (|a| + |b|)` in `[0, 1]`.
 * Uses O(min(|a|, |b|)) scratch memory.
 */
function sequenceSimilarityRatio(a, b) {
    const la = a.length;
    const lb = b.length;
    if (la === 0 && lb === 0)
        return 1.0;
    if (la === 0 || lb === 0)
        return 0.0;
    if (la === lb) {
        let eq = true;
        for (let i = 0; i < la; i++) {
            if (a[i] !== b[i]) {
                eq = false;
                break;
            }
        }
        if (eq)
            return 1.0;
    }
    // Ensure `short` is the shorter array for O(min(la, lb)) memory.
    const shortArr = la <= lb ? a : b;
    const longArr = la <= lb ? b : a;
    const m = shortArr.length;
    const n = longArr.length;
    let prev = new Uint16Array(m + 1);
    let curr = new Uint16Array(m + 1);
    for (let i = 1; i <= n; i++) {
        const li = longArr[i - 1];
        for (let j = 1; j <= m; j++) {
            if (li === shortArr[j - 1]) {
                curr[j] = prev[j - 1] + 1;
            }
            else {
                const up = prev[j];
                const left = curr[j - 1];
                curr[j] = up >= left ? up : left;
            }
        }
        const tmp = prev;
        prev = curr;
        curr = tmp;
        curr.fill(0);
    }
    return (2.0 * prev[m]) / (la + lb);
}
function lastNonTextSpanToken(chunk) {
    let lastTok = null;
    let inSpan = false;
    for (let i = 0; i < chunk.length; i++) {
        const t = chunk[i];
        if (TEXT_SPAN_OPEN_SET.has(t)) {
            inSpan = true;
            continue;
        }
        if (inSpan) {
            if (t === TEXT_SPAN_CLOSE)
                inSpan = false;
            continue;
        }
        lastTok = t;
    }
    return lastTok;
}
function extractLeadingScorePrefix(chunk) {
    if (!chunk || chunk.length === 0)
        return { prefix: [], prefixLen: 0 };
    let idx = 0;
    if (idx < chunk.length && typeof chunk[idx] === 'string' && chunk[idx].startsWith('<schema:')) {
        idx += 1;
    }
    if (idx < chunk.length && chunk[idx] === '<score_meta>') {
        const endMeta = chunk.indexOf('</score_meta>', idx + 1);
        if (endMeta >= 0) {
            idx = endMeta + 1;
        }
    }
    return { prefix: chunk.slice(0, idx), prefixLen: idx };
}
function prependScorePrefixIfMissing(targetChunk, prefix, targetEnts = null, prefixEnts = null) {
    if (!prefix || prefix.length === 0) {
        return { toks: targetChunk, ents: targetEnts };
    }
    const { prefix: targetPrefix } = extractLeadingScorePrefix(targetChunk);
    const toPrepend = [];
    const toPrependEnts = targetEnts ? [] : null;
    let i = 0;
    if (i < prefix.length && prefix[i].startsWith('<schema:')) {
        const hasSchema = targetPrefix.length > 0 && targetPrefix[0].startsWith('<schema:');
        if (!hasSchema) {
            toPrepend.push(prefix[i]);
            if (toPrependEnts)
                toPrependEnts.push(prefixEnts ? (prefixEnts[i] ?? 0) : 0);
        }
        i += 1;
    }
    if (i < prefix.length && prefix[i] === '<score_meta>') {
        const hasMeta = targetPrefix.includes('<score_meta>');
        if (!hasMeta) {
            for (let j = i; j < prefix.length; j++) {
                toPrepend.push(prefix[j]);
                if (toPrependEnts)
                    toPrependEnts.push(prefixEnts ? (prefixEnts[j] ?? 0) : 0);
            }
        }
    }
    if (toPrepend.length === 0) {
        return { toks: targetChunk, ents: targetEnts };
    }
    return {
        toks: [...toPrepend, ...targetChunk],
        ents: targetEnts && toPrependEnts ? [...toPrependEnts, ...targetEnts] : null,
    };
}
/**
 * Truncate verbatim/near-verbatim (`>= simThreshold`) OR prefix/containment
 * (`>= prefixSimThreshold`) trailing `<sys>` repetitions.
 *
 * Parity port of `truncate_duplicate_trailing_systems()` from `eval_uni_suite31.py` (`833cf55`):
 *  1. Near-exact trailing repeat -> drop trailing system.
 *  2. Truncated trailing repeat (`lastBody.length <= prevBody.length`) -> drop trailing system.
 *  3. Longer/more-complete trailing repeat (`lastBody.length > prevBody.length`) -> keep longer
 *     trailing system and drop shorter earlier copy (preserving leading `<schema:*>` and
 *     `<score_meta>...</score_meta>` if chunk 0 is dropped).
 */
// TEMPORARY-BAND-AID(root-cause: pre-iter35 poisoned multirest GT + unweighted EOS CE, sunset: iter35)
export function truncateDuplicateTrailingSystems(tokens, { simThreshold = 0.90, prefixSimThreshold = 0.80, entropies = null, expectedSysCount = null, sysYCentroids = null, minSysYGap = 0.06, } = {}) {
    const ents = Array.isArray(entropies) ? entropies : null;
    const trackEnts = ents !== null;
    if (!tokens || tokens.length === 0) {
        return trackEnts ? { tokens: [], droppedSystems: 0, entropies: [] } : { tokens: [], droppedSystems: 0 };
    }
    const chunks = [];
    let cur = [];
    let curEnts = trackEnts ? [] : null;
    let pendingSepEnt = 0;
    for (let i = 0; i < tokens.length; i++) {
        const t = tokens[i];
        const h = ents ? (i < ents.length ? ents[i] : 0) : 0;
        if (t === '<sys>') {
            if (cur.length > 0) {
                chunks.push({ toks: cur, ents: curEnts, sepEnt: pendingSepEnt });
                cur = [];
                curEnts = trackEnts ? [] : null;
            }
            pendingSepEnt = h;
        }
        else {
            cur.push(t);
            if (curEnts)
                curEnts.push(h);
        }
    }
    if (cur.length > 0)
        chunks.push({ toks: cur, ents: curEnts, sepEnt: pendingSepEnt });
    if (chunks.length < 2) {
        if (ents) {
            const outEnts = tokens.map((_, idx) => (idx < ents.length ? ents[idx] : 0));
            return { tokens: Array.from(tokens), droppedSystems: 0, entropies: outEnts };
        }
        return { tokens: Array.from(tokens), droppedSystems: 0 };
    }
    let dropped = 0;
    const yCentroids = Array.isArray(sysYCentroids) ? [...sysYCentroids] : null;
    while (chunks.length >= 2) {
        // Guard on expectedSysCount: never drop below predicted system count (prevents strophic deletion)
        if (typeof expectedSysCount === 'number' &&
            Number.isFinite(expectedSysCount) &&
            expectedSysCount >= 1.5 &&
            chunks.length <= Math.round(expectedSysCount)) {
            break;
        }
        const prev = chunks[chunks.length - 2].toks;
        const last = chunks[chunks.length - 1].toks;
        if (!prev || prev.length === 0 || !isBarlineToken(lastNonTextSpanToken(prev))) {
            break;
        }
        const lastBody = systemCanonicalBody(last);
        if (lastBody.length < 8)
            break;
        let hasPitch = false;
        for (let i = 0; i < lastBody.length; i++) {
            if (PITCH_STEPS.has(lastBody[i])) {
                hasPitch = true;
                break;
            }
        }
        if (!hasPitch)
            break;
        let action = null;
        for (let idx = chunks.length - 2; idx >= 0; idx--) {
            // Guard on ca_xy_stats vertical separation: distinct systems on the page are NOT duplicate loops
            if (yCentroids &&
                idx < yCentroids.length &&
                chunks.length - 1 < yCentroids.length &&
                Number.isFinite(yCentroids[idx]) &&
                Number.isFinite(yCentroids[chunks.length - 1]) &&
                Math.abs(yCentroids[chunks.length - 1] - yCentroids[idx]) >= minSysYGap) {
                continue;
            }
            const earlier = chunks[idx].toks;
            const prevBody = systemCanonicalBody(earlier);
            if (prevBody.length < 8)
                continue;
            const hi = Math.max(lastBody.length, prevBody.length);
            const lo = Math.min(lastBody.length, prevBody.length);
            // Case 1: full-length near-verbatim match
            if (lo / hi >= simThreshold) {
                if (sequenceSimilarityRatio(prevBody, lastBody) >= simThreshold) {
                    action = { kind: 'drop_last', idx };
                    break;
                }
            }
            // Case 2: last is a truncated trailing repeat of earlier
            if (lastBody.length <= prevBody.length) {
                const prefRatio = sequenceSimilarityRatio(prevBody.slice(0, lastBody.length), lastBody);
                if (prefRatio >= prefixSimThreshold) {
                    action = { kind: 'drop_last', idx };
                    break;
                }
            }
            else {
                // Case 3: last is a MORE-COMPLETE repeat of earlier -> drop shorter earlier copy
                const prefRatio = sequenceSimilarityRatio(lastBody.slice(0, prevBody.length), prevBody);
                if (prefRatio >= prefixSimThreshold) {
                    action = { kind: 'drop_earlier', idx };
                    break;
                }
            }
        }
        if (!action)
            break;
        dropped += 1;
        if (action.kind === 'drop_last') {
            chunks.pop();
            if (yCentroids && yCentroids.length > chunks.length)
                yCentroids.pop();
        }
        else {
            const matchIdx = action.idx;
            let prefix = [];
            let prefixEnts = null;
            if (matchIdx === 0 && chunks[0].toks.length > 0) {
                const ext = extractLeadingScorePrefix(chunks[0].toks);
                prefix = ext.prefix;
                const chunk0Ents = chunks[0].ents;
                if (chunk0Ents && ext.prefixLen > 0) {
                    prefixEnts = chunk0Ents.slice(0, ext.prefixLen);
                }
            }
            chunks.splice(matchIdx, 1);
            if (yCentroids && matchIdx < yCentroids.length)
                yCentroids.splice(matchIdx, 1);
            if (prefix.length > 0 && chunks.length > 0) {
                const merged = prependScorePrefixIfMissing(chunks[0].toks, prefix, chunks[0].ents, prefixEnts);
                chunks[0].toks = merged.toks;
                chunks[0].ents = merged.ents;
            }
        }
    }
    if (dropped === 0) {
        if (ents) {
            const outEnts = tokens.map((_, idx) => (idx < ents.length ? ents[idx] : 0));
            return { tokens: Array.from(tokens), droppedSystems: 0, entropies: outEnts };
        }
        return { tokens: Array.from(tokens), droppedSystems: 0 };
    }
    const out = [];
    const outEnts = trackEnts ? [] : null;
    for (let i = 0; i < chunks.length; i++) {
        if (i > 0) {
            out.push('<sys>');
            if (outEnts)
                outEnts.push(chunks[i].sepEnt);
        }
        const ch = chunks[i].toks;
        const chEnts = chunks[i].ents;
        for (let j = 0; j < ch.length; j++) {
            out.push(ch[j]);
            if (outEnts && chEnts)
                outEnts.push(chEnts[j]);
        }
    }
    return outEnts !== null
        ? { tokens: out, droppedSystems: dropped, entropies: outEnts }
        : { tokens: out, droppedSystems: dropped };
}
/**
 * Return true if `tokStr` is a closing barline token (`bar`, `=`, or `bar-*`
 * excluding `bar-rest` and measure-opening `bar-repeat-left`).
 */
export function isBarlineToken(tokStr) {
    if (!tokStr || typeof tokStr !== 'string')
        return false;
    return tokStr === 'bar' || tokStr === '=' || (tokStr.startsWith('bar-') && !NON_CLOSING_BAR_TOKENS.has(tokStr));
}
/**
 * Decide whether to suppress `<eos>` to prevent premature multi-system truncation.
 *
 * Mirrors `DecodeGuardState.should_suppress_eos()` in `decode_flags.py`:
 *  - Negative controls (`isNegativeControl` or `expectedSysCount < 0.5`) NEVER suppress `<eos>`.
 *  - Uses `targetSys = Math.round(expectedSysCount)` with `effMinGap = 1` whenever
 *    `targetSys >= 2` (so e.g. `scp = 4.94` -> 5 systems suppresses `<eos>` through 4 systems,
 *    and `scp = 1.89` -> 2 systems suppresses `<eos>` at 1 emitted system).
 *  - Optional `nTokens` / `safetyMaxTokens` prevents suppression past the token safety cap.
 */
// TEMPORARY-BAND-AID(root-cause: pre-iter35 poisoned multirest GT + unweighted EOS CE, sunset: iter35)
export function shouldSuppressEarlyEos(emittedSystems, expectedSysCount, { isNegativeControl = false, eosMinSysGap = 2, nTokens = null, safetyMaxTokens = null, } = {}) {
    if (isNegativeControl)
        return false;
    if (typeof nTokens === 'number' && Number.isFinite(nTokens) && nTokens <= 0) {
        return false;
    }
    if (typeof emittedSystems !== 'number' || !Number.isFinite(emittedSystems) || emittedSystems <= 0) {
        return false;
    }
    if (typeof expectedSysCount !== 'number' || !Number.isFinite(expectedSysCount) || expectedSysCount < 0.5) {
        return false;
    }
    const targetSys = Math.round(expectedSysCount);
    if (targetSys < 2)
        return false;
    const emitted = Math.trunc(emittedSystems);
    if (emitted >= targetSys)
        return false;
    const sysGap = targetSys - emitted;
    const minGapCfg = Math.trunc(eosMinSysGap);
    const effMinGap = targetSys >= 2 && minGapCfg > 0 ? Math.min(minGapCfg, 1) : minGapCfg;
    if (sysGap < effMinGap || sysGap <= 0)
        return false;
    if (typeof nTokens === 'number' &&
        typeof safetyMaxTokens === 'number' &&
        Number.isFinite(nTokens) &&
        Number.isFinite(safetyMaxTokens) &&
        nTokens >= safetyMaxTokens) {
        return false;
    }
    return true;
}
/**
 * Decide whether the decoder should enter Layer-3 text mode based on the
 * model's `text_mode_gate` probability.
 */
export function shouldEnterTextMode(textGateProb, thresh = 0.75) {
    if (typeof textGateProb !== 'number' || !Number.isFinite(textGateProb))
        return false;
    return textGateProb >= thresh;
}
function isAllRestExemptToken(t) {
    if (!t || typeof t !== 'string')
        return false;
    if (t === '<multirest>' ||
        t === 'nh-slash' ||
        t === 'unpitched' ||
        t === '<reh>' ||
        t === '<tempo>') {
        return true;
    }
    return (t.startsWith('multirest-') ||
        t.startsWith('mrep-') ||
        t.startsWith('volta-') ||
        t.startsWith('bar-repeat-'));
}
/**
 * Drop pure all-rest hallucinated systems while preserving all real music systems.
 * Preserves leading `<schema:*>` and `<score_meta>...</score_meta>` if system 0 is dropped.
 * Mirrors `filter_all_rest_systems()` in `decode_flags.py`.
 *
 * When `expectedSysCount` is provided (`> 0`), only drops all-rest systems when
 * the decoded system count exceeds `Math.round(expectedSysCount)`, stopping once
 * the remaining system count reaches `Math.round(expectedSysCount)` (scanning
 * from trailing systems backward so legitimate earlier rest systems like `[C]`
 * 8-bar multirests are preserved).
 */
// TEMPORARY-BAND-AID(root-cause: pre-iter35 poisoned multirest GT + unweighted EOS CE, sunset: iter35)
export function filterAllRestSystems(tokens, optsOrExpected = {}) {
    const opts = typeof optsOrExpected === 'number'
        ? { expectedSysCount: optsOrExpected }
        : (optsOrExpected || {});
    const { minRestBars = 2, entropies = null, expectedSysCount = null } = opts;
    const ents = Array.isArray(entropies) ? entropies : null;
    const trackEnts = ents !== null;
    if (!tokens || tokens.length === 0) {
        return trackEnts ? { tokens: [], droppedSystems: 0, entropies: [] } : { tokens: [], droppedSystems: 0 };
    }
    const systems = [];
    let cur = [];
    let curEnts = trackEnts ? [] : null;
    let pendingSepEnt = 0;
    for (let i = 0; i < tokens.length; i++) {
        const h = ents ? (i < ents.length ? ents[i] : 0) : 0;
        if (tokens[i] === '<sys>') {
            systems.push({ toks: cur, ents: curEnts, sepEnt: pendingSepEnt });
            cur = [];
            curEnts = trackEnts ? [] : null;
            pendingSepEnt = h;
        }
        else {
            cur.push(tokens[i]);
            if (curEnts)
                curEnts.push(h);
        }
    }
    systems.push({ toks: cur, ents: curEnts, sepEnt: pendingSepEnt });
    const targetSysCount = typeof expectedSysCount === 'number' &&
        Number.isFinite(expectedSysCount) &&
        expectedSysCount > 0
        ? Math.round(expectedSysCount)
        : null;
    if ((targetSysCount !== null && systems.length <= targetSysCount) ||
        (targetSysCount === null && systems.length <= 1)) {
        if (ents) {
            const outEnts = tokens.map((_, idx) => (idx < ents.length ? ents[idx] : 0));
            return { tokens: Array.from(tokens), droppedSystems: 0, entropies: outEnts };
        }
        return { tokens: Array.from(tokens), droppedSystems: 0 };
    }
    const minRests = Math.trunc(minRestBars);
    const candidates = new Array(systems.length).fill(false);
    for (let s = 0; s < systems.length; s++) {
        const sysToks = systems[s].toks;
        let hasNote = false;
        let nRests = 0;
        for (let i = 0; i < sysToks.length; i++) {
            const t = sysToks[i];
            if (PITCH_STEPS.has(t) || isAllRestExemptToken(t)) {
                hasNote = true;
                break;
            }
            if (REST_TOKENS.has(t))
                nRests++;
        }
        if (sysToks.length > 0 && !hasNote && nRests >= minRests) {
            const lastTok = lastNonTextSpanToken(sysToks);
            if (lastTok !== 'bar-double' && lastTok !== 'bar-final') {
                candidates[s] = true;
            }
        }
    }
    const maxToDrop = targetSysCount !== null
        ? Math.max(0, systems.length - targetSysCount)
        : Math.max(0, systems.length - 1);
    const dropSet = new Set();
    let dropped = 0;
    for (let s = systems.length - 1; s >= 0 && dropped < maxToDrop; s--) {
        if (candidates[s]) {
            dropSet.add(s);
            dropped++;
        }
    }
    if (dropped === 0) {
        if (ents) {
            const outEnts = tokens.map((_, idx) => (idx < ents.length ? ents[idx] : 0));
            return { tokens: Array.from(tokens), droppedSystems: 0, entropies: outEnts };
        }
        return { tokens: Array.from(tokens), droppedSystems: 0 };
    }
    const kept = [];
    let droppedSys0Prefix = [];
    let droppedSys0PrefixEnts = null;
    for (let s = 0; s < systems.length; s++) {
        if (dropSet.has(s)) {
            if (s === 0) {
                const ext = extractLeadingScorePrefix(systems[0].toks);
                droppedSys0Prefix = ext.prefix;
                const sys0Ents = systems[0].ents;
                if (sys0Ents && ext.prefixLen > 0) {
                    droppedSys0PrefixEnts = sys0Ents.slice(0, ext.prefixLen);
                }
            }
        }
        else {
            kept.push(systems[s]);
        }
    }
    if (droppedSys0Prefix.length > 0 && kept.length > 0) {
        const merged = prependScorePrefixIfMissing(kept[0].toks, droppedSys0Prefix, kept[0].ents, droppedSys0PrefixEnts);
        kept[0].toks = merged.toks;
        kept[0].ents = merged.ents;
    }
    const out = [];
    const outEnts = trackEnts ? [] : null;
    for (let i = 0; i < kept.length; i++) {
        if (i > 0) {
            out.push('<sys>');
            if (outEnts)
                outEnts.push(kept[i].sepEnt);
        }
        const sysToks = kept[i].toks;
        const sysEnts = kept[i].ents;
        for (let j = 0; j < sysToks.length; j++) {
            out.push(sysToks[j]);
            if (outEnts && sysEnts)
                outEnts.push(sysEnts[j]);
        }
    }
    return outEnts !== null
        ? { tokens: out, droppedSystems: dropped, entropies: outEnts }
        : { tokens: out, droppedSystems: dropped };
}
// ---------------------------------------------------------------------------
// Lightweight Striped Vertical Staff-Line Dewarp (`oemer_staffline_vertical_dewarp` parity)
// ---------------------------------------------------------------------------
/**
 * O(1)-per-pixel van Herk / Gil-Werman 1D sliding-window min or max along a row.
 */
export function morph1DHorizontal(src, srcOff, len, kLen, isMax, dst, dstOff, prefix, suffix) {
    const half = kLen >> 1;
    const lastBlock = ((len - 1) / kLen) | 0;
    if (isMax) {
        for (let i = 0; i < len; i++) {
            const v = src[srcOff + i];
            if (i % kLen === 0) {
                prefix[i] = v;
            }
            else {
                const prev = prefix[i - 1];
                prefix[i] = v > prev ? v : prev;
            }
        }
        for (let i = len - 1; i >= 0; i--) {
            const v = src[srcOff + i];
            if (i === len - 1 || (i + 1) % kLen === 0) {
                suffix[i] = v;
            }
            else {
                const next = suffix[i + 1];
                suffix[i] = v > next ? v : next;
            }
        }
        for (let i = 0; i < len; i++) {
            const l = i - half;
            const r = i + half;
            if (l <= 0) {
                dst[dstOff + i] = prefix[r < len ? r : len - 1];
            }
            else if (r >= len) {
                if (((l / kLen) | 0) === lastBlock) {
                    dst[dstOff + i] = suffix[l];
                }
                else {
                    const a = suffix[l];
                    const b = prefix[len - 1];
                    dst[dstOff + i] = a > b ? a : b;
                }
            }
            else {
                const a = suffix[l];
                const b = prefix[r];
                dst[dstOff + i] = a > b ? a : b;
            }
        }
    }
    else {
        for (let i = 0; i < len; i++) {
            const v = src[srcOff + i];
            if (i % kLen === 0) {
                prefix[i] = v;
            }
            else {
                const prev = prefix[i - 1];
                prefix[i] = v < prev ? v : prev;
            }
        }
        for (let i = len - 1; i >= 0; i--) {
            const v = src[srcOff + i];
            if (i === len - 1 || (i + 1) % kLen === 0) {
                suffix[i] = v;
            }
            else {
                const next = suffix[i + 1];
                suffix[i] = v < next ? v : next;
            }
        }
        for (let i = 0; i < len; i++) {
            const l = i - half;
            const r = i + half;
            if (l <= 0) {
                dst[dstOff + i] = prefix[r < len ? r : len - 1];
            }
            else if (r >= len) {
                if (((l / kLen) | 0) === lastBlock) {
                    dst[dstOff + i] = suffix[l];
                }
                else {
                    const a = suffix[l];
                    const b = prefix[len - 1];
                    dst[dstOff + i] = a < b ? a : b;
                }
            }
            else {
                const a = suffix[l];
                const b = prefix[r];
                dst[dstOff + i] = a < b ? a : b;
            }
        }
    }
}
/**
 * 1D Gaussian filter with nearest-border replication (`scipy.ndimage.gaussian_filter1d(..., mode='nearest')`).
 */
function gaussianFilter1DNearest(arr, sigma) {
    const n = arr.length;
    const radius = Math.max(1, Math.ceil(3.0 * sigma));
    const kSize = radius * 2 + 1;
    const kernel = new Float32Array(kSize);
    const inv2s2 = 1.0 / (2.0 * sigma * sigma);
    let kSum = 0;
    for (let i = -radius; i <= radius; i++) {
        const w = Math.exp(-(i * i) * inv2s2);
        kernel[i + radius] = w;
        kSum += w;
    }
    for (let i = 0; i < kSize; i++)
        kernel[i] /= kSum;
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
        let acc = 0;
        for (let j = -radius; j <= radius; j++) {
            let idx = i + j;
            if (idx < 0)
                idx = 0;
            else if (idx >= n)
                idx = n - 1;
            acc += arr[idx] * kernel[j + radius];
        }
        out[i] = acc;
    }
    return out;
}
/**
 * Compute median of a Float32Array.
 */
function medianOf(arr) {
    const sorted = Float32Array.from(arr).sort();
    const n = sorted.length;
    const mid = n >> 1;
    return n % 2 === 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
}
/**
 * Lightweight striped horizontal-projection cross-correlation vertical staff-line dewarp.
 *
 * Mirrors `oemer_staffline_vertical_dewarp` in `tmp-train/mvd/preprocess_dewarp.py`:
 *  - Downsamples to a fast proxy (`<= proxyMaxDim`, default `384` px) so total runtime
 *    stays `< 15 ms` even on 1536×1536 pages in pure JS.
 *  - Masks exterior edge-connected dark desk/scanner borders before inverting.
 *  - Extracts horizontal staff-line ridges via O(1)/px van Herk 1D morphological opening.
 *  - Tracks sequential vertical shifts across `nStripes` (default 24) column bands outward
 *    from the page center via 1D cross-correlation with parabolic subpixel refinement.
 *  - Removes median offset, Gaussian-smooths (`sigma = 1.8`), clamps to `±maxShiftFrac * height`,
 *    and auto-skips flat pages (`peakToPeakPx < autoSkipPx`) or extreme curvature (`> maxDyGuardPx`)
 *    returning `grayUint8` untouched (bit-identical zero drift).
 */
export function verticalStaffDewarpGrayscale(grayUint8, width, height, { maxShiftFrac = 0.03, autoSkipPx = 1.5, proxyMaxDim = 384, maxDyGuardPx = 40.0, maxDyGuardFrac = 0.04, nStripes = 24, } = {}) {
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const w = width | 0;
    const h = height | 0;
    const zeroCol = new Float32Array(Math.max(0, w));
    if (!grayUint8 || w < 128 || h < 128 || grayUint8.length < w * h) {
        const ms = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
        return {
            data: grayUint8,
            width: w,
            height: h,
            skipped: true,
            peakToPeakPx: 0,
            maxDyPx: 0,
            guardTriggered: false,
            dewarpMs: Math.round(ms * 100) / 100,
            colDy: zeroCol,
        };
    }
    // 1. Fast proxy downsample (bilinear/point-sampled onto <= proxyMaxDim).
    const maxSide = w > h ? w : h;
    let pw = w;
    let ph = h;
    let xScaleBack = 1.0;
    let yScaleBack = 1.0;
    const proxySize = (() => {
        if (proxyMaxDim > 0 && maxSide > proxyMaxDim) {
            const scale = proxyMaxDim / maxSide;
            pw = Math.max(64, Math.round(w * scale));
            ph = Math.max(64, Math.round(h * scale));
            xScaleBack = w / pw;
            yScaleBack = h / ph;
        }
        return pw * ph;
    })();
    const gray = new Float32Array(proxySize);
    if (pw === w && ph === h) {
        for (let i = 0; i < proxySize; i++)
            gray[i] = grayUint8[i];
    }
    else {
        // Fast 2-tap vertical/horizontal bilinear downsample.
        const xSrc = new Int32Array(pw);
        for (let x = 0; x < pw; x++) {
            let sx = Math.floor((x + 0.5) * xScaleBack);
            if (sx >= w)
                sx = w - 1;
            xSrc[x] = sx;
        }
        for (let y = 0; y < ph; y++) {
            let sy = Math.floor((y + 0.5) * yScaleBack);
            if (sy >= h)
                sy = h - 1;
            const srcRow = sy * w;
            const dstRow = y * pw;
            for (let x = 0; x < pw; x++) {
                gray[dstRow + x] = grayUint8[srcRow + xSrc[x]];
            }
        }
    }
    // 2. Edge-connected dark-border mask (4-edge inward scan stopping at luma >= 0.35).
    const darkThr = 0.30 * 255.0;
    const lumaStop = 0.35 * 255.0;
    const border = new Uint8Array(proxySize);
    for (let y = 0; y < ph; y++) {
        const row = y * pw;
        for (let x = 0; x < pw; x++) {
            const v = gray[row + x];
            if (v >= lumaStop)
                break;
            if (v < darkThr)
                border[row + x] = 1;
        }
        for (let x = pw - 1; x >= 0; x--) {
            const v = gray[row + x];
            if (v >= lumaStop)
                break;
            if (v < darkThr)
                border[row + x] = 1;
        }
    }
    for (let x = 0; x < pw; x++) {
        for (let y = 0; y < ph; y++) {
            const idx = y * pw + x;
            const v = gray[idx];
            if (v >= lumaStop)
                break;
            if (v < darkThr)
                border[idx] = 1;
        }
        for (let y = ph - 1; y >= 0; y--) {
            const idx = y * pw + x;
            const v = gray[idx];
            if (v >= lumaStop)
                break;
            if (v < darkThr)
                border[idx] = 1;
        }
    }
    // Invert paper interior in-place so dark ink is positive; exterior dark borders become 0.
    const inv = gray;
    for (let i = 0; i < proxySize; i++) {
        inv[i] = border[i] ? 0.0 : 255.0 - gray[i];
    }
    // 3. Horizontal morphological opening (erosion -> dilation) to isolate staff-line ridges.
    // Reuses `inv` buffer for final `ridge` output to minimize allocations.
    let kLen = Math.max(9, Math.round(pw * 0.025));
    if ((kLen & 1) === 0)
        kLen += 1;
    const eroded = new Float32Array(pw);
    const ridge = inv;
    const prefix = new Float32Array(pw);
    const suffix = new Float32Array(pw);
    for (let y = 0; y < ph; y++) {
        const off = y * pw;
        morph1DHorizontal(inv, off, pw, kLen, false, eroded, 0, prefix, suffix);
        morph1DHorizontal(eroded, 0, pw, kLen, true, ridge, off, prefix, suffix);
    }
    // 4. 24-stripe zero-mean unit-norm vertical profiles.
    const nS = Math.max(4, nStripes | 0);
    const xs = new Int32Array(nS + 1);
    for (let i = 0; i <= nS; i++)
        xs[i] = Math.floor((i * pw) / nS);
    const centersP = new Float32Array(nS);
    const profiles = new Array(nS);
    const profValid = new Uint8Array(nS);
    for (let i = 0; i < nS; i++) {
        const x0 = xs[i];
        const x1 = xs[i + 1];
        centersP[i] = 0.5 * (x0 + x1);
        const prof = new Float32Array(ph);
        const span = x1 - x0;
        if (span > 0) {
            const invSpan = 1.0 / span;
            let mean = 0;
            for (let y = 0; y < ph; y++) {
                const row = y * pw;
                let sum = 0;
                for (let x = x0; x < x1; x++)
                    sum += ridge[row + x];
                const v = sum * invSpan;
                prof[y] = v;
                mean += v;
            }
            mean /= ph;
            let norm2 = 0;
            for (let y = 0; y < ph; y++) {
                const d = prof[y] - mean;
                prof[y] = d;
                norm2 += d * d;
            }
            const norm = Math.sqrt(norm2);
            if (norm > 1e-4) {
                const invNorm = 1.0 / norm;
                for (let y = 0; y < ph; y++)
                    prof[y] *= invNorm;
                profValid[i] = 1;
            }
        }
        profiles[i] = prof;
    }
    // 5. Track sequential vertical shifts outward from center stripe via 1D cross-correlation.
    const maxStep = Math.max(4, Math.round(ph * 0.008));
    const corrBuf = new Float32Array(2 * maxStep + 1);
    function bestShift(idxRef, idxCur) {
        if (!profValid[idxRef] || !profValid[idxCur])
            return 0.0;
        const ref = profiles[idxRef];
        const cur = profiles[idxCur];
        let bestS = 0;
        let bestV = -1.0;
        for (let s = -maxStep; s <= maxStep; s++) {
            let dot = 0.0;
            if (s >= 0) {
                const lim = ph - s;
                for (let y = 0; y < lim; y++)
                    dot += ref[y] * cur[y + s];
            }
            else {
                const off = -s;
                const lim = ph - off;
                for (let y = 0; y < lim; y++)
                    dot += ref[y + off] * cur[y];
            }
            corrBuf[s + maxStep] = dot;
            if (dot > bestV) {
                bestV = dot;
                bestS = s;
            }
        }
        if (bestV <= 0.15)
            return 0.0;
        // Parabolic subpixel refinement when peak is strictly interior.
        if (bestS > -maxStep && bestS < maxStep) {
            const vPrev = corrBuf[bestS - 1 + maxStep];
            const vNext = corrBuf[bestS + 1 + maxStep];
            const denom = 2.0 * (vPrev - 2.0 * bestV + vNext);
            if (Math.abs(denom) > 1e-6) {
                const sub = (vPrev - vNext) / denom;
                if (sub > -0.5 && sub < 0.5)
                    return bestS + sub;
            }
        }
        return bestS;
    }
    const shifts = new Float32Array(nS);
    const mid = nS >> 1;
    for (let i = mid + 1; i < nS; i++) {
        shifts[i] = shifts[i - 1] + bestShift(i - 1, i);
    }
    for (let i = mid - 1; i >= 0; i--) {
        shifts[i] = shifts[i + 1] + bestShift(i + 1, i);
    }
    // 6. Remove median offset, smooth (sigma=1.8), scale to original px, clamp to ±maxShiftFrac*h.
    const med = medianOf(shifts);
    for (let i = 0; i < nS; i++)
        shifts[i] -= med;
    const smooth = gaussianFilter1DNearest(shifts, 1.8);
    const maxDyClamp = h * maxShiftFrac;
    const shiftsOrig = new Float32Array(nS);
    const centersOrig = new Float32Array(nS);
    for (let i = 0; i < nS; i++) {
        let v = smooth[i] * yScaleBack;
        if (v > maxDyClamp)
            v = maxDyClamp;
        else if (v < -maxDyClamp)
            v = -maxDyClamp;
        shiftsOrig[i] = v;
        centersOrig[i] = centersP[i] * xScaleBack;
    }
    // Linear interpolation onto full width x = 0..w-1.
    const colDy = new Float32Array(w);
    let seg = 0;
    let minDy = Infinity;
    let maxDy = -Infinity;
    let maxAbsDy = 0;
    for (let x = 0; x < w; x++) {
        let dy;
        if (x <= centersOrig[0]) {
            dy = shiftsOrig[0];
        }
        else if (x >= centersOrig[nS - 1]) {
            dy = shiftsOrig[nS - 1];
        }
        else {
            while (seg < nS - 2 && centersOrig[seg + 1] < x)
                seg++;
            const x0 = centersOrig[seg];
            const x1 = centersOrig[seg + 1];
            const t = x1 > x0 ? (x - x0) / (x1 - x0) : 0.0;
            dy = shiftsOrig[seg] + t * (shiftsOrig[seg + 1] - shiftsOrig[seg]);
        }
        colDy[x] = dy;
        if (dy < minDy)
            minDy = dy;
        if (dy > maxDy)
            maxDy = dy;
        const absDy = Math.abs(dy);
        if (absDy > maxAbsDy)
            maxAbsDy = absDy;
    }
    const peakToPeakPx = maxDy - minDy;
    let effGuardPx = null;
    if (maxDyGuardPx !== null && maxDyGuardPx > 0) {
        effGuardPx = maxDyGuardPx <= 40.0 ? Math.min(maxDyGuardPx, maxDyGuardFrac * h) : maxDyGuardPx;
    }
    if (peakToPeakPx < autoSkipPx) {
        const ms = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
        return {
            data: grayUint8,
            width: w,
            height: h,
            skipped: true,
            peakToPeakPx: Math.round(peakToPeakPx * 100) / 100,
            maxDyPx: Math.round(maxAbsDy * 100) / 100,
            guardTriggered: false,
            dewarpMs: Math.round(ms * 100) / 100,
            colDy,
        };
    }
    if (effGuardPx !== null && peakToPeakPx > effGuardPx) {
        const ms = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
        return {
            data: grayUint8,
            width: w,
            height: h,
            skipped: true,
            peakToPeakPx: Math.round(peakToPeakPx * 100) / 100,
            maxDyPx: Math.round(maxAbsDy * 100) / 100,
            guardTriggered: true,
            dewarpMs: Math.round(ms * 100) / 100,
            colDy,
        };
    }
    // 7. Fast vertical linear remap with replicate border fill (8-bit fixed-point weights).
    const out = new Uint8Array(w * h);
    const dyFloor = new Int32Array(w);
    const dyColBase = new Int32Array(w);
    const dyW1 = new Uint16Array(w);
    let maxAbsFloor = 0;
    for (let x = 0; x < w; x++) {
        const dy = colDy[x];
        const fl = Math.floor(dy);
        const w1 = Math.round((dy - fl) * 256);
        dyFloor[x] = fl;
        dyColBase[x] = fl * w + x;
        dyW1[x] = w1;
        const af = fl < 0 ? -fl : fl;
        if (af > maxAbsFloor)
            maxAbsFloor = af;
    }
    const hMinus1 = h - 1;
    const safeY0 = Math.min(h, maxAbsFloor);
    const safeY1 = Math.max(safeY0, hMinus1 - maxAbsFloor);
    // Top border band (clamped)
    for (let y = 0; y < safeY0; y++) {
        const dstRow = y * w;
        for (let x = 0; x < w; x++) {
            const y0 = y + dyFloor[x];
            if (y0 < 0) {
                out[dstRow + x] = grayUint8[x];
            }
            else if (y0 >= hMinus1) {
                out[dstRow + x] = grayUint8[hMinus1 * w + x];
            }
            else {
                const idx = y0 * w + x;
                const p0 = grayUint8[idx];
                out[dstRow + x] = ((p0 << 8) + (grayUint8[idx + w] - p0) * dyW1[x] + 128) >> 8;
            }
        }
    }
    // Branch-free, multiply-free interior (~97% of rows)
    for (let y = safeY0; y < safeY1; y++) {
        const dstRow = y * w;
        for (let x = 0; x < w; x++) {
            const idx = dstRow + dyColBase[x];
            const p0 = grayUint8[idx];
            out[dstRow + x] = ((p0 << 8) + (grayUint8[idx + w] - p0) * dyW1[x] + 128) >> 8;
        }
    }
    // Bottom border band (clamped)
    for (let y = safeY1; y < h; y++) {
        const dstRow = y * w;
        for (let x = 0; x < w; x++) {
            const y0 = y + dyFloor[x];
            if (y0 < 0) {
                out[dstRow + x] = grayUint8[x];
            }
            else if (y0 >= hMinus1) {
                out[dstRow + x] = grayUint8[hMinus1 * w + x];
            }
            else {
                const idx = y0 * w + x;
                const p0 = grayUint8[idx];
                out[dstRow + x] = ((p0 << 8) + (grayUint8[idx + w] - p0) * dyW1[x] + 128) >> 8;
            }
        }
    }
    const ms = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
    return {
        data: out,
        width: w,
        height: h,
        skipped: false,
        peakToPeakPx: Math.round(peakToPeakPx * 100) / 100,
        maxDyPx: Math.round(maxAbsDy * 100) / 100,
        guardTriggered: false,
        dewarpMs: Math.round(ms * 100) / 100,
        colDy,
    };
}
const _SYS_LYR_STRUCT_VERSE_RE = /^v=?\d+$/;
const _SYS_LYR_STRUCT_ONSET_RE = /^@\d+$/;
const _SYS_LYR_STRUCT_LITERALS = new Set(['lyr-beg', 'lyr-mid', 'lyr-end', 'lyr-ext']);
/**
 * Token-stream defense-in-depth for Lyrics-Free OMR (`Always-OCR`).
 * Strips any non-structural tokens inside `<sys_lyr> ... </text_span>` spans,
 * preserving only verse markers (`v=N`/`vN`), onset anchors (`@N`), and
 * syllable-boundary tokens (`lyr-beg`, `lyr-mid`, `lyr-end`, `lyr-ext`).
 * Non-`<sys_lyr>` spans (`<harm>`, `<tempo>`, `<dir>`, `<reh>`, `<part_name>`, `<fb>`)
 * and all music tokens are preserved untouched.
 */
export function stripSysLyrTextTokens(tokens) {
    if (!tokens || tokens.length === 0)
        return [];
    const out = [];
    let inSysLyr = false;
    for (let i = 0; i < tokens.length; i++) {
        const tok = tokens[i];
        if (tok === '<sys_lyr>' || tok.startsWith('<sys_lyr:')) {
            inSysLyr = true;
            out.push(tok);
            continue;
        }
        if (inSysLyr) {
            if (tok === TEXT_SPAN_CLOSE || tok === '<sys>' || tok === '<page>') {
                inSysLyr = false;
                out.push(tok);
            }
            else if (_SYS_LYR_STRUCT_LITERALS.has(tok) ||
                _SYS_LYR_STRUCT_VERSE_RE.test(tok) ||
                _SYS_LYR_STRUCT_ONSET_RE.test(tok)) {
                out.push(tok);
            }
            continue;
        }
        out.push(tok);
    }
    return out;
}
