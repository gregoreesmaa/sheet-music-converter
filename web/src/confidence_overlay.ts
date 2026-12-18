/**
 * Token-Entropy Measure Confidence Overlay (`web/confidence_overlay.js`).
 *
 * Pure zero-dependency ES module used by both `web/v2_runtime.js` / `web/worker.js`
 * and `web/app.js` (plus Node.js unit tests):
 *   1. `computeTokenEntropy(logitsData, vocabSize, offset)` — numerically stable
 *      Shannon entropy `H(t) = -sum p_i * ln(p_i)` over finite logits (~0.005 ms/tok).
 *   2. `aggregateMeasureConfidence(tokens, entropies, opts)` — aggregates per-(sys, bar)
 *      confidence levels (`clean`, `amber`, `red`) so musicians can review only flagged bars.
 */

import { isBarlineToken } from './decode_guards.js';

export const DEFAULT_AMBER_ENTROPY = 0.15;
export const DEFAULT_RED_ENTROPY = 0.45;

export type ConfidenceLevel = 'clean' | 'amber' | 'red';

export interface AggregateMeasureConfidenceOptions {
  amberThresh?: number;
  redThresh?: number;
  guardTriggeredBars?: ReadonlySet<string> | null;
  pageIndex?: number | null;
}

export interface MeasureConfidenceRecord {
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

export interface MeasureConfidenceSummary {
  totalMeasures: number;
  cleanCount: number;
  amberCount: number;
  redCount: number;
  meanEntropy: number;
}

export interface AggregateMeasureConfidenceResult {
  measures: MeasureConfidenceRecord[];
  flagged: MeasureConfidenceRecord[];
  summary: MeasureConfidenceSummary;
}

export interface FormattedConfidenceSummary {
  text: string;
  level: ConfidenceLevel;
  flaggedCount: number;
}

/**
 * Compute numerically stable Shannon entropy `H = -sum p_i ln(p_i)` (in nats)
 * over `logitsData[offset .. offset + vocabSize)`. Skips non-finite (`-Infinity` / `NaN`)
 * masked logits cleanly.
 */
export function computeTokenEntropy(
  logitsData: ArrayLike<number> | null | undefined,
  vocabSize: number,
  offset = 0,
): number {
  const n = Math.min(Number(vocabSize) || 0, (logitsData?.length || 0) - offset);
  if (n <= 1 || !logitsData) return 0;

  let maxVal = -Infinity;
  let finiteCount = 0;
  for (let i = 0; i < n; i++) {
    const v = logitsData[offset + i];
    if (Number.isFinite(v)) {
      finiteCount += 1;
      if (v > maxVal) maxVal = v;
    }
  }
  if (finiteCount <= 1 || !Number.isFinite(maxVal)) return 0;

  // Single pass after max: compute Z = sum exp(v - max) and sum (v - max) * exp(v - max).
  // Then H = ln(Z) - (sum (v - max) * exp(v - max)) / Z.
  let sumExp = 0;
  let sumScaled = 0;
  for (let i = 0; i < n; i++) {
    const v = logitsData[offset + i];
    if (!Number.isFinite(v)) continue;
    const d = v - maxVal;
    if (d < -40) continue; // exp(-40) < 4.3e-18 -> negligible
    const e = Math.exp(d);
    sumExp += e;
    sumScaled += d * e;
  }
  if (sumExp <= 0 || !Number.isFinite(sumExp)) return 0;
  const h = Math.log(sumExp) - sumScaled / sumExp;
  return h > 0 && Number.isFinite(h) ? h : 0;
}

/**
 * Aggregate per-token Shannon entropies into per-(system, measure) confidence records.
 *
 * Levels:
 *   - `clean`: `meanEntropy < amberThresh` (default `< 0.15`) and `!guardTriggered`
 *   - `amber`: `amberThresh <= meanEntropy < redThresh` (default `[0.15, 0.45)`) and `!guardTriggered`
 *   - `red`:   `meanEntropy >= redThresh` (default `>= 0.45`) or `guardTriggered`
 */
export function aggregateMeasureConfidence(
  tokens: readonly string[] | null | undefined,
  entropies: readonly number[] = [],
  {
    amberThresh = DEFAULT_AMBER_ENTROPY,
    redThresh = DEFAULT_RED_ENTROPY,
    guardTriggeredBars = null,
    pageIndex = null,
  }: AggregateMeasureConfidenceOptions = {},
): AggregateMeasureConfidenceResult {
  if (!tokens || tokens.length === 0) {
    return {
      measures: [],
      flagged: [],
      summary: {
        totalMeasures: 0,
        cleanCount: 0,
        amberCount: 0,
        redCount: 0,
        meanEntropy: 0,
      },
    };
  }

  const TEXT_SPAN_OPEN_SET = new Set([
    '<sys_lyr>', '<harm>', '<tempo>', '<dir>', '<reh>', '<fb>', '<part_name>',
  ]);

  const measures: MeasureConfidenceRecord[] = [];
  let sys = 1;
  let bar = 1;
  let docMeasure = 1;
  let curHasPickup = false;
  let curHasPartial = false;
  let curMultirestSpan = 0;
  let inScoreMeta = false;
  let inTextSpan = false;
  let sumH = 0;
  let maxH = 0;
  let tokCnt = 0;
  let totalH = 0;
  let totalTokCnt = 0;

  const flushMeasure = (): void => {
    if (tokCnt === 0) return;
    const meanEntropy = sumH / tokCnt;
    const key = `${sys}:${bar}`;
    const guardTriggered = Boolean(guardTriggeredBars && guardTriggeredBars.has(key));
    let level: ConfidenceLevel = 'clean';
    if (guardTriggered || meanEntropy >= redThresh) {
      level = 'red';
    } else if (meanEntropy >= amberThresh) {
      level = 'amber';
    }
    const assignedMeasure = curHasPickup ? 0 : docMeasure;
    const rec: MeasureConfidenceRecord = {
      sys,
      bar,
      measure: assignedMeasure,
      tokenCount: tokCnt,
      meanEntropy: Number(meanEntropy.toFixed(4)),
      maxEntropy: Number(maxH.toFixed(4)),
      level,
      guardTriggered,
    };
    if (pageIndex != null) rec.page = pageIndex;
    measures.push(rec);
    if (!curHasPickup && !curHasPartial) {
      docMeasure += curMultirestSpan > 1 ? curMultirestSpan : 1;
    }
    curHasPickup = false;
    curHasPartial = false;
    curMultirestSpan = 0;
    sumH = 0;
    maxH = 0;
    tokCnt = 0;
  };

  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    if (inScoreMeta) {
      if (tok === '</score_meta>') inScoreMeta = false;
      continue;
    }
    if (tok === '<score_meta>') {
      inScoreMeta = true;
      continue;
    }
    if (inTextSpan) {
      if (tok === '</text_span>') inTextSpan = false;
      continue;
    }
    if (TEXT_SPAN_OPEN_SET.has(tok)) {
      inTextSpan = true;
      continue;
    }
    if (
      typeof tok === 'string' &&
      (tok.startsWith('<schema:') || tok === '<prev_state>' || tok === '</prev_state>' || tok === '</text_span>')
    ) {
      continue;
    }

    const hRaw = i < entropies.length ? Number(entropies[i]) : 0;
    const h = Number.isFinite(hRaw) && hRaw >= 0 ? hRaw : 0;

    if (tok === '<sys>') {
      flushMeasure();
      sys += 1;
      bar = 1;
      continue;
    }

    if (tok === '<pickup>') curHasPickup = true;
    else if (tok === '<partial_bar>') curHasPartial = true;
    else if (typeof tok === 'string' && tok.startsWith('multirest-')) {
      const n = parseInt(tok.slice('multirest-'.length), 10);
      if (Number.isFinite(n) && n > 1) curMultirestSpan = n;
    }

    sumH += h;
    if (h > maxH) maxH = h;
    tokCnt += 1;
    totalH += h;
    totalTokCnt += 1;

    if (isBarlineToken(tok)) {
      flushMeasure();
      bar += 1;
    }
  }
  flushMeasure();

  let cleanCount = 0;
  let amberCount = 0;
  let redCount = 0;
  const flagged: MeasureConfidenceRecord[] = [];
  for (const m of measures) {
    if (m.level === 'red') {
      redCount += 1;
      flagged.push(m);
    } else if (m.level === 'amber') {
      amberCount += 1;
      flagged.push(m);
    } else {
      cleanCount += 1;
    }
  }

  return {
    measures,
    flagged,
    summary: {
      totalMeasures: measures.length,
      cleanCount,
      amberCount,
      redCount,
      meanEntropy: totalTokCnt > 0 ? Number((totalH / totalTokCnt).toFixed(4)) : 0,
    },
  };
}

/**
 * Format a compact musician-facing summary string for the confidence pill.
 */
export function formatConfidenceSummary(
  summary: Partial<MeasureConfidenceSummary> | null | undefined,
): FormattedConfidenceSummary {
  if (!summary || !summary.totalMeasures) {
    return { text: 'No measures', level: 'clean', flaggedCount: 0 };
  }
  const flaggedCount = (summary.amberCount || 0) + (summary.redCount || 0);
  if (flaggedCount === 0) {
    return {
      text: `All ${summary.totalMeasures} bar(s) clean`,
      level: 'clean',
      flaggedCount: 0,
    };
  }
  const level: ConfidenceLevel = (summary.redCount || 0) > 0 ? 'red' : 'amber';
  return {
    text: `Review ${flaggedCount} / ${summary.totalMeasures} flagged bar(s)`,
    level,
    flaggedCount,
  };
}
