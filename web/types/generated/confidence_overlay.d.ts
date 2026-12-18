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
export declare const DEFAULT_AMBER_ENTROPY = 0.15;
export declare const DEFAULT_RED_ENTROPY = 0.45;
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
export declare function computeTokenEntropy(logitsData: ArrayLike<number> | null | undefined, vocabSize: number, offset?: number): number;
/**
 * Aggregate per-token Shannon entropies into per-(system, measure) confidence records.
 *
 * Levels:
 *   - `clean`: `meanEntropy < amberThresh` (default `< 0.15`) and `!guardTriggered`
 *   - `amber`: `amberThresh <= meanEntropy < redThresh` (default `[0.15, 0.45)`) and `!guardTriggered`
 *   - `red`:   `meanEntropy >= redThresh` (default `>= 0.45`) or `guardTriggered`
 */
export declare function aggregateMeasureConfidence(tokens: readonly string[] | null | undefined, entropies?: readonly number[], { amberThresh, redThresh, guardTriggeredBars, pageIndex, }?: AggregateMeasureConfidenceOptions): AggregateMeasureConfidenceResult;
/**
 * Format a compact musician-facing summary string for the confidence pill.
 */
export declare function formatConfidenceSummary(summary: Partial<MeasureConfidenceSummary> | null | undefined): FormattedConfidenceSummary;
