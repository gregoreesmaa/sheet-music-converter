/**
 * Pure zero-dependency Multi-Part MusicXML 3.1 Combiner (`web/score_combiner.js`).
 *
 * Works identically in Browser and Node.js (no DOMParser dependency).
 * Combines an ordered list of `{ name, musicXml }` part scores (each produced
 * by running UniOMR ML inference on a part's PDF/images) into ONE unified
 * `<score-partwise version="3.1">` full score ready for `musicXmlToMscz(...)`:
 *
 * - Preserves multi-staff parts (Piano, Organ, Harp: `<staves>2+</staves>`,
 *   `<clef number="1..S">`, `<staff>1..S</staff>`, `<backup>`, `<forward>`),
 *   percussion (`<sign>percussion</sign>`, `<unpitched>`), `<barline>`,
 *   `<harmony>`, `<lyric>`, `<direction>`, and `<transpose>` 100% intact.
 * - Remaps all `<part id="...">` cleanly to sequential `P1..PN` with zero collisions.
 * - Aligns unequal measure counts across parts by padding shorter parts to
 *   `maxMeasures` (computed over `logicalMeasures` so `<multiple-rest>` blocks
 *   contribute their full bar span rather than 1 raw XML `<measure>`) with
 *   valid whole-measure rests matching each part's active `<divisions>`,
 *   `<time>`, AND `<staves>` count (emitting `<backup>` between staves for
 *   multi-staff parts like Piano).
 */
export interface ScorePartInput {
    name?: string;
    musicXml: string;
}
export interface CombineMusicXmlOptions {
    title?: string;
}
export interface PartSummary {
    id: string;
    name: string;
    staves: number;
    origMeasures: number;
    logicalMeasures: number;
    paddedMeasures: number;
}
export interface CombineMusicXmlResult {
    musicXml: string;
    maxMeasures: number;
    partCount: number;
    totalStaves: number;
    partSummaries: PartSummary[];
}
export declare function escapeXml(str: unknown): string;
export declare function unescapeXml(str: unknown): string;
/**
 * Derive a clean human-readable part name from an uploaded filename.
 * E.g. `"02_Piano_Part.pdf"` -> `"Piano Part"`.
 */
export declare function cleanPartNameFromFilename(filename: unknown, index?: number): string;
/**
 * Combine an ordered list of `{ name, musicXml }` parts into a single valid
 * MusicXML 3.1 `<score-partwise>` full score.
 */
export declare function combineMusicXmlParts(inputParts: readonly ScorePartInput[], options?: CombineMusicXmlOptions): CombineMusicXmlResult;
