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

interface RawMeasure {
  attrs: string;
  inner: string;
}

interface ExtractedPart {
  origId: string;
  origName: string;
  measures: RawMeasure[];
}

interface NormalizedPartMeasures {
  origMeasures: number;
  expandedMeasures: RawMeasure[];
  divisions: number;
  beats: number;
  beatType: number;
  staves: number;
  measureDuration: number;
  logicalMeasures: number;
}

interface FlatPart {
  id: string;
  name: string;
  origMeasures: number;
  measures: RawMeasure[];
  tail: NormalizedPartMeasures;
}

export function escapeXml(str: unknown): string {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

export function unescapeXml(str: unknown): string {
  return String(str ?? '')
    .replace(/&#x([0-9a-fA-F]+);/g, (_: string, hex: string) => String.fromCodePoint(parseInt(hex, 16)))
    .replace(/&#(\d+);/g, (_: string, dec: string) => String.fromCodePoint(parseInt(dec, 10)))
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&apos;/g, "'")
    .replace(/&amp;/g, '&');
}

/**
 * Derive a clean human-readable part name from an uploaded filename.
 * E.g. `"02_Piano_Part.pdf"` -> `"Piano Part"`.
 */
export function cleanPartNameFromFilename(filename: unknown, index = 0): string {
  const base = String(filename ?? '')
    .replace(/^.*[\\/]/, '')
    .replace(/\.[^.]+$/, '')
    .replace(/[_-]+/g, ' ')
    .replace(/^\d+\s+/, '')
    .replace(/\s+/g, ' ')
    .trim();
  if (!base) return `Part ${index + 1}`;
  return base.replace(/\b([a-z])/g, (m) => m.toUpperCase());
}

/**
 * Extract `<score-part id="...">` -> `<part-name>` map from `<part-list>`.
 */
function extractPartNames(xml: string): Map<string, string> {
  const map = new Map<string, string>();
  const spRe = /<score-part\b[^>]*\bid=["']([^"']+)["'][^>]*>([\s\S]*?)<\/score-part>/gi;
  let m: RegExpExecArray | null;
  while ((m = spRe.exec(xml)) !== null) {
    const id = m[1];
    const body = m[2];
    const nm = body.match(/<part-name\b[^>]*>([\s\S]*?)<\/part-name>/i);
    if (nm && nm[1].trim()) {
      map.set(id, unescapeXml(nm[1].trim()));
    }
  }
  return map;
}

/**
 * Extract all `<part id="...">...</part>` blocks from a MusicXML string.
 */
function extractParts(xml: string): ExtractedPart[] {
  const nameMap = extractPartNames(xml);
  const parts: ExtractedPart[] = [];
  const partRe = /<part\b[^>]*\bid=["']([^"']+)["'][^>]*>([\s\S]*?)<\/part>/gi;
  let pm: RegExpExecArray | null;
  while ((pm = partRe.exec(xml)) !== null) {
    const origId = pm[1];
    const partBody = pm[2];
    const measures: RawMeasure[] = [];
    const measRe = /<measure\b([^>]*)>([\s\S]*?)<\/measure>/gi;
    let mm: RegExpExecArray | null;
    while ((mm = measRe.exec(partBody)) !== null) {
      measures.push({
        attrs: mm[1] || '',
        inner: mm[2] || '',
      });
    }
    if (measures.length > 0) {
      parts.push({
        origId,
        origName: nameMap.get(origId) || '',
        measures,
      });
    }
  }
  return parts;
}

/**
 * Track active `<divisions>`, `<time>` (`beats`/`beat-type`), and `<staves>`
 * across a part's measures so trailing whole-measure rest padding is exact.
 */
function isPureRestMeasureInner(inner: string): boolean {
  if (!inner) return false;
  if (/<pitch\b/i.test(inner) || /<unpitched\b/i.test(inner)) return false;
  return /<rest\b/i.test(inner);
}

function parseMeasureNumber(attrs: string): number | null {
  const m = String(attrs ?? '').match(/\bnumber=["'](\d+)["']/i);
  return m ? parseInt(m[1], 10) : null;
}

/**
 * Compute per-slot active `(divisions, beats, beatType, staves, measureDuration)` and
 * pre-expand unbacked `<multiple-rest>N</multiple-rest>` blocks into explicit whole-measure
 * rest `<measure>` slots strictly when unbacked (next `<measure>`'s `@number` jumps by >= N,
 * OR 0 pure-rest `<measure>`s follow `<multiple-rest>N` at end-of-part / before a pitched bar).
 * Already-backed multirests (e.g. from `to_musicxml`) are left untouched so standalone rest
 * measures after them are never swallowed.
 */
function normalizeAndInspectPartMeasures(measures: readonly RawMeasure[]): NormalizedPartMeasures {
  const origMeasures = measures.length;
  let divisions = 480;
  let beats = 4;
  let beatType = 4;
  let staves = 1;
  let maxStaffSeen = 1;
  let logicalMeasures = 0;
  const expanded: RawMeasure[] = [];

  for (let mi = 0; mi < measures.length; mi++) {
    const m = measures[mi];
    const inner = m.inner;
    const divM = inner.match(/<divisions>\s*(\d+)\s*<\/divisions>/i);
    if (divM) {
      const d = parseInt(divM[1], 10);
      if (d > 0) divisions = d;
    }
    const beatsM = inner.match(/<beats>\s*(\d+)\s*<\/beats>/i);
    const btM = inner.match(/<beat-type>\s*(\d+)\s*<\/beat-type>/i);
    if (beatsM && btM) {
      const b = parseInt(beatsM[1], 10);
      const bt = parseInt(btM[1], 10);
      if (b > 0 && bt > 0) {
        beats = b;
        beatType = bt;
      }
    }
    const stM = inner.match(/<staves>\s*(\d+)\s*<\/staves>/i);
    if (stM) {
      const s = parseInt(stM[1], 10);
      if (s > 0) staves = Math.max(staves, s);
    }
    const staffTagRe = /<staff>\s*(\d+)\s*<\/staff>/gi;
    let sm: RegExpExecArray | null;
    while ((sm = staffTagRe.exec(inner)) !== null) {
      const sn = parseInt(sm[1], 10);
      if (sn > maxStaffSeen) maxStaffSeen = sn;
    }
    const effStaves = Math.max(staves, maxStaffSeen);
    const slotDuration = Math.max(1, Math.round(divisions * beats * (4 / beatType)));

    expanded.push(m);
    if (mi === 0 && /\bimplicit=["']yes["']/i.test(m.attrs)) {
      continue;
    }

    const mrM = inner.match(/<multiple-rest>\s*(\d+)\s*<\/multiple-rest>/i);
    if (mrM) {
      const cnt = parseInt(mrM[1], 10);
      if (cnt > 1) {
        const curNum = parseMeasureNumber(m.attrs);
        const nextM = mi + 1 < measures.length ? measures[mi + 1] : null;
        const nextNum = nextM ? parseMeasureNumber(nextM.attrs) : null;
        const numberJumps = curNum !== null && nextNum !== null && (nextNum - curNum) >= cnt;
        const noFollowingPureRest = !nextM || !isPureRestMeasureInner(nextM.inner);
        if (numberJumps || noFollowingPureRest) {
          // Unbacked multirest -> pre-expand missing `cnt - 1` backing whole-measure-rest slots
          for (let k = 1; k < cnt; k++) {
            const restBody = buildWholeMeasureRestInner(slotDuration, effStaves);
            expanded.push({ attrs: '', inner: restBody });
          }
          logicalMeasures += cnt;
          continue;
        }
      }
    }
    logicalMeasures += 1;
  }

  staves = Math.max(staves, maxStaffSeen);
  const measureDuration = Math.max(1, Math.round(divisions * beats * (4 / beatType)));
  return {
    origMeasures,
    expandedMeasures: expanded,
    divisions,
    beats,
    beatType,
    staves,
    measureDuration,
    logicalMeasures,
  };
}

function buildWholeMeasureRestInner(duration: number, staves: number): string {
  if (staves <= 1) {
    return (
      `\n      <note>\n` +
      `        <rest measure="yes"/>\n` +
      `        <duration>${duration}</duration>\n` +
      `        <voice>1</voice>\n` +
      `      </note>\n    `
    );
  }
  const lines = [''];
  for (let s = 1; s <= staves; s++) {
    if (s > 1) {
      lines.push(`      <backup><duration>${duration}</duration></backup>`);
    }
    const voice = (s - 1) * 4 + 1;
    lines.push(
      `      <note>`,
      `        <rest measure="yes"/>`,
      `        <duration>${duration}</duration>`,
      `        <voice>${voice}</voice>`,
      `        <staff>${s}</staff>`,
      `      </note>`,
    );
  }
  lines.push('    ');
  return lines.join('\n');
}

/**
 * Build a valid MusicXML whole-measure rest `<measure>` matching a part's
 * active duration and staff count (emitting `<backup>` between staves for
 * multi-staff parts such as Piano/Organ/Harp).
 */
function buildWholeMeasureRest(measureNumber: number, duration: number, staves: number): string {
  if (staves <= 1) {
    return (
      `    <measure number="${measureNumber}">\n` +
      `      <note>\n` +
      `        <rest measure="yes"/>\n` +
      `        <duration>${duration}</duration>\n` +
      `        <voice>1</voice>\n` +
      `      </note>\n` +
      `    </measure>`
    );
  }
  const lines = [`    <measure number="${measureNumber}">`];
  for (let s = 1; s <= staves; s++) {
    if (s > 1) {
      lines.push(`      <backup><duration>${duration}</duration></backup>`);
    }
    // MuseScore convention: staff 1 -> voice 1, staff 2 -> voice 5, staff s -> 4*(s-1)+1
    const voice = (s - 1) * 4 + 1;
    lines.push(
      `      <note>`,
      `        <rest measure="yes"/>`,
      `        <duration>${duration}</duration>`,
      `        <voice>${voice}</voice>`,
      `        <staff>${s}</staff>`,
      `      </note>`,
    );
  }
  lines.push(`    </measure>`);
  return lines.join('\n');
}

/**
 * Combine an ordered list of `{ name, musicXml }` parts into a single valid
 * MusicXML 3.1 `<score-partwise>` full score.
 */
export function combineMusicXmlParts(
  inputParts: readonly ScorePartInput[],
  options: CombineMusicXmlOptions = {},
): CombineMusicXmlResult {
  if (!Array.isArray(inputParts) || inputParts.length === 0) {
    throw new Error('No parts provided to combine.');
  }

  const title = String(options.title ?? 'Combined Full Score').trim() || 'Combined Full Score';
  const flatParts: FlatPart[] = [];

  for (let i = 0; i < inputParts.length; i++) {
    const item: Partial<ScorePartInput> = inputParts[i] || {};
    const xml = String(item.musicXml || '').trim();
    if (!xml) continue;
    const extracted = extractParts(xml);
    if (extracted.length === 0) continue;

    const userLabel = String(item.name || '').trim();
    for (let j = 0; j < extracted.length; j++) {
      const ep = extracted[j];
      const partName =
        extracted.length === 1
          ? (userLabel || ep.origName || `Part ${flatParts.length + 1}`)
          : (userLabel
              ? `${userLabel} (${ep.origName || `Staff ${j + 1}`})`
              : (ep.origName || `Part ${flatParts.length + 1}`));
      const tail = normalizeAndInspectPartMeasures(ep.measures);
      flatParts.push({
        id: `P${flatParts.length + 1}`,
        name: partName,
        origMeasures: tail.origMeasures,
        measures: tail.expandedMeasures,
        tail,
      });
    }
  }

  if (flatParts.length === 0) {
    throw new Error('None of the provided parts contained valid MusicXML <part>/<measure> content.');
  }

  const maxMeasures = Math.max(...flatParts.map((p) => p.tail.logicalMeasures));
  const partListLines = ['  <part-list>'];
  const partBlocks: string[] = [];
  const partSummaries: PartSummary[] = [];

  for (const p of flatParts) {
    partListLines.push(
      `    <score-part id="${p.id}"><part-name>${escapeXml(p.name)}</part-name></score-part>`,
    );

    const mLines = [`  <part id="${p.id}">`];
    let logicalNum = 0;
    for (let mi = 0; mi < p.measures.length; mi++) {
      const m = p.measures[mi];
      // Preserve implicit pickup attribute if present; all multirests are now explicitly backed
      const hasImplicit = /\bimplicit=["']yes["']/i.test(m.attrs);
      const numAttr = hasImplicit && mi === 0 ? 'number="0" implicit="yes"' : `number="${logicalNum + 1}"`;
      mLines.push(`    <measure ${numAttr}>${m.inner}</measure>`);
      if (!(hasImplicit && mi === 0)) {
        logicalNum += 1;
      }
    }

    const padCount = Math.max(0, maxMeasures - p.tail.logicalMeasures);
    for (let k = 0; k < padCount; k++) {
      logicalNum += 1;
      mLines.push(buildWholeMeasureRest(logicalNum, p.tail.measureDuration, p.tail.staves));
    }

    mLines.push(`  </part>`);
    partBlocks.push(mLines.join('\n'));
    partSummaries.push({
      id: p.id,
      name: p.name,
      staves: p.tail.staves,
      origMeasures: p.origMeasures,
      logicalMeasures: p.tail.logicalMeasures,
      paddedMeasures: padCount,
    });
  }
  partListLines.push('  </part-list>');

  const musicXml = [
    '<?xml version="1.0" encoding="UTF-8"?>',
    '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">',
    '<score-partwise version="3.1">',
    `  <work><work-title>${escapeXml(title)}</work-title></work>`,
    partListLines.join('\n'),
    partBlocks.join('\n'),
    '</score-partwise>',
    '',
  ].join('\n');

  const totalStaves = partSummaries.reduce((acc, p) => acc + (p.staves || 1), 0);
  return {
    musicXml,
    maxMeasures,
    partCount: partSummaries.length,
    totalStaves,
    partSummaries,
  };
}
