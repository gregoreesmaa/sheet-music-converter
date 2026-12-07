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

export function escapeXml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

export function unescapeXml(str) {
  return String(str ?? '')
    .replace(/&#x([0-9a-fA-F]+);/g, (_, hex) => String.fromCodePoint(parseInt(hex, 16)))
    .replace(/&#(\d+);/g, (_, dec) => String.fromCodePoint(parseInt(dec, 10)))
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&apos;/g, "'")
    .replace(/&amp;/g, '&');
}

/**
 * Derive a clean human-readable part name from an uploaded filename.
 * E.g. `"02_Piano_Part.pdf"` -> `"Piano Part"`.
 * @param {string} filename
 * @param {number} [index]
 * @returns {string}
 */
export function cleanPartNameFromFilename(filename, index = 0) {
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
 * @param {string} xml
 * @returns {Map<string, string>}
 */
function extractPartNames(xml) {
  const map = new Map();
  const spRe = /<score-part\b[^>]*\bid=["']([^"']+)["'][^>]*>([\s\S]*?)<\/score-part>/gi;
  let m;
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
 * @param {string} xml
 * @returns {Array<{ origId: string, origName: string, measures: Array<{ attrs: string, inner: string }> }>}
 */
function extractParts(xml) {
  const nameMap = extractPartNames(xml);
  const parts = [];
  const partRe = /<part\b[^>]*\bid=["']([^"']+)["'][^>]*>([\s\S]*?)<\/part>/gi;
  let pm;
  while ((pm = partRe.exec(xml)) !== null) {
    const origId = pm[1];
    const partBody = pm[2];
    const measures = [];
    const measRe = /<measure\b([^>]*)>([\s\S]*?)<\/measure>/gi;
    let mm;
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
 * @param {Array<{ attrs: string, inner: string }>} measures
 */
function inspectPartTailState(measures) {
  let divisions = 480;
  let beats = 4;
  let beatType = 4;
  let staves = 1;
  let maxStaffSeen = 1;
  let logicalMeasures = 0;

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
    let sm;
    while ((sm = staffTagRe.exec(inner)) !== null) {
      const sn = parseInt(sm[1], 10);
      if (sn > maxStaffSeen) maxStaffSeen = sn;
    }
    if (mi === 0 && /\bimplicit=["']yes["']/i.test(m.attrs)) {
      continue;
    }
    const mrM = inner.match(/<multiple-rest>\s*(\d+)\s*<\/multiple-rest>/i);
    if (mrM) {
      const cnt = parseInt(mrM[1], 10);
      logicalMeasures += cnt > 1 ? cnt : 1;
    } else {
      logicalMeasures += 1;
    }
  }

  staves = Math.max(staves, maxStaffSeen);
  const measureDuration = Math.max(1, Math.round(divisions * beats * (4 / beatType)));
  return { divisions, beats, beatType, staves, measureDuration, logicalMeasures };
}

/**
 * Build a valid MusicXML whole-measure rest `<measure>` matching a part's
 * active duration and staff count (emitting `<backup>` between staves for
 * multi-staff parts such as Piano/Organ/Harp).
 * @param {number} measureNumber
 * @param {number} duration
 * @param {number} staves
 * @returns {string}
 */
function buildWholeMeasureRest(measureNumber, duration, staves) {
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
 *
 * @param {Array<{ name?: string, musicXml: string }>} inputParts
 * @param {{ title?: string }} [options]
 * @returns {{ musicXml: string, maxMeasures: number, partCount: number, totalStaves: number, partSummaries: Array<{ id: string, name: string, staves: number, origMeasures: number, logicalMeasures: number, paddedMeasures: number }> }}
 */
export function combineMusicXmlParts(inputParts, options = {}) {
  if (!Array.isArray(inputParts) || inputParts.length === 0) {
    throw new Error('No parts provided to combine.');
  }

  const title = String(options.title ?? 'Combined Full Score').trim() || 'Combined Full Score';
  const flatParts = [];

  for (let i = 0; i < inputParts.length; i++) {
    const item = inputParts[i] || {};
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
      const tail = inspectPartTailState(ep.measures);
      flatParts.push({
        id: `P${flatParts.length + 1}`,
        name: partName,
        measures: ep.measures,
        tail,
      });
    }
  }

  if (flatParts.length === 0) {
    throw new Error('None of the provided parts contained valid MusicXML <part>/<measure> content.');
  }

  const maxMeasures = Math.max(...flatParts.map((p) => p.tail.logicalMeasures));
  const partListLines = ['  <part-list>'];
  const partBlocks = [];
  const partSummaries = [];

  for (const p of flatParts) {
    partListLines.push(
      `    <score-part id="${p.id}"><part-name>${escapeXml(p.name)}</part-name></score-part>`,
    );

    const mLines = [`  <part id="${p.id}">`];
    let logicalNum = 0;
    for (let mi = 0; mi < p.measures.length; mi++) {
      const m = p.measures[mi];
      // Preserve implicit pickup attribute if present; otherwise advance by logical measure span
      const hasImplicit = /\bimplicit=["']yes["']/i.test(m.attrs);
      const mrM = m.inner.match(/<multiple-rest>\s*(\d+)\s*<\/multiple-rest>/i);
      const span = mrM && parseInt(mrM[1], 10) > 1 ? parseInt(mrM[1], 10) : 1;
      const numAttr = hasImplicit && mi === 0 ? 'number="0" implicit="yes"' : `number="${logicalNum + 1}"`;
      mLines.push(`    <measure ${numAttr}>${m.inner}</measure>`);
      if (!(hasImplicit && mi === 0)) {
        logicalNum += span;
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
      origMeasures: p.measures.length,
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
