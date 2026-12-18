import { describe, it, expect } from 'vitest';
import {
  escapeXml,
  unescapeXml,
  cleanPartNameFromFilename,
  combineMusicXmlParts,
} from '../../score_combiner.js';

function makeSingleStaffXml(partName: string, measureCount: number, beats = 4, beatType = 4): string {
  const measures: string[] = [];
  for (let m = 1; m <= measureCount; m++) {
    const attrs =
      m === 1
        ? `
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>${beats}</beats><beat-type>${beatType}</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>`
        : '';
    measures.push(`    <measure number="${m}">${attrs}
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>${beats * 4}</duration><type>whole</type></note>
    </measure>`);
  }
  return `<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>${escapeXml(partName)}</part-name></score-part>
  </part-list>
  <part id="P1">
${measures.join('\n')}
  </part>
</score-partwise>`;
}

function makePianoTwoStaffXml(partName: string, measureCount: number): string {
  const measures: string[] = [];
  for (let m = 1; m <= measureCount; m++) {
    const attrs =
      m === 1
        ? `
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>`
        : '';
    measures.push(`    <measure number="${m}">${attrs}
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
      <backup><duration>16</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>16</duration><voice>2</voice><type>whole</type><staff>2</staff></note>
    </measure>`);
  }
  return `<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>${escapeXml(partName)}</part-name></score-part>
  </part-list>
  <part id="P1">
${measures.join('\n')}
  </part>
</score-partwise>`;
}

describe('score_combiner.js', () => {
  describe('escapeXml & unescapeXml', () => {
    it('escapes all 5 XML special characters and handles null/undefined', () => {
      expect(escapeXml('A & B <C> "D" \'E\'')).toBe('A &amp; B &lt;C&gt; &quot;D&quot; &apos;E&apos;');
      expect(escapeXml(null as unknown as string)).toBe('');
      expect(escapeXml(undefined as unknown as string)).toBe('');
    });

    it('unescapes named, decimal, and hex XML entities without double-decoding &amp;lt;', () => {
      expect(unescapeXml('A &amp; B &lt;C&gt; &quot;D&quot; &apos;E&apos; &#65; &#x42;')).toBe(
        'A & B <C> "D" \'E\' A B',
      );
      expect(unescapeXml('&amp;lt;')).toBe('&lt;');
      expect(unescapeXml(null as unknown as string)).toBe('');
      expect(unescapeXml(undefined as unknown as string)).toBe('');
    });
  });

  describe('cleanPartNameFromFilename', () => {
    it('cleans paths, leading track numbers, underscores, hyphens, and extensions', () => {
      expect(cleanPartNameFromFilename('01_piano_grand_staff.pdf', 0)).toBe('Piano Grand Staff');
      expect(cleanPartNameFromFilename('C:\\Scores\\02-violin_1.musicxml', 1)).toBe('Violin 1');
      expect(cleanPartNameFromFilename('/tmp/parts/flute---solo.png')).toBe('Flute Solo');
    });

    it('falls back to Part N when filename yields empty base', () => {
      expect(cleanPartNameFromFilename('', 2)).toBe('Part 3');
      expect(cleanPartNameFromFilename('01_.pdf', 0)).toBe('Part 1');
      expect(cleanPartNameFromFilename(null as unknown as string)).toBe('Part 1');
    });
  });

  describe('combineMusicXmlParts', () => {
    it('throws on empty, non-array, or invalid MusicXML inputs', () => {
      expect(() => combineMusicXmlParts([])).toThrow(/No parts provided/);
      expect(() => combineMusicXmlParts(null as unknown as any[])).toThrow(/No parts provided/);
      expect(() => combineMusicXmlParts([{ name: 'Empty', musicXml: '' }])).toThrow(/valid MusicXML/);
      expect(() => combineMusicXmlParts([{ name: 'NoPart', musicXml: '<empty/>' }])).toThrow(/valid MusicXML/);
      expect(() =>
        combineMusicXmlParts([{ musicXml: '<score-partwise><part id="P1"></part></score-partwise>' }]),
      ).toThrow(/valid MusicXML/);
      expect(() => combineMusicXmlParts([null as unknown as any])).toThrow(/valid MusicXML/);
    });

    it('combines single-staff and multi-staff parts, remaps IDs, and pads shorter parts with <backup>', () => {
      const melodyXml = makeSingleStaffXml('Violin', 2);
      const pianoXml = makePianoTwoStaffXml('Piano', 4);
      const celloXml = makeSingleStaffXml('Cello', 1);

      const combined = combineMusicXmlParts(
        [
          { name: 'SkipEmpty', musicXml: '<empty/>' },
          { name: 'Violin & Voice', musicXml: melodyXml },
          { name: 'Piano', musicXml: pianoXml },
          { name: 'Cello', musicXml: celloXml },
        ],
        { title: 'Trio in C <Op. 1>' },
      );

      expect(combined.partCount).toBe(3);
      expect(combined.totalStaves).toBe(4);
      expect(combined.maxMeasures).toBe(4);
      expect(combined.partSummaries.map((p: any) => [p.id, p.staves, p.paddedMeasures])).toEqual([
        ['P1', 1, 2],
        ['P2', 2, 0],
        ['P3', 1, 3],
      ]);
      expect(combined.musicXml).toContain('<work-title>Trio in C &lt;Op. 1&gt;</work-title>');
      expect(combined.musicXml).toContain('<score-part id="P1"><part-name>Violin &amp; Voice</part-name></score-part>');

      // Short 2-staff piano padded to match longer flute
      const duo = combineMusicXmlParts([
        { name: 'Flute', musicXml: makeSingleStaffXml('Flute', 3) },
        { name: 'Piano', musicXml: makePianoTwoStaffXml('Piano', 1) },
      ]);
      expect(duo.musicXml).toContain('<work-title>Combined Full Score</work-title>');
      const p2 = duo.musicXml.split('<part id="P2">')[1];
      expect(p2).toContain('<staff>1</staff>');
      expect(p2).toContain('<staff>2</staff>');
      expect(p2).toContain('<backup><duration>16</duration></backup>');
    });

    it('handles multi-part XMLs, missing/blank part names, and XML entity unescaping', () => {
      const multiXml = `<score-partwise version="3.1">
        <part-list>
          <score-part id="A"><part-name>Flute &amp; Piccolo</part-name></score-part>
          <score-part id="B"><part-name>   </part-name></score-part>
        </part-list>
        <part id="A"><measure number="1"><note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration></note></measure></part>
        <part id="B"><measure number="1"><note><unpitched/><duration>4</duration></note></measure></part>
      </score-partwise>`;

      const withLabel = combineMusicXmlParts([{ name: 'Woodwinds', musicXml: multiXml }], { title: '   ' });
      expect(withLabel.musicXml).toContain('<work-title>Combined Full Score</work-title>');
      expect(withLabel.partSummaries.map((p: any) => p.name)).toEqual([
        'Woodwinds (Flute & Piccolo)',
        'Woodwinds (Staff 2)',
      ]);
      expect(withLabel.musicXml).not.toContain('&amp;amp;');

      const withoutLabel = combineMusicXmlParts([{ musicXml: multiXml }]);
      expect(withoutLabel.partSummaries.map((p: any) => p.name)).toEqual([
        'Flute & Piccolo',
        'Part 2',
      ]);

      // Single-part XML without <part-name> and without item.name
      const unnamedSingle = `<score-partwise><part id="X"><measure number="1"><note><rest/><duration>4</duration></note></measure></part></score-partwise>`;
      const resUnnamed = combineMusicXmlParts([{ musicXml: unnamedSingle }]);
      expect(resUnnamed.partSummaries[0].name).toBe('Part 1');
    });

    it('detects implicit <staff>N</staff> counts, ignores invalid divisions/time, and preserves implicit pickup bars', () => {
      const implicitTwoStaffWithPickup = `<score-partwise version="3.1">
        <part-list><score-part id="P1"><part-name>Harp</part-name></score-part></part-list>
        <part id="P1">
          <measure number="0" implicit="yes">
            <attributes>
              <divisions>0</divisions>
              <time><beats>0</beats><beat-type>4</beat-type></time>
            </attributes>
            <note><pitch><step>C</step><octave>4</octave></pitch><duration>480</duration><staff>1</staff></note>
            <note><pitch><step>C</step><octave>3</octave></pitch><duration>480</duration><staff>2</staff></note>
          </measure>
          <measure number="1">
            <attributes>
              <divisions>2</divisions>
              <time><beats>3</beats><beat-type>8</beat-type></time>
            </attributes>
            <note><pitch><step>D</step><octave>4</octave></pitch><duration>3</duration></note>
          </measure>
        </part>
      </score-partwise>`;

      const other = makeSingleStaffXml('Oboe', 3);
      const res = combineMusicXmlParts([{ musicXml: implicitTwoStaffWithPickup }, { musicXml: other }]);
      expect(res.partSummaries[0].staves).toBe(2);
      expect(res.partSummaries[0].logicalMeasures).toBe(1);
      expect(res.partSummaries[0].paddedMeasures).toBe(2);
      expect(res.musicXml).toContain('<measure number="0" implicit="yes">');
      // 3/8 at divisions=2 => duration = 2 * 3 * (4/8) = 3
      const p1Block = res.musicXml.split('<part id="P1">')[1].split('</part>')[0];
      expect(p1Block).toContain('<backup><duration>3</duration></backup>');
    });

    it('expands unbacked <multiple-rest> (including 2-staff and trailing multirests) while keeping already-backed multirests', () => {
      // Unbacked 2-staff multirest of 3 at end-of-part + multirest=1 + multirest before pitched bar
      const unbackedTwoStaff = `<score-partwise version="3.1">
        <part-list><score-part id="P1"><part-name>Organ</part-name></score-part></part-list>
        <part id="P1">
          <measure number="1">
            <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves><measure-style><multiple-rest>1</multiple-rest></measure-style></attributes>
            <note><rest measure="yes"/><duration>16</duration><staff>1</staff></note>
          </measure>
          <measure number="2">
            <attributes><measure-style><multiple-rest>3</multiple-rest></measure-style></attributes>
            <note><rest measure="yes"/><duration>16</duration><staff>1</staff></note>
          </measure>
          <measure number="5">
            <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><staff>1</staff></note>
          </measure>
          <measure number="6">
            <attributes><measure-style><multiple-rest>2</multiple-rest></measure-style></attributes>
            <note><rest measure="yes"/><duration>16</duration><staff>1</staff></note>
          </measure>
        </part>
      </score-partwise>`;

      // Already-backed multirest (consecutive pure-rest measures with consecutive numbers)
      const backedSingleStaff = `<score-partwise version="3.1">
        <part-list><score-part id="P1"><part-name>Horn</part-name></score-part></part-list>
        <part id="P1">
          <measure number="1">
            <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time><measure-style><multiple-rest>3</multiple-rest></measure-style></attributes>
            <note><rest measure="yes"/><duration>16</duration><voice>1</voice></note>
          </measure>
          <measure number="2"><note><rest measure="yes"/><duration>16</duration><voice>1</voice></note></measure>
          <measure number="3"><note><rest measure="yes"/><duration>16</duration><voice>1</voice></note></measure>
          <measure number="4"><note><pitch><step>G</step><octave>4</octave></pitch><duration>16</duration></note></measure>
        </part>
      </score-partwise>`;

      // Unbacked multirest followed by empty/non-rest measure (covers isPureRestMeasureInner false when no <rest>)
      const unbackedBeforeEmpty = `<score-partwise version="3.1">
        <part-list><score-part id="P1"><part-name>Tuba</part-name></score-part></part-list>
        <part id="P1">
          <measure><attributes><measure-style><multiple-rest>2</multiple-rest></measure-style></attributes><note><rest/></note></measure>
          <measure></measure>
        </part>
      </score-partwise>`;

      const res = combineMusicXmlParts([
        { musicXml: unbackedTwoStaff },
        { musicXml: backedSingleStaff },
        { musicXml: unbackedBeforeEmpty },
      ]);

      // Organ: m1(1) + m2..4(3) + m5(1) + m6..7(2) = 7 logical measures
      expect(res.partSummaries[0].origMeasures).toBe(4);
      expect(res.partSummaries[0].logicalMeasures).toBe(7);
      // Horn: 4 backed measures, padded by 3
      expect(res.partSummaries[1].logicalMeasures).toBe(4);
      expect(res.partSummaries[1].paddedMeasures).toBe(3);
      // Tuba: 2 + 1 = 3 logical measures, padded by 4
      expect(res.partSummaries[2].logicalMeasures).toBe(3);
      expect(res.partSummaries[2].paddedMeasures).toBe(4);
      expect(res.maxMeasures).toBe(7);
    });
  });
});
