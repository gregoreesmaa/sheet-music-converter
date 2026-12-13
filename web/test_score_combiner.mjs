import assert from 'node:assert/strict';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import {
  combineMusicXmlParts,
  cleanPartNameFromFilename,
  escapeXml,
} from './score_combiner.js';
import { initMsczWasm, musicXmlToMscz } from './wasm/mscz_wasm.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

function makeSingleStaffXml(partName, measureCount, beats = 4, beatType = 4) {
  const measures = [];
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

function makePianoTwoStaffXml(partName, measureCount) {
  const measures = [];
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

function makeMultiRestPartXml(partName, restSpan, trailingMeasures = 1) {
  const measures = [
    `    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
        <measure-style><multiple-rest>${restSpan}</multiple-rest></measure-style>
      </attributes>
      <note><rest measure="yes"/><duration>16</duration><voice>1</voice></note>
    </measure>`,
  ];
  for (let i = 0; i < trailingMeasures; i++) {
    measures.push(`    <measure number="${restSpan + i + 1}">
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>16</duration><type>whole</type></note>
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

async function main() {
  // 1. Filename cleaning
  assert.equal(cleanPartNameFromFilename('01_piano_grand_staff.pdf', 0), 'Piano Grand Staff');
  assert.equal(cleanPartNameFromFilename('violin-1.png', 1), 'Violin 1');
  assert.equal(cleanPartNameFromFilename('', 2), 'Part 3');
  console.log('[PASS] Test 1: cleanPartNameFromFilename');

  // 2. Combine 1-staff Melody + 2-staff Piano + 1-staff Cello with unequal measure counts
  const melodyXml = makeSingleStaffXml('Violin', 2);
  const pianoXml = makePianoTwoStaffXml('Piano', 4);
  const celloXml = makeSingleStaffXml('Cello', 1);

  const combined = combineMusicXmlParts(
    [
      { name: 'Violin & Voice', musicXml: melodyXml },
      { name: 'Piano', musicXml: pianoXml },
      { name: 'Cello', musicXml: celloXml },
    ],
    { title: 'Trio in C <Op. 1>' },
  );

  assert.equal(combined.partCount, 3);
  assert.equal(combined.totalStaves, 4, 'Violin(1) + Piano(2) + Cello(1) = 4 staves');
  assert.equal(combined.maxMeasures, 4);
  assert.equal(combined.partSummaries[0].paddedMeasures, 2);
  assert.equal(combined.partSummaries[1].staves, 2);
  assert.equal(combined.partSummaries[1].paddedMeasures, 0);
  assert.equal(combined.partSummaries[2].paddedMeasures, 3);

  assert.ok(combined.musicXml.includes('<work-title>Trio in C &lt;Op. 1&gt;</work-title>'));
  assert.ok(combined.musicXml.includes('<score-part id="P1"><part-name>Violin &amp; Voice</part-name></score-part>'));
  assert.ok(combined.musicXml.includes('<score-part id="P2"><part-name>Piano</part-name></score-part>'));
  assert.ok(combined.musicXml.includes('<score-part id="P3"><part-name>Cello</part-name></score-part>'));
  assert.ok(combined.musicXml.includes('<staves>2</staves>'));
  assert.ok(combined.musicXml.includes('<clef number="2"><sign>F</sign><line>4</line></clef>'));
  console.log('[PASS] Test 2: combineMusicXmlParts (1-staff + 2-staff Piano + Cello, unequal measures)');

  // 3. Padding a shorter 2-staff Piano part inserts rests on BOTH staves with <backup>
  const shortPiano = makePianoTwoStaffXml('Piano', 1);
  const longFlute = makeSingleStaffXml('Flute', 3);
  const combined2 = combineMusicXmlParts(
    [
      { name: 'Flute', musicXml: longFlute },
      { name: 'Piano', musicXml: shortPiano },
    ],
    { title: 'Duo' },
  );
  assert.equal(combined2.maxMeasures, 3);
  assert.equal(combined2.partSummaries[1].paddedMeasures, 2);
  const p2Block = combined2.musicXml.split('<part id="P2">')[1];
  assert.ok(p2Block.includes('<staff>1</staff>'), 'padded piano measure has staff 1 rest');
  assert.ok(p2Block.includes('<staff>2</staff>'), 'padded piano measure has staff 2 rest');
  assert.ok(p2Block.includes('<backup><duration>16</duration></backup>'), 'padded piano measure has backup between staves');
  console.log('[PASS] Test 3: multi-staff Piano padding preserves both staves + <backup>');

  // 4. Empty / invalid inputs throw clearly
  assert.throws(() => combineMusicXmlParts([]), /No parts provided/);
  assert.throws(() => combineMusicXmlParts([{ name: 'Bad', musicXml: '<empty/>' }]), /valid MusicXML/);
  console.log('[PASS] Test 4: error handling on empty/invalid inputs');

  // 5. Real mscz-rs WASM musicXmlToMscz end-to-end compilation of combined 3-part (4-staff) score!
  const wasmPath = path.join(__dirname, 'wasm', 'mscz_wasm.wasm');
  const wasmBytes = fs.readFileSync(wasmPath);
  await initMsczWasm(wasmBytes);
  const msczBytes = musicXmlToMscz(combined.musicXml, 'Trio in C');
  assert.ok(msczBytes instanceof Uint8Array);
  assert.ok(msczBytes.length > 200, `Expected valid .mscz ZIP > 200 bytes, got ${msczBytes.length}`);
  assert.equal(msczBytes[0], 0x50, 'ZIP magic P');
  assert.equal(msczBytes[1], 0x4b, 'ZIP magic K');
  assert.equal(msczBytes[2], 0x03, 'ZIP magic 0x03');
  assert.equal(msczBytes[3], 0x04, 'ZIP magic 0x04');

  const msczBytes2 = musicXmlToMscz(combined2.musicXml, 'Duo');
  assert.ok(msczBytes2.length > 200);
  assert.equal(msczBytes2[0], 0x50);
  assert.equal(msczBytes2[1], 0x4b);
  console.log(`[PASS] Test 5: real mscz_wasm.wasm musicXmlToMscz compiled 3-part 4-staff score (${msczBytes.length} B) & 2-part padded-piano score (${msczBytes2.length} B)`);

  // 6. Parts with <multiple-rest> align on logicalMeasures (not raw p.measures.length)
  const flute5 = makeSingleStaffXml('Flute', 5);
  const trumpet4Plus1 = makeMultiRestPartXml('Trumpet', 4, 1); // 2 raw <measure>, 5 logical measures
  const combinedEq = combineMusicXmlParts(
    [
      { name: 'Flute', musicXml: flute5 },
      { name: 'Trumpet', musicXml: trumpet4Plus1 },
    ],
    { title: 'MultiRest Equal Alignment' },
  );
  assert.equal(combinedEq.maxMeasures, 5);
  assert.equal(combinedEq.partSummaries[0].origMeasures, 5);
  assert.equal(combinedEq.partSummaries[0].logicalMeasures, 5);
  assert.equal(combinedEq.partSummaries[0].paddedMeasures, 0);
  assert.equal(combinedEq.partSummaries[1].origMeasures, 2);
  assert.equal(combinedEq.partSummaries[1].logicalMeasures, 5);
  assert.equal(combinedEq.partSummaries[1].paddedMeasures, 0, 'Trumpet with 4-bar multiple-rest + 1 bar must NOT be over-padded');
  const eqP2Block = combinedEq.musicXml.split('<part id="P2">')[1];
  assert.ok(eqP2Block.includes('<measure number="1">'), 'multi-rest measure starts at logical bar 1');
  assert.ok(eqP2Block.includes('<measure number="5">'), 'trailing measure after 4-bar multiple-rest is numbered 5');

  const horn6Plus1 = makeMultiRestPartXml('Horn', 6, 1); // 2 raw <measure>, 7 logical measures
  const combinedPad = combineMusicXmlParts(
    [
      { name: 'Flute', musicXml: flute5 },
      { name: 'Horn', musicXml: horn6Plus1 },
    ],
    { title: 'MultiRest Longer Part Drives Max' },
  );
  assert.equal(combinedPad.maxMeasures, 7);
  assert.equal(combinedPad.partSummaries[0].logicalMeasures, 5);
  assert.equal(combinedPad.partSummaries[0].paddedMeasures, 2, 'Flute (5 logical bars) must pad 2 bars to match Horn (7 logical bars)');
  assert.equal(combinedPad.partSummaries[1].origMeasures, 2);
  assert.equal(combinedPad.partSummaries[1].logicalMeasures, 7);
  assert.equal(combinedPad.partSummaries[1].paddedMeasures, 0);
  const padP1Block = combinedPad.musicXml.split('<part id="P1">')[1].split('</part>')[0];
  assert.ok(padP1Block.includes('<measure number="6">'), 'Flute padded bar 6');
  assert.ok(padP1Block.includes('<measure number="7">'), 'Flute padded bar 7');

  const msczMultiRest = musicXmlToMscz(combinedPad.musicXml, 'MultiRest Longer Part Drives Max');
  assert.ok(msczMultiRest.length > 200);
  assert.equal(msczMultiRest[0], 0x50);
  assert.equal(msczMultiRest[1], 0x4b);
  console.log(`[PASS] Test 6: <multiple-rest> logicalMeasures alignment & WASM pack (${msczMultiRest.length} B)`);

  // 7. Implicit pickup measure (mi === 0 && implicit="yes") does not inflate logicalMeasures
  const pickupFlute = `<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Flute &amp; Piccolo</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="0" implicit="yes">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><type>quarter</type></note>
    </measure>
    <measure number="1">
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><type>whole</type></note>
    </measure>
    <measure number="2">
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>16</duration><type>whole</type></note>
    </measure>
  </part>
</score-partwise>`;
  const violin2 = makeSingleStaffXml('Violin & Viola', 2);
  const combinedPickup = combineMusicXmlParts(
    [
      { musicXml: pickupFlute },
      { musicXml: violin2 },
    ],
    { title: 'Pickup & Entity Test' },
  );
  assert.equal(combinedPickup.maxMeasures, 2, 'Implicit pickup measure must NOT inflate maxMeasures to 3');
  assert.equal(combinedPickup.partSummaries[0].logicalMeasures, 2);
  assert.equal(combinedPickup.partSummaries[0].paddedMeasures, 0);
  assert.equal(combinedPickup.partSummaries[1].logicalMeasures, 2);
  assert.equal(combinedPickup.partSummaries[1].paddedMeasures, 0);
  // 8. extractPartNames decodes XML entities so escapeXml never double-escapes &amp;
  assert.ok(
    combinedPickup.musicXml.includes('<part-name>Flute &amp; Piccolo</part-name>'),
    'Must not double-escape &amp; to &amp;amp;',
  );
  assert.ok(
    !combinedPickup.musicXml.includes('&amp;amp;'),
    'Combined XML must contain zero &amp;amp; double-escapes',
  );
  console.log('[PASS] Test 7: implicit pickup measure logicalMeasures + XML entity non-double-escaping');

  // 9. Task 2: Unbacked <multiple-rest> pre-expansion (without swallowing already-backed multirests)
  const unbackedXml = `<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Tpt</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <time><beats>3</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
        <measure-style><multiple-rest>3</multiple-rest></measure-style>
      </attributes>
      <note><rest measure="yes"/><duration>12</duration><voice>1</voice></note>
    </measure>
    <measure number="4">
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>12</duration><voice>1</voice><type>half</type><dot/></note>
    </measure>
  </part>
</score-partwise>`;
  const backedXml = `<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Hn</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <time><beats>3</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
        <measure-style><multiple-rest>3</multiple-rest></measure-style>
      </attributes>
      <note><rest measure="yes"/><duration>12</duration><voice>1</voice></note>
    </measure>
    <measure number="2"><note><rest measure="yes"/><duration>12</duration><voice>1</voice></note></measure>
    <measure number="3"><note><rest measure="yes"/><duration>12</duration><voice>1</voice></note></measure>
    <measure number="4">
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>12</duration><voice>1</voice><type>half</type><dot/></note>
    </measure>
  </part>
</score-partwise>`;
  const combinedMr = combineMusicXmlParts(
    [{ musicXml: unbackedXml }, { musicXml: backedXml }],
    { title: 'Multirest Backing Parity' },
  );
  assert.equal(combinedMr.maxMeasures, 4);
  assert.equal(combinedMr.partSummaries[0].origMeasures, 2, 'origMeasures must snapshot pre-expansion count');
  assert.equal(combinedMr.partSummaries[0].logicalMeasures, 4);
  assert.equal(combinedMr.partSummaries[1].logicalMeasures, 4);
  // Both parts must emit 4 concrete <measure> elements in combined XML
  const p1Match = combinedMr.musicXml.match(/<part id="P1">([\s\S]*?)<\/part>/);
  const p2Match = combinedMr.musicXml.match(/<part id="P2">([\s\S]*?)<\/part>/);
  assert.equal((p1Match[1].match(/<measure\s/g) || []).length, 4, 'unbacked multirest must pre-expand to 4 concrete measures');
  assert.equal((p2Match[1].match(/<measure\s/g) || []).length, 4, 'already-backed multirest must stay 4 measures');
  console.log('[PASS] Test 8: unbacked vs already-backed <multiple-rest> pre-expansion & origMeasures snapshot');

  console.log('ALL score_combiner TESTS PASSED (8/8)');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
