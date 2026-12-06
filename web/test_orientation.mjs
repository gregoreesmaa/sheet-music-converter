import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { detectStaffOrientation, stitchBekernFullPages } from './orientation.js';
import {
  initMsczWasm,
  bekernToMsczAndMusicXml,
  bekernToMsczAndMusicXmlLenient,
} from './wasm/mscz_wasm.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

function makeSyntheticStaffGray(w, h, { sideways = false } = {}) {
  const gray = new Uint8Array(w * h).fill(248);
  if (!sideways) {
    // 4 horizontal 5-line staves
    for (let s = 0; s < 4; s++) {
      const yBase = 40 + s * 65;
      for (let line = 0; line < 5; line++) {
        const y = yBase + line * 6;
        for (let x = 25; x < w - 25; x++) {
          gray[y * w + x] = 25;
        }
      }
    }
  } else {
    // 4 vertical (90°-rotated) 5-line staves
    for (let s = 0; s < 4; s++) {
      const xBase = 40 + s * 65;
      for (let line = 0; line < 5; line++) {
        const x = xBase + line * 6;
        for (let y = 25; y < h - 25; y++) {
          gray[y * w + x] = 25;
        }
      }
    }
  }
  return gray;
}

async function main() {
  // 1. Upright horizontal staves -> NOT sideways
  const up = detectStaffOrientation(makeSyntheticStaffGray(400, 300, { sideways: false }), 400, 300);
  assert.equal(up.isSideways, false, `Expected upright page isSideways=false, got ratio=${up.ratio}`);
  assert.equal(up.suggestedRotationCw, 0);
  console.log(`[PASS] Test 1: upright staves detected cleanly (ratio=${up.ratio.toFixed(3)})`);

  // 2. Sideways vertical staves -> IS sideways, suggest 90° CW
  const sw = detectStaffOrientation(makeSyntheticStaffGray(300, 400, { sideways: true }), 300, 400);
  assert.equal(sw.isSideways, true, `Expected sideways page isSideways=true, got ratio=${sw.ratio}`);
  assert.equal(sw.suggestedRotationCw, 90);
  assert.ok(sw.ratio > 5.0, `Expected strong vertical/horizontal ratio > 5, got ${sw.ratio}`);
  console.log(`[PASS] Test 2: sideways staves detected cleanly (ratio=${sw.ratio.toFixed(1)}x -> rotate 90° CW)`);

  // 3. Blank white page -> NOT sideways
  const blank = detectStaffOrientation(new Uint8Array(200 * 200).fill(255), 200, 200);
  assert.equal(blank.isSideways, false);
  console.log('[PASS] Test 3: blank page safely returns isSideways=false');

  // 4. stitchBekernFullPages strips duplicate <schema:full> & <score_meta> on pages 2..N
  //    WITHOUT discarding System 0 of multi-system pages 2..N (RW-23 regression!).
  const p1 = '<schema:full> <group> bracket <part> <staff-def> clef-G-2 key-1 time-4-4 quarter C 4 bar';
  const p2 = '<schema:full> <score_meta> <title> Foo </text_span> </score_meta> quarter D 4 bar <sys> quarter F 4 bar';
  const p3 = '<schema:full> <sys> quarter E 4 bar-light-heavy';
  const stitched = stitchBekernFullPages([p1, p2, p3]);
  assert.equal((stitched.match(/<schema:full>/g) || []).length, 1, 'Must keep only 1 <schema:full>');
  assert.ok(!stitched.includes('<score_meta>'), 'Must strip <score_meta> on page 2');
  assert.ok(stitched.includes('<sys> quarter D 4 bar <sys> quarter F 4 bar'), 'Must preserve System 0 of multi-system page 2!');
  assert.ok(stitched.includes('<sys> quarter E 4'), 'Page 3 starting with <sys> splices cleanly');

  // Legacy v1/v2a still joins with <sys>
  const legacy = stitchBekernFullPages(['clef-G-2 quarter C 4 bar', 'clef-G-2 quarter D 4 bar']);
  assert.equal(legacy, 'clef-G-2 quarter C 4 bar <sys> clef-G-2 quarter D 4 bar');
  console.log('[PASS] Test 4: stitchBekernFullPages (bekern-full + legacy parity)');

  // 5. Real mscz_wasm.wasm lenient compilation recovers stray accidental token
  const wasmBytes = fs.readFileSync(path.join(__dirname, 'wasm', 'mscz_wasm.wasm'));
  await initMsczWasm(wasmBytes);
  const strayAcc = 'clef-G-2 key+0 time-4-4 a-1 quarter C 4 half D 4 quarter E 4 bar-light-heavy';
  assert.throws(() => bekernToMsczAndMusicXml(strayAcc, 'Strict'), /unexpected token/);
  const lenRes = bekernToMsczAndMusicXmlLenient(strayAcc, 'Lenient');
  assert.equal(lenRes.msczBytes[0], 0x50);
  assert.equal(lenRes.msczBytes[1], 0x4b);
  assert.ok(lenRes.musicXml.includes('<step>C</step>'));
  console.log(`[PASS] Test 5: mscz_wasm.wasm bekernToMsczAndMusicXmlLenient recovered stray token (${lenRes.msczBytes.length} B)`);

  console.log('ALL orientation TESTS PASSED (5/5)');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
