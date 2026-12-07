import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  detectStaffOrientation,
  stitchBekernFullPages,
  applyVerticalDewarpToRgba,
} from './orientation.js';
import {
  extractPageTailState,
  applyCrossPageHeaderCarryover,
  resolveManifestTextDecoderFile,
  hydrateLayer3TextSpans,
} from './worker.js';
import { TEXT_EOS_ID, TEXT_VOCAB_SIZE } from './text_decoder_runtime.js';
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

  // 6. applyVerticalDewarpToRgba (flat page skipped with zero drift + curved page dewarped)
  {
    const w = 320;
    const h = 320;
    const flatGray = makeSyntheticStaffGray(w, h, { sideways: false });
    const flatRgba = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      flatRgba[i * 4] = flatGray[i];
      flatRgba[i * 4 + 1] = flatGray[i];
      flatRgba[i * 4 + 2] = flatGray[i];
      flatRgba[i * 4 + 3] = 255;
    }
    const flatRes = applyVerticalDewarpToRgba(flatRgba, w, h);
    assert.equal(flatRes.skipped, true, 'Flat RGBA page must be auto-skipped');
    assert.strictEqual(flatRes.rgba, flatRgba, 'Skipped RGBA must return original buffer untouched');

    // Curved synthetic staves: yShift(x) = 8 * sin(pi * x / w)
    const curvedRgba = new Uint8ClampedArray(w * h * 4).fill(248);
    for (let i = 0; i < w * h; i++) curvedRgba[i * 4 + 3] = 255;
    for (let s = 0; s < 4; s++) {
      const yBase = 48 + s * 64;
      for (let line = 0; line < 5; line++) {
        for (let x = 20; x < w - 20; x++) {
          const dy = Math.round(7.0 * Math.sin((Math.PI * x) / w));
          const y = yBase + line * 6 + dy;
          if (y >= 0 && y < h) {
            const p = (y * w + x) * 4;
            curvedRgba[p] = 20;
            curvedRgba[p + 1] = 20;
            curvedRgba[p + 2] = 20;
          }
        }
      }
    }
    const curvedRes = applyVerticalDewarpToRgba(curvedRgba, w, h);
    assert.equal(curvedRes.skipped, false, `Curved RGBA page should be dewarped (p2p=${curvedRes.peakToPeakPx})`);
    assert.equal(curvedRes.rgba.length, curvedRgba.length);
    console.log(`[PASS] Test 6: applyVerticalDewarpToRgba (flat skipped, curved dewarped p2p=${curvedRes.peakToPeakPx}px)`);
  }

  // 7. <schema:full> Page-1 <score_meta> + clef/key/time header carryover
  {
    const page1 =
      '<schema:full> <score_meta> <title> Sonata in G </text_span> </score_meta> ' +
      '<sys> clef-G-2 key+1 time-4-4 quarter G 4 bar';
    const tail1 = extractPageTailState(page1);
    assert.equal(tail1[0], '<score_meta>', 'Page 1 tailState must capture leading <score_meta>');
    assert.ok(tail1.includes('</score_meta>'), 'Page 1 tailState must include </score_meta>');
    assert.ok(tail1.includes('time-4-4'), 'Page 1 tailState must capture active time-4-4');

    const page2 = '<schema:full> <sys> clef-G-2 key+1 quarter A 4 bar';
    const page2Carried = applyCrossPageHeaderCarryover(page2, tail1);
    assert.ok(
      page2Carried.startsWith('<schema:full> <score_meta> <title> Sonata in G </text_span> </score_meta> <sys>'),
      `Page 2 must deterministically carry Page-1 <score_meta> after <schema:full>, got: ${page2Carried}`,
    );
    assert.ok(
      page2Carried.includes('clef-G-2 key+1 time-4-4 quarter A 4 bar'),
      `Page 2 must carry missing time-4-4, got: ${page2Carried}`,
    );

    const stitched2 = stitchBekernFullPages([page1, page2Carried]);
    assert.equal((stitched2.match(/<schema:full>/g) || []).length, 1);
    assert.equal((stitched2.match(/<score_meta>/g) || []).length, 1);
    assert.ok(stitched2.includes('<sys> clef-G-2 key+1 time-4-4 quarter A 4 bar'));
    console.log('[PASS] Test 7: <schema:full> Page-1 <score_meta> + clef/key/time carryover & stitch parity');
  }

  // 8. WebUI-P1 lazy text_decoder manifest resolution & zero-overhead no-op + hydration
  {
    const liveManifest = JSON.parse(
      fs.readFileSync(path.join(__dirname, 'models', 'exp_l5c_200', 'manifest.json'), 'utf8'),
    );
    assert.equal(
      resolveManifestTextDecoderFile(liveManifest, { entry: liveManifest.targets.webgpu }),
      null,
      'exp_l5c_200 manifest without text_decoder must resolve to null (zero-overhead no-op)',
    );
    assert.equal(
      resolveManifestTextDecoderFile(
        { targets: { webgpu: { text_decoder_file: 'webgpu/text_decoder_step.onnx' } } },
        { entry: { text_decoder_file: 'webgpu/text_decoder_step.onnx' } },
      ),
      'webgpu/text_decoder_step.onnx',
    );

    // Zero-overhead no-op when no empty Layer-3 spans exist
    let loaderCalls = 0;
    const noopRes = await hydrateLayer3TextSpans({
      tokens: ['<schema:full>', 'clef-G-2', 'quarter', 'C', '4', 'bar'],
      getTextDecoderSession: async () => {
        loaderCalls += 1;
        return null;
      },
    });
    assert.equal(noopRes.hydratedSpans, 0);
    assert.equal(loaderCalls, 0, 'Must never lazily load text_decoder when no Layer-3 open spans exist');

    // Hydrate an empty <tempo> </text_span> span with a mock text_decoder session & verify 0 KV leaks
    let liveTensors = 0;
    class MockTensor {
      constructor(type, data, dims) {
        this.type = type;
        this.data = data;
        this.dims = dims;
        this.disposed = false;
        liveTensors += 1;
      }
      async getData() {
        return this.data;
      }
      dispose() {
        if (!this.disposed) {
          this.disposed = true;
          liveTensors -= 1;
        }
      }
    }
    const mockOrt = { Tensor: MockTensor };
    const crossK0 = new MockTensor('float32', new Float32Array(4), [1, 1, 2, 2]);
    const crossV0 = new MockTensor('float32', new Float32Array(4), [1, 1, 2, 2]);
    const targetBytes = [...Buffer.from('Allegro', 'utf8'), TEXT_EOS_ID];
    let stepIdx = 0;
    const mockTextSession = {
      async run() {
        const logits = new Float32Array(TEXT_VOCAB_SIZE).fill(-5);
        const tok = targetBytes[Math.min(stepIdx++, targetBytes.length - 1)];
        logits[tok] = 10;
        return {
          text_logits: new MockTensor('float32', logits, [1, 1, TEXT_VOCAB_SIZE]),
          present_k_0: new MockTensor('float32', new Float32Array(2), [1, 1, 1, 2]),
          present_v_0: new MockTensor('float32', new Float32Array(2), [1, 1, 1, 2]),
        };
      },
    };
    const hyd = await hydrateLayer3TextSpans({
      tokens: ['<schema:full>', '<tempo>', '</text_span>', 'clef-G-2', 'quarter', 'C', '4', 'bar'],
      ort: mockOrt,
      getTextDecoderSession: async () => {
        loaderCalls += 1;
        return mockTextSession;
      },
      encOutputs: { cross_k_0: crossK0, cross_v_0: crossV0 },
      nLayers: 1,
      nKvHeads: 1,
      headDim: 2,
    });
    assert.equal(loaderCalls, 1, 'text_decoder must be lazily loaded once');
    assert.equal(hyd.hydratedSpans, 1);
    assert.equal(hyd.tokens.join(' '), '<schema:full> <tempo> Allegro </text_span> clef-G-2 quarter C 4 bar');
    assert.equal(crossK0.disposed, false, 'Must never dispose caller crossK');
    assert.equal(crossV0.disposed, false, 'Must never dispose caller crossV');
    assert.equal(liveTensors, 2, 'Zero KV/intermediate tensor leaks (only caller crossK0/crossV0 remain)');
    crossK0.dispose();
    crossV0.dispose();
    console.log('[PASS] Test 8: WebUI-P1 lazy text_decoder resolution, zero-overhead no-op & zero-leak hydration');
  }

  // 9. stitchBekernFullPages strips <schema:full> / <score_meta> on pages >= 1 regardless of Page 1
  //    AND recovers cleanly from an unclosed <score_meta> (advancing to next <sys> or dropping truncated meta)
  {
    const legacyP1 = 'clef-G-2 key+0 time-4-4 quarter C 4 bar';
    const fullP2 = '<schema:full> <score_meta> <title> Dup </text_span> </score_meta> <sys> quarter D 4 bar';
    const unclosedP3 = '<schema:full> <score_meta> <title> Truncated <sys> quarter E 4 bar';
    const pureTruncP4 = '<schema:full> <score_meta> <title> OnlyMetaNoSys';
    const res = stitchBekernFullPages([legacyP1, fullP2, unclosedP3, pureTruncP4]);
    assert.ok(!res.includes('<schema:full>'), 'Page >= 1 <schema:full> must be stripped even when Page 1 lacks it');
    assert.ok(!res.includes('<score_meta>'), 'Both closed and unclosed <score_meta> on pages >= 1 must be stripped');
    assert.equal(res, 'clef-G-2 key+0 time-4-4 quarter C 4 bar <sys> quarter D 4 bar <sys> quarter E 4 bar');
    console.log('[PASS] Test 9: stitchBekernFullPages strips page >= 1 headers & handles unclosed <score_meta>');
  }

  console.log('ALL orientation TESTS PASSED (9/9)');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
