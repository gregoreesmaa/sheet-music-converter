import assert from 'node:assert/strict';
import {
  selectV2Target,
  runV2DynamicDecodeLoop,
  runV2NpuStaticDecodeLoop,
  computeAreaBudgetDims,
  computeSafeWebGpuMaxDim,
  assertQuantSupported,
  npuHostRouteAndPool,
  copyFp16RawBits,
  detectRepetitionLoop,
} from './v2_runtime.js';
import {
  WORKER_STAGES,
  formatStageMessage,
  buildStagePayload,
} from './stage_log.js';
import {
  detectWebNnNpu,
  buildOrtExecutionProvider,
} from './worker.js';

// ---------------------------------------------------------------------------
// Minimal Mock ORT Tensor (tracks GPU-resident KV getData() calls!)
// ---------------------------------------------------------------------------

class MockTensor {
  constructor(type, data, dims, { gpuResident = false, onGetData = null } = {}) {
    this.type = type;
    this.dims = dims.slice();
    this.gpuResident = gpuResident;
    this._data = data;
    this._onGetData = onGetData;
    this.disposed = false;
  }

  get data() {
    if (this.gpuResident) {
      throw new Error('Forbidden synchronous .data access on GPU-resident KV tensor!');
    }
    return this._data;
  }

  async getData() {
    if (this._onGetData) this._onGetData(this);
    if (this.gpuResident) {
      throw new Error('Forbidden getData() call on GPU-resident KV tensor!');
    }
    return this._data;
  }

  dispose() {
    this.disposed = true;
  }
}

const mockOrt = {
  Tensor: class extends MockTensor {
    constructor(type, data, dims) {
      super(type, data, dims, { gpuResident: false });
    }
  },
};

// Minimal FSA mock verifying clone / selectNextToken / step integration.
class MockFsa {
  constructor(vocabSize) {
    this.vocabSize = vocabSize;
    this.history = [];
  }
  reset() {
    this.history = [];
  }
  clone() {
    const c = new MockFsa(this.vocabSize);
    c.history = this.history.slice();
    return c;
  }
  selectNextToken(logitsData, vocabSize, offset = 0) {
    let best = 0;
    let bestVal = -Infinity;
    for (let i = 0; i < vocabSize; i++) {
      const v = logitsData[offset + i];
      if (v > bestVal) {
        bestVal = v;
        best = i;
      }
    }
    return best;
  }
  step(id) {
    this.history.push(id);
  }
}

function makeOneHotLogits(vocabSize, tokenSeq) {
  const T = tokenSeq.length;
  const arr = new Float32Array(T * vocabSize);
  for (let t = 0; t < T; t++) {
    arr[t * vocabSize + tokenSeq[t]] = 10.0;
  }
  return new MockTensor('float32', arr, [1, T, vocabSize]);
}

// ---------------------------------------------------------------------------
// Test 1: selectV2Target across all capability combos & explicit overrides
// ---------------------------------------------------------------------------

function testSelectV2Target() {
  const manifest = {
    schema_version: 2,
    arch: 'uni_omr_v2',
    targets: {
      webgpu: {
        target: 'webgpu',
        encoder_file: 'webgpu/uni_omr_v2_encoder.onnx',
        decoder_file: 'webgpu/uni_omr_v2_decoder.onnx',
        quant_format: 'int4_matmul_nbits_b32',
        kv_mode: 'dynamic_slice',
        mtp_k: 4,
      },
      webgpu_fp16: {
        target: 'webgpu',
        encoder_file: 'webgpu_fp16/uni_omr_v2_encoder.onnx',
        decoder_file: 'webgpu_fp16/uni_omr_v2_decoder.onnx',
        quant_format: 'fp16_mixed',
        kv_mode: 'dynamic_slice',
        mtp_k: 4,
      },
      npu: {
        target: 'npu',
        encoder_file: 'npu/uni_omr_v2_encoder.onnx',
        decoder_file: 'npu/uni_omr_v2_decoder.onnx',
        quant_format: 'int8_dequantize_linear',
        kv_mode: 'static_ring_buffer',
        static_hw: [1280, 960],
        static_k_mem: 2048,
        static_dec_t: 1,
        kv_max_len: 2048,
        mtp_k: 4,
      },
      cpu: {
        target: 'cpu',
        encoder_file: 'cpu/uni_omr_v2_encoder.onnx',
        decoder_file: 'cpu/uni_omr_v2_decoder.onnx',
        quant_format: 'int8_dynamic_quint8',
        kv_mode: 'dynamic_slice',
        mtp_k: 4,
      },
    },
  };

  // 1a. WebGPU + shaderF16 -> selects FP16 WebGPU variant
  const rWgF16 = selectV2Target(manifest, { webgpu: true, shaderF16: true, webnn: true, wasm: true });
  assert.equal(rWgF16.target, 'webgpu');
  assert.equal(rWgF16.executionProvider, 'webgpu');
  assert.equal(rWgF16.useFp16, true);
  assert.equal(rWgF16.precision, 'fp16');
  assert.equal(rWgF16.encoderFile, 'webgpu_fp16/uni_omr_v2_encoder.onnx');

  // 1b. WebGPU without shaderF16 -> P1-5: the int4 base entry is barred from
  // auto-select (known-broken MatMulNBits on all real clients), so auto falls
  // through to CPU/WASM even though fp16 files exist (they need shaderF16).
  const rWgInt4 = selectV2Target(manifest, { webgpu: true, shaderF16: false, webnn: true, wasm: true });
  assert.equal(rWgInt4.target, 'cpu');
  assert.equal(rWgInt4.executionProvider, 'wasm');
  assert.equal(rWgInt4.encoderFile, 'cpu/uni_omr_v2_encoder.onnx');

  // 1c. WebNN-only (no WebGPU) -> selects NPU static ring-buffer target
  const rNpu = selectV2Target(manifest, { webgpu: false, shaderF16: false, webnn: true, wasm: true });
  assert.equal(rNpu.target, 'npu');
  assert.equal(rNpu.executionProvider, 'webnn');
  assert.equal(rNpu.kvMode, 'static_ring_buffer');
  assert.equal(rNpu.kvMaxLen, 2048);

  // 1d. WASM-only -> selects CPU fallback
  const rCpu = selectV2Target(manifest, { webgpu: false, shaderF16: false, webnn: false, wasm: true });
  assert.equal(rCpu.target, 'cpu');
  assert.equal(rCpu.executionProvider, 'wasm');
  assert.equal(rCpu.kvMode, 'dynamic_slice');

  // 1e. Explicit overrides ('npu', 'cpu', 'webgpu')
  const rForceNpu = selectV2Target(manifest, { webgpu: true, shaderF16: true, webnn: true }, 'npu');
  assert.equal(rForceNpu.target, 'npu');
  assert.equal(rForceNpu.executionProvider, 'webnn');

  const rForceCpu = selectV2Target(manifest, { webgpu: true, shaderF16: true, webnn: true }, 'cpu');
  assert.equal(rForceCpu.target, 'cpu');
  assert.equal(rForceCpu.executionProvider, 'wasm');

  const rForceWasmAlias = selectV2Target(manifest, { webgpu: true, shaderF16: true }, 'wasm');
  assert.equal(rForceWasmAlias.target, 'cpu');

  // 1f. Inline fp16_encoder_file on `targets.webgpu` without separate `webgpu_fp16` key
  const inlineFp16Manifest = {
    targets: {
      webgpu: {
        target: 'webgpu',
        encoder_file: 'webgpu/enc_int4.onnx',
        decoder_file: 'webgpu/dec_int4.onnx',
        fp16_encoder_file: 'webgpu/enc_fp16.onnx',
        fp16_decoder_file: 'webgpu/dec_fp16.onnx',
        quant_format: 'int4_matmul_nbits_b32',
        kv_mode: 'dynamic_slice',
      },
      cpu: manifest.targets.cpu,
    },
  };
  const rInlineF16 = selectV2Target(inlineFp16Manifest, { webgpu: true, shaderF16: true });
  assert.equal(rInlineF16.useFp16, true);
  assert.equal(rInlineF16.encoderFile, 'webgpu/enc_fp16.onnx');

  console.log('[PASS] Test 1: selectV2Target (webgpu+f16, webgpu-int4, webnn-only, wasm-only, overrides)');
}

// ---------------------------------------------------------------------------
// Test 2: runV2DynamicDecodeLoop (0 KV getData, exact step_pos rewind,
//         All-T MTP-4 draft indexing at acceptedCount - 1, 0 T=1 fallbacks!)
// ---------------------------------------------------------------------------

async function testDynamicDecodeLoop() {
  const VOCAB = 16;
  const BOS = 14;
  const EOS = 15;
  const LAYERS = 2;
  const KV_HEADS = 2;
  const HEAD_DIM = 8;

  let kvGetDataCalls = 0;
  const onKvGetData = () => {
    kvGetDataCalls += 1;
  };

  // GPU-resident cross-KV tensors
  const crossKv = {};
  for (let i = 0; i < LAYERS; i++) {
    crossKv[`cross_k_${i}`] = new MockTensor('float32', null, [1, KV_HEADS, 6, HEAD_DIM], {
      gpuResident: true,
      onGetData: onKvGetData,
    });
    crossKv[`cross_v_${i}`] = new MockTensor('float32', null, [1, KV_HEADS, 6, HEAD_DIM], {
      gpuResident: true,
      onGetData: onKvGetData,
    });
  }

  // Scripted 4-step MTP-4 scenario:
  //   Step 0 (Prefill BOS, T=1, step_pos=0):
  //     logits[0] = 1
  //     mtp[0..2] at pos 0 -> drafts [2, 3, 4]
  //   Step 1 (Verify [1, 2, 3, 4], T=4, step_pos=1):
  //     logits = [2, 9, 8, 7] -> v0=2 matches d1=2, v1=9 != d2=3 -> PARTIAL ACCEPT (acceptedCount=2)!
  //     Accepted tokens so far: [1, 2, 9], acceptedLen = 1 + 2 = 3 (present_k len was 1+4=5!).
  //     All-T MTP at index `acceptedCount - 1 = 1` gives drafts [10, 11, 12]
  //     (while index 0, 2, 3 have distinct decoy drafts to prove exact index=1 is read!).
  //   Step 2 (Verify [9, 10, 11, 12], T=4, step_pos=3 — REWOUND from past_k len 5!):
  //     logits = [10, 11, 12, 13] -> ALL 3 DRAFTS MATCH + bonus 13 (acceptedCount=4)!
  //     Accepted tokens so far: [1, 2, 9, 10, 11, 12, 13], acceptedLen = 3 + 4 = 7.
  //     All-T MTP at index `acceptedCount - 1 = 3` gives drafts [5, 6, 7].
  //   Step 3 (Verify [13, 5, 6, 7], T=4, step_pos=7):
  //     logits = [5, EOS, 1, 1] -> v0=5 matches d1=5, v1=EOS -> STOP!
  //     Final tokens: [1, 2, 9, 10, 11, 12, 13, 5]
  const trace = [];
  const decoderSession = {
    async run(feeds) {
      const stepIdx = trace.length;
      const tokenIds = Array.from(feeds.token_ids.data, (x) => Number(x));
      const stepPos = Number(feeds.step_pos.data[0]);
      const pastLen = feeds.past_k_0.dims[2];
      trace.push({ stepIdx, tokenIds, stepPos, pastLen });

      const T = tokenIds.length;
      const presentLen = stepPos + T;

      let logits;
      let mtp0;
      let mtp1;
      let mtp2;

      if (stepIdx === 0) {
        assert.deepEqual(tokenIds, [BOS]);
        assert.equal(stepPos, 0);
        logits = makeOneHotLogits(VOCAB, [1]);
        mtp0 = makeOneHotLogits(VOCAB, [2]);
        mtp1 = makeOneHotLogits(VOCAB, [3]);
        mtp2 = makeOneHotLogits(VOCAB, [4]);
      } else if (stepIdx === 1) {
        assert.deepEqual(tokenIds, [1, 2, 3, 4]);
        assert.equal(stepPos, 1);
        assert.equal(pastLen, 1);
        // Partial accept: v0=2 (matches), v1=9 (mismatch vs d2=3) -> acceptedCount=2, draft index=1
        logits = makeOneHotLogits(VOCAB, [2, 9, 8, 7]);
        // Put distinct decoys at indices 0, 2, 3; real drafts [10, 11, 12] ONLY at index 1!
        mtp0 = makeOneHotLogits(VOCAB, [0, 10, 0, 0]);
        mtp1 = makeOneHotLogits(VOCAB, [0, 11, 0, 0]);
        mtp2 = makeOneHotLogits(VOCAB, [0, 12, 0, 0]);
      } else if (stepIdx === 2) {
        // Must have immediately used All-T drafts [10, 11, 12] (NO T=1 fallback!)
        // AND must have passed step_pos=3 while past_k still has GPU length 5 (zero-copy rewind!)
        assert.deepEqual(tokenIds, [9, 10, 11, 12]);
        assert.equal(stepPos, 3);
        assert.equal(pastLen, 5, 'past_k must stay unsliced on GPU (len=5) while step_pos rewinds to 3');
        logits = makeOneHotLogits(VOCAB, [10, 11, 12, 13]);
        // All 4 accepted -> draft index = 3
        mtp0 = makeOneHotLogits(VOCAB, [0, 0, 0, 5]);
        mtp1 = makeOneHotLogits(VOCAB, [0, 0, 0, 6]);
        mtp2 = makeOneHotLogits(VOCAB, [0, 0, 0, 7]);
      } else if (stepIdx === 3) {
        assert.deepEqual(tokenIds, [13, 5, 6, 7]);
        assert.equal(stepPos, 7);
        assert.equal(pastLen, 7);
        logits = makeOneHotLogits(VOCAB, [5, EOS, 1, 1]);
        mtp0 = makeOneHotLogits(VOCAB, [0, 0, 0, 0]);
        mtp1 = makeOneHotLogits(VOCAB, [0, 0, 0, 0]);
        mtp2 = makeOneHotLogits(VOCAB, [0, 0, 0, 0]);
      } else {
        throw new Error(`Unexpected extra decode step ${stepIdx}`);
      }

      const out = {
        logits,
        mtp_logits_0: mtp0,
        mtp_logits_1: mtp1,
        mtp_logits_2: mtp2,
      };
      for (let i = 0; i < LAYERS; i++) {
        out[`present_k_${i}`] = new MockTensor('float32', null, [1, KV_HEADS, presentLen, HEAD_DIM], {
          gpuResident: true,
          onGetData: onKvGetData,
        });
        out[`present_v_${i}`] = new MockTensor('float32', null, [1, KV_HEADS, presentLen, HEAD_DIM], {
          gpuResident: true,
          onGetData: onKvGetData,
        });
      }
      return out;
    },
  };

  const fsa = new MockFsa(VOCAB);
  const res = await runV2DynamicDecodeLoop({
    decoderSession,
    crossKv,
    bosId: BOS,
    eosId: EOS,
    maxTokens: 64,
    mtpK: 4,
    fsa,
    ort: mockOrt,
  });

  assert.equal(kvGetDataCalls, 0, 'MUST have 0 getData() calls on GPU-resident KV tensors');
  assert.equal(res.t1FallbackSteps, 0, 'MUST have 0 T=1 fallback steps after partial accept');
  assert.equal(res.hitEos, true);
  assert.equal(res.steps, 4);
  assert.deepEqual(res.tokenIds, [1, 2, 9, 10, 11, 12, 13, 5]);
  assert.deepEqual(fsa.history, [1, 2, 9, 10, 11, 12, 13, 5, EOS]);
  // Verify step 2 rewound step_pos from pastLen=5 to stepPos=3
  assert.equal(trace[2].pastLen, 5);
  assert.equal(trace[2].stepPos, 3);

  console.log(
    `[PASS] Test 2: runV2DynamicDecodeLoop (0 KV getData calls, 0 T=1 fallbacks, exact step_pos rewind 5->3, All-T draft idx=1 & 3, ${res.steps} steps -> ${res.tokenIds.length} tokens)`,
  );
}

// ---------------------------------------------------------------------------
// Test 3: runV2NpuStaticDecodeLoop (100% constant KV shapes + clean <eos> stop)
// ---------------------------------------------------------------------------

async function testNpuStaticDecodeLoop() {
  const VOCAB = 16;
  const BOS = 14;
  const EOS = 15;
  const LAYERS = 2;
  const KV_HEADS = 2;
  const HEAD_DIM = 8;
  const KV_MAX_LEN = 32;

  const expectedKvDims = [1, KV_HEADS, KV_MAX_LEN, HEAD_DIM];
  const crossKv = {};
  for (let i = 0; i < LAYERS; i++) {
    crossKv[`cross_k_${i}`] = new MockTensor('float32', new Float32Array(KV_HEADS * 16 * HEAD_DIM), [1, KV_HEADS, 16, HEAD_DIM]);
    crossKv[`cross_v_${i}`] = new MockTensor('float32', new Float32Array(KV_HEADS * 16 * HEAD_DIM), [1, KV_HEADS, 16, HEAD_DIM]);
  }

  const emitted = [3, 7, 11, 4, EOS];
  const seenStepPos = [];
  const seenKvShapes = [];

  const decoderSession = {
    async run(feeds) {
      const idx = seenStepPos.length;
      assert.deepEqual(feeds.token_ids.dims, [1, 1], 'NPU token_ids shape must stay constant [1, 1]');
      assert.deepEqual(feeds.step_pos.dims, [1], 'NPU step_pos shape must stay constant [1]');
      for (let i = 0; i < LAYERS; i++) {
        assert.deepEqual(feeds[`past_k_${i}`].dims, expectedKvDims);
        assert.deepEqual(feeds[`past_v_${i}`].dims, expectedKvDims);
      }
      seenStepPos.push(Number(feeds.step_pos.data[0]));
      seenKvShapes.push(feeds.past_k_0.dims.slice());

      const out = {
        logits: makeOneHotLogits(VOCAB, [emitted[idx]]),
      };
      for (let i = 0; i < LAYERS; i++) {
        // Static ring buffer outputs keep exact same shape [1, KV_HEADS, KV_MAX_LEN, HEAD_DIM].
        out[`present_k_${i}`] = new MockTensor(
          'float32',
          new Float32Array(KV_HEADS * KV_MAX_LEN * HEAD_DIM),
          expectedKvDims,
        );
        out[`present_v_${i}`] = new MockTensor(
          'float32',
          new Float32Array(KV_HEADS * KV_MAX_LEN * HEAD_DIM),
          expectedKvDims,
        );
      }
      return out;
    },
  };

  const fsa = new MockFsa(VOCAB);
  const res = await runV2NpuStaticDecodeLoop({
    decoderSession,
    crossKv,
    kvMaxLen: KV_MAX_LEN,
    nKvHeads: KV_HEADS,
    headDim: HEAD_DIM,
    nDecLayers: LAYERS,
    bosId: BOS,
    eosId: EOS,
    maxTokens: 64,
    fsa,
    ort: mockOrt,
  });

  assert.equal(res.hitEos, true);
  assert.equal(res.steps, 5);
  assert.deepEqual(res.tokenIds, [3, 7, 11, 4]);
  assert.deepEqual(seenStepPos, [0, 1, 2, 3, 4]);
  for (const shp of seenKvShapes) {
    assert.deepEqual(shp, expectedKvDims);
  }

  console.log(
    `[PASS] Test 3: runV2NpuStaticDecodeLoop (constant ${JSON.stringify(expectedKvDims)} across ${res.steps} steps, clean <eos> stop)`,
  );
}

// ---------------------------------------------------------------------------
// Test 4: P0-1 shaderF16 selection regressions (Track A)
//   - shaderF16=true selects webgpu_fp16 when present (fp16 reachable in auto)
//   - shaderF16=false NEVER selects an fp16 graph as fp16: an fp16-only base
//     entry falls through to webgpu_int4 (or stays int4), never useFp16=true
//   - explicit ?backend=webgpu_fp16 force path works even with no caps
// ---------------------------------------------------------------------------

function testShaderF16Selection() {
  // Manifest where the BASE webgpu entry itself is fp16 (no separate key).
  const fp16BaseManifest = {
    targets: {
      webgpu: {
        target: 'webgpu',
        encoder_file: 'webgpu/enc_fp16.onnx',
        decoder_file: 'webgpu/dec_fp16.onnx',
        quant_format: 'fp16_mixed',
        kv_mode: 'dynamic_slice',
        mtp_k: 4,
      },
      webgpu_int4: {
        target: 'webgpu',
        encoder_file: 'webgpu_int4/enc_int4.onnx',
        decoder_file: 'webgpu_int4/dec_int4.onnx',
        quant_format: 'int4_sym_b64',
        kv_mode: 'dynamic_slice',
        mtp_k: 4,
      },
      cpu: {
        target: 'cpu',
        encoder_file: 'cpu/enc.onnx',
        decoder_file: 'cpu/dec.onnx',
        quant_format: 'int8_dynamic_quint8',
        kv_mode: 'dynamic_slice',
        mtp_k: 1,
      },
    },
  };

  // 4a. shaderF16=true + fp16 base (no fp16 key): base selected AS fp16.
  const rF16 = selectV2Target(fp16BaseManifest, { webgpu: true, shaderF16: true });
  assert.equal(rF16.target, 'webgpu');
  assert.equal(rF16.useFp16, true);
  assert.equal(rF16.precision, 'fp16');
  assert.equal(rF16.encoderFile, 'webgpu/enc_fp16.onnx');

  // 4b. shaderF16=false + fp16-only base + int4 fallback: MUST pick int4,
  // never the fp16 graph (the pre-fix call site always behaved as false,
  // so this pins the no-fp16-without-flag invariant).
  const rNoF16 = selectV2Target(fp16BaseManifest, { webgpu: true, shaderF16: false });
  assert.equal(rNoF16.target, 'webgpu');
  assert.equal(rNoF16.useFp16, false);
  assert.equal(rNoF16.precision, 'int4');
  assert.equal(rNoF16.encoderFile, 'webgpu_int4/enc_int4.onnx');
  assert.ok(!String(rNoF16.encoderFile).includes('fp16'), 'int4 pick must not reference an fp16 file');

  // 4b-asym. Legacy asymmetric webgpu_int4 MUST be barred on auto-select -> cpu.
  const asymFallbackManifest = {
    targets: {
      webgpu: fp16BaseManifest.targets.webgpu,
      webgpu_int4: {
        ...fp16BaseManifest.targets.webgpu_int4,
        quant_format: 'int4_matmul_nbits_b32',
      },
      cpu: fp16BaseManifest.targets.cpu,
    },
  };
  const rAsymBlocked = selectV2Target(asymFallbackManifest, { webgpu: true, shaderF16: false });
  assert.equal(rAsymBlocked.target, 'cpu', 'Asymmetric webgpu_int4 must be barred on auto-select');

  // 4c. Inline fp16 files on an int4 base: flag off -> int4 files, flag on -> fp16 files.
  const inlineManifest = {
    targets: {
      webgpu: {
        target: 'webgpu',
        encoder_file: 'webgpu/enc_int4.onnx',
        decoder_file: 'webgpu/dec_int4.onnx',
        fp16_encoder_file: 'webgpu/enc_fp16.onnx',
        fp16_decoder_file: 'webgpu/dec_fp16.onnx',
        quant_format: 'int4_matmul_nbits_b32',
        kv_mode: 'dynamic_slice',
      },
      cpu: fp16BaseManifest.targets.cpu,
    },
  };
  // P1-5: flag off serves neither the int4 base files (barred from auto) nor
  // the fp16 files (need shaderF16) -> CPU/WASM, never int4-on-webgpu.
  const rInlineOff = selectV2Target(inlineManifest, { webgpu: true, shaderF16: false });
  assert.equal(rInlineOff.target, 'cpu');
  assert.equal(rInlineOff.encoderFile, 'cpu/enc.onnx');
  const rInlineOn = selectV2Target(inlineManifest, { webgpu: true, shaderF16: true });
  assert.equal(rInlineOn.useFp16, true);
  assert.equal(rInlineOn.encoderFile, 'webgpu/enc_fp16.onnx');

  // 4d. Explicit webgpu_fp16 force (?backend=webgpu_fp16) works with zero caps.
  const forced = selectV2Target(fp16BaseManifest, { webgpu: false, shaderF16: false }, 'webgpu_fp16');
  assert.equal(forced.useFp16, true);
  assert.equal(forced.precision, 'fp16');

  console.log('[PASS] Test 4: shaderF16 selection (fp16 reachable w/ flag, int4 fallback w/o, force path intact)');
}

// ---------------------------------------------------------------------------
// Test 5: P0-2 stage-telemetry payload shapes (Track A)
// ---------------------------------------------------------------------------

function testStagePayloads() {
  assert.deepEqual(WORKER_STAGES, ['ort-import', 'selectV2Target', 'session-create', 'warmup', 'first-encode', 'first-decode']);

  const ort = buildStagePayload('ort-import', { ok: true, ms: 12 });
  assert.equal(ort.level, 'info');
  assert.equal(ort.src, 'worker');
  assert.ok(ort.msg.includes('stage=ort-import') && ort.msg.includes('ok=true') && ort.msg.includes('ms=12'));
  assert.deepEqual(ort.extra, { stage: 'ort-import', ok: true, ms: 12 });

  const sel = buildStagePayload('selectV2Target', {
    target: 'webgpu',
    quantFormat: 'fp16_mixed',
    precision: 'fp16',
    encoderFile: 'webgpu_fp16/enc.onnx',
    shaderF16: true,
    caps: { webgpu: true, shaderF16: true },
  });
  assert.ok(sel.msg.includes('stage=selectV2Target'));
  assert.equal(sel.extra.target, 'webgpu');
  assert.equal(sel.extra.quantFormat, 'fp16_mixed');
  assert.equal(sel.extra.precision, 'fp16');
  assert.equal(sel.extra.encoderFile, 'webgpu_fp16/enc.onnx');
  assert.equal(sel.extra.shaderF16, true);

  const sess = buildStagePayload('session-create', { ok: true, tag: 'encoder', provider: 'webgpu', ms: 345 });
  assert.ok(sess.msg.includes('tag=encoder') && sess.msg.includes('provider=webgpu'));
  assert.equal(sess.extra.tag, 'encoder');

  const wu = buildStagePayload('warmup', { ok: false, provider: 'webgpu', ms: 7, error: 'boom' });
  assert.ok(wu.msg.includes('ok=false') && wu.msg.includes('error=boom'));

  const fe = buildStagePayload('first-encode', { ok: true, provider: 'webgpu', ms: 420, nMem: 5146 });
  assert.ok(fe.msg.includes('stage=first-encode') && fe.msg.includes('nMem=5146'));
  assert.equal(fe.extra.nMem, 5146);

  const fd = buildStagePayload('first-decode', { ok: true, provider: 'webgpu', ms: 900, tokens: 128, tokPerSec: 142.2, nMem: 5146 });
  assert.ok(fd.msg.includes('stage=first-decode') && fd.msg.includes('tokens=128'));
  assert.equal(fd.extra.tokens, 128);

  // Nested objects (caps) stay out of the flat msg line but ride along in extra.
  assert.equal(sel.msg, 'stage=selectV2Target target=webgpu quantFormat=fp16_mixed precision=fp16 encoderFile=webgpu_fp16/enc.onnx shaderF16=true');
  assert.deepEqual(sel.extra.caps, { webgpu: true, shaderF16: true });

  assert.equal(formatStageMessage('warmup', { ok: true }), 'stage=warmup ok=true');

  console.log('[PASS] Test 5: stage-telemetry payload shapes (6 stages + select fields)');
}

// ---------------------------------------------------------------------------
// Run all tests
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Test 6: P1-5 int4 disposition (real iter14/iter15 manifest shapes)
//   - auto NEVER yields int4-on-webgpu (legacy key, flagged entry, or
//     int4-under-`webgpu` alike): WebGPU-capable clients fall to cpu/WASM
//   - explicit ?backend=webgpu force path still reaches the legacy int4
//     files (ORT-bump re-test); ?backend=webgpu_fp16 force reaches fp16
// ---------------------------------------------------------------------------

function testInt4Disposition() {
  const int4Entry = (dir) => ({
    target: 'webgpu',
    unsupported: ['webgpu'],
    encoder_file: `${dir}/uni_omr_v2_encoder.onnx`,
    decoder_file: `${dir}/uni_omr_v2_decoder.onnx`,
    quant_format: 'int4_matmul_nbits_b32',
    kv_mode: 'dynamic_slice',
    mtp_k: 4,
  });
  const cpuEntry = {
    target: 'cpu',
    encoder_file: 'cpu/uni_omr_v2_encoder.onnx',
    decoder_file: 'cpu/uni_omr_v2_decoder.onnx',
    quant_format: 'int8_dynamic_quint8',
    kv_mode: 'dynamic_slice',
    mtp_k: 4,
  };
  const fp16Entry = {
    target: 'webgpu',
    encoder_file: 'webgpu_fp16/uni_omr_v2_encoder.onnx',
    decoder_file: 'webgpu_fp16/uni_omr_v2_decoder.onnx',
    quant_format: 'fp16_mixed',
    kv_mode: 'dynamic_slice',
    mtp_k: 4,
  };
  // iter15 shape: relabeled legacy int4 only, no fp16 entry yet.
  const iter15 = { targets: { webgpu_legacy_broken: int4Entry('webgpu'), cpu: cpuEntry } };
  // iter14 shape: relabeled legacy int4 + fp16 entry.
  const iter14 = { targets: { webgpu_legacy_broken: int4Entry('webgpu'), cpu: cpuEntry, webgpu_fp16: fp16Entry } };

  const capsF16 = { webgpu: true, shaderF16: true, webnn: true, wasm: true };
  const capsNoF16 = { webgpu: true, shaderF16: false, webnn: true, wasm: true };

  // 6a. iter15 auto (both cap sets) -> cpu, never int4-on-webgpu.
  for (const caps of [capsF16, capsNoF16]) {
    const sel = selectV2Target(iter15, caps);
    assert.equal(sel.target, 'cpu');
    assert.equal(sel.executionProvider, 'wasm');
    assert.ok(!String(sel.encoderFile).startsWith('webgpu'), 'auto must not serve any webgpu/ file for iter15');
  }

  // 6b. iter14 auto + shaderF16 -> fp16; without -> cpu (NOT legacy int4).
  const sF16 = selectV2Target(iter14, capsF16);
  assert.equal(sF16.target, 'webgpu');
  assert.equal(sF16.precision, 'fp16');
  assert.equal(sF16.useFp16, true);
  assert.equal(sF16.encoderFile, 'webgpu_fp16/uni_omr_v2_encoder.onnx');
  const sNoF16 = selectV2Target(iter14, capsNoF16);
  assert.equal(sNoF16.target, 'cpu');
  assert.equal(sNoF16.executionProvider, 'wasm');

  // 6c. Explicit ?backend=webgpu force still reaches the legacy int4 files
  // (ORT-bump re-test artifact), even with zero WebGPU caps.
  const forced = selectV2Target(iter15, { webgpu: false, shaderF16: false }, 'webgpu');
  assert.equal(forced.target, 'webgpu');
  assert.equal(forced.precision, 'int4');
  assert.equal(forced.encoderFile, 'webgpu/uni_omr_v2_encoder.onnx');

  // 6d. Explicit ?backend=webgpu_fp16 force reaches fp16 with zero caps.
  const forcedF16 = selectV2Target(iter14, { webgpu: false, shaderF16: false }, 'webgpu_fp16');
  assert.equal(forcedF16.target, 'webgpu');
  assert.equal(forcedF16.precision, 'fp16');
  assert.equal(forcedF16.encoderFile, 'webgpu_fp16/uni_omr_v2_encoder.onnx');

  // 6e. A flagged int4 entry kept under the `webgpu` key is likewise
  // auto-barred but force-reachable (covers manifests that relabel by flag
  // instead of by key).
  const flaggedKey = { targets: { webgpu: { ...int4Entry('webgpu') }, cpu: cpuEntry } };
  const autoFlagged = selectV2Target(flaggedKey, capsNoF16);
  assert.equal(autoFlagged.target, 'cpu');
  const forceFlagged = selectV2Target(flaggedKey, capsNoF16, 'webgpu');
  assert.equal(forceFlagged.target, 'webgpu');
  assert.equal(forceFlagged.precision, 'int4');

  console.log('[PASS] Test 6: int4 disposition (auto never int4-on-webgpu, force paths intact)');
}

// ---------------------------------------------------------------------------
// Test 7: Non-KV output disposal (text_gate_prob, extra outputs),
//         cross_v_0 headDim inference under Diff/CoordKey, and online
//         repetition-loop early stopping in dynamic + NPU decode loops.
// ---------------------------------------------------------------------------

async function testDisposalAndCrossVGeometryAndLoopStop() {
  const VOCAB = 16;
  const BOS = 14;
  const EOS = 15;
  const LAYERS = 2;
  const KV_HEADS = 2;
  const HEAD_DIM = 8;

  // Diff/CoordKey cross_k_0 has packed dims [1, 4, 6, 6] != cross_v_0 [1, 2, 6, 8].
  // inferKvGeometry MUST infer nKvHeads=2 and headDim=8 from cross_v_0!
  const crossKv = {};
  for (let i = 0; i < LAYERS; i++) {
    crossKv[`cross_k_${i}`] = new MockTensor('float32', null, [1, KV_HEADS * 2, 6, 6], { gpuResident: true });
    crossKv[`cross_v_${i}`] = new MockTensor('float32', null, [1, KV_HEADS, 6, HEAD_DIM], { gpuResident: true });
  }

  // 7a. Dynamic loop: verify cross_v_0 geometry, text_gate_prob disposal, and online loop stop
  const dynDisposedGates = [];
  let dynSteps = 0;
  const dynSession = {
    async run(feeds) {
      dynSteps += 1;
      // Confirm past_k_0 was allocated with cross_v_0's (KV_HEADS=2, HEAD_DIM=8), NOT cross_k_0's (4, 6)!
      assert.equal(feeds.past_k_0.dims[1], KV_HEADS);
      assert.equal(feeds.past_k_0.dims[3], HEAD_DIM);
      const stepPos = Number(feeds.step_pos.data[0]);
      const T = feeds.token_ids.dims[1];
      const tg = new MockTensor('float32', new Float32Array(T), [1, T]);
      dynDisposedGates.push(tg);
      const out = {
        logits: makeOneHotLogits(VOCAB, Array(T).fill(3)),
        text_gate_prob: tg,
      };
      for (let i = 0; i < LAYERS; i++) {
        out[`present_k_${i}`] = new MockTensor('float32', null, [1, KV_HEADS, stepPos + T, HEAD_DIM], { gpuResident: true });
        out[`present_v_${i}`] = new MockTensor('float32', null, [1, KV_HEADS, stepPos + T, HEAD_DIM], { gpuResident: true });
      }
      return out;
    },
  };

  const dynRes = await runV2DynamicDecodeLoop({
    decoderSession: dynSession,
    crossKv,
    bosId: BOS,
    eosId: EOS,
    maxTokens: 200,
    mtpK: 1,
    fsa: null,
    ort: mockOrt,
  });
  assert.equal(dynRes.stoppedByLoop, true, 'dynamic loop must stop early on repetition loop');
  assert.ok(dynSteps <= 30, `dynamic loop should stop early (ran ${dynSteps} steps, maxTokens=200)`);
  assert.equal(dynDisposedGates.length, dynSteps);
  for (const tg of dynDisposedGates) {
    assert.equal(tg.disposed, true, 'text_gate_prob must be disposed every dynamic decode step');
  }

  // 7b. NPU static loop: verify text_gate_prob disposal + online loop stop
  const KV_MAX_LEN = 64;
  const npuDisposedGates = [];
  let npuSteps = 0;
  const npuSession = {
    async run(feeds) {
      npuSteps += 1;
      assert.equal(feeds.past_k_0.dims[1], KV_HEADS);
      assert.equal(feeds.past_k_0.dims[3], HEAD_DIM);
      const tg = new MockTensor('float32', new Float32Array(1), [1, 1]);
      npuDisposedGates.push(tg);
      const out = {
        logits: makeOneHotLogits(VOCAB, [5]),
        text_gate_prob: tg,
      };
      for (let i = 0; i < LAYERS; i++) {
        out[`present_k_${i}`] = new MockTensor('float32', new Float32Array(KV_HEADS * KV_MAX_LEN * HEAD_DIM), [1, KV_HEADS, KV_MAX_LEN, HEAD_DIM]);
        out[`present_v_${i}`] = new MockTensor('float32', new Float32Array(KV_HEADS * KV_MAX_LEN * HEAD_DIM), [1, KV_HEADS, KV_MAX_LEN, HEAD_DIM]);
      }
      return out;
    },
  };

  const npuRes = await runV2NpuStaticDecodeLoop({
    decoderSession: npuSession,
    crossKv,
    kvMaxLen: KV_MAX_LEN,
    bosId: BOS,
    eosId: EOS,
    maxTokens: 64,
    fsa: null,
    ort: mockOrt,
  });
  assert.equal(npuRes.stoppedByLoop, true, 'NPU loop must stop early on repetition loop');
  assert.ok(npuSteps <= 30, `NPU loop should stop early (ran ${npuSteps} steps, maxTokens=64)`);
  for (const tg of npuDisposedGates) {
    assert.equal(tg.disposed, true, 'text_gate_prob must be disposed every NPU decode step');
  }

  console.log(
    `[PASS] Test 7: text_gate_prob disposal + cross_v_0 Diff/CoordKey geometry + online loop stop (dyn=${dynSteps} steps, npu=${npuSteps} steps)`,
  );
}

function testAreaBudgetScaling() {
  // 1. Dense landscape 15-staff page (2480x1754) at maxDim=1536:
  //    Previously crushed to 1536x1088 (1.67M px); area-budget yields 1824x1280
  //    (2.33M px <= 2.36M px, <= 2048 max edge, mult-16, +18% vertical boost).
  const land = computeAreaBudgetDims(2480, 1754, { maxDim: 1536, maxEdge: 2048, minLongEdge: 1280 });
  assert.equal(land.targetW, 1824);
  assert.equal(land.targetH, 1280);
  assert.ok(land.targetW * land.targetH <= 1536 * 1536, 'must respect pixel area budget');
  assert.ok(Math.max(land.targetW, land.targetH) <= 2048, 'must respect maxEdge ceiling');
  assert.equal(land.targetW % 16, 0);
  assert.equal(land.targetH % 16, 0);

  // 2. Small portrait page (640x900) upscaled to minLongEdge=1280
  const small = computeAreaBudgetDims(640, 900, { maxDim: 1536, maxEdge: 2048, minLongEdge: 1280 });
  assert.equal(small.targetW, 912);
  assert.equal(small.targetH, 1280);
  assert.ok(small.targetW * small.targetH <= 1536 * 1536);

  // 3. Vector PDF A4 landscape (842x595 pt) with upscaleToBudget=true
  const pdfLand = computeAreaBudgetDims(842, 595, { maxDim: 1536, maxEdge: 2048, upscaleToBudget: true });
  assert.equal(pdfLand.targetW, 1824);
  assert.equal(pdfLand.targetH, 1280);

  // 4. Extreme panorama (4000x800) capped at maxEdge=2048
  const pano = computeAreaBudgetDims(4000, 800, { maxDim: 1536, maxEdge: 2048 });
  assert.equal(pano.targetW, 2048);
  assert.ok(pano.targetW * pano.targetH <= 1536 * 1536);

  // 5. Square (3000x3000) stays exact 1536x1536
  const sq = computeAreaBudgetDims(3000, 3000, { maxDim: 1536, maxEdge: 2048 });
  assert.equal(sq.targetW, 1536);
  assert.equal(sq.targetH, 1536);

  console.log('[PASS] Test 8: computeAreaBudgetDims (2480x1754->1824x1280, 640x900->912x1280, PDF, panorama, square)');
}

function testMultiStaffRepetitionLoop() {
  const vocab = [
    '<pad>', '<bos>', '<eos>', '<schema:full>', '<part>', '<staff-def>',
    'clef-G-2', 'key-2', 'time-4-4', '<staff>', 'bar-rest', 'bar',
    'voice-1', 'quarter', 'C', '4', 'rest',
  ];
  const id = Object.fromEntries(vocab.map((t, i) => [t, i]));

  // 15-staff Big Band header + 3 resting bars (~187 tokens total) with
  // repeated `<staff> bar-rest` and `bar-rest <staff>` cycles MUST NOT trip.
  const toks15 = [id['<schema:full>']];
  for (let s = 0; s < 15; s++) {
    toks15.push(id['<part>'], id['<staff-def>'], id['clef-G-2'], id['key-2'], id['time-4-4']);
  }
  for (let m = 0; m < 3; m++) {
    toks15.push(id['bar-rest']);
    for (let s = 1; s < 15; s++) {
      toks15.push(id['<staff>'], id['bar-rest']);
    }
    toks15.push(id['bar']);
  }
  // Check at token ~187 (and full length)
  assert.equal(detectRepetitionLoop(toks15.slice(0, 187), vocab).detected, false, '15-staff Measure 1 at token 187 must not false-positive');
  assert.equal(detectRepetitionLoop(toks15, vocab).detected, false, '15-staff 3 resting bars must not false-positive');

  // Even without <staff-def> (e.g. 40 repeated `bar-rest <staff>` pairs), must not abort below 384 tokens
  const rawRestStaff = [];
  for (let i = 0; i < 40; i++) rawRestStaff.push(id['bar-rest'], id['<staff>']);
  assert.equal(detectRepetitionLoop(rawRestStaff, vocab).detected, false, 'repeated bar-rest <staff> below 384 tokens must not abort');

  // Genuine period-1 collapse (24 identical tokens) MUST still be caught immediately
  const p1 = Array(24).fill(id['quarter']);
  assert.equal(detectRepetitionLoop(p1, vocab).detected, true, 'period-1 collapse must still abort at 24 tokens');

  // Genuine non-structural loop above 384 tokens on a 15-staff score MUST still be caught
  const genuineLoop = [...toks15];
  while (genuineLoop.length < 400) genuineLoop.push(id['quarter'], id['C'], id['4']);
  for (let i = 0; i < 40; i++) genuineLoop.push(id['quarter'], id['C'], id['4']);
  assert.equal(detectRepetitionLoop(genuineLoop, vocab).detected, true, 'genuine long note loop above 384 tokens must still abort');

  console.log('[PASS] Test 9: multi-staff detectRepetitionLoop (15-staff bar-rest <staff> safe; genuine loops still caught)');
}

function testSafeWebGpuMaxDim() {
  const GIB = 1024 * 1024 * 1024;
  const MIB = 1024 * 1024;

  // 1. Desktop RTX 4080 SUPER (2 GiB storage limit, 4 GiB buffer limit) with aniso_patch_merger=true
  const r4080 = computeSafeWebGpuMaxDim({
    backend: 'webgpu',
    requestedMaxDim: 1536,
    maxStorageBufferBindingSize: 2 * GIB,
    maxBufferSize: 4 * GIB,
    nHeads: 12,
    anisoPatchMerger: true,
    chunkedSdpaQ: null,
  });
  assert.equal(r4080.exceedsHardwareLimit, false);
  assert.ok(r4080.safeMaxNMem <= 5100, `safeMaxNMem (${r4080.safeMaxNMem}) must stay strictly below 5148 fast-zone / 6144 cliff`);
  assert.ok(r4080.attnBudgetBytes <= Math.floor(1.15 * GIB));
  assert.equal(r4080.maxDim % 16, 0);
  const land4080 = computeAreaBudgetDims(2480, 1754, { maxDim: r4080.maxDim, maxEdge: 2048, minLongEdge: Math.min(1280, r4080.maxDim) });
  assert.equal(land4080.targetW, 1280);
  assert.equal(land4080.targetH, 896);
  const estPatches = (land4080.targetW / 16) * (land4080.targetH / 8);
  assert.ok(estPatches * 0.56 <= r4080.safeMaxNMem, `estimated dense nMem (${estPatches * 0.56}) must fit safeMaxNMem (${r4080.safeMaxNMem})`);
  // Wide 2:1 landscape still gets wider long edge (> 1280) at same safe pixel budget
  const wide4080 = computeAreaBudgetDims(4000, 2000, { maxDim: r4080.maxDim, maxEdge: 2048 });
  assert.ok(wide4080.targetW >= 1488, `wide landscape should exceed 1280 long edge (got ${wide4080.targetW})`);

  // 2. Non-aniso model (16x16 patches -> 2x patch area) gets full high-res (~1520)
  const rNonAniso = computeSafeWebGpuMaxDim({
    backend: 'webgpu',
    requestedMaxDim: 1536,
    maxStorageBufferBindingSize: 2 * GIB,
    maxBufferSize: 4 * GIB,
    nHeads: 12,
    anisoPatchMerger: false,
  });
  assert.ok(rNonAniso.maxDim >= 1504, `non-aniso should stay high-res (got ${rNonAniso.maxDim})`);

  // 3. 1 GiB storage limit GPU (e.g. Apple Silicon / Vulkan) clamps tighter
  const r1Gib = computeSafeWebGpuMaxDim({
    backend: 'webgpu',
    requestedMaxDim: 1536,
    maxStorageBufferBindingSize: 1 * GIB,
    maxBufferSize: 2 * GIB,
    nHeads: 12,
    anisoPatchMerger: true,
  });
  assert.ok(r1Gib.attnBudgetBytes <= 768 * MIB);
  assert.ok(r1Gib.safeMaxNMem <= 4096);
  assert.ok(r1Gib.maxDim < r4080.maxDim);

  // 4. Spec-min 128 MiB storage limit flags exceedsHardwareLimit/shouldFallbackToWasm
  //    and NEVER clamps above rawSafeDim (avoiding 4.6x over-allocation on 128 MiB GPUs).
  const r128Mib = computeSafeWebGpuMaxDim({
    backend: 'webgpu',
    requestedMaxDim: 1536,
    maxStorageBufferBindingSize: 128 * MIB,
    maxBufferSize: 256 * MIB,
    nHeads: 12,
    anisoPatchMerger: true,
  });
  assert.equal(r128Mib.exceedsHardwareLimit, true);
  assert.equal(r128Mib.shouldFallbackToWasm, true);
  assert.ok(r128Mib.maxDim < 896, `128 MiB GPU must not clamp above hardware limit (got ${r128Mib.maxDim})`);
  assert.equal(r128Mib.maxDim % 16, 0);

  // 5. WASM/CPU backend caps at 1280; WebGPU with chunkedSdpaQ MUST still enforce
  //    maxStorageBufferBindingSize / maxBufferSize (never short-circuit on 128 MiB Safari/mobile!)
  const rWasm = computeSafeWebGpuMaxDim({ backend: 'wasm', requestedMaxDim: 1536, anisoPatchMerger: true });
  assert.equal(rWasm.maxDim, 1280);
  const rChunkedDesktop = computeSafeWebGpuMaxDim({
    backend: 'webgpu',
    requestedMaxDim: 1536,
    maxStorageBufferBindingSize: 2 * GIB,
    maxBufferSize: 4 * GIB,
    chunkedSdpaQ: 256,
    anisoPatchMerger: true,
  });
  assert.equal(rChunkedDesktop.maxDim, 1536);
  assert.equal(rChunkedDesktop.exceedsHardwareLimit, false);
  assert.ok(rChunkedDesktop.safeMaxNMem > 10000);

  const rChunkedSafari128 = computeSafeWebGpuMaxDim({
    backend: 'webgpu',
    requestedMaxDim: 1536,
    maxStorageBufferBindingSize: 128 * MIB,
    maxBufferSize: 256 * MIB,
    chunkedSdpaQ: 256,
    anisoPatchMerger: true,
    c1: 64,
    stage1Expand: 2.0,
    actBpe: 4,
  });
  assert.equal(rChunkedSafari128.safeMaxNMem, 8192);
  assert.equal(rChunkedSafari128.stage1Limited, true, 'v2 Stage-1 CNN (expand=2.0, FP32) must trip 128 MiB guard');
  assert.equal(rChunkedSafari128.maxDim, 960, `v2 Stage-1 CNN on 128 MiB must clamp to 960 (got ${rChunkedSafari128.maxDim})`);
  assert.equal(rChunkedSafari128.maxDim % 16, 0);

  // 6. v3_web_140m (c1=64, stage1Expand=1.0, FP16 -> 72 MiB Stage-1 at 1536^2) is Safari 128 MiB Stage-1 safe!
  const rV3Safari128 = computeSafeWebGpuMaxDim({
    backend: 'webgpu',
    requestedMaxDim: 1536,
    maxStorageBufferBindingSize: 128 * MIB,
    maxBufferSize: 256 * MIB,
    chunkedSdpaQ: 256,
    anisoPatchMerger: true,
    c1: 64,
    stage1Expand: 1.0,
    actBpe: 2,
  });
  assert.equal(rV3Safari128.stage1Limited, false, 'v3_web_140m (72 MiB Stage-1) must NOT be Stage-1 limited on 128 MiB');
  assert.equal(rV3Safari128.maxDim, 1360, `v3_web_140m on 128 MiB chunkedSdpaQ=256 bounded by attn (1360), got ${rV3Safari128.maxDim}`);
  assert.equal(rV3Safari128.exceedsHardwareLimit, false);

  const rChunkedSafari1024 = computeSafeWebGpuMaxDim({
    backend: 'webgpu',
    requestedMaxDim: 1536,
    maxStorageBufferBindingSize: 128 * MIB,
    maxBufferSize: 256 * MIB,
    chunkedSdpaQ: 1024,
    anisoPatchMerger: true,
  });
  assert.equal(rChunkedSafari1024.exceedsHardwareLimit, true);
  assert.equal(rChunkedSafari1024.shouldFallbackToWasm, true);
  assert.ok(rChunkedSafari1024.maxDim < 896);

  console.log(`[PASS] Test 10: computeSafeWebGpuMaxDim (4080S aniso->${r4080.maxDim}/${land4080.targetW}x${land4080.targetH}, 1GiB->${r1Gib.maxDim}, 128MiB->${r128Mib.maxDim}+warn, wasm->${rWasm.maxDim})`);
}

async function testZeroLeakMultiPageAndLoopTelemetry() {
  const VOCAB = 16;
  const BOS = 14;
  const EOS = 15;
  const LAYERS = 2;
  const KV_HEADS = 2;
  const HEAD_DIM = 8;

  const allTensors = [];
  const track = (t) => {
    allTensors.push(t);
    return t;
  };
  const trackingOrt = {
    Tensor: class extends MockTensor {
      constructor(type, data, dims) {
        super(type, data, dims, { gpuResident: false });
        allTensors.push(this);
      }
    },
  };

  // Run 3 normal pages + 1 error-throwing page; every single created tensor must be disposed.
  for (let page = 0; page < 4; page++) {
    const crossKv = {};
    for (let i = 0; i < LAYERS; i++) {
      crossKv[`cross_k_${i}`] = track(new MockTensor('float32', null, [1, KV_HEADS, 8, HEAD_DIM], { gpuResident: true }));
      crossKv[`cross_v_${i}`] = track(new MockTensor('float32', null, [1, KV_HEADS, 8, HEAD_DIM], { gpuResident: true }));
    }
    let step = 0;
    const decoderSession = {
      async run(feeds) {
        step += 1;
        if (page === 3 && step === 2) {
          throw new Error('simulated OOM at step 2');
        }
        const T = feeds.token_ids.dims[1];
        const stepPos = Number(feeds.step_pos.data[0]);
        const out = {
          logits: track(makeOneHotLogits(VOCAB, step === 3 ? [EOS] : Array(T).fill(1))),
          text_gate_prob: track(new MockTensor('float32', new Float32Array(T), [1, T, 1])),
        };
        for (let i = 0; i < LAYERS; i++) {
          out[`present_k_${i}`] = track(new MockTensor('float32', null, [1, KV_HEADS, stepPos + T, HEAD_DIM], { gpuResident: true }));
          out[`present_v_${i}`] = track(new MockTensor('float32', null, [1, KV_HEADS, stepPos + T, HEAD_DIM], { gpuResident: true }));
        }
        return out;
      },
    };
    try {
      await runV2DynamicDecodeLoop({
        decoderSession,
        crossKv,
        bosId: BOS,
        eosId: EOS,
        maxTokens: 16,
        mtpK: 1,
        ort: trackingOrt,
      });
    } catch (err) {
      assert.equal(page, 3, `Unexpected error on page ${page}: ${err}`);
    } finally {
      for (const t of Object.values(crossKv)) t.dispose();
    }
  }
  const leaked = allTensors.filter((t) => !t.disposed);
  assert.equal(leaked.length, 0, `Expected 0 leaked tensors across 4 pages (incl. error path), found ${leaked.length}`);

  // Verify non-structural note loop on 15-staff score aborts promptly (< 384 tokens)
  // AND runV2DynamicDecodeLoop returns accurate rawTokens + loopPeriod + loopCutAt.
  const vocab = ['<pad>', '<bos>', '<eos>', '<part>', '<staff-def>', 'clef-G-2', '<staff>', 'bar-rest', 'bar', 'quarter', 'C', '4'];
  const id = Object.fromEntries(vocab.map((t, i) => [t, i]));
  const prefix15 = [];
  for (let s = 0; s < 15; s++) prefix15.push(id['<part>'], id['<staff-def>'], id['clef-G-2']);
  const noteLoop15 = [...prefix15];
  for (let i = 0; i < 23; i++) noteLoop15.push(id['quarter'], id['C'], id['4']);
  assert.ok(noteLoop15.length < 200, 'test sequence should be well below 384');
  const lc = detectRepetitionLoop(noteLoop15, vocab);
  assert.equal(lc.detected, true, 'non-structural note loop on 15-staff score must abort promptly before 384 tokens');
  assert.equal(lc.period, 3);

  // Verify loop telemetry in runV2DynamicDecodeLoop
  const loopCrossKv = {
    cross_k_0: new MockTensor('float32', null, [1, 2, 4, 8], { gpuResident: true }),
    cross_v_0: new MockTensor('float32', null, [1, 2, 4, 8], { gpuResident: true }),
  };
  let loopStep = 0;
  const seq = [id['quarter'], id['C'], id['4']];
  const loopSession = {
    async run(feeds) {
      const tok = seq[loopStep % 3];
      loopStep += 1;
      const stepPos = Number(feeds.step_pos.data[0]);
      return {
        logits: makeOneHotLogits(vocab.length, [tok]),
        present_k_0: new MockTensor('float32', null, [1, 2, stepPos + 1, 8], { gpuResident: true }),
        present_v_0: new MockTensor('float32', null, [1, 2, stepPos + 1, 8], { gpuResident: true }),
      };
    },
  };
  const loopRes = await runV2DynamicDecodeLoop({
    decoderSession: loopSession,
    crossKv: loopCrossKv,
    bosId: id['<bos>'],
    eosId: id['<eos>'],
    maxTokens: 200,
    mtpK: 1,
    ort: mockOrt,
    idToToken: vocab,
  });
  assert.equal(loopRes.stoppedByLoop, true);
  assert.equal(loopRes.loopPeriod % 3, 0, `loopPeriod (${loopRes.loopPeriod}) should be a multiple of 3`);
  assert.ok(loopRes.rawTokens > loopRes.tokenIds.length, `rawTokens (${loopRes.rawTokens}) must exceed truncated tokenIds.length (${loopRes.tokenIds.length})`);
  assert.equal(loopRes.loopCutAt, loopRes.tokenIds.length);

  console.log(`[PASS] Test 11: zero-leak 4-page tensor disposal (${allTensors.length}/${allTensors.length} disposed) + prompt non-structural loop stop (rawTokens=${loopRes.rawTokens} -> cut=${loopRes.tokenIds.length}, period=${loopRes.loopPeriod})`);
}

function testPrecisionSelectorModes() {
  // Mirrors real web/models/iter26b_s2_6k/manifest.json layout
  const manifest = {
    schema_version: 2,
    arch: 'uni_omr_v2',
    targets: {
      webgpu: {
        target: 'webgpu',
        encoder_file: 'webgpu/encoder.onnx',
        decoder_file: 'webgpu/decoder.onnx',
        quant_format: 'fp16_mixed',
        kv_mode: 'dynamic_slice',
        mtp_k: 4,
      },
      cpu: {
        target: 'cpu',
        encoder_file: 'cpu/encoder.onnx',
        decoder_file: 'cpu/decoder.onnx',
        quant_format: 'int8_dynamic_quint8',
        kv_mode: 'dynamic_slice',
        mtp_k: 4,
      },
    },
  };

  // 1. Auto with WebGPU + shader-f16 -> WebGPU FP16
  const autoGpu = selectV2Target(manifest, { webgpu: true, shaderF16: true }, 'auto');
  assert.equal(autoGpu.target, 'webgpu');
  assert.equal(autoGpu.executionProvider, 'webgpu');
  assert.equal(autoGpu.precision, 'fp16');
  assert.equal(autoGpu.useFp16, true);
  assert.equal(autoGpu.encoderFile, 'webgpu/encoder.onnx');

  // 2. Auto without WebGPU -> CPU INT8
  const autoCpu = selectV2Target(manifest, { webgpu: false, shaderF16: false }, 'auto');
  assert.equal(autoCpu.target, 'cpu');
  assert.equal(autoCpu.executionProvider, 'wasm');
  assert.equal(autoCpu.precision, 'int8');
  assert.equal(autoCpu.useFp16, false);
  assert.equal(autoCpu.encoderFile, 'cpu/encoder.onnx');

  // 3. FP16 Full (WebGPU) -> WebGPU FP16
  const wgFp16 = selectV2Target(manifest, { webgpu: true, shaderF16: true }, 'webgpu_fp16');
  assert.equal(wgFp16.target, 'webgpu');
  assert.equal(wgFp16.executionProvider, 'webgpu');
  assert.equal(wgFp16.precision, 'fp16');
  assert.equal(wgFp16.encoderFile, 'webgpu/encoder.onnx');

  // 4. FP16 Full (CPU / WASM — No INT8) -> runs webgpu/*.onnx fp16_mixed on WASM CPU!
  for (const alias of ['cpu_fp16', 'wasm_fp16']) {
    const cpuFp16 = selectV2Target(manifest, { webgpu: false, shaderF16: false }, alias);
    assert.equal(cpuFp16.target, 'cpu_fp16');
    assert.equal(cpuFp16.executionProvider, 'wasm');
    assert.equal(cpuFp16.precision, 'fp16');
    assert.equal(cpuFp16.useFp16, true);
    assert.equal(cpuFp16.encoderFile, 'webgpu/encoder.onnx');
    assert.equal(cpuFp16.decoderFile, 'webgpu/decoder.onnx');
  }

  // 5. INT8 Fast (CPU / WASM) -> forces cpu/encoder.onnx even when WebGPU is available
  const forceCpu = selectV2Target(manifest, { webgpu: true, shaderF16: true }, 'cpu');
  assert.equal(forceCpu.target, 'cpu');
  assert.equal(forceCpu.executionProvider, 'wasm');
  assert.equal(forceCpu.precision, 'int8');
  assert.equal(forceCpu.encoderFile, 'cpu/encoder.onnx');

  console.log('[PASS] Test 12: Precision selector modes (auto, webgpu_fp16, cpu_fp16/wasm_fp16, cpu)');
}

async function testWebNnNpuProbeAndProvider() {
  // 1. Missing navigator.ml -> false
  assert.equal(await detectWebNnNpu(null), false);
  assert.equal(await detectWebNnNpu({}), false);

  // 2. navigator.ml.createContext rejects NPU -> false (never falls back to WebNN CPU)
  const rejectedNav = {
    ml: {
      async createContext(opts) {
        assert.deepEqual(opts, { deviceType: 'npu', powerPreference: 'default' });
        throw new Error('NPU not available');
      },
    },
  };
  assert.equal(await detectWebNnNpu(rejectedNav), false);

  // 3. navigator.ml.createContext succeeds for NPU -> true and destroys probe context
  let destroyed = false;
  const okNav = {
    ml: {
      async createContext(opts) {
        assert.deepEqual(opts, { deviceType: 'npu', powerPreference: 'default' });
        return { destroy() { destroyed = true; } };
      },
    },
  };
  assert.equal(await detectWebNnNpu(okNav), true);
  assert.equal(destroyed, true);

  // 4. buildOrtExecutionProvider('webnn') returns NPU EP object, not bare 'webnn'
  assert.deepEqual(buildOrtExecutionProvider('webnn'), {
    name: 'webnn',
    deviceType: 'npu',
    powerPreference: 'default',
  });
  assert.equal(buildOrtExecutionProvider('webgpu'), 'webgpu');
  assert.equal(buildOrtExecutionProvider('wasm'), 'wasm');

  console.log('[PASS] Test 13: detectWebNnNpu strict NPU probe + buildOrtExecutionProvider');
}

function testSymmetricInt4WebGpuAllowed() {
  // 1. Symmetric INT4 (`quant_format: "int4_sym_b64"`) IS allowed on WebGPU auto-select!
  const manifestSym = {
    schema_version: 2,
    arch: 'uni_omr_v2',
    targets: {
      webgpu: {
        encoder_file: 'webgpu/enc_q4sym.onnx',
        decoder_file: 'webgpu/dec_q4sym.onnx',
        quant_format: 'int4_sym_b64',
        kv_mode: 'dynamic_slice',
        mtp_k: 4,
      },
      cpu: {
        encoder_file: 'cpu/enc_int8.onnx',
        decoder_file: 'cpu/dec_int8.onnx',
        quant_format: 'int8_dynamic',
        kv_mode: 'dynamic_slice',
        mtp_k: 4,
      },
    },
  };
  const selSym = selectV2Target(manifestSym, { webgpu: true, shaderF16: false }, 'auto');
  assert.equal(selSym.target, 'webgpu');
  assert.equal(selSym.executionProvider, 'webgpu');
  assert.equal(selSym.quantFormat, 'int4_sym_b64');
  assert.equal(selSym.precision, 'int4');

  // 2. `is_symmetric: true` flag also allows WebGPU auto-select
  const manifestSymFlag = {
    schema_version: 3,
    arch: 'uni_omr_v3',
    targets: {
      webgpu: {
        encoder_file: 'webgpu/enc_q4.onnx',
        decoder_file: 'webgpu/dec_q4.onnx',
        quant_format: 'int4',
        is_symmetric: true,
        kv_mode: 'dynamic_slice',
      },
      cpu: {
        encoder_file: 'cpu/enc_int8.onnx',
        decoder_file: 'cpu/dec_int8.onnx',
        quant_format: 'int8_dynamic',
      },
    },
  };
  const selSymFlag = selectV2Target(manifestSymFlag, { webgpu: true, shaderF16: false }, 'auto');
  assert.equal(selSymFlag.target, 'webgpu');
  assert.equal(selSymFlag.encoderFile, 'webgpu/enc_q4.onnx');

  // 3. Legacy asymmetric INT4 (`quant_format: "int4"` without `is_symmetric`) remains BARRED!
  const manifestAsym = {
    schema_version: 2,
    arch: 'uni_omr_v2',
    targets: {
      webgpu: {
        encoder_file: 'webgpu/enc_asym.onnx',
        decoder_file: 'webgpu/dec_asym.onnx',
        quant_format: 'int4_asym',
      },
      cpu: {
        encoder_file: 'cpu/enc_int8.onnx',
        decoder_file: 'cpu/dec_int8.onnx',
        quant_format: 'int8_dynamic',
      },
    },
  };
  const selAsym = selectV2Target(manifestAsym, { webgpu: true, shaderF16: true }, 'auto');
  assert.equal(selAsym.target, 'cpu', 'Legacy asymmetric int4 must stay barred from WebGPU auto-select');

  // 4. Explicit `unsupported: ["webgpu"]` still bars even `int4_sym_b64`
  const manifestFlagBarred = {
    schema_version: 2,
    arch: 'uni_omr_v2',
    targets: {
      webgpu: {
        encoder_file: 'webgpu/enc_q4sym.onnx',
        decoder_file: 'webgpu/dec_q4sym.onnx',
        quant_format: 'int4_sym_b64',
        unsupported: ['webgpu'],
      },
      cpu: {
        encoder_file: 'cpu/enc_int8.onnx',
        decoder_file: 'cpu/dec_int8.onnx',
        quant_format: 'int8_dynamic',
      },
    },
  };
  const selFlagBarred = selectV2Target(manifestFlagBarred, { webgpu: true, shaderF16: true }, 'auto');
  assert.equal(selFlagBarred.target, 'cpu');

  console.log('[PASS] Test 14: int4_sym_b64 & is_symmetric allowed on WebGPU while legacy asymmetric int4 stays barred');
}

async function testRound1V2RuntimeFixes() {
  // 1. selectV2Target never returns WebGPU/NPU when caps.webgpu/webnn are false
  const webgpuOnlyFp16Manifest = {
    targets: {
      webgpu: {
        encoder_file: 'webgpu/enc_fp16.onnx',
        decoder_file: 'webgpu/dec_fp16.onnx',
        quant_format: 'fp16_mixed',
      },
    },
  };
  const noGpuSel = selectV2Target(webgpuOnlyFp16Manifest, { webgpu: false, webnn: false, wasm: true }, 'auto');
  assert.equal(noGpuSel.executionProvider, 'wasm', 'caps.webgpu=false must fall back to WASM cpu_fp16, never webgpu');
  assert.equal(noGpuSel.target, 'cpu_fp16');

  const webgpuOnlyInt4SymManifest = {
    targets: {
      webgpu: {
        encoder_file: 'webgpu/enc_q4sym.onnx',
        decoder_file: 'webgpu/dec_q4sym.onnx',
        quant_format: 'int4_sym_b64',
      },
      npu: {
        encoder_file: 'npu/enc.onnx',
        decoder_file: 'npu/dec.onnx',
        quant_format: 'int8',
      },
    },
  };
  assert.throws(
    () => selectV2Target(webgpuOnlyInt4SymManifest, { webgpu: false, webnn: false, wasm: true }, 'auto'),
    /no usable targets/i,
    'must throw rather than returning WebGPU or NPU when both caps are false',
  );

  // 2. Strict webgpu_fp16 and cpu_fp16/wasm_fp16 MUST throw when manifest has no FP16 target
  const int4CpuManifest = {
    targets: {
      webgpu: {
        encoder_file: 'webgpu/enc_q4sym.onnx',
        decoder_file: 'webgpu/dec_q4sym.onnx',
        quant_format: 'int4_sym_b64',
      },
      cpu: {
        encoder_file: 'cpu/enc_int8.onnx',
        decoder_file: 'cpu/dec_int8.onnx',
        quant_format: 'int8_dynamic',
      },
    },
  };
  assert.throws(
    () => selectV2Target(int4CpuManifest, { webgpu: true, shaderF16: true }, 'webgpu_fp16'),
    /FP16 Full \(WebGPU\)/,
    'strict webgpu_fp16 must not silently run INT4/INT8',
  );
  for (const alias of ['cpu_fp16', 'wasm_fp16']) {
    assert.throws(
      () => selectV2Target(int4CpuManifest, { webgpu: false, wasm: true }, alias),
      /FP16 Full \(CPU \/ WASM\)/,
      `strict ${alias} must not silently run INT8`,
    );
  }

  // 3. MTP-4 speculative decode catches 3x measure loop on mid-batch barline (j < acceptedCount - 1)
  // Measure = ['quarter', 'C', '4', 'quarter', 'D', '4', 'bar'] (5 body tokens >= minMeasureTokens=4)
  const idToToken = ['<pad>', '<bos>', '<eos>', 'quarter', 'C', '4', 'D', 'bar'];
  const VOCAB = idToToken.length;
  const Q = 3, C = 4, O4 = 5, D = 6, BAR = 7;
  // Build target sequence: 3 identical measures + extra trailing tokens after 3rd barline
  const barSeq = [Q, C, O4, Q, D, O4, BAR];
  const targetStream = [...barSeq, ...barSeq, ...barSeq, Q, C, O4, Q, D, O4, BAR];
  const crossKv = {
    cross_k_0: new MockTensor('float32', new Float32Array(0), [1, 2, 4, 8], { gpuResident: true }),
    cross_v_0: new MockTensor('float32', new Float32Array(0), [1, 2, 4, 8], { gpuResident: true }),
  };
  const specSession = {
    async run(feeds) {
      const T = feeds.token_ids.dims[1];
      const stepPos = Number(feeds.step_pos.data[0]);
      const logits = new Float32Array(T * VOCAB).fill(-10);
      const mtp0 = new Float32Array(T * VOCAB).fill(-10);
      const mtp1 = new Float32Array(T * VOCAB).fill(-10);
      const mtp2 = new Float32Array(T * VOCAB).fill(-10);
      for (let t = 0; t < T; t++) {
        const idx = stepPos + t;
        const tok = idx < targetStream.length ? targetStream[idx] : 2;
        logits[t * VOCAB + tok] = 10;
        const d0 = idx + 1 < targetStream.length ? targetStream[idx + 1] : 2;
        const d1 = idx + 2 < targetStream.length ? targetStream[idx + 2] : 2;
        const d2 = idx + 3 < targetStream.length ? targetStream[idx + 3] : 2;
        mtp0[t * VOCAB + d0] = 10;
        mtp1[t * VOCAB + d1] = 10;
        mtp2[t * VOCAB + d2] = 10;
      }
      return {
        logits: new MockTensor('float32', logits, [1, T, VOCAB]),
        mtp_logits_0: new MockTensor('float32', mtp0, [1, T, VOCAB]),
        mtp_logits_1: new MockTensor('float32', mtp1, [1, T, VOCAB]),
        mtp_logits_2: new MockTensor('float32', mtp2, [1, T, VOCAB]),
        present_k_0: new MockTensor('float32', new Float32Array(0), [1, 2, stepPos + T, 8], { gpuResident: true }),
        present_v_0: new MockTensor('float32', new Float32Array(0), [1, 2, stepPos + T, 8], { gpuResident: true }),
      };
    },
  };
  const specRes = await runV2DynamicDecodeLoop({
    decoderSession: specSession,
    crossKv,
    bosId: 1,
    eosId: 2,
    maxTokens: 64,
    mtpK: 4,
    ort: mockOrt,
    idToToken,
    maxInSysMeasureRepeat: 3,
  });
  assert.equal(specRes.stoppedByMeasureLoop, true, 'MTP-4 must catch 3x measure loop at mid-batch barline');
  assert.equal(specRes.tokenIds.length, barSeq.length * 3, 'must break right at the 3rd barline without emitting extra tokens');

  // 4. detectRepetitionLoop O(1) knownStaffDefCount parity
  const vocabSd = ['<pad>', '<staff-def>', 'bar-rest', '<staff>'];
  const toksSd = [1, 1, 1, 1, 1, 1, ...Array.from({ length: 40 }, (_, i) => (i % 2 === 0 ? 2 : 3))];
  assert.deepEqual(
    detectRepetitionLoop(toksSd, vocabSd, 6),
    detectRepetitionLoop(toksSd, vocabSd),
  );

  console.log('[PASS] Test 15: Round-1 v2_runtime fixes (cap-gated fallback, strict FP16 errors, mid-batch MTP-4 measure loop, O(1) staffDefCount)');
}

async function testTask3SafariNpuRingTailAndRouting() {
  const v3Manifest = {
    schema_version: 3,
    arch: 'uni_omr_v2',
    model: {
      backbone_channels: [64, 192, 320, 512],
      stage_expand: [1.0, 1.25, 2.0, 2.0],
      c1: 64,
      n_heads: 12,
      max_mem_tokens: 4096,
      aniso_patch_merger: true,
      yoco_cross_banks: [0, 1, 3, 4, 6, 7],
      n_self_banks: 4,
      n_cross_banks: 6,
    },
    targets: {
      webgpu: {
        target: 'webgpu',
        encoder_file: 'webgpu/uni_omr_v2_encoder.onnx',
        decoder_file: 'webgpu/uni_omr_v2_decoder.onnx',
        quant_format: 'fp16_int4',
        is_symmetric: true,
        int_dtype: 'int64',
        kv_dtype: 'float16',
        chunked_sdpa_q: 256,
        mtp_k: 4,
      },
      npu: {
        target: 'npu',
        stem_routers: { B1: 'npu/npu_stem_router_B1.onnx' },
        global_encoders: { K3072: 'npu/npu_global_enc_K3072.onnx' },
        decoder_file: 'npu/npu_decoder_K4096_T4.onnx',
        external_data: ['stem_weights.bin', 'enc_weights.bin'],
        quant_format: 'int8_dequantize_linear',
        kv_mode: 'static_ring_buffer',
        int_dtype: 'int32',
        kv_dtype: 'float16',
        static_dec_t: 4,
        kv_max_len: 4224,
        mtp_k: 4,
      },
    },
  };

  // 1. Safari 128 MiB buffer check + B4p peakConvBytes <= 72 MiB
  const safe = computeSafeWebGpuMaxDim({
    maxBufferSize: 128 * 1024 * 1024,
    maxStorageBufferBindingSize: 128 * 1024 * 1024,
    manifest: v3Manifest,
  });
  assert.ok(safe.allowsB4p, `Expected allowsB4p=true on 128 MiB Safari, got ${JSON.stringify(safe)}`);
  assert.ok(safe.peakConvBytes <= 72 * 1024 * 1024, `Expected peakConvBytes <= 72 MiB, got ${safe.peakConvBytes}`);

  // 2. shader-f16 + symmetric INT4 enforcement
  assert.throws(
    () => assertQuantSupported({ quant_format: 'fp16_int4', is_symmetric: true, hasShaderF16: false }),
    /shader-f16/,
  );
  assert.doesNotThrow(() =>
    assertQuantSupported({ quant_format: 'fp16_int4', is_symmetric: true, hasShaderF16: true }),
  );
  assert.throws(
    () => assertQuantSupported({ quant_format: 'fp16_int4', is_symmetric: false, hasShaderF16: true }),
    /symmetric/i,
  );

  // 3. selectV2Target wasm fallback onto targets.npu when no targets.cpu exists
  const cpuFallback = selectV2Target(v3Manifest, { webgpu: false, webnn: false, wasm: true }, 'cpu');
  assert.equal(cpuFallback.target, 'npu');
  assert.equal(cpuFallback.executionProvider, 'wasm');
  assert.equal(cpuFallback.intDtype, 'int32');
  assert.equal(cpuFallback.kvDtype, 'float16');
  assert.deepEqual(cpuFallback.externalData, ['stem_weights.bin', 'enc_weights.bin']);

  const autoFallback = selectV2Target(v3Manifest, { webgpu: false, webnn: false, wasm: true }, 'auto');
  assert.equal(autoFallback.target, 'npu');
  assert.equal(autoFallback.executionProvider, 'wasm');

  // 4. NPU static decode loop ring-tail guard + UTF-8 boundary cap + rewind
  const npuTrace = await runV2NpuStaticDecodeLoop({
    kvMaxLen: 4224,
    staticDecT: 4,
    startPos: 4214,
    utf8SpanBytes: [0xC3, 0xA9, 0xC3, 0xA9, 0xC3, 0xA9],
    ort: mockOrt,
  });
  assert.ok(npuTrace.maxScatterIdx < 4224, `maxScatterIdx=${npuTrace.maxScatterIdx} must be < 4224`);
  assert.equal(npuTrace.rewoundTo, 4215, `expected rewoundTo=4215, got ${npuTrace.rewoundTo}`);
  assert.equal(npuTrace.pendingDraftsAfterRewind, 0);
  assert.strictEqual(npuTrace.rejectedAtTail4219, true);

  // 5. NPU host routing & 4-row softmax pooling (including N_content == 1 fallback)
  const routed1 = npuHostRouteAndPool({
    tokensFlat: new Float32Array([1, 2, 3, 4]),
    scoreFlat: new Float32Array([0.8]),
    bgLogitsAll: new Float32Array([0.1, 0.2, 0.3, 0.4]),
    effectivePaper: new Uint8Array([1]),
    hM: 1,
    wM: 1,
    hContentP: 1,
    wContentP: 1,
    dModel: 4,
    kBucket: 16,
    nBg: 4,
  });
  assert.equal(routed1.kActual, 1);
  assert.equal(routed1.encValidLen, 5);
  assert.ok(routed1.pooled.every((v) => Number.isFinite(v)));

  // 6. copyFp16RawBits preserves raw Uint16 bit patterns
  const u16 = new Uint16Array([0x3c00, 0x4000, 0xbc00]);
  const cp = copyFp16RawBits(u16);
  assert.ok(cp instanceof Uint16Array);
  assert.notEqual(cp, u16);
  assert.deepEqual(Array.from(cp), [0x3c00, 0x4000, 0xbc00]);

  console.log('[PASS] Test 16: Task 3 Safari 72MiB, shader-f16 guard, NPU wasm fallback, ring-tail UTF-8 rewind, host routing');
}

async function main() {
  testSelectV2Target();
  await testDynamicDecodeLoop();
  await testNpuStaticDecodeLoop();
  testShaderF16Selection();
  testStagePayloads();
  testInt4Disposition();
  await testDisposalAndCrossVGeometryAndLoopStop();
  testAreaBudgetScaling();
  testMultiStaffRepetitionLoop();
  testSafeWebGpuMaxDim();
  await testZeroLeakMultiPageAndLoopTelemetry();
  testPrecisionSelectorModes();
  await testWebNnNpuProbeAndProvider();
  testSymmetricInt4WebGpuAllowed();
  await testRound1V2RuntimeFixes();
  await testTask3SafariNpuRingTailAndRouting();
  console.log('ALL v2_runtime TESTS PASSED (16/16)');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
