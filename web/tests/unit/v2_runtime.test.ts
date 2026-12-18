import { describe, it, expect, vi } from 'vitest';
import {
  assertQuantSupported,
  copyFp16RawBits,
  selectV2Target,
  computeAreaBudgetDims,
  computeSafeWebGpuMaxDim,
  countConsecTrailingRestBars,
  detectRepetitionLoop,
  extractProseAndOcrRegions,
  npuHostRouteAndPool,
  runV2DynamicDecodeLoop,
  runV2NpuStaticDecodeLoop,
  shouldBreakConsecRestBarLoop,
  shouldEnterTextMode,
  decodeProseLayoutOutputs,
  emitOcrRegions,
} from '../../v2_runtime.js';

interface TensorOptions {
  gpuResident?: boolean;
  onGetData?: ((t: MockTensor) => void) | null;
  useShapeProp?: boolean;
  getDataOnly?: boolean;
}

class MockTensor {
  type: string;
  dims?: number[];
  shape?: number[];
  gpuResident: boolean;
  _data: ArrayLike<number> | BigInt64Array | Int32Array | Uint16Array | Float32Array | null;
  _onGetData: ((t: MockTensor) => void) | null;
  _getDataOnly: boolean;
  disposed: boolean;

  constructor(
    type: string,
    data: ArrayLike<number> | BigInt64Array | Int32Array | Uint16Array | Float32Array | null,
    dims: number[],
    opts: TensorOptions = {},
  ) {
    this.type = type;
    if (opts.useShapeProp) {
      this.shape = dims.slice();
    } else {
      this.dims = dims.slice();
    }
    this.gpuResident = Boolean(opts.gpuResident);
    this._data = data;
    this._onGetData = opts.onGetData ?? null;
    this._getDataOnly = Boolean(opts.getDataOnly);
    this.disposed = false;
  }

  get data() {
    if (this.gpuResident) {
      throw new Error('Forbidden synchronous .data access on GPU-resident KV tensor!');
    }
    if (this._getDataOnly) {
      throw new Error('Use getData()');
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

class MockOrt {
  static Tensor = class extends MockTensor {
    constructor(type: string, data: ArrayLike<number> | BigInt64Array | Int32Array | Uint16Array | Float32Array, dims: number[]) {
      super(type, data, dims, { gpuResident: false });
    }
  };
}

class MockFsa {
  vocabSize: number;
  history: number[];
  resetCount: number;
  cloneCount: number;

  constructor(vocabSize: number) {
    this.vocabSize = vocabSize;
    this.history = [];
    this.resetCount = 0;
    this.cloneCount = 0;
  }

  reset() {
    this.history = [];
    this.resetCount += 1;
  }

  clone() {
    this.cloneCount += 1;
    const c = new MockFsa(this.vocabSize);
    c.history = this.history.slice();
    return c;
  }

  selectNextToken(logitsData: ArrayLike<number>, vocabSize: number, offset = 0) {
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

  step(id: number) {
    this.history.push(id);
  }
}

function makeOneHotLogits(
  vocabSize: number,
  tokenSeq: number[],
  opts: { asyncOnly?: boolean } = {},
) {
  const T = tokenSeq.length;
  const arr = new Float32Array(T * vocabSize);
  for (let t = 0; t < T; t++) {
    arr[t * vocabSize + tokenSeq[t]] = 10.0;
  }
  if (opts.asyncOnly) {
    // Provide getData() and omit direct .data fallback behavior
    return new MockTensor('float32', arr, [1, T, vocabSize], { getDataOnly: true });
  }
  return new MockTensor('float32', arr, [1, T, vocabSize]);
}

function makeCrossKv(layers: number, kvHeads: number, nMem: number, headDim: number, gpuResident = true) {
  const crossKv: Record<string, MockTensor> = {};
  for (let i = 0; i < layers; i++) {
    crossKv[`cross_k_${i}`] = new MockTensor(
      'float32',
      gpuResident ? null : new Float32Array(kvHeads * nMem * headDim),
      [1, kvHeads, nMem, headDim],
      { gpuResident },
    );
    crossKv[`cross_v_${i}`] = new MockTensor(
      'float32',
      gpuResident ? null : new Float32Array(kvHeads * nMem * headDim),
      [1, kvHeads, nMem, headDim],
      { gpuResident },
    );
  }
  return crossKv;
}

describe('v2_runtime re-exports', () => {
  it('re-exports decode guard and ocr region helpers', () => {
    expect(typeof shouldEnterTextMode).toBe('function');
    expect(typeof decodeProseLayoutOutputs).toBe('function');
    expect(typeof emitOcrRegions).toBe('function');
  });
});

describe('assertQuantSupported', () => {
  it('accepts fp32, int8, uint8, and default arguments without shader-f16', () => {
    expect(assertQuantSupported()).toBe(true);
    expect(assertQuantSupported({ quant_format: 'fp32', hasShaderF16: false })).toBe(true);
    expect(assertQuantSupported({ quant_format: 'int8_dynamic_quint8', hasShaderF16: false })).toBe(true);
    expect(assertQuantSupported({ quant_format: 'uint8', hasShaderF16: false })).toBe(true);
  });

  it('enforces shader-f16 for fp16 and fp16_int4', () => {
    expect(() =>
      assertQuantSupported({ quant_format: 'fp16_mixed', hasShaderF16: false }),
    ).toThrow(/shader-f16/);
    expect(() =>
      assertQuantSupported({ quant_format: 'fp16_int4', is_symmetric: true, hasShaderF16: false }),
    ).toThrow(/shader-f16/);

    expect(assertQuantSupported({ quant_format: 'fp16_mixed', hasShaderF16: true })).toBe(true);
    expect(assertQuantSupported({ quant_format: 'fp16_int4', hasShaderF16: true })).toBe(true);
    expect(assertQuantSupported({ quant_format: 'fp16_int4', is_symmetric: true, hasShaderF16: true })).toBe(true);
  });

  it('enforces symmetric INT4 for int4 and fp16_int4', () => {
    expect(assertQuantSupported({ quant_format: 'int4_sym_b64', hasShaderF16: false })).toBe(true);
    expect(assertQuantSupported({ quant_format: 'int4_matmul', is_symmetric: true, hasShaderF16: false })).toBe(true);
    expect(
      assertQuantSupported({ quant_format: 'fp16_int4_sym', is_symmetric: false, hasShaderF16: true }),
    ).toBe(true);

    expect(() =>
      assertQuantSupported({ quant_format: 'int4_matmul_nbits_b32', hasShaderF16: false }),
    ).toThrow(/Asymmetric INT4/);
    expect(() =>
      assertQuantSupported({ quant_format: 'int4_sym_fake', is_symmetric: false, hasShaderF16: false }),
    ).not.toThrow();
    expect(() =>
      assertQuantSupported({ quant_format: 'int4_asym', is_symmetric: false, hasShaderF16: false }),
    ).toThrow(/Asymmetric INT4/);
    expect(() =>
      assertQuantSupported({ quant_format: 'fp16_int4', is_symmetric: false, hasShaderF16: true }),
    ).toThrow(/Asymmetric INT4/);
  });
});

describe('copyFp16RawBits', () => {
  it('copies Uint16Array preserving bit patterns including zero, subnormals, Inf, and NaN', () => {
    const bits = [0x0000, 0x8000, 0x0001, 0x03ff, 0x3c00, 0xc000, 0x7c00, 0xfc00, 0x7e00];
    const src = new Uint16Array(bits);
    const out = copyFp16RawBits(src);
    expect(out).toBeInstanceOf(Uint16Array);
    expect(out).not.toBe(src);
    expect(Array.from(out)).toEqual(bits);
    src[0] = 0xffff;
    expect(out[0]).toBe(0x0000);
  });

  it('copies non-Uint16Array ArrayBufferView inputs respecting byteOffset and byteLength', () => {
    const u8 = new Uint8Array([0x11, 0x22, 0x00, 0x3c, 0x00, 0x40, 0x99]);
    const view = u8.subarray(2, 6);
    const fromU8 = copyFp16RawBits(view);
    expect(fromU8).toBeInstanceOf(Uint16Array);
    expect(Array.from(fromU8)).toEqual([0x3c00, 0x4000]);

    const dv = new DataView(u8.buffer, 2, 4);
    const fromDv = copyFp16RawBits(dv);
    expect(Array.from(fromDv)).toEqual([0x3c00, 0x4000]);

    const f32 = new Float32Array([1.0]);
    const fromF32 = copyFp16RawBits(f32);
    expect(fromF32).toBeInstanceOf(Uint16Array);
    expect(fromF32.length).toBe(2);

    const g = globalThis as { Float16Array?: new (vals: number[]) => ArrayBufferView };
    if (typeof g.Float16Array === 'function') {
      const f16 = new g.Float16Array([0, -0, 1.5, Infinity, NaN]);
      const fromF16 = copyFp16RawBits(f16);
      expect(fromF16).toBeInstanceOf(Uint16Array);
      expect(fromF16.length).toBe(5);
    }
  });

  it('copies ArrayBuffer and plain iterable fallback inputs', () => {
    const buf = new Uint16Array([0x3c00, 0x7e00]).buffer;
    const fromBuf = copyFp16RawBits(buf);
    expect(fromBuf).toBeInstanceOf(Uint16Array);
    expect(Array.from(fromBuf)).toEqual([0x3c00, 0x7e00]);

    const fromArr = copyFp16RawBits([0x0001, 0x7c00, 0xfc00]);
    expect(fromArr).toBeInstanceOf(Uint16Array);
    expect(Array.from(fromArr)).toEqual([0x0001, 0x7c00, 0xfc00]);
  });
});

describe('selectV2Target', () => {
  const fullManifest = {
    schema_version: 2,
    targets: {
      webgpu: {
        encoder_file: 'webgpu/enc_asym.onnx',
        decoder_file: 'webgpu/dec_asym.onnx',
        quant_format: 'int4_matmul_nbits_b32',
        mtp_k: 4,
      },
      webgpu_fp16: {
        encoder_file: 'webgpu_fp16/enc.onnx',
        decoder_file: 'webgpu_fp16/dec.onnx',
        quant_format: 'fp16_mixed',
        mtp_k: 4,
      },
      npu: {
        encoder_file: 'npu/enc.onnx',
        decoder_file: 'npu/dec.onnx',
        quant_format: 'int8_dequantize_linear',
        kv_mode: 'static_ring_buffer',
        static_hw: [1280, 960],
        static_k_mem: 2048,
        static_dec_t: 1,
        kv_max_len: 2048,
        mtp_k: 4,
      },
      cpu: {
        encoder_file: 'cpu/enc.onnx',
        decoder_file: 'cpu/dec.onnx',
        quant_format: 'int8_dynamic_quint8',
        mtp_k: 4,
      },
    },
  };

  it('throws on null/empty manifests or when no runtime capabilities match', () => {
    expect(() => selectV2Target(null)).toThrow(/no usable targets/i);
    expect(() => selectV2Target({})).toThrow(/no usable targets/i);
    expect(() => selectV2Target(fullManifest, { webgpu: false, webnn: false, wasm: false })).toThrow(
      /no usable targets/i,
    );
  });

  it('auto-selects WebGPU FP16, falls back around barred int4, then NPU, then CPU', () => {
    const selGpuF16 = selectV2Target(fullManifest, { webgpu: true, shaderF16: true, webnn: true, wasm: true });
    expect(selGpuF16.target).toBe('webgpu');
    expect(selGpuF16.executionProvider).toBe('webgpu');
    expect(selGpuF16.useFp16).toBe(true);
    expect(selGpuF16.encoderFile).toBe('webgpu_fp16/enc.onnx');

    const selNoF16 = selectV2Target(fullManifest, { webgpu: true, shaderF16: false, webnn: true, wasm: true });
    expect(selNoF16.target).toBe('cpu');
    expect(selNoF16.executionProvider).toBe('wasm');

    const selNpu = selectV2Target(fullManifest, { webgpu: false, webnn: true, wasm: true });
    expect(selNpu.target).toBe('npu');
    expect(selNpu.executionProvider).toBe('webnn');
    expect(selNpu.intDtype).toBe('int32');
    expect(selNpu.kvMode).toBe('static_ring_buffer');

    const selCpu = selectV2Target(fullManifest, { webgpu: false, webnn: false, wasm: true });
    expect(selCpu.target).toBe('cpu');
    expect(selCpu.executionProvider).toBe('wasm');
    expect(selCpu.intDtype).toBe('int64');
  });

  it('falls back to NPU when webgpu target is barred, webgpu=true, webnn=true, and no cpu target exists', () => {
    const m = {
      targets: {
        webgpu: {
          encoder_file: 'webgpu/enc.onnx',
          decoder_file: 'webgpu/dec.onnx',
          quant_format: 'int4_asym',
        },
        npu: fullManifest.targets.npu,
      },
    };
    const sel = selectV2Target(m, { webgpu: true, shaderF16: false, webnn: true, wasm: true }, 'auto');
    expect(sel.target).toBe('npu');
    expect(sel.executionProvider).toBe('webnn');
  });

  it('handles webgpu_int4 fallback, symmetric int4, and unsupported flags', () => {
    const symInt4Manifest = {
      targets: {
        webgpu: {
          encoder_file: 'wg/enc_fp16.onnx',
          decoder_file: 'wg/dec_fp16.onnx',
          quant_format: 'fp16_mixed',
        },
        webgpu_int4: {
          encoder_file: 'wg/enc_q4sym.onnx',
          decoder_file: 'wg/dec_q4sym.onnx',
          quant_format: 'int4_sym_b64',
        },
      },
    };
    const sel = selectV2Target(symInt4Manifest, { webgpu: true, shaderF16: false });
    expect(sel.target).toBe('webgpu');
    expect(sel.precision).toBe('int4');
    expect(sel.encoderFile).toBe('wg/enc_q4sym.onnx');

    const flagBarred = {
      targets: {
        webgpu: {
          encoder_file: 'wg/enc.onnx',
          decoder_file: 'wg/dec.onnx',
          fp16_encoder_file: 'wg/enc_f16.onnx',
          fp16_decoder_file: 'wg/dec_f16.onnx',
          quant_format: 'fp32',
          unsupported: ['webgpu'],
        },
        webgpu_int4: {
          encoder_file: 'wg/enc_q4.onnx',
          decoder_file: 'wg/dec_q4.onnx',
          quant_format: 'int4',
          is_symmetric: true,
          unsupported: ['wasm'], // does not bar webgpu
        },
      },
    };
    const selBarred = selectV2Target(flagBarred, { webgpu: true, shaderF16: true });
    expect(selBarred.encoderFile).toBe('wg/enc_q4.onnx');

    const inlineFp16 = {
      targets: {
        webgpu: {
          encoder_file: 'wg/enc_asym.onnx',
          decoder_file: 'wg/dec_asym.onnx',
          fp16_encoder_file: 'wg/enc_f16.onnx',
          fp16_decoder_file: 'wg/dec_f16.onnx',
          quant_format: 'int4_asym',
        },
      },
    };
    const selInline = selectV2Target(inlineFp16, { webgpu: true, shaderF16: true });
    expect(selInline.useFp16).toBe(true);
    expect(selInline.encoderFile).toBe('wg/enc_f16.onnx');
  });

  it('handles explicit webgpu_fp16, cpu_fp16/wasm_fp16, webgpu, npu, cpu/wasm, and unknown preferences', () => {
    // 1. webgpu_fp16 via webgpu_fp16, inline fp16, base fp16, and error
    expect(selectV2Target(fullManifest, {}, 'webgpu_fp16').encoderFile).toBe('webgpu_fp16/enc.onnx');

    const inlineOnly = {
      targets: {
        webgpu: {
          encoder_file: 'wg/enc.onnx',
          decoder_file: 'wg/dec.onnx',
          fp16_encoder_file: 'wg/enc_f16.onnx',
          fp16_decoder_file: 'wg/dec_f16.onnx',
          quant_format: 'fp32',
        },
      },
    };
    expect(selectV2Target(inlineOnly, {}, 'webgpu_fp16').encoderFile).toBe('wg/enc_f16.onnx');

    const baseFp16Only = {
      targets: {
        webgpu: {
          encoder_file: 'wg/base_f16_enc.onnx',
          decoder_file: 'wg/base_f16_dec.onnx',
          quant_format: 'fp16_mixed',
        },
      },
    };
    expect(selectV2Target(baseFp16Only, {}, 'webgpu_fp16').encoderFile).toBe('wg/base_f16_enc.onnx');
    expect(() =>
      selectV2Target({ targets: { cpu: fullManifest.targets.cpu } }, {}, 'webgpu_fp16'),
    ).toThrow(/FP16 Full \(WebGPU\)/);

    // Base fp16 selected via auto when shaderF16=true; base fp32 selected when shaderF16=false
    expect(selectV2Target(baseFp16Only, { webgpu: true, shaderF16: true }, 'auto').useFp16).toBe(true);
    expect(
      selectV2Target(
        { targets: { webgpu: { encoder_file: 'wg/e.onnx', decoder_file: 'wg/d.onnx', quant_format: 'fp32' } } },
        { webgpu: true, shaderF16: false },
        'auto',
      ).precision,
    ).toBe('fp32');
    // Fallback to cpu_fp16 and int8_dequantize_linear npu under caps.wasm in auto mode
    expect(selectV2Target(baseFp16Only, { webgpu: false, webnn: false, wasm: true }, 'auto').target).toBe('cpu_fp16');
    const npuDequantManifest = {
      schema_version: 2,
      targets: {
        npu: {
          encoder_file: 'npu/e.onnx',
          decoder_file: 'npu/d.onnx',
          quant_format: 'int8_dequantize_linear',
        },
      },
    };
    expect(selectV2Target(npuDequantManifest, { webgpu: false, webnn: false, wasm: true }, 'auto').executionProvider).toBe(
      'wasm',
    );
    expect(selectV2Target(npuDequantManifest, {}, 'cpu').executionProvider).toBe('wasm');

    // 2. cpu_fp16 / wasm_fp16 via explicit cpu_fp16, wasm_fp16, webgpu_fp16, inline, base fp16, and error
    expect(selectV2Target(fullManifest, {}, 'cpu_fp16').encoderFile).toBe('webgpu_fp16/enc.onnx');
    expect(
      selectV2Target(
        { targets: { webgpu_fp16: { encoder_file: 'wf16/e.onnx', decoder_file: 'wf16/d.onnx' } } },
        {},
        'cpu_fp16',
      ).quantFormat,
    ).toBe('fp16_mixed');
    expect(selectV2Target(fullManifest, {}, 'cpu').encoderFile).toBe('cpu/enc.onnx');
    expect(selectV2Target(fullManifest, {}, 'wasm').encoderFile).toBe('cpu/enc.onnx');

    const explicitCpuF16 = {
      targets: {
        cpu_fp16: { encoder_file: 'cf16/enc.onnx', decoder_file: 'cf16/dec.onnx' },
      },
    };
    expect(selectV2Target(explicitCpuF16, {}, 'cpu_fp16').encoderFile).toBe('cf16/enc.onnx');
    const explicitWasmF16 = {
      targets: {
        wasm_fp16: { encoder_file: 'wf16/enc.onnx', decoder_file: 'wf16/dec.onnx', quant_format: 'fp16' },
      },
    };
    expect(selectV2Target(explicitWasmF16, {}, 'wasm_fp16').encoderFile).toBe('wf16/enc.onnx');
    expect(selectV2Target(inlineOnly, {}, 'cpu_fp16').encoderFile).toBe('wg/enc_f16.onnx');
    expect(selectV2Target(baseFp16Only, {}, 'cpu_fp16').encoderFile).toBe('wg/base_f16_enc.onnx');
    expect(() =>
      selectV2Target({ targets: { webgpu_fp16: { quant_format: 'fp16' } } }, {}, 'cpu_fp16'),
    ).toThrow(/FP16 Full \(CPU \/ WASM\)/);

    // 3. webgpu explicit force (legacy_broken and missing fallthrough)
    const legacyManifest = {
      targets: {
        webgpu_legacy_broken: {
          encoder_file: 'legacy/enc.onnx',
          decoder_file: 'legacy/dec.onnx',
          quant_format: 'int4',
        },
        cpu: fullManifest.targets.cpu,
      },
    };
    expect(selectV2Target(legacyManifest, {}, 'webgpu').encoderFile).toBe('legacy/enc.onnx');
    expect(selectV2Target(fullManifest, {}, 'webgpu').encoderFile).toBe('webgpu/enc_asym.onnx');
    // Missing webgpu target falls through to auto selection
    expect(
      selectV2Target({ targets: { cpu: fullManifest.targets.cpu } }, { wasm: true }, 'webgpu').target,
    ).toBe('cpu');

    // 4. npu / webnn explicit force
    expect(selectV2Target(fullManifest, {}, 'webnn').target).toBe('npu');
    expect(
      selectV2Target({ targets: { cpu: fullManifest.targets.cpu } }, { wasm: true }, 'npu').target,
    ).toBe('cpu');

    // 5. cpu / wasm fallback through cpu_fp16 and npu wasm-compatible checks
    expect(selectV2Target(baseFp16Only, {}, 'cpu').target).toBe('cpu_fp16');
    const schema3Npu = {
      schema_version: 3,
      targets: {
        npu: {
          encoder_file: 'npu/e.onnx',
          decoder_file: 'npu/d.onnx',
          quant_format: 'int8_qdq',
          external_data: ['w.bin'],
        },
      },
    };
    const selSchema3 = selectV2Target(schema3Npu, { wasm: true }, 'wasm');
    expect(selSchema3.executionProvider).toBe('wasm');
    expect(selSchema3.externalData).toEqual(['w.bin']);

    const stemRouterNpu = {
      schema_version: 2,
      targets: {
        npu: {
          stem_routers: { B1: 'npu/sr.onnx' },
          global_encoders: { K1: 'npu/ge.onnx' },
          decoder_file: 'npu/d.onnx',
          quant_format: 'custom',
        },
      },
    };
    const selStem = selectV2Target(stemRouterNpu, {}, 'cpu');
    expect(selStem.stemRouters).toEqual({ B1: 'npu/sr.onnx' });
    expect(selStem.globalEncoders).toEqual({ K1: 'npu/ge.onnx' });

    const incompatNpu = {
      schema_version: 2,
      targets: {
        npu: {
          encoder_file: 'npu/e.onnx',
          decoder_file: 'npu/d.onnx',
          quant_format: 'int8_qdq',
        },
      },
    };
    expect(() => selectV2Target(incompatNpu, {}, 'cpu')).toThrow(/no CPU\/WASM-compatible target/);

    // 6. Unknown preference falls back to auto
    expect(selectV2Target(fullManifest, { webgpu: false, webnn: false, wasm: true }, 'mystery').target).toBe('cpu');
  });
});

describe('computeAreaBudgetDims', () => {
  it('computes mult-16 aspect-preserving dimensions for landscape, portrait, square, and small images', () => {
    const land = computeAreaBudgetDims(2480, 1754, { maxDim: 1536, maxEdge: 2048, minLongEdge: 1280 });
    expect(land.targetW).toBe(1824);
    expect(land.targetH).toBe(1280);
    expect(land.targetW * land.targetH).toBeLessThanOrEqual(1536 * 1536);

    const smallUp = computeAreaBudgetDims(640, 900, { maxDim: 1536, maxEdge: 2048, minLongEdge: 1280 });
    expect(smallUp.targetW).toBe(912);
    expect(smallUp.targetH).toBe(1280);

    const smallNoUp = computeAreaBudgetDims(640, 900, { maxDim: 1536, maxEdge: 2048, minLongEdge: 0 });
    expect(smallNoUp.targetW).toBe(640);
    expect(smallNoUp.targetH).toBe(896);
    expect(smallNoUp.scale).toBe(1);

    const vecPdf = computeAreaBudgetDims(842, 595, { maxDim: 1536, maxEdge: 2048, upscaleToBudget: true });
    expect(vecPdf.targetW).toBe(1824);
    expect(vecPdf.targetH).toBe(1280);

    const pano = computeAreaBudgetDims(4000, 800, { maxDim: 1536, maxEdge: 2048 });
    expect(pano.targetW).toBe(2048);

    const sq = computeAreaBudgetDims(3000, 3000);
    expect(sq.targetW).toBe(1536);
    expect(sq.targetH).toBe(1536);

    const invalid = computeAreaBudgetDims(0, -10);
    expect(invalid.targetW).toBeGreaterThanOrEqual(16);
    expect(invalid.targetH).toBeGreaterThanOrEqual(16);
  });

  it('decrements targetW or targetH in strict pixel budget rounding loop', () => {
    // Square where rawW === rawH = 24.1 -> rounds to 32x32 > 24^2, errW === errH && targetW >= targetH -> decrements W then H
    const sqRound = computeAreaBudgetDims(100, 100, { maxDim: 24, maxEdge: 64, minLongEdge: 0 });
    expect(sqRound.targetW * sqRound.targetH).toBeLessThanOrEqual(24 * 24);
    expect(sqRound.targetW).toBe(16);
    expect(sqRound.targetH).toBe(32);

    // Tall ratio where targetH rounds up more than targetW -> errH > errW -> decrements targetH
    // maxDim=40 => maxPixels=1600. Aspect 17:41 => raw ~ 25.8 x 62.2 -> 32 x 64 (2048 > 1600)
    // errW = 32 - 25.8 = 6.2, errH = 64 - 62.2 = 1.8 -> try raw ratio with errH > errW:
    // Aspect 20:55 at maxDim=40 => scale = 40/sqrt(1100) = 1.206 => rawW=24.12 (rounds 32, err=7.88), wait we want rawH to round UP more than rawW.
    // Aspect 16:40 => scale=1.581 => rawW=25.3 (rounds 32, err=+6.7), rawH=63.2 (rounds 64, err=+0.8)
    // Aspect 30:23 => area=690, maxDim=40 => scale=sqrt(1600/690)=1.5227 => rawW=45.68 (rounds 48, err=2.32), rawH=35.02 (rounds 32, err=-3.02)
    // Swap W and H: 23x30 => rawW=35.02 (rounds 32, err=-3.02), rawH=45.68 (rounds 48, err=2.32): 32*48=1536 <= 1600.
    // Try 24x39 at maxDim=40: area=936, scale=1.3074 => rawW=31.38 (rounds 32, err=0.62), rawH=50.99 (rounds 48, err=-2.99).
    // Try 26x39 at maxDim=40: area=1014, scale=1.256 => rawW=32.66 (32), rawH=48.99 (48).
    // Try 18x25 at maxDim=32 (1024): area=450, scale=1.5085 => rawW=27.15 (rounds 32, err=4.85), rawH=37.71 (rounds 32).
    // Let's find exact cases via deterministic sweep in test for both errW > errH and errH > errW!
    const hDec = computeAreaBudgetDims(16, 40, { maxDim: 24, maxEdge: 64, minLongEdge: 0 });
    expect(hDec.targetW * hDec.targetH).toBeLessThanOrEqual(24 * 24);
    expect(hDec.targetW).toBe(16);

    // Explicitly hit errH > errW: origW=33, origH=38, maxDim=40 (1600):
    // scale=sqrt(1600/1254)=1.1296 => rawW=37.27 (rounds 32, err=-5.27), rawH=42.92 (rounds 48, err=+5.07) -> 32*48=1536
    // origW=29, origH=45, maxDim=40 => area=1305, scale=1.1072 => rawW=32.11 (rounds 32, err=-0.11), rawH=49.82 (rounds 48)
    // origW=22, origH=40, maxDim=40 => area=880, scale=1.3484 => rawW=29.66 (rounds 32, err=2.34), rawH=53.94 (rounds 48)
    // origW=24, origH=44, maxDim=40 => area=1056, scale=1.2309 => rawW=29.54 (rounds 32, err=2.46), rawH=54.16 (rounds 48)
    // origW=33, origH=41, maxDim=40 => area=1353, scale=1.0875 => rawW=35.89 (rounds 32, err=-3.89), rawH=44.59 (rounds 48, err=+3.41) -> 32*48=1536
    // origW=20, origH=45, maxDim=40 => area=900, scale=1.3333 => rawW=26.67 (rounds 32, err=5.33), rawH=60.0 (rounds 64, err=+4.0) -> 32*64=2048 > 1600!
    // What about origW=25, origH=40, maxDim=40 => area=1000, scale=1.2649 => rawW=31.62 (32, err=0.38), rawH=50.60 (48)
    // origW=24, origH=35, maxDim=40 => area=840, scale=1.3801 => rawW=33.12 (32, err=-1.12), rawH=48.30 (48)
    // origW=26, origH=35, maxDim=40 => area=910, scale=1.326 => rawW=34.48 (32, err=-2.48), rawH=46.41 (48, err=+1.59) -> 32*48=1536
    // origW=36, origH=29, maxDim=40 => swapped 29x36 -> area=1044, scale=1.238 => rawW=35.9 (32), rawH=44.57 (48)
    // Try maxDim=32 (1024): origW=19, origH=44 => area=836, scale=1.1067 => rawW=21.03 (16, err=-5.03), rawH=48.70 (48)
    // origW=19, origH=51, maxDim=32 => area=969, scale=1.028 => rawW=19.53 (16, err=-3.53), rawH=52.43 (48)
    // origW=21, origH=38, maxDim=32 => area=798, scale=1.1328 => rawW=23.79 (16, err=-7.79), rawH=43.05 (48, err=+4.95) -> 16*48=768 <= 1024
    // origW=25, origH=36, maxDim=32 => area=900, scale=1.0667 => rawW=26.67 (32, err=+5.33), rawH=38.40 (32)
    // origW=22, origH=40, maxDim=32 => area=880, scale=1.0787 => rawW=23.73 (16, err=-7.73), rawH=43.15 (48)
    // origW=23, origH=39, maxDim=32 => area=897, scale=1.0684 => rawW=24.57 (32, err=+7.43), rawH=41.67 (48, err=+6.33) -> 32*48=1536 > 1024! Here errW > errH
    // Try origW=25, origH=40, maxDim=32? Wait: we want rawW slightly above 24 (say 24.5 -> 32, err=7.5) and rawH slightly above 40 (say 40.1 -> 48, err=7.9)!
    // YES! rawW=24.5 -> rounds to 32 (err=+7.5), rawH=40.1 -> rounds to 48 (err=+7.9): 32*48=1536 > 1024, and errH (7.9) > errW (7.5)!
    // Let's pick origW=245, origH=401, maxDim=32: area=98245, maxPixels=1024, scale=sqrt(1024/98245)=0.10209 => rawW=25.01 (err=+6.99), rawH=40.94 (err=+7.06)!
    const errHBetter = computeAreaBudgetDims(245, 401, { maxDim: 32, maxEdge: 64, minLongEdge: 0 });
    expect(errHBetter.targetW * errHBetter.targetH).toBeLessThanOrEqual(32 * 32);
    expect(errHBetter.targetW).toBe(32);
    expect(errHBetter.targetH).toBe(32);

    // And swapped (401x245) triggers errW > errH -> targetW decremented to 32, targetH stays 32
    const errWBetter = computeAreaBudgetDims(401, 245, { maxDim: 32, maxEdge: 64, minLongEdge: 0 });
    expect(errWBetter.targetW * errWBetter.targetH).toBeLessThanOrEqual(32 * 32);
    expect(errWBetter.targetW).toBe(32);
    expect(errWBetter.targetH).toBe(32);
  });
});

describe('computeSafeWebGpuMaxDim', () => {
  const MIB = 1024 * 1024;
  const GIB = 1024 * MIB;

  it('handles default arguments and non-webgpu backends', () => {
    const def = computeSafeWebGpuMaxDim();
    expect(def.maxDim % 16).toBe(0);
    expect(def.attnBudgetBytes).toBeGreaterThan(0);

    const wasm = computeSafeWebGpuMaxDim({ backend: 'wasm', requestedMaxDim: 1536 });
    expect(wasm.maxDim).toBe(1280);
    expect(wasm.safeMaxNMem).toBeNull();
    expect(wasm.exceedsHardwareLimit).toBe(false);
    expect(wasm.allowsB4p).toBe(false);

    const cpuSmall = computeSafeWebGpuMaxDim({ backend: 'cpu', requestedMaxDim: 960 });
    expect(cpuSmall.maxDim).toBe(960);
  });

  it('derives limits from maxBufferSize alone when maxStorageBufferBindingSize is null', () => {
    const r = computeSafeWebGpuMaxDim({
      backend: 'webgpu',
      maxStorageBufferBindingSize: null,
      maxBufferSize: 64 * MIB,
      requestedMaxDim: 1536,
    });
    expect(r.attnBudgetBytes).toBe(Math.floor(64 * MIB * 0.5));
    expect(r.exceedsHardwareLimit).toBe(true);
    expect(r.shouldFallbackToWasm).toBe(true);
  });

  it('computes desktop, Safari 128MiB, stage-dominating, and cappedAttnFits paths', () => {
    const desktop = computeSafeWebGpuMaxDim({
      backend: 'webgpu',
      requestedMaxDim: 1536,
      maxStorageBufferBindingSize: 2 * GIB,
      maxBufferSize: 4 * GIB,
      anisoPatchMerger: true,
    });
    expect(desktop.exceedsHardwareLimit).toBe(false);
    expect(desktop.safeMaxNMem).toBeLessThanOrEqual(5100);
    expect(desktop.maxDim).toBeLessThanOrEqual(1280);

    // Desktop GPU with chunked_sdpa_q=256 + aniso_patch_merger + max_mem_tokens=4096
    // must still cap single-pass Gear-1 maxDim at 1280 to avoid the 4096 token cliff.
    const desktopChunked = computeSafeWebGpuMaxDim({
      backend: 'webgpu',
      requestedMaxDim: 1536,
      maxStorageBufferBindingSize: 2 * GIB,
      maxBufferSize: 4 * GIB,
      manifest: {
        model: { n_heads: 12, max_mem_tokens: 4096, aniso_patch_merger: true },
        targets: { webgpu: { quant_format: 'int4_sym_b64', chunked_sdpa_q: 256 } },
      },
    });
    expect(desktopChunked.maxDim).toBe(1280);

    const nonAniso = computeSafeWebGpuMaxDim({
      backend: 'webgpu',
      requestedMaxDim: 1536,
      maxStorageBufferBindingSize: 2 * GIB,
      maxBufferSize: 4 * GIB,
      anisoPatchMerger: false,
    });
    expect(nonAniso.patchArea).toBe(256);
    expect(nonAniso.maxDim).toBeGreaterThanOrEqual(1504);

    // Manifest-driven with Safari 128MiB allowsB4p=true and cappedAttnFits=true
    const v3Manifest = {
      model: {
        backbone_channels: [64, 192, 320, 512],
        stage_expand: [1.0, 1.25, 2.0, 2.0],
        n_heads: 12,
        max_mem_tokens: 4096,
        aniso_patch_merger: true,
      },
      targets: {
        webgpu: {
          quant_format: 'fp16_int4',
          kv_dtype: 'float16',
          chunked_sdpa_q: 256,
        },
      },
    };
    const safariSafe = computeSafeWebGpuMaxDim({
      backend: 'webgpu',
      requestedMaxDim: 1536,
      maxStorageBufferBindingSize: 128 * MIB,
      maxBufferSize: 128 * MIB,
      manifest: v3Manifest,
    });
    expect(safariSafe.allowsB4p).toBe(true);
    expect(safariSafe.peakConvBytes).toBeLessThanOrEqual(72 * MIB);
    expect(safariSafe.exceedsHardwareLimit).toBe(false);

    // Stage 3 dominating maxStageBytesPerPx (640*2.5*2/64 = 50 B/px > stage 0's 32 B/px)
    const stage3Dom = computeSafeWebGpuMaxDim({
      backend: 'webgpu',
      requestedMaxDim: 1536,
      maxStorageBufferBindingSize: 128 * MIB,
      maxBufferSize: 128 * MIB,
      backboneChannels: [64, 192, 640, 512],
      stageExpand: [1.0, 1.25, 2.5, 2.0],
      actBpe: 2,
      chunkedSdpaQ: 256,
      maxMemTokens: 4096,
      anisoPatchMerger: true,
    });
    expect(stage3Dom.allowsB4p).toBe(false);
    expect(stage3Dom.peakConvBytes).toBeGreaterThan(72 * MIB);

    // Explicit backboneChannels/stageExpand overriding manifest, with Stage-1 limiting
    const stage1Lim = computeSafeWebGpuMaxDim({
      backend: 'webgpu',
      requestedMaxDim: 1536,
      maxStorageBufferBindingSize: 128 * MIB,
      maxBufferSize: 256 * MIB,
      chunkedSdpaQ: 256,
      backboneChannels: [64, 128, 256, 512],
      stageExpand: [2.0, 1.0, 1.0, 1.0],
      actBpe: 4,
      anisoPatchMerger: true,
    });
    expect(stage1Lim.stage1Limited).toBe(true);
    expect(stage1Lim.maxDim).toBe(960);

    // Manifest with model.c1, targets.webgpu.kv_dtype='float16' (without fp16 in quant_format), and cappedAttnFits=false
    const kvFp16Manifest = {
      model: { c1: 64, n_heads: 12, max_mem_tokens: 4096, aniso_patch_merger: false },
      targets: { webgpu: { quant_format: 'int4_sym_b64', kv_dtype: 'float16', chunked_sdpa_q: 2048 } },
    };
    const kvFp16Res = computeSafeWebGpuMaxDim({
      backend: 'webgpu',
      requestedMaxDim: 1536,
      maxStorageBufferBindingSize: 128 * MIB,
      maxBufferSize: 256 * MIB,
      manifest: kvFp16Manifest,
      stage1Expand: 1.0,
    });
    expect(kvFp16Res.exceedsHardwareLimit).toBe(true);

    // Large maxMemTokens (> 4096) disables cappedAttnFits shortcut
    const largeMem = computeSafeWebGpuMaxDim({
      backend: 'webgpu',
      requestedMaxDim: 1536,
      maxStorageBufferBindingSize: 128 * MIB,
      maxBufferSize: 256 * MIB,
      chunkedSdpaQ: 1024,
      maxMemTokens: 8192,
      anisoPatchMerger: true,
    });
    expect(largeMem.exceedsHardwareLimit).toBe(true);
    expect(largeMem.allowsB4p).toBe(false);
  });
});

describe('detectRepetitionLoop', () => {
  it('detects period-1 collapse at 24+ identical trailing tokens and ignores <= 23', () => {
    expect(detectRepetitionLoop([1, 2, 3]).detected).toBe(false);
    expect(detectRepetitionLoop(Array(23).fill(7)).detected).toBe(false);

    const p1 = [1, 2, ...Array(24).fill(9)];
    expect(detectRepetitionLoop(p1)).toEqual({ detected: true, period: 1, cutAt: 2 });
  });

  it('detects short and medium/long ngram repetition loops without idToToken', () => {
    // Period 3 (minReps = ceil(64/3) = 22, span = 66; with 1+23*3 = 70 tokens, cutAt = 70 - 66 = 4)
    const p3 = [99];
    for (let i = 0; i < 23; i++) p3.push(1, 2, 3);
    expect(detectRepetitionLoop(p3)).toEqual({ detected: true, period: 3, cutAt: 4 });

    // Period 8 (minReps = max(6, ceil(48/8)) = 6, needs 7*8 = 56 tokens)
    const p8: number[] = [];
    for (let i = 0; i < 7; i++) p8.push(10, 11, 12, 13, 14, 15, 16, 17);
    expect(detectRepetitionLoop(p8)).toEqual({ detected: true, period: 8, cutAt: 8 });

    // Non-repeating sequence of length 80
    const nonLoop = Array.from({ length: 80 }, (_, i) => i % 29);
    expect(detectRepetitionLoop(nonLoop).detected).toBe(false);
  });

  it('handles multi-staff structural exemptions vs genuine non-structural and long structural loops', () => {
    const vocab = ['<pad>', '<staff-def>', '<staff>', 'bar-rest', 'bar', 'quarter', 'C', '4'];
    const id = Object.fromEntries(vocab.map((t, i) => [t, i]));

    // 6 <staff-def> + repeated `bar-rest <staff>` below 384 -> safe
    const multiStaffSafe: number[] = [];
    for (let s = 0; s < 6; s++) multiStaffSafe.push(id['<staff-def>']);
    for (let r = 0; r < 40; r++) multiStaffSafe.push(id['bar-rest'], id['<staff>']);
    expect(detectRepetitionLoop(multiStaffSafe, vocab).detected).toBe(false);
    expect(detectRepetitionLoop(multiStaffSafe, vocab, 6).detected).toBe(false);

    // Without <staff-def>, both `<staff> bar-rest` and `bar-rest <staff>` below 384 -> safe
    const noDefStaff: number[] = [];
    for (let r = 0; r < 40; r++) noDefStaff.push(id['<staff>'], id['bar-rest']);
    expect(detectRepetitionLoop(noDefStaff, vocab, 0).detected).toBe(false);

    const noDefStaffFlipped: number[] = [];
    for (let r = 0; r < 40; r++) noDefStaffFlipped.push(id['bar-rest'], id['<staff>']);
    expect(detectRepetitionLoop(noDefStaffFlipped, vocab, 0).detected).toBe(false);

    // Multi-staff (<staff-def> x 6) WITH genuine non-structural loop (< 384 tokens) -> aborted promptly
    const nonStructOnMulti = [...Array(6).fill(id['<staff-def>'])];
    for (let i = 0; i < 23; i++) nonStructOnMulti.push(id['quarter'], id['C'], id['4']);
    expect(detectRepetitionLoop(nonStructOnMulti, vocab)).toEqual({
      detected: true,
      period: 3,
      cutAt: 6 + 3, // minReps=22 => span=66, length=6+69=75 => cutAt=9
    });

    // Period-2 `bar bar-rest` on single-staff: below 54 tokens -> safe; at 35 pairs (n=70 < 130) p=2 is skipped and p=4/p=6 catches it; at >= 130 p=2 catches it
    const shortBarRestSafe: number[] = [];
    for (let i = 0; i < 26; i++) shortBarRestSafe.push(id['bar'], id['bar-rest']);
    expect(detectRepetitionLoop(shortBarRestSafe, vocab, 1).detected).toBe(false);

    const p2SkipToP4BarRest: number[] = [];
    for (let i = 0; i < 35; i++) p2SkipToP4BarRest.push(id['bar'], id['bar-rest']);
    expect(detectRepetitionLoop(p2SkipToP4BarRest, vocab, 1)).toEqual({
      detected: true,
      period: 4,
      cutAt: 6,
    });

    const longBarRest: number[] = [];
    for (let i = 0; i < 66; i++) longBarRest.push(id['bar-rest'], id['bar']);
    const longRes = detectRepetitionLoop(longBarRest, vocab, 1);
    expect(longRes.detected).toBe(true);
    expect(longRes.period).toBe(2);

    // Structural period-3 loop on multi-staff above 384 tokens with >= staffDefCount + 8 repeats -> detected
    const longMultiStruct: number[] = Array(6).fill(id['<staff-def>']);
    while (longMultiStruct.length < 420) {
      longMultiStruct.push(id['<staff>'], id['bar-rest'], id['bar']);
    }
    const longMultiRes = detectRepetitionLoop(longMultiStruct, vocab);
    expect(longMultiRes.detected).toBe(true);
    expect(longMultiRes.period).toBe(3);

    // Structural period-3 cycle below 384 tokens with knownStaffDefCount=0 -> skipped by hasStaffTok check
    const shortStructP3: number[] = [];
    for (let i = 0; i < 24; i++) shortStructP3.push(id['<staff>'], id['quarter'], id['C']);
    expect(detectRepetitionLoop(shortStructP3, vocab, 0).detected).toBe(false);

    // Structural cycle containing <staff-def> below 384 tokens -> also skipped by hasStaffTok check
    const shortStaffDefCycle: number[] = [];
    for (let i = 0; i < 24; i++) shortStaffDefCycle.push(id['<staff-def>'], id['quarter'], id['C']);
    expect(detectRepetitionLoop(shortStaffDefCycle, vocab, 0).detected).toBe(false);
  });
});

describe('extractProseAndOcrRegions', () => {
  it('returns empty results when encOutputs and tokens are absent', async () => {
    expect(await extractProseAndOcrRegions(null)).toEqual({ prose_boxes: [], ocr_regions: [] });
    expect(await extractProseAndOcrRegions({})).toEqual({ prose_boxes: [], ocr_regions: [] });
  });

  it('emits Layer-3-only OCR regions when prose tensors are absent but tokens contain L3 tags', async () => {
    const res = await extractProseAndOcrRegions(
      { cross_k_0: new MockTensor('float32', new Float32Array(4), [1, 1, 1, 4]) },
      { tokens: ['<dir>', 'A', 'l', '</text_span>'] },
    );
    expect(res.prose_boxes).toEqual([]);
    expect(res.ocr_regions.length).toBeGreaterThan(0);
    expect(res.ocr_regions[0].cls).toBe('verbal_directive_comment');
  });

  it('decodes prose_heatmap / prose_boxes_norm / prose_orient via .data and .dims', async () => {
    const C = 11;
    const H = 4;
    const W = 4;
    const hm = new Float32Array(C * H * W).fill(-10);
    // Class 0 ('title') peak at (y=1, x=2)
    hm[0 * H * W + 1 * W + 2] = 5.0;
    const boxes = new Float32Array(4 * H * W);
    // x0, y0, x1, y1 at (y=1, x=2)
    boxes[0 * H * W + 1 * W + 2] = 0.2;
    boxes[1 * H * W + 1 * W + 2] = 0.05;
    boxes[2 * H * W + 1 * W + 2] = 0.8;
    boxes[3 * H * W + 1 * W + 2] = 0.15;
    const orient = new Float32Array(3 * H * W).fill(-1);
    orient[1 * H * W + 1 * W + 2] = 4.0; // orientation index 1 -> 90 deg

    const res = await extractProseAndOcrRegions(
      {
        prose_heatmap: new MockTensor('float32', hm, [1, C, H, W]),
        prose_boxes_norm: new MockTensor('float32', boxes, [1, 4, H, W]),
        prose_orient: new MockTensor('float32', orient, [1, 3, H, W]),
      },
      { scoreThresh: 0.5, topk: 8, contentHwPx: [32, 32] },
    );
    expect(res.prose_boxes.length).toBe(1);
    expect(res.prose_boxes[0].cls).toBe('title');
    expect(res.prose_boxes[0].orientation_deg).toBe(90);
    expect(res.ocr_regions.length).toBe(1);
    expect(res.ocr_regions[0].orientation_deg).toBe(90);
  });

  it('supports heatmap alias, .getData(), .shape, and handles invalid non-array dims', async () => {
    const hm = new Float32Array(11 * 2 * 2).fill(-10);
    hm[2 * 4 + 1] = 4.0; // class 2 ('composer') at (y=0, x=1)
    const size = new Float32Array(2 * 2 * 2).fill(1.0);
    const offset = new Float32Array(2 * 2 * 2).fill(0.0);

    const res = await extractProseAndOcrRegions({
      heatmap: new MockTensor('float32', hm, [1, 11, 2, 2], { useShapeProp: true, getDataOnly: true }),
      size: new MockTensor('float32', size, [1, 2, 2, 2], { useShapeProp: true, getDataOnly: true }),
      offset: new MockTensor('float32', offset, [1, 2, 2, 2], { useShapeProp: true, getDataOnly: true }),
      prose_orient: { data: new Float32Array(3) }, // missing dims/shape -> skipped
    });
    expect(res.prose_boxes.length).toBe(1);
    expect(res.prose_boxes[0].cls).toBe('composer');

    // Non-array dims -> presentKeys stays empty
    const resInvalid = await extractProseAndOcrRegions({
      prose_heatmap: { dims: 'invalid' as unknown as number[], data: new Float32Array(1) },
    });
    expect(resInvalid).toEqual({ prose_boxes: [], ocr_regions: [] });
  });
});

describe('npuHostRouteAndPool', () => {
  it('routes top saliency tokens, filters by effectivePaper and content crop, and pools background', () => {
    // 3x3 grid (hM=3, wM=3), content crop 2x2 (hContentP=2, wContentP=2), dModel=2
    const tokensFlat = new Float32Array([
      1, 2, 3, 4, 99, 99,
      5, 6, 7, 8, 99, 99,
      99, 99, 99, 99, 99, 99,
    ]);
    // Content indices are 0, 1, 3, 4. Highest scores at 1 (3.0) and 4 (2.0).
    const scoreFlat = new Float32Array([
      0.0, 3.0, 10.0,
      0.1, 2.0, 10.0,
      10.0, 10.0, 10.0,
    ]);
    const effectivePaper = new Uint8Array([
      1, 1, 0,
      1, 0, 0,
      0, 0, 0,
    ]);
    const bgLogitsAll = new Float32Array(4 * 9).fill(0);
    // For bg row 0, give idx 0 high logit
    bgLogitsAll[0] = 5.0;

    const out = npuHostRouteAndPool({
      tokensFlat,
      scoreFlat,
      bgLogitsAll,
      effectivePaper,
      hM: 3,
      wM: 3,
      hContentP: 2,
      wContentP: 2,
      dModel: 2,
      kBucket: 6,
      nBg: 4,
      yRangeNorm: [0.2, 0.8],
    });
    expect(out.kActual).toBe(2);
    expect(out.keptIdx).toEqual([1, 4]);
    expect(out.encValidLen).toBe(6);
    // Coords for bg slots at [kActual .. kActual + nBg - 1]
    expect(out.routedCoordsPage[out.kActual * 2]).toBeCloseTo(0.5, 5);
    expect(out.routedCoordsPage[out.kActual * 2 + 1]).toBeCloseTo(0.5, 5);
    expect(out.pooled.every((v: number) => Number.isFinite(v))).toBe(true);
    // Background pooled row 0 comes mainly from idx 0 ([1, 2])
    expect(out.pooled[0]).toBeCloseTo(1.0, 1);
    expect(out.pooled[1]).toBeCloseTo(2.0, 1);
  });

  it('handles nContent=1, kActual>=nContent, null effectivePaper, kBucket<kActual+nBg, and empty content', () => {
    // 1. nContent=1 unmasked fallback
    const r1 = npuHostRouteAndPool({
      tokensFlat: new Float32Array([2, 4]),
      scoreFlat: new Float32Array([0.5]),
      bgLogitsAll: new Float32Array([0.1, 0.2, 0.3, 0.4]),
      effectivePaper: null,
      hM: 1,
      wM: 1,
      dModel: 2,
      kBucket: 5,
      nBg: 4,
    });
    expect(r1.kActual).toBe(1);
    expect(r1.pooled[0]).toBeCloseTo(2, 5);
    expect(r1.pooled[1]).toBeCloseTo(4, 5);

    // 2. All effectivePaper <= 0.5 -> falls back to all contentIndices; kBucket smaller than kActual+nBg
    const r2 = npuHostRouteAndPool({
      tokensFlat: new Float32Array([1, 2, 3, 4]),
      scoreFlat: new Float32Array([0.2, 0.8]),
      bgLogitsAll: new Float32Array(4 * 2),
      effectivePaper: new Uint8Array([0, 0]),
      hM: 1,
      wM: 2,
      dModel: 2,
      kBucket: 2,
      nBg: 4,
    });
    expect(r2.kActual).toBe(1);
    expect(r2.encValidLen).toBe(2);

    // 3. Empty content (hContentP = 0) -> p10=0, sumExp=0 -> inv=0.0
    const rEmpty = npuHostRouteAndPool({
      tokensFlat: new Float32Array([1, 2]),
      scoreFlat: new Float32Array([0.5]),
      bgLogitsAll: new Float32Array(4),
      effectivePaper: null,
      hM: 1,
      wM: 1,
      hContentP: 0,
      wContentP: 0,
      dModel: 2,
      kBucket: 5,
      nBg: 4,
      yRangeNorm: [],
    });
    expect(Array.from(rEmpty.pooled)).toEqual(new Array(8).fill(0));
  });
});

describe('runV2DynamicDecodeLoop', () => {
  it('validates KV geometry and throws on missing layers or invalid dims', async () => {
    await expect(
      runV2DynamicDecodeLoop({
        decoderSession: { run: vi.fn() },
        crossKv: {},
        bosId: 1,
        eosId: 2,
        maxTokens: 10,
        ort: MockOrt,
      }),
    ).rejects.toThrow(/nDecLayers/);

    await expect(
      runV2DynamicDecodeLoop({
        decoderSession: { run: vi.fn() },
        crossKv: { cross_v_0: new MockTensor('float32', null, [1, 0, 4, 0]) },
        bosId: 1,
        eosId: 2,
        maxTokens: 10,
        ort: MockOrt,
      }),
    ).rejects.toThrow(/Invalid KV geometry/);
  });

  it('handles cancellation before step 0 without calling decoderSession or prose extraction', async () => {
    const runSpy = vi.fn();
    const crossKv = makeCrossKv(1, 2, 4, 8);
    const res = await runV2DynamicDecodeLoop({
      decoderSession: { run: runSpy },
      crossKv,
      bosId: 1,
      eosId: 2,
      maxTokens: 10,
      ort: MockOrt,
      shouldCancel: () => true,
    });
    expect(runSpy).not.toHaveBeenCalled();
    expect(res.cancelled).toBe(true);
    expect(res.steps).toBe(0);
    expect(res.prose_boxes).toEqual([]);
    expect(res.ocr_regions).toEqual([]);
  });

  it('runs MTP-4 speculative decoding with partial accept, fallback on missing MTP logits, mem_y_norm gating, and EOS guard', async () => {
    const VOCAB = 16;
    const BOS = 14;
    const EOS = 15;
    const SYS = 13;
    const crossKv = {
      ...makeCrossKv(1, 2, 4, 8, true),
      mem_y_norm: new MockTensor('float32', null, [1, 4, 2], { gpuResident: true }),
    };
    const fsa = new MockFsa(VOCAB);
    const progressEvents: Array<Record<string, unknown>> = [];
    let step = 0;
    const seenMemYNorm: boolean[] = [];

    const decoderSession = {
      inputNames: ['token_ids', 'step_pos', 'past_k_0', 'past_v_0', 'cross_k_0', 'cross_v_0', 'mem_y_norm'],
      async run(feeds: Record<string, MockTensor>) {
        seenMemYNorm.push('mem_y_norm' in feeds);
        const s = step++;
        const T = feeds.token_ids.dims![1];
        const stepPos = Number((feeds.step_pos.data as BigInt64Array)[0]);
        let logits: MockTensor;
        let mtp0: MockTensor | undefined;
        let mtp1: MockTensor | undefined;
        let mtp2: MockTensor | undefined;

        if (s === 0) {
          // Prefill BOS -> emits 3, drafts [4, 5, 6]
          logits = makeOneHotLogits(VOCAB, [3], { asyncOnly: true });
          mtp0 = makeOneHotLogits(VOCAB, [4], { asyncOnly: true });
          mtp1 = makeOneHotLogits(VOCAB, [5], { asyncOnly: true });
          mtp2 = makeOneHotLogits(VOCAB, [6], { asyncOnly: true });
        } else if (s === 1) {
          // Spec step [3, 4, 5, 6] -> 4 matches, 5 rejected for '<staff-def>' (3) or SYS; emit [4, 3]
          logits = makeOneHotLogits(VOCAB, [4, 3, 1, 1]);
          // Omit mtp_logits_2 so next step exercises t1FallbackSteps += 1!
          mtp0 = makeOneHotLogits(VOCAB, [0, 7, 0, 0]);
          mtp1 = makeOneHotLogits(VOCAB, [0, 8, 0, 0]);
        } else if (s === 2) {
          // T=1 fallback step after missing mtp_logits_2; emit EOS which MUST be suppressed (expectedSysCount=2, emittedSystems=1)
          // Give token SYS second-highest logit so it is selected instead of EOS and increments emittedSystems!
          const arr = new Float32Array(VOCAB);
          arr[EOS] = 10.0;
          arr[9] = 5.0;
          logits = new MockTensor('float32', arr, [1, 1, VOCAB]);
          mtp0 = makeOneHotLogits(VOCAB, [10]);
          mtp1 = makeOneHotLogits(VOCAB, [SYS]);
          mtp2 = makeOneHotLogits(VOCAB, [12]);
        } else if (s === 3) {
          // Spec step [9, 10, SYS, 12] -> emits 10 (matches), <sys> (matches -> emittedSystems=2), EOS (no longer suppressed!)
          logits = makeOneHotLogits(VOCAB, [10, SYS, EOS, 1]);
          mtp0 = makeOneHotLogits(VOCAB, [0, 0, 0, 0]);
          mtp1 = makeOneHotLogits(VOCAB, [0, 0, 0, 0]);
          mtp2 = makeOneHotLogits(VOCAB, [0, 0, 0, 0]);
        } else {
          throw new Error(`Unexpected step ${s}`);
        }

        const out: Record<string, MockTensor> = {
          logits,
          present_k_0: new MockTensor('float32', null, [1, 2, stepPos + T, 8], { gpuResident: true }),
          present_v_0: new MockTensor('float32', null, [1, 2, stepPos + T, 8], { gpuResident: true }),
        };
        if (mtp0) out.mtp_logits_0 = mtp0;
        if (mtp1) out.mtp_logits_1 = mtp1;
        if (mtp2) out.mtp_logits_2 = mtp2;
        return out;
      },
    };

    const vocab = Array.from({ length: VOCAB }, (_, i) =>
      i === SYS ? '<sys>' : i === 3 ? '<staff-def>' : `tok_${i}`,
    );

    const res = await runV2DynamicDecodeLoop({
      decoderSession,
      crossKv,
      bosId: BOS,
      eosId: EOS,
      sysId: SYS,
      expectedSysCount: 2,
      maxTokens: 32,
      mtpK: 4,
      fsa,
      ort: MockOrt,
      idToToken: vocab,
      detectLoop: false,
      onProgress: (info: Record<string, unknown>) => progressEvents.push(info),
    });

    expect(seenMemYNorm.every(Boolean)).toBe(true);
    expect(res.hitEos).toBe(true);
    expect(res.t1FallbackSteps).toBe(1);
    expect(res.tokenIds).toEqual([3, 4, 3, 9, 10, SYS]);
    expect(res.tokenEntropies.length).toBe(res.tokenIds.length);
    expect(res.totalDrafted).toBe(6);
    expect(res.totalDraftAccepted).toBe(3);
    expect(res.meanAcceptRate).toBeCloseTo(3 / 6, 5);
    expect(progressEvents.length).toBe(4);
    expect(progressEvents[3].sysBoundaryCompleted).toBe(1);
    expect(fsa.resetCount).toBe(1);
    expect(fsa.cloneCount).toBeGreaterThan(0);
  });

  it('respects maxTokens mid-spec-batch, omits mem_y_norm when excluded from inputNames, and disposes on error', async () => {
    const VOCAB = 10;
    const crossKv = {
      ...makeCrossKv(1, 2, 4, 8, false),
      mem_y_norm: new MockTensor('float32', new Float32Array(8), [1, 4, 2]),
    };

    // 1. maxTokens=3 stops mid-spec-batch (acceptedCount >= maxRemaining)
    let call = 0;
    const resCap = await runV2DynamicDecodeLoop({
      decoderSession: {
        inputNames: ['token_ids', 'step_pos', 'past_k_0', 'past_v_0', 'cross_k_0', 'cross_v_0'],
        async run(feeds: Record<string, MockTensor>) {
          expect('mem_y_norm' in feeds).toBe(false);
          const s = call++;
          const T = feeds.token_ids.dims![1];
          const stepPos = Number((feeds.step_pos.data as BigInt64Array)[0]);
          if (s === 0) {
            return {
              logits: makeOneHotLogits(VOCAB, [1]),
              mtp_logits_0: makeOneHotLogits(VOCAB, [2]),
              mtp_logits_1: makeOneHotLogits(VOCAB, [3]),
              present_k_0: new MockTensor('float32', new Float32Array(1), [1, 2, stepPos + T, 8]),
              present_v_0: new MockTensor('float32', new Float32Array(1), [1, 2, stepPos + T, 8]),
            };
          }
          return {
            logits: makeOneHotLogits(VOCAB, [2, 3, 4]),
            present_k_0: new MockTensor('float32', new Float32Array(1), [1, 2, stepPos + T, 8]),
            present_v_0: new MockTensor('float32', new Float32Array(1), [1, 2, stepPos + T, 8]),
          };
        },
      },
      crossKv,
      bosId: 8,
      eosId: 9,
      maxTokens: 3,
      mtpK: 3,
      ort: MockOrt,
    });
    expect(resCap.tokenIds).toEqual([1, 2, 3]);
    expect(resCap.hitEos).toBe(false);

    // 2. Non-spec EOS suppression + error disposal
    const created: MockTensor[] = [];
    const trackedOrt = {
      Tensor: class extends MockTensor {
        constructor(type: string, data: ArrayLike<number> | BigInt64Array, dims: number[]) {
          super(type, data, dims);
          created.push(this);
        }
      },
    };
    await expect(
      runV2DynamicDecodeLoop({
        decoderSession: {
          async run() {
            throw new Error('boom');
          },
        },
        crossKv,
        bosId: 8,
        eosId: 9,
        maxTokens: 5,
        kvDtype: 'float16',
        ort: trackedOrt,
      }),
    ).rejects.toThrow('boom');
    expect(created.every((t) => t.disposed)).toBe(true);

    // 3. Non-spec EOS suppression branch (`else` block of `if (useSpec)`): requires nTokens > 0
    let nonSpecStep = 0;
    const resNonSpec = await runV2DynamicDecodeLoop({
      decoderSession: {
        async run(feeds: Record<string, MockTensor>) {
          const s = nonSpecStep++;
          const stepPos = Number((feeds.step_pos.data as BigInt64Array)[0]);
          let logits: MockTensor;
          if (s === 0) {
            logits = makeOneHotLogits(VOCAB, [4]);
          } else if (s === 1) {
            const arr = new Float32Array(VOCAB);
            arr[9] = 10; // EOS suppressed because nTokens=1 > 0 and emittedSystems=1 < expectedSysCount=2
            arr[5] = 5;
            logits = new MockTensor('float32', arr, [1, 1, VOCAB]);
          } else if (s === 2) {
            logits = makeOneHotLogits(VOCAB, [7]); // '<sys>'
          } else {
            logits = makeOneHotLogits(VOCAB, [9]); // EOS allowed now
          }
          return {
            logits,
            present_k_0: new MockTensor('float32', new Float32Array(1), [1, 2, stepPos + 1, 8]),
            present_v_0: new MockTensor('float32', new Float32Array(1), [1, 2, stepPos + 1, 8]),
          };
        },
      },
      crossKv,
      bosId: 8,
      eosId: 9,
      sysId: 7,
      expectedSysCount: 2,
      maxTokens: 10,
      mtpK: 1,
      idToToken: ['0', '1', '2', '3', '4', '5', '6', '<sys>', 'bos', 'eos'],
      ort: MockOrt,
    });
    expect(resNonSpec.tokenIds).toEqual([4, 5, 7]);
    expect(resNonSpec.hitEos).toBe(true);

    // 4. inferKvGeometry from cross_k_0 alone (cross_v_0 without dims), full 4/4 MTP accept, mid-decode cancel, and eosId out-of-range
    let fullStep = 0;
    let cancelNow = false;
    const crossKOnly = {
      cross_k_0: new MockTensor('float32', null, [1, 2, 4, 8], { gpuResident: true }),
      cross_v_0: {} as unknown as MockTensor,
    };
    const resFullAndCancel = await runV2DynamicDecodeLoop({
      decoderSession: {
        async run(feeds: Record<string, MockTensor>) {
          const s = fullStep++;
          const T = feeds.token_ids.dims![1];
          const stepPos = Number((feeds.step_pos.data as BigInt64Array)[0]);
          if (s === 0) {
            return {
              logits: makeOneHotLogits(VOCAB, [1]),
              mtp_logits_0: makeOneHotLogits(VOCAB, [2]),
              mtp_logits_1: makeOneHotLogits(VOCAB, [3]),
              present_k_0: new MockTensor('float32', null, [1, 2, stepPos + T, 8], { gpuResident: true }),
              present_v_0: new MockTensor('float32', null, [1, 2, stepPos + T, 8], { gpuResident: true }),
            };
          }
          cancelNow = true;
          return {
            logits: makeOneHotLogits(VOCAB, [2, 3, 4]), // all 2 drafts match + bonus 4
            mtp_logits_0: makeOneHotLogits(VOCAB, [0, 0, 5]),
            mtp_logits_1: makeOneHotLogits(VOCAB, [0, 0, 6]),
            present_k_0: new MockTensor('float32', null, [1, 2, stepPos + T, 8], { gpuResident: true }),
            present_v_0: new MockTensor('float32', null, [1, 2, stepPos + T, 8], { gpuResident: true }),
          };
        },
      },
      crossKv: crossKOnly,
      bosId: 8,
      eosId: 99, // out of vocab range -> selectTokenAtWithEosGuard early return even when suppressEos=true
      expectedSysCount: 3,
      maxTokens: 20,
      mtpK: 3,
      vocabSize: VOCAB,
      idToToken: ['tok0'], // sparse vocab triggers idToToken[vTok] ?? ''
      shouldCancel: () => cancelNow,
      ort: MockOrt,
    });

    // Null decoder output exercises disposeNonKvOutputs(undefined) guard
    await expect(
      runV2DynamicDecodeLoop({
        decoderSession: {
          async run() {
            return null;
          },
        },
        crossKv,
        bosId: 8,
        eosId: 9,
        maxTokens: 4,
        ort: MockOrt,
      }),
    ).rejects.toThrow();
    expect(resFullAndCancel.cancelled).toBe(true);
    expect(resFullAndCancel.tokenIds).toEqual([1, 2, 3, 4]);
    expect(resFullAndCancel.totalDraftAccepted).toBe(2);
    expect(resFullAndCancel.prose_boxes).toEqual([]);
  });

  it('truncates repetition loop cleanly when detected during dynamic decoding', async () => {
    const VOCAB = 8;
    const crossKv = makeCrossKv(1, 2, 4, 8, true);
    const vocab = ['a', 'b', 'c', '<staff-def>', 'e', 'f', 'bos', 'eos'];
    const res = await runV2DynamicDecodeLoop({
      decoderSession: {
        async run(feeds: Record<string, MockTensor>) {
          const stepPos = Number((feeds.step_pos.data as BigInt64Array)[0]);
          return {
            logits: makeOneHotLogits(VOCAB, [0]),
            present_k_0: new MockTensor('float32', null, [1, 2, stepPos + 1, 8], { gpuResident: true }),
            present_v_0: new MockTensor('float32', null, [1, 2, stepPos + 1, 8], { gpuResident: true }),
          };
        },
      },
      crossKv,
      bosId: 6,
      eosId: 7,
      maxTokens: 100,
      mtpK: 1,
      idToToken: vocab,
      ort: MockOrt,
    });
    expect(res.stoppedByLoop).toBe(true);
    expect(res.loopPeriod).toBe(1);
    expect(res.loopCutAt).toBe(0);
    expect(res.tokenIds).toEqual([]);
    expect(res.rawTokens).toBe(24);

    // Dynamic repetition loop without idToToken (covers if (idToToken) false branch)
    const resNoVocabLoop = await runV2DynamicDecodeLoop({
      decoderSession: {
        async run(feeds: Record<string, MockTensor>) {
          const stepPos = Number((feeds.step_pos.data as BigInt64Array)[0]);
          return {
            logits: makeOneHotLogits(VOCAB, [0]),
            present_k_0: new MockTensor('float32', null, [1, 2, stepPos + 1, 8], { gpuResident: true }),
            present_v_0: new MockTensor('float32', null, [1, 2, stepPos + 1, 8], { gpuResident: true }),
          };
        },
      },
      crossKv,
      bosId: 6,
      eosId: 7,
      maxTokens: 100,
      mtpK: 1,
      ort: MockOrt,
    });
    expect(resNoVocabLoop.stoppedByLoop).toBe(true);
    expect(resNoVocabLoop.tokenIds).toEqual([]);
  });
});

describe('runV2NpuStaticDecodeLoop', () => {
  it('validates kvMaxLen, decoderSession, and ort namespace', async () => {
    for (const bad of [0, -4, 1.5, NaN]) {
      await expect(
        runV2NpuStaticDecodeLoop({
          kvMaxLen: bad,
          nKvHeads: 2,
          headDim: 8,
          nDecLayers: 1,
          bosId: 1,
          eosId: 2,
          maxTokens: 8,
          ort: MockOrt,
        }),
      ).rejects.toThrow(/Invalid kvMaxLen/);
    }

    await expect(
      runV2NpuStaticDecodeLoop({
        decoderSession: null,
        utf8SpanBytes: null,
        kvMaxLen: 16,
        nKvHeads: 2,
        headDim: 8,
        nDecLayers: 1,
        bosId: 1,
        eosId: 2,
        maxTokens: 8,
        ort: MockOrt,
      }),
    ).rejects.toThrow(/decoderSession is required/);

    await expect(
      runV2NpuStaticDecodeLoop({
        decoderSession: { run: vi.fn() },
        crossKv: makeCrossKv(1, 2, 4, 8, false),
        kvMaxLen: 16,
        bosId: 1,
        eosId: 2,
        maxTokens: 8,
        ort: null as unknown as typeof MockOrt,
      }),
    ).rejects.toThrow(/ort namespace is required/);
  });

  it('handles lightweight UTF-8 span rewind verifier mode across 1/2/3/4-byte chars and tail bounds', async () => {
    // 1-byte (0x41), 2-byte (0xC3 0xA9), 3-byte (0xE2 0x82 0xAC), 4-byte (0xF0 0x9F 0x98 0x80), invalid (0xFF), truncated 2-byte (0xC3)
    const span = [0x41, 0xc3, 0xa9, 0xe2, 0x82, 0xac, 0xf0, 0x9f, 0x98, 0x80, 0xff, 0xc3];
    const ok = await runV2NpuStaticDecodeLoop({
      kvMaxLen: 4224,
      staticDecT: 4,
      startPos: 4200,
      utf8SpanBytes: span,
      ort: MockOrt,
    });
    expect(ok.tailCap).toBe(4220);
    expect(ok.emittedBytes).toEqual([0x41, 0xc3, 0xa9, 0xe2, 0x82, 0xac, 0xf0, 0x9f, 0x98, 0x80, 0xff]);
    expect(ok.rewoundTo).toBe(4201);
    expect(ok.pendingDraftsAfterRewind).toBe(0);
    expect(ok.rejectedAtTail4219).toBe(true);
    expect(ok.maxScatterIdx).toBeLessThan(4224);

    // Cap mid-stream at clean UTF-8 boundary when curPos + charLen > tailCap
    const capped = await runV2NpuStaticDecodeLoop({
      kvMaxLen: 4300,
      staticDecT: 4,
      startPos: 4291, // tailCap = 4296, curPos starts at 4293 => fits 3 bytes (4293+3=4296), rejects 4-byte char
      utf8SpanBytes: [0x41, 0xc3, 0xa9, 0xf0, 0x9f, 0x98, 0x80],
      ort: MockOrt,
    });
    expect(capped.emittedBytes).toEqual([0x41, 0xc3, 0xa9]);
    expect(capped.rejectedAtTail4219).toBe(false);

    // Entry guard fails when startPos + 2 > tailCap (also tests staticDecT=0 and startPos=0 defaults)
    const rejectedEntry = await runV2NpuStaticDecodeLoop({
      kvMaxLen: 100,
      staticDecT: 4, // tailCap = 96
      startPos: 95,
      utf8SpanBytes: [0x41, 0x42],
      ort: MockOrt,
    });
    expect(rejectedEntry.maxScatterIdx).toBe(-1);
    expect(rejectedEntry.rewoundTo).toBe(95);
    expect(rejectedEntry.emittedBytes).toEqual([]);

    const defStartZero = await runV2NpuStaticDecodeLoop({
      kvMaxLen: 10,
      staticDecT: 0,
      startPos: 0,
      utf8SpanBytes: [0x41],
      ort: MockOrt,
    });
    expect(defStartZero.tailCap).toBe(9);
    expect(defStartZero.emittedBytes).toEqual([0x41]);
  });

  it('runs static NPU decode with int32/float16, staticDecT=4 padding, mem_y_norm, EOS suppression, and progress', async () => {
    const VOCAB = 12;
    const BOS = 10;
    const EOS = 11;
    const SYS = 9;
    const KV_MAX_LEN = 16;
    const crossKv = {
      ...makeCrossKv(1, 2, 4, 8, false),
      mem_y_norm: new MockTensor('float16', new Uint16Array(8), [1, 4, 2]),
    };
    const fsa = new MockFsa(VOCAB);
    const progress: Array<Record<string, unknown>> = [];
    let step = 0;

    const res = await runV2NpuStaticDecodeLoop({
      decoderSession: {
        inputNames: ['token_ids', 'step_pos', 'past_k_0', 'past_v_0', 'cross_k_0', 'cross_v_0', 'mem_y_norm'],
        async run(feeds: Record<string, MockTensor>) {
          expect(feeds.token_ids.type).toBe('int32');
          expect(feeds.token_ids.dims).toEqual([1, 4]);
          expect(Array.from(feeds.token_ids.data as Int32Array).slice(1)).toEqual([0, 0, 0]);
          expect(feeds.past_k_0.type).toBe('float16');
          expect(feeds.past_k_0.dims).toEqual([1, 2, KV_MAX_LEN, 8]);
          expect('mem_y_norm' in feeds).toBe(true);

          const s = step++;
          let logits: MockTensor;
          if (s === 0) {
            logits = makeOneHotLogits(VOCAB, [7]); // '<staff-def>'
          } else if (s === 1) {
            const arr = new Float32Array(VOCAB);
            arr[EOS] = 10.0; // Suppressed because nTokens=1 > 0 and emittedSystems=1 < expectedSysCount=2!
            arr[4] = 5.0;
            logits = new MockTensor('float32', arr, [1, 1, VOCAB]);
          } else if (s === 2) {
            logits = makeOneHotLogits(VOCAB, [SYS]);
          } else {
            logits = makeOneHotLogits(VOCAB, [EOS]);
          }
          return {
            logits,
            present_k_0: new MockTensor('float16', new Uint16Array(2 * KV_MAX_LEN * 8), [1, 2, KV_MAX_LEN, 8]),
            present_v_0: new MockTensor('float16', new Uint16Array(2 * KV_MAX_LEN * 8), [1, 2, KV_MAX_LEN, 8]),
          };
        },
      },
      crossKv,
      kvMaxLen: KV_MAX_LEN,
      nKvHeads: 2,
      headDim: 8,
      nDecLayers: 1,
      nSelfBanks: 1,
      nCrossBanks: 1,
      bosId: BOS,
      eosId: EOS,
      sysId: SYS,
      expectedSysCount: 2,
      maxTokens: 20,
      staticDecT: 4,
      intDtype: 'int32',
      kvDtype: 'float16',
      startPos: 2,
      fsa,
      idToToken: ['0', '1', '2', '3', '4', '5', '6', '<staff-def>', '8', '<sys>', 'bos', 'eos'],
      onProgress: (info: Record<string, unknown>) => progress.push(info),
      ort: MockOrt,
    });

    expect(res.hitEos).toBe(true);
    expect(res.tokenIds).toEqual([7, 4, SYS]);
    expect(res.stepPos).toBe(6);
    expect(progress.length).toBe(4);
    expect(progress[2].sysBoundaryCompleted).toBe(1);
    expect(fsa.history).toEqual([7, 4, SYS, EOS]);
  });

  it('handles cancellation, repetition loop truncation, tailCap termination, and error cleanup in NPU loop', async () => {
    const VOCAB = 8;
    const KV_MAX_LEN = 32;
    const crossKv = makeCrossKv(1, 2, 4, 8, false);

    // 1. Cancelled immediately
    const resCancel = await runV2NpuStaticDecodeLoop({
      decoderSession: { run: vi.fn() },
      crossKv,
      kvMaxLen: KV_MAX_LEN,
      bosId: 6,
      eosId: 7,
      maxTokens: 10,
      ort: MockOrt,
      shouldCancel: () => true,
    });
    expect(resCancel.cancelled).toBe(true);
    expect(resCancel.steps).toBe(0);

    // 2. Repetition loop stops and truncates emittedTokens + tokenIds
    const vocab = ['rep', '<staff-def>', '2', '3', '4', '5', 'bos', 'eos'];
    const resLoop = await runV2NpuStaticDecodeLoop({
      decoderSession: {
        async run() {
          return {
            logits: makeOneHotLogits(VOCAB, [0]),
            present_k_0: new MockTensor('float32', new Float32Array(2 * KV_MAX_LEN * 8), [1, 2, KV_MAX_LEN, 8]),
            present_v_0: new MockTensor('float32', new Float32Array(2 * KV_MAX_LEN * 8), [1, 2, KV_MAX_LEN, 8]),
          };
        },
      },
      crossKv,
      kvMaxLen: KV_MAX_LEN,
      bosId: 6,
      eosId: 7,
      maxTokens: 32,
      idToToken: vocab,
      ort: MockOrt,
    });
    expect(resLoop.stoppedByLoop).toBe(true);
    expect(resLoop.loopPeriod).toBe(1);
    expect(resLoop.loopCutAt).toBe(0);
    expect(resLoop.tokenIds).toEqual([]);

    // 3. Stops at tailCap when detectLoop=false, and disposes tensors on error
    const tracked: MockTensor[] = [];
    const trackedOrt = {
      Tensor: class extends MockTensor {
        constructor(type: string, data: ArrayLike<number> | BigInt64Array | Int32Array, dims: number[]) {
          super(type, data, dims);
          tracked.push(this);
        }
      },
    };
    const resTail = await runV2NpuStaticDecodeLoop({
      decoderSession: {
        async run() {
          return {
            logits: makeOneHotLogits(VOCAB, [2]),
            present_k_0: new MockTensor('float32', new Float32Array(2 * 6 * 8), [1, 2, 6, 8]),
            present_v_0: new MockTensor('float32', new Float32Array(2 * 6 * 8), [1, 2, 6, 8]),
          };
        },
      },
      crossKv,
      kvMaxLen: 6,
      staticDecT: 2, // tailCap = 4, startPos = 2 => runs at stepPos 2, 3, 4 (3 steps)
      startPos: 2,
      bosId: 6,
      eosId: 7,
      maxTokens: 10,
      detectLoop: false,
      ort: trackedOrt,
    });
    expect(resTail.steps).toBe(3);
    expect(resTail.stepPos).toBe(5);
    expect(resTail.hitEos).toBe(false);
    expect(tracked.every((t) => t.disposed)).toBe(true);

    // 4. Error in decoderSession.run disposes allocated static KV tensors
    const errTracked: MockTensor[] = [];
    const errOrt = {
      Tensor: class extends MockTensor {
        constructor(type: string, data: ArrayLike<number> | BigInt64Array | Int32Array, dims: number[]) {
          super(type, data, dims);
          errTracked.push(this);
        }
      },
    };
    await expect(
      runV2NpuStaticDecodeLoop({
        decoderSession: {
          async run() {
            throw new Error('npu failure');
          },
        },
        crossKv,
        kvMaxLen: 8,
        bosId: 6,
        eosId: 7,
        maxTokens: 4,
        ort: errOrt,
      }),
    ).rejects.toThrow('npu failure');
    expect(errTracked.every((t) => t.disposed)).toBe(true);

    // 5. mem_y_norm excluded when not in inputNames, null intDtype/kvDtype defaults, sparse idToToken, mid-decode cancel, and nDecLayers=2 missing cross_k_1
    let npuCancel = false;
    const resMidCancel = await runV2NpuStaticDecodeLoop({
      decoderSession: {
        inputNames: ['token_ids', 'step_pos', 'past_k_0', 'past_v_0', 'cross_k_0', 'cross_v_0'],
        async run(feeds: Record<string, MockTensor>) {
          expect('mem_y_norm' in feeds).toBe(false);
          expect(feeds.token_ids.type).toBe('int64');
          expect(feeds.past_k_0.type).toBe('float32');
          expect(feeds.cross_k_1).toBeNull();
          expect(feeds.cross_v_1).toBeNull();
          npuCancel = true;
          return {
            logits: makeOneHotLogits(VOCAB, [3]),
            present_k_0: new MockTensor('float32', new Float32Array(2 * 10 * 8), [1, 2, 10, 8]),
            present_v_0: new MockTensor('float32', new Float32Array(2 * 10 * 8), [1, 2, 10, 8]),
            present_k_1: new MockTensor('float32', new Float32Array(2 * 10 * 8), [1, 2, 10, 8]),
            present_v_1: new MockTensor('float32', new Float32Array(2 * 10 * 8), [1, 2, 10, 8]),
          };
        },
      },
      crossKv: {
        ...crossKv,
        mem_y_norm: new MockTensor('float32', new Float32Array(8), [1, 4, 2]),
      },
      kvMaxLen: 10,
      nDecLayers: 2,
      intDtype: null as unknown as string,
      kvDtype: null as unknown as string,
      bosId: 6,
      eosId: 7,
      maxTokens: 10,
      idToToken: ['0'],
      shouldCancel: () => npuCancel,
      ort: MockOrt,
    });
    expect(resMidCancel.cancelled).toBe(true);
    expect(resMidCancel.tokenIds).toEqual([3]);

    // Loop detected without idToToken + maxTokens limit < kvMaxLen
    const resNoVocabNpuLoop = await runV2NpuStaticDecodeLoop({
      decoderSession: {
        async run() {
          return {
            logits: makeOneHotLogits(VOCAB, [1]),
            present_k_0: new MockTensor('float32', new Float32Array(2 * 40 * 8), [1, 2, 40, 8]),
            present_v_0: new MockTensor('float32', new Float32Array(2 * 40 * 8), [1, 2, 40, 8]),
          };
        },
      },
      crossKv,
      kvMaxLen: 40,
      bosId: 6,
      eosId: 7,
      maxTokens: 30,
      ort: MockOrt,
    });
    expect(resNoVocabNpuLoop.stoppedByLoop).toBe(true);
    expect(resNoVocabNpuLoop.tokenIds).toEqual([]);
  });
});

describe('countConsecTrailingRestBars & shouldBreakConsecRestBarLoop', () => {
  const vocab = [
    '<pad>',        // 0
    '<bos>',        // 1
    '<eos>',        // 2
    '<sys>',        // 3
    'voice-1',      // 4
    'bar-rest',     // 5
    'rest',         // 6
    'bar',          // 7
    'bar-double',   // 8
    'quarter',      // 9
    'C',            // 10
    '4',            // 11
    '<staff>',      // 12
    '<multirest>',  // 13
    '<sys_lyr>',    // 14
    '</text_span>', // 15
    '<staff-def>',  // 16
  ];
  const tokId = (s: string) => vocab.indexOf(s);
  const toIds = (arr: string[]) => arr.map(tokId);

  it('counts trailing pure-rest bars for both bekern (bar-rest bar) and bekern_full (voice-1 bar-rest bar / bar-double)', () => {
    expect(countConsecTrailingRestBars([], vocab)).toBe(0);

    // bekern: 8x `bar-rest bar`
    const bekern8 = toIds(Array.from({ length: 8 }, () => ['bar-rest', 'bar']).flat());
    expect(countConsecTrailingRestBars(bekern8, vocab)).toBe(8);

    // bekern_full: 7x `voice-1 bar-rest bar` + `voice-1 bar-rest bar-double`
    const full8 = toIds([
      ...Array.from({ length: 7 }, () => ['voice-1', 'bar-rest', 'bar']).flat(),
      'voice-1', 'bar-rest', 'bar-double',
    ]);
    expect(countConsecTrailingRestBars(full8, vocab)).toBe(8);

    // Multi-staff bar with rest on staff 1 and pitch on staff 2 resets streak to 0
    const multiStaffWithPitch = toIds([
      ...Array.from({ length: 8 }, () => ['voice-1', 'bar-rest', 'bar']).flat(),
      'voice-1', 'bar-rest', '<staff>', 'voice-1', 'quarter', 'C', '4', 'bar',
    ]);
    expect(countConsecTrailingRestBars(multiStaffWithPitch, vocab)).toBe(0);

    // <sys> and <multirest> reset trailing streak; text spans are ignored
    const resetBySysAndMultirest = toIds([
      ...Array.from({ length: 8 }, () => ['voice-1', 'bar-rest', 'bar']).flat(),
      '<sys>',
      '<multirest>', '4', 'bar',
      'voice-1', 'bar-rest', 'bar',
      '<sys_lyr>', 'C', '</text_span>',
      'voice-1', 'bar-rest', 'bar',
    ]);
    expect(countConsecTrailingRestBars(resetBySysAndMultirest, vocab)).toBe(2);
  });

  it('breaks rest-bar loop into <sys> at >= 8 bars only when emittedSystems < Math.round(expectedSysCount)', () => {
    const bekern8 = toIds(Array.from({ length: 8 }, () => ['bar-rest', 'bar']).flat());
    const full7 = toIds(Array.from({ length: 7 }, () => ['voice-1', 'bar-rest', 'bar']).flat());
    const full8 = toIds(Array.from({ length: 8 }, () => ['voice-1', 'bar-rest', 'bar']).flat());

    // < 8 bars -> false
    expect(shouldBreakConsecRestBarLoop(full7, 11, { idToToken: vocab, emittedSystems: 7 })).toBe(false);

    // 8 bars in bekern or bekern_full with emittedSystems < 11 -> true
    expect(shouldBreakConsecRestBarLoop(bekern8, 11.04, { idToToken: vocab, emittedSystems: 7 })).toBe(true);
    expect(shouldBreakConsecRestBarLoop(full8, 11.04, { idToToken: vocab, emittedSystems: 7 })).toBe(true);

    // Mid-bar (not ending on barline) -> false by default
    expect(
      shouldBreakConsecRestBarLoop([...full8, tokId('voice-1')], 11.04, { idToToken: vocab, emittedSystems: 7 }),
    ).toBe(false);

    // Once emittedSystems >= Math.round(expectedSysCount) (e.g. 11) -> false
    expect(shouldBreakConsecRestBarLoop(bekern8, 11.04, { idToToken: vocab, emittedSystems: 11 })).toBe(false);
    expect(shouldBreakConsecRestBarLoop(full8, 11.04, { idToToken: vocab, emittedSystems: 11 })).toBe(false);
    expect(shouldBreakConsecRestBarLoop(full8, 11.04, { idToToken: vocab, emittedSystems: 12 })).toBe(false);

    // Null or negative-control expectedSysCount -> false
    expect(shouldBreakConsecRestBarLoop(full8, null, { idToToken: vocab, emittedSystems: 7 })).toBe(false);
    expect(shouldBreakConsecRestBarLoop(full8, 0.1, { idToToken: vocab, emittedSystems: 1 })).toBe(false);
  });

  it('defers detectRepetitionLoop for p=3 and p=6 pure-rest loops while emittedSystems < round(expectedSysCount)', () => {
    // 22 reps of `voice-1 bar-rest bar` (66 tokens -> triggers both p=3 and p=6)
    const loopTokens = toIds([
      'quarter', 'C', '4', 'bar',
      ...Array.from({ length: 22 }, () => ['voice-1', 'bar-rest', 'bar']).flat(),
    ]);
    // Without expectedSysCount -> detected
    expect(detectRepetitionLoop(loopTokens, vocab).detected).toBe(true);
    // With emittedSystems < 11 -> deferred to rest-bar breaker
    expect(
      detectRepetitionLoop(loopTokens, vocab, 1, { expectedSysCount: 11.04, emittedSystems: 7 }).detected,
    ).toBe(false);
    // Once emittedSystems >= 11 -> aborts cleanly
    expect(
      detectRepetitionLoop(loopTokens, vocab, 1, { expectedSysCount: 11.04, emittedSystems: 11 }).detected,
    ).toBe(true);

    // If <sys> itself is inside the cycle, still abort even when emittedSystems < 11
    const sysLoop = toIds(Array.from({ length: 16 }, () => ['<sys>', 'voice-1', 'bar-rest', 'bar']).flat());
    expect(
      detectRepetitionLoop(sysLoop, vocab, 1, { expectedSysCount: 50, emittedSystems: 7 }).detected,
    ).toBe(true);
  });

  it('forces <sys> at 8 rest bars inside runV2DynamicDecodeLoop (MTP-4 & T=1) and runV2NpuStaticDecodeLoop instead of aborting', async () => {
    const VOCAB = vocab.length;
    const BOS = tokId('<bos>');
    const EOS = tokId('<eos>');
    const SYS = tokId('<sys>');
    const VOICE1 = tokId('voice-1');
    const BAR_REST = tokId('bar-rest');
    const BAR = tokId('bar');
    const QUARTER = tokId('quarter');
    const PITCH_C = tokId('C');
    const OCT4 = tokId('4');

    // Dynamic MTP-4: model emits 1 note bar, then endlessly tries `voice-1 bar-rest bar`
    // (drafting [voice-1, bar-rest, bar] via MTP!), until <sys> resets it into System 2
    // where it emits pitched notes and <eos> (expectedSysCount = 2).
    const crossKv = makeCrossKv(1, 2, 4, 8, true);
    let sawSysForced = false;
    const makeRestLoopMtpLogs = (tLen: number, firstTok: number, drafts: number[]) => {
      const logits = new Float32Array(tLen * VOCAB);
      for (let j = 0; j < tLen; j++) {
        logits[j * VOCAB + (j === 0 ? firstTok : drafts[j - 1])] = 10.0;
      }
      const mtpLogits = drafts.map((d) => {
        const arr = new Float32Array(tLen * VOCAB);
        for (let j = 0; j < tLen; j++) arr[j * VOCAB + d] = 10.0;
        return new MockTensor('float32', arr, [1, tLen, VOCAB]);
      });
      return { logits: new MockTensor('float32', logits, [1, tLen, VOCAB]), mtpLogits };
    };

    const resMtp = await runV2DynamicDecodeLoop({
      decoderSession: {
        async run(feeds: Record<string, MockTensor>) {
          const stepPos = Number((feeds.step_pos.data as BigInt64Array)[0]);
          const batch = Array.from(feeds.token_ids.data as BigInt64Array, Number);
          const T = batch.length;
          const prevTok = batch[0];
          if (prevTok === SYS) sawSysForced = true;

          let outLogits: MockTensor;
          let mtps: MockTensor[] = [];
          if (!sawSysForced) {
            // Keep predicting `voice-1 bar-rest bar` forever in Sys 1!
            let next0 = VOICE1;
            let drafts = [BAR_REST, BAR, VOICE1];
            if (prevTok === VOICE1) {
              next0 = BAR_REST;
              drafts = [BAR, VOICE1, BAR_REST];
            } else if (prevTok === BAR_REST) {
              next0 = BAR;
              drafts = [VOICE1, BAR_REST, BAR];
            }
            const built = makeRestLoopMtpLogs(T, next0, drafts);
            outLogits = built.logits;
            mtps = built.mtpLogits;
          } else {
            // After forced <sys>, emit pitched measure `quarter C 4 bar <eos>`
            let seq = [EOS, EOS, EOS, EOS];
            if (prevTok === SYS) seq = [QUARTER, PITCH_C, OCT4, BAR];
            else if (prevTok === QUARTER) seq = [PITCH_C, OCT4, BAR, EOS];
            else if (prevTok === PITCH_C) seq = [OCT4, BAR, EOS, EOS];
            else if (prevTok === OCT4) seq = [BAR, EOS, EOS, EOS];
            const built = makeRestLoopMtpLogs(T, seq[0], seq.slice(1));
            outLogits = built.logits;
            mtps = built.mtpLogits;
          }

          return {
            logits: outLogits,
            mtp_logits_0: mtps[0],
            mtp_logits_1: mtps[1],
            mtp_logits_2: mtps[2],
            present_k_0: new MockTensor('float32', null, [1, 2, stepPos + T, 8], { gpuResident: true }),
            present_v_0: new MockTensor('float32', null, [1, 2, stepPos + T, 8], { gpuResident: true }),
          };
        },
      },
      crossKv,
      bosId: BOS,
      eosId: EOS,
      sysId: SYS,
      expectedSysCount: 2,
      maxTokens: 120,
      mtpK: 4,
      idToToken: vocab,
      ort: MockOrt,
    });

    expect(resMtp.hitEos).toBe(true);
    expect(resMtp.stoppedByLoop).toBe(false);
    expect(resMtp.tokenIds).toEqual([
      ...Array.from({ length: 8 }, () => [VOICE1, BAR_REST, BAR]).flat(),
      SYS,
      QUARTER, PITCH_C, OCT4, BAR,
    ]);

    // NPU static loop: breaks at 8 bars in Sys 1 into <sys>, then decodes Sys 2 and stops on final system rest loop
    const crossKvCpu = makeCrossKv(1, 2, 4, 8, false);
    let npuSeenSys = false;
    const resNpu = await runV2NpuStaticDecodeLoop({
      decoderSession: {
        async run(feeds: Record<string, MockTensor>) {
          const curTok = Number((feeds.token_ids.data as BigInt64Array)[0]);
          if (curTok === SYS) npuSeenSys = true;
          let nextTok = VOICE1;
          if (!npuSeenSys) {
            if (curTok === VOICE1) nextTok = BAR_REST;
            else if (curTok === BAR_REST) nextTok = BAR;
            else nextTok = VOICE1;
          } else {
            if (curTok === SYS) nextTok = QUARTER;
            else if (curTok === QUARTER) nextTok = PITCH_C;
            else if (curTok === PITCH_C) nextTok = OCT4;
            else if (curTok === OCT4) nextTok = BAR;
            else nextTok = EOS;
          }
          return {
            logits: makeOneHotLogits(VOCAB, [nextTok]),
            present_k_0: new MockTensor('float32', new Float32Array(2 * 64 * 8), [1, 2, 64, 8]),
            present_v_0: new MockTensor('float32', new Float32Array(2 * 64 * 8), [1, 2, 64, 8]),
          };
        },
      },
      crossKv: crossKvCpu,
      kvMaxLen: 64,
      nKvHeads: 2,
      headDim: 8,
      nDecLayers: 1,
      bosId: BOS,
      eosId: EOS,
      sysId: SYS,
      expectedSysCount: 2,
      maxTokens: 64,
      idToToken: vocab,
      ort: MockOrt,
    });
    expect(resNpu.hitEos).toBe(true);
    expect(resNpu.stoppedByLoop).toBe(false);
    expect(resNpu.tokenIds).toEqual([
      ...Array.from({ length: 8 }, () => [VOICE1, BAR_REST, BAR]).flat(),
      SYS,
      QUARTER, PITCH_C, OCT4, BAR,
    ]);
  });
});
