/**
 * UniOMR v2 browser/edge inference runtime helpers (ES module, zero external deps).
 *
 * Designed to be imported directly by `web/worker.js` once v2 checkpoints are
 * exported via `tmp-train/mvd/export_uni_v2_onnx.py`:
 *   1. `selectV2Target(manifest, capabilities, preferredTarget)` — auto-selects
 *      WebGPU (preferring FP16 when `shaderF16` is supported and available),
 *      WebNN NPU (static ring-buffer KV), or WASM SIMD CPU fallback.
 *   2. `runV2DynamicDecodeLoop(...)` — zero-copy GPU-resident KV-cache slicing
 *      via `step_pos = acceptedLen` (0 `getData()` calls on KV tensors) +
 *      All-T MTP-K draft extraction at index `acceptedCount - 1` (0 wasted
 *      `T=1` fallback steps after partial accepts).
 *   3. `runV2NpuStaticDecodeLoop(...)` — allocates static ring-buffer KV
 *      tensors `(1, nKvHeads, kvMaxLen, headDim)` ONCE and steps `step_pos =
 *      0, 1, 2, ...` with 100% constant tensor shapes (zero graph recompiles).
 */

import {
  isBarlineToken,
  shouldBreakInSysMeasureLoop,
  shouldEnterTextMode,
  shouldSuppressEarlyEos,
} from './decode_guards.js';
import { computeTokenEntropy } from './confidence_overlay.js';

export { shouldEnterTextMode };

// ---------------------------------------------------------------------------
// 1. Multi-Target Auto-Selector
// ---------------------------------------------------------------------------

function inferPrecision(quantFormat) {
  const q = String(quantFormat || '').toLowerCase();
  if (q.includes('fp16')) return 'fp16';
  if (q.includes('int4')) return 'int4';
  if (q.includes('int8') || q.includes('uint8')) return 'int8';
  return 'fp32';
}

function isWebGpuFlagBarred(entry) {
  // Deployer flag: this entry must never run on WebGPU, regardless of files.
  const e = entry || {};
  return Array.isArray(e.unsupported) && e.unsupported.map(String).includes('webgpu');
}

function isSymmetricInt4(entry) {
  const e = entry || {};
  if (e.is_symmetric === true) return true;
  const q = String(e.quant_format || '').toLowerCase();
  return q.includes('int4_sym');
}

function isWebGpuBarred(entry) {
  // P1-5 disposition: an entry is barred from WebGPU *auto-select* when the
  // deployer flagged it (`unsupported: ["webgpu"]`, e.g. the relabeled
  // `webgpu_legacy_broken` int4 entries) OR when serving it would load legacy
  // asymmetric INT4 MatMulNBits weights (JSEP throws `cannot convert shape` on
  // zp-dim-6 K=384 nodes on all real clients — see
  // D:/tmp/iter15-browser/06-gpu-failure.md). Symmetric INT4 (`int4_sym_b64` /
  // `is_symmetric: true`) omits zero-points and runs natively on WebGPU!
  // Explicit `?backend=webgpu` / `?backend=webgpu_fp16` force paths bypass this bar.
  if (isWebGpuFlagBarred(entry)) return true;
  if (inferPrecision((entry || {}).quant_format) === 'int4') {
    return !isSymmetricInt4(entry);
  }
  return false;
}

function buildTargetSelection(targetName, entry, overrides = {}) {
  const executionProvider =
    overrides.executionProvider ??
    (targetName === 'webgpu' ? 'webgpu' : targetName === 'npu' ? 'webnn' : 'wasm');
  const quantFormat = overrides.quantFormat ?? entry.quant_format ?? 'fp32';
  const precision = overrides.precision ?? inferPrecision(quantFormat);
  const useFp16 = overrides.useFp16 ?? precision === 'fp16';
  return {
    target: targetName,
    executionProvider,
    encoderFile: overrides.encoderFile ?? entry.encoder_file,
    decoderFile: overrides.decoderFile ?? entry.decoder_file,
    quantFormat,
    precision,
    useFp16,
    kvMode: entry.kv_mode || (targetName === 'npu' ? 'static_ring_buffer' : 'dynamic_slice'),
    mtpK: Number(entry.mtp_k ?? 1),
    staticHw: entry.static_hw ?? null,
    staticKMem: entry.static_k_mem ?? null,
    staticDecT: entry.static_dec_t ?? null,
    kvMaxLen: entry.kv_max_len ?? null,
    entry,
  };
}

function resolveCpuFp16Target(targets) {
  const explicitCpuFp16 = targets.cpu_fp16 || targets.wasm_fp16 || null;
  if (explicitCpuFp16) {
    return buildTargetSelection('cpu_fp16', explicitCpuFp16, {
      executionProvider: 'wasm',
      quantFormat: explicitCpuFp16.quant_format || 'fp16_mixed',
      precision: 'fp16',
      useFp16: true,
    });
  }
  const fp16Entry = targets.webgpu_fp16 || null;
  if (fp16Entry && fp16Entry.encoder_file && fp16Entry.decoder_file) {
    return buildTargetSelection('cpu_fp16', fp16Entry, {
      executionProvider: 'wasm',
      encoderFile: fp16Entry.encoder_file,
      decoderFile: fp16Entry.decoder_file,
      quantFormat: fp16Entry.quant_format || 'fp16_mixed',
      precision: 'fp16',
      useFp16: true,
    });
  }
  const baseEntry = targets.webgpu || null;
  if (baseEntry && baseEntry.fp16_encoder_file && baseEntry.fp16_decoder_file) {
    return buildTargetSelection('cpu_fp16', baseEntry, {
      executionProvider: 'wasm',
      encoderFile: baseEntry.fp16_encoder_file,
      decoderFile: baseEntry.fp16_decoder_file,
      quantFormat: 'fp16_mixed',
      precision: 'fp16',
      useFp16: true,
    });
  }
  if (baseEntry && inferPrecision(baseEntry.quant_format) === 'fp16' && baseEntry.encoder_file && baseEntry.decoder_file) {
    return buildTargetSelection('cpu_fp16', baseEntry, {
      executionProvider: 'wasm',
      encoderFile: baseEntry.encoder_file,
      decoderFile: baseEntry.decoder_file,
      quantFormat: baseEntry.quant_format || 'fp16_mixed',
      precision: 'fp16',
      useFp16: true,
    });
  }
  return null;
}

function resolveStrictWebGpuFp16Target(targets) {
  const fp16Entry = targets.webgpu_fp16 || null;
  if (fp16Entry && !isWebGpuBarred(fp16Entry) && inferPrecision(fp16Entry.quant_format || 'fp16_mixed') === 'fp16') {
    return buildTargetSelection('webgpu', fp16Entry, {
      precision: 'fp16',
      useFp16: true,
    });
  }
  const baseEntry = targets.webgpu || null;
  if (baseEntry && !isWebGpuFlagBarred(baseEntry) && baseEntry.fp16_encoder_file && baseEntry.fp16_decoder_file) {
    return buildTargetSelection('webgpu', baseEntry, {
      encoderFile: baseEntry.fp16_encoder_file,
      decoderFile: baseEntry.fp16_decoder_file,
      quantFormat: 'fp16_mixed',
      precision: 'fp16',
      useFp16: true,
    });
  }
  if (baseEntry && !isWebGpuBarred(baseEntry) && inferPrecision(baseEntry.quant_format) === 'fp16') {
    return buildTargetSelection('webgpu', baseEntry, {
      precision: 'fp16',
      useFp16: true,
    });
  }
  return null;
}

function resolveWebGpuTarget(targets, shaderF16) {
  const fp16Entry = targets.webgpu_fp16 || null;
  const baseEntry = targets.webgpu || null;

  if (shaderF16) {
    if (fp16Entry && !isWebGpuBarred(fp16Entry)) {
      return buildTargetSelection('webgpu', fp16Entry, {
        precision: 'fp16',
        useFp16: true,
      });
    }
    // Inline-fp16 branch serves the fp16 files (not the int4 base files), so
    // only the deployer flag bars it — an int4 base quant does not.
    if (baseEntry && !isWebGpuFlagBarred(baseEntry) && baseEntry.fp16_encoder_file && baseEntry.fp16_decoder_file) {
      return buildTargetSelection('webgpu', baseEntry, {
        encoderFile: baseEntry.fp16_encoder_file,
        decoderFile: baseEntry.fp16_decoder_file,
        quantFormat: 'fp16_mixed',
        precision: 'fp16',
        useFp16: true,
      });
    }
  }

  // Auto-select NEVER serves the known-broken int4 MatMulNBits graph (P1-5):
  // a barred base entry (flagged `unsupported` or int4 precision) is skipped
  // so WebGPU-capable clients fall through to CPU/WASM instead of hitting
  // the warmup throw + slow fallback. Explicit force paths bypass this.
  if (baseEntry && !isWebGpuBarred(baseEntry)) {
    const isBaseFp16 = inferPrecision(baseEntry.quant_format) === 'fp16';
    if (!isBaseFp16 || shaderF16) {
      return buildTargetSelection('webgpu', baseEntry);
    }
  }

  // Fallback to symmetric INT4 WebGPU target when base webgpu entry is absent,
  // barred, or requires shader-f16 that the adapter lacks.
  if (targets.webgpu_int4 && !isWebGpuBarred(targets.webgpu_int4)) {
    return buildTargetSelection('webgpu', targets.webgpu_int4);
  }

  return null;
}

/**
 * Select the optimal UniOMR v2 ONNX target from `manifest.json` based on
 * runtime hardware capabilities and an optional user/caller preference.
 *
 * @param {object} manifest - Parsed `manifest.json` from `export_uni_v2_onnx.py`.
 * @param {{ webgpu?: boolean, shaderF16?: boolean, webnn?: boolean, wasm?: boolean }} capabilities
 * @param {'auto'|'webgpu'|'webgpu_fp16'|'cpu_fp16'|'wasm_fp16'|'npu'|'webnn'|'cpu'|'wasm'} [preferredTarget='auto']
 */
export function selectV2Target(manifest, capabilities = {}, preferredTarget = 'auto') {
  const targets = manifest && typeof manifest === 'object' ? manifest.targets || {} : {};
  const caps = {
    webgpu: Boolean(capabilities?.webgpu),
    shaderF16: Boolean(capabilities?.shaderF16),
    webnn: Boolean(capabilities?.webnn),
    wasm: capabilities?.wasm !== false,
  };

  const pref = String(preferredTarget || 'auto').trim().toLowerCase();

  // Explicit target override
  if (pref !== '' && pref !== 'auto') {
    if (pref === 'webgpu_fp16') {
      const sel = resolveStrictWebGpuFp16Target(targets);
      if (sel) return sel;
      throw new Error(
        'FP16 Full (WebGPU) was explicitly requested, but this model manifest has no FP16 WebGPU target. Switch Precision to "Auto" or pick an FP16-capable model.',
      );
    } else if (pref === 'cpu_fp16' || pref === 'wasm_fp16') {
      const sel = resolveCpuFp16Target(targets);
      if (sel) return sel;
      throw new Error(
        'FP16 Full (CPU / WASM) was explicitly requested, but this model manifest has no FP16 target. Switch Precision to "Auto" or pick an FP16-capable model.',
      );
    } else if (pref === 'webgpu') {
      // Explicit force path: bypasses the P1-5 auto-select bar so the
      // relabeled `webgpu_legacy_broken` int4 entry stays reachable for the
      // ORT-bump re-test (?backend=webgpu).
      const sel = resolveWebGpuTarget(targets, caps.shaderF16) ||
        (targets.webgpu ? buildTargetSelection('webgpu', targets.webgpu) : null) ||
        (targets.webgpu_legacy_broken ? buildTargetSelection('webgpu', targets.webgpu_legacy_broken) : null);
      if (sel) return sel;
    } else if (pref === 'npu' || pref === 'webnn') {
      if (targets.npu) return buildTargetSelection('npu', targets.npu);
    } else if (pref === 'cpu' || pref === 'wasm') {
      if (targets.cpu) return buildTargetSelection('cpu', targets.cpu);
      const cpuFp16 = resolveCpuFp16Target(targets);
      if (cpuFp16) return cpuFp16;
      throw new Error(
        'CPU / WASM backend was explicitly requested, but this model manifest has no CPU/WASM-compatible target.',
      );
    }
  }

  // Auto-selection: WebGPU -> WebNN NPU -> WASM SIMD CPU
  if (caps.webgpu) {
    const wg = resolveWebGpuTarget(targets, caps.shaderF16);
    if (wg) return wg;
  }

  if (!caps.webgpu && caps.webnn && targets.npu) {
    return buildTargetSelection('npu', targets.npu);
  }

  if (caps.wasm && targets.cpu) {
    return buildTargetSelection('cpu', targets.cpu);
  }

  // Fallback if manifest only exported a subset of targets (strictly gated on runtime caps)
  if (caps.webnn && targets.npu) {
    return buildTargetSelection('npu', targets.npu);
  }
  if (
    caps.webgpu &&
    targets.webgpu &&
    !isWebGpuBarred(targets.webgpu) &&
    (inferPrecision(targets.webgpu.quant_format) !== 'fp16' || caps.shaderF16)
  ) {
    return buildTargetSelection('webgpu', targets.webgpu);
  }
  if (caps.wasm) {
    const cpuFp16 = resolveCpuFp16Target(targets);
    if (cpuFp16) return cpuFp16;
  }

  throw new Error('UniOMR v2 manifest contains no usable targets.');
}

// ---------------------------------------------------------------------------
// Internal Tensor / Logits / FSA Helpers
// ---------------------------------------------------------------------------

function disposeTensor(t) {
  if (t && typeof t.dispose === 'function') {
    t.dispose();
  }
}

function disposeNonKvOutputs(out) {
  if (!out || typeof out !== 'object') return;
  for (const [key, tensor] of Object.entries(out)) {
    if (key.startsWith('present_k_') || key.startsWith('present_v_')) continue;
    disposeTensor(tensor);
  }
}

/**
 * Compute aspect-preserving area-budget target dimensions (multiples of 16).
 *
 * Keeps total pixel area `targetW * targetH <= maxDim * maxDim` while capping
 * the longest edge at `maxEdge` (default 2048). On landscape/portrait pages
 * (e.g. 2480x1754 at maxDim=1536), this avoids crushing the short axis
 * (~1824x1280 instead of 1536x1088) at identical encoder memory.
 *
 * Tiny low-res images (`max(W, H) < minLongEdge`) are upscaled up to
 * `minLongEdge` (default 1280, matching Python `min_max_dim=1280`), capped by
 * the area budget and `maxEdge`. For vector PDFs (`upscaleToBudget: true`),
 * renders directly up to the area/edge ceiling.
 */
export function computeAreaBudgetDims(
  origW,
  origH,
  { maxDim = 1536, maxEdge = 2048, minLongEdge = 1280, upscaleToBudget = false } = {},
) {
  const w = Math.max(1, Number(origW) || 1);
  const h = Math.max(1, Number(origH) || 1);
  const effMaxDim = Math.max(16, Number(maxDim) || 1536);
  const effMaxEdge = Math.max(effMaxDim, Number(maxEdge) || 2048);
  const effMinLongEdge = Math.max(0, Number(minLongEdge) || 0);
  const maxPixels = effMaxDim * effMaxDim;

  const longEdge = Math.max(w, h);
  const areaScale = Math.sqrt(maxPixels / (w * h));
  const edgeScale = effMaxEdge / longEdge;
  const upperScale = Math.min(areaScale, edgeScale);

  let scale;
  if (upscaleToBudget) {
    scale = upperScale;
  } else if (effMinLongEdge > 0 && longEdge < effMinLongEdge) {
    scale = Math.min(effMinLongEdge / longEdge, upperScale);
  } else {
    scale = Math.min(1.0, upperScale);
  }

  const rawW = w * scale;
  const rawH = h * scale;
  let targetW = Math.max(16, Math.min(effMaxEdge, Math.round(rawW / 16) * 16));
  let targetH = Math.max(16, Math.min(effMaxEdge, Math.round(rawH / 16) * 16));

  // Ensure strict pixel budget compliance after mult-16 rounding
  while (targetW * targetH > maxPixels && (targetW > 16 || targetH > 16)) {
    const errW = targetW - rawW;
    const errH = targetH - rawH;
    if (targetW > 16 && (targetH <= 16 || errW > errH || (errW === errH && targetW >= targetH))) {
      targetW -= 16;
    } else if (targetH > 16) {
      targetH -= 16;
    } else {
      break;
    }
  }

  return { targetW, targetH, scale };
}

// Empirically verified WebGPU attention cliff for unchunked fp16_mixed encoder
// (FP32 Softmax: nHeads * nMem^2 * 4 bytes):
//   - nMem=5148 -> 1.185 GiB Softmax buffer -> 1.88 s on RTX 4080 SUPER
//   - nMem=6144 -> 1.687 GiB Softmax buffer -> 165.8 s stall + WASM OOM on page 4
// Capping single attention buffer <= 1.15 GiB (and <= 0.75 * maxStorageBufferBindingSize,
// <= 0.50 * maxBufferSize) keeps encoder self-attention 100% in hardware WebGPU
// without triggering Dawn/WDDM paging or WASM CPU fallback.
const DEFAULT_WEGPU_STORAGE_LIMIT_BYTES = 128 * 1024 * 1024; // WebGPU spec minimum 128 MiB
const DEFAULT_WEGPU_BUFFER_LIMIT_BYTES = 256 * 1024 * 1024;  // WebGPU spec minimum 256 MiB
const DEFAULT_HARD_ATTN_BUDGET_BYTES = Math.floor(1.15 * 1024 * 1024 * 1024); // 1.15 GiB

/**
 * Compute the maximum safe `maxDim` (area-budget side length, multiple of 16)
 * that keeps encoder self-attention strictly inside WebGPU storage/buffer
 * limits and WDDM/WASM memory headroom.
 */
export function computeSafeWebGpuMaxDim({
  backend = 'webgpu',
  requestedMaxDim = 1536,
  maxStorageBufferBindingSize = null,
  maxBufferSize = null,
  nHeads = 12,
  anisoPatchMerger = false,
  chunkedSdpaQ = null,
  assumedKeepRatio = 0.56,
  attnBytesPerElem = 4,
  c1 = 64,
  stage1Expand = 2.0,
  actBpe = 4,
  hardAttnBudgetBytes = DEFAULT_HARD_ATTN_BUDGET_BYTES,
  minSafeMaxDim = 896,
} = {}) {
  const req = Math.max(16, Math.round((Number(requestedMaxDim) || 1536) / 16) * 16);
  const heads = Math.max(1, Number(nHeads) || 12);
  const bpe = Math.max(2, Number(attnBytesPerElem) || 4);
  const effC1 = Math.max(1, Number(c1) || 64);
  const effStage1Expand = Number(stage1Expand) > 0 ? Number(stage1Expand) : 2.0;
  const effActBpe = Math.max(2, Number(actBpe) || 4);
  const patchArea = anisoPatchMerger ? 8 * 16 : 16 * 16; // 128 vs 256 px^2/patch
  const keepRatio = Math.max(0.15, Math.min(1.0, Number(assumedKeepRatio) || 0.56));
  const chunkQ = Number(chunkedSdpaQ) > 0 ? Number(chunkedSdpaQ) : 0;
  const hasChunkedSdpa = chunkQ > 0;

  if (backend !== 'webgpu') {
    // WASM/CPU uses chunked SDPA (O(chunk_q * nMem)), so no nMem^2 cliff;
    // cap at 1280^2 (1.64 MP) to keep CPU encode latency & WASM heap comfortable.
    const wasmMaxDim = Math.min(req, 1280);
    return {
      maxDim: wasmMaxDim,
      safeMaxNMem: null,
      attnBudgetBytes: null,
      stage1BudgetBytes: null,
      stage1Limited: false,
      patchArea,
      exceedsHardwareLimit: false,
      shouldFallbackToWasm: false,
    };
  }

  const storageLimit =
    Number(maxStorageBufferBindingSize) > 0
      ? Number(maxStorageBufferBindingSize)
      : DEFAULT_WEGPU_STORAGE_LIMIT_BYTES;
  const bufferLimit =
    Number(maxBufferSize) > 0
      ? Number(maxBufferSize)
      : DEFAULT_WEGPU_BUFFER_LIMIT_BYTES;

  const attnBudgetBytes = Math.min(
    Math.floor(storageLimit * 0.75),
    Math.floor(bufferLimit * 0.5),
    hardAttnBudgetBytes,
  );

  // Peak FP32 Softmax buffer:
  //   - Chunked SDPA:   heads * chunkQ * nMem * bpe <= attnBudgetBytes
  //   - Unchunked SDPA: heads * nMem^2 * bpe        <= attnBudgetBytes
  // Never short-circuit on chunkedSdpaQ > 0: tight storage limits (e.g. Safari/mobile
  // 128 MiB maxStorageBufferBindingSize) still bound the maximum safe nMem.
  const safeMaxNMem = hasChunkedSdpa
    ? Math.max(1, Math.floor(attnBudgetBytes / (heads * chunkQ * bpe)))
    : Math.max(1, Math.floor(Math.sqrt(attnBudgetBytes / (heads * bpe))));
  const safeMaxPatches = Math.floor(safeMaxNMem / keepRatio);
  const safeMaxPixelsAttn = safeMaxPatches * patchArea;

  // Stage-1 CNN peak activation buffer guard:
  //   c1 * stage1Expand * (H/2) * (W/2) * actBpe <= 0.90 * maxStorageBufferBindingSize
  // Protects Safari/mobile 128 MiB GPUs where v2 (stage1Expand=2.0, FP32) allocates 288 MiB
  // at 1536^2, while v3_web_140m (c1=64, stage1Expand=1.0, FP16) fits in 72 MiB!
  const stage1BudgetBytes = Math.floor(storageLimit * 0.90);
  const safeMaxPixelsStage1 = Math.max(
    patchArea,
    Math.floor((stage1BudgetBytes * 4) / (effC1 * effStage1Expand * effActBpe)),
  );
  const safeMaxPixels = Math.min(safeMaxPixelsAttn, safeMaxPixelsStage1);
  const stage1Limited = safeMaxPixelsStage1 < safeMaxPixelsAttn;

  const rawSafeDim = Math.floor(Math.sqrt(safeMaxPixels) / 16) * 16;
  const floorDim = Math.max(16, Math.round((Number(minSafeMaxDim) || 896) / 16) * 16);
  const exceedsHardwareLimit = rawSafeDim < floorDim;
  // Never clamp *above* rawSafeDim (hardware maxStorageBufferBindingSize limit);
  // when rawSafeDim < floorDim, signal fallback to WASM instead of over-allocating.
  const clampedDim = Math.min(req, Math.max(16, rawSafeDim));

  return {
    maxDim: clampedDim,
    safeMaxNMem,
    attnBudgetBytes,
    stage1BudgetBytes,
    stage1Limited,
    patchArea,
    exceedsHardwareLimit,
    shouldFallbackToWasm: exceedsHardwareLimit,
  };
}

export function detectRepetitionLoop(tokenIds, idToToken = null, knownStaffDefCount = null) {
  const n = tokenIds.length;
  if (n >= 24) {
    const last = tokenIds[n - 1];
    let run = 1;
    while (run < 24 && tokenIds[n - 1 - run] === last) run++;
    if (run >= 24) return { detected: true, period: 1, cutAt: n - run };
  }
  // Count declared staves (<staff-def>) so multi-staff orchestral/big-band
  // scores (e.g. 15 staves repeating identical sax/brass/tacet patterns in
  // header or Measure 1) never falsely trip the periodic loop detector.
  let staffDefCount = 0;
  if (typeof knownStaffDefCount === 'number' && knownStaffDefCount >= 0) {
    staffDefCount = knownStaffDefCount;
  } else if (idToToken) {
    for (let i = 0; i < n; i++) {
      if (idToToken[tokenIds[i]] === '<staff-def>') staffDefCount++;
    }
  }
  const isMultiStaff = staffDefCount >= 6;

  // Never falsely kill legitimate multi-bar rests (bar-rest bar x N) or normal
  // musical ostinatos / multi-staff tacet blocks:
  //   - For short periods p=2..5 (like "bar-rest bar" or "<staff> bar-rest"),
  //     require >= 32 consecutive repeats (>= 64 tokens for bar-rest bar!).
  //   - For medium/long periods p=6..32, require >= 6 consecutive repeats
  //     (and >= 48 tokens total in the loop).
  //   - Only elevate thresholds for `isMultiStaff` when the repeating cycle
  //     actually contains structural multi-staff tokens (`<staff>`, `<staff-def>`,
  //     or `bar-rest`); genuine non-structural note/modifier loops abort promptly
  //     instead of wasting 150+ extra decode steps.
  const maxP = Math.min(32, Math.floor(n / 6));
  for (let p = 2; p <= maxP; p++) {
    let hasStructuralTok = false;
    if (idToToken) {
      for (let k = 0; k < p; k++) {
        const tok = idToToken[tokenIds[n - 1 - k]];
        if (tok === '<staff>' || tok === '<staff-def>' || tok === 'bar-rest') {
          hasStructuralTok = true;
          break;
        }
      }
    }
    if (isMultiStaff && hasStructuralTok && n < 384) {
      continue;
    }
    let minReps = p <= 5 ? Math.max(16, Math.ceil(64 / p)) : Math.max(6, Math.ceil(48 / p));
    if (isMultiStaff && hasStructuralTok) {
      minReps = Math.max(minReps, staffDefCount + 8);
    }
    if (n < p * (minReps + 1)) continue;
    let match = true;
    const span = p * minReps;
    for (let k = 0; k < span; k++) {
      if (tokenIds[n - 1 - k] !== tokenIds[n - 1 - k - p]) {
        match = false;
        break;
      }
    }
    if (match) {
      // Allow up to 64 consecutive bar-rest measures (e.g. orchestral parts)
      // and repeated `bar-rest <staff>` / `<staff> bar-rest` across multi-staff
      // resting measures (e.g. 15-staff big-band/orchestral scores).
      if (p === 2 && idToToken) {
        const t0 = idToToken[tokenIds[n - 1]];
        const t1 = idToToken[tokenIds[n - 2]];
        if (
          (t0 === 'bar' && t1 === 'bar-rest') ||
          (t1 === 'bar' && t0 === 'bar-rest') ||
          (t0 === '<staff>' && t1 === 'bar-rest') ||
          (t1 === '<staff>' && t0 === 'bar-rest')
        ) {
          if (n < 130 || isMultiStaff) continue;
        }
      }
      // For multi-staff structural cycles (<staff> / <staff-def>), never abort
      // below 384 tokens even if <staff-def> wasn't used (e.g. legacy v265).
      if (idToToken && n < 384 && hasStructuralTok) {
        let hasStaffTok = false;
        for (let k = 0; k < p; k++) {
          const tok = idToToken[tokenIds[n - 1 - k]];
          if (tok === '<staff>' || tok === '<staff-def>') {
            hasStaffTok = true;
            break;
          }
        }
        if (hasStaffTok) continue;
      }
      return { detected: true, period: p, cutAt: n - span };
    }
  }
  return { detected: false };
}

async function readLogitsData(tensor) {
  if (typeof tensor.getData === 'function') {
    return await tensor.getData();
  }
  return tensor.data;
}

function argmaxSlice(data, vocabSize, offset) {
  let bestIdx = 0;
  let bestVal = -Infinity;
  for (let i = 0; i < vocabSize; i++) {
    const v = data[offset + i];
    if (v > bestVal) {
      bestVal = v;
      bestIdx = i;
    }
  }
  return bestIdx;
}

function selectTokenAt(fsa, logitsData, vocabSize, posIndex) {
  const offset = posIndex * vocabSize;
  if (fsa && typeof fsa.selectNextToken === 'function') {
    return fsa.selectNextToken(logitsData, vocabSize, offset);
  }
  return argmaxSlice(logitsData, vocabSize, offset);
}

function selectTokenAtWithEosGuard(fsa, logitsData, vocabSize, posIndex, eosId, suppressEos) {
  const tok = selectTokenAt(fsa, logitsData, vocabSize, posIndex);
  if (!suppressEos || tok !== eosId || eosId == null || eosId < 0 || eosId >= vocabSize) {
    return tok;
  }
  const offset = posIndex * vocabSize;
  const saved = logitsData[offset + eosId];
  logitsData[offset + eosId] = -Infinity;
  try {
    return selectTokenAt(fsa, logitsData, vocabSize, posIndex);
  } finally {
    logitsData[offset + eosId] = saved;
  }
}

function stepFsa(fsa, tokenId) {
  if (fsa && typeof fsa.step === 'function') {
    fsa.step(tokenId);
  }
}

function inferKvGeometry(crossKv, opts = {}) {
  let nDecLayers = opts.nDecLayers;
  if (!Number.isInteger(nDecLayers) || nDecLayers <= 0) {
    let count = 0;
    while (crossKv && (crossKv[`cross_v_${count}`] || crossKv[`cross_k_${count}`])) count++;
    nDecLayers = count;
  }
  if (nDecLayers <= 0) {
    throw new Error('Could not determine nDecLayers from crossKv or options.');
  }
  // Prefer cross_v_0 dims: V geometry (1, n_kv, n_mem, head_dim) is invariant
  // under Differential cross-attn (2*n_kv, half_dim) and CoordKey (+coord_dim).
  const cv0 = crossKv?.cross_v_0;
  const ck0 = crossKv?.cross_k_0;
  const vDims = cv0?.dims || [];
  const kDims = ck0?.dims || [];
  const nKvHeads = opts.nKvHeads ?? vDims[1] ?? kDims[1];
  const headDim = opts.headDim ?? vDims[3] ?? kDims[3];
  if (!Number.isInteger(nKvHeads) || nKvHeads <= 0 || !Number.isInteger(headDim) || headDim <= 0) {
    throw new Error(`Invalid KV geometry: nKvHeads=${nKvHeads}, headDim=${headDim}`);
  }
  return { nDecLayers, nKvHeads, headDim };
}

/**
 * Draft `mtpLogitsDataList.length` future tokens from All-T MTP logits at
 * position `posIndex = acceptedCount - 1` using a cloned FSA so the committed
 * FSA state is never mutated.
 */
function draftFromAllTMtp(fsa, mtpLogitsDataList, vocabSize, posIndex) {
  const draftFsa = fsa && typeof fsa.clone === 'function' ? fsa.clone() : null;
  const drafts = new Array(mtpLogitsDataList.length);
  for (let m = 0; m < mtpLogitsDataList.length; m++) {
    const tok = selectTokenAt(draftFsa, mtpLogitsDataList[m], vocabSize, posIndex);
    stepFsa(draftFsa, tok);
    drafts[m] = tok;
  }
  return drafts;
}

// ---------------------------------------------------------------------------
// 2. Dynamic-KV Decode Loop (WebGPU / CPU): Zero-Copy KV + All-T MTP-K
// ---------------------------------------------------------------------------

/**
 * Run the UniOMR v2 dynamic-KV decoder with:
 *   - **Zero-Copy GPU KV-Cache Slicing:** passes `present_k_i / present_v_i`
 *     directly back as `past_k_i / past_v_i` with `step_pos = acceptedLen`.
 *     NEVER calls `getData()` on any KV tensor.
 *   - **All-T MTP-K Draft Extraction:** reads `mtp_logits_j` at position
 *     `acceptedCount - 1` (`0 .. T-1`) so partial accepts immediately draft the
 *     next `K-1` tokens with **0 wasted `T=1` fallback steps**.
 *
 * @param {object} params
 * @param {object} params.decoderSession - ORT InferenceSession for v2 dynamic decoder.
 * @param {Record<string, object>} params.crossKv - Encoder outputs (`cross_k_0..L-1`, `cross_v_0..L-1`).
 * @param {number} params.bosId - BOS token ID.
 * @param {number} params.eosId - EOS token ID.
 * @param {number} params.maxTokens - Maximum number of generated tokens (excluding BOS/EOS).
 * @param {number} [params.mtpK=1] - Total MTP width (e.g. 4 for 1 main + 3 MTP draft heads).
 * @param {object|null} [params.fsa=null] - Optional BekernFsa grammar mask instance.
 * @param {object} params.ort - onnxruntime-web module (provides `ort.Tensor`).
 * @param {number} [params.nDecLayers] - Optional override (inferred from `crossKv`).
 * @param {number} [params.nKvHeads] - Optional override (inferred from `crossKv`).
 * @param {number} [params.headDim] - Optional override (inferred from `crossKv`).
 * @param {number} [params.vocabSize] - Optional override (inferred from `logits.dims[2]`).
 * @param {(info: object) => void} [params.onProgress] - Optional per-step callback.
 * @param {() => boolean} [params.shouldCancel] - Optional cancellation predicate.
 */
export async function runV2DynamicDecodeLoop({
  decoderSession,
  crossKv,
  bosId,
  eosId,
  sysId = null,
  expectedSysCount = null,
  maxInSysMeasureRepeat = 3,
  maxTokens,
  mtpK = 1,
  fsa = null,
  ort,
  nDecLayers: optLayers,
  nKvHeads: optKvHeads,
  headDim: optHeadDim,
  vocabSize: optVocabSize,
  idToToken = null,
  detectLoop = true,
  onProgress = null,
  shouldCancel = null,
}) {
  const { nDecLayers, nKvHeads, headDim } = inferKvGeometry(crossKv, {
    nDecLayers: optLayers,
    nKvHeads: optKvHeads,
    headDim: optHeadDim,
  });

  const nMtpHeads = Math.max(0, Number(mtpK || 1) - 1);
  if (fsa && typeof fsa.reset === 'function') fsa.reset();

  const pastK = new Array(nDecLayers);
  const pastV = new Array(nDecLayers);
  const pastKKeys = new Array(nDecLayers);
  const pastVKeys = new Array(nDecLayers);
  const presentKKeys = new Array(nDecLayers);
  const presentVKeys = new Array(nDecLayers);
  const mtpKeys = Array.from({ length: nMtpHeads }, (_, m) => `mtp_logits_${m}`);
  const feeds = { token_ids: null, step_pos: null };
  for (let i = 0; i < nDecLayers; i++) {
    pastK[i] = new ort.Tensor('float32', new Float32Array(0), [1, nKvHeads, 0, headDim]);
    pastV[i] = new ort.Tensor('float32', new Float32Array(0), [1, nKvHeads, 0, headDim]);
    pastKKeys[i] = `past_k_${i}`;
    pastVKeys[i] = `past_v_${i}`;
    presentKKeys[i] = `present_k_${i}`;
    presentVKeys[i] = `present_v_${i}`;
    feeds[`cross_k_${i}`] = crossKv[`cross_k_${i}`];
    feeds[`cross_v_${i}`] = crossKv[`cross_v_${i}`];
  }

  const tokenIds = [];
  const emittedTokens = [];
  const tokenEntropies = [];
  let emittedSystems = 1;
  let staffDefCount = 0;
  let acceptedLen = 0; // Exact committed KV length passed as `step_pos`
  let curToken = bosId;
  let pendingDrafts = null; // null only on initial BOS prefill (or when nMtpHeads === 0)
  let hitEos = false;
  let cancelled = false;
  let stoppedByLoop = false;
  let stoppedByMeasureLoop = false;
  let loopPeriod = null;
  let loopCutAt = null;
  let rawTokens = 0;
  let steps = 0;
  let t1FallbackSteps = 0;
  let totalDrafted = 0;
  let totalDraftAccepted = 0;

  try {
    while (tokenIds.length < maxTokens) {
      if (typeof shouldCancel === 'function' && shouldCancel()) {
        cancelled = true;
        break;
      }

      const isPrefill = steps === 0;
      const useSpec = nMtpHeads > 0 && pendingDrafts !== null && pendingDrafts.length === nMtpHeads;
      if (!isPrefill && nMtpHeads > 0 && !useSpec) {
        t1FallbackSteps += 1;
      }

      const batchIds = useSpec ? [curToken, ...pendingDrafts] : [curToken];
      const T = batchIds.length;

      const tokenIdsTensor = new ort.Tensor(
        'int64',
        BigInt64Array.from(batchIds, (id) => BigInt(id)),
        [1, T],
      );
      const stepPosTensor = new ort.Tensor(
        'int64',
        BigInt64Array.from([BigInt(acceptedLen)]),
        [1],
      );

      feeds.token_ids = tokenIdsTensor;
      feeds.step_pos = stepPosTensor;
      for (let i = 0; i < nDecLayers; i++) {
        feeds[pastKKeys[i]] = pastK[i];
        feeds[pastVKeys[i]] = pastV[i];
      }

      let out;
      try {
        out = await decoderSession.run(feeds);
      } finally {
        disposeTensor(tokenIdsTensor);
        disposeTensor(stepPosTensor);
      }
      steps += 1;

      // Zero-copy GPU KV handoff: dispose previous past_k/v and update in place
      // directly on-device without ever calling getData() or slicing on CPU.
      for (let i = 0; i < nDecLayers; i++) {
        const pk = out[presentKKeys[i]];
        const pv = out[presentVKeys[i]];
        if (pastK[i] !== pk) disposeTensor(pastK[i]);
        if (pastV[i] !== pv) disposeTensor(pastV[i]);
        pastK[i] = pk;
        pastV[i] = pv;
      }

      // Read CPU logits & All-T MTP logits in parallel, and guarantee disposal of
      // ALL non-KV outputs (including `text_gate_prob`, `logits`, `mtp_logits_*`) per step.
      let vocabSize;
      let logitsData;
      const mtpDataList = [];
      try {
        const logitsTensor = out.logits;
        vocabSize = optVocabSize ?? logitsTensor.dims[logitsTensor.dims.length - 1];
        const readPromises = [readLogitsData(logitsTensor)];
        for (let m = 0; m < nMtpHeads; m++) {
          const mt = out[mtpKeys[m]];
          if (mt) {
            readPromises.push(readLogitsData(mt));
          }
        }
        const readResults = await Promise.all(readPromises);
        logitsData = readResults[0];
        for (let m = 1; m < readResults.length; m++) {
          mtpDataList.push(readResults[m]);
        }
      } finally {
        disposeNonKvOutputs(out);
      }

      const maxRemaining = maxTokens - tokenIds.length;
      let acceptedCount = 0;
      let lastAccepted = curToken;
      let completedSysInStep = null;

      if (useSpec) {
        totalDrafted += pendingDrafts.length;
        for (let j = 0; j < T; j++) {
          if (acceptedCount >= maxRemaining) break;
          const suppressEos = shouldSuppressEarlyEos(emittedSystems, expectedSysCount, {
            nTokens: tokenIds.length,
            safetyMaxTokens: maxTokens,
          });
          const vTok = selectTokenAtWithEosGuard(fsa, logitsData, vocabSize, j, eosId, suppressEos);
          stepFsa(fsa, vTok);
          acceptedCount += 1;
          lastAccepted = vTok;
          if (vTok === eosId) {
            hitEos = true;
            break;
          }
          tokenIds.push(vTok);
          tokenEntropies.push(computeTokenEntropy(logitsData, vocabSize, j * vocabSize));
          const tokStr = idToToken ? (idToToken[vTok] ?? '') : '';
          if (idToToken) {
            emittedTokens.push(tokStr);
            if (tokStr === '<staff-def>') staffDefCount += 1;
          }
          if ((sysId != null && vTok === sysId) || tokStr === '<sys>') {
            completedSysInStep = emittedSystems;
            emittedSystems += 1;
          }
          if (
            detectLoop &&
            idToToken &&
            maxInSysMeasureRepeat > 0 &&
            isBarlineToken(tokStr) &&
            shouldBreakInSysMeasureLoop(emittedTokens, maxInSysMeasureRepeat)
          ) {
            hitEos = true;
            stoppedByMeasureLoop = true;
            break;
          }
          if (j < pendingDrafts.length) {
            if (vTok === pendingDrafts[j]) {
              totalDraftAccepted += 1;
            } else {
              // Partial accept: stop verifying; All-T MTP at index `j`
              // (`acceptedCount - 1`) immediately provides next drafts!
              break;
            }
          }
        }
      } else {
        const suppressEos = shouldSuppressEarlyEos(emittedSystems, expectedSysCount, {
          nTokens: tokenIds.length,
          safetyMaxTokens: maxTokens,
        });
        const vTok = selectTokenAtWithEosGuard(fsa, logitsData, vocabSize, 0, eosId, suppressEos);
        stepFsa(fsa, vTok);
        acceptedCount = 1;
        lastAccepted = vTok;
        if (vTok === eosId) {
          hitEos = true;
        } else {
          tokenIds.push(vTok);
          tokenEntropies.push(computeTokenEntropy(logitsData, vocabSize, 0));
          const tokStr = idToToken ? (idToToken[vTok] ?? '') : '';
          if (idToToken) {
            emittedTokens.push(tokStr);
            if (tokStr === '<staff-def>') staffDefCount += 1;
          }
          if ((sysId != null && vTok === sysId) || tokStr === '<sys>') {
            completedSysInStep = emittedSystems;
            emittedSystems += 1;
          }
        }
      }

      // Advance logical KV length by the exact number of accepted tokens.
      // Any rejected draft slots beyond `acceptedLen` will be sliced off
      // on-GPU by `past_k[:, :, :step_pos, :]` on the next step!
      acceptedLen += acceptedCount;
      rawTokens = tokenIds.length;

      if (!hitEos && detectLoop) {
        if (
          idToToken &&
          maxInSysMeasureRepeat > 0 &&
          emittedTokens.length > 0 &&
          isBarlineToken(emittedTokens[emittedTokens.length - 1]) &&
          shouldBreakInSysMeasureLoop(emittedTokens, maxInSysMeasureRepeat)
        ) {
          hitEos = true;
          stoppedByMeasureLoop = true;
        } else {
          const loopCheck = detectRepetitionLoop(tokenIds, idToToken, staffDefCount);
          if (loopCheck.detected) {
            stoppedByLoop = true;
            loopPeriod = loopCheck.period ?? null;
            loopCutAt = Math.max(0, loopCheck.cutAt);
            tokenIds.length = loopCutAt;
            tokenEntropies.length = loopCutAt;
            if (idToToken) emittedTokens.length = loopCutAt;
          }
        }
      }

      if (typeof onProgress === 'function') {
        onProgress({
          steps,
          tokens: tokenIds.length,
          rawTokens,
          acceptedCount,
          acceptedLen,
          systems: emittedSystems,
          sysBoundaryCompleted: completedSysInStep,
          hitEos,
          stoppedByLoop,
          loopPeriod,
        });
      }

      if (hitEos || stoppedByLoop || tokenIds.length >= maxTokens) {
        break;
      }

      curToken = lastAccepted;
      if (nMtpHeads > 0 && mtpDataList.length === nMtpHeads) {
        // All-T MTP draft extraction at index `acceptedCount - 1` (0 .. T-1).
        const draftPosIndex = Math.max(0, Math.min(T - 1, acceptedCount - 1));
        pendingDrafts = draftFromAllTMtp(fsa, mtpDataList, vocabSize, draftPosIndex);
      } else {
        pendingDrafts = null;
      }
    }
  } finally {
    for (let i = 0; i < nDecLayers; i++) {
      disposeTensor(pastK[i]);
      disposeTensor(pastV[i]);
    }
  }

  return {
    tokenIds,
    tokenEntropies,
    rawTokens,
    hitEos,
    cancelled,
    stoppedByLoop,
    stoppedByMeasureLoop,
    loopPeriod,
    loopCutAt,
    steps,
    acceptedLen,
    t1FallbackSteps,
    totalDrafted,
    totalDraftAccepted,
    meanAcceptRate: totalDrafted > 0 ? totalDraftAccepted / totalDrafted : 0,
  };
}

// ---------------------------------------------------------------------------
// 3. Static Ring-Buffer KV Decode Loop (WebNN NPU / CoreML ANE / Hexagon)
// ---------------------------------------------------------------------------

/**
 * Run the UniOMR v2 100%-static-shape NPU ring-buffer KV decoder.
 *
 * Allocates fixed `(1, nKvHeads, kvMaxLen, headDim)` KV tensors ONCE before
 * decoding and steps `step_pos = 0, 1, 2, ...` with constant tensor shapes on
 * every invocation (zero graph recompiles on WebNN / CoreML ANE / Hexagon).
 *
 * @param {object} params
 * @param {object} params.decoderSession - ORT InferenceSession for v2 NPU static decoder.
 * @param {Record<string, object>} params.crossKv - Static encoder outputs (`cross_k_0..L-1`, `cross_v_0..L-1`).
 * @param {number} params.kvMaxLen - Fixed static KV ring-buffer length.
 * @param {number} params.nKvHeads - Number of KV heads.
 * @param {number} params.headDim - Per-head dimension.
 * @param {number} params.nDecLayers - Number of decoder layers.
 * @param {number} params.bosId - BOS token ID.
 * @param {number} params.eosId - EOS token ID.
 * @param {number} params.maxTokens - Maximum generated tokens.
 * @param {object|null} [params.fsa=null] - Optional BekernFsa grammar mask instance.
 * @param {object} params.ort - onnxruntime-web module (provides `ort.Tensor`).
 * @param {number} [params.vocabSize] - Optional override (inferred from `logits.dims[2]`).
 * @param {(info: object) => void} [params.onProgress] - Optional per-step callback.
 * @param {() => boolean} [params.shouldCancel] - Optional cancellation predicate.
 */
export async function runV2NpuStaticDecodeLoop({
  decoderSession,
  crossKv,
  kvMaxLen,
  nKvHeads,
  headDim,
  nDecLayers,
  bosId,
  eosId,
  sysId = null,
  expectedSysCount = null,
  maxInSysMeasureRepeat = 3,
  maxTokens,
  fsa = null,
  ort,
  vocabSize: optVocabSize,
  idToToken = null,
  detectLoop = true,
  onProgress = null,
  shouldCancel = null,
}) {
  if (!Number.isInteger(kvMaxLen) || kvMaxLen <= 0) {
    throw new Error(`Invalid kvMaxLen: ${kvMaxLen}`);
  }
  const geom = inferKvGeometry(crossKv, { nDecLayers, nKvHeads, headDim });
  const L = geom.nDecLayers;
  const H = geom.nKvHeads;
  const D = geom.headDim;

  if (fsa && typeof fsa.reset === 'function') fsa.reset();

  // Allocate fixed static ring-buffer KV tensors ONCE and pre-allocate static feeds.
  const kvBufSize = H * kvMaxLen * D;
  const pastK = new Array(L);
  const pastV = new Array(L);
  const pastKKeys = new Array(L);
  const pastVKeys = new Array(L);
  const presentKKeys = new Array(L);
  const presentVKeys = new Array(L);
  const feeds = { token_ids: null, step_pos: null };
  for (let i = 0; i < L; i++) {
    pastK[i] = new ort.Tensor('float32', new Float32Array(kvBufSize), [1, H, kvMaxLen, D]);
    pastV[i] = new ort.Tensor('float32', new Float32Array(kvBufSize), [1, H, kvMaxLen, D]);
    pastKKeys[i] = `past_k_${i}`;
    pastVKeys[i] = `past_v_${i}`;
    presentKKeys[i] = `present_k_${i}`;
    presentVKeys[i] = `present_v_${i}`;
    feeds[`cross_k_${i}`] = crossKv[`cross_k_${i}`];
    feeds[`cross_v_${i}`] = crossKv[`cross_v_${i}`];
  }

  const tokenIds = [];
  const emittedTokens = [];
  const tokenEntropies = [];
  let emittedSystems = 1;
  let staffDefCount = 0;
  const limit = Math.min(maxTokens, kvMaxLen);
  let curToken = bosId;
  let stepPos = 0;
  let hitEos = false;
  let cancelled = false;
  let stoppedByLoop = false;
  let stoppedByMeasureLoop = false;
  let loopPeriod = null;
  let loopCutAt = null;
  let rawTokens = 0;
  let steps = 0;

  try {
    while (tokenIds.length < limit && stepPos < kvMaxLen) {
      if (typeof shouldCancel === 'function' && shouldCancel()) {
        cancelled = true;
        break;
      }

      const tokenIdsTensor = new ort.Tensor(
        'int64',
        BigInt64Array.from([BigInt(curToken)]),
        [1, 1],
      );
      const stepPosTensor = new ort.Tensor(
        'int64',
        BigInt64Array.from([BigInt(stepPos)]),
        [1],
      );

      feeds.token_ids = tokenIdsTensor;
      feeds.step_pos = stepPosTensor;
      for (let i = 0; i < L; i++) {
        feeds[pastKKeys[i]] = pastK[i];
        feeds[pastVKeys[i]] = pastV[i];
      }

      let out;
      try {
        out = await decoderSession.run(feeds);
      } finally {
        disposeTensor(tokenIdsTensor);
        disposeTensor(stepPosTensor);
      }
      steps += 1;

      // Pass static ring-buffer present_k/v directly back as past_k/v in place (zero-copy).
      for (let i = 0; i < L; i++) {
        const pk = out[presentKKeys[i]];
        const pv = out[presentVKeys[i]];
        if (pastK[i] !== pk) disposeTensor(pastK[i]);
        if (pastV[i] !== pv) disposeTensor(pastV[i]);
        pastK[i] = pk;
        pastV[i] = pv;
      }

      let vocabSize;
      let logitsData;
      try {
        const logitsTensor = out.logits;
        vocabSize = optVocabSize ?? logitsTensor.dims[logitsTensor.dims.length - 1];
        logitsData = await readLogitsData(logitsTensor);
      } finally {
        disposeNonKvOutputs(out);
      }

      const suppressEos = shouldSuppressEarlyEos(emittedSystems, expectedSysCount, {
        nTokens: tokenIds.length,
        safetyMaxTokens: limit,
      });
      const nextTok = selectTokenAtWithEosGuard(fsa, logitsData, vocabSize, 0, eosId, suppressEos);
      stepFsa(fsa, nextTok);
      stepPos += 1;
      let completedSysInStep = null;

      if (nextTok === eosId) {
        hitEos = true;
      } else {
        tokenIds.push(nextTok);
        tokenEntropies.push(computeTokenEntropy(logitsData, vocabSize, 0));
        const tokStr = idToToken ? (idToToken[nextTok] ?? '') : '';
        if (idToToken) {
          emittedTokens.push(tokStr);
          if (tokStr === '<staff-def>') staffDefCount += 1;
        }
        if ((sysId != null && nextTok === sysId) || tokStr === '<sys>') {
          completedSysInStep = emittedSystems;
          emittedSystems += 1;
        }
        curToken = nextTok;
      }
      rawTokens = tokenIds.length;

      if (!hitEos && detectLoop) {
        if (
          idToToken &&
          maxInSysMeasureRepeat > 0 &&
          emittedTokens.length > 0 &&
          isBarlineToken(emittedTokens[emittedTokens.length - 1]) &&
          shouldBreakInSysMeasureLoop(emittedTokens, maxInSysMeasureRepeat)
        ) {
          hitEos = true;
          stoppedByMeasureLoop = true;
        } else {
          const loopCheck = detectRepetitionLoop(tokenIds, idToToken, staffDefCount);
          if (loopCheck.detected) {
            stoppedByLoop = true;
            loopPeriod = loopCheck.period ?? null;
            loopCutAt = Math.max(0, loopCheck.cutAt);
            tokenIds.length = loopCutAt;
            tokenEntropies.length = loopCutAt;
            if (idToToken) emittedTokens.length = loopCutAt;
          }
        }
      }

      if (typeof onProgress === 'function') {
        onProgress({
          steps,
          tokens: tokenIds.length,
          rawTokens,
          stepPos,
          systems: emittedSystems,
          sysBoundaryCompleted: completedSysInStep,
          hitEos,
          stoppedByLoop,
          loopPeriod,
        });
      }

      if (hitEos || stoppedByLoop) break;
    }
  } finally {
    for (let i = 0; i < L; i++) {
      disposeTensor(pastK[i]);
      disposeTensor(pastV[i]);
    }
  }

  return {
    tokenIds,
    tokenEntropies,
    rawTokens,
    hitEos,
    cancelled,
    stoppedByLoop,
    stoppedByMeasureLoop,
    loopPeriod,
    loopCutAt,
    steps,
    stepPos,
  };
}
