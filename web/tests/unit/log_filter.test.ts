import { describe, it, expect } from 'vitest';
import { shouldForwardClientLog } from '../../log_filter.js';

describe('log_filter.js', () => {
  describe('shouldForwardClientLog', () => {
    it('filters known-benign ORT VerifyEachNodeIsAssignedToAnEp warnings', () => {
      const epWarnA =
        '\x1b[0;93m2026-11-25 20:38:44.263505 [W:onnxruntime:, session_state.cc:1263 VerifyEachNodeIsAssignedToAnEp] Some nodes were not assigned to the preferred execution providers which may or may not have an negative impact on performance. e.g. ORT explicitly assigns shape related ops to CPU to improve perf.\x1b[m';
      const epWarnB =
        '\x1b[0;93m2026-11-25 20:38:44.263505 [W:onnxruntime:, session_state.cc:1263 VerifyEachNodeIsAssignedToAnEp] Rerunning with verbose output on a non-minimal build will show node assignments.\x1b[m';

      expect(shouldForwardClientLog(epWarnA)).toBe(false);
      expect(shouldForwardClientLog(epWarnB)).toBe(false);
      expect(shouldForwardClientLog('VerifyEachNodeIsAssignedToAnEp')).toBe(false);
    });

    it('forwards real ORT, WebGPU fallback, and mscz-rs errors', () => {
      const matmulErr =
        '\x1b[1;31m2026-11-29 17:21:52.015219 [E:onnxruntime:, sequential_executor.cc:572 ExecuteKernel] Non-zero status code returned while running MatMulNBits node. Name:\'/qkv_proj/MatMul_Q4\' Status Message: Failed to run JSEP kernel\x1b[m';
      const fallbackWarn =
        'UniOMR v2 WebGPU session/warmup failed, falling back to WASM SIMD: Error: [WebGPU] Kernel "[MatMulNBits] /qkv_proj/MatMul_Q4" failed.';
      const compileErr = 'mscz-rs WASM compile failed: Error: score has no notes';

      expect(shouldForwardClientLog(matmulErr)).toBe(true);
      expect(shouldForwardClientLog(fallbackWarn)).toBe(true);
      expect(shouldForwardClientLog(compileErr)).toBe(true);
    });

    it('forwards ordinary strings, empty strings, and case-mismatched strings', () => {
      expect(shouldForwardClientLog('client_boot')).toBe(true);
      expect(shouldForwardClientLog('')).toBe(true);
      expect(shouldForwardClientLog('verifyEachNodeIsAssignedToAnEp')).toBe(true);
    });

    it('forwards non-string inputs without swallowing them', () => {
      expect(shouldForwardClientLog(undefined)).toBe(true);
      expect(shouldForwardClientLog(null)).toBe(true);
      expect(shouldForwardClientLog(123 as unknown as string)).toBe(true);
      expect(shouldForwardClientLog(false as unknown as string)).toBe(true);
      expect(shouldForwardClientLog({ msg: 'VerifyEachNodeIsAssignedToAnEp' } as unknown as string)).toBe(true);
      expect(shouldForwardClientLog(new Error('VerifyEachNodeIsAssignedToAnEp') as unknown as string)).toBe(true);
    });
  });
});
