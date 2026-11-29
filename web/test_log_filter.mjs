import assert from 'node:assert/strict';
import { shouldForwardClientLog } from './log_filter.js';

// Mirrors the exact benign ORT session-creation warning seen in
// web/client_logs.jsonl (44 occurrences, src ui + worker).
const EP_WARN_A =
  '\x1b[0;93m2026-11-25 20:38:44.263505 [W:onnxruntime:, session_state.cc:1263 VerifyEachNodeIsAssignedToAnEp] Some nodes were not assigned to the preferred execution providers which may or may not have an negative impact on performance. e.g. ORT explicitly assigns shape related ops to CPU to improve perf.\x1b[m';
const EP_WARN_B =
  '\x1b[0;93m2026-11-25 20:38:44.263505 [W:onnxruntime:, session_state.cc:1263 VerifyEachNodeIsAssignedToAnEp] Rerunning with verbose output on a non-minimal build will show node assignments.\x1b[m';

// Real failure signals that MUST keep forwarding.
const MATMUL_ERR =
  '\x1b[1;31m2026-11-29 17:21:52.015219 [E:onnxruntime:, sequential_executor.cc:572 ExecuteKernel] Non-zero status code returned while running MatMulNBits node. Name:\'/qkv_proj/MatMul_Q4\' Status Message: Failed to run JSEP kernel\x1b[m';
const FALLBACK_WARN =
  'UniOMR v2 WebGPU session/warmup failed, falling back to WASM SIMD: Error: [WebGPU] Kernel "[MatMulNBits] /qkv_proj/MatMul_Q4" failed.';
const COMPILE_ERR = 'mscz-rs WASM compile failed: Error: score has no notes';

assert.equal(shouldForwardClientLog(EP_WARN_A), false, 'EP-placement warning must not forward');
console.log('[PASS] benign VerifyEachNodeIsAssignedToAnEp perf notice is filtered');

assert.equal(shouldForwardClientLog(EP_WARN_B), false, 'EP rerun-notice must not forward');
console.log('[PASS] benign VerifyEachNodeIsAssignedToAnEp rerun notice is filtered');

assert.equal(shouldForwardClientLog(MATMUL_ERR), true, 'real ORT kernel error must forward');
console.log('[PASS] MatMulNBits ExecuteKernel error still forwards');

assert.equal(shouldForwardClientLog(FALLBACK_WARN), true, 'WebGPU->WASM fallback warn must forward');
console.log('[PASS] WebGPU fallback warning still forwards');

assert.equal(shouldForwardClientLog(COMPILE_ERR), true, 'mscz-rs compile error must forward');
console.log('[PASS] mscz-rs compile error still forwards');

assert.equal(shouldForwardClientLog('client_boot'), true, 'plain messages forward');
assert.equal(shouldForwardClientLog(''), true, 'empty string forwards (server stamps defaults)');
assert.equal(shouldForwardClientLog(undefined), true, 'non-string input forwards (never swallow)');
assert.equal(shouldForwardClientLog(null), true, 'null input forwards (never swallow)');
console.log('[PASS] ordinary / edge-case inputs still forward');

console.log('ALL LOG_FILTER TESTS PASSED');
