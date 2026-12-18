/**
 * Shared client-telemetry filter for the Sheet Music Converter frontend.
 *
 * Both the UI thread (app.js) and the worker (worker.js) forward
 * console.error/console.warn output to POST /__log. Some upstream vendors are
 * chatty at session-creation time: onnxruntime-web prints one
 * VerifyEachNodeIsAssignedToAnEp warning pair per InferenceSession even when
 * everything works ("Some nodes were not assigned to the preferred execution
 * providers … ORT explicitly assigns shape related ops to CPU"). Those lines
 * carry no signal (44 of 117 telemetry lines at last triage) and drown the
 * real failures (WebGPU MatMulNBits fallback, mscz-rs compile errors).
 *
 * shouldForwardClientLog() returns false ONLY for that known-benign
 * signature; everything else (including real ORT ExecuteKernel errors and the
 * friendly "falling back to WASM SIMD" warnings) still forwards. Console
 * display is unaffected — callers must still invoke the original console
 * method before consulting this filter.
 */
const BENIGN_PATTERNS: readonly RegExp[] = [/VerifyEachNodeIsAssignedToAnEp/];

export function shouldForwardClientLog(msg: unknown): boolean {
  if (typeof msg !== 'string') return true;
  for (const re of BENIGN_PATTERNS) {
    if (re.test(msg)) return false;
  }
  return true;
}
