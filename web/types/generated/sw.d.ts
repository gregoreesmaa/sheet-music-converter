/**
 * Same-origin offline Service Worker (`web/sw.js`) for Sheet Music Converter.
 *
 * Contracts:
 *   - Bypasses non-GET requests (e.g. POST /__log telemetry).
 *   - Excludes `/models/` paths (ONNX weights live strictly in OPFS via
 *     `web/model_store.js` to avoid 150 MB double-caching).
 *   - Preserves Cross-Origin Isolation headers (COOP/COEP/CORP) on every
 *     cached/served response so `crossOriginIsolated` (`SharedArrayBuffer`
 *     multi-threaded WASM SIMD) survives offline reloads.
 *   - Precaches app shell + vendored ORT / PDF.js assets (best-effort).
 */
declare const swSelf: ServiceWorkerGlobalScope;
declare const SHELL_CACHE_NAME = "uniomr-shell-v3";
declare const SHELL_ASSETS: readonly string[];
declare function withIsolationHeaders(response: Response): Response;
