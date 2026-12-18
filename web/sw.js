"use strict";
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
const swSelf = self;
const SHELL_CACHE_NAME = 'uniomr-shell-v3';
const SHELL_ASSETS = [
    './',
    './index.html',
    './style.css',
    './app.js',
    './worker.js',
    './v2_runtime.js',
    './model_store.js',
    './decode_guards.js',
    './confidence_overlay.js',
    './orientation.js',
    './score_combiner.js',
    './stage_log.js',
    './log_filter.js',
    './wasm/mscz_wasm.js',
    './wasm/mscz_wasm.wasm',
    './vendor/ort/ort.webgpu.min.mjs',
    './vendor/pdfjs/pdf.min.mjs',
    './vendor/pdfjs/pdf.worker.min.mjs',
];
function withIsolationHeaders(response) {
    if (!response || response.type === 'opaque')
        return response;
    const headers = new Headers(response.headers);
    headers.set('Cross-Origin-Opener-Policy', 'same-origin');
    headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
    headers.set('Cross-Origin-Resource-Policy', 'same-origin');
    return new Response(response.body, {
        status: response.status,
        statusText: response.statusText,
        headers,
    });
}
swSelf.addEventListener('install', (event) => {
    event.waitUntil((async () => {
        const cache = await caches.open(SHELL_CACHE_NAME);
        await Promise.allSettled(SHELL_ASSETS.map(async (asset) => {
            try {
                const resp = await fetch(asset, { cache: 'reload' });
                if (resp && resp.ok) {
                    await cache.put(asset, withIsolationHeaders(resp));
                }
            }
            catch (_) {
                // Optional vendor asset not yet present on disk; skip gracefully.
            }
        }));
        await swSelf.skipWaiting();
    })());
});
swSelf.addEventListener('activate', (event) => {
    event.waitUntil((async () => {
        const keys = await caches.keys();
        await Promise.all(keys
            .filter((k) => k.startsWith('uniomr-shell-') && k !== SHELL_CACHE_NAME)
            .map((k) => caches.delete(k)));
        await swSelf.clients.claim();
    })());
});
swSelf.addEventListener('fetch', (event) => {
    const req = event.request;
    if (req.method !== 'GET')
        return;
    const url = new URL(req.url);
    if (url.origin !== swSelf.location.origin)
        return;
    // Exclude /models/ (except manifest.json network-first fallback) to prevent
    // 150 MB double-caching alongside OPFS model_store.js.
    if (url.pathname.includes('/models/')) {
        if (url.pathname.endsWith('/manifest.json')) {
            event.respondWith((async () => {
                const cache = await caches.open(SHELL_CACHE_NAME);
                try {
                    const net = await fetch(req);
                    if (net && net.ok) {
                        const isolated = withIsolationHeaders(net.clone());
                        await cache.put(req, isolated.clone());
                        return isolated;
                    }
                }
                catch (_) { }
                const cached = await cache.match(req);
                if (cached)
                    return withIsolationHeaders(cached);
                return fetch(req);
            })());
        }
        return;
    }
    event.respondWith((async () => {
        const cache = await caches.open(SHELL_CACHE_NAME);
        const cached = await cache.match(req);
        if (cached)
            return withIsolationHeaders(cached);
        const net = await fetch(req);
        if (net && net.ok) {
            const isolated = withIsolationHeaders(net.clone());
            try {
                await cache.put(req, isolated.clone());
            }
            catch (_) { }
            return isolated;
        }
        return net;
    })());
});
