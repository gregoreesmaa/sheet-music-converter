import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';

type ListenerFn = (event: any) => void;

interface MockCache {
  put: ReturnType<typeof vi.fn>;
  match: ReturnType<typeof vi.fn>;
  _store: Map<string, any>;
}

function createMockCache(): MockCache {
  const store = new Map<string, any>();
  const keyOf = (req: any) => (typeof req === 'string' ? req : req.url);
  return {
    _store: store,
    put: vi.fn(async (req: any, res: any) => {
      store.set(keyOf(req), res);
    }),
    match: vi.fn(async (req: any) => store.get(keyOf(req))),
  };
}

describe('sw.js', () => {
  const origSelf = (globalThis as any).self;
  const origCaches = (globalThis as any).caches;
  const origFetch = (globalThis as any).fetch;

  let listeners: Record<string, ListenerFn>;
  let mockSelf: any;
  let shellCache: MockCache;
  let mockCaches: {
    open: ReturnType<typeof vi.fn>;
    keys: ReturnType<typeof vi.fn>;
    delete: ReturnType<typeof vi.fn>;
  };
  let mockFetch: ReturnType<typeof vi.fn>;

  beforeEach(async () => {
    vi.resetModules();
    listeners = {};
    shellCache = createMockCache();

    mockSelf = {
      location: { origin: 'https://omr.example.test' },
      addEventListener: vi.fn((type: string, fn: ListenerFn) => {
        listeners[type] = fn;
      }),
      skipWaiting: vi.fn(async () => {}),
      clients: {
        claim: vi.fn(async () => {}),
      },
    };

    mockCaches = {
      open: vi.fn(async () => shellCache),
      keys: vi.fn(async () => []),
      delete: vi.fn(async () => true),
    };

    mockFetch = vi.fn();

    (globalThis as any).self = mockSelf;
    (globalThis as any).caches = mockCaches;
    (globalThis as any).fetch = mockFetch;

    await import('../../sw.js');
  });

  afterEach(() => {
    if (origSelf === undefined) {
      delete (globalThis as any).self;
    } else {
      (globalThis as any).self = origSelf;
    }
    if (origCaches === undefined) {
      delete (globalThis as any).caches;
    } else {
      (globalThis as any).caches = origCaches;
    }
    if (origFetch === undefined) {
      delete (globalThis as any).fetch;
    } else {
      (globalThis as any).fetch = origFetch;
    }
  });

  it('registers install, activate, and fetch event listeners', () => {
    expect(listeners.install).toBeTypeOf('function');
    expect(listeners.activate).toBeTypeOf('function');
    expect(listeners.fetch).toBeTypeOf('function');
  });

  describe('install', () => {
    it('precaches ok shell assets with isolation headers, skips non-ok/null/rejected fetches, and calls skipWaiting', async () => {
      mockFetch.mockImplementation(async (asset: string) => {
        if (asset === './index.html') {
          return new Response('<html></html>', { status: 200, headers: { 'Content-Type': 'text/html' } });
        }
        if (asset === './app.js') {
          return new Response('missing', { status: 404 });
        }
        if (asset === './worker.js') {
          return null;
        }
        throw new Error(`network error for ${asset}`);
      });

      let waitPromise: Promise<unknown> | undefined;
      listeners.install({
        waitUntil: (p: Promise<unknown>) => {
          waitPromise = p;
        },
      });
      await waitPromise;

      expect(mockCaches.open).toHaveBeenCalledWith('uniomr-shell-v3');
      expect(mockFetch).toHaveBeenCalledWith('./index.html', { cache: 'reload' });
      expect(shellCache.put).toHaveBeenCalledTimes(1);

      const cachedResp: Response = shellCache._store.get('./index.html');
      expect(cachedResp).toBeDefined();
      expect(cachedResp.headers.get('Cross-Origin-Opener-Policy')).toBe('same-origin');
      expect(cachedResp.headers.get('Cross-Origin-Embedder-Policy')).toBe('require-corp');
      expect(cachedResp.headers.get('Cross-Origin-Resource-Policy')).toBe('same-origin');
      expect(cachedResp.headers.get('Content-Type')).toBe('text/html');
      expect(mockSelf.skipWaiting).toHaveBeenCalledTimes(1);
    });
  });

  describe('activate', () => {
    it('deletes stale uniomr-shell-* caches while preserving current and unrelated caches, then claims clients', async () => {
      mockCaches.keys.mockResolvedValue([
        'uniomr-shell-v1',
        'uniomr-shell-v2',
        'uniomr-shell-v3',
        'other-cache-v1',
      ]);

      let waitPromise: Promise<unknown> | undefined;
      listeners.activate({
        waitUntil: (p: Promise<unknown>) => {
          waitPromise = p;
        },
      });
      await waitPromise;

      expect(mockCaches.delete).toHaveBeenCalledTimes(2);
      expect(mockCaches.delete).toHaveBeenCalledWith('uniomr-shell-v1');
      expect(mockCaches.delete).toHaveBeenCalledWith('uniomr-shell-v2');
      expect(mockCaches.delete).not.toHaveBeenCalledWith('uniomr-shell-v3');
      expect(mockCaches.delete).not.toHaveBeenCalledWith('other-cache-v1');
      expect(mockSelf.clients.claim).toHaveBeenCalledTimes(1);
    });
  });

  describe('fetch', () => {
    function dispatchFetch(request: any) {
      let respondPromise: Promise<Response> | undefined;
      const event = {
        request,
        respondWith: vi.fn((p: Promise<Response>) => {
          respondPromise = p;
        }),
      };
      listeners.fetch(event);
      return { event, respondPromise };
    }

    it('bypasses non-GET requests (e.g. POST /__log)', () => {
      const { event } = dispatchFetch({
        method: 'POST',
        url: 'https://omr.example.test/__log',
      });
      expect(event.respondWith).not.toHaveBeenCalled();
    });

    it('bypasses cross-origin GET requests', () => {
      const { event } = dispatchFetch({
        method: 'GET',
        url: 'https://cdn.other.test/script.js',
      });
      expect(event.respondWith).not.toHaveBeenCalled();
    });

    it('bypasses /models/ binary paths (non-manifest.json) so OPFS remains sole store', () => {
      const { event } = dispatchFetch({
        method: 'GET',
        url: 'https://omr.example.test/models/exp_v1/encoder.onnx',
      });
      expect(event.respondWith).not.toHaveBeenCalled();
    });

    it('handles /models/*/manifest.json network-first: caches and adds isolation headers when ok', async () => {
      const req = { method: 'GET', url: 'https://omr.example.test/models/v1/manifest.json' };
      const netResp = new Response('{"version":1}', {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      });
      mockFetch.mockResolvedValueOnce(netResp);

      const { event, respondPromise } = dispatchFetch(req);
      expect(event.respondWith).toHaveBeenCalledTimes(1);
      const res = await respondPromise!;

      expect(res.headers.get('Cross-Origin-Opener-Policy')).toBe('same-origin');
      expect(res.headers.get('Cross-Origin-Embedder-Policy')).toBe('require-corp');
      expect(res.headers.get('Cross-Origin-Resource-Policy')).toBe('same-origin');
      expect(await res.text()).toBe('{"version":1}');
      expect(shellCache.put).toHaveBeenCalledTimes(1);
    });

    it('handles /models/*/manifest.json offline fallback to cache when network throws', async () => {
      const req = { method: 'GET', url: 'https://omr.example.test/models/v1/manifest.json' };
      const cached = new Response('{"cached":true}', { status: 200 });
      shellCache._store.set(req.url, cached);
      mockFetch.mockRejectedValueOnce(new Error('offline'));

      const { respondPromise } = dispatchFetch(req);
      const res = await respondPromise!;

      expect(await res.text()).toBe('{"cached":true}');
      expect(res.headers.get('Cross-Origin-Opener-Policy')).toBe('same-origin');
    });

    it('handles /models/*/manifest.json when network is non-ok and cache misses (falls back to fetch)', async () => {
      const req = { method: 'GET', url: 'https://omr.example.test/models/v1/manifest.json' };
      const errResp1 = new Response('server error', { status: 503 });
      const errResp2 = new Response('still down', { status: 503 });
      mockFetch.mockResolvedValueOnce(errResp1).mockResolvedValueOnce(errResp2);

      const { respondPromise } = dispatchFetch(req);
      const res = await respondPromise!;

      expect(res).toBe(errResp2);
      expect(mockFetch).toHaveBeenCalledTimes(2);
      expect(shellCache.put).not.toHaveBeenCalled();
    });

    it('handles /models/*/manifest.json when fetch returns null and cache hits', async () => {
      const req = { method: 'GET', url: 'https://omr.example.test/models/v1/manifest.json' };
      shellCache._store.set(req.url, new Response('{"ok":1}', { status: 200 }));
      mockFetch.mockResolvedValueOnce(null);

      const { respondPromise } = dispatchFetch(req);
      const res = await respondPromise!;
      expect(await res.text()).toBe('{"ok":1}');
    });

    it('serves cached same-origin assets with isolation headers without hitting network', async () => {
      const req = { method: 'GET', url: 'https://omr.example.test/app.js' };
      shellCache._store.set(req.url, new Response('console.log(1)', { status: 200 }));

      const { respondPromise } = dispatchFetch(req);
      const res = await respondPromise!;

      expect(mockFetch).not.toHaveBeenCalled();
      expect(res.headers.get('Cross-Origin-Opener-Policy')).toBe('same-origin');
      expect(await res.text()).toBe('console.log(1)');
    });

    it('returns cached opaque response untouched in withIsolationHeaders', async () => {
      const req = { method: 'GET', url: 'https://omr.example.test/opaque-asset' };
      const opaqueResp = { type: 'opaque', status: 0, ok: false, headers: new Headers() };
      shellCache._store.set(req.url, opaqueResp);

      const { respondPromise } = dispatchFetch(req);
      const res = await respondPromise!;

      expect(res).toBe(opaqueResp);
    });

    it('fetches, caches, and isolates same-origin cache misses when network succeeds', async () => {
      const req = { method: 'GET', url: 'https://omr.example.test/wasm/mscz_wasm.wasm' };
      const netResp = new Response('wasm-bytes', {
        status: 200,
        headers: { 'Content-Type': 'application/wasm' },
      });
      mockFetch.mockResolvedValueOnce(netResp);

      const { respondPromise } = dispatchFetch(req);
      const res = await respondPromise!;

      expect(shellCache.put).toHaveBeenCalledTimes(1);
      expect(res.headers.get('Cross-Origin-Embedder-Policy')).toBe('require-corp');
      expect(res.headers.get('Content-Type')).toBe('application/wasm');
      expect(await res.text()).toBe('wasm-bytes');
    });

    it('still returns isolated network response even if cache.put throws (e.g. quota exceeded)', async () => {
      const req = { method: 'GET', url: 'https://omr.example.test/style.css' };
      shellCache.put.mockRejectedValueOnce(new Error('QuotaExceededError'));
      mockFetch.mockResolvedValueOnce(new Response('body{}', { status: 200 }));

      const { respondPromise } = dispatchFetch(req);
      const res = await respondPromise!;

      expect(res.headers.get('Cross-Origin-Opener-Policy')).toBe('same-origin');
      expect(await res.text()).toBe('body{}');
    });

    it('returns non-ok or null network response directly without caching on cache miss', async () => {
      const req404 = { method: 'GET', url: 'https://omr.example.test/missing.js' };
      const notFound = new Response('Not Found', { status: 404 });
      mockFetch.mockResolvedValueOnce(notFound);

      const { respondPromise: p1 } = dispatchFetch(req404);
      const r1 = await p1!;
      expect(r1).toBe(notFound);
      expect(shellCache.put).not.toHaveBeenCalled();

      const reqNull = { method: 'GET', url: 'https://omr.example.test/null-resp' };
      mockFetch.mockResolvedValueOnce(null);
      const { respondPromise: p2 } = dispatchFetch(reqNull);
      const r2 = await p2!;
      expect(r2).toBeNull();
    });
  });
});
