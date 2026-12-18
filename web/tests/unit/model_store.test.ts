import { describe, it, expect, vi, afterEach } from 'vitest';
import {
  OPFS_ROOT_DIR,
  CACHE_API_NAME,
  INDEX_FILENAME,
  DEFAULT_MAX_STORE_BYTES,
  DEFAULT_MAX_CACHE_API_ENTRIES,
  deriveFileNameFromUrl,
  pruneModelStore,
  fetchModelArtifact,
  deleteModelArtifact,
  fetchModelExternalDataHandle,
  fetchModelBytes,
} from '../../model_store.js';

interface MockFileLike {
  size: number;
  arrayBuffer(): Promise<ArrayBuffer>;
  text(): Promise<string>;
}

class InMemoryFileHandle {
  private store: Map<string, Uint8Array>;
  public name: string;
  public syncChunkLimit: number | null;
  public omitFlush: boolean;
  public forceSyncReturn: number | null;

  constructor(
    store: Map<string, Uint8Array>,
    name: string,
    opts: { syncChunkLimit?: number | null; omitFlush?: boolean; forceSyncReturn?: number | null } = {},
  ) {
    this.store = store;
    this.name = name;
    this.syncChunkLimit = opts.syncChunkLimit ?? null;
    this.omitFlush = Boolean(opts.omitFlush);
    this.forceSyncReturn = opts.forceSyncReturn ?? null;
  }

  async getFile(): Promise<MockFileLike> {
    const data = this.store.get(this.name);
    if (!data) {
      const err = new Error(`NotFoundError: ${this.name}`);
      err.name = 'NotFoundError';
      throw err;
    }
    return {
      size: data.byteLength,
      async arrayBuffer() {
        return data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer;
      },
      async text() {
        return new TextDecoder().decode(data);
      },
    };
  }

  async createWritable() {
    const chunks: Uint8Array[] = [];
    const store = this.store;
    const name = this.name;
    return {
      async write(chunk: Uint8Array | ArrayBuffer | string) {
        const bytes =
          chunk instanceof Uint8Array
            ? new Uint8Array(chunk)
            : chunk instanceof ArrayBuffer
              ? new Uint8Array(chunk)
              : new TextEncoder().encode(String(chunk));
        chunks.push(bytes);
      },
      async close() {
        const total = chunks.reduce((s, c) => s + c.byteLength, 0);
        const merged = new Uint8Array(total);
        let off = 0;
        for (const c of chunks) {
          merged.set(c, off);
          off += c.byteLength;
        }
        store.set(name, merged);
      },
      async abort() {},
    };
  }
}

class InMemorySyncOnlyFileHandle {
  private store: Map<string, Uint8Array>;
  public name: string;
  private syncChunkLimit: number | null;
  private omitFlush: boolean;
  private forceSyncReturn: number | null;

  constructor(
    store: Map<string, Uint8Array>,
    name: string,
    opts: { syncChunkLimit?: number | null; omitFlush?: boolean; forceSyncReturn?: number | null } = {},
  ) {
    this.store = store;
    this.name = name;
    this.syncChunkLimit = opts.syncChunkLimit ?? null;
    this.omitFlush = Boolean(opts.omitFlush);
    this.forceSyncReturn = opts.forceSyncReturn ?? null;
  }

  async getFile(): Promise<MockFileLike> {
    const data = this.store.get(this.name);
    if (!data) {
      const err = new Error(`NotFoundError: ${this.name}`);
      err.name = 'NotFoundError';
      throw err;
    }
    return {
      size: data.byteLength,
      async arrayBuffer() {
        return data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer;
      },
      async text() {
        return new TextDecoder().decode(data);
      },
    };
  }

  async createSyncAccessHandle() {
    let buf = new Uint8Array(0);
    const store = this.store;
    const name = this.name;
    const chunkLimit = this.syncChunkLimit;
    const forceReturn = this.forceSyncReturn;
    let closed = false;

    const handle: Record<string, unknown> = {
      truncate(n: number) {
        buf = new Uint8Array(n);
      },
      write(chunk: Uint8Array, { at = 0 }: { at?: number } = {}) {
        if (forceReturn !== null) return forceReturn;
        const len = chunkLimit !== null ? Math.min(chunkLimit, chunk.byteLength) : chunk.byteLength;
        const needed = at + len;
        if (needed > buf.byteLength) {
          const grown = new Uint8Array(needed);
          grown.set(buf, 0);
          buf = grown;
        }
        buf.set(chunk.subarray(0, len), at);
        return len;
      },
      close() {
        closed = true;
        store.set(name, buf);
      },
      get closed() {
        return closed;
      },
    };
    if (!this.omitFlush) {
      handle.flush = () => {
        store.set(name, buf);
      };
    }
    return handle;
  }
}

class InMemoryDirHandle {
  public dirs = new Map<string, InMemoryDirHandle>();
  public files = new Map<string, Uint8Array>();
  public syncOnly: boolean;
  public syncOpts: { syncChunkLimit?: number | null; omitFlush?: boolean; forceSyncReturn?: number | null };

  constructor(
    opts: {
      syncOnly?: boolean;
      syncChunkLimit?: number | null;
      omitFlush?: boolean;
      forceSyncReturn?: number | null;
    } = {},
  ) {
    this.syncOnly = Boolean(opts.syncOnly);
    this.syncOpts = opts;
  }

  async getDirectoryHandle(name: string, { create = false } = {}): Promise<InMemoryDirHandle> {
    if (!this.dirs.has(name)) {
      if (!create) {
        const err = new Error(`NotFoundError: dir ${name}`);
        err.name = 'NotFoundError';
        throw err;
      }
      this.dirs.set(name, new InMemoryDirHandle({ syncOnly: this.syncOnly, ...this.syncOpts }));
    }
    return this.dirs.get(name)!;
  }

  async getFileHandle(name: string, { create = false } = {}) {
    if (!this.files.has(name) && !create) {
      const err = new Error(`NotFoundError: file ${name}`);
      err.name = 'NotFoundError';
      throw err;
    }
    return this.syncOnly
      ? new InMemorySyncOnlyFileHandle(this.files, name, this.syncOpts)
      : new InMemoryFileHandle(this.files, name, this.syncOpts);
  }

  async removeEntry(name: string) {
    if (!this.files.has(name) && !this.dirs.has(name)) {
      const err = new Error(`NotFoundError: ${name}`);
      err.name = 'NotFoundError';
      throw err;
    }
    this.files.delete(name);
    this.dirs.delete(name);
  }
}

function makeOpfsStorage(opts: ConstructorParameters<typeof InMemoryDirHandle>[0] = {}) {
  const root = new InMemoryDirHandle(opts);
  return {
    root,
    async getDirectory() {
      return root;
    },
  };
}

interface MockCacheBucket {
  match(key: string | { url: string }): Promise<Response | undefined>;
  put(key: string | { url: string }, resp: Response): Promise<void>;
  keys?: () => Promise<Array<string | { url: string }>>;
  delete?: (key: string | { url: string }) => Promise<boolean>;
}

function makeCacheStorage({ withKeysAndDelete = true, stringKeys = false } = {}) {
  const buckets = new Map<string, Map<string, Response>>();
  return {
    buckets,
    async open(name: string): Promise<MockCacheBucket> {
      if (!buckets.has(name)) buckets.set(name, new Map());
      const map = buckets.get(name)!;
      const cache: MockCacheBucket = {
        async match(key: string | { url: string }) {
          const k = typeof key === 'string' ? key : key.url;
          return map.get(k);
        },
        async put(key: string | { url: string }, resp: Response) {
          const k = typeof key === 'string' ? key : key.url;
          map.set(k, resp);
        },
      };
      if (withKeysAndDelete) {
        cache.keys = async () =>
          Array.from(map.keys()).map((u) => (stringKeys ? u : { url: u }));
        cache.delete = async (key: string | { url: string }) => {
          const k = typeof key === 'string' ? key : key.url;
          return map.delete(k);
        };
      }
      return cache;
    },
  };
}

function makeStreamingResponse(
  chunks: Array<Uint8Array | ArrayBuffer>,
  { contentLength, withBlob = false }: { contentLength?: number; withBlob?: boolean } = {},
) {
  const totalLen = chunks.reduce((s, c) => s + c.byteLength, 0);
  const full = new Uint8Array(totalLen);
  let off = 0;
  for (const c of chunks) {
    const u8 = c instanceof Uint8Array ? c : new Uint8Array(c);
    full.set(u8, off);
    off += u8.byteLength;
  }

  let idx = 0;
  let lockReleased = false;
  const headers = new Headers();
  if (contentLength !== undefined) {
    headers.set('Content-Length', String(contentLength));
  }

  const resp: Record<string, unknown> = {
    ok: true,
    status: 200,
    headers,
    body: {
      getReader() {
        return {
          async read() {
            if (idx < chunks.length) {
              return { done: false, value: chunks[idx++] };
            }
            return { done: true, value: undefined };
          },
          releaseLock() {
            lockReleased = true;
          },
        };
      },
    },
    async arrayBuffer() {
      return full.buffer.slice(0);
    },
    get _lockReleased() {
      return lockReleased;
    },
  };

  if (withBlob) {
    resp.blob = async () => new Blob([full]);
  }
  return resp;
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('constants & deriveFileNameFromUrl', () => {
  it('exports expected cache constants', () => {
    expect(OPFS_ROOT_DIR).toBe('uniomr-cache');
    expect(CACHE_API_NAME).toBe('uniomr-model-store-v1');
    expect(INDEX_FILENAME).toBe('_index.json');
    expect(DEFAULT_MAX_STORE_BYTES).toBe(Math.floor(1.5 * 1024 * 1024 * 1024));
    expect(DEFAULT_MAX_CACHE_API_ENTRIES).toBe(64);
  });

  it('derives sanitized filenames from URLs, strips query/hash/origin, and handles empty paths', () => {
    expect(deriveFileNameFromUrl('')).toBe('artifact.bin');
    expect(deriveFileNameFromUrl(null as unknown as string)).toBe('artifact.bin');
    expect(deriveFileNameFromUrl('https://cdn.example.com/')).toBe('artifact.bin');
    expect(deriveFileNameFromUrl('/encoder.onnx')).toBe('encoder.onnx');
    expect(deriveFileNameFromUrl('https://cdn.example.com/models/v3/webgpu/enc.onnx?dl=1#top')).toBe(
      'webgpu_enc.onnx',
    );
    expect(deriveFileNameFromUrl('./a/../b/c@d!.bin')).toBe('b_c_d_.bin');
    expect(deriveFileNameFromUrl('/.../.../..')).toBe('..._...');
    expect(deriveFileNameFromUrl('/___/')).toBe('artifact.bin');
  });
});

describe('locking, globals, and network error handling', () => {
  it('uses navigator.locks.request when available and falls back to global navigator.storage / caches / fetch', async () => {
    const opfs = makeOpfsStorage();
    const cachesMock = makeCacheStorage();
    const payload = new Uint8Array([1, 2, 3, 4]);
    const lockCalls: string[] = [];

    const fetchMock = vi.fn(async () => ({
      ok: true,
      status: 200,
      async arrayBuffer() {
        return payload.buffer.slice(0);
      },
    }));

    vi.stubGlobal('navigator', {
      storage: opfs,
      locks: {
        request: vi.fn(async (name: string, fn: () => Promise<unknown>) => {
          lockCalls.push(name);
          return await fn();
        }),
      },
    });
    vi.stubGlobal('caches', cachesMock);
    vi.stubGlobal('fetch', fetchMock);

    const cold = await fetchModelBytes('https://example.com/m/model.onnx', {
      modelKey: '  ',
      versionTag: '..',
    });
    expect(cold).toEqual(payload);
    // 1. OPFS check, 2. Cache API check, 3. OPFS write
    expect(lockCalls).toEqual(['uniomr-model-store', 'uniomr-model-store', 'uniomr-model-store']);
    expect(fetchMock).toHaveBeenCalledTimes(1);

    const warm = await fetchModelArtifact('https://example.com/m/model.onnx', {
      modelKey: '  ',
      versionTag: '..',
    });
    expect(warm.source).toBe('opfs');
    expect(warm.bytes).toEqual(payload);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(lockCalls).toHaveLength(4);
  });

  it('serializes concurrent accesses via in-process lock queue when navigator.locks is absent', async () => {
    vi.stubGlobal('navigator', {});
    const opfs = makeOpfsStorage();
    const order: string[] = [];
    const origGetDir = opfs.getDirectory.bind(opfs);
    opfs.getDirectory = async () => {
      order.push('enter');
      await new Promise((r) => setTimeout(r, 5));
      order.push('exit');
      return await origGetDir();
    };

    await Promise.all([
      pruneModelStore({ storageImpl: opfs }),
      pruneModelStore({ storageImpl: opfs }),
    ]);
    expect(order).toEqual(['enter', 'exit', 'enter', 'exit']);
  });

  it('throws on unavailable fetch, non-ok HTTP status, null response, and fetch rejection', async () => {
    vi.stubGlobal('fetch', undefined);
    await expect(
      fetchModelArtifact('./a.onnx', { storageImpl: null, cachesImpl: null }),
    ).rejects.toThrow('fetch is unavailable');

    await expect(
      fetchModelArtifact('./a.onnx', {
        storageImpl: null,
        cachesImpl: null,
        fetchImpl: async () => ({ ok: false, status: 404 }),
      }),
    ).rejects.toThrow('HTTP 404');

    await expect(
      fetchModelArtifact('./a.onnx', {
        storageImpl: null,
        cachesImpl: null,
        fetchImpl: async () => null,
      }),
    ).rejects.toThrow('HTTP ERR');

    await expect(
      fetchModelArtifact('./a.onnx', {
        storageImpl: null,
        cachesImpl: null,
        fetchImpl: async () => {
          const err = new Error('The operation was aborted');
          err.name = 'AbortError';
          throw err;
        },
      }),
    ).rejects.toThrow('aborted');
  });
});

describe('OPFS read/write/invalid index/SyncAccessHandle & Cache API fallbacks', () => {
  it('treats 0-byte OPFS files, malformed _index.json, and non-indexed OPFS entries as misses and repairs them', async () => {
    const opfs = makeOpfsStorage();
    const cacheRoot = await opfs.root.getDirectoryHandle(OPFS_ROOT_DIR, { create: true });
    // Malformed _index.json without entries
    await cacheRoot.files.set(INDEX_FILENAME, new TextEncoder().encode('{"bad":true}'));
    const mDir = await cacheRoot.getDirectoryHandle('m1', { create: true });
    const vDir = await mDir.getDirectoryHandle('v1', { create: true });
    vDir.files.set('empty.onnx', new Uint8Array(0));
    vDir.files.set('stale.onnx', new Uint8Array([1, 2, 3]));

    const expected = new Uint8Array([9, 8, 7, 6]);
    const fetchImpl = vi.fn(async () => ({
      ok: true,
      status: 200,
      async arrayBuffer() {
        return expected.buffer.slice(0);
      },
    }));

    const rEmpty = await fetchModelArtifact('/empty.onnx', {
      modelKey: 'm1',
      versionTag: 'v1',
      fetchImpl,
      storageImpl: opfs,
      cachesImpl: null,
    });
    expect(rEmpty.source).toBe('network');

    const rStale = await fetchModelArtifact('/stale.onnx', {
      modelKey: 'm1',
      versionTag: 'v1',
      fetchImpl,
      storageImpl: opfs,
      cachesImpl: null,
    });
    expect(rStale.source).toBe('network');
    expect(rStale.bytes).toEqual(expected);

    // Also test existing index entry whose byteLength disagrees with disk -> cleans index entry & refetches
    await cacheRoot.files.set(
      INDEX_FILENAME,
      new TextEncoder().encode(
        JSON.stringify({
          entries: {
            'm1/v1/stale.onnx': { modelKey: 'm1', versionTag: 'v1', fileName: 'stale.onnx', bytes: 999, lastAccessMs: 1 },
          },
        }),
      ),
    );
    vDir.files.set('stale.onnx', new Uint8Array([1, 2]));
    const rMismatch = await fetchModelArtifact('/stale.onnx', {
      modelKey: 'm1',
      versionTag: 'v1',
      fetchImpl,
      storageImpl: opfs,
      cachesImpl: null,
    });
    expect(rMismatch.source).toBe('network');

    // Corrupt JSON index
    await cacheRoot.files.set(INDEX_FILENAME, new TextEncoder().encode('{not json'));
    const rCorruptIdx = await fetchModelArtifact('/stale.onnx', {
      modelKey: 'm1',
      versionTag: 'v1',
      fetchImpl,
      storageImpl: opfs,
      cachesImpl: null,
    });
    expect(rCorruptIdx.source).toBe('network');
  });

  it('handles storage.getDirectory() returning null or incomplete directory handle', async () => {
    const payload = new Uint8Array([5, 6]);
    const fetchImpl = async () => ({ ok: true, status: 200, arrayBuffer: async () => payload.buffer.slice(0) });

    const r1 = await fetchModelArtifact('/x.onnx', {
      storageImpl: { async getDirectory() { return null; } },
      cachesImpl: null,
      fetchImpl,
    });
    expect(r1.cachedIn).toBeNull();

    const r2 = await fetchModelArtifact('/x.onnx', {
      storageImpl: { async getDirectory() { return {}; } },
      cachesImpl: null,
      fetchImpl,
    });
    expect(r2.cachedIn).toBeNull();
  });

  it('supports createSyncAccessHandle partial writes and missing flush(), and falls back on sync stall/incomplete/unsupported handle', async () => {
    const opfsPartial = makeOpfsStorage({ syncOnly: true, syncChunkLimit: 2, omitFlush: true });
    const payload = new Uint8Array([10, 20, 30, 40, 50]);
    const fetchImpl = vi.fn(async () => ({
      ok: true,
      status: 200,
      async arrayBuffer() {
        return payload.buffer.slice(0);
      },
    }));

    const cold = await fetchModelArtifact('/sync/part.onnx', {
      modelKey: 's1',
      versionTag: 'v1',
      fetchImpl,
      storageImpl: opfsPartial,
      cachesImpl: null,
    });
    expect(cold.cachedIn).toBe('opfs');

    const warm = await fetchModelArtifact('/sync/part.onnx', {
      modelKey: 's1',
      versionTag: 'v1',
      fetchImpl,
      storageImpl: opfsPartial,
      cachesImpl: null,
    });
    expect(warm.source).toBe('opfs');
    expect(warm.bytes).toEqual(payload);
    expect(fetchImpl).toHaveBeenCalledTimes(1);

    // Sync stall (returns 0) -> warns & falls back to Cache API
    const cachesMock = makeCacheStorage();
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const opfsStall = makeOpfsStorage({ syncOnly: true, forceSyncReturn: 0 });
    const stalled = await fetchModelArtifact('/sync/stall.onnx', {
      modelKey: 's2',
      versionTag: 'v1',
      fetchImpl,
      storageImpl: opfsStall,
      cachesImpl: cachesMock,
    });
    expect(stalled.cachedIn).toBe('cache');
    expect(warnSpy).toHaveBeenCalled();

    // Sync incomplete (returns > byteLength) -> warns & falls back
    const opfsOver = makeOpfsStorage({ syncOnly: true, forceSyncReturn: 999 });
    const over = await fetchModelArtifact('/sync/over.onnx', {
      modelKey: 's3',
      versionTag: 'v1',
      fetchImpl,
      storageImpl: opfsOver,
      cachesImpl: null,
    });
    expect(over.cachedIn).toBeNull();

    // Handle supporting neither createWritable nor createSyncAccessHandle
    const weirdDir = {
      async getDirectoryHandle() { return weirdDir; },
      async getFileHandle(_n: string, { create = false } = {}) {
        if (!create) throw new Error('NotFoundError');
        return {};
      },
      async removeEntry() { throw new Error('cannot remove'); },
    };
    const neither = await fetchModelArtifact('/sync/neither.onnx', {
      storageImpl: { async getDirectory() { return weirdDir; } },
      cachesImpl: null,
      fetchImpl,
    });
    expect(neither.cachedIn).toBeNull();
  });

  it('truncates via createSyncAccessHandle on write failure when removeEntry throws, and handles abort() throwing', async () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    let truncated = false;
    let closed = false;
    const brokenDir = {
      async getDirectoryHandle() { return brokenDir; },
      async getFileHandle(_n: string, { create = false } = {}) {
        if (!create) throw new Error('NotFoundError');
        return {
          async createWritable() {
            return {
              async write() { throw new Error('DiskFull'); },
              async close() {},
              async abort() { throw new Error('abort failed too'); },
            };
          },
          async createSyncAccessHandle() {
            return {
              truncate(n: number) { if (n === 0) truncated = true; },
              close() { closed = true; },
            };
          },
        };
      },
      async removeEntry() { throw new Error('removeEntry failed'); },
    };

    const res = await fetchModelArtifact('/fail.onnx', {
      storageImpl: { async getDirectory() { return brokenDir; } },
      cachesImpl: null,
      fetchImpl: async () => ({ ok: true, status: 200, arrayBuffer: async () => new Uint8Array([1]).buffer }),
    });
    expect(res.cachedIn).toBeNull();
    expect(truncated).toBe(true);
    expect(closed).toBe(true);
    expect(warnSpy).toHaveBeenCalled();
  });

  it('handles Cache API read/write errors, 0-byte Cache entries, string keys, count eviction, and Response unavailable', async () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const payload = new Uint8Array([7, 7, 7]);
    const fetchImpl = vi.fn(async () => ({
      ok: true,
      status: 200,
      async arrayBuffer() {
        return payload.buffer.slice(0);
      },
    }));

    // 1. Cache API open throws -> falls through to network
    const brokenCaches = {
      async open() { throw new Error('CacheStorage disabled'); },
    };
    const rBroken = await fetchModelArtifact('/a.onnx', {
      storageImpl: null,
      cachesImpl: brokenCaches,
      fetchImpl,
    });
    expect(rBroken.cachedIn).toBeNull();
    expect(warnSpy).toHaveBeenCalled();

    // 2. Cache hit with 0-byte response -> treated as miss, overwritten, then warm Cache hit!
    const cachesZero = makeCacheStorage({ stringKeys: true });
    const c = await cachesZero.open(CACHE_API_NAME);
    const key0 = 'https://uniomr-cache.local/m0/v1/z.onnx';
    await c.put(key0, new Response(new Uint8Array(0)));
    const rZero = await fetchModelArtifact('/z.onnx', {
      modelKey: 'm0',
      versionTag: 'v1',
      fileName: 'z.onnx',
      storageImpl: null,
      cachesImpl: cachesZero,
      fetchImpl,
    });
    expect(rZero.source).toBe('network');
    expect(rZero.cachedIn).toBe('cache');

    const rCacheHit = await fetchModelArtifact('/z.onnx', {
      modelKey: 'm0',
      versionTag: 'v1',
      fileName: 'z.onnx',
      storageImpl: null,
      cachesImpl: cachesZero,
      fetchImpl: () => { throw new Error('should hit cache'); },
    });
    expect(rCacheHit.source).toBe('cache');
    expect(rCacheHit.cachedIn).toBe('cache');
    expect(rCacheHit.bytes).toEqual(payload);

    // 3. Eviction by entry count (>= DEFAULT_MAX_CACHE_API_ENTRIES = 64) + keep same version + delete/match error tolerance
    const cachesMany = makeCacheStorage({ stringKeys: true });
    const bucket = await cachesMany.open(CACHE_API_NAME);
    await bucket.put(
      'https://uniomr-cache.local/mKeep/v1/keep.onnx',
      new Response(new Uint8Array(10), { headers: { 'Content-Length': '10' } }),
    );
    for (let i = 0; i < DEFAULT_MAX_CACHE_API_ENTRIES; i++) {
      await bucket.put(
        `https://uniomr-cache.local/old${i}/v0/f.onnx`,
        new Response(new Uint8Array(5), { headers: { 'X-UniOMR-Bytes': '5' } }),
      );
    }
    // Also inject one entry where match() throws and delete() throws for one stale key
    const origMatch = bucket.match as (k: unknown) => Promise<Response | undefined>;
    const origDelete = bucket.delete as (k: unknown) => Promise<boolean>;
    bucket.match = async (k: unknown) => {
      if (String(k).includes('old0')) throw new Error('match err');
      return await origMatch(k);
    };
    bucket.delete = async (k: unknown) => {
      if (String(k).includes('old1')) throw new Error('delete err');
      return await origDelete(k);
    };

    const rMany = await fetchModelArtifact('/new.onnx', {
      modelKey: 'mKeep',
      versionTag: 'v1',
      maxBytes: 12, // tight budget so keep.onnx stays skipped via `if (it.keep) continue;`
      storageImpl: null,
      cachesImpl: cachesMany,
      fetchImpl,
    });
    expect(rMany.cachedIn).toBe('cache');
    expect(cachesMany.buckets.get(CACHE_API_NAME)!.has('https://uniomr-cache.local/mKeep/v1/keep.onnx')).toBe(true);

    // Partial Cache eviction that stops early via `break` once within budget
    const cachesPartial = makeCacheStorage({ stringKeys: false });
    const pBucket = await cachesPartial.open(CACHE_API_NAME);
    await pBucket.put('https://uniomr-cache.local/a/v1/1.onnx', new Response(new Uint8Array(50), { headers: { 'X-UniOMR-Bytes': '50' } }));
    await pBucket.put('https://uniomr-cache.local/b/v1/2.onnx', new Response(new Uint8Array(50), { headers: { 'X-UniOMR-Bytes': '50' } }));
    const rPartial = await fetchModelArtifact('/3.onnx', {
      modelKey: 'c',
      versionTag: 'v1',
      maxBytes: 60, // budgetBytes = 60 - 3 = 57 -> evicts 1 entry (50 remaining <= 57) and breaks!
      storageImpl: null,
      cachesImpl: cachesPartial,
      fetchImpl,
    });
    expect(rPartial.cachedIn).toBe('cache');
    expect(cachesPartial.buckets.get(CACHE_API_NAME)!.size).toBe(2);

    // 4. Cache keys/delete throwing & Response undefined
    const throwingCaches = {
      async open() {
        return {
          async match() { return undefined; },
          async keys() { throw new Error('keys fail'); },
          async delete() { throw new Error('delete fail'); },
          async put() { throw new Error('put fail'); },
        };
      },
    };
    const rThrowPut = await fetchModelArtifact('/putfail.onnx', {
      storageImpl: null,
      cachesImpl: throwingCaches,
      fetchImpl,
    });
    expect(rThrowPut.cachedIn).toBeNull();

    // Fallback cache write failure after OPFS failure
    const failingOpfs = {
      async getDirectory() {
        return {
          async getDirectoryHandle() { return this; },
          async getFileHandle(_n: string, { create = false } = {}) {
            if (!create) throw new Error('NotFoundError');
            return { async createWritable() { throw new Error('OPFS fail'); } };
          },
          async removeEntry() {},
        };
      },
    };
    const rBothFail = await fetchModelArtifact('/bothfail.onnx', {
      storageImpl: failingOpfs,
      cachesImpl: throwingCaches,
      fetchImpl,
    });
    expect(rBothFail.cachedIn).toBeNull();

    // Response unavailable
    vi.stubGlobal('Response', undefined);
    const rNoResp = await fetchModelArtifact('/noresp.onnx', {
      storageImpl: null,
      cachesImpl: makeCacheStorage(),
      fetchImpl,
    });
    expect(rNoResp.cachedIn).toBeNull();
  });
});

describe('pruneModelStore & deleteModelArtifact', () => {
  it('prunes LRU entries, preserves keepModelKey/keepVersionTag, and tolerates NotFoundError and SecurityError', async () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const opfs = makeOpfsStorage();

    expect(await pruneModelStore({ storageImpl: null })).toEqual({ evicted: 0, totalBytes: 0 });
    expect(
      await pruneModelStore({
        storageImpl: { async getDirectory() { throw new Error('NoOPFS'); } },
      }),
    ).toEqual({ evicted: 0, totalBytes: 0 });
    expect(warnSpy).toHaveBeenCalledTimes(1);
    warnSpy.mockClear();

    const cacheRoot = await opfs.root.getDirectoryHandle(OPFS_ROOT_DIR, { create: true });
    // Populate 3 entries: oldest (100B, already missing on disk -> NotFoundError), middle (100B, SecurityError on remove),
    // keep (100B, keepModelKey+keepVersionTag), newest (100B, evictable)
    const mkEntry = async (m: string, v: string, f: string, bytes: number, writeDisk = true) => {
      if (writeDisk) {
        const md = await cacheRoot.getDirectoryHandle(m, { create: true });
        const vd = await md.getDirectoryHandle(v, { create: true });
        vd.files.set(f, new Uint8Array(bytes));
      }
    };
    await mkEntry('missing', 'v1', 'a.bin', 100, false);
    await mkEntry('locked', 'v1', 'b.bin', 100, true);
    await mkEntry('keepM', 'v2', 'k.bin', 100, true);
    await mkEntry('evictM', 'v1', 'e.bin', 100, true);

    await cacheRoot.files.set(
      INDEX_FILENAME,
      new TextEncoder().encode(
        JSON.stringify({
          entries: {
            'missing/v1/a.bin': { modelKey: 'missing', versionTag: 'v1', fileName: 'a.bin', bytes: 100, lastAccessMs: 1 },
            'locked/v1/b.bin': { modelKey: 'locked', versionTag: 'v1', fileName: 'b.bin', bytes: 100, lastAccessMs: 2 },
            'keepM/v2/k.bin': { modelKey: 'keepM', versionTag: 'v2', fileName: 'k.bin', bytes: 100, lastAccessMs: 3 },
            'evictM/v1/e.bin': { modelKey: 'evictM', versionTag: 'v1', fileName: 'e.bin', bytes: 100, lastAccessMs: 4 },
          },
        }),
      ),
    );

    const lockedDir = await (await cacheRoot.getDirectoryHandle('locked', { create: false })).getDirectoryHandle('v1', {
      create: false,
    });
    lockedDir.removeEntry = async () => {
      const err = new Error('Permission denied');
      err.name = 'SecurityError';
      throw err;
    };

    const res = await pruneModelStore({
      storageImpl: opfs,
      maxBytes: 200,
      keepModelKey: 'keepM',
      keepVersionTag: 'v2',
    });
    expect(res.evicted).toBe(2); // missing/v1/a.bin (NotFoundError) + evictM/v1/e.bin
    expect(res.totalBytes).toBe(200); // locked + keepM remain

    // Below budget -> evicted 0
    const resNoop = await pruneModelStore({ storageImpl: opfs, maxBytes: 500 });
    expect(resNoop).toEqual({ evicted: 0, totalBytes: 200 });
    expect(warnSpy).not.toHaveBeenCalled();

    // Tight budget (maxBytes: 50) while keepM/v2 is kept -> hits `if (it.modelKey === keepModelKey && it.versionTag === keepVersionTag) continue;`
    // Plus index write failure warns gracefully
    const origGetFileHandle = cacheRoot.getFileHandle.bind(cacheRoot);
    cacheRoot.getFileHandle = async (name: string, opts?: { create?: boolean }) => {
      if (name === INDEX_FILENAME && opts?.create) throw new Error('ReadOnlyFS');
      return await origGetFileHandle(name, opts);
    };
    await pruneModelStore({ storageImpl: opfs, maxBytes: 50, keepModelKey: 'keepM', keepVersionTag: 'v2' });
    expect(warnSpy).toHaveBeenCalled();
  });

  it('deleteModelArtifact deletes primary URL and pairedExternalData from both OPFS and Cache API', async () => {
    const opfs = makeOpfsStorage();
    const cachesMock = makeCacheStorage();
    const bytes = new Uint8Array([1, 2, 3]);
    const fetchImpl = async () => ({
      ok: true,
      status: 200,
      async arrayBuffer() { return bytes.buffer.slice(0); },
    });

    // Store primary + 2 external shards in OPFS and Cache API
    await fetchModelArtifact('./models/m/enc.onnx', {
      modelKey: 'm',
      versionTag: 'v1',
      fetchImpl,
      storageImpl: opfs,
      cachesImpl: null,
    });
    await fetchModelArtifact('./models/m/enc.onnx.data', {
      modelKey: 'm',
      versionTag: 'v1',
      fetchImpl,
      storageImpl: opfs,
      cachesImpl: null,
    });
    await fetchModelArtifact('./models/shared/extra.bin', {
      modelKey: 'm',
      versionTag: 'v1',
      fetchImpl,
      storageImpl: opfs,
      cachesImpl: null,
    });

    // Also put in Cache API
    await fetchModelArtifact('./models/m/enc.onnx', {
      modelKey: 'm',
      versionTag: 'v1',
      fetchImpl,
      storageImpl: null,
      cachesImpl: cachesMock,
    });

    await deleteModelArtifact('./models/m/enc.onnx', {
      modelKey: 'm',
      versionTag: 'v1',
      fileName: 'm_enc.onnx',
      pairedExternalData: ['enc.onnx.data', './models/shared/extra.bin', ''],
      storageImpl: opfs,
      cachesImpl: cachesMock,
    });

    const cacheRoot = await opfs.root.getDirectoryHandle(OPFS_ROOT_DIR, { create: false });
    const verDir = await (await cacheRoot.getDirectoryHandle('m', { create: false })).getDirectoryHandle('v1', {
      create: false,
    });
    expect(verDir.files.size).toBe(0);
    expect(cachesMock.buckets.get(CACHE_API_NAME)!.size).toBe(0);

    // Tolerate throwing OPFS & Cache API during delete and global caches fallback
    vi.stubGlobal('caches', cachesMock);
    await expect(
      deleteModelArtifact('./models/m/enc.onnx', {
        storageImpl: { async getDirectory() { throw new Error('boom'); } },
      }),
    ).resolves.toBeUndefined();
    await expect(
      deleteModelArtifact('./models/m/enc.onnx', {
        storageImpl: null,
        cachesImpl: { async open() { throw new Error('boom'); } },
      }),
    ).resolves.toBeUndefined();
  });
});

describe('fetchModelExternalDataHandle', () => {
  it('streams chunks via createWritable with Content-Length pre-pruning and serves warm OPFS File handle', async () => {
    const opfs = makeOpfsStorage();
    // Seed a stale entry to trigger pre-prune via Content-Length
    const cacheRoot = await opfs.root.getDirectoryHandle(OPFS_ROOT_DIR, { create: true });
    const oldVer = await (await cacheRoot.getDirectoryHandle('old', { create: true })).getDirectoryHandle('v0', {
      create: true,
    });
    oldVer.files.set('stale.bin', new Uint8Array(50));
    await cacheRoot.files.set(
      INDEX_FILENAME,
      new TextEncoder().encode(
        JSON.stringify({
          entries: {
            'old/v0/stale.bin': { modelKey: 'old', versionTag: 'v0', fileName: 'stale.bin', bytes: 50, lastAccessMs: 1 },
          },
        }),
      ),
    );

    const c1 = new Uint8Array([1, 2, 3]);
    const cEmpty = new Uint8Array(0);
    const c2 = new Uint8Array([4, 5, 6, 7]);
    const fetchImpl = vi.fn(async () =>
      makeStreamingResponse([c1, cEmpty, c2], { contentLength: 7 }),
    );

    const cold = await fetchModelExternalDataHandle('./models/v1/weights.bin', {
      modelKey: 'm',
      versionTag: 'v1',
      maxBytes: 55,
      fetchImpl,
      storageImpl: opfs,
      cachesImpl: null,
    });
    expect(cold.source).toBe('network');
    expect(cold.cachedIn).toBe('opfs');
    expect(new Uint8Array(await cold.handle.arrayBuffer())).toEqual(new Uint8Array([1, 2, 3, 4, 5, 6, 7]));
    // Stale entry was pruned before streaming
    expect(oldVer.files.has('stale.bin')).toBe(false);

    const warm = await fetchModelExternalDataHandle('./models/v1/weights.bin', {
      modelKey: 'm',
      versionTag: 'v1',
      fetchImpl,
      storageImpl: opfs,
      cachesImpl: null,
    });
    expect(warm.source).toBe('opfs');
    expect(fetchImpl).toHaveBeenCalledTimes(1);

    // Corrupt OPFS size triggers refetch
    const mVer = await (await cacheRoot.getDirectoryHandle('m', { create: false })).getDirectoryHandle('v1', {
      create: false,
    });
    mVer.files.set('v1_weights.bin', new Uint8Array([1]));
    const repaired = await fetchModelExternalDataHandle('./models/v1/weights.bin', {
      modelKey: 'm',
      versionTag: 'v1',
      fetchImpl,
      storageImpl: opfs,
      cachesImpl: null,
    });
    expect(repaired.source).toBe('network');
    expect(fetchImpl).toHaveBeenCalledTimes(2);
  });

  it('streams via createSyncAccessHandle (including ArrayBuffer chunks & partial writes) and handles non-streaming responses', async () => {
    const opfsSync = makeOpfsStorage({ syncOnly: true, syncChunkLimit: 2 });
    const c1 = new Uint8Array([11, 12, 13]);
    const c2 = new Uint8Array([14, 15]).buffer;
    const fetchStream = vi.fn(async () => makeStreamingResponse([c1, c2]));

    const streamed = await fetchModelExternalDataHandle('/ext/sync.bin', {
      modelKey: 'ms',
      versionTag: 'v1',
      fetchImpl: fetchStream,
      storageImpl: opfsSync,
      cachesImpl: null,
    });
    expect(streamed.source).toBe('network');
    expect(streamed.cachedIn).toBe('opfs');
    expect(new Uint8Array(await streamed.handle.arrayBuffer())).toEqual(new Uint8Array([11, 12, 13, 14, 15]));

    // Non-streaming response (no body.getReader)
    const payload = new Uint8Array([21, 22, 23]);
    const nonStream = await fetchModelExternalDataHandle('/ext/nostream.bin', {
      modelKey: 'ms',
      versionTag: 'v1',
      fetchImpl: async () => ({
        ok: true,
        status: 200,
        headers: new Headers(),
        async arrayBuffer() { return payload.buffer.slice(0); },
      }),
      storageImpl: opfsSync,
      cachesImpl: null,
    });
    expect(nonStream.cachedIn).toBe('opfs');
    expect(new Uint8Array(await nonStream.handle.arrayBuffer())).toEqual(payload);
  });

  it('handles stream abort/stall failures and falls back to Cache API Blob, arrayBuffer hit, and direct Uint8Array', async () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const cachesMock = makeCacheStorage();
    const payload = new Uint8Array([31, 32, 33, 34]);

    // 1. Mid-stream reader error with createWritable -> calls abort() (and tolerates abort/removeEntry errors) & falls back to Blob + Cache API
    let aborted = false;
    const abortingOpfs = {
      async getDirectory() {
        return {
          async getDirectoryHandle() { return this; },
          async getFileHandle(_n: string, { create = false } = {}) {
            if (!create) throw new Error('NotFoundError');
            return {
              async createWritable() {
                return {
                  async write() {},
                  async close() {},
                  async abort() { aborted = true; throw new Error('abort err'); },
                };
              },
            };
          },
          async removeEntry() { throw new Error('remove err'); },
        };
      },
    };
    const failingStreamFetch = async () => ({
      ok: true,
      status: 200,
      headers: new Headers(),
      body: {
        getReader() {
          return {
            async read() { throw new Error('StreamReset'); },
            releaseLock() { throw new Error('releaseLock err'); },
          };
        },
      },
      async blob() { return new Blob([payload]); },
    });

    const coldFallback = await fetchModelExternalDataHandle('/ext/blob.bin', {
      modelKey: 'mb',
      versionTag: 'v1',
      fetchImpl: failingStreamFetch,
      storageImpl: abortingOpfs,
      cachesImpl: cachesMock,
    });
    expect(aborted).toBe(true);
    expect(coldFallback.source).toBe('network');
    expect(coldFallback.cachedIn).toBe('cache');
    expect(warnSpy).toHaveBeenCalled();

    // Streaming with handle supporting neither createWritable nor createSyncAccessHandle + throwing openedCache.put
    const weirdOpfs = {
      async getDirectory() {
        return {
          async getDirectoryHandle() { return this; },
          async getFileHandle(_n: string, { create = false } = {}) {
            if (!create) throw new Error('NotFoundError');
            return {};
          },
          async removeEntry() {},
        };
      },
    };
    const putFailCaches = {
      async open() {
        return {
          async match() { throw new Error('cache read err'); },
          async put() { throw new Error('cache put err'); },
        };
      },
    };
    const weirdRes = await fetchModelExternalDataHandle('/ext/weird.bin', {
      storageImpl: weirdOpfs,
      cachesImpl: putFailCaches,
      fetchImpl: async () => makeStreamingResponse([payload], { withBlob: true }),
    });
    expect(weirdRes.source).toBe('network');
    expect(weirdRes.cachedIn).toBeNull();

    // Cache open succeeds but put throws on Blob fallback when OPFS is null
    const putFailOpenOk = {
      async open() {
        return {
          async match() { return undefined; },
          async put() { throw new Error('cache put err'); },
        };
      },
    };
    const blobPutFail = await fetchModelExternalDataHandle('/ext/blobputfail.bin', {
      storageImpl: null,
      cachesImpl: putFailOpenOk,
      fetchImpl: async () => makeStreamingResponse([payload], { withBlob: true }),
    });
    expect(blobPutFail.cachedIn).toBeNull();

    // Warm Cache API hit via blob()
    const warmBlob = await fetchModelExternalDataHandle('/ext/blob.bin', {
      modelKey: 'mb',
      versionTag: 'v1',
      fetchImpl: () => { throw new Error('should not fetch'); },
      storageImpl: null,
      cachesImpl: cachesMock,
    });
    expect(warmBlob.source).toBe('cache');
    expect(new Uint8Array(await warmBlob.handle.arrayBuffer())).toEqual(payload);

    // Warm Cache API hit when cachedResp lacks blob() -> uses arrayBuffer()
    const noBlobCaches = {
      async open() {
        return {
          async match() {
            return { async arrayBuffer() { return payload.buffer.slice(0); } };
          },
        };
      },
    };
    const warmU8 = await fetchModelExternalDataHandle('/ext/u8.bin', {
      storageImpl: null,
      cachesImpl: noBlobCaches,
      fetchImpl: () => { throw new Error('should not fetch'); },
    });
    expect(warmU8.source).toBe('cache');
    expect(warmU8.handle).toEqual(payload);

    // Direct Uint8Array fallback when OPFS unavailable and response has no blob()
    const directU8 = await fetchModelExternalDataHandle('/ext/raw.bin', {
      storageImpl: null,
      cachesImpl: null,
      fetchImpl: async () => ({
        ok: true,
        status: 200,
        async arrayBuffer() { return payload.buffer.slice(0); },
      }),
    });
    expect(directU8.source).toBe('network');
    expect(directU8.cachedIn).toBeNull();
    expect(directU8.handle).toEqual(payload);

    // OPFS sync stream stall + network errors
    const opfsStall = makeOpfsStorage({ syncOnly: true, forceSyncReturn: -1 });
    const stallFallback = await fetchModelExternalDataHandle('/ext/stall.bin', {
      storageImpl: opfsStall,
      cachesImpl: null,
      fetchImpl: async () => makeStreamingResponse([payload], { withBlob: true }),
    });
    expect(stallFallback.cachedIn).toBeNull();

    await expect(
      fetchModelExternalDataHandle('/ext/err.bin', {
        storageImpl: null,
        cachesImpl: null,
        fetchImpl: async () => ({ ok: false, status: 503 }),
      }),
    ).rejects.toThrow('HTTP 503');

    vi.stubGlobal('fetch', undefined);
    await expect(
      fetchModelExternalDataHandle('/ext/nofetch.bin', { storageImpl: null, cachesImpl: null }),
    ).rejects.toThrow('fetch is unavailable');
  });
});
