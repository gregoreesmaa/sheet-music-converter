/**
 * Versioned OPFS + Cache-API Model Store (`web/model_store.js`).
 *
 * Zero-dependency browser artifact store for `.onnx`, `.onnx.data`, and
 * `manifest.json` files:
 *   1. Primary: Origin Private File System (OPFS) under
 *      `/uniomr-cache/<modelKey>/<versionTag>/<fileName>` for `< 1 s` warm
 *      reloads with `0 MB` network transfer.
 *   2. Fallback: Cache API (`caches.open('uniomr-model-store-v1')`) when OPFS
 *      is unavailable (e.g. private browsing / restricted contexts).
 *   3. Graceful no-op: Direct `fetch(url)` if both OPFS and Cache API fail.
 *   4. Quota-safe LRU & stale-version cleanup (`<= 1.5 GiB` default cap).
 */

export const OPFS_ROOT_DIR = 'uniomr-cache';
export const CACHE_API_NAME = 'uniomr-model-store-v1';
export const INDEX_FILENAME = '_index.json';
export const DEFAULT_MAX_STORE_BYTES = Math.floor(1.5 * 1024 * 1024 * 1024); // 1.5 GiB
export const DEFAULT_MAX_CACHE_API_ENTRIES = 64;

export type ArtifactSource = 'opfs' | 'cache' | 'network';
export type ArtifactCacheLocation = 'opfs' | 'cache' | null;

export interface OpfsWritableStreamLike {
  write(data: Uint8Array | ArrayBuffer | string): Promise<void>;
  close(): Promise<void>;
  abort?(reason?: unknown): Promise<void>;
}

export interface OpfsSyncAccessHandleLike {
  truncate(newSize: number): void;
  write(buffer: ArrayBufferView | ArrayBuffer, options?: { at?: number }): number;
  flush?(): void;
  close(): void;
}

export interface OpfsFileHandleLike {
  getFile(): Promise<File>;
  createWritable?(options?: { keepExistingData?: boolean }): Promise<OpfsWritableStreamLike>;
  createSyncAccessHandle?(): Promise<OpfsSyncAccessHandleLike>;
}

export interface OpfsDirectoryHandleLike {
  getDirectoryHandle(name: string, options?: { create?: boolean }): Promise<OpfsDirectoryHandleLike>;
  getFileHandle(name: string, options?: { create?: boolean }): Promise<OpfsFileHandleLike>;
  removeEntry(name: string, options?: { recursive?: boolean }): Promise<void>;
  entries?(): AsyncIterableIterator<[string, unknown]>;
}

export interface OpfsStorageLike {
  getDirectory(): Promise<OpfsDirectoryHandleLike>;
}

export interface CacheLike {
  match(request: RequestInfo | URL): Promise<Response | undefined>;
  put(request: RequestInfo | URL, response: Response): Promise<void>;
  keys?(request?: RequestInfo | URL): Promise<readonly (Request | string)[]>;
  delete?(request: RequestInfo | URL): Promise<boolean>;
}

export interface CacheStorageLike {
  open(cacheName: string): Promise<CacheLike>;
}

export type FetchLike = (input: string) => Promise<Response>;

export interface OpfsIndexEntry {
  modelKey: string;
  versionTag: string;
  fileName: string;
  bytes: number;
  lastAccessMs: number;
}

export interface OpfsIndex {
  entries: Record<string, OpfsIndexEntry>;
}

export interface PruneModelStoreOptions {
  storageImpl?: OpfsStorageLike | null;
  maxBytes?: number;
  keepModelKey?: string | null;
  keepVersionTag?: string | null;
}

export interface PruneModelStoreResult {
  evicted: number;
  totalBytes: number;
}

export interface FetchModelArtifactOptions {
  modelKey?: string;
  versionTag?: string;
  fileName?: string | null;
  maxBytes?: number;
  fetchImpl?: FetchLike;
  storageImpl?: OpfsStorageLike | null;
  cachesImpl?: CacheStorageLike | null;
}

export interface FetchModelArtifactResult {
  bytes: Uint8Array;
  source: ArtifactSource;
  cachedIn: ArtifactCacheLocation;
}

export interface DeleteModelArtifactOptions {
  modelKey?: string;
  versionTag?: string;
  fileName?: string | null;
  pairedExternalData?: readonly string[];
  storageImpl?: OpfsStorageLike | null;
  cachesImpl?: CacheStorageLike | null;
}

export interface FetchModelExternalDataResult {
  handle: File | Blob | Uint8Array;
  source: ArtifactSource;
  cachedIn: ArtifactCacheLocation;
}

let _inProcessLockTail: Promise<void> = Promise.resolve();

function formatError(err: unknown): unknown {
  if (err && typeof err === 'object' && 'message' in err) {
    const msg = (err as { message?: unknown }).message;
    if (msg) return msg;
  }
  return err;
}

function isNotFoundError(err: unknown): boolean {
  if (!err || typeof err !== 'object') return false;
  const e = err as { name?: unknown; message?: unknown };
  return e.name === 'NotFoundError' || String(e.message ?? '').includes('NotFoundError');
}

async function withModelStoreLock<T>(fn: () => Promise<T>): Promise<T> {
  if (
    typeof navigator !== 'undefined' &&
    navigator.locks &&
    typeof navigator.locks.request === 'function'
  ) {
    return await navigator.locks.request('uniomr-model-store', fn);
  }
  const prev = _inProcessLockTail;
  let release: () => void = () => {};
  _inProcessLockTail = new Promise<void>((resolve) => {
    release = resolve;
  });
  await prev;
  try {
    return await fn();
  } finally {
    release();
  }
}

function toUint8Array(data: Uint8Array | ArrayBuffer | string | null | undefined): Uint8Array<ArrayBuffer> {
  if (data instanceof Uint8Array) {
    return data.buffer instanceof ArrayBuffer
      ? (data as Uint8Array<ArrayBuffer>)
      : new Uint8Array(data);
  }
  if (data instanceof ArrayBuffer) return new Uint8Array(data);
  return new TextEncoder().encode(String(data ?? ''));
}

async function writeFileHandle(
  fh: OpfsFileHandleLike,
  data: Uint8Array | ArrayBuffer | string | null | undefined,
): Promise<void> {
  const bytes = toUint8Array(data);
  if (typeof fh.createWritable === 'function') {
    const writable = await fh.createWritable();
    try {
      await writable.write(bytes);
      await writable.close();
    } catch (err) {
      try {
        if (typeof writable.abort === 'function') {
          await writable.abort();
        }
      } catch (_) {}
      throw err;
    }
    return;
  }
  if (typeof fh.createSyncAccessHandle === 'function') {
    const handle = await fh.createSyncAccessHandle();
    try {
      handle.truncate(0);
      let offset = 0;
      while (offset < bytes.byteLength) {
        const n = handle.write(bytes.subarray(offset), { at: offset });
        if (!Number.isFinite(n) || n <= 0) {
          throw new Error(`OPFS sync write stalled at ${offset}/${bytes.byteLength} bytes`);
        }
        offset += n;
      }
      if (offset !== bytes.byteLength) {
        throw new Error(`OPFS sync write incomplete: ${offset}/${bytes.byteLength} bytes`);
      }
      if (typeof handle.flush === 'function') {
        handle.flush();
      }
    } finally {
      handle.close();
    }
    return;
  }
  throw new Error('OPFS FileSystemFileHandle supports neither createWritable nor createSyncAccessHandle');
}

function sanitizeSegment(raw: string | null | undefined, fallback = 'default'): string {
  const s = String(raw ?? '')
    .trim()
    .replace(/[^a-zA-Z0-9._-]+/g, '_')
    .replace(/^_+|_+$/g, '');
  if (!s || s === '.' || s === '..') return fallback;
  return s;
}

export function deriveFileNameFromUrl(url: string): string {
  const clean = String(url || '').split(/[?#]/)[0];
  const pathOnly = clean.replace(/^[a-zA-Z][a-zA-Z0-9+.-]*:\/\/[^/]*/, '');
  const parts = pathOnly
    .split('/')
    .map((p) => p.trim())
    .filter((p) => p && p !== '.' && p !== '..');
  if (parts.length === 0) return 'artifact.bin';
  const tail = parts.length >= 2 ? parts.slice(-2).join('_') : parts[0];
  return sanitizeSegment(tail, 'artifact.bin');
}

function makeCacheApiKey(modelKey: string, versionTag: string, fileName: string): string {
  return `https://uniomr-cache.local/${encodeURIComponent(modelKey)}/${encodeURIComponent(versionTag)}/${encodeURIComponent(fileName)}`;
}

async function getOpfsCacheRoot(storageImpl?: OpfsStorageLike | null): Promise<OpfsDirectoryHandleLike | null> {
  const storage: OpfsStorageLike | null | undefined = storageImpl !== undefined
    ? storageImpl
    : (typeof navigator !== 'undefined' ? (navigator.storage as OpfsStorageLike | undefined) : null);
  if (!storage || typeof storage.getDirectory !== 'function') {
    return null;
  }
  const root = await storage.getDirectory();
  if (!root || typeof root.getDirectoryHandle !== 'function') {
    return null;
  }
  return await root.getDirectoryHandle(OPFS_ROOT_DIR, { create: true });
}

async function readOpfsIndex(cacheRoot: OpfsDirectoryHandleLike): Promise<OpfsIndex> {
  try {
    const fh = await cacheRoot.getFileHandle(INDEX_FILENAME, { create: false });
    const file = await fh.getFile();
    const txt = await file.text();
    const parsed: unknown = JSON.parse(txt);
    if (
      parsed &&
      typeof parsed === 'object' &&
      'entries' in parsed &&
      parsed.entries &&
      typeof parsed.entries === 'object'
    ) {
      return parsed as OpfsIndex;
    }
  } catch (_) {}
  return { entries: {} };
}

async function writeOpfsIndex(cacheRoot: OpfsDirectoryHandleLike, indexObj: OpfsIndex): Promise<void> {
  try {
    const fh = await cacheRoot.getFileHandle(INDEX_FILENAME, { create: true });
    await writeFileHandle(fh, JSON.stringify(indexObj));
  } catch (err) {
    console.warn('[model_store] Failed to write OPFS index:', formatError(err));
  }
}

async function _pruneOpfsUnlocked(
  cacheRoot: OpfsDirectoryHandleLike,
  {
    maxBytes = DEFAULT_MAX_STORE_BYTES,
    keepModelKey = null,
    keepVersionTag = null,
  }: {
    maxBytes?: number;
    keepModelKey?: string | null;
    keepVersionTag?: string | null;
  } = {},
): Promise<PruneModelStoreResult> {
  let evicted = 0;
  let totalBytes = 0;
  try {
    const index = await readOpfsIndex(cacheRoot);
    const items = Object.entries(index.entries || {}).map(([key, meta]) => ({
      key,
      modelKey: String(meta?.modelKey || ''),
      versionTag: String(meta?.versionTag || ''),
      fileName: String(meta?.fileName || ''),
      bytes: Math.max(0, Number(meta?.bytes) || 0),
      lastAccessMs: Number(meta?.lastAccessMs) || 0,
    }));

    totalBytes = items.reduce((acc, it) => acc + it.bytes, 0);
    if (totalBytes <= maxBytes) {
      return { evicted: 0, totalBytes };
    }

    // Evict stale versions first, then oldest lastAccessMs (LRU).
    items.sort((a, b) => {
      const aKeep = a.modelKey === keepModelKey && a.versionTag === keepVersionTag ? 1 : 0;
      const bKeep = b.modelKey === keepModelKey && b.versionTag === keepVersionTag ? 1 : 0;
      if (aKeep !== bKeep) return aKeep - bKeep;
      return a.lastAccessMs - b.lastAccessMs;
    });

    for (const it of items) {
      if (totalBytes <= maxBytes) break;
      if (it.modelKey === keepModelKey && it.versionTag === keepVersionTag) continue;
      let removed = false;
      try {
        const modelDir = await cacheRoot.getDirectoryHandle(it.modelKey, { create: false });
        const verDir = await modelDir.getDirectoryHandle(it.versionTag, { create: false });
        await verDir.removeEntry(it.fileName);
        removed = true;
      } catch (err) {
        if (isNotFoundError(err)) {
          removed = true;
        }
      }
      if (removed) {
        delete index.entries[it.key];
        totalBytes = Math.max(0, totalBytes - it.bytes);
        evicted += 1;
      }
    }

    await writeOpfsIndex(cacheRoot, index);
  } catch (err) {
    console.warn('[model_store] Failed to prune OPFS store:', formatError(err));
  }
  return { evicted, totalBytes };
}

/**
 * Prune least-recently-used / stale entries from OPFS so total cached bytes
 * stay `<= maxBytes` (default 1.5 GiB).
 */
export async function pruneModelStore({
  storageImpl,
  maxBytes = DEFAULT_MAX_STORE_BYTES,
  keepModelKey = null,
  keepVersionTag = null,
}: PruneModelStoreOptions = {}): Promise<PruneModelStoreResult> {
  return await withModelStoreLock(async () => {
    try {
      const cacheRoot = await getOpfsCacheRoot(storageImpl);
      if (!cacheRoot) return { evicted: 0, totalBytes: 0 };
      return await _pruneOpfsUnlocked(cacheRoot, { maxBytes, keepModelKey, keepVersionTag });
    } catch (err) {
      console.warn('[model_store] pruneModelStore error:', formatError(err));
      return { evicted: 0, totalBytes: 0 };
    }
  });
}

async function tryReadOpfs(
  cacheRoot: OpfsDirectoryHandleLike,
  modelKey: string,
  versionTag: string,
  fileName: string,
): Promise<Uint8Array | null> {
  const modelDir = await cacheRoot.getDirectoryHandle(modelKey, { create: false });
  const verDir = await modelDir.getDirectoryHandle(versionTag, { create: false });
  const fh = await verDir.getFileHandle(fileName, { create: false });
  const file = await fh.getFile();
  const buf = await file.arrayBuffer();
  if (!buf || buf.byteLength === 0) return null;
  return new Uint8Array(buf);
}

async function tryWriteOpfs(
  cacheRoot: OpfsDirectoryHandleLike,
  modelKey: string,
  versionTag: string,
  fileName: string,
  bytes: Uint8Array,
  maxBytes: number,
): Promise<void> {
  // Prune BEFORE writing so we don't temporarily exceed quota by bytes.byteLength.
  const preBudget = Math.max(0, maxBytes - bytes.byteLength);
  await _pruneOpfsUnlocked(cacheRoot, {
    maxBytes: preBudget,
    keepModelKey: modelKey,
    keepVersionTag: versionTag,
  });

  const modelDir = await cacheRoot.getDirectoryHandle(modelKey, { create: true });
  const verDir = await modelDir.getDirectoryHandle(versionTag, { create: true });
  const fh = await verDir.getFileHandle(fileName, { create: true });
  try {
    await writeFileHandle(fh, bytes);
  } catch (err) {
    try {
      await verDir.removeEntry(fileName);
    } catch (_) {
      try {
        if (typeof fh.createSyncAccessHandle === 'function') {
          const h = await fh.createSyncAccessHandle();
          try { h.truncate(0); } finally { h.close(); }
        }
      } catch (_) {}
    }
    throw err;
  }

  const index = await readOpfsIndex(cacheRoot);
  const entryKey = `${modelKey}/${versionTag}/${fileName}`;
  index.entries[entryKey] = {
    modelKey,
    versionTag,
    fileName,
    bytes: bytes.byteLength,
    lastAccessMs: Date.now(),
  };
  await writeOpfsIndex(cacheRoot, index);
}

async function putCacheApiWithEviction(
  cache: CacheLike,
  cacheApiKey: string,
  bytes: Uint8Array,
  {
    modelKey,
    versionTag,
    maxBytes = DEFAULT_MAX_STORE_BYTES,
    maxEntries = DEFAULT_MAX_CACHE_API_ENTRIES,
  }: {
    modelKey: string;
    versionTag: string;
    maxBytes?: number;
    maxEntries?: number;
  },
): Promise<boolean> {
  if (typeof Response !== 'function') return false;
  const keepPrefix = `https://uniomr-cache.local/${encodeURIComponent(modelKey)}/${encodeURIComponent(versionTag)}/`;

  if (typeof cache.keys === 'function' && typeof cache.delete === 'function') {
    try {
      const keys = await cache.keys();
      const entries: Array<{ key: Request | string; url: string; size: number; keep: number }> = [];
      let totalBytes = 0;
      for (const k of keys) {
        const url = typeof k === 'string' ? k : String(k?.url || '');
        if (url === cacheApiKey) continue;
        let size = 0;
        try {
          const resp = await cache.match(k);
          const hdr = resp?.headers?.get?.('X-UniOMR-Bytes') || resp?.headers?.get?.('Content-Length');
          size = Math.max(0, Number(hdr) || 0);
        } catch (_) {}
        totalBytes += size;
        entries.push({ key: k, url, size, keep: url.startsWith(keepPrefix) ? 1 : 0 });
      }

      // Evict stale versions first, then oldest entries while over byte or count budget
      const budgetBytes = Math.max(0, maxBytes - bytes.byteLength);
      const maxExisting = Math.max(0, maxEntries - 1);
      if (totalBytes > budgetBytes || entries.length > maxExisting) {
        entries.sort((a, b) => a.keep - b.keep);
        let remaining = entries.length;
        for (const it of entries) {
          if (totalBytes <= budgetBytes && remaining <= maxExisting) break;
          if (it.keep) continue;
          try {
            await cache.delete(it.key);
            totalBytes = Math.max(0, totalBytes - it.size);
            remaining -= 1;
          } catch (_) {}
        }
      }
    } catch (err) {
      console.warn('[model_store] Cache-API eviction warning:', formatError(err));
    }
  }

  const resp = new Response(toUint8Array(bytes), {
    headers: {
      'Content-Type': 'application/octet-stream',
      'X-UniOMR-Bytes': String(bytes.byteLength),
    },
  });
  await cache.put(cacheApiKey, resp);
  return true;
}

async function fetchNetworkBytes(url: string, fetchImpl?: FetchLike): Promise<Uint8Array> {
  const doFetch = fetchImpl || (typeof fetch === 'function' ? fetch : null);
  if (!doFetch) {
    throw new Error('fetch is unavailable in this environment');
  }
  const resp = await doFetch(url);
  if (!resp || !resp.ok) {
    throw new Error(`Failed to fetch model artifact ${url}: HTTP ${resp?.status ?? 'ERR'}`);
  }
  const buf = await resp.arrayBuffer();
  return new Uint8Array(buf);
}

/**
 * Fetch a model artifact with 3-tier persistence: OPFS -> Cache API -> network.
 */
export async function fetchModelArtifact(
  url: string,
  {
    modelKey = 'default',
    versionTag = 'v1',
    fileName = null,
    maxBytes = DEFAULT_MAX_STORE_BYTES,
    fetchImpl,
    storageImpl,
    cachesImpl,
  }: FetchModelArtifactOptions = {},
): Promise<FetchModelArtifactResult> {
  const safeModelKey = sanitizeSegment(modelKey, 'default');
  const safeVersionTag = sanitizeSegment(versionTag, 'v1');
  const safeFileName = sanitizeSegment(fileName || deriveFileNameFromUrl(url), 'artifact.bin');

  // 1. Try OPFS primary store (serialized via navigator.locks / in-process queue)
  let cacheRoot: OpfsDirectoryHandleLike | null = null;
  const opfsHit = await withModelStoreLock(async () => {
    try {
      cacheRoot = await getOpfsCacheRoot(storageImpl);
      if (cacheRoot) {
        const hit = await tryReadOpfs(cacheRoot, safeModelKey, safeVersionTag, safeFileName);
        if (hit && hit.byteLength > 0) {
          const index = await readOpfsIndex(cacheRoot);
          const entryKey = `${safeModelKey}/${safeVersionTag}/${safeFileName}`;
          const existingEntry = index.entries[entryKey];
          const expectedBytes = existingEntry?.bytes;
          if (expectedBytes !== hit.byteLength) {
            try {
              const modelDir = await cacheRoot.getDirectoryHandle(safeModelKey, { create: false });
              const verDir = await modelDir.getDirectoryHandle(safeVersionTag, { create: false });
              await verDir.removeEntry(safeFileName);
            } catch (_) {}
            if (existingEntry) {
              delete index.entries[entryKey];
              await writeOpfsIndex(cacheRoot, index);
            }
            return null;
          }
          if (existingEntry) {
            existingEntry.lastAccessMs = Date.now();
          }
          await writeOpfsIndex(cacheRoot, index);
          return hit;
        }
      }
    } catch (_) {
      // Miss or OPFS read failure; proceed to Cache API / network
    }
    return null;
  });
  if (opfsHit) {
    return { bytes: opfsHit, source: 'opfs', cachedIn: 'opfs' };
  }

  // 2. Always check Cache API on OPFS miss (fixes Safari/iOS where OPFS dir opens
  //    but writes fall back to Cache API!)
  const cacheStorage: CacheStorageLike | null = cachesImpl !== undefined
    ? cachesImpl
    : (typeof caches !== 'undefined' ? (caches as CacheStorageLike) : null);
  const cacheApiKey = makeCacheApiKey(safeModelKey, safeVersionTag, safeFileName);
  let openedCache: CacheLike | null = null;

  if (cacheStorage && typeof cacheStorage.open === 'function') {
    const storage = cacheStorage;
    const cacheHit = await withModelStoreLock(async () => {
      try {
        openedCache = await storage.open(CACHE_API_NAME);
        const cachedResp = await openedCache.match(cacheApiKey);
        if (cachedResp) {
          const buf = await cachedResp.arrayBuffer();
          if (buf && buf.byteLength > 0) {
            return new Uint8Array(buf);
          }
        }
      } catch (err) {
        console.warn('[model_store] Cache-API read failed:', formatError(err));
        openedCache = null;
      }
      return null;
    });
    if (cacheHit) {
      return { bytes: cacheHit, source: 'cache', cachedIn: 'cache' };
    }
  }

  // 3. Network fetch + best-effort write-back to OPFS (or Cache API)
  const bytes = await fetchNetworkBytes(url, fetchImpl);
  let cachedIn: ArtifactCacheLocation = null;

  if (cacheRoot) {
    const root: OpfsDirectoryHandleLike = cacheRoot;
    try {
      await withModelStoreLock(async () => {
        await tryWriteOpfs(root, safeModelKey, safeVersionTag, safeFileName, bytes, maxBytes);
      });
      cachedIn = 'opfs';
    } catch (err) {
      console.warn('[model_store] OPFS write failed (falling back to Cache API):', formatError(err));
      // OPFS write failed (e.g. private browsing / quota / Safari) -> try Cache API fallback
      if (cacheStorage && typeof cacheStorage.open === 'function') {
        const storage = cacheStorage;
        try {
          const stored = await withModelStoreLock(async () => {
            const targetCache = openedCache || (await storage.open(CACHE_API_NAME));
            openedCache = targetCache;
            return await putCacheApiWithEviction(targetCache, cacheApiKey, bytes, {
              modelKey: safeModelKey,
              versionTag: safeVersionTag,
              maxBytes,
            });
          });
          if (stored) cachedIn = 'cache';
        } catch (cacheErr) {
          console.warn('[model_store] Cache-API fallback write failed:', formatError(cacheErr));
        }
      }
    }
  } else if (openedCache) {
    const targetCache: CacheLike = openedCache;
    try {
      const stored = await withModelStoreLock(async () => {
        return await putCacheApiWithEviction(targetCache, cacheApiKey, bytes, {
          modelKey: safeModelKey,
          versionTag: safeVersionTag,
          maxBytes,
        });
      });
      if (stored) cachedIn = 'cache';
    } catch (cacheErr) {
      console.warn('[model_store] Cache-API write failed:', formatError(cacheErr));
    }
  }

  return { bytes, source: 'network', cachedIn };
}

/**
 * Delete a cached model artifact from both OPFS and Cache API (e.g. if
 * `InferenceSession.create(cachedBytes)` rejects a corrupt cached entry).
 */
export async function deleteModelArtifact(
  url: string,
  {
    modelKey = 'default',
    versionTag = 'v1',
    fileName = null,
    pairedExternalData = [],
    storageImpl,
    cachesImpl,
  }: DeleteModelArtifactOptions = {},
): Promise<void> {
  const urlsToDelete = [url];
  if (Array.isArray(pairedExternalData) && pairedExternalData.length > 0) {
    const baseDir = String(url || '').replace(/[^/]+$/, '');
    for (const ext of pairedExternalData) {
      if (ext) urlsToDelete.push(String(ext).includes('/') ? String(ext) : `${baseDir}${ext}`);
    }
  }
  for (let idx = 0; idx < urlsToDelete.length; idx++) {
    const targetUrl = urlsToDelete[idx];
    const safeModelKey = sanitizeSegment(modelKey, 'default');
    const safeVersionTag = sanitizeSegment(versionTag, 'v1');
    const safeFileName = sanitizeSegment(
      (idx === 0 && fileName) ? fileName : deriveFileNameFromUrl(targetUrl),
      'artifact.bin',
    );
    const cacheApiKey = makeCacheApiKey(safeModelKey, safeVersionTag, safeFileName);
    const cacheStorage: CacheStorageLike | null = cachesImpl !== undefined
      ? cachesImpl
      : (typeof caches !== 'undefined' ? (caches as CacheStorageLike) : null);

    await withModelStoreLock(async () => {
      try {
        const cacheRoot = await getOpfsCacheRoot(storageImpl);
        if (cacheRoot) {
          try {
            const modelDir = await cacheRoot.getDirectoryHandle(safeModelKey, { create: false });
            const verDir = await modelDir.getDirectoryHandle(safeVersionTag, { create: false });
            await verDir.removeEntry(safeFileName);
          } catch (_) {}
          const index = await readOpfsIndex(cacheRoot);
          const entryKey = `${safeModelKey}/${safeVersionTag}/${safeFileName}`;
          if (index.entries[entryKey]) {
            delete index.entries[entryKey];
            await writeOpfsIndex(cacheRoot, index);
          }
        }
      } catch (_) {}

      if (cacheStorage && typeof cacheStorage.open === 'function') {
        try {
          const cache = await cacheStorage.open(CACHE_API_NAME);
          if (typeof cache.delete === 'function') {
            await cache.delete(cacheApiKey);
          }
        } catch (_) {}
      }
    });
  }
}

async function streamResponseToFileHandle(fh: OpfsFileHandleLike, resp: Response): Promise<number> {
  let totalBytes = 0;
  if (resp.body && typeof resp.body.getReader === 'function') {
    const reader = resp.body.getReader();
    if (typeof fh.createWritable === 'function') {
      const writable = await fh.createWritable();
      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (value && value.byteLength > 0) {
            await writable.write(toUint8Array(value));
            totalBytes += value.byteLength;
          }
        }
        await writable.close();
      } catch (err) {
        try {
          if (typeof writable.abort === 'function') await writable.abort();
        } catch (_) {}
        throw err;
      } finally {
        try { reader.releaseLock(); } catch (_) {}
      }
      return totalBytes;
    }
    if (typeof fh.createSyncAccessHandle === 'function') {
      const handle = await fh.createSyncAccessHandle();
      try {
        handle.truncate(0);
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (value && value.byteLength > 0) {
            const bytes = value instanceof Uint8Array ? value : new Uint8Array(value);
            let off = 0;
            while (off < bytes.byteLength) {
              const n = handle.write(bytes.subarray(off), { at: totalBytes });
              if (!Number.isFinite(n) || n <= 0) {
                throw new Error(`OPFS sync stream stalled at ${totalBytes} bytes`);
              }
              off += n;
              totalBytes += n;
            }
          }
        }
        if (typeof handle.flush === 'function') handle.flush();
      } finally {
        handle.close();
        try { reader.releaseLock(); } catch (_) {}
      }
      return totalBytes;
    }
    throw new Error('OPFS FileSystemFileHandle supports neither createWritable nor createSyncAccessHandle');
  }
  const buf = await resp.arrayBuffer();
  const bytes = new Uint8Array(buf);
  await writeFileHandle(fh, bytes);
  return bytes.byteLength;
}

/**
 * Fetch an external weight shard (`.bin` / `.onnx.data`) as a zero-copy OPFS
 * `File` (or Cache-API `Blob`) handle, streaming `resp.body.getReader()`
 * chunk-by-chunk directly to OPFS on cold miss (`0 MB` ArrayBuffer spike).
 */
export async function fetchModelExternalDataHandle(
  url: string,
  {
    modelKey = 'default',
    versionTag = 'v1',
    fileName = null,
    maxBytes = DEFAULT_MAX_STORE_BYTES,
    fetchImpl,
    storageImpl,
    cachesImpl,
  }: FetchModelArtifactOptions = {},
): Promise<FetchModelExternalDataResult> {
  const safeModelKey = sanitizeSegment(modelKey, 'default');
  const safeVersionTag = sanitizeSegment(versionTag, 'v1');
  const safeFileName = sanitizeSegment(fileName || deriveFileNameFromUrl(url), 'weights.bin');

  // 1. Try OPFS zero-copy File handle hit
  let cacheRoot: OpfsDirectoryHandleLike | null = null;
  const opfsFile = await withModelStoreLock(async () => {
    try {
      cacheRoot = await getOpfsCacheRoot(storageImpl);
      if (cacheRoot) {
        const modelDir = await cacheRoot.getDirectoryHandle(safeModelKey, { create: false });
        const verDir = await modelDir.getDirectoryHandle(safeVersionTag, { create: false });
        const fh = await verDir.getFileHandle(safeFileName, { create: false });
        const file = await fh.getFile();
        if (file && file.size > 0) {
          const index = await readOpfsIndex(cacheRoot);
          const entryKey = `${safeModelKey}/${safeVersionTag}/${safeFileName}`;
          const existingEntry = index.entries[entryKey];
          const expectedBytes = existingEntry?.bytes;
          if (expectedBytes === file.size) {
            if (existingEntry) {
              existingEntry.lastAccessMs = Date.now();
            }
            await writeOpfsIndex(cacheRoot, index);
            return file;
          }
          try { await verDir.removeEntry(safeFileName); } catch (_) {}
          if (existingEntry) {
            delete index.entries[entryKey];
            await writeOpfsIndex(cacheRoot, index);
          }
        }
      }
    } catch (_) {}
    return null;
  });
  if (opfsFile) {
    return { handle: opfsFile, source: 'opfs', cachedIn: 'opfs' };
  }

  // 2. Try Cache API Blob hit
  const cacheStorage: CacheStorageLike | null = cachesImpl !== undefined
    ? cachesImpl
    : (typeof caches !== 'undefined' ? (caches as CacheStorageLike) : null);
  const cacheApiKey = makeCacheApiKey(safeModelKey, safeVersionTag, safeFileName);
  let openedCache: CacheLike | null = null;
  if (cacheStorage && typeof cacheStorage.open === 'function') {
    const storage = cacheStorage;
    const cacheBlob = await withModelStoreLock(async () => {
      try {
        openedCache = await storage.open(CACHE_API_NAME);
        const cachedResp = await openedCache.match(cacheApiKey);
        if (cachedResp) {
          if (typeof cachedResp.blob === 'function') {
            const b = await cachedResp.blob();
            if (b && b.size > 0) return b;
          }
          const buf = await cachedResp.arrayBuffer();
          if (buf && buf.byteLength > 0) return new Uint8Array(buf);
        }
      } catch (_) {
        openedCache = null;
      }
      return null;
    });
    if (cacheBlob) {
      return { handle: cacheBlob, source: 'cache', cachedIn: 'cache' };
    }
  }

  // 3. Cold network fetch: stream chunk-by-chunk directly into OPFS (0 MB ArrayBuffer spike)
  const doFetch = fetchImpl || (typeof fetch === 'function' ? fetch : null);
  if (!doFetch) {
    throw new Error('fetch is unavailable in this environment');
  }
  const resp = await doFetch(url);
  if (!resp || !resp.ok) {
    throw new Error(`Failed to fetch external data ${url}: HTTP ${resp?.status ?? 'ERR'}`);
  }

  if (cacheRoot) {
    const root: OpfsDirectoryHandleLike = cacheRoot;
    try {
      const streamedFile = await withModelStoreLock(async () => {
        const clHeader = resp.headers?.get?.('content-length') || resp.headers?.get?.('Content-Length');
        const estBytes = Math.max(0, Number(clHeader) || 0);
        if (estBytes > 0) {
          await _pruneOpfsUnlocked(root, {
            maxBytes: Math.max(0, maxBytes - estBytes),
            keepModelKey: safeModelKey,
            keepVersionTag: safeVersionTag,
          });
        }
        const modelDir = await root.getDirectoryHandle(safeModelKey, { create: true });
        const verDir = await modelDir.getDirectoryHandle(safeVersionTag, { create: true });
        const fh = await verDir.getFileHandle(safeFileName, { create: true });
        let writtenBytes = 0;
        try {
          writtenBytes = await streamResponseToFileHandle(fh, resp);
        } catch (err) {
          try { await verDir.removeEntry(safeFileName); } catch (_) {}
          throw err;
        }
        const index = await readOpfsIndex(root);
        const entryKey = `${safeModelKey}/${safeVersionTag}/${safeFileName}`;
        index.entries[entryKey] = {
          modelKey: safeModelKey,
          versionTag: safeVersionTag,
          fileName: safeFileName,
          bytes: writtenBytes,
          lastAccessMs: Date.now(),
        };
        await writeOpfsIndex(root, index);
        return await fh.getFile();
      });
      return { handle: streamedFile, source: 'network', cachedIn: 'opfs' };
    } catch (err) {
      console.warn('[model_store] OPFS stream failed:', formatError(err));
    }
  }

  // Fallback: Cache API Blob or direct Blob/Uint8Array
  if (typeof resp.blob === 'function') {
    const blob = await resp.blob();
    let cachedIn: ArtifactCacheLocation = null;
    if (openedCache && typeof Response === 'function') {
      const targetCache: CacheLike = openedCache;
      try {
        await withModelStoreLock(async () => {
          await targetCache.put(
            cacheApiKey,
            new Response(blob, {
              headers: {
                'Content-Type': 'application/octet-stream',
                'X-UniOMR-Bytes': String(blob.size),
              },
            }),
          );
        });
        cachedIn = 'cache';
      } catch (_) {}
    }
    return { handle: blob, source: 'network', cachedIn };
  }
  const bytes = new Uint8Array(await resp.arrayBuffer());
  return { handle: bytes, source: 'network', cachedIn: null };
}

/**
 * Convenience wrapper returning raw `Uint8Array` bytes for ORT `InferenceSession.create(bytes, opts)`.
 */
export async function fetchModelBytes(
  url: string,
  opts: FetchModelArtifactOptions = {},
): Promise<Uint8Array> {
  const { bytes } = await fetchModelArtifact(url, opts);
  return bytes;
}
