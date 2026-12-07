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
const DEFAULT_MAX_CACHE_API_ENTRIES = 16;

let _inProcessLockTail = Promise.resolve();

async function withModelStoreLock(fn) {
  if (
    typeof navigator !== 'undefined' &&
    navigator.locks &&
    typeof navigator.locks.request === 'function'
  ) {
    return await navigator.locks.request('uniomr-model-store', fn);
  }
  const prev = _inProcessLockTail;
  let release;
  _inProcessLockTail = new Promise((resolve) => {
    release = resolve;
  });
  await prev;
  try {
    return await fn();
  } finally {
    release();
  }
}

function toUint8Array(data) {
  if (data instanceof Uint8Array) return data;
  if (data instanceof ArrayBuffer) return new Uint8Array(data);
  return new TextEncoder().encode(String(data ?? ''));
}

async function writeFileHandle(fh, data) {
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

function sanitizeSegment(raw, fallback = 'default') {
  const s = String(raw ?? '')
    .trim()
    .replace(/[^a-zA-Z0-9._-]+/g, '_')
    .replace(/^_+|_+$/g, '');
  if (!s || s === '.' || s === '..') return fallback;
  return s;
}

export function deriveFileNameFromUrl(url) {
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

function makeCacheApiKey(modelKey, versionTag, fileName) {
  return `https://uniomr-cache.local/${encodeURIComponent(modelKey)}/${encodeURIComponent(versionTag)}/${encodeURIComponent(fileName)}`;
}

async function getOpfsCacheRoot(storageImpl) {
  const storage = storageImpl !== undefined
    ? storageImpl
    : (typeof navigator !== 'undefined' ? navigator.storage : null);
  if (!storage || typeof storage.getDirectory !== 'function') {
    return null;
  }
  const root = await storage.getDirectory();
  if (!root || typeof root.getDirectoryHandle !== 'function') {
    return null;
  }
  return await root.getDirectoryHandle(OPFS_ROOT_DIR, { create: true });
}

async function readOpfsIndex(cacheRoot) {
  try {
    const fh = await cacheRoot.getFileHandle(INDEX_FILENAME, { create: false });
    const file = await fh.getFile();
    const txt = await file.text();
    const parsed = JSON.parse(txt);
    if (parsed && typeof parsed === 'object' && parsed.entries && typeof parsed.entries === 'object') {
      return parsed;
    }
  } catch (_) {}
  return { entries: {} };
}

async function writeOpfsIndex(cacheRoot, indexObj) {
  try {
    const fh = await cacheRoot.getFileHandle(INDEX_FILENAME, { create: true });
    await writeFileHandle(fh, JSON.stringify(indexObj));
  } catch (err) {
    console.warn('[model_store] Failed to write OPFS index:', err?.message || err);
  }
}

async function _pruneOpfsUnlocked(
  cacheRoot,
  {
    maxBytes = DEFAULT_MAX_STORE_BYTES,
    keepModelKey = null,
    keepVersionTag = null,
  } = {},
) {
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
        if (err?.name === 'NotFoundError' || String(err?.message || '').includes('NotFoundError')) {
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
    console.warn('[model_store] Failed to prune OPFS store:', err?.message || err);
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
} = {}) {
  return await withModelStoreLock(async () => {
    try {
      const cacheRoot = await getOpfsCacheRoot(storageImpl);
      if (!cacheRoot) return { evicted: 0, totalBytes: 0 };
      return await _pruneOpfsUnlocked(cacheRoot, { maxBytes, keepModelKey, keepVersionTag });
    } catch (err) {
      console.warn('[model_store] pruneModelStore error:', err?.message || err);
      return { evicted: 0, totalBytes: 0 };
    }
  });
}

async function tryReadOpfs(cacheRoot, modelKey, versionTag, fileName) {
  const modelDir = await cacheRoot.getDirectoryHandle(modelKey, { create: false });
  const verDir = await modelDir.getDirectoryHandle(versionTag, { create: false });
  const fh = await verDir.getFileHandle(fileName, { create: false });
  const file = await fh.getFile();
  const buf = await file.arrayBuffer();
  if (!buf || buf.byteLength === 0) return null;
  return new Uint8Array(buf);
}

async function tryWriteOpfs(cacheRoot, modelKey, versionTag, fileName, bytes, maxBytes) {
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
  cache,
  cacheApiKey,
  bytes,
  {
    modelKey,
    versionTag,
    maxBytes = DEFAULT_MAX_STORE_BYTES,
    maxEntries = DEFAULT_MAX_CACHE_API_ENTRIES,
  } = {},
) {
  if (typeof Response !== 'function') return false;
  const keepPrefix = `https://uniomr-cache.local/${encodeURIComponent(modelKey)}/${encodeURIComponent(versionTag)}/`;

  if (typeof cache.keys === 'function' && typeof cache.delete === 'function') {
    try {
      const keys = await cache.keys();
      const entries = [];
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
      console.warn('[model_store] Cache-API eviction warning:', err?.message || err);
    }
  }

  const resp = new Response(bytes, {
    headers: {
      'Content-Type': 'application/octet-stream',
      'X-UniOMR-Bytes': String(bytes.byteLength),
    },
  });
  await cache.put(cacheApiKey, resp);
  return true;
}

async function fetchNetworkBytes(url, fetchImpl) {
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
 *
 * @param {string} url
 * @param {{
 *   modelKey?: string,
 *   versionTag?: string,
 *   fileName?: string,
 *   maxBytes?: number,
 *   fetchImpl?: Function,
 *   storageImpl?: object|null,
 *   cachesImpl?: object|null,
 * }} [opts]
 * @returns {Promise<{ bytes: Uint8Array, source: 'opfs'|'cache'|'network', cachedIn: 'opfs'|'cache'|null }>}
 */
export async function fetchModelArtifact(
  url,
  {
    modelKey = 'default',
    versionTag = 'v1',
    fileName = null,
    maxBytes = DEFAULT_MAX_STORE_BYTES,
    fetchImpl,
    storageImpl,
    cachesImpl,
  } = {},
) {
  const safeModelKey = sanitizeSegment(modelKey, 'default');
  const safeVersionTag = sanitizeSegment(versionTag, 'v1');
  const safeFileName = sanitizeSegment(fileName || deriveFileNameFromUrl(url), 'artifact.bin');

  // 1. Try OPFS primary store (serialized via navigator.locks / in-process queue)
  let cacheRoot = null;
  const opfsHit = await withModelStoreLock(async () => {
    try {
      cacheRoot = await getOpfsCacheRoot(storageImpl);
      if (cacheRoot) {
        const hit = await tryReadOpfs(cacheRoot, safeModelKey, safeVersionTag, safeFileName);
        if (hit && hit.byteLength > 0) {
          const index = await readOpfsIndex(cacheRoot);
          const entryKey = `${safeModelKey}/${safeVersionTag}/${safeFileName}`;
          const expectedBytes = index.entries[entryKey]?.bytes;
          if (expectedBytes !== hit.byteLength) {
            try {
              const modelDir = await cacheRoot.getDirectoryHandle(safeModelKey, { create: false });
              const verDir = await modelDir.getDirectoryHandle(safeVersionTag, { create: false });
              await verDir.removeEntry(safeFileName);
            } catch (_) {}
            if (index.entries[entryKey]) {
              delete index.entries[entryKey];
              await writeOpfsIndex(cacheRoot, index);
            }
            return null;
          }
          index.entries[entryKey].lastAccessMs = Date.now();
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
  const cacheStorage = cachesImpl !== undefined
    ? cachesImpl
    : (typeof caches !== 'undefined' ? caches : null);
  const cacheApiKey = makeCacheApiKey(safeModelKey, safeVersionTag, safeFileName);
  let openedCache = null;

  if (cacheStorage && typeof cacheStorage.open === 'function') {
    const cacheHit = await withModelStoreLock(async () => {
      try {
        openedCache = await cacheStorage.open(CACHE_API_NAME);
        const cachedResp = await openedCache.match(cacheApiKey);
        if (cachedResp) {
          const buf = await cachedResp.arrayBuffer();
          if (buf && buf.byteLength > 0) {
            return new Uint8Array(buf);
          }
        }
      } catch (err) {
        console.warn('[model_store] Cache-API read failed:', err?.message || err);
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
  let cachedIn = null;

  if (cacheRoot) {
    try {
      await withModelStoreLock(async () => {
        await tryWriteOpfs(cacheRoot, safeModelKey, safeVersionTag, safeFileName, bytes, maxBytes);
      });
      cachedIn = 'opfs';
    } catch (err) {
      console.warn('[model_store] OPFS write failed (falling back to Cache API):', err?.message || err);
      // OPFS write failed (e.g. private browsing / quota / Safari) -> try Cache API fallback
      if (cacheStorage && typeof cacheStorage.open === 'function') {
        try {
          const stored = await withModelStoreLock(async () => {
            openedCache = openedCache || (await cacheStorage.open(CACHE_API_NAME));
            return await putCacheApiWithEviction(openedCache, cacheApiKey, bytes, {
              modelKey: safeModelKey,
              versionTag: safeVersionTag,
              maxBytes,
            });
          });
          if (stored) cachedIn = 'cache';
        } catch (cacheErr) {
          console.warn('[model_store] Cache-API fallback write failed:', cacheErr?.message || cacheErr);
        }
      }
    }
  } else if (openedCache) {
    try {
      const stored = await withModelStoreLock(async () => {
        return await putCacheApiWithEviction(openedCache, cacheApiKey, bytes, {
          modelKey: safeModelKey,
          versionTag: safeVersionTag,
          maxBytes,
        });
      });
      if (stored) cachedIn = 'cache';
    } catch (cacheErr) {
      console.warn('[model_store] Cache-API write failed:', cacheErr?.message || cacheErr);
    }
  }

  return { bytes, source: 'network', cachedIn };
}

/**
 * Delete a cached model artifact from both OPFS and Cache API (e.g. if
 * `InferenceSession.create(cachedBytes)` rejects a corrupt cached entry).
 */
export async function deleteModelArtifact(
  url,
  {
    modelKey = 'default',
    versionTag = 'v1',
    fileName = null,
    storageImpl,
    cachesImpl,
  } = {},
) {
  const safeModelKey = sanitizeSegment(modelKey, 'default');
  const safeVersionTag = sanitizeSegment(versionTag, 'v1');
  const safeFileName = sanitizeSegment(fileName || deriveFileNameFromUrl(url), 'artifact.bin');
  const cacheApiKey = makeCacheApiKey(safeModelKey, safeVersionTag, safeFileName);
  const cacheStorage = cachesImpl !== undefined
    ? cachesImpl
    : (typeof caches !== 'undefined' ? caches : null);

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

/**
 * Convenience wrapper returning raw `Uint8Array` bytes for ORT `InferenceSession.create(bytes, opts)`.
 */
export async function fetchModelBytes(url, opts = {}) {
  const { bytes } = await fetchModelArtifact(url, opts);
  return bytes;
}
