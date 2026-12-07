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

function sanitizeSegment(raw, fallback = 'default') {
  const s = String(raw ?? '')
    .trim()
    .replace(/[^a-zA-Z0-9._-]+/g, '_')
    .replace(/^_+|_+$/g, '');
  return s || fallback;
}

export function deriveFileNameFromUrl(url) {
  const clean = String(url || '').split(/[?#]/)[0];
  const parts = clean.split('/').filter(Boolean);
  const last = parts.length > 0 ? parts[parts.length - 1] : 'artifact.bin';
  return sanitizeSegment(last, 'artifact.bin');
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
    const writable = await fh.createWritable();
    await writable.write(JSON.stringify(indexObj));
    await writable.close();
  } catch (_) {}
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
  let evicted = 0;
  let totalBytes = 0;
  try {
    const cacheRoot = await getOpfsCacheRoot(storageImpl);
    if (!cacheRoot) return { evicted: 0, totalBytes: 0 };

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
      try {
        const modelDir = await cacheRoot.getDirectoryHandle(it.modelKey, { create: false });
        const verDir = await modelDir.getDirectoryHandle(it.versionTag, { create: false });
        await verDir.removeEntry(it.fileName);
      } catch (_) {}
      delete index.entries[it.key];
      totalBytes = Math.max(0, totalBytes - it.bytes);
      evicted += 1;
    }

    await writeOpfsIndex(cacheRoot, index);
  } catch (_) {}
  return { evicted, totalBytes };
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
  const modelDir = await cacheRoot.getDirectoryHandle(modelKey, { create: true });
  const verDir = await modelDir.getDirectoryHandle(versionTag, { create: true });
  const fh = await verDir.getFileHandle(fileName, { create: true });
  const writable = await fh.createWritable();
  await writable.write(bytes);
  await writable.close();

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
  await pruneModelStore({
    storageImpl: { getDirectory: async () => ({ getDirectoryHandle: async () => cacheRoot }) },
    maxBytes,
    keepModelKey: modelKey,
    keepVersionTag: versionTag,
  });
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

  // 1. Try OPFS primary store
  let cacheRoot = null;
  try {
    cacheRoot = await getOpfsCacheRoot(storageImpl);
    if (cacheRoot) {
      const hit = await tryReadOpfs(cacheRoot, safeModelKey, safeVersionTag, safeFileName);
      if (hit && hit.byteLength > 0) {
        const index = await readOpfsIndex(cacheRoot);
        const entryKey = `${safeModelKey}/${safeVersionTag}/${safeFileName}`;
        if (index.entries[entryKey]) {
          index.entries[entryKey].lastAccessMs = Date.now();
          await writeOpfsIndex(cacheRoot, index);
        }
        return { bytes: hit, source: 'opfs', cachedIn: 'opfs' };
      }
    }
  } catch (_) {
    // Miss or OPFS read failure; proceed to Cache API / network
  }

  // 2. Try Cache API fallback when OPFS is unavailable
  const cacheStorage = cachesImpl !== undefined
    ? cachesImpl
    : (typeof caches !== 'undefined' ? caches : null);
  const cacheApiKey = makeCacheApiKey(safeModelKey, safeVersionTag, safeFileName);
  let openedCache = null;

  if (!cacheRoot && cacheStorage && typeof cacheStorage.open === 'function') {
    try {
      openedCache = await cacheStorage.open(CACHE_API_NAME);
      const cachedResp = await openedCache.match(cacheApiKey);
      if (cachedResp) {
        const buf = await cachedResp.arrayBuffer();
        if (buf && buf.byteLength > 0) {
          return { bytes: new Uint8Array(buf), source: 'cache', cachedIn: 'cache' };
        }
      }
    } catch (_) {
      openedCache = null;
    }
  }

  // 3. Network fetch + best-effort write-back to OPFS (or Cache API)
  const bytes = await fetchNetworkBytes(url, fetchImpl);
  let cachedIn = null;

  if (cacheRoot) {
    try {
      await tryWriteOpfs(cacheRoot, safeModelKey, safeVersionTag, safeFileName, bytes, maxBytes);
      cachedIn = 'opfs';
    } catch (_) {
      // OPFS write failed (e.g. private browsing / quota) -> try Cache API fallback
      if (cacheStorage && typeof cacheStorage.open === 'function') {
        try {
          openedCache = openedCache || (await cacheStorage.open(CACHE_API_NAME));
          if (typeof Response === 'function') {
            await openedCache.put(cacheApiKey, new Response(bytes));
            cachedIn = 'cache';
          }
        } catch (_) {}
      }
    }
  } else if (openedCache && typeof Response === 'function') {
    try {
      await openedCache.put(cacheApiKey, new Response(bytes));
      cachedIn = 'cache';
    } catch (_) {}
  }

  return { bytes, source: 'network', cachedIn };
}

/**
 * Convenience wrapper returning raw `Uint8Array` bytes for ORT `InferenceSession.create(bytes, opts)`.
 */
export async function fetchModelBytes(url, opts = {}) {
  const { bytes } = await fetchModelArtifact(url, opts);
  return bytes;
}
