import test from 'node:test';
import assert from 'node:assert/strict';
import {
  DEFAULT_MAX_CACHE_API_ENTRIES,
  deriveFileNameFromUrl,
  deleteModelArtifact,
  fetchModelArtifact,
  fetchModelBytes,
  fetchModelExternalDataHandle,
  pruneModelStore,
} from './model_store.js';

// ---------------------------------------------------------------------------
// Minimal in-memory OPFS Mock (supports nested directories, files, removeEntry)
// ---------------------------------------------------------------------------

class MockOpfsFileHandle {
  constructor(store, name) {
    this._store = store;
    this.name = name;
  }
  async getFile() {
    const data = this._store.get(this.name);
    if (!data) throw new Error('NotFoundError');
    const bytes = data instanceof Uint8Array ? data : new TextEncoder().encode(String(data));
    return {
      size: bytes.byteLength,
      async arrayBuffer() {
        return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
      },
      async text() {
        return new TextDecoder().decode(bytes);
      },
    };
  }
  async createWritable() {
    let buf = new Uint8Array(0);
    return {
      write: async (chunk) => {
        buf = chunk instanceof Uint8Array
          ? new Uint8Array(chunk)
          : new TextEncoder().encode(String(chunk));
      },
      close: async () => {
        this._store.set(this.name, buf);
      },
    };
  }
}

class MockOpfsDirHandle {
  constructor() {
    this.dirs = new Map();
    this.files = new Map();
  }
  async getDirectoryHandle(name, { create = false } = {}) {
    if (!this.dirs.has(name)) {
      if (!create) throw new Error(`NotFoundError: dir ${name}`);
      this.dirs.set(name, new MockOpfsDirHandle());
    }
    return this.dirs.get(name);
  }
  async getFileHandle(name, { create = false } = {}) {
    if (!this.files.has(name) && !create) {
      throw new Error(`NotFoundError: file ${name}`);
    }
    return new MockOpfsFileHandle(this.files, name);
  }
  async removeEntry(name) {
    this.files.delete(name);
    this.dirs.delete(name);
  }
}

function makeMockOpfsStorage() {
  const root = new MockOpfsDirHandle();
  return {
    root,
    async getDirectory() {
      return root;
    },
  };
}

function makeMockCaches() {
  const buckets = new Map();
  return {
    buckets,
    async open(name) {
      if (!buckets.has(name)) buckets.set(name, new Map());
      const map = buckets.get(name);
      return {
        async match(key) {
          return map.get(key) || undefined;
        },
        async put(key, resp) {
          map.set(key, resp);
        },
      };
    },
  };
}

test('model_store: OPFS miss -> network write -> OPFS warm hit (0 network calls)', async () => {
  const opfs = makeMockOpfsStorage();
  const payload = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
  let fetchCount = 0;
  const fetchImpl = async () => {
    fetchCount += 1;
    return {
      ok: true,
      status: 200,
      async arrayBuffer() {
        return payload.buffer.slice(0);
      },
    };
  };

  // Cold miss -> network fetch + write into OPFS
  const cold = await fetchModelArtifact('./models/iter27_s2_6k/webgpu/encoder.onnx', {
    modelKey: 'iter27_s2_6k',
    versionTag: 'sha_abc123',
    fetchImpl,
    storageImpl: opfs,
    cachesImpl: null,
  });
  assert.equal(cold.source, 'network');
  assert.equal(cold.cachedIn, 'opfs');
  assert.equal(fetchCount, 1);
  assert.deepEqual(cold.bytes, payload);

  // Warm hit -> reads from OPFS with 0 network requests
  const warm = await fetchModelArtifact('./models/iter27_s2_6k/webgpu/encoder.onnx', {
    modelKey: 'iter27_s2_6k',
    versionTag: 'sha_abc123',
    fetchImpl,
    storageImpl: opfs,
    cachesImpl: null,
  });
  assert.equal(warm.source, 'opfs');
  assert.equal(fetchCount, 1, 'Warm OPFS hit must make 0 network calls');
  assert.deepEqual(warm.bytes, payload);
});

test('model_store: Cache-API fallback when OPFS is unavailable', async () => {
  const mockCaches = makeMockCaches();
  const payload = new Uint8Array([10, 20, 30, 40]);
  let fetchCount = 0;
  const fetchImpl = async () => {
    fetchCount += 1;
    return {
      ok: true,
      status: 200,
      async arrayBuffer() {
        return payload.buffer.slice(0);
      },
    };
  };

  // OPFS throws (e.g. private browsing) -> falls back to Cache API
  const brokenOpfs = {
    async getDirectory() {
      throw new Error('SecurityError: OPFS disabled');
    },
  };

  const cold = await fetchModelArtifact('./models/v3/decoder.onnx', {
    modelKey: 'v3_web_140m',
    versionTag: 'v3_001',
    fetchImpl,
    storageImpl: brokenOpfs,
    cachesImpl: mockCaches,
  });
  assert.equal(cold.source, 'network');
  assert.equal(cold.cachedIn, 'cache');
  assert.equal(fetchCount, 1);

  const warm = await fetchModelArtifact('./models/v3/decoder.onnx', {
    modelKey: 'v3_web_140m',
    versionTag: 'v3_001',
    fetchImpl,
    storageImpl: brokenOpfs,
    cachesImpl: mockCaches,
  });
  assert.equal(warm.source, 'cache');
  assert.equal(fetchCount, 1, 'Warm Cache-API hit must make 0 network calls');
  assert.deepEqual(warm.bytes, payload);
});

test('model_store: graceful no-op fallback when both OPFS and Cache API fail', async () => {
  const payload = new Uint8Array([99, 98, 97]);
  const fetchImpl = async () => ({
    ok: true,
    status: 200,
    async arrayBuffer() {
      return payload.buffer.slice(0);
    },
  });

  const bytes = await fetchModelBytes('./models/v3/manifest.json', {
    modelKey: 'v3_web_140m',
    versionTag: 'v3_001',
    fetchImpl,
    storageImpl: null,
    cachesImpl: null,
  });
  assert.deepEqual(bytes, payload);
});

test('model_store: LRU / stale-version quota pruner evicts old version when exceeding maxBytes', async () => {
  const opfs = makeMockOpfsStorage();
  const makeFetch = (byteLen, fillVal) => async () => {
    const arr = new Uint8Array(byteLen).fill(fillVal);
    return {
      ok: true,
      status: 200,
      async arrayBuffer() {
        return arr.buffer.slice(0);
      },
    };
  };

  // Write old version (1000 bytes)
  await fetchModelArtifact('./models/iter26/encoder.onnx', {
    modelKey: 'iter26',
    versionTag: 'old_v1',
    maxBytes: 1500,
    fetchImpl: makeFetch(1000, 1),
    storageImpl: opfs,
    cachesImpl: null,
  });

  // Write new version (1000 bytes) with maxBytes=1500 -> triggers eviction of old_v1
  await fetchModelArtifact('./models/iter27/encoder.onnx', {
    modelKey: 'iter27',
    versionTag: 'new_v2',
    maxBytes: 1500,
    fetchImpl: makeFetch(1000, 2),
    storageImpl: opfs,
    cachesImpl: null,
  });

  const pruneRes = await pruneModelStore({
    storageImpl: opfs,
    maxBytes: 1500,
    keepModelKey: 'iter27',
    keepVersionTag: 'new_v2',
  });
  assert.ok(pruneRes.totalBytes <= 1500, `Expected <= 1500 bytes after prune, got ${pruneRes.totalBytes}`);

  // Confirm new_v2 still hits OPFS while old_v1 was evicted (misses back to network)
  let oldMisses = 0;
  const oldCheck = await fetchModelArtifact('./models/iter26/encoder.onnx', {
    modelKey: 'iter26',
    versionTag: 'old_v1',
    maxBytes: 5000,
    fetchImpl: async () => {
      oldMisses += 1;
      const arr = new Uint8Array(1000).fill(1);
      return { ok: true, status: 200, async arrayBuffer() { return arr.buffer.slice(0); } };
    },
    storageImpl: opfs,
    cachesImpl: null,
  });
  assert.equal(oldMisses, 1, 'Evicted stale version must miss OPFS');
  assert.equal(oldCheck.source, 'network');
});

test('model_store: Safari/iOS OPFS-present-but-unwritable still hits Cache API on OPFS miss', async () => {
  const mockCaches = makeMockCaches();
  const payload = new Uint8Array([7, 8, 9, 10, 11]);
  let fetchCount = 0;
  const fetchImpl = async () => {
    fetchCount += 1;
    return {
      ok: true,
      status: 200,
      async arrayBuffer() {
        return payload.buffer.slice(0);
      },
    };
  };

  // OPFS getDirectory() succeeds (cacheRoot != null), reads miss, writes throw
  const readOnlyOpfsRoot = {
    async getDirectoryHandle() {
      return readOnlyOpfsRoot;
    },
    async getFileHandle(_name, { create = false } = {}) {
      if (!create) throw new Error('NotFoundError');
      return {
        async createWritable() {
          throw new Error('NotAllowedError: Safari OPFS createWritable unavailable');
        },
      };
    },
  };
  const readOnlyOpfs = { async getDirectory() { return readOnlyOpfsRoot; } };

  const cold = await fetchModelArtifact('./models/ios/encoder.onnx', {
    modelKey: 'ios_model',
    versionTag: 'v1',
    fetchImpl,
    storageImpl: readOnlyOpfs,
    cachesImpl: mockCaches,
  });
  assert.equal(cold.source, 'network');
  assert.equal(cold.cachedIn, 'cache');
  assert.equal(fetchCount, 1);

  const warm = await fetchModelArtifact('./models/ios/encoder.onnx', {
    modelKey: 'ios_model',
    versionTag: 'v1',
    fetchImpl,
    storageImpl: readOnlyOpfs,
    cachesImpl: mockCaches,
  });
  assert.equal(warm.source, 'cache', 'Must hit Cache API even when cacheRoot is non-null');
  assert.equal(fetchCount, 1, 'Warm Cache-API hit must make 0 network calls');
  assert.deepEqual(warm.bytes, payload);
});

test('model_store: supports createSyncAccessHandle() when createWritable is absent (Safari WebKit worker)', async () => {
  const files = new Map();
  class SyncFileHandle {
    constructor(name) { this.name = name; }
    async getFile() {
      const data = files.get(this.name);
      if (!data) throw new Error('NotFoundError');
      return {
        size: data.byteLength,
        async arrayBuffer() { return data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength); },
        async text() { return new TextDecoder().decode(data); },
      };
    }
    async createSyncAccessHandle() {
      const fileName = this.name;
      let buf = new Uint8Array(0);
      let closed = false;
      return {
        truncate(n) { buf = new Uint8Array(n); },
        write(chunk) { buf = new Uint8Array(chunk); return buf.byteLength; },
        flush() { files.set(fileName, buf); },
        close() { closed = true; if (!files.has(fileName)) files.set(fileName, buf); },
        get closed() { return closed; },
      };
    }
  }
  const dir = {
    async getDirectoryHandle() { return dir; },
    async getFileHandle(name, { create = false } = {}) {
      if (!files.has(name) && !create) throw new Error('NotFoundError');
      return new SyncFileHandle(name);
    },
    async removeEntry(name) { files.delete(name); },
  };
  const syncOpfs = { async getDirectory() { return dir; } };
  const payload = new Uint8Array([42, 43, 44, 45]);
  let fetches = 0;
  const fetchImpl = async () => {
    fetches += 1;
    return { ok: true, status: 200, async arrayBuffer() { return payload.buffer.slice(0); } };
  };

  const cold = await fetchModelArtifact('./models/sync/decoder.onnx', {
    modelKey: 'sync_m',
    versionTag: 'v1',
    fetchImpl,
    storageImpl: syncOpfs,
    cachesImpl: null,
  });
  assert.equal(cold.cachedIn, 'opfs');
  assert.equal(fetches, 1);

  const warm = await fetchModelArtifact('./models/sync/decoder.onnx', {
    modelKey: 'sync_m',
    versionTag: 'v1',
    fetchImpl,
    storageImpl: syncOpfs,
    cachesImpl: null,
  });
  assert.equal(warm.source, 'opfs');
  assert.equal(fetches, 1);
  assert.deepEqual(warm.bytes, payload);
});

test('model_store: calls writable.abort() on write error & evicts stale Cache-API entries', async () => {
  let aborted = false;
  const failingRoot = {
    async getDirectoryHandle() { return failingRoot; },
    async getFileHandle(_name, { create = false } = {}) {
      if (!create) throw new Error('NotFoundError');
      return {
        async createWritable() {
          return {
            async write() { throw new Error('QuotaExceededError'); },
            async close() {},
            async abort() { aborted = true; },
          };
        },
      };
    },
  };

  // Mock Cache API with keys() and delete() for eviction verification
  const map = new Map();
  const cachesWithEvict = {
    async open() {
      return {
        async match(k) { return map.get(typeof k === 'string' ? k : k.url) || undefined; },
        async put(k, resp) { map.set(typeof k === 'string' ? k : k.url, resp); },
        async keys() { return Array.from(map.keys()).map((url) => ({ url })); },
        async delete(k) { map.delete(typeof k === 'string' ? k : k.url); },
      };
    },
  };

  const makeFetch = (len, fill) => async () => {
    const arr = new Uint8Array(len).fill(fill);
    return { ok: true, status: 200, async arrayBuffer() { return arr.buffer.slice(0); } };
  };

  const r1 = await fetchModelArtifact('./models/old/a.onnx', {
    modelKey: 'old',
    versionTag: 'v1',
    maxBytes: 1200,
    fetchImpl: makeFetch(800, 1),
    storageImpl: { async getDirectory() { return failingRoot; } },
    cachesImpl: cachesWithEvict,
  });
  assert.equal(aborted, true, 'writable.abort() must be called when write() throws');
  assert.equal(r1.cachedIn, 'cache');
  assert.equal(map.size, 1);

  const r2 = await fetchModelArtifact('./models/new/b.onnx', {
    modelKey: 'new',
    versionTag: 'v2',
    maxBytes: 1200,
    fetchImpl: makeFetch(800, 2),
    storageImpl: null,
    cachesImpl: cachesWithEvict,
  });
  assert.equal(r2.cachedIn, 'cache');
  assert.equal(map.size, 1, 'Stale Cache-API entry must be evicted to stay within maxBytes');
  const onlyKey = Array.from(map.keys())[0];
  assert.ok(onlyKey.includes('/new/v2/new_b.onnx'), `Expected only new entry to remain, got ${onlyKey}`);
});

test('model_store: Round-2 fixes — subpath isolation, partial-write invalidation, deleteModelArtifact', async () => {
  assert.equal(
    deriveFileNameFromUrl('./models/iter27_s2_6k/webgpu/uni_omr_v2_encoder.onnx'),
    'webgpu_uni_omr_v2_encoder.onnx',
  );
  assert.equal(
    deriveFileNameFromUrl('./models/iter27_s2_6k/cpu/uni_omr_v2_encoder.onnx'),
    'cpu_uni_omr_v2_encoder.onnx',
  );
  assert.notEqual(
    deriveFileNameFromUrl('./models/m/webgpu/uni_omr_v2_encoder.onnx'),
    deriveFileNameFromUrl('./models/m/cpu/uni_omr_v2_encoder.onnx'),
  );

  const opfs = makeMockOpfsStorage();
  const wgBytes = new Uint8Array([1, 2, 3, 4]);
  const cpuBytes = new Uint8Array([9, 8, 7, 6, 5]);
  const makeFetch = (arr) => async () => ({
    ok: true,
    status: 200,
    async arrayBuffer() { return arr.buffer.slice(0); },
  });

  await fetchModelArtifact('./models/m/webgpu/uni_omr_v2_encoder.onnx', {
    modelKey: 'm',
    versionTag: 'v1',
    fetchImpl: makeFetch(wgBytes),
    storageImpl: opfs,
    cachesImpl: null,
  });
  await fetchModelArtifact('./models/m/cpu/uni_omr_v2_encoder.onnx', {
    modelKey: 'm',
    versionTag: 'v1',
    fetchImpl: makeFetch(cpuBytes),
    storageImpl: opfs,
    cachesImpl: null,
  });

  const wgHit = await fetchModelArtifact('./models/m/webgpu/uni_omr_v2_encoder.onnx', {
    modelKey: 'm',
    versionTag: 'v1',
    fetchImpl: () => { throw new Error('should not fetch'); },
    storageImpl: opfs,
    cachesImpl: null,
  });
  const cpuHit = await fetchModelArtifact('./models/m/cpu/uni_omr_v2_encoder.onnx', {
    modelKey: 'm',
    versionTag: 'v1',
    fetchImpl: () => { throw new Error('should not fetch'); },
    storageImpl: opfs,
    cachesImpl: null,
  });
  assert.deepEqual(wgHit.bytes, wgBytes);
  assert.deepEqual(cpuHit.bytes, cpuBytes);

  // Corrupt cached OPFS file length (simulate partial write) -> treated as miss & refetched
  const cacheDir = opfs.root.dirs.get('uniomr-cache');
  const mDir = cacheDir.dirs.get('m');
  const vDir = mDir.dirs.get('v1');
  vDir.files.set('webgpu_uni_omr_v2_encoder.onnx', new Uint8Array([1, 2])); // truncated!
  let refetched = 0;
  const repaired = await fetchModelArtifact('./models/m/webgpu/uni_omr_v2_encoder.onnx', {
    modelKey: 'm',
    versionTag: 'v1',
    fetchImpl: async () => {
      refetched += 1;
      return { ok: true, status: 200, async arrayBuffer() { return wgBytes.buffer.slice(0); } };
    },
    storageImpl: opfs,
    cachesImpl: null,
  });
  assert.equal(refetched, 1, 'Truncated OPFS entry must be invalidated and refetched');
  assert.equal(repaired.source, 'network');
  assert.deepEqual(repaired.bytes, wgBytes);

  // deleteModelArtifact removes entry cleanly
  await deleteModelArtifact('./models/m/cpu/uni_omr_v2_encoder.onnx', {
    modelKey: 'm',
    versionTag: 'v1',
    storageImpl: opfs,
    cachesImpl: null,
  });
  let cpuRefetched = 0;
  await fetchModelArtifact('./models/m/cpu/uni_omr_v2_encoder.onnx', {
    modelKey: 'm',
    versionTag: 'v1',
    fetchImpl: async () => {
      cpuRefetched += 1;
      return { ok: true, status: 200, async arrayBuffer() { return cpuBytes.buffer.slice(0); } };
    },
    storageImpl: opfs,
    cachesImpl: null,
  });
  assert.equal(cpuRefetched, 1, 'Deleted entry must miss OPFS');
});

test('model_store: Task 3 fetchModelExternalDataHandle streams chunks into OPFS without arrayBuffer() spike & DEFAULT_MAX_CACHE_API_ENTRIES=64', async () => {
  assert.equal(DEFAULT_MAX_CACHE_API_ENTRIES, 64);

  const opfs = makeMockOpfsStorage();
  // Upgrade MockOpfsFileHandle createWritable in this test to accumulate multiple chunks
  const chunk1 = new Uint8Array([1, 2, 3, 4]);
  const chunk2 = new Uint8Array([5, 6, 7, 8, 9]);
  const expected = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9]);

  let arrayBufferCalled = 0;
  let fetchCount = 0;
  const fetchImpl = async () => {
    fetchCount += 1;
    let idx = 0;
    const chunks = [chunk1, chunk2];
    return {
      ok: true,
      status: 200,
      headers: new Map([['content-length', String(expected.byteLength)]]),
      body: {
        getReader() {
          return {
            async read() {
              if (idx < chunks.length) {
                return { done: false, value: chunks[idx++] };
              }
              return { done: true, value: undefined };
            },
            releaseLock() {},
          };
        },
      },
      async arrayBuffer() {
        arrayBufferCalled += 1;
        return expected.buffer.slice(0);
      },
    };
  };

  // Override MockOpfsFileHandle.prototype.createWritable to append chunks
  const origCW = MockOpfsFileHandle.prototype.createWritable;
  MockOpfsFileHandle.prototype.createWritable = async function () {
    const parts = [];
    return {
      write: async (chunk) => {
        parts.push(chunk instanceof Uint8Array ? new Uint8Array(chunk) : new TextEncoder().encode(String(chunk)));
      },
      close: async () => {
        const total = parts.reduce((s, p) => s + p.byteLength, 0);
        const out = new Uint8Array(total);
        let off = 0;
        for (const p of parts) {
          out.set(p, off);
          off += p.byteLength;
        }
        this._store.set(this.name, out);
      },
      abort: async () => {},
    };
  };

  try {
    const cold = await fetchModelExternalDataHandle('./models/v3/npu/enc_weights.bin', {
      modelKey: 'v3_140m',
      versionTag: 'v3',
      fetchImpl,
      storageImpl: opfs,
      cachesImpl: null,
    });
    assert.equal(cold.source, 'network');
    assert.equal(cold.cachedIn, 'opfs');
    assert.equal(arrayBufferCalled, 0, 'Cold OPFS stream must not call resp.arrayBuffer()');
    const coldBytes = new Uint8Array(await cold.handle.arrayBuffer());
    assert.deepEqual(coldBytes, expected);

    // Warm OPFS hit returns File/Blob handle directly with 0 network calls
    const warm = await fetchModelExternalDataHandle('./models/v3/npu/enc_weights.bin', {
      modelKey: 'v3_140m',
      versionTag: 'v3',
      fetchImpl,
      storageImpl: opfs,
      cachesImpl: null,
    });
    assert.equal(warm.source, 'opfs');
    assert.equal(fetchCount, 1);
    const warmBytes = new Uint8Array(await warm.handle.arrayBuffer());
    assert.deepEqual(warmBytes, expected);
  } finally {
    MockOpfsFileHandle.prototype.createWritable = origCW;
  }
});
