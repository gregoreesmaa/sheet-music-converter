import test from 'node:test';
import assert from 'node:assert/strict';
import {
  fetchModelArtifact,
  fetchModelBytes,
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
