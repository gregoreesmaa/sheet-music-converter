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
export declare const OPFS_ROOT_DIR = "uniomr-cache";
export declare const CACHE_API_NAME = "uniomr-model-store-v1";
export declare const INDEX_FILENAME = "_index.json";
export declare const DEFAULT_MAX_STORE_BYTES: number;
export declare const DEFAULT_MAX_CACHE_API_ENTRIES = 64;
export type ArtifactSource = 'opfs' | 'cache' | 'network';
export type ArtifactCacheLocation = 'opfs' | 'cache' | null;
export interface OpfsWritableStreamLike {
    write(data: Uint8Array | ArrayBuffer | string): Promise<void>;
    close(): Promise<void>;
    abort?(reason?: unknown): Promise<void>;
}
export interface OpfsSyncAccessHandleLike {
    truncate(newSize: number): void;
    write(buffer: ArrayBufferView | ArrayBuffer, options?: {
        at?: number;
    }): number;
    flush?(): void;
    close(): void;
}
export interface OpfsFileHandleLike {
    getFile(): Promise<File>;
    createWritable?(options?: {
        keepExistingData?: boolean;
    }): Promise<OpfsWritableStreamLike>;
    createSyncAccessHandle?(): Promise<OpfsSyncAccessHandleLike>;
}
export interface OpfsDirectoryHandleLike {
    getDirectoryHandle(name: string, options?: {
        create?: boolean;
    }): Promise<OpfsDirectoryHandleLike>;
    getFileHandle(name: string, options?: {
        create?: boolean;
    }): Promise<OpfsFileHandleLike>;
    removeEntry(name: string, options?: {
        recursive?: boolean;
    }): Promise<void>;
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
export declare function deriveFileNameFromUrl(url: string): string;
/**
 * Prune least-recently-used / stale entries from OPFS so total cached bytes
 * stay `<= maxBytes` (default 1.5 GiB).
 */
export declare function pruneModelStore({ storageImpl, maxBytes, keepModelKey, keepVersionTag, }?: PruneModelStoreOptions): Promise<PruneModelStoreResult>;
/**
 * Fetch a model artifact with 3-tier persistence: OPFS -> Cache API -> network.
 */
export declare function fetchModelArtifact(url: string, { modelKey, versionTag, fileName, maxBytes, fetchImpl, storageImpl, cachesImpl, }?: FetchModelArtifactOptions): Promise<FetchModelArtifactResult>;
/**
 * Delete a cached model artifact from both OPFS and Cache API (e.g. if
 * `InferenceSession.create(cachedBytes)` rejects a corrupt cached entry).
 */
export declare function deleteModelArtifact(url: string, { modelKey, versionTag, fileName, pairedExternalData, storageImpl, cachesImpl, }?: DeleteModelArtifactOptions): Promise<void>;
/**
 * Fetch an external weight shard (`.bin` / `.onnx.data`) as a zero-copy OPFS
 * `File` (or Cache-API `Blob`) handle, streaming `resp.body.getReader()`
 * chunk-by-chunk directly to OPFS on cold miss (`0 MB` ArrayBuffer spike).
 */
export declare function fetchModelExternalDataHandle(url: string, { modelKey, versionTag, fileName, maxBytes, fetchImpl, storageImpl, cachesImpl, }?: FetchModelArtifactOptions): Promise<FetchModelExternalDataResult>;
/**
 * Convenience wrapper returning raw `Uint8Array` bytes for ORT `InferenceSession.create(bytes, opts)`.
 */
export declare function fetchModelBytes(url: string, opts?: FetchModelArtifactOptions): Promise<Uint8Array>;
