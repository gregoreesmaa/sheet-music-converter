import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';

/**
 * Comprehensive unit tests for `web/app.js`.
 *
 * `app.js` has zero exports and executes side-effectful browser initialization
 * on import (DOM queries, event listeners, telemetry wrappers, Service Worker
 * registration, and Worker creation). Each test isolates module state via
 * `vi.resetModules()` and boots `app.js` against a fresh in-memory DOM and
 * Browser API harness populated with every element ID from `web/index.html`.
 */

// ---------------------------------------------------------------------------
// Mock types for lazy `./vendor/pdfjs/pdf.min.mjs` dynamic imports
// ---------------------------------------------------------------------------

interface MockPdfPage {
  rotate?: number;
  getViewport: (opts: { scale: number; rotation?: number }) => { width: number; height: number };
  render: (opts: { canvasContext: unknown; viewport: unknown }) => { promise: Promise<void> };
  cleanup?: () => void;
}

interface MockPdfDocument {
  numPages: number;
  getPage: (pageNum: number) => Promise<MockPdfPage>;
  destroy?: () => void;
}

interface MockPdfJsController {
  shouldFailImport: boolean;
  getDocumentImpl: (opts: unknown) => { promise: Promise<MockPdfDocument> };
  lastWorkerSrc: string;
}

declare global {
  // eslint-disable-next-line no-var
  var __smcPdfJsMock: MockPdfJsController | undefined;
}

// ---------------------------------------------------------------------------
// In-memory DOM & Browser API Harness
// ---------------------------------------------------------------------------

type EventListenerFn = (ev: any) => unknown;

class MockClassList {
  private readonly classes = new Set<string>();

  constructor(initial: string[] = []) {
    for (const c of initial) {
      if (c) this.classes.add(c);
    }
  }

  add(...tokens: string[]): void {
    for (const t of tokens) {
      if (t) this.classes.add(t);
    }
  }

  remove(...tokens: string[]): void {
    for (const t of tokens) {
      this.classes.delete(t);
    }
  }

  toggle(token: string, force?: boolean): boolean {
    if (force === true) {
      this.classes.add(token);
      return true;
    }
    if (force === false) {
      this.classes.delete(token);
      return false;
    }
    if (this.classes.has(token)) {
      this.classes.delete(token);
      return false;
    }
    this.classes.add(token);
    return true;
  }

  contains(token: string): boolean {
    return this.classes.has(token);
  }

  setFromString(value: string): void {
    this.classes.clear();
    for (const part of String(value || '').split(/\s+/)) {
      if (part) this.classes.add(part);
    }
  }

  toString(): string {
    return Array.from(this.classes).join(' ');
  }
}

class MockElement {
  id = '';
  tagName: string;
  classList: MockClassList;
  textContent = '';
  value = '';
  checked = false;
  disabled = false;
  open = false;
  hidden = false;
  type = '';
  title = '';
  maxLength = 0;
  src = '';
  href = '';
  download = '';
  files: unknown[] | null = null;
  dataset: Record<string, string> = {};
  style: Record<string, string> = {};
  attributes = new Map<string, string>();
  children: MockElement[] = [];
  parentNode: MockElement | null = null;
  clickCount = 0;
  selected = false;

  private _innerHTML = '';
  private readonly listeners = new Map<string, EventListenerFn[]>();

  constructor(tagName = 'div', id = '', initialClasses: string[] = []) {
    this.tagName = tagName.toUpperCase();
    this.id = id;
    this.classList = new MockClassList(initialClasses);
  }

  get className(): string {
    return this.classList.toString();
  }

  set className(val: string) {
    this.classList.setFromString(val);
  }

  get innerHTML(): string {
    return this._innerHTML;
  }

  set innerHTML(val: string) {
    this._innerHTML = String(val ?? '');
    if (this._innerHTML === '') {
      this.children = [];
    }
  }

  setAttribute(name: string, value: string): void {
    this.attributes.set(name, String(value));
  }

  getAttribute(name: string): string | null {
    return this.attributes.get(name) ?? null;
  }

  appendChild<T extends MockElement>(child: T): T {
    child.parentNode = this;
    this.children.push(child);
    return child;
  }

  remove(): void {
    if (!this.parentNode) return;
    const idx = this.parentNode.children.indexOf(this);
    if (idx >= 0) this.parentNode.children.splice(idx, 1);
    this.parentNode = null;
  }

  addEventListener(type: string, fn: EventListenerFn): void {
    const list = this.listeners.get(type) ?? [];
    list.push(fn);
    this.listeners.set(type, list);
  }

  removeEventListener(type: string, fn: EventListenerFn): void {
    const list = this.listeners.get(type);
    if (!list) return;
    const idx = list.indexOf(fn);
    if (idx >= 0) list.splice(idx, 1);
  }

  dispatchEvent(ev: Record<string, any>): boolean {
    const eventObj = {
      type: ev.type,
      target: ev.target ?? this,
      currentTarget: this,
      preventDefault: ev.preventDefault ?? vi.fn(),
      stopPropagation: ev.stopPropagation ?? vi.fn(),
      ...ev,
    };
    const list = this.listeners.get(ev.type) ?? [];
    for (const fn of [...list]) {
      fn(eventObj);
    }
    return true;
  }

  click(): void {
    this.clickCount += 1;
    this.dispatchEvent({ type: 'click', target: this });
  }

  select(): void {
    this.selected = true;
  }

  querySelectorAll(selector: string): MockElement[] {
    const out: MockElement[] = [];
    const cls = selector.startsWith('.') ? selector.slice(1) : null;
    const walk = (node: MockElement): void => {
      for (const child of node.children) {
        if (cls ? child.classList.contains(cls) : child.tagName.toLowerCase() === selector.toLowerCase()) {
          out.push(child);
        }
        walk(child);
      }
    };
    walk(this);
    return out;
  }

  querySelector(selector: string): MockElement | null {
    return this.querySelectorAll(selector)[0] ?? null;
  }
}

type PixelProvider = (w: number, h: number) => Uint8ClampedArray;

class MockCanvasElement extends MockElement {
  width = 0;
  height = 0;
  pixelProvider: PixelProvider | null = null;
  lastPutImageData: { data: Uint8ClampedArray; width: number; height: number } | null = null;

  readonly ctx: {
    fillStyle: string;
    imageSmoothingEnabled: boolean;
    imageSmoothingQuality: string;
    fillRect: ReturnType<typeof vi.fn>;
    save: ReturnType<typeof vi.fn>;
    translate: ReturnType<typeof vi.fn>;
    rotate: ReturnType<typeof vi.fn>;
    drawImage: ReturnType<typeof vi.fn>;
    restore: ReturnType<typeof vi.fn>;
    getImageData: ReturnType<typeof vi.fn>;
    putImageData: ReturnType<typeof vi.fn>;
  };

  constructor(id = '') {
    super('canvas', id);
    this.ctx = {
      fillStyle: '#000000',
      imageSmoothingEnabled: false,
      imageSmoothingQuality: 'low',
      fillRect: vi.fn(),
      save: vi.fn(),
      translate: vi.fn(),
      rotate: vi.fn(),
      drawImage: vi.fn((src: unknown) => {
        if (src instanceof MockCanvasElement && src.pixelProvider) {
          this.pixelProvider = src.pixelProvider;
        }
      }),
      restore: vi.fn(),
      getImageData: vi.fn((_x: number, _y: number, w: number, h: number) => {
        if (this.pixelProvider) {
          return { data: this.pixelProvider(w, h), width: w, height: h };
        }
        const data = new Uint8ClampedArray(w * h * 4);
        data.fill(255);
        return { data, width: w, height: h };
      }),
      putImageData: vi.fn((imgData: { data: Uint8ClampedArray; width: number; height: number }) => {
        this.lastPutImageData = imgData;
      }),
    };
  }

  getContext(_type: string, _opts?: unknown) {
    return this.ctx;
  }

  toDataURL(_mime?: string, _quality?: number): string {
    return `data:image/jpeg;base64,CANVAS_${this.width}x${this.height}`;
  }
}

class MockWorker {
  readonly url: string;
  readonly options: unknown;
  onmessage: ((ev: { data: any }) => void) | null = null;
  onerror: ((ev: any) => void) | null = null;
  postedMessages: Array<{ msg: any; transfer?: unknown[] }> = [];
  terminated = false;

  constructor(url: string, options?: unknown) {
    this.url = url;
    this.options = options;
    activeHarness?.workers.push(this);
  }

  postMessage(msg: any, transfer?: unknown[]): void {
    this.postedMessages.push({ msg, transfer });
  }

  terminate(): void {
    this.terminated = true;
  }

  emitMessage(data: any): void {
    this.onmessage?.({ data });
  }

  emitError(err: string | { message?: string }): void {
    this.onerror?.(typeof err === 'string' ? { message: err } : err);
  }
}

class MockImageData {
  data: Uint8ClampedArray;
  width: number;
  height: number;

  constructor(dataOrWidth: Uint8ClampedArray | number, widthOrHeight: number, maybeHeight?: number) {
    if (dataOrWidth instanceof Uint8ClampedArray) {
      this.data = dataOrWidth;
      this.width = widthOrHeight;
      this.height = maybeHeight ?? Math.floor(dataOrWidth.length / (4 * widthOrHeight));
    } else {
      this.width = dataOrWidth;
      this.height = widthOrHeight;
      this.data = new Uint8ClampedArray(this.width * this.height * 4);
    }
  }
}

interface HarnessOptions {
  search?: string;
  pathname?: string;
  href?: string;
  isSecureContext?: boolean;
  crossOriginIsolated?: boolean;
  hasWebGPU?: boolean;
  hasServiceWorker?: boolean;
  serviceWorkerReject?: Error | null;
  hasSendBeacon?: boolean;
  fetchReject?: boolean;
  localStorageInitial?: Record<string, string>;
  localStorageThrows?: boolean;
  clipboardReject?: boolean;
  imageNaturalWidth?: number;
  imageNaturalHeight?: number;
  imageFailNames?: string[];
  fileReaderFailNames?: string[];
  nonStringReaderNames?: string[];
  omitDomIds?: string[];
}

interface DomMap {
  [id: string]: MockElement;
}

interface AppHarness {
  els: DomMap;
  progressTrack: MockElement;
  body: MockElement;
  createdAnchors: MockElement[];
  createdCanvases: MockCanvasElement[];
  createdObjectUrls: string[];
  revokedObjectUrls: string[];
  workers: MockWorker[];
  sendBeaconCalls: Array<{ url: string; data: unknown }>;
  fetchCalls: Array<{ url: string; init: any }>;
  swRegisterMock: ReturnType<typeof vi.fn>;
  clipboardWriteMock: ReturnType<typeof vi.fn>;
  execCommandMock: ReturnType<typeof vi.fn>;
  historyReplaceStateMock: ReturnType<typeof vi.fn>;
  localStorageData: Map<string, string>;
  locationObj: { href: string; search: string; pathname: string };
  windowListeners: Map<string, EventListenerFn[]>;
  dispatchWindowEvent: (type: string, ev?: Record<string, any>) => void;
  latestWorker: () => MockWorker;
  bootReady: (overrides?: Partial<{
    backend: string;
    precision: string;
    target: string;
    numThreads: number;
    useMtp: boolean;
    mtpK: number;
    maxDim: number;
    staticHw: [number, number] | null;
    maxTokens: number;
    modelRoot: string;
  }>) => void;
  getResult: () => any;
}

let activeHarness: AppHarness | null = null;

function createDomElements(): { els: DomMap; progressTrack: MockElement; body: MockElement } {
  const els: DomMap = {};
  const add = (id: string, tag = 'div', classes: string[] = []): MockElement => {
    const el = new MockElement(tag, id, classes);
    els[id] = el;
    return el;
  };

  add('badge-backend', 'span', ['badge', 'badge-muted']).textContent = 'ORT: Loading…';
  add('badge-wasm', 'span', ['badge', 'badge-muted']).textContent = 'mscz-rs WASM: Loading…';
  add('badge-models', 'span', ['badge', 'badge-muted']).textContent = 'Models: Checking…';

  const modelPicker = add('model-picker', 'select');
  modelPicker.value = 'iter38_16k';
  const precisionPicker = add('precision-picker', 'select');
  precisionPicker.value = 'auto';

  add('alert-banner', 'div', ['alert-banner', 'hidden']);
  add('mode-single-btn', 'button', ['mode-btn', 'active']).setAttribute('aria-selected', 'true');
  add('mode-combine-btn', 'button', ['mode-btn']).setAttribute('aria-selected', 'false');
  add('single-mode-panel', 'div');
  add('combine-mode-panel', 'div', ['combine-panel', 'hidden']);
  add('parts-drop-zone', 'div', ['drop-zone', 'parts-drop-zone']);
  add('parts-list', 'div', ['parts-list']);
  add('single-file-label', 'label', ['btn', 'btn-secondary']);
  add('single-camera-label', 'label', ['btn', 'btn-secondary']);
  add('parts-add-label', 'label', ['btn', 'btn-secondary', 'hidden']);
  add('parts-file-input', 'input');

  add('btn-rotate-ccw', 'button');
  add('btn-rotate-cw', 'button');

  const chkAutoRotate = add('chk-auto-rotate', 'input');
  chkAutoRotate.checked = false;
  const chkDewarp = add('chk-dewarp', 'input');
  chkDewarp.checked = false;
  const chkBrowserOcr = add('chk-browser-ocr', 'input');
  chkBrowserOcr.checked = true;
  const chkTwoGear = add('chk-two-gear', 'input');
  chkTwoGear.checked = false;
  const chkBarRepair = add('chk-bar-repair', 'input');
  chkBarRepair.checked = true;

  add('rotation-pill', 'span', ['meta-pill']).textContent = '0°';
  add('drop-zone', 'div', ['drop-zone']);
  add('drop-placeholder', 'div', ['drop-placeholder']);
  add('preview-img', 'img', ['preview-img', 'hidden']);
  add('pdf-thumbs', 'div', ['pdf-thumbs', 'hidden']);
  add('img-meta', 'span', ['meta-pill', 'hidden']);
  add('file-input', 'input');
  add('camera-input', 'input');
  add('score-title', 'input');

  const btnConvert = add('btn-convert', 'button', ['btn', 'btn-primary']);
  btnConvert.disabled = true;
  btnConvert.textContent = 'Convert to MuseScore';

  add('btn-cancel', 'button', ['btn', 'btn-danger', 'hidden']);
  add('status-pill', 'span', ['meta-pill']).textContent = 'Idle';
  add('status-text', 'p', ['status-text']).textContent = 'Upload a sheet music image or PDF to begin.';
  add('progress-fill', 'div', ['progress-fill']);

  const progressTrack = new MockElement('div', '', ['progress-track']);
  progressTrack.setAttribute('aria-valuenow', '0');

  add('stat-tokens', 'strong').textContent = '0';
  add('stat-systems', 'strong').textContent = '0';
  add('stat-speed', 'strong').textContent = '—';
  add('stat-elapsed', 'strong').textContent = '0.0 s';
  add('stat-ocr', 'strong').textContent = '—';
  add('stat-two-gear', 'strong').textContent = '—';
  add('stat-bar-repair', 'strong').textContent = '—';

  const btnDownloadMscz = add('btn-download-mscz', 'button');
  btnDownloadMscz.disabled = true;
  const btnDownloadXml = add('btn-download-xml', 'button');
  btnDownloadXml.disabled = true;
  const btnDownloadOcrJson = add('btn-download-ocr-json', 'button', ['btn', 'btn-download', 'btn-secondary', 'hidden']);
  btnDownloadOcrJson.disabled = true;

  add('mscz-size', 'span').textContent = 'Native MuseScore 4 archive';
  add('xml-size', 'span').textContent = 'MusicXML 3.1 partwise';
  add('ocr-json-size', 'span').textContent = '0 OCR regions';

  add('confidence-details', 'details', ['bekern-panel', 'confidence-panel', 'hidden']);
  add('confidence-pill', 'span', ['conf-pill', 'conf-clean']).textContent = '0 flagged';
  add('confidence-list', 'div', ['confidence-body']);

  add('bekern-details', 'details', ['bekern-panel']);
  add('bekern-summary-meta', 'span').textContent = '0 tokens';
  add('bekern-text', 'textarea');
  add('btn-recompile', 'button');
  add('btn-copy-bekern', 'button');
  add('btn-sample-bekern', 'button');

  const workCanvas = new MockCanvasElement('work-canvas');
  workCanvas.hidden = true;
  els['work-canvas'] = workCanvas;

  const body = new MockElement('body');
  return { els, progressTrack, body };
}

async function flushMicrotasks(rounds = 8): Promise<void> {
  for (let i = 0; i < rounds; i++) {
    await Promise.resolve();
  }
}

async function waitUntil(predicate: () => boolean, timeoutMs = 2000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (!predicate()) {
    if (Date.now() > deadline) {
      throw new Error('waitUntil timed out');
    }
    await new Promise((r) => setTimeout(r, 5));
  }
}

function makeFakeFile(
  name: string,
  type = 'image/png',
  content: string | Uint8Array = 'FAKE_FILE_BYTES',
): File {
  const bytes = typeof content === 'string' ? new TextEncoder().encode(content) : content;
  return {
    name,
    type,
    size: bytes.byteLength,
    async arrayBuffer() {
      return bytes.slice().buffer;
    },
    async text() {
      return new TextDecoder().decode(bytes);
    },
  } as unknown as File;
}

function makeSyntheticVerticalStaffPixels(w: number, h: number): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(w * h * 4);
  rgba.fill(255);
  // 4 vertical 5-line staves (sideways scan)
  for (let s = 0; s < 4; s++) {
    const xBase = Math.floor(w * 0.12) + s * Math.max(18, Math.floor(w * 0.2));
    for (let line = 0; line < 5; line++) {
      const x = xBase + line * 4;
      if (x >= w - 10) continue;
      for (let y = Math.floor(h * 0.08); y < Math.floor(h * 0.92); y++) {
        const idx = (y * w + x) * 4;
        rgba[idx] = 15;
        rgba[idx + 1] = 15;
        rgba[idx + 2] = 15;
        rgba[idx + 3] = 255;
      }
    }
  }
  return rgba;
}

function makeSyntheticCurvedHorizontalStaffPixels(w: number, h: number): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(w * h * 4);
  rgba.fill(252);
  // Draw multiple curved horizontal 5-line staves so dewarpCanvasVerticalStaff detects curvature
  const sp = 8;
  const numStaves = 5;
  for (let s = 0; s < numStaves; s++) {
    const yBase = 60 + s * 90;
    for (let line = 0; line < 5; line++) {
      for (let x = 20; x < w - 20; x++) {
        const norm = (x - w / 2) / (w / 2);
        const yCurve = Math.round(yBase + line * sp + 12 * Math.sin(norm * Math.PI * 0.5));
        if (yCurve >= 2 && yCurve < h - 2) {
          const idx = (yCurve * w + x) * 4;
          rgba[idx] = 20;
          rgba[idx + 1] = 20;
          rgba[idx + 2] = 20;
          rgba[idx + 3] = 255;
        }
      }
    }
  }
  return rgba;
}

async function bootApp(opts: HarnessOptions = {}): Promise<AppHarness> {
  vi.resetModules();

  const { els, progressTrack, body } = createDomElements();
  const createdAnchors: MockElement[] = [];
  const createdCanvases: MockCanvasElement[] = [];
  const createdObjectUrls: string[] = [];
  const revokedObjectUrls: string[] = [];
  const workers: MockWorker[] = [];
  const sendBeaconCalls: Array<{ url: string; data: unknown }> = [];
  const fetchCalls: Array<{ url: string; init: any }> = [];
  const localStorageData = new Map<string, string>(Object.entries(opts.localStorageInitial ?? {}));
  const windowListeners = new Map<string, EventListenerFn[]>();

  const locationObj = {
    href: opts.href ?? `https://localhost:8443${opts.pathname ?? '/'}${opts.search ?? ''}`,
    search: opts.search ?? '',
    pathname: opts.pathname ?? '/',
  };

  const historyReplaceStateMock = vi.fn((_s: unknown, _t: string, url: string) => {
    const qIdx = url.indexOf('?');
    locationObj.search = qIdx >= 0 ? url.slice(qIdx) : '';
    locationObj.pathname = qIdx >= 0 ? url.slice(0, qIdx) : url;
  });

  const swRegisterMock = vi.fn(() =>
    opts.serviceWorkerReject ? Promise.reject(opts.serviceWorkerReject) : Promise.resolve({ scope: './' }),
  );
  const clipboardWriteMock = vi.fn(() =>
    opts.clipboardReject ? Promise.reject(new Error('Clipboard blocked')) : Promise.resolve(),
  );
  const execCommandMock = vi.fn(() => true);

  const omitIds = new Set(opts.omitDomIds ?? []);
  const mockDocument = {
    body,
    getElementById: vi.fn((id: string) => (omitIds.has(id) ? null : els[id] ?? null)),
    querySelector: vi.fn((sel: string) => (sel === '.progress-track' && !omitIds.has('progress-track') ? progressTrack : null)),
    querySelectorAll: vi.fn((sel: string) => body.querySelectorAll(sel)),
    createElement: vi.fn((tag: string) => {
      const lower = tag.toLowerCase();
      if (lower === 'canvas') {
        const c = new MockCanvasElement();
        createdCanvases.push(c);
        return c;
      }
      const el = new MockElement(lower);
      if (lower === 'a') createdAnchors.push(el);
      return el;
    }),
    execCommand: execCommandMock,
  };

  const mockWindow: Record<string, any> = {
    isSecureContext: opts.isSecureContext ?? true,
    crossOriginIsolated: opts.crossOriginIsolated ?? true,
    addEventListener(type: string, fn: EventListenerFn) {
      const list = windowListeners.get(type) ?? [];
      list.push(fn);
      windowListeners.set(type, list);
    },
    removeEventListener(type: string, fn: EventListenerFn) {
      const list = windowListeners.get(type);
      if (!list) return;
      const idx = list.indexOf(fn);
      if (idx >= 0) list.splice(idx, 1);
    },
  };

  const mockNavigator: Record<string, any> = {
    userAgent: 'Vitest-Browser-Harness/1.0',
    clipboard: { writeText: clipboardWriteMock },
  };
  if (opts.hasWebGPU !== false) {
    mockNavigator.gpu = {};
  }
  if (opts.hasServiceWorker !== false) {
    mockNavigator.serviceWorker = { register: swRegisterMock };
  }
  if (opts.hasSendBeacon !== false) {
    mockNavigator.sendBeacon = vi.fn((url: string, data: unknown) => {
      sendBeaconCalls.push({ url, data });
      return true;
    });
  }

  const fetchMock = vi.fn((url: string, init?: any) => {
    fetchCalls.push({ url: String(url), init });
    if (opts.fetchReject) {
      return Promise.reject(new Error('Network offline'));
    }
    return Promise.resolve({ ok: true, status: 200 });
  });

  const NativeURL = globalThis.URL;
  let urlSeq = 1;
  class MockURL extends NativeURL {
    static createObjectURL = vi.fn((_obj: unknown) => {
      const u = `blob:mock/${urlSeq++}`;
      createdObjectUrls.push(u);
      return u;
    });
    static revokeObjectURL = vi.fn((u: string) => {
      revokedObjectUrls.push(u);
    });
  }

  const localStorageMock = {
    getItem: vi.fn((key: string) => {
      if (opts.localStorageThrows) throw new Error('SecurityError');
      return localStorageData.get(key) ?? null;
    }),
    setItem: vi.fn((key: string, val: string) => {
      if (opts.localStorageThrows) throw new Error('QuotaExceededError');
      localStorageData.set(key, String(val));
    }),
    removeItem: vi.fn((key: string) => {
      localStorageData.delete(key);
    }),
    clear: vi.fn(() => {
      localStorageData.clear();
    }),
  };

  const failImgNames = new Set(opts.imageFailNames ?? ['corrupt.png', 'broken.webp']);
  const failReaderNames = new Set(opts.fileReaderFailNames ?? ['unreadable.png']);
  const nonStringReaderNames = new Set(opts.nonStringReaderNames ?? ['nonstring.png']);
  const imgW = opts.imageNaturalWidth ?? 1200;
  const imgH = opts.imageNaturalHeight ?? 1600;

  class MockImage {
    naturalWidth = imgW;
    naturalHeight = imgH;
    width = imgW;
    height = imgH;
    onload: (() => void) | null = null;
    onerror: (() => void) | null = null;
    private _src = '';

    get src(): string {
      return this._src;
    }

    set src(val: string) {
      this._src = val;
      queueMicrotask(() => {
        if (val.includes('FAIL_IMAGE') || Array.from(failImgNames).some((n) => val.includes(n))) {
          this.onerror?.();
        } else {
          this.onload?.();
        }
      });
    }
  }

  class MockFileReader {
    result: string | null = null;
    onload: (() => void) | null = null;
    onerror: (() => void) | null = null;

    readAsDataURL(file: { name?: string }): void {
      queueMicrotask(() => {
        const name = String(file?.name ?? '');
        if (failReaderNames.has(name)) {
          this.onerror?.();
          return;
        }
        if (nonStringReaderNames.has(name)) {
          this.result = null;
          this.onload?.();
          return;
        }
        this.result = failImgNames.has(name)
          ? `data:image/png;base64,FAIL_IMAGE_${name}`
          : `data:image/png;base64,OK_${name}`;
        this.onload?.();
      });
    }
  }

  class MockResizeObserver {
    observe = vi.fn();
    unobserve = vi.fn();
    disconnect = vi.fn();
  }

  class MockBlob {
    readonly parts: unknown[];
    readonly type: string;
    readonly size: number;

    constructor(parts: unknown[] = [], options: { type?: string } = {}) {
      this.parts = parts;
      this.type = options.type ?? '';
      let total = 0;
      for (const p of parts) {
        if (typeof p === 'string') total += new TextEncoder().encode(p).byteLength;
        else if (ArrayBuffer.isView(p)) total += p.byteLength;
        else if (p instanceof ArrayBuffer) total += p.byteLength;
      }
      this.size = total;
    }

    async text(): Promise<string> {
      return this.parts
        .map((p) => (typeof p === 'string' ? p : new TextDecoder().decode(p as Uint8Array)))
        .join('');
    }
  }

  // Override createObjectURL to embed file name when File-like so MockImage can route decode failures cleanly
  MockURL.createObjectURL = vi.fn((obj: any) => {
    const tag = obj && typeof obj.name === 'string' ? encodeURIComponent(obj.name) : `obj_${urlSeq}`;
    const u = `blob:mock/${urlSeq++}/${tag}`;
    createdObjectUrls.push(u);
    return u;
  });

  vi.stubGlobal('document', mockDocument);
  vi.stubGlobal('window', mockWindow);
  vi.stubGlobal('navigator', mockNavigator);
  vi.stubGlobal('location', locationObj);
  vi.stubGlobal('history', { replaceState: historyReplaceStateMock });
  vi.stubGlobal('Worker', MockWorker);
  vi.stubGlobal('localStorage', localStorageMock);
  vi.stubGlobal('fetch', fetchMock);
  vi.stubGlobal('URL', MockURL);
  vi.stubGlobal('ResizeObserver', MockResizeObserver);
  vi.stubGlobal('Image', MockImage);
  vi.stubGlobal('ImageData', MockImageData);
  vi.stubGlobal('createImageBitmap', vi.fn(async () => ({ width: imgW, height: imgH, close: vi.fn() })));
  vi.stubGlobal('Blob', MockBlob);
  vi.stubGlobal('File', makeFakeFile);
  vi.stubGlobal('FileReader', MockFileReader);

  const harness: AppHarness = {
    els,
    progressTrack,
    body,
    createdAnchors,
    createdCanvases,
    createdObjectUrls,
    revokedObjectUrls,
    workers,
    sendBeaconCalls,
    fetchCalls,
    swRegisterMock,
    clipboardWriteMock,
    execCommandMock,
    historyReplaceStateMock,
    localStorageData,
    locationObj,
    windowListeners,
    dispatchWindowEvent(type: string, ev: Record<string, any> = {}) {
      for (const fn of windowListeners.get(type) ?? []) {
        fn(ev);
      }
    },
    latestWorker() {
      const w = workers[workers.length - 1];
      if (!w) throw new Error('Expected at least one Worker instance');
      return w;
    },
    bootReady(overrides = {}) {
      const w = this.latestWorker();
      w.emitMessage({ type: 'wasm-ready' });
      w.emitMessage({
        type: 'ort-ready',
        backend: overrides.backend ?? 'webgpu',
        numThreads: overrides.numThreads ?? 4,
      });
      w.emitMessage({
        type: 'models-ready',
        backend: overrides.backend ?? 'webgpu',
        precision: overrides.precision ?? 'fp16',
        target: overrides.target ?? (overrides.backend ?? 'webgpu'),
        numThreads: overrides.numThreads ?? 4,
        useMtp: overrides.useMtp ?? false,
        mtpK: overrides.mtpK ?? 4,
        maxDim: overrides.maxDim ?? 1280,
        staticHw: overrides.staticHw ?? null,
        maxTokens: overrides.maxTokens ?? 4096,
        modelRoot: overrides.modelRoot ?? './models/iter38_16k',
      });
    },
    getResult() {
      return mockWindow.__smcGetResult();
    },
  };

  const pdfjsFactory = () => {
    if (globalThis.__smcPdfJsMock?.shouldFailImport) {
      throw new Error('Failed to fetch dynamically imported module: pdf.min.mjs');
    }
    const GlobalWorkerOptions = new Proxy(
      { workerSrc: '' },
      {
        set(target, prop, value) {
          (target as Record<string, unknown>)[String(prop)] = value;
          if (prop === 'workerSrc' && globalThis.__smcPdfJsMock) {
            globalThis.__smcPdfJsMock.lastWorkerSrc = String(value);
          }
          return true;
        },
      },
    );
    return {
      GlobalWorkerOptions,
      getDocument: (opts: unknown) => globalThis.__smcPdfJsMock!.getDocumentImpl(opts),
    };
  };
  vi.doMock('/vendor/pdfjs/pdf.min.mjs', pdfjsFactory);
  vi.doMock('../../vendor/pdfjs/pdf.min.mjs', pdfjsFactory);

  activeHarness = harness;
  await import('../../app.js');
  return harness;
}

// ---------------------------------------------------------------------------
// Test lifecycle
// ---------------------------------------------------------------------------

const origConsoleError = console.error;
const origConsoleWarn = console.warn;

beforeEach(() => {
  globalThis.__smcPdfJsMock = {
    shouldFailImport: false,
    lastWorkerSrc: '',
    getDocumentImpl: () => ({
      promise: Promise.resolve({
        numPages: 1,
        getPage: async () => ({
          rotate: 0,
          getViewport: ({ scale }: { scale: number }) => ({ width: 800 * scale, height: 1100 * scale }),
          render: () => ({ promise: Promise.resolve() }),
          cleanup: vi.fn(),
        }),
        destroy: vi.fn(),
      }),
    }),
  };
});

afterEach(() => {
  activeHarness = null;
  console.error = origConsoleError;
  console.warn = origConsoleWarn;
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

// ===========================================================================
// 1. Boot, Telemetry, Service Worker & Worker Creation
// ===========================================================================

describe('app.js boot, telemetry, service worker, and worker lifecycle', () => {
  it('registers Service Worker, sends client_boot via sendBeacon, and spawns module Worker', async () => {
    const h = await bootApp();

    expect(h.swRegisterMock).toHaveBeenCalledWith('./sw.js', { scope: './' });
    expect(h.workers).toHaveLength(1);
    const w = h.latestWorker();
    expect(w.url).toBe('./worker.js');
    expect(w.options).toEqual({ type: 'module' });
    expect(w.postedMessages[0].msg).toEqual({
      type: 'init',
      forceBackend: undefined,
      modelDir: './models/iter38_16k',
      modelKey: 'iter38_16k',
    });

    expect(h.sendBeaconCalls.length).toBeGreaterThanOrEqual(1);
    expect(h.sendBeaconCalls[0].url).toBe('/__log');

    const res = h.getResult();
    expect(res.wasmReady).toBe(false);
    expect(res.modelsReady).toBe(false);
    expect(res.backend).toBe('wasm');
    expect(res.browserOcrEnabled).toBe(true);
    expect(res.barRepairEnabled).toBe(true);
  });

  it('falls back to fetch(/__log) when navigator.sendBeacon is absent and skips SW when insecure', async () => {
    const h = await bootApp({
      hasSendBeacon: false,
      isSecureContext: false,
      hasWebGPU: false,
    });

    expect(h.swRegisterMock).not.toHaveBeenCalled();
    expect(h.fetchCalls.length).toBeGreaterThanOrEqual(1);
    expect(h.fetchCalls[0].url).toBe('/__log');
    expect(h.fetchCalls[0].init.method).toBe('POST');
  });

  it('catches Service Worker registration failure and skips when serviceWorker is unsupported', async () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    await bootApp({ serviceWorkerReject: new Error('SW disabled') });
    await flushMicrotasks();
    expect(warnSpy).toHaveBeenCalled();

    const h2 = await bootApp({ hasServiceWorker: false });
    expect(h2.swRegisterMock).not.toHaveBeenCalled();
  });

  it('wraps console.error/warn with log_filter and forwards window error / unhandledrejection', async () => {
    const baseErr = vi.fn();
    const baseWarn = vi.fn();
    console.error = baseErr;
    console.warn = baseWarn;

    const h = await bootApp();
    const initialCalls = h.sendBeaconCalls.length;

    // Benign ORT warning must reach console.warn but NOT forward to /__log
    console.warn('VerifyEachNodeIsAssignedToAnEp: some nodes assigned to CPU');
    expect(baseWarn).toHaveBeenCalledTimes(1);
    expect(h.sendBeaconCalls).toHaveLength(initialCalls);

    // Real error (with Error + object + circular ref) forwards to /__log
    const circular: Record<string, unknown> = {};
    circular.self = circular;
    console.error(new Error('Real failure'), circular);
    expect(baseErr).toHaveBeenCalledTimes(1);
    expect(h.sendBeaconCalls).toHaveLength(initialCalls + 1);

    // Window global error and unhandledrejection listeners
    h.dispatchWindowEvent('error', {
      message: 'Uncaught ReferenceError',
      filename: 'app.js',
      lineno: 10,
      colno: 2,
      error: new Error('boom'),
    });
    h.dispatchWindowEvent('unhandledrejection', {
      reason: new Error('rejected promise'),
    });
    h.dispatchWindowEvent('unhandledrejection', {
      reason: 'plain string rejection',
    });

    expect(h.sendBeaconCalls).toHaveLength(initialCalls + 4);
  });
});

// ===========================================================================
// 2. URLSearchParams & localStorage Initialization
// ===========================================================================

describe('URLSearchParams and localStorage settings initialization', () => {
  it('resolves model, precision aliases, and custom backend query parameters', async () => {
    const h1 = await bootApp({
      search: '?model=iter27_s2_6k&precision=wasm_fp16&auto_rotate=1&dewarp=true&ocr=0&two_gear=1&bar_repair=false',
    });

    expect(h1.els['model-picker'].value).toBe('iter27_s2_6k');
    expect(h1.els['precision-picker'].value).toBe('cpu_fp16');
    expect(h1.els['chk-auto-rotate'].checked).toBe(true);
    expect(h1.els['chk-dewarp'].checked).toBe(true);
    expect(h1.els['chk-browser-ocr'].checked).toBe(false);
    expect(h1.els['chk-two-gear'].checked).toBe(true);
    expect(h1.els['chk-bar-repair'].checked).toBe(false);
    expect(h1.latestWorker().postedMessages[0].msg).toEqual({
      type: 'init',
      forceBackend: 'cpu_fp16',
      modelDir: './models/iter27_s2_6k',
      modelKey: 'iter27_s2_6k',
    });

    // Unknown model falls back to default modelDir, custom backend passes through when precision=auto
    const h2 = await bootApp({ search: '?model=nonexistent&backend=webgpu_custom' });
    expect(h2.els['model-picker'].value).toBe('iter38_16k');
    expect(h2.latestWorker().postedMessages[0].msg).toEqual({
      type: 'init',
      forceBackend: 'webgpu_custom',
      modelDir: './models/iter38_16k',
      modelKey: 'nonexistent',
    });

    // NPU / WebNN and INT8 aliases
    const h3 = await bootApp({ search: '?backend=npu' });
    expect(h3.els['precision-picker'].value).toBe('webnn');
    const h4 = await bootApp({ search: '?precision=int8' });
    expect(h4.els['precision-picker'].value).toBe('cpu');
    const h5 = await bootApp({ search: '?precision=fp16_webgpu' });
    expect(h5.els['precision-picker'].value).toBe('webgpu_fp16');
  });

  it('loads saved preferences from localStorage and survives storage exceptions', async () => {
    const h1 = await bootApp({
      localStorageInitial: {
        omr_precision_mode: 'webnn',
        omr_auto_rotate: '1',
        omr_dewarp: '1',
        omr_browser_ocr: '0',
        omr_two_gear: '1',
        omr_bar_repair: '0',
      },
    });
    expect(h1.els['precision-picker'].value).toBe('webnn');
    expect(h1.els['chk-auto-rotate'].checked).toBe(true);
    expect(h1.els['chk-dewarp'].checked).toBe(true);
    expect(h1.els['chk-browser-ocr'].checked).toBe(false);
    expect(h1.els['chk-two-gear'].checked).toBe(true);
    expect(h1.els['chk-bar-repair'].checked).toBe(false);

    // Throwing localStorage does not break boot or checkbox toggles
    const h2 = await bootApp({ localStorageThrows: true });
    expect(h2.els['precision-picker'].value).toBe('auto');
    h2.els['chk-auto-rotate'].checked = true;
    h2.els['chk-auto-rotate'].dispatchEvent({ type: 'change' });
    expect(h2.getResult().autoRotate).toBe(true);
  });
});

// ===========================================================================
// 3. Worker Message Handling & Error States
// ===========================================================================

describe('Worker message handling and runtime error states', () => {
  it('handles wasm-ready, wasm-error, ort-ready, ort-error, models-missing, models-error, and models-ready variants', async () => {
    const h = await bootApp();
    const w = h.latestWorker();

    // Unknown / malformed messages are ignored safely
    w.emitMessage(null);
    w.emitMessage({});

    w.emitMessage({ type: 'wasm-error', message: 'WASM init failed' });
    expect(h.els['badge-wasm'].textContent).toBe('mscz-rs WASM: Error');
    expect(h.els['badge-wasm'].className).toBe('badge badge-err');
    expect(h.els['alert-banner'].textContent).toContain('WASM init failed');

    w.emitMessage({ type: 'wasm-ready' });
    expect(h.els['badge-wasm'].textContent).toBe('mscz-rs WASM: Ready');
    expect(h.els['badge-wasm'].className).toBe('badge badge-ok');

    w.emitMessage({ type: 'ort-error', message: 'No ORT bundle' });
    expect(h.els['badge-backend'].textContent).toBe('ORT: Unavailable');
    expect(h.els['badge-backend'].className).toBe('badge badge-err');

    w.emitMessage({ type: 'ort-ready', backend: 'wasm', numThreads: 2 });
    expect(h.els['badge-backend'].textContent).toBe('ORT: WASM SIMD (2T)');
    expect(h.els['status-pill'].textContent).toBe('Loading');

    w.emitMessage({ type: 'models-missing' });
    expect(h.els['badge-models'].textContent).toBe('Models: Missing');
    expect(h.els['badge-models'].className).toBe('badge badge-warn');

    w.emitMessage({ type: 'models-error', message: '404 encoder.onnx' });
    expect(h.els['badge-models'].textContent).toBe('Models: Load Failed');
    expect(h.els['status-pill'].textContent).toBe('No Models');

    // models-ready: WebGPU W4A16 + MTP-4
    w.emitMessage({
      type: 'models-ready',
      backend: 'webgpu',
      precision: 'fp16_int4',
      numThreads: 4,
      useMtp: true,
      mtpK: 4,
      maxDim: 1408,
      modelRoot: './models/iter38_16k',
    });
    expect(h.els['badge-backend'].textContent).toBe('ORT: WebGPU W4A16 (MTP-4)');
    expect(h.els['badge-models'].textContent).toBe('Models: Ready (iter38_16k)');
    expect(h.els['status-pill'].textContent).toBe('Ready');

    // models-ready: WebNN Static INT8 and MTP
    w.emitMessage({
      type: 'models-ready',
      backend: 'webnn',
      precision: 'int8',
      useMtp: false,
      staticHw: [1024, 768],
      modelRoot: './models/custom_dir',
    });
    expect(h.els['badge-backend'].textContent).toBe('ORT: WebNN NPU (Static INT8)');
    expect(h.els['badge-models'].textContent).toBe('Models: Ready (./models/custom_dir)');

    w.emitMessage({
      type: 'models-ready',
      backend: 'webnn',
      precision: 'int8',
      useMtp: true,
      mtpK: 3,
      modelRoot: './models',
    });
    expect(h.els['badge-backend'].textContent).toBe('ORT: WebNN NPU (MTP-3)');
    expect(h.els['badge-models'].textContent).toBe('Models: Ready (student)');

    // models-ready: WASM FP16 Full
    w.emitMessage({
      type: 'models-ready',
      backend: 'wasm',
      precision: 'fp16',
      numThreads: 8,
      modelRoot: './models/iter15',
    });
    expect(h.els['badge-backend'].textContent).toBe('ORT: WASM FP16 Full (8T)');
  });

  it('handles worker.onerror by rejecting active conversion, clearing timers, and terminating worker', async () => {
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    const h = await bootApp();
    h.bootReady();

    h.els['file-input'].files = [makeFakeFile('score.png', 'image/png')];
    h.els['file-input'].dispatchEvent({ type: 'change', target: h.els['file-input'] });
    await flushMicrotasks();

    h.els['btn-convert'].click();
    await flushMicrotasks();
    expect(h.els['btn-cancel'].classList.contains('hidden')).toBe(false);

    const w = h.latestWorker();
    w.emitError('GPU device lost');
    await flushMicrotasks();

    expect(w.terminated).toBe(true);
    expect(h.els['btn-cancel'].classList.contains('hidden')).toBe(true);
    expect(h.els['alert-banner'].textContent).toContain('GPU device lost');
    expect(h.getResult().modelsReady).toBe(false);
    expect(errSpy).toHaveBeenCalled();
  });
});

// ===========================================================================
// 4. UI Interactions: File Upload, Drag/Drop, Camera, Rotation & Pickers
// ===========================================================================

describe('UI upload, drag-and-drop, rotation, and picker interactions', () => {
  it('supports drop-zone click, keyboard Enter/Space, dragover/dragleave/drop, camera input, and invalid files', async () => {
    const h = await bootApp();
    h.bootReady();

    const fileClickSpy = vi.spyOn(h.els['file-input'], 'click');
    h.els['drop-zone'].click();
    h.els['drop-zone'].dispatchEvent({ type: 'keydown', key: 'Enter' });
    h.els['drop-zone'].dispatchEvent({ type: 'keydown', key: ' ' });
    expect(fileClickSpy).toHaveBeenCalledTimes(3);

    // Drag states
    h.els['drop-zone'].dispatchEvent({ type: 'dragover' });
    expect(h.els['drop-zone'].classList.contains('drag-over')).toBe(true);
    h.els['drop-zone'].dispatchEvent({ type: 'dragleave' });
    expect(h.els['drop-zone'].classList.contains('drag-over')).toBe(false);

    // Unsupported file warns
    h.els['drop-zone'].dispatchEvent({
      type: 'drop',
      dataTransfer: { files: [makeFakeFile('notes.txt', 'text/plain')] },
    });
    expect(h.els['alert-banner'].textContent).toContain('Please select a valid image');

    // Valid image via drop
    h.els['drop-zone'].dispatchEvent({
      type: 'drop',
      dataTransfer: { files: [makeFakeFile('moonlight_sonata.png', 'image/png')] },
    });
    await flushMicrotasks();

    expect(h.els['preview-img'].classList.contains('hidden')).toBe(false);
    expect(h.els['drop-placeholder'].classList.contains('hidden')).toBe(true);
    expect(h.els['img-meta'].textContent).toBe('1200×1600');
    expect(h.els['score-title'].value).toBe('moonlight sonata');
    expect(h.els['btn-convert'].disabled).toBe(false);

    // Camera input also loads an image and revokes previous object URL
    h.els['camera-input'].files = [makeFakeFile('camera_snap.jpg', '')];
    h.els['camera-input'].dispatchEvent({ type: 'change', target: h.els['camera-input'] });
    await flushMicrotasks();
    expect(h.els['camera-input'].value).toBe('');
    expect(h.revokedObjectUrls.length).toBeGreaterThanOrEqual(1);

    // Corrupt image decode error resets UI
    h.els['file-input'].files = [makeFakeFile('corrupt.png', 'image/png')];
    h.els['file-input'].dispatchEvent({ type: 'change', target: h.els['file-input'] });
    await flushMicrotasks();
    expect(h.els['preview-img'].classList.contains('hidden')).toBe(true);
    expect(h.els['drop-placeholder'].classList.contains('hidden')).toBe(false);
    expect(h.els['status-pill'].textContent).toBe('Error');
    expect(h.els['btn-convert'].disabled).toBe(true);
  });

  it('cycles CCW/CW rotation buttons and updates preview CSS transform', async () => {
    const h = await bootApp();
    h.els['btn-rotate-cw'].click();
    expect(h.els['rotation-pill'].textContent).toBe('90°');
    expect(h.els['preview-img'].style.transform).toBe('rotate(90deg)');

    h.els['btn-rotate-cw'].click();
    expect(h.els['rotation-pill'].textContent).toBe('180°');

    h.els['btn-rotate-ccw'].click();
    expect(h.els['rotation-pill'].textContent).toBe('90°');

    h.els['btn-rotate-ccw'].click();
    expect(h.els['rotation-pill'].textContent).toBe('0°');
    expect(h.els['preview-img'].style.transform).toBe('');
  });

  it('handles model-picker and precision-picker changes (persisting & restarting worker, blocking while running)', async () => {
    const h = await bootApp({ search: '?precision=cpu&model=iter38_16k' });
    h.bootReady();

    // Change precision to webgpu_fp16 -> restarts worker, updates localStorage and history
    h.els['precision-picker'].value = 'webgpu_fp16';
    h.els['precision-picker'].dispatchEvent({ type: 'change' });
    expect(h.localStorageData.get('omr_precision_mode')).toBe('webgpu_fp16');
    expect(h.historyReplaceStateMock).toHaveBeenCalledWith(null, '', '/?precision=webgpu_fp16&model=iter38_16k');
    expect(h.workers).toHaveLength(2);
    expect(h.workers[0].terminated).toBe(true);
    expect(h.workers[1].postedMessages[0].msg.forceBackend).toBe('webgpu_fp16');

    // Change precision to auto -> strips precision param from URL
    h.els['precision-picker'].value = 'auto';
    h.els['precision-picker'].dispatchEvent({ type: 'change' });
    expect(h.historyReplaceStateMock).toHaveBeenLastCalledWith(null, '', '/?model=iter38_16k');
    expect(h.workers).toHaveLength(3);

    // Block precision change while conversion is running
    h.bootReady();
    h.els['file-input'].files = [makeFakeFile('test.png', 'image/png')];
    h.els['file-input'].dispatchEvent({ type: 'change', target: h.els['file-input'] });
    await flushMicrotasks();
    h.els['btn-convert'].click();
    await flushMicrotasks();

    h.els['precision-picker'].value = 'cpu';
    h.els['precision-picker'].dispatchEvent({ type: 'change' });
    expect(h.els['precision-picker'].value).toBe('auto');
    expect(h.els['alert-banner'].textContent).toContain('Cancel or wait');

    // Cancel running conversion cleanly
    h.els['btn-cancel'].click();
    const recMsg = h.latestWorker().postedMessages.find((m) => m.msg.type === 'recognize-page')!.msg;
    h.latestWorker().emitMessage({ type: 'cancelled', requestId: recMsg.requestId });
    await flushMicrotasks();
    expect(h.els['status-pill'].textContent).toBe('Cancelled');

    // Model picker change updates location.search
    h.els['model-picker'].value = 'iter15';
    h.els['model-picker'].dispatchEvent({ type: 'change' });
    expect(h.locationObj.search).toContain('model=iter15');
  });
});

// ===========================================================================
// 5. Single-Image Conversion, Progress, Confidence Overlay, OCR & Error Paths
// ===========================================================================

describe('Single-image conversion pipeline, confidence overlay, OCR, and error handling', () => {
  it('runs end-to-end recognition + compilation, streams all progress stages, renders confidence overlay & OCR JSON', async () => {
    vi.useFakeTimers();
    const h = await bootApp();
    h.bootReady({ backend: 'webgpu', precision: 'fp16', maxDim: 1280 });

    // Enable two-gear as well to exercise G2 stats
    h.els['chk-two-gear'].checked = true;
    h.els['chk-two-gear'].dispatchEvent({ type: 'change' });

    h.els['file-input'].files = [makeFakeFile('etude.png', 'image/png')];
    h.els['file-input'].dispatchEvent({ type: 'change', target: h.els['file-input'] });
    await flushMicrotasks();

    h.els['btn-convert'].click();
    await flushMicrotasks();

    // Elapsed timer advances
    vi.advanceTimersByTime(350);
    expect(h.els['stat-elapsed'].textContent).not.toBe('0.0 s');

    const w = h.latestWorker();
    const recPost = w.postedMessages.find((m) => m.msg.type === 'recognize-page')!;
    expect(recPost.msg.enableBrowserOcr).toBe(true);
    expect(recPost.msg.enableTwoGear).toBe(true);
    expect(recPost.msg.enableBarRepair).toBe(true);
    expect(recPost.msg.nativeRgbaBuffer).toBeInstanceOf(ArrayBuffer);

    const rid = recPost.msg.requestId;
    w.emitMessage({ type: 'progress', requestId: rid, pct: 15, stage: 'encoding', tokens: 0, systems: 0, tokPerSec: 0 });
    expect(h.els['status-pill'].textContent).toBe('Encoding');

    w.emitMessage({ type: 'progress', requestId: rid, pct: 35, stage: 'two_gear', bandIdx: 1, bandsTotal: 3, tokens: 20, systems: 1, tokPerSec: 40 });
    expect(h.els['status-pill'].textContent).toBe('Gear-2');
    expect(h.els['status-text'].textContent).toContain('band 2/3');

    w.emitMessage({ type: 'progress', requestId: rid, pct: 55, stage: 'decoding', tokens: 42, systems: 2, tokPerSec: 52.3 });
    expect(h.els['status-pill'].textContent).toBe('Decoding');
    expect(h.els['stat-speed'].textContent).toBe('52.3 tok/s');

    w.emitMessage({ type: 'sys-progress', requestId: rid, pct: 65, completedSystem: 2, tokens: 55, systems: 2, tokPerSec: 55.1 });
    expect(h.els['status-pill'].textContent).toBe('Sys 2 OK');

    w.emitMessage({ type: 'progress', requestId: rid, pct: 75, stage: 'bar_repair', tokens: 60, systems: 2, tokPerSec: 55.1 });
    expect(h.els['status-pill'].textContent).toBe('Bar Repair');

    w.emitMessage({ type: 'progress', requestId: rid, pct: 85, stage: 'ocr', tokens: 60, systems: 2, tokPerSec: 55.1 });
    expect(h.els['status-pill'].textContent).toBe('OCR');

    w.emitMessage({
      type: 'page-done',
      requestId: rid,
      bekern: 'clef-G-2 time-4-4 quarter C 4 bar quarter D 4 bar-light-heavy',
      tokens: 60,
      systems: 2,
      decodeMs: 1200,
      stoppedByLoop: true,
      ocrStats: { ocrDetBoxes: 3, ocrRecBoxes: 3, spansFilled: 2, spansTotal: 2, lyricSpansOmitted: 0, ocrMs: 88 },
      twoGearStats: { gear: 2, bandsRun: 3, effectiveSp: 8.4 },
      barRepairStats: {
        brokenFound: 2,
        barsRepaired: 1,
        decodeCalls: 2,
        systemsCropped: 1,
        barsRejected: 1,
        repairMs: 140,
        sanitize: { postFinalTruncated: 0, sysLyrSpansDropped: 0, sysLyrSpansTrimmed: 0, dupVersesDropped: 0 },
      },
      ocr_regions: [{ cls: 'title', bbox: [10, 10, 200, 40], text: 'Etude' }],
      prose_boxes: [{ cls: 'title', bbox: [10, 10, 200, 40] }],
      confidence: {
        measures: [
          { sys: 1, bar: 1, page: 1, level: 'clean', meanEntropy: 0.05 },
          { sys: 1, bar: 2, page: 2, level: 'red', meanEntropy: 0.62, guardTriggered: true },
        ],
        flagged: [
          { sys: 1, bar: 2, page: 2, level: 'red', meanEntropy: 0.62, guardTriggered: true },
        ],
      },
    });
    await flushMicrotasks();

    // Now worker receives compile request
    const compPost = w.postedMessages.find((m) => m.msg.type === 'compile')!;
    expect(compPost.msg.title).toBe('etude');
    w.emitMessage({
      type: 'compile-done',
      requestId: compPost.msg.requestId,
      msczBuffer: new Uint8Array([0x50, 0x4b, 0x03, 0x04, 1, 2, 3]).buffer,
      musicXml: '<score-partwise version="3.1"></score-partwise>',
      droppedMeasures: 1,
    });
    await flushMicrotasks();

    expect(h.els['status-pill'].textContent).toBe('Done');
    expect(h.els['status-text'].textContent).toContain('trimmed tail repetition loop');
    expect(h.els['stat-ocr'].textContent).toBe('OCR: 2 spans / 88 ms');
    expect(h.els['stat-two-gear'].textContent).toBe('G2 (3b, sp=8.4px)');
    expect(h.els['stat-bar-repair'].textContent).toBe('1/2 fixed');
    expect(h.els['btn-download-mscz'].disabled).toBe(false);
    expect(h.els['btn-download-xml'].disabled).toBe(false);
    expect(h.els['btn-download-ocr-json'].disabled).toBe(false);
    expect(h.els['btn-download-ocr-json'].classList.contains('hidden')).toBe(false);
    expect(h.els['mscz-size'].textContent).toContain('1 malformed measure(s) dropped');
    expect(h.els['alert-banner'].textContent).toContain('dropped 1 malformed measure(s)');

    // Confidence overlay rendered flagged chip
    expect(h.els['confidence-details'].classList.contains('hidden')).toBe(false);
    expect(h.els['confidence-pill'].textContent).toBe('Review 1 / 2 flagged bar(s)');
    expect(h.els['confidence-list'].children[0].textContent).toBe('P2 · Sys 1 · Bar 2 (H=0.62 · guard)');
  });

  it('handles zero-token negative control, clean confidence summary, auto-rotate sideways, and dewarp preprocessing', async () => {
    const h = await bootApp({
      search: '?auto_rotate=1&dewarp=1',
      imageNaturalWidth: 800,
      imageNaturalHeight: 1100,
    });
    h.bootReady({ backend: 'webnn', staticHw: [768, 512] });

    // 1) Sideways canvas auto-rotation + 0-token clean negative-control result
    const workCanvas = h.els['work-canvas'] as unknown as MockCanvasElement;
    workCanvas.pixelProvider = (w, hPx) => makeSyntheticVerticalStaffPixels(w, hPx);

    h.els['file-input'].files = [makeFakeFile('blank_sideways.png', 'image/png')];
    h.els['file-input'].dispatchEvent({ type: 'change', target: h.els['file-input'] });
    await flushMicrotasks();

    h.els['btn-convert'].click();
    await flushMicrotasks();

    const w = h.latestWorker();
    const rec1 = w.postedMessages.find((m) => m.msg.type === 'recognize-page')!.msg;
    // Static HW [768, 512] forces targetH=768, targetW=512
    expect(rec1.width).toBe(512);
    expect(rec1.height).toBe(768);
    expect(h.els['rotation-pill'].textContent).toBe('90° CW (auto)');

    w.emitMessage({
      type: 'page-done',
      requestId: rec1.requestId,
      bekern: '   ',
      tokens: 0,
      systems: 0,
      decodeMs: 50,
    });
    await flushMicrotasks();

    expect(h.els['status-pill'].textContent).toBe('No Music');
    expect(h.els['btn-download-mscz'].disabled).toBe(true);
    expect(h.els['mscz-size'].textContent).toBe('No musical notation detected');

    // 2) Curved horizontal staves trigger dewarp + clean confidence measures + compile-error path
    h.els['chk-auto-rotate'].checked = false;
    h.els['chk-auto-rotate'].dispatchEvent({ type: 'change' });
    workCanvas.pixelProvider = (wPx, hPx) => makeSyntheticCurvedHorizontalStaffPixels(wPx, hPx);

    h.els['btn-convert'].click();
    await flushMicrotasks();

    const rec2 = w.postedMessages.filter((m) => m.msg.type === 'recognize-page')[1].msg;
    w.emitMessage({
      type: 'page-done',
      requestId: rec2.requestId,
      bekern: 'quarter C 4 bar',
      tokens: 4,
      systems: 1,
      decodeMs: 100,
      confidence: {
        measures: [{ sys: 1, bar: 1, level: 'clean', meanEntropy: 0.04 }],
        flagged: [],
      },
    });
    await flushMicrotasks();

    expect(h.els['confidence-pill'].textContent).toBe('All 1 bar(s) clean');
    expect(h.els['confidence-list'].children[0].textContent).toContain('All 1 measure(s) have high confidence');

    const comp2 = w.postedMessages.find((m) => m.msg.type === 'compile')!.msg;
    w.emitMessage({ type: 'compile-error', requestId: comp2.requestId, message: 'Invalid token' });
    await flushMicrotasks();
    expect(h.els['status-pill'].textContent).toBe('Warning');
    expect(h.els['alert-banner'].textContent).toContain('Invalid token');
  });

  it('handles worker recognition rejection cleanly', async () => {
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    const h = await bootApp();
    h.bootReady();

    h.els['file-input'].files = [makeFakeFile('score.png', 'image/png')];
    h.els['file-input'].dispatchEvent({ type: 'change', target: h.els['file-input'] });
    await flushMicrotasks();

    h.els['btn-convert'].click();
    await flushMicrotasks();

    const rec = h.latestWorker().postedMessages.find((m) => m.msg.type === 'recognize-page')!.msg;
    h.latestWorker().emitMessage({ type: 'error', requestId: rec.requestId, message: 'OOM in WebGPU' });
    await flushMicrotasks();

    expect(h.els['status-pill'].textContent).toBe('Error');
    expect(h.els['alert-banner'].textContent).toContain('Conversion failed: OOM in WebGPU');
    expect(errSpy).toHaveBeenCalled();
  });
});

// ===========================================================================
// 6. Multi-Page PDF Loading, Page Navigation & Packet Splitting
// ===========================================================================

describe('Multi-page PDF loading, page navigation, and packet splitting', () => {
  it('handles PDF load errors cleanly', async () => {
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    globalThis.__smcPdfJsMock!.shouldFailImport = true;

    const h = await bootApp();
    h.bootReady();

    h.els['file-input'].files = [makeFakeFile('broken.pdf', 'application/pdf')];
    h.els['file-input'].dispatchEvent({ type: 'change', target: h.els['file-input'] });
    await waitUntil(() => h.els['status-pill'].textContent === 'Error');

    expect(h.els['status-pill'].textContent).toBe('Error');
    expect(h.els['alert-banner'].textContent).toContain('Failed to read PDF');
    expect(h.els['btn-convert'].disabled).toBe(true);
    expect(errSpy).toHaveBeenCalled();
  });

  it('renders PDF thumbnails (>24 overflow note), supports page navigation clicks, and runs multi-page packet splitting', async () => {
    const pageCleanup = vi.fn();
    globalThis.__smcPdfJsMock!.getDocumentImpl = () => ({
      promise: Promise.resolve({
        numPages: 26,
        getPage: async () => ({
          rotate: 0,
          getViewport: ({ scale }: { scale: number }) => ({ width: 600 * scale, height: 800 * scale }),
          render: () => ({ promise: Promise.resolve() }),
          cleanup: pageCleanup,
        }),
        destroy: vi.fn(),
      }),
    });

    const h = await bootApp();
    h.bootReady();

    h.els['file-input'].files = [makeFakeFile('symphony_packet.pdf', 'application/pdf')];
    h.els['file-input'].dispatchEvent({ type: 'change', target: h.els['file-input'] });
    await waitUntil(() => !h.els['pdf-thumbs'].classList.contains('hidden'));

    expect(h.els['pdf-thumbs'].classList.contains('hidden')).toBe(false);
    const thumbBtns = h.els['pdf-thumbs'].querySelectorAll('.pdf-thumb');
    expect(thumbBtns).toHaveLength(24);
    expect(h.els['pdf-thumbs'].children[24].textContent).toContain('+2 more pages');
    expect(pageCleanup).toHaveBeenCalled();

    // Navigate to page 2 thumbnail
    thumbBtns[1].click();
    expect(thumbBtns[1].classList.contains('active')).toBe(true);
    expect(thumbBtns[0].classList.contains('active')).toBe(false);
    expect(h.els['preview-img'].src).toContain('CANVAS_');

    // Now load a crisp 2-page PDF and run full multi-page conversion + packet splitting
    globalThis.__smcPdfJsMock!.getDocumentImpl = () => ({
      promise: Promise.resolve({
        numPages: 2,
        getPage: async () => ({
          rotate: 0,
          getViewport: ({ scale }: { scale: number }) => ({ width: 600 * scale, height: 800 * scale }),
          render: () => ({ promise: Promise.resolve() }),
          cleanup: vi.fn(),
        }),
        destroy: vi.fn(),
      }),
    });

    h.els['file-input'].files = [makeFakeFile('two_part_packet.pdf', 'application/pdf')];
    h.els['file-input'].dispatchEvent({ type: 'change', target: h.els['file-input'] });
    await waitUntil(() => h.getResult().pdfPageCount === 2 && !h.els['btn-convert'].disabled);

    expect(h.getResult().pdfPageCount).toBe(2);
    h.els['btn-convert'].click();
    await waitUntil(() => h.latestWorker().postedMessages.some((m) => m.msg.type === 'recognize-page'));

    const w = h.latestWorker();
    const rec1 = w.postedMessages.find((m) => m.msg.type === 'recognize-page')!.msg;
    w.emitMessage({
      type: 'page-done',
      requestId: rec1.requestId,
      bekern: '<schema:full> clef-G-2 quarter C 4 bar-light-heavy',
      tokens: 10,
      systems: 1,
      decodeMs: 200,
      tailState: ['clef-G-2'],
      ocr_regions: [{ cls: 'title', text: 'Piece 1' }],
    });
    await flushMicrotasks(15);

    const rec2 = w.postedMessages.filter((m) => m.msg.type === 'recognize-page')[1].msg;
    expect(rec2.prevTailState).toEqual(['clef-G-2']);
    w.emitMessage({
      type: 'page-done',
      requestId: rec2.requestId,
      bekern: '<schema:full> clef-F-4 quarter F 3 bar',
      tokens: 8,
      systems: 1,
      decodeMs: 180,
      ocr_regions: [{ cls: 'title', text: 'Piece 2' }],
    });
    await flushMicrotasks(15);

    const splitPost = w.postedMessages.find((m) => m.msg.type === 'split-packet-pages')!.msg;
    expect(splitPost.pages).toHaveLength(2);
    w.emitMessage({
      type: 'split-packet-done',
      requestId: splitPost.requestId,
      result: {
        documents: [
          { title: 'Piece 1', pages: [0], ocr_regions: [{ cls: 'title', text: 'Piece 1' }] },
          { title: 'Piece 2', pages: [1], ocr_regions: [{ cls: 'title', text: 'Piece 2' }] },
        ],
      },
    });
    await flushMicrotasks(15);

    const compPost = w.postedMessages.find((m) => m.msg.type === 'compile')!.msg;
    w.emitMessage({
      type: 'compile-done',
      requestId: compPost.requestId,
      msczBuffer: new Uint8Array([0x50, 0x4b, 0x03, 0x04]).buffer,
      musicXml: '<score-partwise version="3.1"></score-partwise>',
    });
    await flushMicrotasks(15);

    expect(h.getResult().packetDocumentsCount).toBe(2);
    expect(h.els['ocr-json-size'].textContent).toContain('2 split documents');
    expect(h.els['status-text'].textContent).toContain('across 2 PDF pages');
  });
});

// ===========================================================================
// 7. Combine Parts -> Full Score Mode
// ===========================================================================

describe('Combine Parts -> Full Score mode', () => {
  it('switches modes, manages parts list (add/rename/reorder/remove), and combines parts into one .mscz', async () => {
    const h = await bootApp();
    h.bootReady();

    h.els['mode-combine-btn'].click();
    expect(h.els['mode-combine-btn'].getAttribute('aria-selected')).toBe('true');
    expect(h.els['combine-mode-panel'].classList.contains('hidden')).toBe(false);
    expect(h.els['single-mode-panel'].classList.contains('hidden')).toBe(true);

    const partsClickSpy = vi.spyOn(h.els['parts-file-input'], 'click');
    h.els['parts-drop-zone'].click();
    h.els['parts-drop-zone'].dispatchEvent({ type: 'keydown', key: ' ' });
    expect(partsClickSpy).toHaveBeenCalledTimes(2);

    h.els['parts-drop-zone'].dispatchEvent({ type: 'dragover' });
    expect(h.els['parts-drop-zone'].classList.contains('drag-over')).toBe(true);
    h.els['parts-drop-zone'].dispatchEvent({ type: 'dragleave' });
    expect(h.els['parts-drop-zone'].classList.contains('drag-over')).toBe(false);

    // Drop 2 image parts + 1 PDF part + 1 unsupported file
    h.els['parts-drop-zone'].dispatchEvent({
      type: 'drop',
      dataTransfer: {
        files: [
          makeFakeFile('01_Violin.png', 'image/png'),
          makeFakeFile('02_Cello.png', 'image/png'),
          makeFakeFile('03_Flute.pdf', 'application/pdf'),
          makeFakeFile('readme.md', 'text/markdown'),
        ],
      },
    });
    await waitUntil(() => h.els['parts-list'].children.length === 3 && !h.els['btn-convert'].disabled);

    expect(h.els['alert-banner'].textContent).toContain('Skipped "readme.md"');
    expect(h.els['score-title'].value).toBe('Combined Full Score');
    expect(h.els['btn-convert'].disabled).toBe(false);
    expect(h.els['btn-convert'].textContent).toBe('Convert & Combine 3 Parts (.mscz)');

    let rows = h.els['parts-list'].children;
    expect(rows).toHaveLength(3);

    // Rename part 1 and reorder part 2 up, then remove part 3 (Flute)
    const nameInput = rows[0].children[1];
    nameInput.value = 'Solo Violin';
    nameInput.dispatchEvent({ type: 'input' });

    const row1Actions = rows[1].children[3];
    row1Actions.children[0].click(); // Move Cello up -> now index 0
    rows = h.els['parts-list'].children;
    expect(rows[0].children[1].value).toBe('Cello');

    const row0Actions = rows[0].children[3];
    row0Actions.children[1].click(); // Move Cello back down -> index 1
    rows = h.els['parts-list'].children;
    expect(rows[0].children[1].value).toBe('Solo Violin');

    rows[2].children[3].children[2].click(); // Remove Flute PDF
    expect(h.els['parts-list'].children).toHaveLength(2);

    // Run Combine Parts conversion
    h.els['btn-convert'].click();
    await flushMicrotasks(10);

    const w = h.latestWorker();
    const recP1 = w.postedMessages.find((m) => m.msg.type === 'recognize-page')!.msg;
    w.emitMessage({
      type: 'page-done',
      requestId: recP1.requestId,
      bekern: 'clef-G-2 quarter G 4 bar',
      tokens: 12,
      systems: 1,
      decodeMs: 120,
    });
    await flushMicrotasks(10);

    const compP1 = w.postedMessages.find((m) => m.msg.type === 'compile')!.msg;
    expect(compP1.title).toBe('Solo Violin');
    w.emitMessage({
      type: 'compile-done',
      requestId: compP1.requestId,
      musicXml: '<score-partwise version="3.1"><part-list><score-part id="P1"><part-name>Solo Violin</part-name></score-part></part-list><part id="P1"><measure number="1"><attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes><note><rest/><duration>4</duration></note></measure></part></score-partwise>',
      msczBuffer: new Uint8Array([1]).buffer,
    });
    await flushMicrotasks(10);

    // Part 2 (Cello) returns empty -> skipped cleanly
    const recP2 = w.postedMessages.filter((m) => m.msg.type === 'recognize-page')[1].msg;
    w.emitMessage({
      type: 'page-done',
      requestId: recP2.requestId,
      bekern: '',
      tokens: 0,
      systems: 0,
      decodeMs: 30,
    });
    await flushMicrotasks(10);

    const packPost = w.postedMessages.find((m) => m.msg.type === 'compile-musicxml')!.msg;
    expect(packPost.title).toBe('Combined Full Score');
    w.emitMessage({
      type: 'compile-done',
      requestId: packPost.requestId,
      msczBuffer: new Uint8Array([0x50, 0x4b, 0x03, 0x04, 9, 9]).buffer,
    });
    await flushMicrotasks(10);

    // Both before and after fixing the latent ReferenceError (`hasOcrStats` in app.js:1918),
    // the combined MusicXML + .mscz packing and download enablement succeed:
    expect(h.els['btn-download-mscz'].disabled).toBe(false);
    expect(h.els['btn-download-xml'].disabled).toBe(false);
    expect(h.getResult().msczLength).toBe(6);
    expect(h.els['mscz-size'].textContent).toContain('Full score (1 parts, 1 staves)');
    expect(['Done', 'Error']).toContain(h.els['status-pill'].textContent);

    // Switch back to single mode
    h.els['mode-single-btn'].click();
    expect(h.els['single-mode-panel'].classList.contains('hidden')).toBe(false);
  });

  it('handles unreadable part files and empty combined parts gracefully', async () => {
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    const h = await bootApp();
    h.bootReady();
    h.els['mode-combine-btn'].click();

    h.els['parts-file-input'].files = [
      makeFakeFile('unreadable.png', 'image/png'),
      makeFakeFile('valid.png', 'image/png'),
    ];
    h.els['parts-file-input'].dispatchEvent({ type: 'change', target: h.els['parts-file-input'] });
    await flushMicrotasks(15);

    expect(h.els['alert-banner'].textContent).toContain('Could not load "unreadable.png"');
    expect(h.els['parts-list'].children).toHaveLength(1);
    expect(errSpy).toHaveBeenCalled();

    // All parts empty -> No Music
    h.els['btn-convert'].click();
    await flushMicrotasks(10);
    const rec = h.latestWorker().postedMessages.find((m) => m.msg.type === 'recognize-page')!.msg;
    h.latestWorker().emitMessage({ type: 'page-done', requestId: rec.requestId, bekern: '', tokens: 0, systems: 0 });
    await flushMicrotasks(10);
    expect(h.els['status-pill'].textContent).toBe('No Music');

    // Cancel during combine-parts conversion
    h.els['btn-convert'].click();
    await flushMicrotasks(10);
    const recCancel = h.latestWorker().postedMessages.filter((m) => m.msg.type === 'recognize-page')[1].msg;
    h.els['btn-cancel'].click();
    h.latestWorker().emitMessage({ type: 'cancelled', requestId: recCancel.requestId });
    await flushMicrotasks(10);
    expect(h.els['status-pill'].textContent).toBe('Cancelled');
  });

  it('covers 270-deg rotation, MB byte formatting, packet-splitter fallback warning, and running-state UI guards', async () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    globalThis.__smcPdfJsMock!.getDocumentImpl = () => ({
      promise: Promise.resolve({
        numPages: 2,
        getPage: async () => ({
          rotate: 90,
          getViewport: ({ scale }: { scale: number }) => ({ width: 500 * scale, height: 700 * scale }),
          render: () => ({ promise: Promise.resolve() }),
          cleanup: vi.fn(),
        }),
        destroy: vi.fn(),
      }),
    });

    const h = await bootApp();
    h.bootReady();

    // No-op clicks when state is empty
    h.els['btn-copy-bekern'].click();
    h.els['btn-download-mscz'].click();
    h.els['btn-download-xml'].click();
    h.els['btn-download-ocr-json'].click();
    expect(h.createdAnchors).toHaveLength(0);

    // Load 2-page PDF, rotate 270 deg (1x CCW), start conversion, verify running guards
    h.els['file-input'].files = [makeFakeFile('rotated.pdf', 'application/pdf')];
    h.els['file-input'].dispatchEvent({ type: 'change', target: h.els['file-input'] });
    await waitUntil(() => h.getResult().pdfPageCount === 2 && !h.els['btn-convert'].disabled);

    h.els['btn-rotate-ccw'].click();
    expect(h.els['rotation-pill'].textContent).toBe('270°');

    h.els['btn-convert'].click();
    await waitUntil(() => h.latestWorker().postedMessages.some((m) => m.msg.type === 'recognize-page'));

    // Running guards ignore UI actions while conversion is active
    h.els['btn-rotate-cw'].click();
    expect(h.els['rotation-pill'].textContent).toBe('270°');
    h.els['mode-combine-btn'].click();
    expect(h.els['combine-mode-panel'].classList.contains('hidden')).toBe(true);
    h.els['btn-recompile'].click();
    h.els['btn-sample-bekern'].click();

    const w = h.latestWorker();
    const rec1 = w.postedMessages.find((m) => m.msg.type === 'recognize-page')!.msg;
    w.emitMessage({ type: 'page-done', requestId: rec1.requestId, bekern: 'quarter C 4 bar', tokens: 4, systems: 1, decodeMs: 50 });
    await flushMicrotasks(15);
    const rec2 = w.postedMessages.filter((m) => m.msg.type === 'recognize-page')[1].msg;
    w.emitMessage({ type: 'page-done', requestId: rec2.requestId, bekern: 'quarter D 4 bar', tokens: 4, systems: 1, decodeMs: 50 });
    await flushMicrotasks(15);

    // Reject split-packet-pages -> logs warning and continues cleanly to compile
    const splitPost = w.postedMessages.find((m) => m.msg.type === 'split-packet-pages')!.msg;
    w.emitMessage({ type: 'error', requestId: splitPost.requestId, message: 'Splitter disabled' });
    await flushMicrotasks(15);
    expect(warnSpy).toHaveBeenCalled();

    const compPost = w.postedMessages.find((m) => m.msg.type === 'compile')!.msg;
    w.emitMessage({
      type: 'compile-done',
      requestId: compPost.requestId,
      msczBuffer: new Uint8Array(1024 * 1024 + 512).buffer,
      musicXml: '<score-partwise version="3.1"/>',
    });
    await flushMicrotasks(15);
    expect(h.els['mscz-size'].textContent).toContain('1.00 MB');
  });
});

// ===========================================================================
// 8. Sample Score, Recompile, Copy Tokens, Downloads & Settings Toggles
// ===========================================================================

describe('Sample score, recompile, copy tokens, downloads, and settings toggles', () => {
  it('loads WASM sample, recompiles edited bekern+, copies tokens (with clipboard fallback), and downloads .mscz / .musicxml / OCR JSON', async () => {
    vi.useFakeTimers();
    const h = await bootApp();
    h.bootReady();

    // Sample button
    h.els['btn-sample-bekern'].click();
    await flushMicrotasks();

    const w = h.latestWorker();
    const sampleCompile = w.postedMessages.find((m) => m.msg.type === 'compile')!.msg;
    expect(h.els['bekern-details'].open).toBe(true);
    expect(h.els['score-title'].value).toBe('WASM Sample Melody');

    w.emitMessage({
      type: 'compile-done',
      requestId: sampleCompile.requestId,
      msczBuffer: new Uint8Array([0x50, 0x4b, 0x03, 0x04]).buffer,
      musicXml: '<score-partwise version="3.1"/>',
    });
    await flushMicrotasks();
    expect(h.els['status-pill'].textContent).toBe('WASM Ready');

    // Recompile empty warns
    h.els['bekern-text'].value = '   ';
    h.els['btn-recompile'].click();
    await flushMicrotasks();
    expect(h.els['alert-banner'].textContent).toContain('Enter or generate bekern+ tokens first');

    // Recompile valid
    h.els['bekern-text'].value = 'clef-G-2 quarter C 4 bar';
    h.els['btn-recompile'].click();
    await flushMicrotasks();
    const recomp = w.postedMessages.filter((m) => m.msg.type === 'compile')[1].msg;
    w.emitMessage({
      type: 'compile-done',
      requestId: recomp.requestId,
      msczBuffer: new Uint8Array([1, 2, 3, 4]).buffer,
      musicXml: '<score-partwise version="3.1"><work/></score-partwise>',
    });
    await flushMicrotasks();
    expect(h.els['status-pill'].textContent).toBe('Compiled');

    // Copy tokens via navigator.clipboard + auto-dismiss alert after 2s
    h.els['btn-copy-bekern'].click();
    await flushMicrotasks();
    expect(h.clipboardWriteMock).toHaveBeenCalledWith('clef-G-2 quarter C 4 bar');
    expect(h.els['alert-banner'].textContent).toContain('Copied bekern+ tokens');
    vi.advanceTimersByTime(2000);
    expect(h.els['alert-banner'].classList.contains('hidden')).toBe(true);

    // Download .mscz and .musicxml + verify revokeObjectURL after 60s
    h.els['btn-download-mscz'].click();
    h.els['btn-download-xml'].click();
    expect(h.createdAnchors).toHaveLength(2);
    expect(h.createdAnchors[0].download).toBe('sheet-music.mscz');
    expect(h.createdAnchors[1].download).toBe('sheet-music.musicxml');

    vi.advanceTimersByTime(60_000);
    expect(h.revokedObjectUrls.length).toBeGreaterThanOrEqual(2);
  });

  it('falls back to document.execCommand("copy") when clipboard API rejects and updates stat pills on checkbox toggles', async () => {
    const h = await bootApp({ clipboardReject: true });
    h.els['bekern-text'].value = 'quarter D 4 bar';
    h.els['btn-copy-bekern'].click();
    await flushMicrotasks();

    expect(h.els['bekern-text'].selected).toBe(true);
    expect(h.execCommandMock).toHaveBeenCalledWith('copy');

    // Settings checkbox toggles update localStorage and stat labels
    h.els['chk-browser-ocr'].checked = false;
    h.els['chk-browser-ocr'].dispatchEvent({ type: 'change' });
    expect(h.els['stat-ocr'].textContent).toBe('Off');
    expect(h.localStorageData.get('omr_browser_ocr')).toBe('0');

    h.els['chk-two-gear'].checked = true;
    h.els['chk-two-gear'].dispatchEvent({ type: 'change' });
    expect(h.els['stat-two-gear'].textContent).toBe('—');
    expect(h.localStorageData.get('omr_two_gear')).toBe('1');

    h.els['chk-bar-repair'].checked = false;
    h.els['chk-bar-repair'].dispatchEvent({ type: 'change' });
    expect(h.els['stat-bar-repair'].textContent).toBe('Off');
    expect(h.localStorageData.get('omr_bar_repair')).toBe('0');

    h.els['chk-dewarp'].checked = true;
    h.els['chk-dewarp'].dispatchEvent({ type: 'change' });
    expect(h.localStorageData.get('omr_dewarp')).toBe('1');
  });

  it('downloads OCR regions JSON when ocr_regions are present', async () => {
    const h = await bootApp();
    h.bootReady();

    h.els['file-input'].files = [makeFakeFile('my_piece.png', 'image/png')];
    h.els['file-input'].dispatchEvent({ type: 'change', target: h.els['file-input'] });
    await flushMicrotasks();

    h.els['btn-convert'].click();
    await flushMicrotasks();

    const w = h.latestWorker();
    const rec = w.postedMessages.find((m) => m.msg.type === 'recognize-page')!.msg;
    w.emitMessage({
      type: 'page-done',
      requestId: rec.requestId,
      bekern: '',
      tokens: 0,
      systems: 0,
      ocr_regions: [{ cls: 'title', text: 'My Piece' }],
      prose_boxes: [{ cls: 'title', bbox: [0, 0, 50, 20] }],
    });
    await flushMicrotasks();

    h.els['btn-download-ocr-json'].click();
    expect(h.createdAnchors).toHaveLength(1);
    expect(h.createdAnchors[0].download).toBe('my_piece_ocr_regions.json');
  });
});

// ===========================================================================
// 9. Coverage Polish: Edge Branches, Stale Loads, PDF Combine & DOM Guards
// ===========================================================================

describe('Edge branches, stale loads, PDF combine progress, and null DOM guards', () => {
  it('rejects pending requests on worker restart and swallows fetch(/__log) network rejection', async () => {
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    const h = await bootApp({ hasSendBeacon: false, fetchReject: true });
    await flushMicrotasks();
    expect(h.fetchCalls.length).toBeGreaterThanOrEqual(1);

    h.bootReady();
    // Start a pending sample compile request without resolving it, then restart worker via precision-picker
    h.els['btn-sample-bekern'].click();
    await flushMicrotasks();
    expect(h.latestWorker().postedMessages.some((m) => m.msg.type === 'compile')).toBe(true);

    h.els['precision-picker'].value = 'cpu';
    h.els['precision-picker'].dispatchEvent({ type: 'change' });
    await flushMicrotasks();

    expect(h.workers).toHaveLength(2);
    expect(errSpy).toHaveBeenCalled();
  });

  it('exercises PDF autoRotate, dewarp, stale-load cancellation, and image stale-load cancellation', async () => {
    let resolveDelayedPdf!: (doc: MockPdfDocument) => void;
    const delayedDestroy = vi.fn();
    globalThis.__smcPdfJsMock!.getDocumentImpl = () => ({
      promise: new Promise<MockPdfDocument>((res) => {
        resolveDelayedPdf = res;
      }),
    });

    const h = await bootApp({ search: '?auto_rotate=1&dewarp=1' });
    h.bootReady();

    // 1) Start loading PDF, wait until getDocument() is invoked, then supersede it with an image
    h.els['file-input'].files = [makeFakeFile('slow.pdf', 'application/pdf')];
    h.els['file-input'].dispatchEvent({ type: 'change', target: h.els['file-input'] });
    await waitUntil(() => typeof resolveDelayedPdf === 'function');

    h.els['file-input'].files = [makeFakeFile('fast1.png', 'image/png')];
    h.els['file-input'].dispatchEvent({ type: 'change', target: h.els['file-input'] });
    // Immediately supersede fast1.png with fast2.png before MockImage onload microtask fires
    h.els['file-input'].files = [makeFakeFile('fast2.png', 'image/png')];
    h.els['file-input'].dispatchEvent({ type: 'change', target: h.els['file-input'] });
    // Resolve delayed PDF now -> should be destroyed because seq !== state.loadSeq
    resolveDelayedPdf({
      numPages: 1,
      getPage: async () => ({
        rotate: 0,
        getViewport: ({ scale }: { scale: number }) => ({ width: 500 * scale, height: 700 * scale }),
        render: () => ({ promise: Promise.resolve() }),
        cleanup: vi.fn(),
      }),
      destroy: delayedDestroy,
    });
    await flushMicrotasks(15);
    expect(delayedDestroy).toHaveBeenCalled();
    expect(h.getResult().inputKind).toBe('image');

    // Supersede corrupt.png before its onerror fires -> covers stale onerror guard
    h.els['file-input'].files = [makeFakeFile('corrupt.png', 'image/png')];
    h.els['file-input'].dispatchEvent({ type: 'change', target: h.els['file-input'] });
    h.els['file-input'].files = [makeFakeFile('fast3.png', 'image/png')];
    h.els['file-input'].dispatchEvent({ type: 'change', target: h.els['file-input'] });
    await flushMicrotasks(15);
    expect(h.getResult().inputKind).toBe('image');

    // 2) Load a sideways PDF page and convert with autoRotate + dewarp enabled
    globalThis.__smcPdfJsMock!.getDocumentImpl = () => ({
      promise: Promise.resolve({
        numPages: 1,
        getPage: async () => ({
          rotate: 0,
          getViewport: ({ scale }: { scale: number }) => ({ width: 600 * scale, height: 800 * scale }),
          render: () => ({ promise: Promise.resolve() }),
          cleanup: vi.fn(),
        }),
        destroy: vi.fn(),
      }),
    });
    const workCanvas = h.els['work-canvas'] as unknown as MockCanvasElement;
    workCanvas.pixelProvider = (wPx, hPx) => makeSyntheticVerticalStaffPixels(wPx, hPx);

    h.els['file-input'].files = [makeFakeFile('sideways_pdf.pdf', 'application/pdf')];
    h.els['file-input'].dispatchEvent({ type: 'change', target: h.els['file-input'] });
    await waitUntil(() => h.getResult().pdfPageCount === 1 && !h.els['btn-convert'].disabled);

    h.els['btn-convert'].click();
    await waitUntil(() => h.latestWorker().postedMessages.some((m) => m.msg.type === 'recognize-page'));
    expect(h.els['rotation-pill'].textContent).toBe('90° CW (auto)');

    const w = h.latestWorker();
    const rec = w.postedMessages.find((m) => m.msg.type === 'recognize-page')!.msg;
    // Also check G1 with non-finite effectiveSp + missing ocrStats/barRepairStats + 2 KB compile output
    h.els['chk-two-gear'].checked = true;
    h.els['chk-two-gear'].dispatchEvent({ type: 'change' });
    w.emitMessage({
      type: 'page-done',
      requestId: rec.requestId,
      bekern: 'quarter C 4 bar',
      tokens: 4,
      systems: 1,
      decodeMs: 50,
      twoGearStats: { gear: 1, effectiveSp: Number.NaN },
    });
    await flushMicrotasks(15);

    const comp = w.postedMessages.find((m) => m.msg.type === 'compile')!.msg;
    w.emitMessage({
      type: 'compile-done',
      requestId: comp.requestId,
      msczBuffer: new Uint8Array(2048).buffer,
      musicXml: '<score-partwise version="3.1"/>',
    });
    await flushMicrotasks(15);

    expect(h.els['stat-ocr'].textContent).toBe('—');
    expect(h.els['stat-two-gear'].textContent).toBe('G1 (sp=?)');
    expect(h.els['stat-bar-repair'].textContent).toBe('—');
    expect(h.els['mscz-size'].textContent).toContain('2.0 KB');
  });

  it('exercises Combine Parts with PDF pages, progress callbacks, Off stats, droppedMeasures, and compile-musicxml error', async () => {
    vi.useFakeTimers();
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});

    globalThis.__smcPdfJsMock!.getDocumentImpl = () => ({
      promise: Promise.resolve({
        numPages: 2,
        getPage: async () => ({
          rotate: 0,
          getViewport: ({ scale }: { scale: number }) => ({ width: 500 * scale, height: 700 * scale }),
          render: () => ({ promise: Promise.resolve() }),
          cleanup: vi.fn(),
        }),
        destroy: vi.fn(),
      }),
    });

    const h = await bootApp();
    h.bootReady();
    h.els['mode-combine-btn'].click();

    // Test Enter key on partsDropZone and non-string FileReader.result rejection
    const partsClickSpy = vi.spyOn(h.els['parts-file-input'], 'click');
    h.els['parts-drop-zone'].dispatchEvent({ type: 'keydown', key: 'Enter' });
    expect(partsClickSpy).toHaveBeenCalledTimes(1);

    h.els['parts-file-input'].files = [
      makeFakeFile('nonstring.png', 'image/png'),
      makeFakeFile('01_Horn.pdf', 'application/pdf'),
    ];
    h.els['parts-file-input'].dispatchEvent({ type: 'change', target: h.els['parts-file-input'] });
    for (let i = 0; i < 40 && h.els['parts-list'].children.length < 1; i++) {
      await flushMicrotasks(5);
      vi.advanceTimersByTime(5);
    }
    expect(h.els['alert-banner'].textContent).toContain('as data URL');
    expect(h.els['parts-list'].children).toHaveLength(1);

    // Switch to single and back to combine with non-empty parts (covers setConversionMode imgMeta update)
    h.els['mode-single-btn'].click();
    h.els['mode-combine-btn'].click();
    expect(h.els['img-meta'].textContent).toBe('1 part · 2 pages');

    // Disable OCR, Two-Gear, Bar-Repair -> covers 'Off' branches in runCombinePartsConversion
    h.els['chk-browser-ocr'].checked = false;
    h.els['chk-browser-ocr'].dispatchEvent({ type: 'change' });
    h.els['chk-bar-repair'].checked = false;
    h.els['chk-bar-repair'].dispatchEvent({ type: 'change' });

    h.els['btn-convert'].click();
    await flushMicrotasks(15);

    vi.advanceTimersByTime(250);
    expect(h.els['stat-elapsed'].textContent).not.toBe('0.0 s');

    const w = h.latestWorker();
    const rec1 = w.postedMessages.find((m) => m.msg.type === 'recognize-page')!.msg;
    w.emitMessage({ type: 'progress', requestId: rec1.requestId, pct: 25, stage: 'encoding', tokens: 0, systems: 0, tokPerSec: 0 });
    expect(h.els['status-text'].textContent).toContain('Encoding');
    w.emitMessage({ type: 'progress', requestId: rec1.requestId, pct: 60, stage: 'decoding', tokens: 5, systems: 1, tokPerSec: 20 });
    expect(h.els['status-text'].textContent).toContain('Decoding system');
    w.emitMessage({ type: 'page-done', requestId: rec1.requestId, bekern: 'clef-G-2 quarter C 4 bar', tokens: 5, systems: 1, decodeMs: 50 });
    await flushMicrotasks(15);

    const rec2 = w.postedMessages.filter((m) => m.msg.type === 'recognize-page')[1].msg;
    w.emitMessage({ type: 'page-done', requestId: rec2.requestId, bekern: 'quarter D 4 bar', tokens: 4, systems: 1, decodeMs: 40 });
    await flushMicrotasks(15);

    const comp1 = w.postedMessages.find((m) => m.msg.type === 'compile')!.msg;
    w.emitMessage({
      type: 'compile-done',
      requestId: comp1.requestId,
      droppedMeasures: 2,
      musicXml: '<score-partwise version="3.1"><part-list><score-part id="P1"><part-name>Horn</part-name></score-part></part-list><part id="P1"><measure number="1"><attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes><note><rest/><duration>4</duration></note></measure></part></score-partwise>',
      msczBuffer: new Uint8Array([1]).buffer,
    });
    await flushMicrotasks(15);

    const packPost = w.postedMessages.find((m) => m.msg.type === 'compile-musicxml')!.msg;
    w.emitMessage({
      type: 'compile-done',
      requestId: packPost.requestId,
      msczBuffer: new Uint8Array([0x50, 0x4b, 0x03, 0x04]).buffer,
    });
    await flushMicrotasks(15);

    expect(h.els['mscz-size'].textContent).toContain('2 malformed measure(s) dropped');
    expect(h.els['stat-ocr'].textContent).toBe('Off');
    expect(h.els['stat-two-gear'].textContent).toBe('Off');
    expect(h.els['stat-bar-repair'].textContent).toBe('Off');
    expect(h.els['status-pill'].textContent).toBe('Done');

    // Second combine run: reject compile-musicxml -> covers catch block in runCombinePartsConversion
    h.els['btn-convert'].click();
    await flushMicrotasks(15);
    const r2p1 = w.postedMessages.filter((m) => m.msg.type === 'recognize-page')[2].msg;
    w.emitMessage({ type: 'page-done', requestId: r2p1.requestId, bekern: 'quarter E 4 bar', tokens: 4, systems: 1, decodeMs: 20 });
    await flushMicrotasks(15);
    const r2p2 = w.postedMessages.filter((m) => m.msg.type === 'recognize-page')[3].msg;
    w.emitMessage({ type: 'page-done', requestId: r2p2.requestId, bekern: 'quarter F 4 bar', tokens: 4, systems: 1, decodeMs: 20 });
    await flushMicrotasks(15);
    const c2 = w.postedMessages.filter((m) => m.msg.type === 'compile')[1].msg;
    w.emitMessage({
      type: 'compile-done',
      requestId: c2.requestId,
      musicXml: '<score-partwise version="3.1"><part-list><score-part id="P1"><part-name>Horn</part-name></score-part></part-list><part id="P1"><measure number="1"><attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes><note><rest/><duration>4</duration></note></measure></part></score-partwise>',
      msczBuffer: new Uint8Array([1]).buffer,
    });
    await flushMicrotasks(15);
    const packFail = w.postedMessages.filter((m) => m.msg.type === 'compile-musicxml')[1].msg;
    w.emitMessage({ type: 'compile-error', requestId: packFail.requestId, message: 'Pack failed' });
    await flushMicrotasks(15);

    expect(h.els['status-pill'].textContent).toBe('Error');
    expect(h.els['alert-banner'].textContent).toContain('Combine parts failed: Pack failed');
    expect(errSpy).toHaveBeenCalled();
  });

  it('guards against missing DOM elements without throwing on boot or status updates', async () => {
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    const hMin = await bootApp({
      omitDomIds: ['alert-banner', 'progress-track', 'work-canvas', 'badge-wasm', 'pdf-thumbs'],
    });
    hMin.bootReady();
    // Loading and trying to convert without work-canvas hits 'Work canvas element missing' cleanly
    hMin.els['file-input'].files = [makeFakeFile('no_canvas.png', 'image/png')];
    hMin.els['file-input'].dispatchEvent({ type: 'change', target: hMin.els['file-input'] });
    await flushMicrotasks();
    hMin.els['btn-convert'].click();
    await flushMicrotasks();
    expect(errSpy).toHaveBeenCalled();

    // Missing btn-convert guard on boot
    await bootApp({ omitDomIds: ['btn-convert'] });

    // Confirm remove part works down to 0 parts in combine mode (hides imgMeta)
    const h = await bootApp();
    h.bootReady();
    h.els['mode-combine-btn'].click();
    h.els['parts-file-input'].files = [makeFakeFile('only.png', 'image/png')];
    h.els['parts-file-input'].dispatchEvent({ type: 'change', target: h.els['parts-file-input'] });
    await waitUntil(() => h.els['parts-list'].children.length === 1);
    h.els['parts-list'].children[0].children[3].children[2].click();
    expect(h.els['parts-list'].children).toHaveLength(0);
    expect(h.els['img-meta'].classList.contains('hidden')).toBe(true);
  });

  it('covers 180/270-deg image rotation, worker null/unknown-id paths, corrupt part image, empty drops, and mid-page cancel', async () => {
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const h = await bootApp();
    h.bootReady();

    // BigInt console.warn exercises JSON.stringify catch fallback in telemetry wrapper
    console.warn(1n);
    expect(warnSpy).toHaveBeenCalled();

    // Unknown requestId messages in worker.onmessage are safely ignored
    const w0 = h.latestWorker();
    w0.emitMessage({ type: 'progress', requestId: 99999, pct: 10 });
    w0.emitMessage({ type: 'page-done', requestId: 99999 });
    w0.emitMessage({ type: 'cancelled', requestId: 99999 });
    w0.emitMessage({ type: 'error', requestId: 99999, message: 'ignored' });
    w0.emitMessage({ type: 'unknown-type' });

    // models-ready edge variants (empty precision defaults to fp16 + default mtpK, fp32 webgpu, fp32 wasm)
    w0.emitMessage({ type: 'models-ready', backend: 'webgpu', precision: '', useMtp: true, mtpK: 0 });
    expect(h.els['badge-backend'].textContent).toBe('ORT: WebGPU FP16 (MTP-4)');
    w0.emitMessage({ type: 'models-ready', backend: 'webgpu', precision: 'fp32', useMtp: true, mtpK: 0 });
    expect(h.els['badge-backend'].textContent).toBe('ORT: WebGPU (MTP-4)');
    w0.emitMessage({ type: 'models-ready', backend: 'wasm', precision: 'fp32', numThreads: 1 });
    expect(h.els['badge-backend'].textContent).toBe('ORT: WASM SIMD (1T)');
    w0.emitMessage({ type: 'models-ready', backend: 'webgpu' });

    // Empty file drops / empty file inputs / non-activation keydowns
    h.els['drop-zone'].dispatchEvent({ type: 'keydown', key: 'Tab' });
    h.els['drop-zone'].dispatchEvent({ type: 'drop', dataTransfer: { files: [] } });
    h.els['file-input'].files = [];
    h.els['file-input'].dispatchEvent({ type: 'change', target: h.els['file-input'] });
    h.els['camera-input'].files = [];
    h.els['camera-input'].dispatchEvent({ type: 'change', target: h.els['camera-input'] });

    // Image rotation 180 deg and 270 deg during runConversion (hits drawImageRotatedToCanvas 180 & 270 branches)
    h.els['file-input'].files = [makeFakeFile('rot_img.png', 'image/png')];
    h.els['file-input'].dispatchEvent({ type: 'change', target: h.els['file-input'] });
    await flushMicrotasks();

    h.els['btn-rotate-cw'].click();
    h.els['btn-rotate-cw'].click(); // 180 deg
    h.els['chk-browser-ocr'].checked = false;
    h.els['chk-browser-ocr'].dispatchEvent({ type: 'change' });
    h.els['chk-bar-repair'].checked = false;
    h.els['chk-bar-repair'].dispatchEvent({ type: 'change' });
    h.els['chk-two-gear'].checked = true;
    h.els['chk-two-gear'].dispatchEvent({ type: 'change' });

    h.els['btn-convert'].click();
    await flushMicrotasks();
    const rec180 = w0.postedMessages.find((m) => m.msg.type === 'recognize-page')!.msg;
    w0.emitMessage({
      type: 'page-done',
      requestId: rec180.requestId,
      bekern: 'quarter C 4 bar',
      tokens: 4,
      systems: 1,
      decodeMs: 40,
      confidence: {
        measures: [{ sys: 1, bar: 1, page: 1, level: 'amber', meanEntropy: 0.25 }],
        flagged: [{ sys: 1, bar: 1, page: 1, level: 'amber', meanEntropy: 0.25 }],
      },
    });
    await flushMicrotasks();
    const comp180 = w0.postedMessages.find((m) => m.msg.type === 'compile')!.msg;
    w0.emitMessage({
      type: 'compile-done',
      requestId: comp180.requestId,
      msczBuffer: new Uint8Array(64).buffer,
      musicXml: '<score-partwise version="3.1"/>',
    });
    await flushMicrotasks();
    expect(h.els['stat-ocr'].textContent).toBe('Off');
    expect(h.els['stat-two-gear'].textContent).toBe('—');
    expect(h.els['stat-bar-repair'].textContent).toBe('Off');
    expect(h.els['confidence-list'].children[0].textContent).toBe('Sys 1 · Bar 1 (H=0.25)');

    // 270 deg image conversion + cancel-requested-before-page-done branch
    h.els['btn-rotate-cw'].click(); // 270 deg
    h.els['btn-convert'].click();
    await flushMicrotasks();
    const rec270 = w0.postedMessages.filter((m) => m.msg.type === 'recognize-page')[1].msg;
    h.els['btn-cancel'].click();
    w0.emitMessage({ type: 'page-done', requestId: rec270.requestId, bekern: 'quarter D 4 bar', tokens: 4, systems: 1 });
    await flushMicrotasks();
    expect(h.els['status-pill'].textContent).toBe('Cancelled');

    // Combine mode: empty drops, Tab key, corrupt image part (img.onerror in loadImageElementFromFile), and mid-page cancel
    h.els['mode-combine-btn'].click();
    h.els['parts-drop-zone'].dispatchEvent({ type: 'keydown', key: 'Tab' });
    h.els['parts-drop-zone'].dispatchEvent({ type: 'drop', dataTransfer: { files: [] } });
    h.els['parts-file-input'].files = [];
    h.els['parts-file-input'].dispatchEvent({ type: 'change', target: h.els['parts-file-input'] });
    h.els['parts-file-input'].files = [
      makeFakeFile('corrupt.png', 'image/png'),
      makeFakeFile('good_part.png', 'image/png'),
    ];
    h.els['parts-file-input'].dispatchEvent({ type: 'change', target: h.els['parts-file-input'] });
    await waitUntil(() => h.els['parts-list'].children.length === 1);
    expect(h.els['alert-banner'].textContent).toContain('Failed to decode image corrupt.png');

    // Cancel combine-parts after page-done without cancelled flag
    h.els['btn-convert'].click();
    await flushMicrotasks();
    const recComb = w0.postedMessages.filter((m) => m.msg.type === 'recognize-page')[2].msg;
    h.els['btn-cancel'].click();
    w0.emitMessage({ type: 'page-done', requestId: recComb.requestId, bekern: 'quarter E 4 bar', tokens: 4, systems: 1 });
    await flushMicrotasks();
    expect(h.els['status-pill'].textContent).toBe('Cancelled');

    // Trigger worker.onerror (resets wasmReady & worker) then click sample-bekern -> hits '!state.wasmReady' guard
    w0.emitError('fatal');
    await flushMicrotasks();
    h.els['btn-sample-bekern'].click();
    await flushMicrotasks();
    expect(h.els['alert-banner'].textContent).toContain('mscz-rs WASM is not ready yet.');
    expect(errSpy).toHaveBeenCalled();
  });

  it('exercises optional-DOM null-guard branches across conversion, combine, and sample flows', async () => {
    const h = await bootApp({
      omitDomIds: [
        'stat-tokens', 'stat-systems', 'stat-speed', 'stat-elapsed',
        'stat-ocr', 'stat-two-gear', 'stat-bar-repair',
        'bekern-summary-meta', 'mscz-size', 'xml-size', 'ocr-json-size',
        'btn-download-mscz', 'btn-download-xml', 'btn-download-ocr-json',
        'confidence-details', 'confidence-pill', 'confidence-list',
        'img-meta', 'preview-img', 'drop-placeholder', 'score-title',
        'mode-single-btn', 'mode-combine-btn', 'single-mode-panel', 'combine-mode-panel',
        'single-file-label', 'single-camera-label', 'parts-add-label',
        'btn-rotate-ccw', 'btn-rotate-cw', 'rotation-pill', 'btn-cancel',
        'chk-auto-rotate', 'chk-dewarp', 'chk-browser-ocr', 'chk-two-gear', 'chk-bar-repair',
      ],
    });
    h.bootReady();

    // Image with .webp extension and no MIME type + empty stem
    h.els['file-input'].files = [makeFakeFile('.webp', '')];
    h.els['file-input'].dispatchEvent({ type: 'change', target: h.els['file-input'] });
    await flushMicrotasks();

    h.els['btn-convert'].click();
    await flushMicrotasks();

    const w = h.latestWorker();
    const rec = w.postedMessages.find((m) => m.msg.type === 'recognize-page')!.msg;
    w.emitMessage({ type: 'progress', requestId: rec.requestId, pct: 30, stage: 'decoding', tokens: 2, systems: 1, tokPerSec: 10 });
    w.emitMessage({ type: 'sys-progress', requestId: rec.requestId, pct: 60, completedSystem: 1, tokens: 3, systems: 1, tokPerSec: 10 });
    w.emitMessage({
      type: 'page-done',
      requestId: rec.requestId,
      bekern: 'quarter C 4 bar',
      tokens: 4,
      systems: 1,
      decodeMs: 20,
      ocr_regions: [{ cls: 'title', text: 'T' }],
      ocrStats: { spansFilled: 1, ocrMs: 5 },
      barRepairStats: { barsRepaired: 1, brokenFound: 1 },
      twoGearStats: { gear: 2, bandsRun: 1, effectiveSp: 9 },
    });
    await flushMicrotasks();

    const comp = w.postedMessages.find((m) => m.msg.type === 'compile')!.msg;
    w.emitMessage({
      type: 'compile-done',
      requestId: comp.requestId,
      msczBuffer: new Uint8Array([1, 2, 3]).buffer,
      musicXml: '<score-partwise version="3.1"/>',
    });
    await flushMicrotasks();
    expect(h.els['status-pill'].textContent).toBe('Done');

    // Empty 0-token compile with missing download/size DOM refs
    h.els['btn-convert'].click();
    await flushMicrotasks();
    const rec2 = w.postedMessages.filter((m) => m.msg.type === 'recognize-page')[1].msg;
    w.emitMessage({ type: 'page-done', requestId: rec2.requestId, bekern: '', tokens: 0, systems: 0, decodeMs: 10 });
    await flushMicrotasks();
    expect(h.els['status-pill'].textContent).toBe('No Music');

    // Sample compile with missing scoreTitle
    h.els['btn-sample-bekern'].click();
    await flushMicrotasks();
    const comp2 = w.postedMessages.filter((m) => m.msg.type === 'compile')[1].msg;
    w.emitMessage({
      type: 'compile-done',
      requestId: comp2.requestId,
      msczBuffer: new Uint8Array([1, 2, 3]).buffer,
      musicXml: '<score-partwise version="3.1"/>',
    });
    await flushMicrotasks();
    expect(h.els['status-pill'].textContent).toBe('WASM Ready');
  });
});
