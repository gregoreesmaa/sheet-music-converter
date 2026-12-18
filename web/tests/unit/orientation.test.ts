import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import {
  detectStaffOrientation,
  detectCanvasSideways,
  applyVerticalDewarpToRgba,
  dewarpCanvasVerticalStaff,
  stitchBekernFullPages,
  verticalStaffDewarpGrayscale,
} from '../../orientation.js';

function makeSyntheticStaffGray(w: number, h: number, { sideways = false } = {}): Uint8Array {
  const gray = new Uint8Array(w * h).fill(248);
  if (!sideways) {
    for (let s = 0; s < 4; s++) {
      const yBase = 40 + s * 65;
      for (let line = 0; line < 5; line++) {
        const y = yBase + line * 6;
        if (y >= h) continue;
        for (let x = 25; x < w - 25; x++) {
          gray[y * w + x] = 25;
        }
      }
    }
  } else {
    for (let s = 0; s < 4; s++) {
      const xBase = 40 + s * 65;
      for (let line = 0; line < 5; line++) {
        const x = xBase + line * 6;
        if (x >= w) continue;
        for (let y = 25; y < h - 25; y++) {
          gray[y * w + x] = 25;
        }
      }
    }
  }
  return gray;
}

function makeCurvedStaffRgba(w: number, h: number, amplitude = 7.0): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(w * h * 4).fill(248);
  for (let i = 0; i < w * h; i++) rgba[i * 4 + 3] = 255;
  for (let s = 0; s < 4; s++) {
    const yBase = 48 + s * 64;
    for (let line = 0; line < 5; line++) {
      for (let x = 20; x < w - 20; x++) {
        const dy = Math.round(amplitude * Math.sin((Math.PI * x) / w));
        const y = yBase + line * 6 + dy;
        if (y >= 0 && y < h) {
          const p = (y * w + x) * 4;
          rgba[p] = 20;
          rgba[p + 1] = 20;
          rgba[p + 2] = 20;
        }
      }
    }
  }
  return rgba;
}

describe('orientation.js', () => {
  const origDocument = (globalThis as any).document;
  const origImageData = (globalThis as any).ImageData;

  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    if (origDocument === undefined) {
      delete (globalThis as any).document;
    } else {
      (globalThis as any).document = origDocument;
    }
    if (origImageData === undefined) {
      delete (globalThis as any).ImageData;
    } else {
      (globalThis as any).ImageData = origImageData;
    }
  });

  it('re-exports verticalStaffDewarpGrayscale', () => {
    expect(verticalStaffDewarpGrayscale).toBeTypeOf('function');
  });

  describe('detectStaffOrientation', () => {
    it('returns default non-sideways result for invalid or undersized buffers', () => {
      const def = { isSideways: false, suggestedRotationCw: 0, ratio: 1.0, horizEnergy: 0, vertEnergy: 0, inkFrac: 0 };
      expect(detectStaffOrientation(null as unknown as Uint8Array, 100, 100)).toEqual(def);
      expect(detectStaffOrientation(new Uint8Array(100), 100, 100)).toEqual(def);
      expect(detectStaffOrientation(new Uint8Array(15 * 100).fill(255), 15, 100)).toEqual(def);
      expect(detectStaffOrientation(new Uint8Array(100 * 15).fill(255), 100, 15)).toEqual(def);
      expect(detectStaffOrientation(new Uint8Array(100), 0, 0)).toEqual(def);
    });

    it('detects upright horizontal staves as not sideways', () => {
      const res = detectStaffOrientation(makeSyntheticStaffGray(400, 300, { sideways: false }), 400, 300);
      expect(res.isSideways).toBe(false);
      expect(res.suggestedRotationCw).toBe(0);
      expect(res.horizEnergy).toBeGreaterThan(res.vertEnergy);
    });

    it('detects vertical sideways staves and recommends 90 deg CW rotation', () => {
      const res = detectStaffOrientation(makeSyntheticStaffGray(300, 400, { sideways: true }), 300, 400);
      expect(res.isSideways).toBe(true);
      expect(res.suggestedRotationCw).toBe(90);
      expect(res.ratio).toBeGreaterThan(5.0);
      expect(res.vertEnergy).toBeGreaterThan(1e-5);
    });

    it('returns isSideways=false for blank white pages (inkFrac < 0.004) and overly dark pages (inkFrac > 0.65)', () => {
      const blank = detectStaffOrientation(new Uint8Array(200 * 200).fill(255), 200, 200);
      expect(blank.isSideways).toBe(false);
      expect(blank.inkFrac).toBe(0);

      // All dark pixels (val=50 < clamped min thresh 110) -> inkFrac === 1.0 > 0.65
      const dark = detectStaffOrientation(new Uint8Array(100 * 100).fill(50), 100, 100);
      expect(dark.isSideways).toBe(false);
      expect(dark.inkFrac).toBe(1);
    });

    it('handles isotropic checkerboard/dots where inkFrac is valid but ratio <= 1.85', () => {
      const w = 100;
      const h = 100;
      const gray = new Float32Array(w * h).fill(250);
      for (let y = 10; y < 90; y += 4) {
        for (let x = 10; x < 90; x += 4) {
          gray[y * w + x] = 20;
        }
      }
      const res = detectStaffOrientation(gray, w, h);
      expect(res.inkFrac).toBeGreaterThan(0.004);
      expect(res.inkFrac).toBeLessThan(0.65);
      expect(res.isSideways).toBe(false);
    });
  });

  describe('detectCanvasSideways', () => {
    it('returns default non-sideways for null or undersized canvases', () => {
      expect(detectCanvasSideways(null as unknown as HTMLCanvasElement).isSideways).toBe(false);
      expect(detectCanvasSideways({ width: 16, height: 100 } as unknown as HTMLCanvasElement).isSideways).toBe(false);
      expect(detectCanvasSideways({ width: 100, height: 31 } as unknown as HTMLCanvasElement).isSideways).toBe(false);
    });

    it('downsamples oversized canvases to <=420px and detects sideways orientation', () => {
      const tmpCanvases: any[] = [];
      (globalThis as any).document = {
        createElement: vi.fn(() => {
          const mockCtx = {
            fillStyle: '',
            fillRect: vi.fn(),
            drawImage: vi.fn(),
            getImageData: vi.fn((_x: number, _y: number, w: number, h: number) => {
              const gray = makeSyntheticStaffGray(w, h, { sideways: true });
              const data = new Uint8ClampedArray(w * h * 4);
              for (let i = 0; i < w * h; i++) {
                data[i * 4] = gray[i];
                data[i * 4 + 1] = gray[i];
                data[i * 4 + 2] = gray[i];
                data[i * 4 + 3] = 255;
              }
              return { data };
            }),
          };
          const tmp = {
            width: 0,
            height: 0,
            getContext: vi.fn(() => mockCtx),
          };
          tmpCanvases.push({ tmp, mockCtx });
          return tmp;
        }),
      };

      const bigCanvas = { width: 840, height: 600 } as unknown as HTMLCanvasElement;
      const res = detectCanvasSideways(bigCanvas);
      expect(res.isSideways).toBe(true);
      expect(res.suggestedRotationCw).toBe(90);
      expect(tmpCanvases).toHaveLength(1);
      // Verify downsampled dimensions before cleanup reset them to 0
      expect(tmpCanvases[0].mockCtx.fillRect).toHaveBeenCalledWith(0, 0, 420, 300);
      expect(tmpCanvases[0].tmp.width).toBe(0);
      expect(tmpCanvases[0].tmp.height).toBe(0);
    });
  });

  describe('applyVerticalDewarpToRgba & dewarpCanvasVerticalStaff', () => {
    it('skips null or undersized RGBA buffers', () => {
      const small = new Uint8ClampedArray(64 * 64 * 4);
      const r1 = applyVerticalDewarpToRgba(small, 64, 64);
      expect(r1.skipped).toBe(true);
      expect(r1.rgba).toBe(small);

      const r2 = applyVerticalDewarpToRgba(null as unknown as Uint8ClampedArray, 200, 200);
      expect(r2.skipped).toBe(true);

      const r3 = applyVerticalDewarpToRgba(new Uint8ClampedArray(10), 200, 200);
      expect(r3.skipped).toBe(true);
    });

    it('auto-skips flat pages without copying the RGBA buffer', () => {
      const w = 320;
      const h = 320;
      const flatGray = makeSyntheticStaffGray(w, h, { sideways: false });
      const flatRgba = new Uint8ClampedArray(w * h * 4);
      for (let i = 0; i < w * h; i++) {
        flatRgba[i * 4] = flatGray[i];
        flatRgba[i * 4 + 1] = flatGray[i];
        flatRgba[i * 4 + 2] = flatGray[i];
        flatRgba[i * 4 + 3] = 255;
      }
      const res = applyVerticalDewarpToRgba(flatRgba, w, h);
      expect(res.skipped).toBe(true);
      expect(res.rgba).toBe(flatRgba);
    });

    it('dewarps curved pages across RGB channels including top/bottom border clamping', () => {
      const w = 320;
      const h = 320;
      const curvedRgba = makeCurvedStaffRgba(w, h, 7.0);
      const res = applyVerticalDewarpToRgba(curvedRgba, w, h);
      expect(res.skipped).toBe(false);
      expect(res.guardTriggered).toBe(false);
      expect(res.rgba).not.toBe(curvedRgba);
      expect(res.rgba.length).toBe(curvedRgba.length);
      expect(res.rgba[3]).toBe(255);
    });

    it('respects maxDyGuardPx guard and skips extreme curvature', () => {
      const w = 320;
      const h = 320;
      const curvedRgba = makeCurvedStaffRgba(w, h, 7.0);
      const res = applyVerticalDewarpToRgba(curvedRgba, w, h, { maxDyGuardPx: 1.5 });
      expect(res.skipped).toBe(true);
      expect(res.guardTriggered).toBe(true);
      expect(res.rgba).toBe(curvedRgba);
    });

    it('dewarpCanvasVerticalStaff handles small, flat, and curved canvases', () => {
      expect(dewarpCanvasVerticalStaff(null as unknown as HTMLCanvasElement).skipped).toBe(true);
      expect(dewarpCanvasVerticalStaff({ width: 64, height: 200 } as unknown as HTMLCanvasElement).skipped).toBe(true);
      expect(dewarpCanvasVerticalStaff({ width: 200, height: 64 } as unknown as HTMLCanvasElement).skipped).toBe(true);

      class MockImageData {
        data: Uint8ClampedArray;
        width: number;
        height: number;
        constructor(data: Uint8ClampedArray, width: number, height: number) {
          this.data = data;
          this.width = width;
          this.height = height;
        }
      }
      (globalThis as any).ImageData = MockImageData;

      const w = 320;
      const h = 320;
      const flatGray = makeSyntheticStaffGray(w, h);
      const flatRgba = new Uint8ClampedArray(w * h * 4);
      for (let i = 0; i < w * h; i++) {
        flatRgba[i * 4] = flatGray[i];
        flatRgba[i * 4 + 1] = flatGray[i];
        flatRgba[i * 4 + 2] = flatGray[i];
        flatRgba[i * 4 + 3] = 255;
      }
      const flatCtx = {
        getImageData: vi.fn(() => ({ data: flatRgba })),
        putImageData: vi.fn(),
      };
      const flatCanvas = { width: w, height: h, getContext: vi.fn(() => flatCtx) } as unknown as HTMLCanvasElement;
      const flatRes = dewarpCanvasVerticalStaff(flatCanvas);
      expect(flatRes.skipped).toBe(true);
      expect(flatCtx.putImageData).not.toHaveBeenCalled();

      const curvedRgba = makeCurvedStaffRgba(w, h, 7.0);
      const curvedCtx = {
        getImageData: vi.fn(() => ({ data: curvedRgba })),
        putImageData: vi.fn(),
      };
      const curvedCanvas = { width: w, height: h, getContext: vi.fn(() => curvedCtx) } as unknown as HTMLCanvasElement;
      const curvedRes = dewarpCanvasVerticalStaff(curvedCanvas);
      expect(curvedRes.skipped).toBe(false);
      expect(curvedCtx.putImageData).toHaveBeenCalledTimes(1);
    });
  });

  describe('stitchBekernFullPages', () => {
    it('returns empty string for null, undefined, empty, or whitespace-only pages', () => {
      expect(stitchBekernFullPages(null as unknown as string[])).toBe('');
      expect(stitchBekernFullPages(undefined as unknown as string[])).toBe('');
      expect(stitchBekernFullPages([])).toBe('');
      expect(stitchBekernFullPages(['', '   ', null as unknown as string])).toBe('');
    });

    it('returns trimmed single page unchanged', () => {
      expect(stitchBekernFullPages(['  <schema:full> quarter C 4 bar  ', '   '])).toBe(
        '<schema:full> quarter C 4 bar',
      );
    });

    it('strips duplicate <schema:full>, closed/unclosed <score_meta>, and leading <page>/<sys> on pages 2..N', () => {
      const p1 = '<schema:full> <score_meta> <title> Foo </text_span> </score_meta> quarter C 4 bar';
      const p2 = '<schema:full> <score_meta> <title> Dup </text_span> </score_meta> quarter D 4 bar <sys> quarter F 4 bar';
      const p3 = '<schema:full> <sys> quarter E 4 bar';
      const p4 = '<page> quarter G 4 bar';
      const p5 = '<schema:full> <score_meta> <title> Trunc <sys> quarter A 4 bar';
      const p6 = '<schema:full> <score_meta> <title> TruncNoSys';
      const p7 = '<schema:full> <sys>';

      const stitched = stitchBekernFullPages([p1, p2, p3, p4, p5, p6, p7]);
      expect((stitched.match(/<schema:full>/g) || []).length).toBe(1);
      expect((stitched.match(/<score_meta>/g) || []).length).toBe(1);
      expect(stitched).toBe(
        '<schema:full> <score_meta> <title> Foo </text_span> </score_meta> quarter C 4 bar ' +
          '<page> quarter D 4 bar <sys> quarter F 4 bar ' +
          '<page> quarter E 4 bar ' +
          '<page> quarter G 4 bar ' +
          '<page> quarter A 4 bar',
      );
    });

    it('joins legacy non-schema:full pages with <page>', () => {
      expect(stitchBekernFullPages(['clef-G-2 quarter C 4 bar', 'clef-G-2 quarter D 4 bar'])).toBe(
        'clef-G-2 quarter C 4 bar <page> clef-G-2 quarter D 4 bar',
      );
    });
  });
});
