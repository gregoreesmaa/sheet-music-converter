import { describe, it, expect } from 'vitest';
import { WORKER_STAGES, formatStageMessage, buildStagePayload } from '../../stage_log.js';

describe('stage_log.js', () => {
  it('exports the canonical WORKER_STAGES contract list', () => {
    expect(WORKER_STAGES).toEqual([
      'ort-import',
      'selectV2Target',
      'session-create',
      'warmup',
      'first-encode',
      'first-decode',
    ]);
  });

  describe('formatStageMessage', () => {
    it('formats stage name when extra is omitted, empty, null, or undefined', () => {
      expect(formatStageMessage('ort-import')).toBe('stage=ort-import');
      expect(formatStageMessage('warmup', {})).toBe('stage=warmup');
      expect(formatStageMessage('warmup', undefined)).toBe('stage=warmup');
      expect(formatStageMessage('warmup', null as unknown as Record<string, unknown>)).toBe('stage=warmup');
    });

    it('includes primitive values (including null and undefined) and skips non-null objects', () => {
      const msg = formatStageMessage('selectV2Target', {
        target: 'webgpu',
        quantFormat: 'fp16_mixed',
        shaderF16: true,
        retries: 0,
        err: null,
        note: undefined,
        caps: { webgpu: true, shaderF16: true },
        tags: ['a', 'b'],
      });

      expect(msg).toBe(
        'stage=selectV2Target target=webgpu quantFormat=fp16_mixed shaderF16=true retries=0 err=null note=undefined',
      );
      expect(msg).not.toContain('caps=');
      expect(msg).not.toContain('tags=');
    });
  });

  describe('buildStagePayload', () => {
    it('builds default payload when extra is omitted, null, or undefined', () => {
      expect(buildStagePayload('ort-import')).toEqual({
        level: 'info',
        src: 'worker',
        msg: 'stage=ort-import',
        extra: { stage: 'ort-import' },
      });

      expect(buildStagePayload('warmup', undefined)).toEqual({
        level: 'info',
        src: 'worker',
        msg: 'stage=warmup',
        extra: { stage: 'warmup' },
      });

      expect(buildStagePayload('warmup', null as unknown as Record<string, unknown>)).toEqual({
        level: 'info',
        src: 'worker',
        msg: 'stage=warmup',
        extra: { stage: 'warmup' },
      });
    });

    it('builds structured payloads across all worker stages and keeps nested objects in extra', () => {
      const ort = buildStagePayload('ort-import', { ok: true, ms: 12 });
      expect(ort).toEqual({
        level: 'info',
        src: 'worker',
        msg: 'stage=ort-import ok=true ms=12',
        extra: { stage: 'ort-import', ok: true, ms: 12 },
      });

      const sel = buildStagePayload('selectV2Target', {
        target: 'webgpu',
        quantFormat: 'fp16_mixed',
        precision: 'fp16',
        encoderFile: 'webgpu_fp16/enc.onnx',
        shaderF16: true,
        caps: { webgpu: true, shaderF16: true },
      });
      expect(sel.msg).toBe(
        'stage=selectV2Target target=webgpu quantFormat=fp16_mixed precision=fp16 encoderFile=webgpu_fp16/enc.onnx shaderF16=true',
      );
      expect(sel.extra).toEqual({
        stage: 'selectV2Target',
        target: 'webgpu',
        quantFormat: 'fp16_mixed',
        precision: 'fp16',
        encoderFile: 'webgpu_fp16/enc.onnx',
        shaderF16: true,
        caps: { webgpu: true, shaderF16: true },
      });

      const sess = buildStagePayload('session-create', { ok: true, tag: 'encoder', provider: 'webgpu', ms: 345 });
      expect(sess.msg).toContain('tag=encoder');
      expect(sess.msg).toContain('provider=webgpu');

      const wu = buildStagePayload('warmup', { ok: false, provider: 'webgpu', ms: 7, error: 'boom' });
      expect(wu.msg).toBe('stage=warmup ok=false provider=webgpu ms=7 error=boom');

      const fe = buildStagePayload('first-encode', { ok: true, provider: 'webgpu', ms: 420, nMem: 5146 });
      expect(fe.extra.nMem).toBe(5146);

      const fd = buildStagePayload('first-decode', {
        ok: true,
        provider: 'webgpu',
        ms: 900,
        tokens: 128,
        tokPerSec: 142.2,
        nMem: 5146,
      });
      expect(fd.extra.tokens).toBe(128);
      expect(fd.msg).toContain('tokPerSec=142.2');
    });
  });
});
