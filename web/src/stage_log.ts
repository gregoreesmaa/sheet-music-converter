/**
 * Pure stage-telemetry payload builders for the Sheet Music Converter worker.
 *
 * Zero dependencies, no DOM/worker APIs — importable both from `web/worker.js`
 * (which POSTs the payload via `sendWorkerLog` -> `fetch('/__log')`) and from
 * node unit tests (`web/test_v2_runtime.mjs`).
 *
 * Stage contract (P0-2): `ort-import`, `selectV2Target`, `session-create`,
 * `warmup`, `first-decode`. Each payload is `{ level, src, msg, extra }` where
 * `msg` is a single `stage=<name> k=v ...` line and `extra` carries the
 * structured fields (the `/__log` sink in `web/serve_lan.py` stores both).
 */

export type StageExtra = Record<string, unknown>;

export interface StageLogPayload {
  level: 'info';
  src: 'worker';
  msg: string;
  extra: StageExtra & { stage: string };
}

export const WORKER_STAGES: readonly string[] = [
  'ort-import',
  'selectV2Target',
  'session-create',
  'warmup',
  'first-encode',
  'first-decode',
];

export function formatStageMessage(stage: string, extra: StageExtra = {}): string {
  const parts = [`stage=${stage}`];
  for (const [k, v] of Object.entries(extra || {})) {
    if (v !== null && typeof v === 'object') continue;
    parts.push(`${k}=${String(v)}`);
  }
  return parts.join(' ');
}

export function buildStagePayload(stage: string, extra: StageExtra = {}): StageLogPayload {
  return {
    level: 'info',
    src: 'worker',
    msg: formatStageMessage(stage, extra),
    extra: { stage, ...(extra || {}) },
  };
}
