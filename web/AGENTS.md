# AGENTS.md — `web/` Frontend (TypeScript-First + High-Coverage Testing)

The `web/` directory is the offline-capable browser (`WebGPU` / `WebNN` / `WASM SIMD`) + static NPU ONNX runtime, OPFS model store, Service Worker, and `mscz-rs` WASM testbench for `sheet-music-converter`.

## Source of Truth & Build Pipeline (MANDATORY)

- **TypeScript (`web/src/*.ts`) is the SOLE source of truth** for all first-party frontend code.
- **NEVER hand-edit emitted `web/*.js` files directly.** Always edit the TypeScript sources in `web/src/*.ts` and compile via:
  ```powershell
  npm --prefix web run build
  ```
- `tsc` (`web/tsconfig.json`) compiles `web/src/*.ts` directly to zero-bundler browser-ready ES modules in `web/*.js` (and emits `.d.ts` declarations to `web/types/generated/`) so `web/index.html`, `web/worker.js`, `web/sw.js`, and static Nginx hosting work with zero bundler overhead.
- Third-party / generated bundles (`web/wasm/mscz_wasm.js`, `web/vendor/**`) stay in place as `.js`/`.mjs` and are typed via ambient declaration files in `web/src/types/` (`mscz_wasm.d.ts`, `ort.d.ts`, `webgpu.d.ts`, `pdfjs.d.ts`).
- Strict TypeScript (`"strict": true`, `"isolatedModules": true`) is mandatory: avoid `any` leaks and never use `@ts-ignore` hacks.

## Frontend Testing Policy (MANDATORY)

- Every new or modified frontend module or behavior MUST have TypeScript tests under `web/tests/`.
- Run tests and coverage via:
  ```powershell
  npm --prefix web test
  npm --prefix web run test:coverage
  ```
- Target **~100% coverage** across `web/src/*.ts` using mostly fast, pure-TypeScript unit tests plus a small, focused set of end-to-end integration tests.
- Always run `npm --prefix web run build` and `npm --prefix web test` before committing any `web/` change.

## Deploying / Syncing to `bigband.eesmaa.eu/public/omr/`

- Never hand-patch `.js` files in `bigband.eesmaa.eu/public/omr/` or in `web/`.
- Always make changes in `web/src/*.ts`, run `npm --prefix web run build` and `npm --prefix web test`, and then copy the compiled `.js` outputs (plus `index.html`, `style.css`, `wasm/`, `vendor/`) from `web/` to `bigband.eesmaa.eu/public/omr/`.
