import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    environment: 'node',
    include: ['tests/**/*.test.ts'],
    globals: false,
    testTimeout: 15000,
    hookTimeout: 15000,
    coverage: {
      provider: 'v8',
      reporter: ['text', 'json-summary'],
      include: [
        'app.js',
        'band_tiler.js',
        'bar_kv_rewind.js',
        'bar_repair.js',
        'confidence_overlay.js',
        'decode_guards.js',
        'log_filter.js',
        'model_store.js',
        'ocr_engine.js',
        'ocr_regions.js',
        'orientation.js',
        'packet_splitter.js',
        'score_combiner.js',
        'stage_log.js',
        'sw.js',
        'text_decoder_runtime.js',
        'two_gear.js',
        'v2_runtime.js',
        'worker.js',
      ],
      exclude: [
        'vendor/**',
        'wasm/**',
        'models/**',
        'tests/**',
        'test_*.mjs',
        'node_modules/**',
      ],
    },
  },
});
