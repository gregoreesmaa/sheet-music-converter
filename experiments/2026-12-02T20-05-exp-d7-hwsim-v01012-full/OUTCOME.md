# Outcome — `2026-12-02T20-05-exp-d7-hwsim-v01012-full` (`EXP-D7`)

- **Verdict:** **`PROMOTE -> iter19 Stage 2 / iter20`**
- **Completed:** `2026-12-03T03:07:25Z` (`32,291.0 s` ≈ `8.97 h` on free Kaggle CPU, `0` GPU burn)
- **Kaggle Kernel:** `gregoreesmaa/omr-exp-d7-hwsim-v01012-full` (`KernelWorkerStatus.COMPLETE`)
- **HF Dataset Location:** `gregoreesmaa/sheet-music-converter-omr` → `datasets/iter19/exp_d7_hwsim_v01012_full/` (`14/14` files + run ledger `runs/2026-12-02T20-05-exp-d7-hwsim-v01012-full.json` verified)
- **Local Verification:** `D:\tmp\kaggle-exp-d7-out\exp_d7_fallback\summary_exp_d7.json` + `manifest_exp_d7.jsonl` (`4,500` rows verified on disk)

## Summary Metrics

| Metric | Value | Notes |
|---|---:|---|
| **Verified Pages** | **`4,500 / 4,500` (`100.0%`)** | `6` shards (`shard_00..05` × `750` pages each), `3,202.20 MB` total, all `6/6` `uploaded_to_hf: true` |
| **`layer_mask` Split** | **`15`: `3,236` (`71.91%`) / `14`: `1,264` (`28.09%`)** | `layer_mask=14` reasons: `1,163` `flattened_metronome` (`92.0%` of masked), `101` `unrendered_glyph` (`2.24%` of total pages), `0` other |
| **Layer-3 Text Spans** | **`3,148 / 4,500` (`69.96%`)**, **`18,855` spans** | `sys_lyr`: `4,737`, `tempo`: `1,721`, `dir`: `12,397` (`harm`: `0`, `reh`: `0`, `fb`: `0`) |
| **Expressive Coverage** | **`4,114 / 4,500` (`91.42%`)** | **`328,475`** total expressive tokens via native `assembly-serialize bekern --full` |
| **7–10 Staff Dense Pages** | **`158`** (`7`: 29, `8`: 63, `9`: 42, `10`: 24) | Maintains multi-staff archival density |
| **Staves/System Mix** | `1`: 184 (`4.1%`), `2`: 1,071 (`23.8%`), `3`: 744 (`16.5%`), `4`: 1,815 (`40.3%`), `5`: 401 (`8.9%`), `6`: 127 (`2.8%`), `7–10`: 158 (`3.5%`) | `1-staff < 8%` PASS, `3-staff <= 25%` PASS, `4-staff >= 30%` PASS |
| **Cluster Breakdown** | `archival_cont_clef`: `1,575` (`100%`), `modern_presets_20c21c`: `1,575` (`100%`), `archival_dense_polyphony`: `1,350` (`100%`) | `cont_clef_sq`: `900`, `cont_clef_chamber_vocal`: `675`, `5` modern presets × `315`, `dense_piano_2staff`: `750/750` (120x oversampling resolved `EXP-D6` exhaustion), `dense_choir_orch`: `600/600` |
| **`T4` Omitted-Clef Share** | **`1,575 / 4,500` (`35.0%`)** | `omit_continuation_clefs_keys=True` across all `archival_cont_clef` pages |
| **Composer Cap (`bach`)** | **`557 / 4,500` (`12.38%`)** | `bach_chorales` well below `VARIANCE.md` `<= 15%` cap |
| **Scan/Paper Realism** | `clean_paper=False` (`100%` aged/textured HW) | `scanner_border_mode`: `32.3%` active (`asymmetric_dark` 500, `parchment_mount` 484, `subtle_edge` 470); `sepia_mode`: `16.8%` aged; `hairline_ink_mode`: `48.0%` active; downstream `photo-degrade` adds phone-photo pass during pack assembly (`EXP-D8` integrates inline `65/35` photo/clean) |
| **OOV / Eval Overlap / Decor** | **`0` OOV / `0` overlap / `0` decor violations** | Enforced per-page via Gate 5.3 (`746`-vocab, `max n_tokens = 3,946 <= 3,950`, `max n_text_bytes = 3,942 <= 3,950`, `BekernFullGrammarState(strict=False)`, UTF-8 round-trip, `suite31_hw_manifest.json` overlap = `0`) |
| **Pool Restarts** | **`3`** | Cleanly recovered via `BrokenProcessPool` handler with zero data loss |
| **Pinned Commits** | `hw-score-sim@08f5148` / `mscz-rs@9d7f1ba` | `bekern_version: "full"`, `domain: "synth_hw"`, `base_seed: 77000`, full surgical lineage metadata on `4,500/4,500` rows |

## Artifacts on HF (`datasets/iter19/exp_d7_hwsim_v01012_full/`)
- `exp_d7_hwsim_v01012_full_shard_00.tar` — `750` pages (`539.44 MB`)
- `exp_d7_hwsim_v01012_full_shard_01.tar` — `750` pages (`545.81 MB`)
- `exp_d7_hwsim_v01012_full_shard_02.tar` — `750` pages (`542.62 MB`)
- `exp_d7_hwsim_v01012_full_shard_03.tar` — `750` pages (`538.39 MB`)
- `exp_d7_hwsim_v01012_full_shard_04.tar` — `750` pages (`511.86 MB`)
- `exp_d7_hwsim_v01012_full_shard_05.tar` — `750` pages (`524.08 MB`)
- `manifest_shard_00..05.jsonl`, `manifest_exp_d7.jsonl` (`6.93 MB`, `4,500` rows), `summary_exp_d7.json`
- Run ledger: `runs/2026-12-02T20-05-exp-d7-hwsim-v01012-full.json`

## Forensic Note & Follow-Up (`EXP-D8`)
- `EXP-D7` hit `100.0%` target completion (`4,500 / 4,500` pages in `8.97 h`, well inside the `10.8 h` Kaggle CPU budget), proving the `120x` oversampling fix for `dense_piano_2staff` (`750/750`) and yielding `+4,500` clean native `bekern --full` pages.
- **Actioned immediately in `EXP-D8` (`2026-12-03T06-00-exp-d8-hwsim-v01014-full`):**
  1. Upgraded `hw-score-sim` to `origin/main` **`v0.10.14` (`af8aa87`)** (RISM `patch_gray 0.6942`, `stdFD 7.93`, ALLC `rgb 0.8014`, `bin 0.7644`, 2-tap CCD scanline HF tooth, trimmed mid-freq mottle, fuller stroke mass & full-leaf blank ruling).
  2. Raised `modern_presets_20c21c` share to **`50.0%` (`2,250 / 4,500`)** to satisfy `VARIANCE.md` (`>= 50%` 19c–21c synth HW) while preserving strong **`T4` multi-staff omitted-clef coverage (`30.0%`, `1,350 / 4,500`)** and `archival_dense_polyphony` (`20.0%`, `900 / 4,500`).
  3. Added inline **`65%` photo / `35%` clean** capture parity via `photo-degrade` (`doc-photo-degrade`, optical/lighting/perspective/bend phone-photo pass with `--coarsen-ink --coarsen-aging --fast-banks`) and `HF_XET_HIGH_PERFORMANCE=1`, fresh disjoint `base_seed = 88000` -> HF `datasets/iter20/exp_d8_hwsim_v01014_full/`.
