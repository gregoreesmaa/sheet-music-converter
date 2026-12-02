# Outcome — `2026-12-02T07-26-exp-d5-v01010-expressive-4500` (`EXP-D5`)

- **Verdict:** **`PROMOTE`**
- **Completed:** `2026-12-02T11:28:56Z` (`21,402.6 s` ≈ `5.95 h` on Kaggle CPU, `0` GPU burn)
- **Kaggle Kernel:** `gregoreesmaa/omr-exp-d5-hwsim-v01010` (`KernelWorkerStatus.COMPLETE`)
- **HF Dataset Location:** `gregoreesmaa/sheet-music-converter-omr` → `datasets/iter19/exp_d5_hwsim_v01010/`
- **Local Verification:** `D:\tmp\exp_d5_summary.json` + `manifest_exp_d5.jsonl` (`3,887` rows verified on disk)

## Summary Metrics

| Metric | Value | Notes |
|---|---:|---|
| **Verified Pages** | **`3,887`** / `4,500` (`86.4%`) | `6` shards (`shard_00..04` × `750`, `shard_05` × `137`), `2,336.22 MB` total, all `uploaded_to_hf: true` |
| **Expressive Coverage** | **`3,606 / 3,887` (`92.77%`)** | **`352,569`** total expressive tokens via `assembly-serialize bekern --v2` |
| **7–10 Staff Dense Pages** | **`161`** (`7`: 34, `8`: 62, `9`: 44, `10`: 21) | Closes Variance Scout 4's `0%` 7+ staff gap from `EXP-D4` |
| **Staves/System Mix** | `1`: 69 (`1.8%`), `2`: 438 (`11.3%`), `3`: 887 (`22.8%`), `4`: 1,913 (`49.2%`), `5`: 282 (`7.3%`), `6`: 137 (`3.5%`), `7–10`: 161 (`4.1%`) | `1-staff < 10%` PASS, `3-staff <= 25%` PASS, `4-staff >= 30%` PASS |
| **Cluster Breakdown** | `archival_cont_clef`: `1,575` (`100%`), `modern_presets_20c21c`: `1,575` (`100%`), `archival_dense_polyphony`: `737` (`54.6%`) | Only `dense_piano_2staff` (`137/750`) ran short due to candidate queue exhaustion on strict `n_parts==2` filter |
| **OOV / Eval Overlap** | **`0` OOV / `0` overlap** | Enforced per-system against `web/models/iter15/vocab.json` + `bekern_canon` + `EVAL_FORBIDDEN_SUBSTRINGS` |
| **Pool Restarts** | `2` (`broken_pool: 2`) | Clean auto-recovery, zero data loss |
| **`hw-score-sim` Pin** | `75baf97` (`v0.10.10`) | `bekern_schema: "v2"` |

## Artifacts on HF (`datasets/iter19/exp_d5_hwsim_v01010/`)
- `exp_d5_hwsim_v01010_shard_00.tar` — `750` pages (`449.95 MB`)
- `exp_d5_hwsim_v01010_shard_01.tar` — `750` pages (`448.60 MB`)
- `exp_d5_hwsim_v01010_shard_02.tar` — `750` pages (`442.77 MB`)
- `exp_d5_hwsim_v01010_shard_03.tar` — `750` pages (`444.65 MB`)
- `exp_d5_hwsim_v01010_shard_04.tar` — `750` pages (`463.24 MB`)
- `exp_d5_hwsim_v01010_shard_05.tar` — `137` pages (`87.01 MB`)
- `manifest_shard_00..05.jsonl`, `manifest_exp_d5.jsonl` (`3,887` rows), `summary_exp_d5.json`

## Forensic Note & Follow-Up (`EXP-D6`)
- `EXP-D5` completed cleanly at `5.95 h` (well inside the `11 h` soft budget) because `dense_piano_2staff`'s candidate queue (`14x` oversampling) exhausted before hitting `750` strict `2`-part pages (`too_few_parts: 8075`, `too_many_parts: 6176`).
- **Actioned immediately in `EXP-D6` (`2026-12-02T13-30-exp-d6-hwsim-v01012-full`):**
  1. Raised `dense_piano_2staff` candidate oversampling (`40x` with pool cycling) so all `4,500 / 4,500` pages complete without queue exhaustion.
  2. Upgraded to `hw-score-sim@c6d7f06` (`v0.10.11+` visual-to-MusicXML parity: `C-1`/`C-2`/`C-4`/`F-3` clefs, `8va`/`8vb`, 6 articulations, multi-`<words>`, `<time symbol>`, `_STROKE_FONT` diacritics) + **`assembly-serialize bekern --full`** (`<schema:full>`, `746`-vocab, Layer 0+1+2+3) with hard-pinned decorative text suppression and exact `_STROKE_FONT` / `<metronome>` `layer_mask` (`15` vs `14`) parity gating.
