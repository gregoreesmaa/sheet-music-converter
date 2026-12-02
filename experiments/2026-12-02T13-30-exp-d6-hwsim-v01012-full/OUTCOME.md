# Outcome — `2026-12-02T13-30-exp-d6-hwsim-v01012-full` (`EXP-D6`)

- **Verdict:** **`PROMOTE -> iter19 Stage 2`**
- **Completed:** `2026-12-02T17:37:39Z` (`21,483.2 s` ≈ `5.97 h` on Kaggle CPU, `0` GPU burn)
- **Kaggle Kernel:** `gregoreesmaa/omr-exp-d6-hwsim-v01012-full` (`KernelWorkerStatus.COMPLETE`)
- **HF Dataset Location:** `gregoreesmaa/sheet-music-converter-omr` → `datasets/iter19/exp_d6_hwsim_v01012_full/`
- **Local Verification:** `D:\tmp\exp_d6_summary.json` + `manifest_exp_d6.jsonl` (`4,106` rows verified on disk)

## Summary Metrics

| Metric | Value | Notes |
|---|---:|---|
| **Verified Pages** | **`4,106`** / `4,500` (`91.2%`) | `6` shards (`shard_00..04` × `750`, `shard_05` × `356`), `2,503.05 MB` total, all `uploaded_to_hf: true` |
| **`layer_mask` Split** | **`15`: `3,017` (`73.48%`) / `14`: `1,089` (`26.52%`)** | `layer_mask=14` reasons: `998` `flattened_metronome` (`91.6%` of masked), `91` `unrendered_glyph` (`2.22%` of total pages) |
| **Layer-3 Text Spans** | **`2,873 / 4,106` (`69.97%`)**, **`16,687` spans** | `sys_lyr`: `3,885`, `tempo`: `1,586`, `dir`: `11,216` (`harm`: `0`, `reh`: `0`, `fb`: `0`) |
| **Expressive Coverage** | **`3,754 / 4,106` (`91.43%`)** | **`306,442`** total expressive tokens via native `assembly-serialize bekern --full` |
| **7–10 Staff Dense Pages** | **`155`** (`7`: 37, `8`: 55, `9`: 44, `10`: 19) | Maintains multi-staff archival density |
| **Staves/System Mix** | `1`: 196 (`4.8%`), `2`: 676 (`16.5%`), `3`: 713 (`17.4%`), `4`: 1,819 (`44.3%`), `5`: 413 (`10.1%`), `6`: 134 (`3.3%`), `7–10`: 155 (`3.8%`) | `1-staff < 8%` PASS, `3-staff <= 25%` PASS, `4-staff >= 30%` PASS |
| **Cluster Breakdown** | `archival_cont_clef`: `1,575` (`100%`), `modern_presets_20c21c`: `1,575` (`100%`), `archival_dense_polyphony`: `956` (`70.8%`) | `dense_choir_orch`: `600/600`; `dense_piano_2staff`: `356/750` (40x oversampling exhausted on strict `n_parts==2` filter) |
| **OOV / Eval Overlap / Decor** | **`0` OOV / `0` overlap / `0` decor violations** | Enforced per-page via Gate 5.3 (`746`-vocab + `BekernFullGrammarState(strict=False)` + UTF-8 round-trip + `counts_by_layer == 0` hard assert) |
| **Pool Restarts** | **`0`** | Clean zero-crash execution |
| **Pinned Commits** | `hw-score-sim@c6d7f06` / `mscz-rs@944aee5` | `bekern_version: "full"`, `domain: "synth_hw"`, full surgical lineage metadata on `4,106/4,106` rows |

## Artifacts on HF (`datasets/iter19/exp_d6_hwsim_v01012_full/`)
- `exp_d6_hwsim_v01012_full_shard_00.tar` — `750` pages (`463.18 MB`)
- `exp_d6_hwsim_v01012_full_shard_01.tar` — `750` pages (`458.11 MB`)
- `exp_d6_hwsim_v01012_full_shard_02.tar` — `750` pages (`452.20 MB`)
- `exp_d6_hwsim_v01012_full_shard_03.tar` — `750` pages (`453.81 MB`)
- `exp_d6_hwsim_v01012_full_shard_04.tar` — `750` pages (`455.50 MB`)
- `exp_d6_hwsim_v01012_full_shard_05.tar` — `356` pages (`220.25 MB`)
- `manifest_shard_00..05.jsonl`, `manifest_exp_d6.jsonl` (`4,106` rows), `summary_exp_d6.json`

## Forensic Note & Follow-Up (`EXP-D7`)
- `EXP-D6` finished in `5.97 h` (well inside the `10.8 h` soft budget, `0` pool restarts) with `4,106 / 4,500` pages because `dense_piano_2staff`'s `40x` oversampling still exhausted on the strict `n_parts == 2` filter (`too_many_parts: 18,911`, `too_few_parts: 12,434`).
- **Actioned immediately in `EXP-D7` (`2026-12-02T20-05-exp-d7-hwsim-v01012-full`):**
  1. Raised `dense_piano_2staff` oversampling from `40x` to `120x` so all `4,500 / 4,500` pages complete without queue exhaustion.
  2. Upgraded to latest `hw-score-sim` `main` (`>= 08f5148` Round-19 `v0.10.12`: RISM `cov=0.855`, ALLC `rgb=0.830`, `bin=0.770`, bidirectional ductus slant + modern landscape parity) + latest `sheet-music-converter` (`master`) & `mscz-rs` (`>= 944aee5`).
  3. Fresh non-overlapping RNG seed (`base_seed = 77000`, `exp_d7` prefix) targeting `4,500` brand-new diverse native `bekern --full` HW pages -> HF `datasets/iter19/exp_d7_hwsim_v01012_full/`.
