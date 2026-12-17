# Result — `scorestroke`

- **Outcome Enum:** `EXHAUSTED`

## Acquisition & Promotion Funnel

| Stage | Count | Scope / Notes |
|---|---:|---|
| Upstream HF Repo (`Dddixyy/music-ocr-vectors`) | **`239` rows** | `28` folders, PNG (`1241×245..251`) + SVG + ABC + LilyPond |
| ABC → MusicXML → `bekern-full` + `bekern_canon` | **`239 / 239`** | `0` failures; explicit `K:... clef=` fix applied |
| Rust `assembly-serialize bekern-decode` (`rust_compile_ok`) | **`239 / 239`** | `100%` compile-clean |
| Eval-Overlap Scrub (`NorthStar v0.3`, `Vault-60`, `suite31_hw`) | **`0` excluded** | `0` overlaps |
| **Promoted `VARIANCE.md v5` `real_hw_gold` Rows** | **`239` rows** | `144` `photo` (`60.25%`) + `95` `clean` (`39.75%`); `100%` `20c_21c`, `100%` `MIT` |

## Audit Verdict
- `tmp-train/mvd/audit_hw_variance.py D:\tmp\scorestroke_v5\manifest.jsonl --strict --require-v3-schema --require-bekern-full`: **PASS (EXIT 0, 0 P0 blockers)**.

## Why `EXHAUSTED`
100% (`239 / 239`) of the upstream `Dddixyy/music-ocr-vectors` (`ScoreStroke`) dataset has been converted, verified, and promoted into `D:\tmp\scorestroke_v5\manifest.jsonl` and `D:\tmp\iter36_scorestroke_ossq_hw.jsonl`.
