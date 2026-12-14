# Result — `openscore-string-quartets`

- **Outcome Enum:** `EXHAUSTED`

## Acquisition & Training Funnel

| Stage | Count | Scope / Notes |
|---|---:|---|
| Upstream Repo (`OpenScore/StringQuartets@2614b0b`) | **`196` scores** (`122` `.mscx` + `74` `.mscz`) | `+ 196 .mxl`, `980 .pdf`; `63` composer dirs (`D:\tmp\openscore-sq-repo\`) |
| Repo Deduped Pool (`mscx-5000/OpenScore-StringQuartets`) | **`196` files** | `0` overlap with `big500` or `OpenScore-Lieder` |
| Eval/Test Work Exclusions (`sq-stage-exclusion-report.json`) | **`-26` scores** | `24` `test-works` ∪ `3` `gate20` `sq*` works |
| Eval-Safe Available Pool (`T3.2` Selected) | **`170` scores** | `75` 4-part + `30` other multi-part; `70` staged in `sq-renders/` (`3,209` pages) |
| Active Non-HW Rows in `iter29` (`56,665` total) | **`564` printed rows** (`~222` unique IDs) | `436` `clean` / `128` `photo` |
| **Active Non-HW Rows in `v5` (`58,352` total)** | **`549` printed rows** (`~220` unique IDs) | `0.94%` of `v5`; `100%` `printed`, `100%` `CC0-1.0` |
| Downstream Reuse in `v5` (other harvest folders) | `2,918` `hw_sim`/`synth_hw` + `3` `real_hw_gold` | Total SQ-lineage rows in `v5`: **`3,470`** |

## Certified `v5` Non-HW Slice Breakdown (`549` rows)
- **Domain:** `printed`: **`549`** (`100.00%`).
- **Capture Parity:** `clean`: **`425`** (`77.41%`) · `photo`: **`124`** (`22.59%`).
- **Era:** `19c`: **`491`** (`89.44%`) · `20c_21c`: **`58`** (`10.56%`) · `unknown`: **`0`**.
- **Tier:** `T5_vocal_ensemble` (legacy multi-part tag): **`289`** · `T3_keyboard`: **`123`** · `T1_solo` (single parts): **`77`** · `T4_quartet_satb`: **`60`**.
- **Engravers:** `musescore4@4.4` (`362`) + `musescore4@4.x` (`187`) = `100%` MuseScore 4.
- **Source IDs (`v5` non-HW):** `t32farm_lieder` (`361` `sq*`-stem rows from joint `T3.2` farm), `malerlab_ossq_omr` (`106`), `openscore_string_quartets` (`81`), `c100k_malerlab_ossq_omr` (`1`).

## Why `EXHAUSTED`
100% of the upstream `OpenScore/StringQuartets` repository (`196` scores) has been cloned, scrubbed of all `26` eval/test works, staged/rendered across all `170` non-excluded scores (`sq-renders/` + `t32-renders/` + `malerlab_ossq_omr`), and actively promoted into `v5` SFT (both `549` printed rows and `2,918` `hw_sim` `T4_quartet_satb` rows). Real handwritten quartet matches are tracked separately in `harvests/openscore-hw-matches/`.
