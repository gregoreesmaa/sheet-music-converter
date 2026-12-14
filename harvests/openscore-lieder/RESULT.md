# Result — `openscore-lieder`

- **Outcome Enum:** `EXHAUSTED`

## Acquisition & Training Funnel

| Stage | Count | Scope / Notes |
|---|---:|---|
| Upstream Repo (`OpenScore/Lieder@38c5db5`) | **`1,352` `.mscx` + `1,462` `.mscz` + `1,462` `.mxl`** | `127` composer directories (`D:\tmp\openscore-lieder\scores\`) |
| Repo Deduped Pool (`big500` + `mscx-5000`) | **`2,814` files** (`500` + `2,314`) | `500` CRLF→LF duplicates in `overlap-big500.csv` removed |
| Legal EU `life+70` Purged & Hard-Blocked | **`-3` works** | `lc6245973`, `lc6198815`, `lc6990723` (`[P0]` blocked in CI) |
| Eval-Safe `T3.2` Selected Files | **`2,076` files** | Excludes `test-works` + `14` `gate20` `lc*` works (`quarantine_pass: True`) |
| Active Non-HW Rows in `iter29` (`56,665` total) | **`2,518` printed rows** (`~1,400` unique IDs) | `1,474` `photo` / `1,044` `clean`; `0` EU-blocked |
| **Active Non-HW Rows in `v5` (`58,352` total)** | **`2,436` rows** (`~1,371` unique IDs) | **`2,413` `printed` + `23` `pre_engraved`** (`4.17%` of `v5`) |
| Downstream Reuse in `v5` (other harvest folders) | `10,647` `hw_sim`/`synth_hw` + `60` `real_hw_gold` | Total Lieder-lineage rows in `v5`: **`13,143`** |

## Certified `v5` Non-HW Slice Breakdown (`2,436` rows)
- **Domain:** `printed`: **`2,413`** (`99.06%`) · `pre_engraved`: **`23`** (`0.94%`).
- **Capture Parity:** `photo`: **`1,429`** (`58.66%`) · `clean`: **`1,007`** (`41.34%`).
- **Era:** `19c`: **`2,293`** (`94.13%`) · `20c_21c`: **`143`** (`5.87%`) · `unknown`: **`0`**.
- **Tier:** `T5_vocal_ensemble`: **`921`** (`37.81%`) · `T3_keyboard`: **`859`** (`35.26%`) · `T1_solo`: **`340`** (`13.96%`) · `T4_quartet_satb`: **`316`** (`12.97%`).
- **Engravers:** `musescore4@4.x` (`1,401`), `musescore4@4.4` (`824`), `verovio@6.4.1` (`145+` across Bravura/Petaluma/Gootville/Leipzig), `osmd@1.8.x` (`38`), `lilypond@2.24.4` (`16+`).
- **Source IDs (`v5` non-HW):** `openscore_lieder` (`1,516`), `t32farm_lieder` (`768` Lieder-stem rows; note `361` additional `sq*` rows sharing the `t32farm_lieder` tag are counted under `openscore-string-quartets`), `c100k_openscore_lieder` (`56`), `i24_tails_T3_keyboard_openscore_lieder` (`19`), plus `77` per-page `vrv1:opensc_*` / `lpw1:opensc_*` multi-engraver rows.

## Why `EXHAUSTED`
100% of the upstream `OpenScore/Lieder` repository (`1,462` songs) has been cloned, SHA-256 deduplicated, legally audited (3 EU post-1950 lyricist works permanently purged), multi-engraver rendered, phone-photo degraded, and promoted into active `v5` SFT. Remaining real handwritten manuscript matches for Lieder are tracked separately in `harvests/openscore-hw-matches/`.
