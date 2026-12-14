# Result — `lilypond-verovio-engravers`

- **Outcome Enum:** `PARTIAL_ACTIVE`

## Measured Inventory Summary (`v5` = `58,352` total rows)

| Engraver / Sub-Wave | On-Disk Rows | Certified in `v5` | Domain (`v5`) | Photo / Clean (`v5`) | Unique Works | Status |
|---|---:|---:|---|---|---:|---|
| **Verovio — `rerender_full_v1_verovio`** (+ `23` unlabelled-src) | `4,723+` | **`4,723`** | `printed` | `3,325` / `1,375` (`70.7%`) | `11+` pools | **ACTIVE IN `v5`** |
| **Verovio — `verovio_engraved_wave1`** (PDMX + Lieder + Bach) | `1,800` | **`1,751`** | `printed` | `1,138` / `613` (`65.0%`) | `762` verified | **ACTIVE IN `v5`** |
| **Verovio — Legacy `uni_verovio_*_iter10`** | `4,007` | **`120`** | `printed` | `17` / `103` | legacy | **ACTIVE IN `v5`** |
| **LilyPond — `lilypond_pdmx_wave1`** (PDMX + Lieder + Bach) | `1,100` | **`1,100`** | `pre_engraved` | `715` / `385` (`65.0%`) | `505` verified | **ACTIVE IN `v5`** |
| **LilyPond — `mutopia_wave1`** (native PDF + `.ly`) | `1,095` | **`945`** | `pre_engraved` | `595` / `350` (`63.0%`) | `539` (`571` ok) | **ACTIVE IN `v5`** |
| **LilyPond — Legacy `iter15-lilypond-500`** (`bekern-v2a`) | `500` | **`0`** | — | — | `302` | Excluded (legacy + `openewld`) |
| **OSMD Companion — `rerender_full_v1_osmd` + `iter10`** | `2,725+` | **`898`** | `printed` | `625` / `270` (`69.8%`) | multi-pool | **ACTIVE IN `v5`** |
| **Combined Non-MuseScore Digital Engravers in `v5`** | — | **`9,537`** (`16.34%`) | `7,492` `printed` / `2,045` `pre_engraved` | `6,415` / `3,096` (`~67.4%`) | `1,800+` | **ACTIVE IN `v5`** |

## Why `PARTIAL_ACTIVE`
**`9,537`** non-MuseScore digital-engraver rows (`6,594` Verovio + `2,045` LilyPond + `898` OSMD) are already certified in `D:\tmp\uni_fullpage_v3_140m_v5.jsonl`, while **`EXP-D22`** (remaining Mutopia `.ly`+PDF catalog beyond the `571 / 1,348` Wave 1 pass + CPDL-PD Finale/Sibelius/Dorico pairs) remains queued for CPU execution and `D2-12` (`score-render` native `musicxml2ly` hook) is deferred post-goal.
