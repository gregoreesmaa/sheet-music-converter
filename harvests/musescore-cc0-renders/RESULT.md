# Result — `musescore-cc0-renders`

- **Outcome Enum:** `PARTIAL_ACTIVE`

## Measured On-Disk & Manifest Inventory

| Wave / Sub-Pool | On-Disk Rows | Active in `v5` (`58,352`) | Generator / Provenance | Status |
|---|---:|---:|---|---|
| **`font10x_overnight_7k`** (`D:\tmp\iter25_v4_waves\`) | `7,000` | **`6,788`** | `musescore-4.7.7@font10x_overnight_7k` | **ACTIVE IN `v5` SFT** |
| **`rerender_full_v1_musescore4`** (`D:\tmp\rerender_full\`) | `4,608+` | **`4,608`** | `musescore4@4.x` (`phase1_10k`, `instruments_5k`, `jazz_slash`, `landscape`, `perc_tab`, `multiling`, `bach_fb`) | **ACTIVE IN `v5` SFT** |
| **`t32farm_lieder`** (`D:\tmp\iter20_prep\`) | `1,129+` | **`1,129`** | `musescore4@4.4` (OpenScore Lieder `CC0-1.0`) | **ACTIVE IN `v5` SFT** |
| **`font10x_wave_{a,b,c}`** (`D:\tmp\iter25_v4_waves\`) | `899` | **`869`** | `musescore-4.7.7` (`60` SMuFL × `102` text fonts) | **ACTIVE IN `v5` SFT** |
| **`pdmx_quota_renders`** | `782+` | **`782`** | `musescore4@4.4` (PDMX `CC0-1.0`) | **ACTIVE IN `v5` SFT** |
| **`nonlatin_unicode` + `v2`** (`D:\tmp\rerender_full\`) | `686` | **`661`** | `musescore4@4.x` (`263 + 398`, SIL-OFL multilingual) | **ACTIVE IN `v5` SFT** |
| **`v4_wave_pvg_tab`** (`D:\tmp\iter25_v4_waves\pvg_tab\`) | `287` | **`279`** | `musescore4@4.7.7` (Piano-Vocal-Guitar + TAB) | **ACTIVE IN `v5` SFT** |
| **`v4wave03_{cutaway,stand_part,percussion_1line}`** | `251` | **`242`** | `musescore@4.x` (`110 + 75 + 57`) | **ACTIVE IN `v5` SFT** |
| **Other (`c100k_openscore_lieder`, `rendered_iter10`, `ossq`)** | `104+` | **`104`** | `musescore4@4.4/4.x` (`56 + 47 + 1`) | **ACTIVE IN `v5` SFT** |
| **Total Certified `v5` MuseScore Slice** | — | **`15,462`** | `26.50%` of `58,352` (`15,922` in `iter29`) | **ACTIVE IN `v5` SFT** |

## Certified `v5` Slice Breakdown (`15,462` rows)
- **Domain:** `printed`: **`15,462`** (`100.0%`).
- **License Breakdown:** `CC0-1.0`: **`15,304`** (`98.98%` = `15,260` `CC0-1.0` + `44` `CC0 1.0`) · `PDM-1.0`: **`123`** (`0.80%`) · `MIT`: **`29`** (`0.19%`) · `CC-BY-4.0`: **`6`** (`0.04%`).
- **Era Breakdown:** `20c_21c`: **`11,559`** (`74.76%`) · `19c`: **`3,534`** (`22.86%`) · `<=18c`: **`365`** (`2.36%`) · `unknown`: **`4`** (`0.03%`).
- **Capture Parity:** `photo`: **`9,462`** (`61.20%`) · `clean`: **`6,000`** (`38.80%`).
- **Font Coverage:** **`60` distinct SMuFL music fonts** recorded (`Bravura`, `Leland`, `Petaluma`, `MuseJazz`, `Finale Maestro`, `Ekmelos12edo`, custom `OMR-*` variants, etc.).

## Why `PARTIAL_ACTIVE`
`15,462` certified MuseScore 4 printed rows (`98.98%` `CC0-1.0`) are active in `v5` SFT, and the headless `MuseScore 4.7.7` pipeline remains active for targeted long-tail fills (e.g., `EXP-D31` dense jazz/big-band, 2-voice percussion, dual Standard+TAB, and `ProseLayoutHead` synthetic layouts) within `VARIANCE.md v5` printed quotas.
