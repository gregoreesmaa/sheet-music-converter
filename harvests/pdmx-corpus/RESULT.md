# Result — `pdmx-corpus`

- **Outcome Enum:** `PARTIAL_ACTIVE`

## Measured On-Disk & Manifest Inventory

| Stage / Sub-Pool | Count | Details / Breakdown | Status |
|---|---:|---|---|
| **Raw Zenodo v8 Archive (`D:\tmp\corpus10x\pdmx\mxl.tar.gz`)** | **`254,035`** `.mxl` | `1.89 GB`; `254,077` `no_license_conflict`; `102,635` deduplicated; `13,187` `rated_deduplicated` | On disk (`D:\tmp`) |
| **`corpus100k` Metadata Cache (`pdmx_meta.jsonl`)** | **`102,595`** scores | Deduplicated + license-verified streaming parse (`130.1 MB`) | On disk |
| **`corpus100k` Quota Selection (`corpus100k_manifest.jsonl`)** | **`50,073`** units | `50.07%` of `100,000`; `0` eval-blocklist hits, `0` license failures | On disk |
| **MuseScore 4.7.7 `Font10x` + BigBand (`D:\tmp\iter25_v4_waves\`)** | **`8,242`** pages | `font10x_overnight_7k` (`7,000`), `wave_a/b/c` (`899`), `bigband_jazz` (`343`) | Promoted (`7,989` in `v5`) |
| **Verovio 6.4.1 Curated (`verovio_wave1_pdmx_curated`)** | **`1,692`** rows | 5 SMuFL fonts (`Leipzig` `355`, `Bravura` `350`, `Gootville` `336`, `Leland` `327`, `Petaluma` `324`) | **ACTIVE IN `v5` SFT** |
| **LilyPond 2.24.4 Wave 1 (`D:\tmp\lilypond_pdmx_wave1\`)** | **`1,100`** pages | `505` works (`1,076` PDMX + `23` OpenScore + `1` Bach); `715` photo / `385` clean | **ACTIVE IN `v5` SFT** (`pre_engraved`) |
| **Other PDMX Renders (`pdmx_quota_renders`, `iter10` Verovio/OSMD)** | **`920`** rows | `782` MuseScore 4.4 + `103` Verovio 4.x + `34` OSMD 1.8.x + `1` cutaway | **ACTIVE IN `v5` SFT** |
| **Certified `v5` SFT Total (`uni_fullpage_v3_140m_v5.jsonl`)** | **`11,701`** rows | `20.05%` of `58,352` (`12,034` rows in `iter29`) | **ACTIVE IN `v5` SFT** |

## Certified `v5` Slice Breakdown (`11,701` rows)
- **Domain:** `printed`: **`10,601`** (`90.60%`) · `pre_engraved` (LilyPond): **`1,100`** (`9.40%`).
- **Era Breakdown:** `20c_21c`: **`11,123`** (`95.06%`) · `19c`: **`326`** (`2.79%`) · `<=18c`: **`252`** (`2.15%`) · `unknown`: **`0`**.
- **Capture Parity:** `photo`: **`7,139`** (`61.01%`) · `clean`: **`4,562`** (`38.99%`).
- **License Breakdown:** `CC0-1.0`: **`11,252`** (`96.16%`) · `Public Domain`: **`448`** (`3.83%`) · `CC-BY-4.0`: **`1`** (`0.01%`).

## Why `PARTIAL_ACTIVE`
`11,701` multi-engraver PDMX pages are already certified and active in `v5` SFT, while `~90,000+` deduplicated `.mxl` scores remain unrendered on disk in `D:\tmp\corpus10x\pdmx\mxl.tar.gz` as a commercial-clean reserve for targeted long-tail waves (e.g., `EXP-D31` dense big-band/jazz, 2-voice percussion, dual Standard+TAB, and multi-engraver expansions).
