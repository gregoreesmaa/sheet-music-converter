# Pointers — `pdmx-corpus`

## External On-Disk Archives & Rendered Pools (`D:\tmp`, outside git)
- `D:\tmp\corpus10x\pdmx\mxl.tar.gz` — `1.89 GB` (`254,035` valid `.mxl` files, Zenodo v8 record `14984509`)
- `D:\tmp\corpus10x\pdmx\PDMX.tar.gz` — `2.43 GB` (metadata CSV & symbolic archive)
- `D:\tmp\corpus10x\pdmx\subset_paths.tar.gz` — `30.3 MB` (`rated_deduplicated`, `deduplicated`, `no_license_conflict` lists)
- `D:\tmp\corpus10x\pdmx\manifest.json` & `D:\tmp\corpus10x\pdmx\quota_recipe.json` — Verified inventory & stratum quota spec
- `D:\tmp\corpus100k\cache\pdmx_meta.jsonl` — `102,595` parsed deduplicated PDMX metadata records (`130.1 MB`)
- `D:\tmp\corpus100k\corpus100k_manifest.jsonl` & `quota_report.json` — `50,073` quota-selected PDMX units
- `D:\tmp\iter25_v4_waves\font10x_overnight_7k\manifest.jsonl` — `7,000` MuseScore 4.7.7 `Font10x` pages
- `D:\tmp\iter25_v4_waves\font10x_wave_{a,b,c}\manifest.jsonl` — `899` (`302 + 295 + 302`) `Font10x` pages
- `D:\tmp\iter25_v4_waves\bigband_jazz\manifest.jsonl` — `343` big-band/jazz pages
- `D:\tmp\lilypond_pdmx_wave1\lilypond_pdmx_wave1_65_35.jsonl` & `summary.json` — `1,100` LilyPond 2.24.4 pages (`505` works)
- `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` — Certified `v5` SFT manifest (`11,701` PDMX rows)

## Repo Scripts & Policy Docs
- [tmp-train/mvd/pull_corpus100k.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/pull_corpus100k.py#L1165-L1315) — Streaming PDMX cache builder & quota puller
- [tmp-train/mvd/build_multi_engrave_5k.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/build_multi_engrave_5k.py) — Multi-engraver PDMX rendering driver
- [tmp-train/mvd/build_bigband_jazz_wave.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/build_bigband_jazz_wave.py) — PDMX big-band/jazz wave builder
- [tmp-train/mvd/build_v3_140m_v5_manifest.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/build_v3_140m_v5_manifest.py) — Certified `v5` manifest assembler
- [VARIANCE.md](file:///c:/Users/grego/projects/sheet-music-converter/VARIANCE.md) & [docs/DATA_PROVENANCE_AND_LEGALITY.md](file:///c:/Users/grego/projects/sheet-music-converter/docs/DATA_PROVENANCE_AND_LEGALITY.md) — Legal & variance gates
