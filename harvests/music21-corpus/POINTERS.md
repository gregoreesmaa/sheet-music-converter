# Pointers — `music21-corpus`

## Local Disk Locations
- `D:\tmp\mega_corpus_200gb\digital_sources\music21_corpus` — `3,127` staged corpus files (`57.79 MB`).
- `D:\tmp\mega_corpus_200gb\digital_sources\manifest.jsonl` — `2,865` verified `music21_corpus` works (`BSD-3-Clause`).
- `D:\tmp\mega_corpus_200gb\digital_sources\render_balanced_manifest.jsonl` — `945` render-balanced `music21_corpus` works.
- `D:\tmp\mega_corpus_200gb\digital_sources\ATTRIBUTION.md` — Commercial provenance & `BSD-3-Clause` attribution ledger (L14, L52–L58).
- `D:\tmp\mega_corpus_200gb\digital_sources\harvest_stats.json` — Aggregate counts (`music21_corpus: 2865`, `BSD-3-Clause: 2865`).
- `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` — `0` `music21_corpus` / `BSD-3-Clause` rows.
- *(Runtime cache only — not a harvest: `D:\tmp\music21\`, `256` `.p.gz` pickle cache files, `11.23 MB`.)*

## Repo Scripts & Audits
- [scripts/harvest_mega_digital_sources.py](file:///c:/Users/grego/projects/sheet-music-converter/scripts/harvest_mega_digital_sources.py#L309) — `music21_corpus` metadata registry, `copy_music21_corpus()` (L1084), and ingestion (L1486–L1495)
- [scripts/audit_and_balance_digital_variance.py](file:///c:/Users/grego/projects/sheet-music-converter/scripts/audit_and_balance_digital_variance.py#L407-L424) — Builds `render_balanced_manifest.jsonl` (`945` `music21_corpus` works)
- [tmp-train/mvd/build_iter24_orchestral_boost.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/build_iter24_orchestral_boost.py#L6) — Orchestral boost script listing `music21_corpus` as an eligible digital pool
- [scripts/harvest_imslp_mss_full.py](file:///c:/Users/grego/projects/sheet-music-converter/scripts/harvest_imslp_mss_full.py#L170) — Explicitly excludes `music21_corpus` from IMSLP manuscript matching
