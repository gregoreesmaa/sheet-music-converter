# Pointers — `abc-folk-session`

## Local Disk Locations
- `D:\tmp\mega_corpus_200gb\digital_sources\remote\zenodo_thesession` — `50,514` files (`1,725.64 MB`), `39,290` verified `CC-BY-4.0` XML works (`2,752` in `render_balanced_manifest.jsonl`).
- `D:\tmp\mega_corpus_200gb\digital_sources\remote\zenodo_hymnody` — `2,229` files (`10.97 MB`), `688` verified `CC-BY-4.0` `.abc` works (`688` in `render_balanced_manifest.jsonl`).
- `D:\tmp\mega_corpus_200gb\digital_sources\ATTRIBUTION.md` — Provenance & `CC-BY-4.0` attribution ledger for `zenodo_thesession` (L12, L37–L43) and `zenodo_hymnody` (L16, L67–L73).
- `D:\tmp\corpus10x\session-org\manifest.json` — Skip receipt (`0` files pulled; LLM-use prohibition).
- `D:\tmp\corpus10x\nottingham\manifest.json` — Skip receipt (`0` files pulled; `© Eric Foxley`).
- `D:\tmp\corpus10x\norbeck\manifest.json` — Quarantine receipt (`72` files / `3,473` tunes audited `(c)-NC`; `D:\tmp\corpus10x\norbeck\musicxml\` currently `0` files).
- `D:\tmp\corpus10x\build_norbeck2.py` — Hardened ABC → MusicXML conversion reference (additive-meter normalization + watchdog).
- `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` — `0` `zenodo_thesession`, `session-org`, `nottingham`, or `norbeck` rows.

## Repo Docs & Scripts
- [docs/DATA_PROVENANCE_AND_LEGALITY.md](file:///c:/Users/grego/projects/sheet-music-converter/docs/DATA_PROVENANCE_AND_LEGALITY.md#L59) — Quarantine Register entry (`norbeck`, `nottingham`, `session-org`)
- [progress.md](file:///c:/Users/grego/projects/sheet-music-converter/progress.md#L2527-L2546) — `corpus10x` folk/ABC sourcing, license audits, quarantine decisions, and hardened ABC converter validation
- [docs/superpowers/specs/2026-11-18-corpus-10x-design.md](file:///c:/Users/grego/projects/sheet-music-converter/docs/superpowers/specs/2026-11-18-corpus-10x-design.md#L45-L76) — Original folk/ABC sourcing design & quarantine update
- [scripts/harvest_mega_digital_sources.py](file:///c:/Users/grego/projects/sheet-music-converter/scripts/harvest_mega_digital_sources.py#L77-L208) — `zenodo_thesession` (`7792125`) & `zenodo_hymnody` (`23798336`) harvester
- [scripts/audit_and_balance_digital_variance.py](file:///c:/Users/grego/projects/sheet-music-converter/scripts/audit_and_balance_digital_variance.py#L407-L424) — Builds `render_balanced_manifest.jsonl` (`2,752` `zenodo_thesession`, `688` `zenodo_hymnody`)
- [VARIANCE.md](file:///c:/Users/grego/projects/sheet-music-converter/VARIANCE.md#L47) — `v5` Folk / Traditional structural targets (`mid_piece_pickup`, compound meters, repeats)
