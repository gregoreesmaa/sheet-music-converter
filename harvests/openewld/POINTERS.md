# Pointers — `openewld`

## Quarantined Local Artifacts (Outside Git — Do Not Train)
- `D:\tmp\_QUARANTINE_DO_NOT_TRAIN\openewld\.QUARANTINED_NO_TRAIN.json` — quarantine attestation (`LegalAudit-08`)
- `D:\tmp\_QUARANTINE_DO_NOT_TRAIN\openewld\manifest.json` — intake metadata (`502` `.mxl` lead sheets, Zenodo `10.5281/zenodo.4332855`)
- `D:\tmp\_QUARANTINE_DO_NOT_TRAIN\openewld\OpenEWLD.zip` — raw upstream archive
- `D:\tmp\_QUARANTINE_DO_NOT_TRAIN\openewld\scores\` (`502` `.mxl`), `musicxml\` (`502` `.musicxml`), `renders\` (`2,346` files: `671` `.png`, `671` `.svg`, `502` `.json`, `502` `.musicxml`)
- Legacy render logs on `D:\tmp`: `D:\tmp\render_openewld.log` (`34,091` B), `D:\tmp\render_openewld.err` (`111` B)

## Repo Policy, Audits & Hard-Block Enforcers
- [docs/DATA_PROVENANCE_AND_LEGALITY.md](file:///c:/Users/grego/projects/sheet-music-converter/docs/DATA_PROVENANCE_AND_LEGALITY.md#L57) — Quarantine Register entry (`openewld`, EU `life+70` rule)
- [VARIANCE.md](file:///c:/Users/grego/projects/sheet-music-converter/VARIANCE.md#L287) — `v5` hard quarantine list
- [RISKS.md](file:///c:/Users/grego/projects/sheet-music-converter/RISKS.md#L12-L45) — Commit `44e3c2e` default quarantine & pre-train gate
- [tmp-train/mvd/audit_hw_variance.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/audit_hw_variance.py#L1651-L1685) — `[P0]` `openewld` death-year `<= 1950` enforcement
- [tmp-train/mvd/build_commercial_clean_manifest.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/build_commercial_clean_manifest.py#L50) — `openewld_eu_life70` exclusion filter
- [tmp-train/mvd/pull_corpus100k.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/pull_corpus100k.py#L1404-L1413) — `ALLOW_OPENEWLD_EU_RISK` quarantine guard (default skip)
- [tmp-train/mvd/harvest_20c_folk_choral_jazz.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/harvest_20c_folk_choral_jazz.py#L113-L167) — `openewld` hard-block
- [progress.md](file:///c:/Users/grego/projects/sheet-music-converter/progress.md#L2527-L2563) — `2026-11-18/19` intake & `502/502` (`671` PNGs) render verification
