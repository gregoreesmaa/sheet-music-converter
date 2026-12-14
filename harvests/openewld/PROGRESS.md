# Progress — `openewld`

- **2026-11-18 – 2026-11-19 (Initial Intake & Full Render):**
  - Extracted `502` `.mxl` lead sheets from `OpenEWLD.zip` (`MIT` repo license + README PD-only claim verified in-archive; `progress.md` L2529).
  - Rendered all `502 / 502` scores via `musescore-batch` with `--require-backend` stub-poison guard (`43ba7ea`), producing **`671` PNGs, `671` SVGs, `502` JSONs, and `502` `.musicxml` files (`2,346` render artifacts total)** plus `502` unpacked `.musicxml` scores (`progress.md` L2542, L2544, L2563).
  - Verified real engraving (volta brackets, chord symbols, lyrics; zero stubs).
- **2026-12 (`LegalAudit-08` Quarantine):**
  - Dual-jurisdiction legal audit (`LegalAudit-08`, commit `44e3c2e`) identified that OpenEWLD's "public domain" filter reflects **US-PD-only** status (pre-1928/unrenewed), whereas many included 20th-century jazz standards have composers and/or lyricists who died **after `1950`** and remain under **EU `life+70` copyright**.
  - Moved the entire corpus to `D:\tmp\_QUARANTINE_DO_NOT_TRAIN\openewld\` with `.QUARANTINED_NO_TRAIN.json` (`OpenEWLD EU life+70 territorial copyright risk — NEVER train`).
  - Default-excluded in `tmp-train/mvd/pull_corpus100k.py` (L1404–L1413, gated behind `ALLOW_OPENEWLD_EU_RISK=1`, default off), hard-blocked in `tmp-train/mvd/audit_hw_variance.py` (L245, L288, L1651–L1685) unless both `composer_death_year <= 1950` and `lyricist_death_year <= 1950`, and blocked in `build_commercial_clean_manifest.py` (L50) and `harvest_20c_folk_choral_jazz.py` (L113, L167).
- **Current Status (`2026-12-14`):** Staged on disk strictly inside `D:\tmp\_QUARANTINE_DO_NOT_TRAIN\openewld\`; **`0` rows** in `iter19–iter29+` commercial training manifests.
