# Legal & TDM Reasoning — `openewld` (`OpenEWLD v0.1`)

- **Decision:** `QUARANTINED / PRUNED — DO NOT TRAIN` *(permanently blocked in Tier-3 `_QUARANTINE_HARD_SUBSTRINGS` of `audit_hw_variance.py`; excluded from all training manifests)*
- **Review Date:** `2026-12-17`
- **Prior Local Staging Path:** `D:\tmp\_QUARANTINE_DO_NOT_TRAIN\openewld\` *(quarantined; zero rows in any active training manifest)*

---

## 1. Fatal Legal & Provenance Defects (Why Pruned)

1. **`OpenEWLDcreation.py` Co-Author SQL Bug (Live In-Copyright Leakage):**
   - The upstream `OpenEWLDcreation.py` public-domain filter contains a fatal co-author SQL query bug that fails to enforce death-date checks across all co-authors/composers/lyricists.
   - As a result, `OpenEWLD v0.1` leaks live in-copyright 20th-century works into its supposedly "US Public Domain" corpus, including works by **Ennio Morricone** (1994), **Richard Rodgers** (d. 1979), **Sammy Fain** (d. 1989), and **Paul Simon** (living).
2. **EU Dir. 2011/77/EU Art. 1(7) Unified Lyricist/Composer Term:**
   - Under **Directive 2011/77/EU Art. 1(7)**, musical compositions with words share a single unified copyright term of **70 years after the death of the last surviving author** (composer OR lyricist). Stripping `<lyric>` tags at training time does **not** extinguish the unified musical-composition copyright term when a co-author/lyricist died after 1955 or is still alive.
3. **Wikifonia Unlawful-Access Taint:**
   - The underlying MusicXML lead sheets originate from the defunct **Wikifonia.org** crowd-sourced archive, which shut down in 2013 due to copyright/licensing pressure over unauthorized user uploads of copyrighted lead sheets.
   - Because **EU CDSM Directive Art. 4(1)** and **Estonian AutÕS § 19²** strictly require **lawful access** to the source works, and **US Fair Use** post-*Bartz v. Anthropic* (2025) penalizes ingestion from shadow/unlawfully-assembled repositories, the Wikifonia provenance taint cannot be cured by downstream Zenodo/MIT re-packaging.

---

## 2. Enforcement

- **Hard-Blocked in `audit_hw_variance.py`:** Removed `"openewld"` from `ART4_PRIVATE_TRAIN_SLUGS` and restored `"openewld"` to Tier-3 `_QUARANTINE_HARD_SUBSTRINGS` (permanent `[P0]` rejection regardless of `private_train_art4=True`, license string, or death-year metadata).
- **Zero Active Rows:** `0` rows from `openewld` are permitted in any `iter36+` manifest or training run.
