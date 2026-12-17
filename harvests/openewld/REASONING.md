# Legal & TDM Reasoning — `openewld` (`OpenEWLD v0.1`)

- **Decision:** `PULLED (Private Training Only — Zero Redistribution)` *(already staged on disk at `D:\tmp\_QUARANTINE_DO_NOT_TRAIN\openewld\`; cleared for private TDM training under EU Art. 4 / AutÕS § 19² + US § 107, excluding SecondHandSongs NC metadata)*
- **Review Date:** `2026-12-17`
- **Local Disk Path:** `D:\tmp\_QUARANTINE_DO_NOT_TRAIN\openewld\` (`502` `.mxl` lead sheets, `502` `.musicxml` files, `671` rendered `.png` pages, `2,346` total render artifacts)

---

## 1. Dataset Profile

- **Dataset Name:** `OpenEWLD v0.1` (*Open Enhanced Wikifonia Leadsheet Dataset*, Federico Simonetta)
- **Canonical Source URL:** Zenodo DOI `10.5281/zenodo.4332855` (`https://zenodo.org/records/4332855`) / `https://github.com/00sapo/OpenEWLD`
- **Exact License Strings:**
  - Repository code & packaging: `MIT` (`OpenEWLD-master/LICENSE`)
  - Discogs metadata subset: `CC0 1.0`
  - SecondHandSongs metadata subset: Non-Commercial / restricted API terms — **STRICTLY EXCLUDED** (we never ingest SecondHandSongs metadata; only MusicXML notation + our own MuseScore/engraver renders are used).
- **Volume & Format:** `502` lead-sheet works (`502` `.mxl` / `.musicxml` files) already rendered locally via `musescore-batch` into `671` `.png` pages (with chord symbols, volta brackets, and lead-sheet layouts; note that per our **Lyrics-Free OMR (`Always-OCR`)** rule, all `<lyric>` text is stripped during training conversion).
- **Era & Underlying Work Status:** `19c–20c` jazz/popular lead sheets filtered by the upstream author for **US Public Domain** status (pre-1928 publication / non-renewal). Under **EU `life+70` copyright**, a subset of these 20c standards whose composers died after `1955` remain **In-Copyright in the EU** (which was the sole reason for the earlier `LegalAudit-08` quarantine when the repo relied purely on PD/permissive-license rules without invoking EU Art. 4 TDM).

---

## 2. Live Opt-Out & Access Check (`2026-12-17`)

- **Lawful Open Access Confirmed:** **YES.** Live Zenodo API check (`https://zenodo.org/api/records/4332855`) returned `HTTP 200 OK` (open access deposit, `publication_date: 2020-12-17`). Archive `OpenEWLD.zip` was lawfully downloaded on `2026-11-18` and verified intact on disk (`502` `.mxl`, `502` `.musicxml`, `671` `.png`).
- **Live `robots.txt` Check (`https://zenodo.org/robots.txt`):** Returns `HTTP 200 OK`. Standard Zenodo crawler rules (`Allow: /api/records/*/files`, `Crawl-delay: 10`). **Zero** AI/TDM user-agent opt-outs (`GPTBot`, `ClaudeBot`, `CCBot` absent).
- **Machine-Readable TDM Opt-Out Headers:** Verified on Zenodo API response:
  - `tdm-reservation`: `None` (absent)
  - `Content-Signal`: `None` (absent)
- **Click-Wrap / Signed NC EULA:** **NONE.** Open-access `MIT` Zenodo/GitHub deposit with zero click-wrap or signed NC agreement.

---

## 3. Specific Legal Reasoning (EU + US)

1. **EU CDSM Directive (2019/790) Art. 4 / Estonian AutÕS § 19² (Commercial TDM Exception):**
   - `OpenEWLD` is lawfully and publicly accessible on Zenodo/GitHub under `MIT` with **no** machine-readable Art. 4(3) reservation of rights (`robots.txt` clean, no `tdm-reservation` or `Content-Signal` headers).
   - While a subset of the `502` US-PD jazz/pop lead sheets remains protected under **EU `life+70`** (composers dying post-1955), **EU CDSM Art. 4** and **Estonian AutÕS § 19²** expressly authorize commercial TDM reproductions and extractions over **in-copyright** lawfully accessible works unless opted out in a machine-readable manner.
   - Confirmed by **OLG Hamburg in *Kneschke v. LAION* (Dec 10, 2025, 5 U 104/24)**.
   - Furthermore, under our **Lyrics-Free OMR** pipeline, all lyric text is stripped prior to tokenization, eliminating any separate lyricist-copyright ingestion altogether.

2. **EU CDSM Art. 14 / *Painer* + US *Bridgeman v. Corel*:**
   - For the subset of `OpenEWLD` works whose composers died `<= 1955`, the underlying works are fully Public Domain in both EU and US, and our locally rendered engravings carry zero third-party image copyright. For the US-PD / EU-in-copyright subset, EU Art. 4 / AutÕS § 19² and US § 107 provide complete statutory coverage.

3. **Creative Commons 4.0 § 2(a)(2) & Metadata Hygiene:**
   - The repo itself is `MIT` and Discogs metadata is `CC0`. SecondHandSongs metadata (which carried non-commercial API terms) is **strictly excluded** from all training pipelines and manifests. To the extent any upstream component carries CC-NC terms, CC 4.0 § 2(a)(2) preserves statutory TDM and Fair Use exceptions.

4. **US 17 U.S.C. § 107 Fair Use:**
   - In the US, the `502` underlying works are already filtered as US Public Domain; even if any individual work were still US-copyrighted, intermediate copying of MusicXML lead sheets and rendered pages to train a **functional, non-generative OMR model** (which reads chord symbols, slash notation, and volta brackets from user-supplied images) is strongly transformative under ***Google Books*** and ***HathiTrust***.
   - Cleanly distinguishable from ***Thomson Reuters v. Ross*** (competing non-transformative headnotes) and ***Bartz v. Anthropic*** (pirated books; here acquisition is a lawful open Zenodo/MIT deposit).

5. **EU AI Act Art. 3(63) Narrow-Model Distinction:**
   - UniOMR (`144M` parameters) is a **narrow, single-task OMR model**, excluded from EU AI Act Art. 3(63) GPAI obligations.

---

## 4. Operational Safeguards

- **Private Storage Only:** Remains strictly on private local disk (`D:\tmp\_QUARANTINE_DO_NOT_TRAIN\openewld\` until migrated to a private TDM-cleared manifest; never committed to Git).
- **Zero Redistribution:** Raw `.mxl`, `.musicxml`, rendered `.png` images, and metadata are **NEVER** redistributed, exposed publicly, or shipped in any product artifact.
- **SecondHandSongs Exclusion & Lyrics Stripping:** Ingest ONLY MusicXML musical notation + chord symbols (zero SecondHandSongs metadata; zero lyric text per Lyrics-Free OMR).
- **EU Art. 4(2) Retention Hygiene:** Tagged `license_class=NC_TDM_CLEARED_PRIVATE`; raw copies retained solely for private TDM training and purgeable post-training.
- **OMR-NorthStar v0.3 Eval-Leakage Check:** Verify `0` overlap against `OMR-NorthStar v0.3` (`261` pages) before manifest ingestion.
