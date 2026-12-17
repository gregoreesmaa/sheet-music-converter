# Legal & TDM Reasoning — `meertens-mtc` (Meertens Tune Collections: `MTC-OGLSCANS-1.0` + `MTC-FS-1.0` / `MTC-FS-INST-2.0`)

- **Decision:** `PULLED (Private Training Only — STRICT EU_LOCAL_ONLY, Zero Redistribution, Zero US Cloud Upload, 30-Day Post-Training Purge TTL)`
- **Review Date:** `2026-12-17`
- **Local Staging Path:** `D:\tmp\hw-nc-cleared\meertens-mtc\` (`mtc-oglscans-1.0.tgz` `1.64 GB`, `mtc-fs-1.0.tgz` `258 MB`, `mtc-fs-inst-2.0.tgz` `900 MB`)
- **Converted Manifest:** `D:\tmp\iter36_meertens_mtc_hw.jsonl` (strictly local EU workstation only)

---

## 1. Dataset Profile

- **Dataset Name:** *Meertens Tune Collections (MTC)* — `MTC-OGLSCANS-1.0` (2014) paired with `MTC-FS-1.0` (2014) and `MTC-FS-INST-2.0` (2018), published by the Meertens Instituut (KNAW), Amsterdam.
- **Canonical Source URL:** `https://www.liederenbank.nl/mtc/`
- **Download Endpoint:** `https://www.liederenbank.nl/mtc/download.php` -> `https://www.liederenbank.nl/mtc/collections.php` -> `serve.php?col=mtc-oglscans` / `mtc-fs` / `mtc-fs-inst` -> SURFdrive direct download archives.
- **Exact License String:** `CC-BY-NC-SA-3.0` (`Creative Commons Attribution-NonCommercial-ShareAlike 3.0 Unported License`, confirmed verbatim in `MTC-OGLSCANS-1.0/COPYRIGHT.txt` and `https://www.liederenbank.nl/mtc/#copyright`).
- **Volume & Format:** `3,755` Dutch folk-song transcriptions (`13,605` JPEG recto/verso scans) from *Onder de groene linde* recorded and hand-transcribed during the **1950s–1980s** (handwritten 20c music notation on pre-printed staff paper, typed Dutch lyrics; archival stamp with informant/collector PII on the verso `_02.jpg` which is **NEVER** extracted or used).
- **Era & Underlying Work Status:** `20c_21c` modern handwritten music transcriptions.
  - **EXPLICIT LEGAL BOUNDARY — EU CDSM Art. 14 DOES NOT APPLY:** Although the underlying Dutch folk melodies are traditional/anonymous, the **1950s–1980s field transcriptions** carry **in-copyright transcriber rights** (e.g., Ate Doornbosch, d. 2010; W. D. Scheepers, d. 1990 — well within EU `life + 70 years` protection). Therefore, this source does **NOT** rely on Public Domain / EU CDSM Art. 14 / *Bridgeman v. Corel*. It relies **purely** on the EU/Estonian/Dutch statutory TDM exception (**EU CDSM Art. 4 / Estonian AutÕS § 19² / Dutch Auteurswet Art. 15o**) + **CC-BY-NC-SA 3.0 § 2**!

---

## 2. Live Opt-Out, Access & Click-Wrap Verification (`2026-12-17`)

- **Lawful Open Access Confirmed:** **YES.**
- **Live `robots.txt` Check (`https://www.liederenbank.nl/robots.txt`):** Returns `HTTP 200 OK`:
  - `User-Agent: *`
  - `Crawl-Delay: 30`
  - `Disallow:` (empty — **completely open**; zero AI/TDM opt-out rules; Crawl-Delay honored between requests to `liederenbank.nl`).
  - *(Note: The downstream file-hosting CDN `surfdrive.surf.nl` is a generic Nextcloud instance serving publisher-authorized share links via `serve.php` redirects; Nextcloud's default `Disallow: /` on `surfdrive.surf.nl` is standard file-host search-indexing boilerplate, not a publisher Art. 4(3) reservation of rights on `liederenbank.nl`.)*
- **Machine-Readable TDM Opt-Out Headers:** Verified absent (`tdm-reservation: None`, `Content-Signal: None`, `X-Robots-Tag: None`).
- **Click-Wrap / Signed NC EULA Check (`download.php` + post-submit `collections.php`):** **ZERO CLICK-WRAP CONTRACT.**
  - Live HTTP inspection of `https://www.liederenbank.nl/mtc/download.php` confirmed it is strictly a voluntary guestbook form (`name *`, optional `email`, optional `comments`, submit button `"Download"`) with **NO** "I agree to non-commercial use only" checkbox, **NO** EULA, and **NO** contract terms.
  - Live HTTP inspection of the post-submit response (`HTTP 302 -> collections.php` with `Set-Cookie: mimtc=ok`) confirmed `collections.php` displays a plain HTML table of direct download links (`serve.php?col=...`) with **ZERO** click-wrap gate or contractual NC undertaking.

---

## 3. Specific Legal Reasoning (STRICT EU-ONLY — NO US FAIR USE RELIANCE)

1. **EU CDSM Directive (2019/790) Art. 4 / Estonian AutÕS § 19² / Dutch Auteurswet Art. 15o (Statutory Commercial TDM Exception):**
   - `Meertens MTC` is lawfully and openly accessible online without authentication bypass, without any click-wrap contract (so Art. 7(1) contractual override does not trigger), and with **no** machine-readable Art. 4(3) reservation of rights on the publisher's domain (`www.liederenbank.nl/robots.txt` allows `*` with `Disallow:` empty).
   - Under EU CDSM Art. 4, **Estonian AutÕS § 19²**, and **Dutch Auteurswet Art. 15o**, commercial TDM reproductions and extractions for training statistical OMR model weights are expressly permitted on lawfully accessible copyrighted works (including 1950s–1980s copyrighted transcriptions) absent a machine-readable opt-out.
   - Supported by **OLG Hamburg in *Kneschke v. LAION* (Dec 10, 2025, 5 U 104/24)**, confirming statutory TDM protection for lawful-access dataset ingestion and AI model training.
2. **Creative Commons 3.0 Unported § 2 (Fair Dealing / Statutory Exceptions Preserved):**
   - **CC-BY-NC-SA 3.0 § 2** explicitly provides that nothing in the license is intended to reduce, limit, or restrict any uses free from copyright or rights arising from limitations or exceptions provided for in connection with copyright protection under copyright law or other applicable laws (which includes EU Art. 4 / AutÕS § 19² / Dutch Art. 15o).
   - The `CC-BY-NC-SA-3.0` notice is a redistribution/adaptation license, NOT a machine-readable Art. 4(3) TDM opt-out.
3. **EU AI Act Art. 3(63) Narrow-Model Distinction:**
   - UniOMR (`144M` parameters) is a **narrow, single-purpose OMR vision-to-notation model**, outside the scope of General-Purpose AI (GPAI) models defined in **EU AI Act Art. 3(63)**.
4. **GDPR & Privacy Hygiene (Informant/Collector PII Completely Excluded):**
   - Archival verso scans (`_02.jpg`, `_04.jpg`, etc.) containing blue archival stamps with informant names (`Gezongen door: ...`), locations, and collector names (`Opname door: ...`) are **NEVER** extracted, processed, or stored in the training manifest.
   - All `**text` typed Dutch lyric spines and all `!` / `!!` / `!!!` Humdrum comments/metadata are **strictly stripped** prior to conversion, enforcing both **GDPR minimization** and **Lyrics-Free OMR (`Always-OCR`)**.

---

## 4. Operational Safeguards (MANDATORY)

- **STRICT `EU_LOCAL_ONLY`:** Stored and trained **exclusively** on the local EU RTX 4080 SUPER workstation (`D:\tmp\hw-nc-cleared\meertens-mtc\` and `D:\tmp\iter36_meertens_mtc_hw.jsonl`). **ZERO upload to US-hosted Hugging Face Hub, Kaggle, Google Colab, or Modal.**
- **Zero Redistribution:** Raw images, `**kern` encodings, and derived `bekern` files are **NEVER** redistributed, committed to Git, or bundled in any shipped app or benchmark.
- **EU Art. 4(2) Retention Hygiene (`30-Day Post-Training Purge TTL`):** Tagged `private_train_art4=True`, `eu_local_only=True`, `retention_ttl_days=30`; raw archives and extracted pages are retained solely for local private TDM training and MUST be purged within 30 days after training completion.
- **OMR-NorthStar v0.3 + Vault-60 + `suite31_hw` Eval-Leakage Check:** Verified `0` overlap (exact SHA256 + metadata + perceptual `dHash64 <= 10`).
