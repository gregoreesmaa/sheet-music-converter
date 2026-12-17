# Legal & TDM Reasoning — `musicorpus` (`MusiCorpus v1.0`)

- **Decision:** `PULLED (Private Training Only — Zero Redistribution)`
- **Review Date:** `2026-12-17`
- **Local Staging Path:** `D:\tmp\hw-nc-cleared\musicorpus\musicorpus_v1.0.zip` (`15,096,020,798` bytes / `14.06 GB`)

---

## 1. Dataset Profile

- **Dataset Name:** `MusiCorpus v1.0` (Charles University, Institute of Formal and Applied Linguistics — ÚFAL / LINDAT/CLARIAH-CZ, in collaboration with CVC / UAB)
- **Canonical Source URL:** `http://hdl.handle.net/20.500.12800/1-6147` → `https://lindat.mff.cuni.cz/repository/items/7483c0a9-4184-4b1e-9834-1b8fb7cdd465`
- **Direct Bitstream URL:** `https://lindat.mff.cuni.cz/repository/server/api/core/bitstreams/fdf9ba56-1854-45fc-a8d2-311dfb3ad8c3/content`
- **Exact License String:** `Creative Commons - Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)` (`http://creativecommons.org/licenses/by-nc-sa/4.0/`, LINDAT `dc.rights.label: PUB`)
- **Volume & Format:** `1,309` pages of historical sheet music (primarily handwritten manuscripts from memory institutions) paired with MusicXML transcriptions, layout segmentation, metadata, and symbol-level annotations.
- **Era & Underlying Work Status:** Mid-18th to mid-20th century archival manuscripts from European memory institutions. The vast majority of underlying historical compositions (18c–19c) are **Public Domain** (`life+70` expired); any early-to-mid-20c manuscripts whose composers died after 1955 remain potentially **In-Copyright** in the EU (`life+70`) and are handled strictly under the statutory TDM / Fair Use framework below.

---

## 2. Live Opt-Out & Access Check (`2026-12-17`)

- **Lawful Open Access Confirmed:** **YES.** `dc.rights.label = PUB`; unauthenticated `HTTP HEAD` and `GET` to the LINDAT DSpace 7 bitstream endpoint returned `HTTP 200 OK` (`Content-Length: 15096020798`) with zero login, zero paywall, and zero authentication bypass.
- **Live `robots.txt` Check (`https://lindat.mff.cuni.cz/robots.txt`):** Returns `HTTP 200 OK`. Standard DSpace 7 crawl-hygiene rules only (disallowing `/repository/search`, `/repository/browse`, `/repository/*?f.`, `/repository/admin/*`, `/repository/*allzip$`). **Zero** AI/TDM user-agent blocks (`GPTBot`, `ClaudeBot`, `CCBot`, etc. are absent) and **zero** disallow on `/repository/server/api/core/bitstreams/*`.
- **Machine-Readable TDM Opt-Out Headers:** Verified on `HEAD` to the bitstream endpoint:
  - `tdm-reservation`: `None` (absent)
  - `Content-Signal`: `None` (absent)
  - `X-Robots-Tag`: `None` (absent)
- **Click-Wrap / Signed NC EULA:** **NONE.** No click-through agreement, no signed non-commercial research contract, and no gated request form.

---

## 3. Specific Legal Reasoning (EU + US)

1. **EU CDSM Directive (2019/790) Art. 4 / Estonian AutÕS § 19² (Commercial TDM Exception):**
   - `MusiCorpus v1.0` is lawfully and publicly accessible online on LINDAT (`dc.rights.label: PUB`) without any machine-readable reservation of rights under Art. 4(3) (`robots.txt` clean, no `tdm-reservation` or `Content-Signal` header, no TDMRep metadata).
   - Under EU CDSM Art. 4 and its Estonian transposition (**AutÕS § 19²**), reproductions and extractions of lawfully accessible works for **commercial Text and Data Mining (TDM)** — including training neural network weights — are statutorily permitted unless the rightsholder has expressly reserved rights in an appropriate, machine-readable manner.
   - As affirmed by **OLG Hamburg in *Kneschke v. LAION* (Dec 10, 2025, 5 U 104/24)**, statutory TDM exceptions cover dataset ingestion and model training where lawful access exists and no effective machine-readable opt-out applies.

2. **EU CDSM Art. 14 / *Painer* (CJEU C-145/10) + US *Bridgeman Art Library v. Corel* (36 F. Supp. 2d 191):**
   - For the 18c–19c historical manuscripts in `MusiCorpus v1.0` whose underlying musical works are in the Public Domain, faithful photographic/archival scans of two-dimensional public-domain visual works do **not** generate new copyright or related rights under **EU CDSM Art. 14**, **CJEU *Painer*** (lack of free and creative choices), and **US *Bridgeman v. Corel*** (slavish reproduction lacks originality). Only the newly created MusicXML/symbol annotations carry independent copyright/sui generis database rights, both of which are squarely covered by EU Art. 4 / AutÕS § 19².

3. **Creative Commons 4.0 § 2(a)(2) (Non-Override of Statutory Exceptions & Non-Attachment of ShareAlike):**
   - **CC 4.0 Legal Code § 2(a)(2)** expressly provides that the license does **not** reduce, limit, or restrict any statutory exceptions or limitations (including EU Art. 4 / AutÕS § 19² TDM and US Fair Use).
   - A `CC-BY-NC-SA 4.0` license tag is a *human-readable license grant*, **not** a machine-readable Art. 4(3) TDM opt-out.
   - Because training occurs under statutory TDM/Fair Use rather than by accepting the `CC-BY-NC-SA 4.0` license, neither the `-NC` restriction nor the `-SA` (ShareAlike) viral obligation attaches to the resulting trained UniOMR neural network weights (which are statistical parameters, not a redistributed "Adapted Material" copy of the MusicXML or manuscript images).

4. **US 17 U.S.C. § 107 Fair Use:**
   - UniOMR is a **functional, non-generative Optical Music Recognition (OMR) transcription tool** that converts a user-supplied sheet-music image into structured notation (`.mscz` / MusicXML). It does not generate new music competing with the underlying compositions or the archival corpus.
   - Intermediate copying of lawfully acquired images/annotations solely to extract statistical symbol-recognition parameters is highly transformative under ***Authors Guild v. Google, Inc.* (2d Cir. 2015)** and ***Authors Guild v. HathiTrust* (2d Cir. 2014)**.
   - Cleanly distinguishable from ***Thomson Reuters v. Ross Intelligence* (D. Del. 2025)** (which involved a directly competing headnote search product built from non-transformative commercial headnote copying) and ***Bartz v. Anthropic* (N.D. Cal. 2025)** (where piracy of shadow-library books was condemned, whereas lawful acquisition for training was transformative fair use).

5. **EU AI Act Art. 3(63) Narrow-Model Distinction:**
   - UniOMR (`144M` parameters) is a **narrow, single-task OMR vision-to-notation model**, not a General-Purpose AI (GPAI) model under **EU AI Act Art. 3(63)** (which explicitly excludes models limited to specific, narrow tasks). Even if GPAI-adjacent transparency norms are voluntarily followed, our opt-out audit log and private-training provenance hygiene exceed compliance expectations.

---

## 4. Operational Safeguards

- **Private Storage Only:** Raw archive and extracted files reside strictly on local private disk (`D:\tmp\hw-nc-cleared\musicorpus\`) and, if synced, only in our private HF dataset repo (`gregoreesmaa/sheet-music-converter-omr`).
- **Zero Redistribution:** Raw images, MusicXML transcriptions, and symbol annotations from `MusiCorpus v1.0` are **NEVER** redistributed, exposed in the public repo, bundled into WebUI/WASM artifacts, or served to end users.
- **EU Art. 4(2) Retention Hygiene:** Retained strictly for as long as necessary for the TDM training/validation lifecycle, with full provenance tagging (`license_class=NC_TDM_CLEARED_PRIVATE`) so raw copies can be purged after training without affecting shipped weights.
- **OMR-NorthStar v0.3 Eval-Leakage Check:** Before promoting any `MusiCorpus v1.0` page into a training manifest, run exact image-hash (`dHash`/`pHash`) + archive/work-title deduplication against all `261` pages of `OMR-NorthStar v0.3` (`0` overlap required).
